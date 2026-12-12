//! Committed A64 golden vector regression suite for [`viberden_cpu_interp::InterpA64`].
//!
//! Covers Branches, DP Imm, DP Reg, Load/Store (integer + FP/SIMD + `LD1`/`ST1`), Atomics,
//! Scalar FP, and NEON vectors. Architectural fields intentionally excluded from comparison are
//! declared explicitly in [`NOT_COMPARED`].

use std::collections::{BTreeSet, HashMap};

use viberden_cpu_interp::InterpA64;
use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    CpuContext, CpuCore, CpuEnv, CpuMemoryFault, DataCacheOp, Fpcr, HaltReason, InstructionCacheOp,
    MemoryAccessKind, MemoryFaultKind, Pstate,
};

const BASE_PC: GuestVAddr = GuestVAddr::new(0x0000_0008_0001_0000);
const GOLDEN_DATA: &str = include_str!("data/a64_golden_v1.txt");

/// Architectural fields explicitly excluded from golden-vector comparison in Phase 1 (`1.1.1d2`).
const NOT_COMPARED: &[(&str, &str)] = &[
    (
        "FPCR.FZ",
        "flush-to-zero subnormal behavior is deferred to Phase 2",
    ),
    (
        "FPSR.cumulative",
        "cumulative IEEE-754 exception flags (IDC/IXC/UFC/OFC/DZC/IOC) are not accumulated per-op in Phase 1",
    ),
];

struct GoldenEnv {
    code: HashMap<GuestVAddr, u32>,
    ram: HashMap<u64, u8>,
    ticks_left: u64,
}

impl GoldenEnv {
    fn new(ticks_left: u64) -> Self {
        Self {
            code: HashMap::new(),
            ram: HashMap::new(),
            ticks_left,
        }
    }

    fn write_bytes(&mut self, addr: u64, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            let off = u64::try_from(i).unwrap_or(0);
            self.ram.insert(addr.wrapping_add(off), b);
        }
    }

    fn read_bytes<const N: usize>(&self, addr: u64) -> [u8; N] {
        let mut out = [0u8; N];
        for (i, slot) in out.iter_mut().enumerate() {
            let off = u64::try_from(i).unwrap_or(0);
            *slot = self.ram.get(&addr.wrapping_add(off)).copied().unwrap_or(0);
        }
        out
    }
}

impl CpuEnv for GoldenEnv {
    fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        self.code.get(&addr).copied().ok_or(CpuMemoryFault {
            addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Execute,
            kind: MemoryFaultKind::Unmapped,
        })
    }
    fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        Ok(self.read_bytes::<1>(addr.get())[0])
    }
    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        Ok(u16::from_le_bytes(self.read_bytes::<2>(addr.get())))
    }
    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>(addr.get())))
    }
    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        Ok(u64::from_le_bytes(self.read_bytes::<8>(addr.get())))
    }
    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        Ok(u128::from_le_bytes(self.read_bytes::<16>(addr.get())))
    }
    fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault> {
        self.write_bytes(addr.get(), &[value]);
        Ok(())
    }
    fn write_u16(&mut self, addr: GuestVAddr, value: u16) -> Result<(), CpuMemoryFault> {
        self.write_bytes(addr.get(), &value.to_le_bytes());
        Ok(())
    }
    fn write_u32(&mut self, addr: GuestVAddr, value: u32) -> Result<(), CpuMemoryFault> {
        self.write_bytes(addr.get(), &value.to_le_bytes());
        Ok(())
    }
    fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
        self.write_bytes(addr.get(), &value.to_le_bytes());
        Ok(())
    }
    fn write_u128(&mut self, addr: GuestVAddr, value: u128) -> Result<(), CpuMemoryFault> {
        self.write_bytes(addr.get(), &value.to_le_bytes());
        Ok(())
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
        value: u8,
        expected: u8,
    ) -> Result<bool, CpuMemoryFault> {
        if self.read_u8(addr)? == expected {
            self.write_u8(addr, value)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        value: u16,
        expected: u16,
    ) -> Result<bool, CpuMemoryFault> {
        if self.read_u16(addr)? == expected {
            self.write_u16(addr, value)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        value: u32,
        expected: u32,
    ) -> Result<bool, CpuMemoryFault> {
        if self.read_u32(addr)? == expected {
            self.write_u32(addr, value)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        value: u64,
        expected: u64,
    ) -> Result<bool, CpuMemoryFault> {
        if self.read_u64(addr)? == expected {
            self.write_u64(addr, value)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
    fn write_exclusive_u128(
        &mut self,
        addr: GuestVAddr,
        value: u128,
        expected: u128,
    ) -> Result<bool, CpuMemoryFault> {
        if self.read_u128(addr)? == expected {
            self.write_u128(addr, value)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
    fn clear_exclusive(&mut self) {}
    fn instruction_barrier(&mut self) {}
    fn data_cache_op(&mut self, _op: DataCacheOp, _addr: GuestVAddr) -> Result<(), CpuMemoryFault> {
        Ok(())
    }
    fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _addr: GuestVAddr) {}
    fn add_ticks(&mut self, ticks: u64) {
        self.ticks_left = self.ticks_left.saturating_sub(ticks);
    }
    fn ticks_remaining(&self) -> u64 {
        self.ticks_left
    }
    fn cntpct_el0(&self) -> u64 {
        0x1122_3344_5566_7788
    }
    fn cntfrq_el0(&self) -> u32 {
        19_200_000
    }
}

enum Expectation {
    Gpr(u8, u64),
    Simd(u8, u128),
    Sp(u64),
    Pc(u64),
    Nzcv(u32),
    Fpcr(u32),
    Mem64(u64, u64),
}

struct GoldenCase {
    name: String,
    group: String,
    ctx: CpuContext,
    init_mem: Vec<(u64, u64)>,
    code: Vec<u32>,
    steps: u64,
    expects: Vec<Expectation>,
}

fn parse_hex_u64(s: &str) -> Option<u64> {
    u64::from_str_radix(s.strip_prefix("0x").unwrap_or(s), 16).ok()
}

fn parse_hex_u128(s: &str) -> Option<u128> {
    u128::from_str_radix(s.strip_prefix("0x").unwrap_or(s), 16).ok()
}

fn apply_init_token(case: &mut GoldenCase, tok: &str) {
    let Some((lhs, rhs)) = tok.split_once('=') else {
        return;
    };
    if let Some(idx_s) = lhs.strip_prefix('x') {
        if let (Ok(idx), Some(val)) = (idx_s.parse::<u8>(), parse_hex_u64(rhs)) {
            let _ = case.ctx.set_gpr(idx, val);
        }
    } else if let Some(idx_s) = lhs.strip_prefix('v') {
        if let (Ok(idx), Some(val)) = (idx_s.parse::<u8>(), parse_hex_u128(rhs)) {
            let _ = case.ctx.set_simd(idx, val);
        }
    } else if lhs == "sp" {
        if let Some(val) = parse_hex_u64(rhs) {
            case.ctx.sp = val;
        }
    } else if lhs == "nzcv" {
        if let Some(val) = parse_hex_u64(rhs).and_then(|v| u32::try_from(v).ok()) {
            case.ctx.pstate = Pstate::new(val);
        }
    } else if lhs == "fpcr"
        && let Some(val) = parse_hex_u64(rhs).and_then(|v| u32::try_from(v).ok())
    {
        case.ctx.fpcr = Fpcr::new(val);
    }
}

fn parse_expect(rest: &str) -> Option<Expectation> {
    if let Some(mem_rest) = rest.strip_prefix("mem ") {
        let (addr_s, val_s) = mem_rest.split_once('=')?;
        return Some(Expectation::Mem64(
            parse_hex_u64(addr_s)?,
            parse_hex_u64(val_s)?,
        ));
    }
    let (lhs, rhs) = rest.split_once('=')?;
    if let Some(idx_s) = lhs.strip_prefix('x') {
        return Some(Expectation::Gpr(idx_s.parse().ok()?, parse_hex_u64(rhs)?));
    }
    if let Some(idx_s) = lhs.strip_prefix('v') {
        return Some(Expectation::Simd(idx_s.parse().ok()?, parse_hex_u128(rhs)?));
    }
    match lhs {
        "sp" => Some(Expectation::Sp(parse_hex_u64(rhs)?)),
        "pc" => Some(Expectation::Pc(parse_hex_u64(rhs)?)),
        "nzcv" => Some(Expectation::Nzcv(u32::try_from(parse_hex_u64(rhs)?).ok()?)),
        "fpcr" => Some(Expectation::Fpcr(u32::try_from(parse_hex_u64(rhs)?).ok()?)),
        _ => None,
    }
}

fn parse_cases(src: &str) -> Vec<GoldenCase> {
    let mut cases = Vec::new();
    let mut current: Option<GoldenCase> = None;

    for raw_line in src.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("case ") {
            let mut parts = rest.split_whitespace();
            let name = parts.next().unwrap_or("").to_owned();
            let group = parts.next().unwrap_or("").to_owned();
            current = Some(GoldenCase {
                name,
                group,
                ctx: CpuContext {
                    pc: BASE_PC,
                    ..CpuContext::default()
                },
                init_mem: Vec::new(),
                code: Vec::new(),
                steps: 0,
                expects: Vec::new(),
            });
        } else if line == "end" {
            if let Some(done) = current.take() {
                cases.push(done);
            }
        } else if let Some(case) = current.as_mut() {
            if let Some(rest) = line.strip_prefix("init ") {
                let mut iter = rest.split_whitespace();
                while let Some(tok) = iter.next() {
                    if tok == "mem" {
                        if let Some(pair) = iter.next()
                            && let Some((a, v)) = pair.split_once('=')
                            && let (Some(addr), Some(val)) = (parse_hex_u64(a), parse_hex_u64(v))
                        {
                            case.init_mem.push((addr, val));
                        }
                    } else {
                        apply_init_token(case, tok);
                    }
                }
            } else if let Some(rest) = line.strip_prefix("code ") {
                for tok in rest.split_whitespace() {
                    if let Some(op) = parse_hex_u64(tok).and_then(|v| u32::try_from(v).ok()) {
                        case.code.push(op);
                    }
                }
            } else if let Some(rest) = line.strip_prefix("steps ") {
                if let Ok(n) = rest.trim().parse::<u64>() {
                    case.steps = n;
                }
            } else if let Some(rest) = line.strip_prefix("expect ")
                && let Some(exp) = parse_expect(rest)
            {
                case.expects.push(exp);
            }
        }
    }
    cases
}

#[test]
fn a64_golden_vectors_v1_pass_with_explicit_not_compared_table() {
    assert_ne!(NOT_COMPARED, []);
    assert!(NOT_COMPARED.iter().any(|(k, _)| *k == "FPCR.FZ"));
    assert!(NOT_COMPARED.iter().any(|(k, _)| *k == "FPSR.cumulative"));

    let cases = parse_cases(GOLDEN_DATA);
    assert!(!cases.is_empty());

    let mut compared: usize = 0;
    let mut groups = BTreeSet::new();

    for case in &cases {
        groups.insert(case.group.as_str());
        let mut core = InterpA64::with_context(case.ctx.clone());
        let mut env = GoldenEnv::new(case.steps);
        for &(addr, val) in &case.init_mem {
            env.write_bytes(addr, &val.to_le_bytes());
        }
        for (i, &op) in case.code.iter().enumerate() {
            let off = u64::try_from(i).unwrap_or(0).wrapping_mul(4);
            env.code
                .insert(GuestVAddr::new(BASE_PC.get().wrapping_add(off)), op);
        }

        let halt = core.run(&mut env);
        assert_eq!(halt, HaltReason::TicksExhausted, "case {}", case.name);
        let Ok(ctx) = <InterpA64 as CpuCore<GoldenEnv>>::context(&core) else {
            return;
        };

        for exp in &case.expects {
            match *exp {
                Expectation::Gpr(reg, want) => {
                    assert_eq!(
                        ctx.gpr(reg),
                        Some(want),
                        "case {} x{reg} mismatch",
                        case.name
                    );
                }
                Expectation::Simd(reg, want) => {
                    assert_eq!(
                        ctx.simd(reg),
                        Some(want),
                        "case {} v{reg} mismatch",
                        case.name
                    );
                }
                Expectation::Sp(want) => {
                    assert_eq!(ctx.sp, want, "case {} sp mismatch", case.name);
                }
                Expectation::Pc(want) => {
                    assert_eq!(ctx.pc.get(), want, "case {} pc mismatch", case.name);
                }
                Expectation::Nzcv(want) => {
                    assert_eq!(
                        ctx.pstate.nzcv_bits(),
                        want,
                        "case {} nzcv mismatch",
                        case.name
                    );
                }
                Expectation::Fpcr(want) => {
                    assert_eq!(ctx.fpcr.raw(), want, "case {} fpcr mismatch", case.name);
                }
                Expectation::Mem64(addr, want) => {
                    let got = u64::from_le_bytes(env.read_bytes::<8>(addr));
                    assert_eq!(got, want, "case {} mem {addr:#x} mismatch", case.name);
                }
            }
            compared = compared.saturating_add(1);
        }
    }

    assert!(compared > 0, "golden vector suite must compare > 0 fields");
    assert!(compared >= 25, "expected at least 25 compared fields");
    for required in [
        "branches",
        "dp_imm",
        "dp_reg",
        "ldst",
        "atomic",
        "scalar_fp",
        "neon",
    ] {
        assert!(
            groups.contains(required),
            "missing required golden group {required}"
        );
    }
}
