//! Atmosphère (`dmnt`) cheats: text parser, opcode VM and the periodic engine the runners poll.
//!
//! Semantics follow `Vibeden` `src/core/memory/dmnt_cheat_vm.cpp` + `cheat_engine.cpp`: the whole
//! program restarts from a clean register file [`CHEAT_RUNS_PER_SECOND`] times per second of guest
//! time, an unmapped address reads `0` and drops the write, and only the static registers survive
//! between runs. Memory goes through the session's page table and publisher, so a cheat write is
//! seen by the GPU coherence ledger like any other HLE write.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_memory_model::GuestMemoryAccess;
use viberden_types::{ByteLen, GuestVAddr, WriterId};

use crate::memory_types::MemoryPermission;
use crate::page_table::KPageTable;
use crate::runner::MappingPublisher;
use crate::services::hid::HidSharedState;

/// Runs per second of guest time (`Vibeden` `CHEAT_ENGINE_NS`).
pub const CHEAT_RUNS_PER_SECOND: u64 = 12;
/// Program capacity in 32-bit words (`MaximumProgramOpcodeCount`).
pub const MAX_CHEAT_PROGRAM_WORDS: usize = 0x400;
/// Capacity of one named entry in 32-bit words (`CheatDefinition::opcodes`).
pub const MAX_CHEAT_ENTRY_WORDS: usize = 0x100;
/// Instructions one run may execute. The real VM has no bound; a cheat that loops forever would
/// otherwise freeze the session while it holds the kernel lock.
const MAX_INSTRUCTIONS_PER_RUN: u32 = 0x10_0000;
const REGISTER_COUNT: usize = 16;
const STATIC_REGISTER_COUNT: usize = 0x100;
/// Static registers below this index are read by the program, the others are written by it.
const READABLE_STATIC_REGISTERS: usize = 0x80;

/// Why a cheat text file was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheatParseError {
    /// A character that starts neither an entry name nor an 8-digit word.
    UnexpectedCharacter {
        /// 1-based line.
        line: usize,
    },
    /// A `[name]` / `{name}` without its closing bracket, or empty.
    BadEntryName {
        /// 1-based line.
        line: usize,
    },
    /// Opcode words before the first entry name.
    WordOutsideEntry {
        /// 1-based line.
        line: usize,
    },
    /// The `{master}` entry was declared twice.
    DuplicateMasterEntry {
        /// 1-based line.
        line: usize,
    },
    /// One entry holds more than [`MAX_CHEAT_ENTRY_WORDS`].
    EntryTooLong {
        /// 1-based line.
        line: usize,
    },
    /// All the entries together hold more than [`MAX_CHEAT_PROGRAM_WORDS`].
    ProgramTooLong,
}

impl fmt::Display for CheatParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedCharacter { line } => {
                write!(
                    f,
                    "line {line}: expected `[name]`, `{{name}}` or 8 hex digits"
                )
            }
            Self::BadEntryName { line } => write!(f, "line {line}: empty or unclosed entry name"),
            Self::WordOutsideEntry { line } => {
                write!(f, "line {line}: opcode before the first entry name")
            }
            Self::DuplicateMasterEntry { line } => {
                write!(f, "line {line}: second `{{master}}` entry")
            }
            Self::EntryTooLong { line } => {
                write!(
                    f,
                    "line {line}: entry exceeds {MAX_CHEAT_ENTRY_WORDS} words"
                )
            }
            Self::ProgramTooLong => {
                write!(f, "cheats exceed {MAX_CHEAT_PROGRAM_WORDS} words in total")
            }
        }
    }
}

impl std::error::Error for CheatParseError {}

/// Live counters of one session's cheat engine.
#[derive(Debug, Default)]
pub struct CheatStats {
    runs: AtomicU64,
    writes: AtomicU64,
    rejected_reads: AtomicU64,
    rejected_writes: AtomicU64,
    unsupported: AtomicU64,
    truncated_runs: AtomicU64,
}

/// Every enabled cheat of the session, concatenated in load order.
#[derive(Debug, Default)]
pub struct CheatProgram {
    words: Vec<u32>,
    entries: usize,
    stats: CheatStats,
}

impl CheatProgram {
    /// Appends the entries of one Atmosphère cheat file (master entry first).
    ///
    /// On error the program is unchanged.
    pub fn append_text(&mut self, text: &str) -> Result<(), CheatParseError> {
        let (words, entries) = parse_cheat_text(text)?;
        if self.words.len().saturating_add(words.len()) > MAX_CHEAT_PROGRAM_WORDS {
            return Err(CheatParseError::ProgramTooLong);
        }
        self.words.extend(words);
        self.entries = self.entries.saturating_add(entries);
        Ok(())
    }

    /// Number of entries that hold at least one opcode.
    #[must_use]
    pub const fn entries(&self) -> usize {
        self.entries
    }

    /// Whether there is nothing to run.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

impl fmt::Display for CheatProgram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = &self.stats;
        write!(
            f,
            "entries={} words={} runs={} writes={} rejected_reads={} rejected_writes={} unsupported_ops={} truncated_runs={}",
            self.entries,
            self.words.len(),
            s.runs.load(Ordering::Relaxed),
            s.writes.load(Ordering::Relaxed),
            s.rejected_reads.load(Ordering::Relaxed),
            s.rejected_writes.load(Ordering::Relaxed),
            s.unsupported.load(Ordering::Relaxed),
            s.truncated_runs.load(Ordering::Relaxed),
        )
    }
}

fn parse_cheat_text(text: &str) -> Result<(Vec<u32>, usize), CheatParseError> {
    let mut master: Option<Vec<u32>> = None;
    let mut entries: Vec<Vec<u32>> = Vec::new();
    let mut in_master = false;
    let mut line = 1_usize;
    let mut rest = text.strip_prefix('\u{feff}').unwrap_or(text);
    while let Some(ch) = rest.chars().next() {
        if ch.is_whitespace() {
            if ch == '\n' {
                line = line.saturating_add(1);
            }
            rest = rest.get(ch.len_utf8()..).unwrap_or("");
        } else if ch == '[' || ch == '{' {
            let body = rest.get(1..).unwrap_or("");
            let (_, tail) = body
                .split_once(if ch == '[' { ']' } else { '}' })
                .filter(|(name, _)| !name.is_empty() && !name.contains('\n'))
                .ok_or(CheatParseError::BadEntryName { line })?;
            in_master = ch == '{';
            if !in_master {
                entries.push(Vec::new());
            } else if master.replace(Vec::new()).is_some() {
                return Err(CheatParseError::DuplicateMasterEntry { line });
            }
            rest = tail;
        } else {
            let word = rest
                .get(..8)
                .filter(|w| w.bytes().all(|b| b.is_ascii_hexdigit()))
                .and_then(|w| u32::from_str_radix(w, 16).ok())
                .ok_or(CheatParseError::UnexpectedCharacter { line })?;
            let entry = if in_master {
                master.as_mut()
            } else {
                entries.last_mut()
            }
            .ok_or(CheatParseError::WordOutsideEntry { line })?;
            if entry.len() >= MAX_CHEAT_ENTRY_WORDS {
                return Err(CheatParseError::EntryTooLong { line });
            }
            entry.push(word);
            rest = rest.get(8..).unwrap_or("");
        }
    }
    let filled: Vec<Vec<u32>> = master
        .into_iter()
        .chain(entries)
        .filter(|e| !e.is_empty())
        .collect();
    let count = filled.len();
    Ok((filled.concat(), count))
}

/// Region bases a cheat address is relative to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheatRegionBases {
    /// Load address of the `main` NSO.
    pub main: u64,
    /// Heap region.
    pub heap: u64,
    /// Alias region.
    pub alias: u64,
    /// ASLR (alias code) region.
    pub aslr: u64,
}

impl CheatRegionBases {
    const fn resolve(self, region: u32, offset: u64) -> u64 {
        let base = match region {
            1 => self.heap,
            2 => self.alias,
            3 => self.aslr,
            _ => self.main,
        };
        base.wrapping_add(offset)
    }
}

/// What the VM needs from the session during one run.
trait CheatHost {
    /// Fills `dst`; `false` leaves the value at `0`.
    fn read(&mut self, addr: u64, dst: &mut [u8]) -> bool;
    /// Writes `src`; `false` means nothing was written.
    fn write(&mut self, addr: u64, src: &[u8]) -> bool;
}

/// Address operand shared by the register-compare, register-store and log opcodes.
#[derive(Debug, Clone, Copy)]
enum Operand {
    /// Region base plus immediate.
    Region(u32, u64),
    /// Region base plus register.
    RegionReg(u32, usize),
    /// Region base plus register plus immediate.
    RegionRegImm(u32, usize, u64),
    /// Register plus immediate.
    Reg(usize, u64),
    /// Register plus register.
    RegReg(usize, usize),
}

#[derive(Debug, Clone, Copy)]
enum Compared {
    Memory(Operand),
    Value(u64),
    Register(usize),
}

#[derive(Debug, Clone, Copy)]
enum Op {
    Store {
        width: u32,
        at: Operand,
        value: u64,
        bump: Option<usize>,
    },
    StoreReg {
        width: u32,
        at: Operand,
        src: usize,
        bump: Option<usize>,
    },
    IfMemory {
        width: u32,
        cond: u32,
        at: Operand,
        value: u64,
    },
    IfRegister {
        width: u32,
        cond: u32,
        reg: usize,
        with: Compared,
    },
    IfKeys(u64),
    EndIf,
    Else,
    LoopStart(usize, u32),
    LoopEnd(usize),
    LoadImm(usize, u64),
    LoadMemory {
        width: u32,
        dst: usize,
        at: Operand,
    },
    Math {
        width: u32,
        kind: u32,
        dst: usize,
        lhs: usize,
        rhs: Compared,
    },
    /// `kind`: 0 restore, 1 save, 2 clear saved, 3 clear register.
    SaveRestore {
        kind: u32,
        dst: usize,
        src: usize,
    },
    SaveRestoreMask {
        kind: u32,
        mask: u32,
    },
    StaticReg {
        slot: usize,
        reg: usize,
    },
    /// Pause/resume the process and debug log.
    Unsupported,
}

impl Op {
    const fn opens_block(self) -> bool {
        matches!(
            self,
            Self::IfMemory { .. } | Self::IfRegister { .. } | Self::IfKeys(_)
        )
    }
}

/// Hex digit `pos` of `word`, counted from the least significant one.
const fn nibble(word: u32, pos: u32) -> u32 {
    word.wrapping_shr(pos.wrapping_mul(4)) & 0xF
}

fn reg_nibble(word: u32, pos: u32) -> usize {
    usize::try_from(nibble(word, pos)).unwrap_or(0)
}

const fn valid_width(width: u32) -> bool {
    matches!(width, 1 | 2 | 4 | 8)
}

/// Keeps the low `width` bytes; any other width yields `invalid`.
const fn truncate(value: u64, width: u32, invalid: u64) -> u64 {
    match width {
        1 => value & 0xFF,
        2 => value & 0xFFFF,
        4 => value & 0xFFFF_FFFF,
        8 => value,
        _ => invalid,
    }
}

const fn compare(cond: u32, lhs: u64, rhs: u64) -> bool {
    match cond {
        1 => lhs > rhs,
        2 => lhs >= rhs,
        3 => lhs < rhs,
        4 => lhs <= rhs,
        5 => lhs == rhs,
        6 => lhs != rhs,
        _ => false,
    }
}

fn math(kind: u32, lhs: u64, rhs: u64) -> Option<u64> {
    // AArch64 register shifts use the amount modulo 64.
    let shift = u32::try_from(rhs & 63).unwrap_or(0);
    Some(match kind {
        0 => lhs.wrapping_add(rhs),
        1 => lhs.wrapping_sub(rhs),
        2 => lhs.wrapping_mul(rhs),
        3 => lhs.wrapping_shl(shift),
        4 => lhs.wrapping_shr(shift),
        5 => lhs & rhs,
        6 => lhs | rhs,
        7 => !lhs,
        8 => lhs ^ rhs,
        9 => lhs,
        _ => return None,
    })
}

/// Forward reader over the program words.
struct Cursor<'a> {
    words: &'a [u32],
    ip: usize,
}

impl Cursor<'_> {
    fn next(&mut self) -> Option<u32> {
        let word = self.words.get(self.ip).copied()?;
        self.ip = self.ip.saturating_add(1);
        Some(word)
    }

    fn next_pair(&mut self) -> Option<u64> {
        let high = u64::from(self.next()?);
        Some(high.wrapping_shl(32) | u64::from(self.next()?))
    }

    /// Immediate sized by the opcode's width: two words (high first) for 8 bytes, one otherwise.
    fn next_sized(&mut self, width: u32) -> Option<u64> {
        if width == 8 {
            return self.next_pair();
        }
        Some(truncate(u64::from(self.next()?), width, 0))
    }

    /// 40-bit offset with its high byte in `first`.
    fn offset40(&mut self, first: u32) -> Option<u64> {
        Some(u64::from(first & 0xFF).wrapping_shl(32) | u64::from(self.next()?))
    }

    /// 36-bit offset with its high digit in `first`.
    fn offset36(&mut self, first: u32) -> Option<u64> {
        Some(u64::from(first & 0xF).wrapping_shl(32) | u64::from(self.next()?))
    }

    /// `X##` operand of `C0` and `FFF` for the four memory forms.
    fn memory_operand(&mut self, first: u32, form: u32) -> Option<Operand> {
        let region = nibble(first, 1);
        let base = reg_nibble(first, 1);
        let index = reg_nibble(first, 0);
        Some(match form {
            0 => Operand::Region(region, self.offset36(first)?),
            1 => Operand::RegionReg(region, index),
            2 => Operand::Reg(base, self.offset36(first)?),
            _ => Operand::RegReg(base, index),
        })
    }

    /// Decodes the next instruction; `None` ends the program (end of words or unknown opcode).
    fn decode(&mut self) -> Option<Op> {
        let w = self.next()?;
        Some(match nibble(w, 7) {
            // 0TMR00AA AAAAAAAA VVVVVVVV (VVVVVVVV)
            0x0 => {
                let width = nibble(w, 6);
                let offset = self.offset40(w)?;
                Op::Store {
                    width,
                    at: Operand::RegionRegImm(nibble(w, 5), reg_nibble(w, 4), offset),
                    value: self.next_sized(width)?,
                    bump: None,
                }
            }
            // 1TMC00AA AAAAAAAA VVVVVVVV (VVVVVVVV)
            0x1 => {
                let width = nibble(w, 6);
                let offset = self.offset40(w)?;
                Op::IfMemory {
                    width,
                    cond: nibble(w, 4),
                    at: Operand::Region(nibble(w, 5), offset),
                    value: self.next_sized(width)?,
                }
            }
            // 2X000000
            0x2 => {
                if nibble(w, 6) == 1 {
                    Op::Else
                } else {
                    Op::EndIf
                }
            }
            // 300R0000 VVVVVVVV / 310R0000. The register is digit 5, not digit 4 as the layout
            // comment suggests (`dmnt_cheat_vm.cpp` `CheatVmOpcodeType::ControlLoop`).
            0x3 => {
                let reg = reg_nibble(w, 5);
                if nibble(w, 6) == 0 {
                    Op::LoopStart(reg, self.next()?)
                } else {
                    Op::LoopEnd(reg)
                }
            }
            // 400R0000 VVVVVVVV VVVVVVVV
            0x4 => Op::LoadImm(reg_nibble(w, 4), self.next_pair()?),
            // 5TMRI0AA AAAAAAAA
            0x5 => {
                let dst = reg_nibble(w, 4);
                let offset = self.offset40(w)?;
                Op::LoadMemory {
                    width: nibble(w, 6),
                    dst,
                    at: if nibble(w, 3) == 0 {
                        Operand::Region(nibble(w, 5), offset)
                    } else {
                        Operand::Reg(dst, offset)
                    },
                }
            }
            // 6T0RIor0 VVVVVVVV VVVVVVVV
            0x6 => {
                let base = reg_nibble(w, 4);
                Op::Store {
                    width: nibble(w, 6),
                    at: if nibble(w, 2) == 0 {
                        Operand::Reg(base, 0)
                    } else {
                        Operand::RegReg(base, reg_nibble(w, 1))
                    },
                    value: self.next_pair()?,
                    bump: (nibble(w, 3) != 0).then_some(base),
                }
            }
            // 7T0RC000 VVVVVVVV: only the first five operations exist in this form.
            0x7 => {
                let reg = reg_nibble(w, 4);
                let kind = nibble(w, 3);
                Op::Math {
                    width: nibble(w, 6),
                    kind: if kind <= 4 { kind } else { 9 },
                    dst: reg,
                    lhs: reg,
                    rhs: Compared::Value(u64::from(self.next()?)),
                }
            }
            // 8kkkkkkk
            0x8 => Op::IfKeys(u64::from(w & 0x0FFF_FFFF)),
            // 9TCRSIs0 (VVVVVVVV (VVVVVVVV))
            0x9 => {
                let width = nibble(w, 6);
                Op::Math {
                    width,
                    kind: nibble(w, 5),
                    dst: reg_nibble(w, 4),
                    lhs: reg_nibble(w, 3),
                    rhs: if nibble(w, 2) == 0 {
                        Compared::Register(reg_nibble(w, 1))
                    } else {
                        Compared::Value(self.next_sized(width)?)
                    },
                }
            }
            0xA => self.decode_store_reg(w)?,
            0xC => self.decode_extended(w)?,
            // FF0 pause, FF1 resume, FFF debug log.
            0xF => match w.wrapping_shr(20) {
                0xFF0 | 0xFF1 => Op::Unsupported,
                0xFFF => {
                    let form = nibble(w, 2);
                    if form < 4 {
                        let _ = self.memory_operand(w, form)?;
                    }
                    Op::Unsupported
                }
                _ => return None,
            },
            _ => return None,
        })
    }

    /// `ATSRIOxa (aaaaaaaa)`
    fn decode_store_reg(&mut self, w: u32) -> Option<Op> {
        let base = reg_nibble(w, 4);
        let region = nibble(w, 1);
        let at = match nibble(w, 2) {
            1 => Operand::RegReg(base, reg_nibble(w, 1)),
            2 => Operand::Reg(base, self.offset36(w)?),
            3 => Operand::RegionReg(region, base),
            4 => Operand::Region(region, self.offset36(w)?),
            5 => Operand::RegionRegImm(region, base, self.offset36(w)?),
            _ => Operand::Reg(base, 0),
        };
        Some(Op::StoreReg {
            width: nibble(w, 6),
            at,
            src: reg_nibble(w, 5),
            bump: (nibble(w, 3) != 0).then_some(base),
        })
    }

    fn decode_extended(&mut self, w: u32) -> Option<Op> {
        Some(match nibble(w, 6) {
            // C0TcSX##
            0x0 => {
                let width = nibble(w, 5);
                let form = nibble(w, 2);
                Op::IfRegister {
                    width,
                    cond: nibble(w, 4),
                    reg: reg_nibble(w, 3),
                    with: match form {
                        0..=3 => Compared::Memory(self.memory_operand(w, form)?),
                        4 => Compared::Value(self.next_sized(width)?),
                        5 => Compared::Register(reg_nibble(w, 1)),
                        // Unassigned forms read address 0 in the reference, which is unmapped.
                        _ => Compared::Value(0),
                    },
                }
            }
            // C10D0Sx0
            0x1 => Op::SaveRestore {
                kind: nibble(w, 1),
                dst: reg_nibble(w, 4),
                src: reg_nibble(w, 2),
            },
            // C2x0XXXX
            0x2 => Op::SaveRestoreMask {
                kind: nibble(w, 5),
                mask: w & 0xFFFF,
            },
            // C3000XXx
            0x3 => Op::StaticReg {
                slot: usize::try_from(w.wrapping_shr(4) & 0xFF).unwrap_or(0),
                reg: reg_nibble(w, 0),
            },
            _ => return None,
        })
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct RunCounts {
    writes: u64,
    rejected_reads: u64,
    rejected_writes: u64,
    unsupported: u64,
    truncated: bool,
}

/// Register state of the cheat VM; everything but `statics` is cleared at each run.
struct CheatVm {
    regs: [u64; REGISTER_COUNT],
    saved: [u64; REGISTER_COUNT],
    loop_tops: [usize; REGISTER_COUNT],
    statics: [u64; STATIC_REGISTER_COUNT],
    depth: usize,
    counts: RunCounts,
}

impl CheatVm {
    const fn new() -> Self {
        Self {
            regs: [0; REGISTER_COUNT],
            saved: [0; REGISTER_COUNT],
            loop_tops: [0; REGISTER_COUNT],
            statics: [0; STATIC_REGISTER_COUNT],
            depth: 0,
            counts: RunCounts {
                writes: 0,
                rejected_reads: 0,
                rejected_writes: 0,
                unsupported: 0,
                truncated: false,
            },
        }
    }

    fn reg(&self, idx: usize) -> u64 {
        self.regs.get(idx).copied().unwrap_or(0)
    }

    fn set_reg(&mut self, idx: usize, value: u64) {
        if let Some(slot) = self.regs.get_mut(idx) {
            *slot = value;
        }
    }

    fn address(&self, at: Operand, bases: CheatRegionBases) -> u64 {
        match at {
            Operand::Region(region, imm) => bases.resolve(region, imm),
            Operand::RegionReg(region, reg) => bases.resolve(region, self.reg(reg)),
            Operand::RegionRegImm(region, reg, imm) => {
                bases.resolve(region, self.reg(reg).wrapping_add(imm))
            }
            Operand::Reg(reg, imm) => self.reg(reg).wrapping_add(imm),
            Operand::RegReg(base, index) => self.reg(base).wrapping_add(self.reg(index)),
        }
    }

    fn load<H: CheatHost>(&mut self, host: &mut H, addr: u64, width: u32) -> u64 {
        let mut buf = [0_u8; 8];
        let len = usize::try_from(width).unwrap_or(0);
        if valid_width(width)
            && let Some(dst) = buf.get_mut(..len)
            && !host.read(addr, dst)
        {
            self.counts.rejected_reads = self.counts.rejected_reads.saturating_add(1);
            return 0;
        }
        u64::from_le_bytes(buf)
    }

    fn store<H: CheatHost>(&mut self, host: &mut H, addr: u64, width: u32, value: u64) {
        let bytes = value.to_le_bytes();
        let len = usize::try_from(width).unwrap_or(0);
        if valid_width(width)
            && let Some(src) = bytes.get(..len)
        {
            let counter = if host.write(addr, src) {
                &mut self.counts.writes
            } else {
                &mut self.counts.rejected_writes
            };
            *counter = counter.saturating_add(1);
        }
    }

    fn compared<H: CheatHost>(
        &mut self,
        host: &mut H,
        bases: CheatRegionBases,
        value: Compared,
        width: u32,
    ) -> u64 {
        match value {
            Compared::Memory(at) => {
                let addr = self.address(at, bases);
                self.load(host, addr, width)
            }
            Compared::Value(v) => v,
            Compared::Register(reg) => self.reg(reg),
        }
    }

    /// Skips to the end of the innermost open block, or to its `else` when leaving the `if` arm.
    fn skip_block(&mut self, cursor: &mut Cursor<'_>, stop_at_else: bool) {
        let Some(target) = self.depth.checked_sub(1) else {
            return;
        };
        while self.depth > target {
            let Some(op) = cursor.decode() else {
                return;
            };
            if op.opens_block() {
                self.depth = self.depth.saturating_add(1);
            } else if matches!(op, Op::EndIf) {
                self.depth = self.depth.saturating_sub(1);
            } else if matches!(op, Op::Else)
                && stop_at_else
                && self.depth.saturating_sub(1) == target
            {
                return;
            }
        }
    }

    fn save_restore(&mut self, kind: u32, dst: usize, src: usize) {
        let (value, into_saved) = match kind {
            1 => (self.reg(src), true),
            2 => (0, true),
            3 => (0, false),
            _ => (self.saved.get(src).copied().unwrap_or(0), false),
        };
        let bank = if into_saved {
            &mut self.saved
        } else {
            &mut self.regs
        };
        if let Some(slot) = bank.get_mut(dst) {
            *slot = value;
        }
    }

    fn run<H: CheatHost>(
        &mut self,
        words: &[u32],
        bases: CheatRegionBases,
        keys: u64,
        host: &mut H,
    ) -> RunCounts {
        self.regs = [0; REGISTER_COUNT];
        self.saved = [0; REGISTER_COUNT];
        self.loop_tops = [0; REGISTER_COUNT];
        self.depth = 0;
        self.counts = RunCounts::default();
        let mut cursor = Cursor { words, ip: 0 };
        let mut budget = MAX_INSTRUCTIONS_PER_RUN;
        while let Some(op) = cursor.decode() {
            let Some(left) = budget.checked_sub(1) else {
                self.counts.truncated = true;
                break;
            };
            budget = left;
            self.step(op, &mut cursor, bases, keys, host);
        }
        self.counts
    }

    fn step<H: CheatHost>(
        &mut self,
        op: Op,
        cursor: &mut Cursor<'_>,
        bases: CheatRegionBases,
        keys: u64,
        host: &mut H,
    ) {
        match op {
            Op::Store {
                width,
                at,
                value,
                bump,
            } => {
                let addr = self.address(at, bases);
                self.store(host, addr, width, value);
                self.bump(bump, width);
            }
            Op::StoreReg {
                width,
                at,
                src,
                bump,
            } => {
                let addr = self.address(at, bases);
                self.store(host, addr, width, self.reg(src));
                self.bump(bump, width);
            }
            Op::IfMemory {
                width,
                cond,
                at,
                value,
            } => {
                let addr = self.address(at, bases);
                let lhs = self.load(host, addr, width);
                self.enter_block(cursor, compare(cond, lhs, value));
            }
            Op::IfRegister {
                width,
                cond,
                reg,
                with,
            } => {
                let lhs = truncate(self.reg(reg), width, 0);
                let rhs = truncate(self.compared(host, bases, with, width), width, 0);
                self.enter_block(cursor, compare(cond, lhs, rhs));
            }
            Op::IfKeys(mask) => self.enter_block(cursor, keys & mask == mask),
            Op::EndIf => self.depth = self.depth.saturating_sub(1),
            Op::Else => self.skip_block(cursor, false),
            Op::LoopStart(reg, count) => {
                self.set_reg(reg, u64::from(count));
                if let Some(top) = self.loop_tops.get_mut(reg) {
                    *top = cursor.ip;
                }
            }
            Op::LoopEnd(reg) => {
                let left = self.reg(reg).wrapping_sub(1);
                self.set_reg(reg, left);
                if left != 0 {
                    cursor.ip = self.loop_tops.get(reg).copied().unwrap_or(0);
                }
            }
            Op::LoadImm(reg, value) => self.set_reg(reg, value),
            Op::LoadMemory { width, dst, at } => {
                if valid_width(width) {
                    let addr = self.address(at, bases);
                    let value = self.load(host, addr, width);
                    // The reference reads into the low bytes of the register in place.
                    let kept = self.reg(dst) & !truncate(u64::MAX, width, 0);
                    self.set_reg(dst, kept | value);
                }
            }
            Op::Math {
                width,
                kind,
                dst,
                lhs,
                rhs,
            } => {
                let rhs = self.compared(host, bases, rhs, width);
                let value = math(kind, self.reg(lhs), rhs).unwrap_or(0);
                self.set_reg(dst, truncate(value, width, value));
            }
            Op::SaveRestore { kind, dst, src } => self.save_restore(kind, dst, src),
            Op::SaveRestoreMask { kind, mask } => {
                for reg in 0..REGISTER_COUNT {
                    let bit = u32::try_from(reg).unwrap_or(0);
                    if mask.wrapping_shr(bit) & 1 != 0 {
                        self.save_restore(kind, reg, reg);
                    }
                }
            }
            Op::StaticReg { slot, reg } => {
                if slot < READABLE_STATIC_REGISTERS {
                    self.set_reg(reg, self.statics.get(slot).copied().unwrap_or(0));
                } else if let Some(dst) = self.statics.get_mut(slot) {
                    *dst = self.regs.get(reg).copied().unwrap_or(0);
                }
            }
            Op::Unsupported => {
                self.counts.unsupported = self.counts.unsupported.saturating_add(1);
            }
        }
    }

    fn bump(&mut self, reg: Option<usize>, width: u32) {
        if let Some(reg) = reg {
            self.set_reg(reg, self.reg(reg).wrapping_add(u64::from(width)));
        }
    }

    fn enter_block(&mut self, cursor: &mut Cursor<'_>, met: bool) {
        self.depth = self.depth.saturating_add(1);
        if !met {
            self.skip_block(cursor, true);
        }
    }
}

/// Session memory as the cheats see it: guest permissions do not apply to writes.
struct SessionMemory<'a, P> {
    page_table: &'a KPageTable,
    hle: &'a mut dyn GuestMemoryAccess,
    publisher: &'a mut P,
    code_writes: Vec<(GuestVAddr, ByteLen)>,
}

impl<P: MappingPublisher> CheatHost for SessionMemory<'_, P> {
    fn read(&mut self, addr: u64, dst: &mut [u8]) -> bool {
        self.hle.read_bytes(GuestVAddr::new(addr), dst).is_ok()
    }

    fn write(&mut self, addr: u64, src: &[u8]) -> bool {
        let va = GuestVAddr::new(addr);
        let len = ByteLen::new(u64::try_from(src.len()).unwrap_or(0));
        let Ok(runs) = self.page_table.translate_va(va, len) else {
            return false;
        };
        let mut rest = src;
        for run in &runs {
            let Some((chunk, tail)) = usize::try_from(run.len.get())
                .ok()
                .and_then(|n| rest.split_at_checked(n))
            else {
                return false;
            };
            if self
                .publisher
                .write_physical(run.paddr, chunk, WriterId::HleService(0))
                .is_err()
            {
                return false;
            }
            if run.permission.contains(MemoryPermission::EXECUTE) {
                self.code_writes.push((va, len));
            }
            rest = tail;
        }
        true
    }
}

/// Runs a [`CheatProgram`] against one session at a fixed guest-time rate.
pub struct CheatEngine {
    program: Arc<CheatProgram>,
    bases: CheatRegionBases,
    hid: Arc<HidSharedState>,
    vm: CheatVm,
    period_ticks: u64,
    next_tick: Option<u64>,
}

impl fmt::Debug for CheatEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CheatEngine")
            .field("program", &self.program)
            .field("bases", &self.bases)
            .field("next_tick", &self.next_tick)
            .finish_non_exhaustive()
    }
}

impl CheatEngine {
    /// Binds `program` to a process whose `main` NSO is loaded at `main_base`.
    #[must_use]
    pub fn new(
        program: Arc<CheatProgram>,
        main_base: GuestVAddr,
        page_table: &KPageTable,
        hid: Arc<HidSharedState>,
        cntfrq_hz: u32,
    ) -> Self {
        Self {
            program,
            bases: CheatRegionBases {
                main: main_base.get(),
                heap: page_table.heap_region().start.get(),
                alias: page_table.alias_region().start.get(),
                aslr: page_table.aslr_region().start.get(),
            },
            hid,
            vm: CheatVm::new(),
            period_ticks: u64::from(cntfrq_hz)
                .checked_div(CHEAT_RUNS_PER_SECOND)
                .unwrap_or(1)
                .max(1),
            next_tick: None,
        }
    }

    /// Runs the program once if its period elapsed at `now_tick`.
    ///
    /// Returns the executable ranges it wrote: the caller owes every core an instruction-cache
    /// invalidation for them.
    pub fn poll<P: MappingPublisher>(
        &mut self,
        now_tick: u64,
        page_table: &KPageTable,
        hle: &mut dyn GuestMemoryAccess,
        publisher: &mut P,
    ) -> Vec<(GuestVAddr, ByteLen)> {
        let due = *self
            .next_tick
            .get_or_insert_with(|| now_tick.saturating_add(self.period_ticks));
        if now_tick < due {
            return Vec::new();
        }
        // An idle jump may cross several periods: run once and restart the cadence from here.
        self.next_tick = Some(now_tick.saturating_add(self.period_ticks));
        let mut memory = SessionMemory {
            page_table,
            hle,
            publisher,
            code_writes: Vec::new(),
        };
        let keys = self.hid.take_npad_pressed();
        let counts = self
            .vm
            .run(&self.program.words, self.bases, keys, &mut memory);
        let s = &self.program.stats;
        for (counter, value) in [
            (&s.runs, 1),
            (&s.writes, counts.writes),
            (&s.rejected_reads, counts.rejected_reads),
            (&s.rejected_writes, counts.rejected_writes),
            (&s.unsupported, counts.unsupported),
            (&s.truncated_runs, u64::from(counts.truncated)),
        ] {
            let _ = counter.fetch_add(value, Ordering::Relaxed);
        }
        memory.code_writes
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    const BASES: CheatRegionBases = CheatRegionBases {
        main: 0x1000,
        heap: 0x2000,
        alias: 0x3000,
        aslr: 0x4000,
    };

    /// Sparse byte memory where only `0x1000..0x5000` is mapped.
    #[derive(Default)]
    struct Ram(BTreeMap<u64, u8>);

    impl Ram {
        fn mapped(addr: u64, len: usize) -> bool {
            addr >= 0x1000 && addr.saturating_add(u64::try_from(len).unwrap()) <= 0x5000
        }
        fn get(&mut self, addr: u64) -> u32 {
            let mut b = [0; 4];
            assert!(self.read(addr, &mut b));
            u32::from_le_bytes(b)
        }
        fn set(&mut self, addr: u64, value: u32) {
            assert!(self.write(addr, &value.to_le_bytes()));
        }
    }

    impl CheatHost for Ram {
        fn read(&mut self, addr: u64, dst: &mut [u8]) -> bool {
            if !Self::mapped(addr, dst.len()) {
                return false;
            }
            for (a, d) in (addr..).zip(dst) {
                *d = self.0.get(&a).copied().unwrap_or(0);
            }
            true
        }
        fn write(&mut self, addr: u64, src: &[u8]) -> bool {
            if !Self::mapped(addr, src.len()) {
                return false;
            }
            self.0.extend((addr..).zip(src.iter().copied()));
            true
        }
    }

    fn run_keys(text: &str, ram: &mut Ram, keys: u64) -> (CheatVm, RunCounts) {
        let (words, _) = parse_cheat_text(&format!("[t]\n{text}")).unwrap();
        let mut vm = CheatVm::new();
        let counts = vm.run(&words, BASES, keys, ram);
        (vm, counts)
    }

    fn run(text: &str, ram: &mut Ram) -> (CheatVm, RunCounts) {
        run_keys(text, ram, 0)
    }

    #[test]
    fn parser_puts_master_first_and_counts_only_filled_entries() {
        let text = "\u{feff}[a]\r\n11111111 22222222\r\n[empty]\r\n{m}\r\n33333333\r\n[b] 4444444455555555";
        let (words, entries) = parse_cheat_text(text).unwrap();
        assert_eq!(
            words,
            [
                0x3333_3333,
                0x1111_1111,
                0x2222_2222,
                0x4444_4444,
                0x5555_5555
            ]
        );
        assert_eq!(entries, 3);
    }

    #[test]
    fn parser_refuses_malformed_text_with_its_line() {
        let long = format!("[a]\n{}", "00000000 ".repeat(MAX_CHEAT_ENTRY_WORDS + 1));
        for (text, want) in [
            ("11111111", CheatParseError::WordOutsideEntry { line: 1 }),
            (
                "[a]\n1111",
                CheatParseError::UnexpectedCharacter { line: 2 },
            ),
            (
                "[a]\n\n# x",
                CheatParseError::UnexpectedCharacter { line: 3 },
            ),
            (
                "[a]\n1111é111",
                CheatParseError::UnexpectedCharacter { line: 2 },
            ),
            ("[a\n]", CheatParseError::BadEntryName { line: 1 }),
            ("[]", CheatParseError::BadEntryName { line: 1 }),
            (
                "{a}\n{b}",
                CheatParseError::DuplicateMasterEntry { line: 2 },
            ),
            (long.as_str(), CheatParseError::EntryTooLong { line: 2 }),
        ] {
            assert_eq!(parse_cheat_text(text), Err(want), "{text:.20}");
        }
    }

    #[test]
    fn program_capacity_is_shared_by_all_files() {
        let mut program = CheatProgram::default();
        let file = format!("[a]\n{}", "00000000 ".repeat(MAX_CHEAT_ENTRY_WORDS));
        for _ in 0..4 {
            program.append_text(&file).unwrap();
        }
        assert_eq!(
            program.append_text("[b]\n20000000"),
            Err(CheatParseError::ProgramTooLong)
        );
        assert_eq!((program.entries(), program.words.len()), (4, 0x400));
    }

    /// Same shape as a frame-rate mod: guard, table store through an offset register, then a
    /// pointer load that must be non-null before the final store.
    #[test]
    fn guarded_table_and_pointer_store_apply_once_and_wait_for_the_pointer() {
        let cheat = "14060000 00000100 0000003C\n400E0000 00000000 00000000\n\
                     040E0000 00000104 3F000000\n040E0000 00000100 0000003C\n20000000\n\
                     580F0000 00000200\nC086F400 00000000 00000000\n\
                     400D0000 00000000 0000003C\nC046D2F0 000001DC\n780F0000 000001DC\n\
                     640F0000 00000000 0000003C\n20000000\n20000000";
        let mut ram = Ram::default();
        let (_, first) = run(cheat, &mut ram);
        assert_eq!(ram.get(0x1100), 60);
        assert_eq!(ram.get(0x1104), 0x3F00_0000);
        assert_eq!((first.writes, first.rejected_writes), (2, 0));

        ram.set(0x1200, 0x2000);
        let (_, second) = run(cheat, &mut ram);
        assert_eq!(ram.get(0x21DC), 60);
        assert_eq!(second.writes, 1);
        let (_, third) = run(cheat, &mut ram);
        assert_eq!(third, RunCounts::default());
    }

    #[test]
    fn unmapped_addresses_read_zero_and_drop_the_write() {
        let mut ram = Ram::default();
        let (vm, counts) = run(
            "400F0000 00000000 00000007\n580FF000 00000001\n640E0000 00000000 00000001",
            &mut ram,
        );
        assert_eq!(vm.reg(15), 0);
        assert_eq!((counts.rejected_reads, counts.rejected_writes), (1, 1));
        assert!(ram.0.is_empty());
    }

    #[test]
    fn else_and_nested_blocks_skip_whole_instructions() {
        // The immediate 20000000 inside the skipped arm must not be taken for a block end.
        let body = "14050000 00000000 00000001\n04000000 00000010 20000000\n\
                    14050000 00000004 00000000\n21000000\n20000000\n\
                    04000000 00000014 00000002\n21000000\n04000000 00000018 00000003\n20000000\n\
                    04000000 0000001C 00000004";
        let mut ram = Ram::default();
        run(body, &mut ram);
        assert_eq!(
            [0x1010, 0x1014, 0x1018, 0x101C].map(|a| ram.get(a)),
            [0, 0, 3, 4]
        );
        let mut ram = Ram::default();
        ram.set(0x1000, 1);
        run(body, &mut ram);
        assert_eq!(
            [0x1010, 0x1014, 0x1018, 0x101C].map(|a| ram.get(a)),
            [0x2000_0000, 2, 0, 4]
        );
    }

    #[test]
    fn memory_conditions_follow_the_comparison_code() {
        for (cond, want) in [(1, [0, 0, 1]), (2, [0, 1, 1]), (3, [1, 0, 0])]
            .into_iter()
            .chain([
                (4, [1, 1, 0]),
                (5, [0, 1, 0]),
                (6, [1, 0, 1]),
                (7, [0, 0, 0]),
            ])
        {
            let got = [4, 5, 6].map(|value| {
                let mut ram = Ram::default();
                ram.set(0x1000, value);
                run(
                    &format!(
                        "140{cond}0000 00000000 00000005\n04000000 00000010 00000001\n20000000"
                    ),
                    &mut ram,
                );
                ram.get(0x1010)
            });
            assert_eq!(got, want, "condition {cond}");
        }
    }

    #[test]
    fn register_conditions_reach_every_operand_form() {
        // R1 = 7 is compared with a 7 found through each form; forms 0..=3 read memory.
        let setup = "40010000 00000000 00000007\n40020000 00000000 00000020\n\
                     40030000 00000000 00002000\n";
        for operand in [
            "C0451010 00000020",
            "C0451112",
            "C0451230 00000020",
            "C0451332",
            "C0451400 00000007",
            "C0451510",
        ] {
            let mut ram = Ram::default();
            ram.set(0x2020, 7);
            run(
                &format!("{setup}{operand}\n04000000 00000010 00000001\n20000000"),
                &mut ram,
            );
            assert_eq!(ram.get(0x1010), 1, "{operand}");
        }
        // The compared register is cut to the width.
        let mut ram = Ram::default();
        run(
            "40010000 00000001 00000007\n40020000 00000002 00000007\nC0451520\n04000000 00000010 00000001",
            &mut ram,
        );
        assert_eq!(ram.get(0x1010), 1);
    }

    #[test]
    fn keypress_block_needs_every_key() {
        for (keys, want) in [(0b11, 1), (0b01, 0), (0b111, 1)] {
            let mut ram = Ram::default();
            run_keys(
                "80000003\n04000000 00000000 00000001\n20000000",
                &mut ram,
                keys,
            );
            assert_eq!(ram.get(0x1000), want, "keys {keys:#b}");
        }
    }

    #[test]
    fn loop_repeats_with_an_incrementing_store() {
        let mut ram = Ram::default();
        let (vm, counts) = run(
            "40010000 00000000 00001000\n30000000 00000003\n64011000 00000000 00000009\n31000000",
            &mut ram,
        );
        assert_eq!(
            [0x1000, 0x1004, 0x1008, 0x100C].map(|a| ram.get(a)),
            [9, 9, 9, 0]
        );
        assert_eq!((vm.reg(1), vm.reg(0), counts.writes), (0x100C, 0, 3));
    }

    #[test]
    fn endless_loop_is_cut_and_reported() {
        let (_, counts) = run("30000000 00000000\n31000000", &mut Ram::default());
        assert!(counts.truncated);
    }

    #[test]
    fn arithmetic_covers_every_operation_and_cuts_to_width() {
        let regs = "40010000 00000000 0000000C\n40020000 00000000 00000002\n";
        for (kind, want) in [0xE, 0xA, 0x18, 0x30, 0x3, 0x0, 0xE, 0xFFFF_FFF3, 0xE, 0xC]
            .into_iter()
            .enumerate()
        {
            let (vm, _) = run(&format!("{regs}94{kind:X}31020"), &mut Ram::default());
            assert_eq!(vm.reg(3), want, "register form {kind}");
            if kind <= 4 {
                let (vm, _) = run(
                    &format!("{regs}7401{kind:X}000 00000002"),
                    &mut Ram::default(),
                );
                assert_eq!(vm.reg(1), want, "static form {kind}");
            }
        }
        let (vm, _) = run(
            "40010000 00000000 000000FF\n91031100 00000001\n98041100 00000001 00000000",
            &mut Ram::default(),
        );
        assert_eq!((vm.reg(3), vm.reg(4)), (0, 0x1_0000_00FF));
    }

    #[test]
    fn register_stores_reach_every_offset_form() {
        let setup = "40010000 00000000 AABBCCDD\n40020000 00000000 00001100\n\
                     40030000 00000000 00000008\n";
        for (op, at) in [
            ("A4120000", 0x1100),
            ("A4120130", 0x1108),
            ("A4120200 00000010", 0x1110),
            ("A4130310", 0x2008),
            ("A4120430 00000010", 0x4010),
            ("A4130520 00000010", 0x3018),
        ] {
            let mut ram = Ram::default();
            run(&format!("{setup}{op}"), &mut ram);
            assert_eq!(ram.get(at), 0xAABB_CCDD, "{op}");
        }
    }

    #[test]
    fn registers_save_restore_and_statics_outlive_the_run() {
        let (vm, _) = run(
            "40010000 00000000 00000005\nC1020110\nC1010030\nC1030200\nC1020020\nC1040200",
            &mut Ram::default(),
        );
        assert_eq!((vm.reg(1), vm.reg(3), vm.reg(4)), (0, 5, 0));
        let (vm, _) = run(
            "40010000 00000000 00000005\n40020000 00000000 00000006\nC2100006\nC2300006\nC2000002",
            &mut Ram::default(),
        );
        assert_eq!((vm.reg(1), vm.reg(2)), (5, 0));

        let (words, _) = parse_cheat_text("[t] 40010000 00000000 00000005 C3000801").unwrap();
        let mut vm = CheatVm::new();
        vm.run(&words, BASES, 0, &mut Ram::default());
        vm.run(&[], BASES, 0, &mut Ram::default());
        assert_eq!((vm.reg(1), vm.statics[0x80]), (0, 5));
    }

    #[test]
    fn unsupported_and_unknown_opcodes_are_told_apart() {
        let mut ram = Ram::default();
        let (_, counts) = run(
            "FF000000\nFF100000\nFFF40010 00000000\nFFF40410\n04000000 00000000 00000001",
            &mut ram,
        );
        assert_eq!((counts.unsupported, ram.get(0x1000)), (4, 1));
        // An unknown opcode ends the program, as does a truncated one.
        let (_, counts) = run("B0000000\n04000000 00000000 00000001", &mut ram);
        assert_eq!(counts, RunCounts::default());
        let (_, counts) = run("04000000 00000000", &mut ram);
        assert_eq!(counts.writes, 0);
    }
}
