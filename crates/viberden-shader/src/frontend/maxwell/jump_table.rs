//! Jump tables of `BRX`, the Maxwell branch to an address held in a register.
//!
//! The compiler keeps the addresses in a constant buffer and loads one with
//! `IMNMX index, last; SHL offset, index, 2; LDC reg, c[bank][offset + base]; BRX reg`. The targets
//! are needed to build the control flow, so the caller resolves the table before translation and
//! appends it to the code. That also makes the table part of the shader's content key: the same code
//! with another table is another shader.

use std::collections::BTreeMap;

use crate::contract::ShaderError;
use crate::frontend::maxwell::bundle::{DecodedWord, decode_bundles};
use crate::frontend::maxwell::decode::{MaxwellOpcode, decode_instruction};

/// Marks code followed by a resolved table. The bytes decode to no Maxwell instruction.
const TRAILER_MAGIC: u64 = 0x3130_5242_5852_4256;
const TRAILER_BYTES: usize = 16;
const MAX_TABLE_ENTRIES: u32 = 1024;

/// Constant-buffer words holding the table of one `BRX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JumpTable {
    /// Byte offset of the `BRX` in the code.
    pub branch_offset: u32,
    /// Register `BRX` reads, loaded with a table entry.
    pub register: u8,
    /// Constant buffer bank of the table.
    pub bank: u32,
    /// Byte offset of the first entry.
    pub byte_offset: u32,
    /// Number of 32-bit entries.
    pub entries: u32,
    /// What `BRX` adds to the entry, on top of the address of the next instruction.
    displacement: i64,
}

impl JumpTable {
    /// Code offset that `entry` branches to.
    pub(super) fn target(&self, entry: u32) -> Option<u32> {
        let target = i64::from(entry.cast_signed())
            .checked_add(i64::from(self.branch_offset))?
            .checked_add(8)?
            .checked_add(self.displacement)?;
        let target = u32::try_from(target).ok().filter(|t| t.is_multiple_of(8))?;
        // The first word of each bundle schedules the other three.
        Some(if target.is_multiple_of(32) {
            target.saturating_add(8)
        } else {
            target
        })
    }
}

fn field(raw: u64, shift: u32, bits: u32) -> u32 {
    let mask = (1_u64 << bits).saturating_sub(1);
    u32::try_from((raw >> shift) & mask).unwrap_or(0)
}

/// Last instruction before `end` that is a `wanted` writing `register`, with its index.
fn find_writer(
    words: &[DecodedWord],
    end: usize,
    register: u32,
    wanted: MaxwellOpcode,
) -> Option<(usize, u64)> {
    words
        .get(..end)?
        .iter()
        .enumerate()
        .rev()
        .find(|(_, word)| {
            field(word.raw, 0, 8) == register
                && decode_instruction(word.offset, word.raw)
                    .is_ok_and(|insn| insn.opcode == wanted)
        })
        .map(|(idx, word)| (idx, word.raw))
}

fn trace_table(words: &[DecodedWord], branch: usize) -> Option<JumpTable> {
    let brx = words.get(branch)?;
    let register = field(brx.raw, 8, 8);
    let (ldc_idx, ldc) = find_writer(words, branch, register, MaxwellOpcode::Ldc)?;
    let (is_b32, is_default_mode) = (field(ldc, 48, 3) == 4, field(ldc, 44, 2) == 0);
    if !is_b32 || !is_default_mode {
        return None;
    }
    let (shl_idx, shl) = find_writer(words, ldc_idx, field(ldc, 8, 8), MaxwellOpcode::ShlImm)?;
    let (_, clamp) = find_writer(words, shl_idx, field(shl, 8, 8), MaxwellOpcode::ImnmxImm)?;
    let is_negative = field(clamp, 56, 1) != 0;
    let entries = field(clamp, 20, 19).checked_add(1)?;
    if is_negative || entries > MAX_TABLE_ENTRIES {
        return None;
    }
    let displacement = i64::from(field(brx.raw, 20, 24).cast_signed() << 8 >> 8);
    Some(JumpTable {
        branch_offset: brx.offset,
        register: u8::try_from(register).ok()?,
        bank: field(ldc, 36, 5),
        byte_offset: field(ldc, 20, 16),
        entries,
        displacement,
    })
}

fn trace_tables(words: &[DecodedWord]) -> Vec<JumpTable> {
    words
        .iter()
        .enumerate()
        .filter(|(_, word)| {
            decode_instruction(word.offset, word.raw)
                .is_ok_and(|insn| insn.opcode == MaxwellOpcode::Brx)
        })
        .filter_map(|(idx, _)| trace_table(words, idx))
        .collect()
}

/// Resolves the jump tables `code` uses with `read_word(bank, byte_offset)` and appends them to
/// `shader`, the stream whose code part starts at `code_start`. Code without `BRX` is left alone.
pub fn attach_jump_tables<E>(
    shader: &mut Vec<u8>,
    code_start: usize,
    mut read_word: impl FnMut(u32, u32) -> Result<u32, E>,
) -> Result<(), E> {
    let code = shader.get(code_start..).unwrap_or_default();
    let has_brx = code
        .as_chunks::<8>()
        .0
        .iter()
        .any(|word| u64::from_le_bytes(*word) >> 52 == 0xE25);
    if !has_brx {
        return Ok(());
    }
    let Ok(words) = decode_bundles(code) else {
        return Ok(());
    };
    let mut entries = Vec::new();
    for table in trace_tables(&words) {
        for index in 0..table.entries {
            let offset = table.byte_offset.saturating_add(index.saturating_mul(4));
            entries.push(read_word(table.bank, offset)?);
        }
    }
    let count = u64::try_from(entries.len()).unwrap_or(u64::MAX);
    if !entries.len().is_multiple_of(2) {
        entries.push(0);
    }
    for entry in entries {
        shader.extend_from_slice(&entry.to_le_bytes());
    }
    shader.extend_from_slice(&count.to_le_bytes());
    shader.extend_from_slice(&TRAILER_MAGIC.to_le_bytes());
    Ok(())
}

/// Splits what [`attach_jump_tables`] appended from the code.
pub(super) fn split_jump_tables(code: &[u8]) -> (&[u8], Vec<u32>) {
    let split = || {
        let body_len = code.len().checked_sub(TRAILER_BYTES)?;
        let (body, trailer) = code.split_at_checked(body_len)?;
        let [count, magic] = trailer.as_chunks::<8>().0 else {
            return None;
        };
        if u64::from_le_bytes(*magic) != TRAILER_MAGIC {
            return None;
        }
        let count = usize::try_from(u64::from_le_bytes(*count)).ok()?;
        let padded = count.checked_next_multiple_of(2)?.checked_mul(4)?;
        let (code, table) = body.split_at_checked(body.len().checked_sub(padded)?)?;
        let entries = table.as_chunks::<4>().0.iter().take(count);
        Some((code, entries.map(|e| u32::from_le_bytes(*e)).collect()))
    };
    split().unwrap_or((code, Vec::new()))
}

/// Where one `BRX` can go: the register, and the instruction index each entry leads to.
#[derive(Debug, Clone)]
pub(super) struct IndirectBranch {
    pub(super) register: u8,
    pub(super) targets: Vec<(u32, usize)>,
}

/// Resolves every `BRX` of `words` whose table is in `entries`, keyed by its code offset.
pub(super) fn indirect_branches(
    words: &[DecodedWord],
    entries: &[u32],
    offset_to_idx: &BTreeMap<u32, usize>,
) -> Result<BTreeMap<u32, IndirectBranch>, ShaderError> {
    let mut branches = BTreeMap::new();
    if entries.is_empty() {
        return Ok(branches);
    }
    let mut rest = entries;
    for table in trace_tables(words) {
        let unsupported = |detail| ShaderError::UnsupportedFeature {
            offset: table.branch_offset,
            detail,
        };
        let len = usize::try_from(table.entries).unwrap_or(usize::MAX);
        let (mine, others) = rest
            .split_at_checked(len)
            .ok_or_else(|| unsupported("BRX jump table shorter than its index range"))?;
        rest = others;
        let mut targets = BTreeMap::new();
        for &entry in mine {
            let idx = table
                .target(entry)
                .and_then(|target| offset_to_idx.get(&target).copied())
                .ok_or_else(|| unsupported("BRX jump table entry is not an instruction"))?;
            targets.insert(entry, idx);
        }
        branches.insert(
            table.branch_offset,
            IndirectBranch {
                register: table.register,
                targets: targets.into_iter().collect(),
            },
        );
    }
    Ok(branches)
}
