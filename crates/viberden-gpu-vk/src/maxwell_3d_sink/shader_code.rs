//! Shader bytecode read from guest memory and its cache.

use std::sync::Arc;

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell3dConstBufferBinding, NativeRootTables,
};
use viberden_shader::frontend::ampere::{
    AMPERE_INSN_BYTES, AmpereInsn, AmpereOpKind, classify as classify_ampere,
};
use viberden_shader::frontend::maxwell::{MaxwellOpcode, decode_instruction};
use viberden_shader::{MAXWELL_HEADER_BYTES, MaxwellHeader, ShaderBytecodeDigest, ShaderStage};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::cbufs::{read_cbuf_word, read_native_root_table_word};
use super::dirty_ssbo::DirtySsboIndex;
use super::ranges::effective_mapping_epochs;
use super::texture_cache::{ArmedRegionEpochs, WritesSeen};
use crate::resident_surfaces::FxHashMap;

/// A `ShaderBytecode` and its hash.
type VerifiedShaderBytecode = (Arc<[u8]>, bool, Option<ShaderBytecodeDigest>, u64);

/// Shader bytecode, whether it has indirect branches, and its digest.
type ShaderBytecode = (Arc<[u8]>, bool, Option<ShaderBytecodeDigest>);

/// Maximum Maxwell SASS code bytes fetched after the 80-byte SPH header (`64 KiB`).
pub const MAX_SHADER_CODE_BYTES: u32 = 0x0004_0000;

/// Size of one Maxwell SASS bundle in bytes (1 scheduler word + 3 instruction words).
const SASS_BUNDLE_BYTES: u32 = 32;

/// Byte length of the Maxwell SPH header as `u64`.
const SPH_HEADER_BYTES_U64: u64 = 80;

pub(super) fn forward_branch_target(word_offset: u32, raw: u64) -> Option<u32> {
    if (raw & 0x20) != 0 {
        return None;
    }
    let raw_off = u32::try_from((raw >> 20) & 0x00FF_FFFF).ok()?;
    let signed_off = if (raw_off & 0x0080_0000) != 0 {
        i64::from(raw_off).saturating_sub(0x0100_0000)
    } else {
        i64::from(raw_off)
    };
    let next_pc = i64::from(word_offset).saturating_add(8);
    let target = next_pc.saturating_add(signed_off);
    if target > i64::from(word_offset) {
        let mut target_u32 = u32::try_from(target).ok()?;
        if target_u32.is_multiple_of(32) {
            target_u32 = target_u32.saturating_add(8);
        }
        Some(target_u32)
    } else {
        None
    }
}

/// `BRA` to itself, directly or through the scheduling word before it (`Vibeden` `shader_environment.cpp`).
const SELF_BRANCH: u64 = 0xE240_0FFF_FF00_000F;
const SELF_BRANCH_MASK: u64 = 0xFFFF_FFFF_FF70_FFFF;

/// Whether the GPU still owes some of these bytes to guest memory, so that reading them waits.
fn owes_part_of(va: u64, len: usize, bus: &dyn GpuMemoryBus) -> bool {
    let len = u64::try_from(len).unwrap_or(u64::MAX);
    bus.resolve_single_span_phys(GpuVAddr::new(va), ByteLen::new(len))
        .is_some_and(|phys| bus.owes_physical_range(phys, len))
}

/// Fetches raw 32-byte Maxwell `SM_53` SASS bundles from `code_va` up to [`MAX_SHADER_CODE_BYTES`],
/// stopping after an unconditional `EXIT` at or past all forward `BRA`/`PBK`/`SSY`/`PCNT`/`PRET`
/// targets (or if the next bundle is unmapped after a valid `EXIT` was seen).
pub(crate) fn fetch_maxwell_sass_bundles(
    code_va: GpuVAddr,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    if code_va.get() == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va: code_va,
            len: ByteLen::new(u64::from(SASS_BUNDLE_BYTES)),
        });
    }
    let mut out = Vec::with_capacity(256);
    let mut code_off: u32 = 0;
    let mut max_branch_target: u32 = 0;
    let mut saw_exit = false;
    let mut saw_brx = false;
    let mut reached_final_exit = false;
    let mut page_buf = [0u8; 4096];
    let step_usize = usize::try_from(SASS_BUNDLE_BYTES).unwrap_or(32);

    while code_off < MAX_SHADER_CODE_BYTES {
        let bundle_va =
            code_va
                .get()
                .checked_add(u64::from(code_off))
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: code_va,
                    len: ByteLen::new(u64::from(SASS_BUNDLE_BYTES)),
                })?;
        let max_rem = usize::try_from(MAX_SHADER_CODE_BYTES.saturating_sub(code_off)).unwrap_or(0);
        let page_rem = 4096usize.saturating_sub(usize::try_from(bundle_va & 4095).unwrap_or(0));
        let aligned_chunk = page_rem
            .min(max_rem)
            .checked_div(step_usize)
            .unwrap_or(0)
            .saturating_mul(step_usize);
        let mut desired_len = aligned_chunk
            .max(step_usize)
            .min(max_rem)
            .min(page_buf.len());
        // The program may end before bytes that the GPU has: only read what it needs up to there.
        if owes_part_of(bundle_va, desired_len, bus) {
            desired_len = step_usize;
        }
        let read_len = if let Some(chunk_slice) = page_buf.get_mut(..desired_len)
            && bus.read_gpu(GpuVAddr::new(bundle_va), chunk_slice).is_ok()
        {
            desired_len
        } else {
            let Some(single) = page_buf.get_mut(..step_usize) else {
                return Err(GpuExecError::InvalidSurface("maxwell3d_sass_bundle_bounds"));
            };
            match bus.read_gpu(GpuVAddr::new(bundle_va), single) {
                Ok(()) => step_usize,
                Err(GpuExecError::UnmappedGpuVa { .. }) if saw_exit => break,
                Err(e) => return Err(e),
            }
        };

        let mut local_off = 0usize;
        while local_off.saturating_add(step_usize) <= read_len {
            let Some(bundle) = page_buf.get(local_off..local_off.saturating_add(step_usize)) else {
                return Err(GpuExecError::InvalidSurface("maxwell3d_sass_bundle_bounds"));
            };
            out.extend_from_slice(bundle);

            for slot_idx in 0u32..3u32 {
                let slot_byte = slot_idx.saturating_add(1).saturating_mul(8);
                let word_off = code_off.saturating_add(slot_byte);
                let start = usize::try_from(slot_byte).unwrap_or(8);
                let end = start.saturating_add(8);
                let word_slice = bundle
                    .get(start..end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_sass_bundle_bounds"))?;
                let raw_arr: [u8; 8] = word_slice
                    .try_into()
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_sass_bundle_bounds"))?;
                let raw = u64::from_le_bytes(raw_arr);
                if let Ok(insn) = decode_instruction(word_off, raw) {
                    if matches!(
                        insn.opcode,
                        MaxwellOpcode::Bra
                            | MaxwellOpcode::Pbk
                            | MaxwellOpcode::Ssy
                            | MaxwellOpcode::Pcnt
                            | MaxwellOpcode::Pret
                    ) && !insn.pred.is_always_false()
                        && let Some(target) = forward_branch_target(word_off, raw)
                    {
                        max_branch_target = max_branch_target.max(target);
                    }
                    saw_brx |= insn.opcode == MaxwellOpcode::Brx;
                    // Where `BRX` goes is not known yet, so only the branch to itself that compilers put
                    // after the last instruction ends such a program.
                    if saw_brx && raw & SELF_BRANCH_MASK == SELF_BRANCH {
                        reached_final_exit = saw_exit;
                    }
                    if insn.opcode == MaxwellOpcode::Exit
                        && insn.pred.is_always_true()
                        && (raw & 0x1F) == 0x0F
                    {
                        saw_exit = true;
                        if word_off >= max_branch_target && !saw_brx {
                            reached_final_exit = true;
                        }
                    }
                }
            }

            code_off = code_off.saturating_add(SASS_BUNDLE_BYTES);
            local_off = local_off.saturating_add(step_usize);
            if reached_final_exit {
                break;
            }
        }

        if reached_final_exit {
            break;
        }
    }

    if !saw_exit {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_shader_missing_exit",
        ));
    }
    Ok(out)
}

/// Fetches an 80-byte Maxwell SPH header followed by 32-byte SASS bundles from `bus` up to
/// [`MAX_SHADER_CODE_BYTES`], stopping after an unconditional `EXIT` at or past all forward
/// `BRA`/`PBK`/`SSY`/`PCNT` targets (or if the next bundle is unmapped after a valid `EXIT` was
/// seen).
pub fn fetch_maxwell_shader_bytecode(
    gpu_va: GpuVAddr,
    expected_stage: ShaderStage,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    if gpu_va.get() == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va,
            len: ByteLen::new(SPH_HEADER_BYTES_U64),
        });
    }
    let mut header_bytes = [0u8; MAXWELL_HEADER_BYTES];
    bus.read_gpu(gpu_va, &mut header_bytes)?;
    let header = MaxwellHeader::parse(&header_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_shader_header"))?;
    if header.stage != expected_stage {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_shader_stage_mismatch",
        ));
    }
    let code_va =
        gpu_va
            .get()
            .checked_add(SPH_HEADER_BYTES_U64)
            .ok_or(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(u64::from(SASS_BUNDLE_BYTES)),
            })?;
    let code = fetch_maxwell_sass_bundles(GpuVAddr::new(code_va), bus)?;
    let mut out = Vec::with_capacity(MAXWELL_HEADER_BYTES.saturating_add(code.len()));
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&code);
    Ok(out)
}

/// Fetches raw 128-bit Ampere `SM_86`/`SM_87` SASS instructions from `code_va` up to
/// [`MAX_SHADER_CODE_BYTES`], stopping after an unconditional `EXIT` at or past all forward
/// `BRA`/`BSSY`/`CALL` targets (or if the next instruction is unmapped after a valid `EXIT`).
///
/// The compiler puts a branch to itself after the last instruction. It ends the programs whose last
/// block does not exit: the ones with subroutines after the main code and the ones that only have
/// predicated exits.
pub(crate) fn fetch_ampere_sass_instructions(
    code_va: GpuVAddr,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let insn_bytes_u32 = u32::try_from(AMPERE_INSN_BYTES).unwrap_or(16);
    if code_va.get() == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va: code_va,
            len: ByteLen::new(u64::from(insn_bytes_u32)),
        });
    }
    let mut out = Vec::with_capacity(256);
    let mut code_off: u32 = 0;
    let mut insn_idx: usize = 0;
    let mut max_branch_target_idx: usize = 0;
    let mut saw_exit = false;
    let mut saw_any_exit = false;
    let mut saw_brx = false;
    let mut reached_final_exit = false;
    let mut page_buf = [0u8; 4096];

    while code_off < MAX_SHADER_CODE_BYTES {
        let insn_va =
            code_va
                .get()
                .checked_add(u64::from(code_off))
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: code_va,
                    len: ByteLen::new(u64::from(insn_bytes_u32)),
                })?;
        let max_rem = usize::try_from(MAX_SHADER_CODE_BYTES.saturating_sub(code_off)).unwrap_or(0);
        let page_rem = 4096usize.saturating_sub(usize::try_from(insn_va & 4095).unwrap_or(0));
        let aligned_chunk =
            (page_rem.min(max_rem) / AMPERE_INSN_BYTES).saturating_mul(AMPERE_INSN_BYTES);
        let mut desired_len = aligned_chunk
            .max(AMPERE_INSN_BYTES)
            .min(max_rem)
            .min(page_buf.len());
        // The program may end before bytes that the GPU has: only read what it needs up to there.
        if owes_part_of(insn_va, desired_len, bus) {
            desired_len = AMPERE_INSN_BYTES;
        }
        let read_len = if let Some(chunk_slice) = page_buf.get_mut(..desired_len)
            && bus.read_gpu(GpuVAddr::new(insn_va), chunk_slice).is_ok()
        {
            desired_len
        } else {
            let Some(single) = page_buf.get_mut(..AMPERE_INSN_BYTES) else {
                return Err(GpuExecError::InvalidSurface("maxwell3d_sass_bundle_bounds"));
            };
            match bus.read_gpu(GpuVAddr::new(insn_va), single) {
                Ok(()) => AMPERE_INSN_BYTES,
                Err(GpuExecError::UnmappedGpuVa { .. }) if saw_exit => break,
                Err(e) => return Err(e),
            }
        };

        let mut local_off = 0usize;
        while local_off.saturating_add(AMPERE_INSN_BYTES) <= read_len {
            let Some(raw) = page_buf
                .get(local_off..local_off.saturating_add(AMPERE_INSN_BYTES))
                .and_then(|s| <[u8; AMPERE_INSN_BYTES]>::try_from(s).ok())
            else {
                return Err(GpuExecError::InvalidSurface("maxwell3d_sass_bundle_bounds"));
            };
            out.extend_from_slice(&raw);

            let w0 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            let w1 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
            let w2 = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
            let w3 = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
            let insn = AmpereInsn {
                offset: code_off,
                words: [w0, w1, w2, w3],
            };
            let guard = insn.guard();
            if !guard.is_always_false() {
                let info = classify_ampere(insn.op12());
                match info.kind {
                    AmpereOpKind::Bra | AmpereOpKind::Bssy | AmpereOpKind::Call => {
                        if let Some(target_idx) = insn.branch_target(insn_idx) {
                            if info.kind == AmpereOpKind::Bra
                                && (saw_brx || insn_idx >= max_branch_target_idx)
                                && target_idx == insn_idx
                                && guard.is_always_true()
                                && insn.second_pred().is_always_true()
                            {
                                reached_final_exit = saw_any_exit;
                            } else if target_idx > insn_idx {
                                max_branch_target_idx = max_branch_target_idx.max(target_idx);
                            }
                        }
                    }
                    AmpereOpKind::Brx => {
                        saw_brx = true;
                    }
                    AmpereOpKind::Exit
                        if !(guard.is_always_true() && insn.second_pred().is_always_true()) =>
                    {
                        saw_any_exit = true;
                    }
                    AmpereOpKind::Exit => {
                        saw_exit = true;
                        saw_any_exit = true;
                        if insn_idx >= max_branch_target_idx && !saw_brx {
                            reached_final_exit = true;
                        }
                    }
                    _ => {}
                }
            }

            code_off = code_off.saturating_add(insn_bytes_u32);
            insn_idx = insn_idx.saturating_add(1);
            local_off = local_off.saturating_add(AMPERE_INSN_BYTES);
            if reached_final_exit {
                break;
            }
        }

        if reached_final_exit {
            break;
        }
    }

    if !saw_exit && !reached_final_exit {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_shader_missing_exit",
        ));
    }
    Ok(out)
}

/// Ampere graphics SPH header size in guest GPU memory (`128` bytes = `0x80`: 80-byte SPH + 48-byte extension).
const AMPERE_SPH_HEADER_BYTES_U64: u64 = 128;

/// Fetches a 128-byte Ampere SPH header (keeping its 80-byte `MaxwellHeader` prefix) followed by
/// 128-bit Ampere `SM_86`/`SM_87` SASS instructions starting at `gpu_va + 0x80`.
pub fn fetch_ampere_shader_bytecode(
    gpu_va: GpuVAddr,
    expected_stage: ShaderStage,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    if gpu_va.get() == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va,
            len: ByteLen::new(AMPERE_SPH_HEADER_BYTES_U64),
        });
    }
    let mut header_bytes = [0u8; MAXWELL_HEADER_BYTES];
    bus.read_gpu(gpu_va, &mut header_bytes)?;
    let header = MaxwellHeader::parse(&header_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_shader_header"))?;
    if header.stage != expected_stage {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_shader_stage_mismatch",
        ));
    }
    let code_va = gpu_va
        .get()
        .checked_add(AMPERE_SPH_HEADER_BYTES_U64)
        .ok_or(GpuExecError::UnmappedGpuVa {
            gpu_va,
            len: ByteLen::new(u64::try_from(AMPERE_INSN_BYTES).unwrap_or(16)),
        })?;
    let code = fetch_ampere_sass_instructions(GpuVAddr::new(code_va), bus)?;
    let mut out = Vec::with_capacity(MAXWELL_HEADER_BYTES.saturating_add(code.len()));
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&code);
    Ok(out)
}

const MAX_SHADER_BYTECODE_CACHE_ENTRIES: usize = 16_384;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ShaderBytecodeCacheKey {
    gpu_va: u64,
    /// `0..=4` graphics stages (`ShaderStage`), `255` raw compute SASS without SPH header.
    stage_tag: u8,
    is_ampere: bool,
}

/// `(bank, bound_cbuf, read_va, read_len, region_write_epoch)`.
type CbufDependency = (u32, Maxwell3dConstBufferBinding, GpuVAddr, ByteLen, u64);

struct CachedBrxVariant {
    bytecode: Arc<[u8]>,
    digest: Option<ShaderBytecodeDigest>,
    code_hash: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    global_write_epoch: Option<u64>,
    /// `None` if nobody tells when the memory of the words changes.
    cbuf_deps: Option<Vec<CbufDependency>>,
    /// `(root_bank, byte_offset, word_value)`.
    root_deps: Vec<(u32, u32, u32)>,
    table_words: Vec<TableWords>,
}

/// Words of a jump table that follow each other in a constant buffer.
struct TableWords {
    bank: u32,
    offset: u32,
    bytes: Vec<u8>,
}

impl TableWords {
    /// Adds the next word that was read.
    fn note(tables: &mut Vec<Self>, bank: u32, offset: u32, word: u32) {
        let end = |t: &Self| u32::try_from(t.bytes.len()).ok()?.checked_add(t.offset);
        match tables.last_mut() {
            Some(last) if last.bank == bank && end(last) == Some(offset) => {
                last.bytes.extend_from_slice(&word.to_le_bytes());
            }
            _ => tables.push(Self {
                bank,
                offset,
                bytes: word.to_le_bytes().to_vec(),
            }),
        }
    }

    /// Whether the constant buffers that are bound now have the same words there.
    fn are_bound(
        &self,
        stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
        scratch: &mut Vec<u8>,
        bus: &mut dyn GpuMemoryBus,
    ) -> bool {
        let len = self.bytes.len();
        let start = usize::try_from(self.bank)
            .ok()
            .and_then(|bank| stage_cbufs.get(bank).copied().flatten())
            .filter(|cb| {
                u32::try_from(len)
                    .ok()
                    .and_then(|len| self.offset.checked_add(len))
                    .is_some_and(|end| end <= cb.size)
            })
            .and_then(|cb| (cb.address).checked_add(ByteLen::new(u64::from(self.offset))));
        let Some(start) = start else {
            return false;
        };
        scratch.clear();
        scratch.resize(len, 0);
        bus.read_gpu(start, scratch).is_ok() && *scratch == self.bytes
    }
}

struct CachedShaderBytecode {
    bytecode: Arc<[u8]>,
    digest: Option<ShaderBytecodeDigest>,
    code_hash: u64,
    guest_byte_len: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    last_raw_gmmu: Option<u64>,
    last_raw_host: Option<u64>,
    global_write_epoch: Option<u64>,
    armed_invalidation_epoch: Option<u64>,
    region_epochs: ArmedRegionEpochs,
    region_write_epoch: u64,
    page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    phys_meta: Option<(u64, u64, [u64; super::image_writes::PHYS_MASK_WORDS])>,
    phys_ranges_cached: Vec<(u64, u64)>,
    phys_index_wide: bool,
    has_brx: bool,
    brx_variants: Vec<CachedBrxVariant>,
}

fn ampere_code_has_brx(code: &[u8]) -> bool {
    code.as_chunks::<AMPERE_INSN_BYTES>().0.iter().any(|chunk| {
        let op12 = u32::from(u16::from_le_bytes([chunk[0], chunk[1]]) & 0x0FFF);
        matches!(op12, 0x949 | 0x958)
    })
}

fn maxwell_code_has_brx(code: &[u8]) -> bool {
    let mut off = 0u32;
    for bundle in code.as_chunks::<32>().0 {
        for slot_idx in 0u32..3u32 {
            let slot_byte = slot_idx.saturating_add(1).saturating_mul(8);
            let start = usize::try_from(slot_byte).unwrap_or(8);
            if let Some(raw_arr) = bundle
                .get(start..start.saturating_add(8))
                .and_then(|s| <[u8; 8]>::try_from(s).ok())
                && let Ok(insn) =
                    decode_instruction(off.saturating_add(slot_byte), u64::from_le_bytes(raw_arr))
                && insn.opcode == MaxwellOpcode::Brx
            {
                return true;
            }
        }
        off = off.saturating_add(SASS_BUNDLE_BYTES);
    }
    false
}

/// Epoch-validated cache of raw shader bytecode fetched from guest GPU memory.
#[derive(Default)]
pub(crate) struct ShaderBytecodeCache {
    entries: FxHashMap<ShaderBytecodeCacheKey, CachedShaderBytecode>,
    phys_index: super::image_writes::PhysChunkIndex<ShaderBytecodeCacheKey>,
    inval_scratch: Vec<ShaderBytecodeCacheKey>,
    scratch: Vec<u8>,
}

/// The vertex and the fragment shader of a draw with the jump tables they were translated with. The
/// one that has none is `None`.
pub(super) type ShadersWithTables = [Option<Arc<[u8]>>; 2];

impl ShaderBytecodeCache {
    fn stage_tag(stage: ShaderStage) -> u8 {
        match stage {
            ShaderStage::Vertex => 0,
            ShaderStage::TessControl => 1,
            ShaderStage::TessEval => 2,
            ShaderStage::Geometry => 3,
            ShaderStage::Fragment => 4,
            ShaderStage::Compute => 5,
            ShaderStage::Task => 6,
            ShaderStage::Mesh => 7,
        }
    }

    /// Monotonic counter bumped whenever a shader entry is inserted into `phys_index`.
    #[inline]
    pub(super) fn phys_insert_gen(&self) -> u64 {
        self.phys_index.insert_gen()
    }

    /// Evicts any cached shader bytecode whose physical pages overlap `sorted_pa_len`
    /// (`docs/architecture.md` §5.4 Rule 2). Returns `true` when at least one entry was evicted.
    pub(super) fn invalidate_phys_ranges(
        &mut self,
        sorted_pa_len: &[(u64, u64)],
        mask: (u64, u64, [u64; super::image_writes::PHYS_MASK_WORDS]),
    ) -> bool {
        if sorted_pa_len.is_empty() || self.entries.is_empty() {
            return false;
        }
        let mut candidates = std::mem::take(&mut self.inval_scratch);
        self.phys_index
            .collect_candidates(sorted_pa_len, mask, &mut candidates);
        if candidates.is_empty() {
            self.inval_scratch = candidates;
            return false;
        }
        candidates.sort_unstable_by_key(|k| (k.gpu_va, k.stage_tag, k.is_ampere));
        candidates.dedup();
        let mut to_remove = Vec::new();
        for &key in &candidates {
            let Some(entry) = self.entries.get(&key) else {
                continue;
            };
            if let Some(em) = entry.phys_meta
                && !super::image_writes::phys_masks_overlap(em, mask)
            {
                continue;
            }
            let hit = if !entry.page_stamps.is_empty() {
                entry.page_stamps.iter().any(|&(pg, _)| {
                    let pa0 = pg.get() << 12;
                    let pa1 = pa0.saturating_add(0x1000);
                    super::image_writes::sorted_ranges_overlap(sorted_pa_len, pa0, pa1)
                })
            } else if !entry.phys_ranges_cached.is_empty() {
                entry.phys_ranges_cached.iter().any(|&(pa, len)| {
                    super::image_writes::sorted_ranges_overlap(
                        sorted_pa_len,
                        pa,
                        pa.saturating_add(len),
                    )
                })
            } else {
                true
            };
            if hit {
                to_remove.push(key);
            }
        }
        candidates.clear();
        self.inval_scratch = candidates;
        if to_remove.is_empty() {
            return false;
        }
        for key in to_remove {
            if let Some(old) = self.entries.remove(&key) {
                self.phys_index
                    .remove_ranges(key, &old.phys_ranges_cached, old.phys_index_wide);
            }
        }
        true
    }

    /// Length of a program that is kept, the count of writes to its part of memory, and whether it
    /// has jump tables.
    pub(super) fn cached_meta(
        &self,
        gpu_va: GpuVAddr,
        expected_stage: ShaderStage,
        is_ampere: bool,
    ) -> Option<(u64, u64, bool)> {
        let entry = self.kept(gpu_va, expected_stage, is_ampere)?;
        Some((
            entry.guest_byte_len,
            entry.region_write_epoch,
            entry.has_brx,
        ))
    }

    /// The pages of a program that is kept, watched for writes since it was read. None when that is
    /// over: whoever watches them only now cannot tell which program they have. The program is
    /// forgotten then, and the next draw reads what is there.
    pub(super) fn watched_pages(
        &mut self,
        gpu_va: GpuVAddr,
        expected_stage: ShaderStage,
        is_ampere: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Arc<[(PageIndex, ContentEpoch)]> {
        let Some(entry) = self.kept(gpu_va, expected_stage, is_ampere) else {
            return super::worker::empty_page_stamps();
        };
        let len = ByteLen::new(entry.guest_byte_len);
        let pages = Arc::clone(&entry.page_stamps);
        if pages.is_empty() || bus.validate_gpu_page_epochs_for_range(gpu_va, len, &pages) {
            return pages;
        }
        self.drop_entry(Self::key(gpu_va, expected_stage, is_ampere));
        super::worker::empty_page_stamps()
    }

    fn key(gpu_va: GpuVAddr, stage: ShaderStage, is_ampere: bool) -> ShaderBytecodeCacheKey {
        ShaderBytecodeCacheKey {
            gpu_va: gpu_va.get(),
            stage_tag: Self::stage_tag(stage),
            is_ampere,
        }
    }

    fn drop_entry(&mut self, key: ShaderBytecodeCacheKey) {
        if let Some(old) = self.entries.remove(&key) {
            self.phys_index
                .remove_ranges(key, &old.phys_ranges_cached, old.phys_index_wide);
        }
    }

    fn kept(
        &self,
        gpu_va: GpuVAddr,
        expected_stage: ShaderStage,
        is_ampere: bool,
    ) -> Option<&CachedShaderBytecode> {
        (self.entries).get(&Self::key(gpu_va, expected_stage, is_ampere))
    }

    #[cfg(test)]
    pub(super) fn forget(&mut self, gpu_va: u64) {
        let keys: Vec<ShaderBytecodeCacheKey> = self
            .entries
            .keys()
            .copied()
            .filter(|k| k.gpu_va == gpu_va)
            .collect();
        for key in keys {
            self.drop_entry(key);
        }
    }

    /// The shader that is still in memory. One that may not be is forgotten, with its variants:
    /// what replaces it may be impossible to keep, and would not take its place.
    fn lookup_valid(
        &mut self,
        key: ShaderBytecodeCacheKey,
        gpu_va: GpuVAddr,
        bus: &dyn GpuMemoryBus,
    ) -> Option<VerifiedShaderBytecode> {
        let found = self.find_valid(key, gpu_va, bus);
        if found.is_none() {
            self.drop_entry(key);
        }
        found
    }

    fn find_valid(
        &mut self,
        key: ShaderBytecodeCacheKey,
        gpu_va: GpuVAddr,
        bus: &dyn GpuMemoryBus,
    ) -> Option<VerifiedShaderBytecode> {
        let entry = self.entries.get_mut(&key)?;
        let ep = bus.bus_epoch_snapshot(false);
        let cur_global = ep.global;
        let cur_armed = ep.armed;
        let mapping_changed = if ep.gmmu_raw.is_some()
            && ep.gmmu_raw == entry.last_raw_gmmu
            && ep.host_raw == entry.last_raw_host
        {
            false
        } else {
            let (cur_gmmu, host_epoch) = effective_mapping_epochs(bus);
            let gmmu_gen = cur_gmmu?;
            let changed = entry.gmmu_gen != gmmu_gen || entry.host_epoch != host_epoch;
            if !changed {
                entry.last_raw_gmmu = ep.gmmu_raw;
                entry.last_raw_host = ep.host_raw;
            }
            changed
        };
        if !mapping_changed {
            if (entry.global_write_epoch.is_some() && entry.global_write_epoch == cur_global)
                || (entry.armed_invalidation_epoch.is_some()
                    && entry.armed_invalidation_epoch == cur_armed)
            {
                return Some((
                    Arc::clone(&entry.bytecode),
                    entry.has_brx,
                    entry.digest,
                    entry.code_hash,
                ));
            }
            if !entry.region_epochs.is_empty() && entry.region_epochs.is_valid(bus) {
                if entry.armed_invalidation_epoch.is_some() && cur_armed.is_some() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                entry.global_write_epoch = cur_global;
                return Some((
                    Arc::clone(&entry.bytecode),
                    entry.has_brx,
                    entry.digest,
                    entry.code_hash,
                ));
            }
            let len = ByteLen::new(entry.guest_byte_len);
            let cur_region = bus.region_write_epoch_for_gpu_range(gpu_va, len);
            if cur_region == Some(entry.region_write_epoch) {
                entry.global_write_epoch = cur_global;
                return Some((
                    Arc::clone(&entry.bytecode),
                    entry.has_brx,
                    entry.digest,
                    entry.code_hash,
                ));
            }
            let writes_seen = WritesSeen::now(bus);
            let pre_armed = bus.armed_invalidation_epoch();
            if !entry.page_stamps.is_empty() && bus.validate_gpu_page_epochs(&entry.page_stamps) {
                if let Some(reg_ep) = cur_region {
                    entry.region_write_epoch = reg_ep;
                }
                if entry.region_epochs.is_empty() {
                    entry.region_epochs = ArmedRegionEpochs::capture(bus, &entry.page_stamps)
                        .read_since(writes_seen, bus);
                } else {
                    entry.region_epochs.follow(writes_seen, bus);
                }
                if pre_armed.is_some() {
                    entry.armed_invalidation_epoch = pre_armed;
                }
                entry.global_write_epoch = cur_global;
                return Some((
                    Arc::clone(&entry.bytecode),
                    entry.has_brx,
                    entry.digest,
                    entry.code_hash,
                ));
            }
            return None;
        }
        let (cur_gmmu, host_epoch) = effective_mapping_epochs(bus);
        let gmmu_gen = cur_gmmu?;
        let len = ByteLen::new(entry.guest_byte_len);
        // Read before the pages are looked at: a write from then on moves it again.
        let writes_seen = WritesSeen::now(bus);
        let pre_armed = bus.armed_invalidation_epoch();
        let cur_region = bus.region_write_epoch_for_gpu_range(gpu_va, len);
        if !entry.page_stamps.is_empty()
            && bus.validate_gpu_page_epochs_for_range(gpu_va, len, &entry.page_stamps)
        {
            entry.gmmu_gen = gmmu_gen;
            entry.host_epoch = host_epoch;
            entry.last_raw_gmmu = ep.gmmu_raw;
            entry.last_raw_host = ep.host_raw;
            if let Some(reg_ep) = cur_region {
                entry.region_write_epoch = reg_ep;
            }
            if entry.region_epochs.is_empty() {
                entry.region_epochs = ArmedRegionEpochs::capture(bus, &entry.page_stamps)
                    .read_since(writes_seen, bus);
            } else {
                entry.region_epochs.follow(writes_seen, bus);
            }
            if pre_armed.is_some() {
                entry.armed_invalidation_epoch = pre_armed;
            }
            entry.global_write_epoch = cur_global;
            return Some((
                Arc::clone(&entry.bytecode),
                entry.has_brx,
                entry.digest,
                entry.code_hash,
            ));
        }
        None
    }

    /// Keeps the program that `read` gave, unless memory has another one once its pages are
    /// watched. The mappings are those of `before` it was read.
    #[expect(
        clippy::too_many_arguments,
        reason = "stores cached shader bytecode, precomputed digest, and page-coherence epochs"
    )]
    fn store(
        &mut self,
        key: ShaderBytecodeCacheKey,
        gpu_va: GpuVAddr,
        guest_byte_len: u64,
        bytecode: Arc<[u8]>,
        digest: Option<ShaderBytecodeDigest>,
        code_hash: u64,
        has_brx: bool,
        mappings_before_read: (Option<u64>, Option<u64>),
        read: impl FnOnce(&mut dyn GpuMemoryBus) -> Result<Vec<u8>, GpuExecError>,
        bus: &mut dyn GpuMemoryBus,
    ) {
        let (Some(gmmu_gen), host_epoch) = mappings_before_read else {
            return;
        };
        let len = ByteLen::new(guest_byte_len);
        // Read before the pages are watched: a store is told of and ends the watch before it is
        // done, so that the program may still look the same below.
        let global_write_epoch = bus.global_write_epoch();
        let Some(region_write_epoch) = bus.region_write_epoch_for_gpu_range(gpu_va, len) else {
            return;
        };
        let _arm_site =
            super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_SHADER);
        let page_stamps: Arc<[(PageIndex, ContentEpoch)]> = bus
            .arm_ro_gpu_range(gpu_va, len)
            .ok()
            .flatten()
            .map_or_else(super::worker::empty_page_stamps, Arc::from);
        // Capture armed epochs AFTER arming RO and BEFORE re-reading bytecode: if `read(bus)`
        // matches `bytecode`, any write after the snapshot must invalidate an armed page and bump
        // `armed_invalidation_epoch` / `region_epochs`.
        let writes_seen = WritesSeen::now(bus);
        let pre_verify_armed = bus.armed_invalidation_epoch();
        // Under fastmem (`armed_invalidation_epoch().is_some()`), CPU writes to unarmed/Volatile
        // pages bypass `write_epoch` and `region_write_epochs`. Never cache an unarmed shader.
        if pre_verify_armed.is_some() && page_stamps.is_empty() {
            return;
        }
        // Nothing tells of a store to a page that is not watched yet.
        if !read(bus).is_ok_and(|now| *now == *bytecode) {
            return;
        }
        let region_epochs = if page_stamps.is_empty() {
            ArmedRegionEpochs::NONE
        } else {
            ArmedRegionEpochs::capture(bus, &page_stamps).read_since(writes_seen, bus)
        };
        let armed_invalidation_epoch = (!page_stamps.is_empty()).then_some(pre_verify_armed).flatten();
        let mut phys_ranges_cached = Vec::new();
        let phys_meta = if page_stamps.is_empty() {
            let mut tmp = Vec::new();
            let ok = bus
                .resolve_gpu_physical_ranges(gpu_va, len, &mut tmp)
                .ok()
                .as_ref()
                .is_some_and(|()| !tmp.is_empty());
            if ok {
                super::image_writes::coalesce_pa_len_ranges(&mut tmp);
                let pm = super::image_writes::phys_mask_for_ranges(&tmp);
                phys_ranges_cached = tmp;
                Some(pm)
            } else {
                None
            }
        } else {
            for &(pg, _) in page_stamps.iter() {
                phys_ranges_cached.push((pg.get() << 12, 0x1000));
            }
            super::image_writes::coalesce_pa_len_ranges(&mut phys_ranges_cached);
            Some(super::image_writes::phys_mask_for_pages(&page_stamps))
        };
        if self.entries.len() >= MAX_SHADER_BYTECODE_CACHE_ENTRIES
            && !self.entries.contains_key(&key)
        {
            self.entries.clear();
            self.phys_index.clear();
        }
        if let Some(old) = self.entries.remove(&key) {
            self.phys_index
                .remove_ranges(key, &old.phys_ranges_cached, old.phys_index_wide);
        }
        let phys_index_wide = self.phys_index.insert_ranges(key, &phys_ranges_cached);
        self.entries.insert(
            key,
            CachedShaderBytecode {
                bytecode,
                digest,
                code_hash,
                guest_byte_len,
                gmmu_gen,
                host_epoch,
                last_raw_gmmu: None,
                last_raw_host: None,
                global_write_epoch,
                armed_invalidation_epoch,
                region_epochs,
                region_write_epoch,
                page_stamps,
                phys_meta,
                phys_ranges_cached,
                phys_index_wide,
                has_brx,
                brx_variants: Vec::new(),
            },
        );
    }

    /// Fetches a graphics shader's bytecode and precomputed digest, attaching and caching
    /// `BRX` jump tables keyed by the exact constant-buffer spans and `NativeRootTables` words
    /// read so `BRX` shaders hit the translation cache via `Arc::ptr_eq` with zero clone/hash/memcmp.
    #[expect(
        clippy::too_many_arguments,
        reason = "validates base shader and caches BRX jump-table attachments against cbuf/root deps"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "resolves the jump table variants of a shader and caches each one"
    )]
    pub(super) fn fetch_graphics_with_jump_tables(
        &mut self,
        gpu_va: GpuVAddr,
        expected_stage: ShaderStage,
        is_ampere: bool,
        stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
        root_tables: Option<&NativeRootTables>,
        dirty_ssbos: &DirtySsboIndex,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(Arc<[u8]>, Option<ShaderBytecodeDigest>), GpuExecError> {
        let key = ShaderBytecodeCacheKey {
            gpu_va: gpu_va.get(),
            stage_tag: Self::stage_tag(expected_stage),
            is_ampere,
        };
        let (base_arc, has_brx, base_digest) =
            self.fetch_graphics(gpu_va, expected_stage, is_ampere, bus)?;
        if !has_brx {
            return Ok((base_arc, base_digest));
        }
        let (cur_gmmu, cur_host) = effective_mapping_epochs(bus);
        let cur_global = bus.global_write_epoch();
        if let (Some(gmmu_gen), Some(entry)) = (cur_gmmu, self.entries.get_mut(&key)) {
            let mut hit_idx = None;
            for (vi, v) in entry.brx_variants.iter_mut().enumerate() {
                let Some(cbuf_deps) = &v.cbuf_deps else {
                    continue;
                };
                if v.gmmu_gen != gmmu_gen || v.host_epoch != cur_host {
                    continue;
                }
                let roots_ok = v.root_deps.iter().all(|&(bank, off, expected)| {
                    root_tables.map_or(0, |rt| rt.read(bank, off)) == expected
                });
                if !roots_ok {
                    continue;
                }
                let bindings_ok = cbuf_deps.iter().all(|&(bank, expected, _, _, _)| {
                    usize::try_from(bank)
                        .ok()
                        .and_then(|i| stage_cbufs.get(i).copied().flatten())
                        == Some(expected)
                });
                if !bindings_ok {
                    continue;
                }
                let any_dirty_ssbo = cbuf_deps
                    .iter()
                    .any(|&(_, _, va, len, _)| dirty_ssbos.overlaps_va(va.get(), len.get()));
                if any_dirty_ssbo {
                    continue;
                }
                let mem_ok = if cbuf_deps.is_empty()
                    || (v.global_write_epoch.is_some() && v.global_write_epoch == cur_global)
                {
                    true
                } else {
                    let ok = cbuf_deps.iter().all(|&(_, _, va, len, ep)| {
                        bus.region_write_epoch_for_gpu_range(va, len) == Some(ep)
                    });
                    if ok {
                        v.global_write_epoch = cur_global;
                    }
                    ok
                };
                if mem_ok {
                    hit_idx = Some(vi);
                    break;
                }
            }
            // The games put the constants of each draw somewhere else, but the tables stay the same.
            let hit_idx = hit_idx.or_else(|| {
                entry.brx_variants.iter().position(|v| {
                    let same_roots = v.root_deps.iter().all(|&(bank, off, expected)| {
                        root_tables.map_or(0, |rt| rt.read(bank, off)) == expected
                    });
                    same_roots
                        && (v.table_words.iter())
                            .all(|words| words.are_bound(stage_cbufs, &mut self.scratch, bus))
                })
            });
            if let Some(vi) = hit_idx {
                if vi > 0 {
                    let v = entry.brx_variants.remove(vi);
                    entry.brx_variants.insert(0, v);
                }
                if let Some(v) = entry.brx_variants.first() {
                    return Ok((Arc::clone(&v.bytecode), v.digest));
                }
            }
        }

        // Miss: attach jump tables once while recording exact cbuf/root-table dependencies.
        let mut buf = base_arc.to_vec();
        let mut raw_cbuf_spans: Vec<(u32, Maxwell3dConstBufferBinding, u64, u64)> = Vec::new();
        let mut root_deps: Vec<(u32, u32, u32)> = Vec::new();
        let mut table_words = Vec::new();
        {
            let mut read_word = |bank: u32, offset: u32| -> Result<u32, GpuExecError> {
                if is_ampere && NativeRootTables::is_bank(bank) {
                    let w = read_native_root_table_word(
                        root_tables,
                        bank,
                        offset,
                        "maxwell3d_jump_table_oob",
                    )?;
                    if !root_deps.iter().any(|&(b, o, _)| b == bank && o == offset) {
                        root_deps.push((bank, offset, w));
                    }
                    return Ok(w);
                }
                let cb = usize::try_from(bank)
                    .ok()
                    .and_then(|i| stage_cbufs.get(i).copied().flatten())
                    .ok_or(GpuExecError::InvalidSurface(
                        "maxwell3d_missing_jump_table_cbuf",
                    ))?;
                let w = read_cbuf_word(&cb, offset, "maxwell3d_jump_table_oob", bus)?;
                let va_start = cb.address.get().saturating_add(u64::from(offset));
                let va_end = va_start.saturating_add(4);
                if let Some(slot) = raw_cbuf_spans
                    .iter_mut()
                    .find(|(b, c, _, _)| *b == bank && *c == cb)
                {
                    slot.2 = slot.2.min(va_start);
                    slot.3 = slot.3.max(va_end);
                } else {
                    raw_cbuf_spans.push((bank, cb, va_start, va_end));
                }
                TableWords::note(&mut table_words, bank, offset, w);
                Ok(w)
            };
            if is_ampere {
                viberden_shader::attach_ampere_jump_tables(
                    &mut buf,
                    MAXWELL_HEADER_BYTES,
                    &mut read_word,
                )?;
            } else {
                viberden_shader::frontend::maxwell::attach_jump_tables(
                    &mut buf,
                    MAXWELL_HEADER_BYTES,
                    &mut read_word,
                )?;
            }
        }
        let digest = MaxwellHeader::parse(&buf).ok().and_then(|header| {
            buf.get(MAXWELL_HEADER_BYTES..)
                .map(|code| ShaderBytecodeDigest::compute(code, header.stage, &header.raw))
        });
        let arc: Arc<[u8]> = Arc::from(buf);
        if let (Some(gmmu_gen), Some(entry)) = (cur_gmmu, self.entries.get_mut(&key)) {
            let mut cbuf_deps = Vec::with_capacity(raw_cbuf_spans.len());
            let mut deps_ok = true;
            let global_write_epoch = bus.global_write_epoch();
            let require_armed = bus.armed_invalidation_epoch().is_some();
            for (bank, cb, va_start, va_end) in raw_cbuf_spans {
                let va = GpuVAddr::new(va_start);
                let len = ByteLen::new(va_end.saturating_sub(va_start).max(4));
                if dirty_ssbos.overlaps_va(va.get(), len.get()) {
                    deps_ok = false;
                    break;
                }
                // Read before the pages are watched, like those of a program.
                let Some(ep) = bus.region_write_epoch_for_gpu_range(va, len) else {
                    deps_ok = false;
                    break;
                };
                if require_armed {
                    let _arm_site = super::ssbo_cache::SsboArmSiteGuard::enter(
                        super::ssbo_cache::ARM_RO_SITE_SHADER,
                    );
                    let armed_ok = bus
                        .arm_ro_gpu_range(va, len)
                        .ok()
                        .flatten()
                        .is_some_and(|st| !st.is_empty());
                    if !armed_ok {
                        deps_ok = false;
                        break;
                    }
                }
                cbuf_deps.push((bank, cb, va, len, ep));
            }
            // The numbers may count a write to a table that came after it was read, and nothing
            // tells of a store to a page that was not watched yet.
            deps_ok = deps_ok
                && (table_words.iter())
                    .all(|words| words.are_bound(stage_cbufs, &mut self.scratch, bus));
            entry.brx_variants.insert(
                0,
                CachedBrxVariant {
                    bytecode: Arc::clone(&arc),
                    digest,
                    code_hash: 0,
                    gmmu_gen,
                    host_epoch: cur_host,
                    global_write_epoch,
                    cbuf_deps: deps_ok.then_some(cbuf_deps),
                    root_deps,
                    table_words,
                },
            );
            entry.brx_variants.truncate(8);
        }
        Ok((arc, digest))
    }

    pub(crate) fn fetch_graphics(
        &mut self,
        gpu_va: GpuVAddr,
        expected_stage: ShaderStage,
        is_ampere: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<ShaderBytecode, GpuExecError> {
        let key = ShaderBytecodeCacheKey {
            gpu_va: gpu_va.get(),
            stage_tag: Self::stage_tag(expected_stage),
            is_ampere,
        };
        if let Some((arc, has_brx, digest, _)) = self.lookup_valid(key, gpu_va, bus) {
            return Ok((arc, has_brx, digest));
        }
        let before = effective_mapping_epochs(bus);
        let read = |bus: &mut dyn GpuMemoryBus| {
            if is_ampere {
                fetch_ampere_shader_bytecode(gpu_va, expected_stage, bus)
            } else {
                fetch_maxwell_shader_bytecode(gpu_va, expected_stage, bus)
            }
        };
        let raw = read(bus)?;
        let code_slice = raw.get(MAXWELL_HEADER_BYTES..).unwrap_or_default();
        let has_brx = if is_ampere {
            ampere_code_has_brx(code_slice)
        } else {
            maxwell_code_has_brx(code_slice)
        };
        let digest = if has_brx {
            None
        } else {
            MaxwellHeader::parse(&raw).ok().and_then(|header| {
                raw.get(MAXWELL_HEADER_BYTES..)
                    .map(|code| ShaderBytecodeDigest::compute(code, header.stage, &header.raw))
            })
        };
        let code_len_u64 = u64::try_from(code_slice.len()).unwrap_or(0);
        let guest_byte_len = if is_ampere {
            AMPERE_SPH_HEADER_BYTES_U64.saturating_add(code_len_u64)
        } else {
            SPH_HEADER_BYTES_U64.saturating_add(code_len_u64)
        };
        let arc: Arc<[u8]> = Arc::from(raw);
        self.store(
            key,
            gpu_va,
            guest_byte_len,
            Arc::clone(&arc),
            digest,
            0,
            has_brx,
            before,
            read,
            bus,
        );
        Ok((arc, has_brx, digest))
    }

    pub(crate) fn fetch_compute(
        &mut self,
        program_va: GpuVAddr,
        is_ampere: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(Arc<[u8]>, bool, u64), GpuExecError> {
        let key = ShaderBytecodeCacheKey {
            gpu_va: program_va.get(),
            stage_tag: 255,
            is_ampere,
        };
        if let Some((arc, has_brx, _, code_hash)) = self.lookup_valid(key, program_va, bus) {
            return Ok((arc, has_brx, code_hash));
        }
        let before = effective_mapping_epochs(bus);
        let read = |bus: &mut dyn GpuMemoryBus| {
            if is_ampere {
                fetch_ampere_sass_instructions(program_va, bus)
            } else {
                fetch_maxwell_sass_bundles(program_va, bus)
            }
        };
        let raw = read(bus)?;
        let has_brx = if is_ampere {
            ampere_code_has_brx(&raw)
        } else {
            maxwell_code_has_brx(&raw)
        };
        let code_hash = crate::maxwell_3d::fnv1a_64(&raw);
        let guest_byte_len = u64::try_from(raw.len()).unwrap_or(0);
        let arc: Arc<[u8]> = Arc::from(raw);
        self.store(
            key,
            program_va,
            guest_byte_len,
            Arc::clone(&arc),
            None,
            code_hash,
            has_brx,
            before,
            read,
            bus,
        );
        Ok((arc, has_brx, code_hash))
    }

    /// Like [`Self::fetch_graphics_with_jump_tables`], for raw compute shaders so `BRX` compute
    /// dispatches hit `translate_compute_cached_with_arc_and_hash` via `Arc::ptr_eq` with zero
    /// per-dispatch bytecode clone, jump-table scan, `fnv1a_64` hash, or `memcmp`.
    #[expect(
        clippy::too_many_lines,
        reason = "resolves compute jump-table variants and caches each against cbuf epochs"
    )]
    pub(crate) fn fetch_compute_with_jump_tables(
        &mut self,
        program_va: GpuVAddr,
        is_ampere: bool,
        qmd_cbufs: &[viberden_gpu_core::QmdConstBuffer],
        dirty_ssbos: &DirtySsboIndex,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(Arc<[u8]>, u64), GpuExecError> {
        let key = ShaderBytecodeCacheKey {
            gpu_va: program_va.get(),
            stage_tag: 255,
            is_ampere,
        };
        let (base_arc, has_brx, base_hash) = self.fetch_compute(program_va, is_ampere, bus)?;
        if !has_brx {
            return Ok((base_arc, base_hash));
        }
        let mut stage_cbufs: [Option<Maxwell3dConstBufferBinding>; 8] = [None; 8];
        for (dst, cb) in stage_cbufs.iter_mut().zip(qmd_cbufs.iter()) {
            if cb.valid && cb.address.get() != 0 {
                *dst = Some(Maxwell3dConstBufferBinding {
                    address: cb.address,
                    size: cb.size,
                });
            }
        }
        let (cur_gmmu, cur_host) = effective_mapping_epochs(bus);
        let cur_global = bus.global_write_epoch();
        if let (Some(gmmu_gen), Some(entry)) = (cur_gmmu, self.entries.get_mut(&key)) {
            let mut hit_idx = None;
            for (vi, v) in entry.brx_variants.iter_mut().enumerate() {
                let Some(cbuf_deps) = &v.cbuf_deps else {
                    continue;
                };
                if v.gmmu_gen != gmmu_gen || v.host_epoch != cur_host {
                    continue;
                }
                let bindings_ok = cbuf_deps.iter().all(|&(bank, expected, _, _, _)| {
                    usize::try_from(bank)
                        .ok()
                        .and_then(|i| stage_cbufs.get(i).copied().flatten())
                        == Some(expected)
                });
                if !bindings_ok {
                    continue;
                }
                let any_dirty_ssbo = cbuf_deps
                    .iter()
                    .any(|&(_, _, va, len, _)| dirty_ssbos.overlaps_va(va.get(), len.get()));
                if any_dirty_ssbo {
                    continue;
                }
                let mem_ok = if cbuf_deps.is_empty()
                    || (v.global_write_epoch.is_some() && v.global_write_epoch == cur_global)
                {
                    true
                } else {
                    let ok = cbuf_deps.iter().all(|&(_, _, va, len, ep)| {
                        bus.region_write_epoch_for_gpu_range(va, len) == Some(ep)
                    });
                    if ok {
                        v.global_write_epoch = cur_global;
                    }
                    ok
                };
                if mem_ok {
                    hit_idx = Some(vi);
                    break;
                }
            }
            let hit_idx = hit_idx.or_else(|| {
                entry.brx_variants.iter().position(|v| {
                    v.table_words
                        .iter()
                        .all(|words| words.are_bound(&stage_cbufs, &mut self.scratch, bus))
                })
            });
            if let Some(vi) = hit_idx {
                if vi > 0 {
                    let v = entry.brx_variants.remove(vi);
                    entry.brx_variants.insert(0, v);
                }
                if let Some(v) = entry.brx_variants.first() {
                    return Ok((Arc::clone(&v.bytecode), v.code_hash));
                }
            }
        }

        let mut buf = base_arc.to_vec();
        let mut raw_cbuf_spans: Vec<(u32, Maxwell3dConstBufferBinding, u64, u64)> = Vec::new();
        let mut table_words = Vec::new();
        {
            let mut read_word = |bank: u32, offset: u32| -> Result<u32, GpuExecError> {
                let cb = usize::try_from(bank)
                    .ok()
                    .and_then(|i| stage_cbufs.get(i).copied().flatten())
                    .ok_or(GpuExecError::InvalidSurface(
                        "kepler_compute_missing_jump_table_cbuf",
                    ))?;
                let w = read_cbuf_word(&cb, offset, "kepler_compute_jump_table_oob", bus)?;
                let va_start = cb.address.get().saturating_add(u64::from(offset));
                let va_end = va_start.saturating_add(4);
                if let Some(slot) = raw_cbuf_spans
                    .iter_mut()
                    .find(|(b, c, _, _)| *b == bank && *c == cb)
                {
                    slot.2 = slot.2.min(va_start);
                    slot.3 = slot.3.max(va_end);
                } else {
                    raw_cbuf_spans.push((bank, cb, va_start, va_end));
                }
                TableWords::note(&mut table_words, bank, offset, w);
                Ok(w)
            };
            if is_ampere {
                viberden_shader::attach_ampere_jump_tables(&mut buf, 0, &mut read_word)?;
            } else {
                viberden_shader::frontend::maxwell::attach_jump_tables(&mut buf, 0, &mut read_word)?;
            }
        }
        let code_hash = crate::maxwell_3d::fnv1a_64(&buf);
        let arc: Arc<[u8]> = Arc::from(buf);
        if let (Some(gmmu_gen), Some(entry)) = (cur_gmmu, self.entries.get_mut(&key)) {
            let mut cbuf_deps = Vec::with_capacity(raw_cbuf_spans.len());
            let mut deps_ok = true;
            let global_write_epoch = bus.global_write_epoch();
            let require_armed = bus.armed_invalidation_epoch().is_some();
            for (bank, cb, va_start, va_end) in raw_cbuf_spans {
                let va = GpuVAddr::new(va_start);
                let len = ByteLen::new(va_end.saturating_sub(va_start).max(4));
                if dirty_ssbos.overlaps_va(va.get(), len.get()) {
                    deps_ok = false;
                    break;
                }
                let Some(ep) = bus.region_write_epoch_for_gpu_range(va, len) else {
                    deps_ok = false;
                    break;
                };
                if require_armed {
                    let _arm_site = super::ssbo_cache::SsboArmSiteGuard::enter(
                        super::ssbo_cache::ARM_RO_SITE_SHADER,
                    );
                    let armed_ok = bus
                        .arm_ro_gpu_range(va, len)
                        .ok()
                        .flatten()
                        .is_some_and(|st| !st.is_empty());
                    if !armed_ok {
                        deps_ok = false;
                        break;
                    }
                }
                cbuf_deps.push((bank, cb, va, len, ep));
            }
            deps_ok = deps_ok
                && (table_words.iter())
                    .all(|words| words.are_bound(&stage_cbufs, &mut self.scratch, bus));
            entry.brx_variants.insert(
                0,
                CachedBrxVariant {
                    bytecode: Arc::clone(&arc),
                    digest: None,
                    code_hash,
                    gmmu_gen,
                    host_epoch: cur_host,
                    global_write_epoch,
                    cbuf_deps: deps_ok.then_some(cbuf_deps),
                    root_deps: Vec::new(),
                    table_words,
                },
            );
            entry.brx_variants.truncate(8);
        }
        Ok((arc, code_hash))
    }
}

/// A fragment shader that only lets the fixed-function depth and stencil tests run.
pub(super) fn empty_fragment_shader() -> Vec<u8> {
    const EXIT: u64 = 0xE300_0000_0007_000F;
    let mut shader = MaxwellHeader::synthetic_fragment(&[], 0, false).to_vec();
    shader.extend_from_slice(&viberden_shader::frontend::maxwell::pack_bundles(&[EXIT]));
    shader
}

/// An Ampere SM86 fragment shader that only lets fixed-function depth/stencil tests run.
pub(super) fn empty_ampere_fragment_shader() -> Vec<u8> {
    const AMPERE_EXIT: [u32; 4] = [0x0000_794D, 0, 7 << 23, 0];
    let mut shader = MaxwellHeader::synthetic_fragment(&[], 0, false).to_vec();
    shader.extend_from_slice(&viberden_shader::frontend::ampere::pack_instructions(&[
        AMPERE_EXIT,
    ]));
    shader
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_in_the_middle_of_a_look_at_a_program_is_found_by_the_next_one() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        // In both regions, and in one.
        let places = [(PAGES / 2 * PAGE - 0x80, 0x100), (5 * PAGE, 0x1800)];
        for (seed, (at, len)) in (0..600).flat_map(|seed| places.map(|place| (seed, place))) {
            let mut bus = RacingBus::new(seed);
            if seed % 4 == 1 {
                bus.refuse_watches();
            }
            let mut cache = ShaderBytecodeCache::default();
            let address = GpuVAddr::new(VA + at as u64);
            let key = ShaderBytecodeCacheKey {
                gpu_va: address.get(),
                stage_tag: 0,
                is_ampere: false,
            };
            let mut look = |bus: &mut RacingBus| -> Arc<[u8]> {
                if let Some((program, ..)) = cache.lookup_valid(key, address, bus) {
                    return program;
                }
                let before = effective_mapping_epochs(bus);
                let read = |bus: &mut dyn GpuMemoryBus| {
                    let mut program = vec![0; len];
                    bus.read_gpu(address, &mut program).map(|()| program)
                };
                let program: Arc<[u8]> = Arc::from(read(bus).unwrap());
                let kept = Arc::clone(&program);
                cache.store(
                    key, address, len as u64, kept, None, 0, false, before, read, bus,
                );
                program
            };
            for round in 0..80 {
                if bus.roll(8) == 0 {
                    bus.map_elsewhere();
                }
                bus.race();
                for _ in 0..=bus.roll(2) {
                    let _ = look(&mut bus);
                }
                bus.settle();
                let seen = look(&mut bus);
                assert!(*seen == bus.ram()[at..at + len], "{seed} {at:#x} {round}");
            }
        }
    }
}
