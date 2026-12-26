//! Storage buffer bindings: size probing, merging and alias checks.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, NativeRootTables};
use viberden_shader::{
    MAX_SSBO_BIND_RANGE, PointerTable, ShaderCacheKey, ShaderStage, SsboBinding, TablePart,
    split_table_entry,
};
use viberden_types::{ByteLen, GpuVAddr};

use super::dirty_ssbo::DirtySsboIndex;
use super::pointer_tables::{TableMemories, TableMemory};
use super::ranges::{effective_mapping_epochs, gpu_ranges_alias, sorted_end_ranges_overlap};
use super::ssbo_cache::{BindingReach, SsboContentCache};
use super::worker::{OptionalDrawStages, OwnedSharedSsboGroup};
use super::written_ssbos::{WrittenRange, add_written_range};
use crate::maxwell_3d::Vk3dPerfAtomics;
use crate::resident_surfaces::{DirtySurfaceIndex, FxHashMap};

const SIZE_OVERFLOW: GpuExecError = GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow");

const PAGE: u64 = 0x1000;

/// Times that the buffers of a draw are looked up again because one of them was replaced
/// meanwhile. After that, what the draw writes comes back right away, which needs no lasting buffer.
const SETTLE_PASSES: usize = 8;

/// Whether a window that ends at `end` would be longer if it were made now: whether memory follows
/// it that is not under a drawn surface.
///
/// [`probe_contiguous_mapped_len`] ends a window at the last page before such a surface, which may
/// start later in that page.
pub(super) fn ssbo_tail_extended(
    end: u64,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &dyn GpuMemoryBus,
) -> bool {
    if end == 0 {
        return false;
    }
    let rest_of_page = ByteLen::new(PAGE.saturating_sub(end % PAGE));
    let mut after = Vec::new();
    bus.resolve_gpu_physical_ranges(GpuVAddr::new(end), rest_of_page, &mut after)
        .is_ok()
        && !after.is_empty()
        && !dirty_surfaces.is_some_and(|d| d.count() > 0 && d.overlaps(&after))
}

/// Finds a coarse-aligned mapped start VA `<= aligned_base` (up to 4 MiB below, bounded so at
/// least half of `MAX_SSBO_BIND_RANGE` remains past `aligned_base`) whose prefix
/// `[probe_base..aligned_base)` is contiguously mapped and free of dirty resident surfaces.
pub(super) fn probe_ssbo_aligned_start(
    aligned_base: u64,
    min_aligned: u64,
    min_offset_align: u64,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &dyn GpuMemoryBus,
) -> u64 {
    const SSBO_CACHE_ALIGN_DOWN: u64 = 4 * 1024 * 1024;
    let align = min_offset_align.max(16);
    if aligned_base == 0 || min_aligned >= MAX_SSBO_BIND_RANGE / 2 {
        return aligned_base;
    }
    let max_prefix = (MAX_SSBO_BIND_RANGE / 2).min(MAX_SSBO_BIND_RANGE.saturating_sub(min_aligned));
    let min_floor = aligned_base.saturating_sub(max_prefix);
    let floor_base = (aligned_base & !(SSBO_CACHE_ALIGN_DOWN - 1)).max(min_floor);
    // Keep `aligned_base - floor_base` aligned to `align`.
    let floor_base = aligned_base.saturating_sub(
        aligned_base
            .saturating_sub(floor_base)
            .checked_div(align)
            .unwrap_or(0)
            .saturating_mul(align),
    );
    if floor_base >= aligned_base {
        return aligned_base;
    }
    let mut tmp = Vec::new();
    let is_clean_mapped = |start: u64, tmp: &mut Vec<(u64, u64)>| -> Option<bool> {
        let span = aligned_base.saturating_sub(start);
        if span == 0 {
            return Some(true);
        }
        tmp.clear();
        match bus.resolve_gpu_physical_ranges(GpuVAddr::new(start), ByteLen::new(span), tmp) {
            Ok(()) if tmp.is_empty() => None, // Bus does not expose GMMU physical ranges.
            Ok(()) => {
                let dirty = dirty_surfaces.is_some_and(|d| d.count() > 0 && d.overlaps(tmp));
                Some(!dirty)
            }
            Err(_) => Some(false),
        }
    };
    match is_clean_mapped(floor_base, &mut tmp) {
        None => return aligned_base,
        Some(true) => return floor_base,
        Some(false) => {}
    }
    let step_align = align.max(0x1000);
    let mut bad = floor_base;
    let mut good = aligned_base;
    while good.saturating_sub(bad) > step_align {
        let mid_raw = bad.saturating_add(good.saturating_sub(bad) >> 1);
        let delta = aligned_base.saturating_sub(mid_raw);
        let delta_aligned = delta
            .checked_div(step_align)
            .unwrap_or(0)
            .saturating_mul(step_align);
        let mid = aligned_base.saturating_sub(delta_aligned);
        if mid <= bad || mid >= good {
            break;
        }
        match is_clean_mapped(mid, &mut tmp) {
            Some(true) => good = mid,
            _ => bad = mid,
        }
    }
    good
}

/// Discovers the contiguous mapped SSBO span `[aligned_base, aligned_base + lo)` using only GMMU
/// physical-range lookups (zero RAM reads, zero dirty-surface landings). Returns `Ok(None)` when
/// `bus` does not implement `resolve_gpu_physical_ranges` (standalone/unit-test buses).
pub(super) fn probe_contiguous_mapped_len(
    aligned_base: u64,
    min_bytes: u64,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &dyn GpuMemoryBus,
) -> Result<Option<(u64, bool)>, GpuExecError> {
    if min_bytes > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_exceeds_16mib_cap",
        });
    }
    if aligned_base == 0 || min_bytes == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va: GpuVAddr::new(aligned_base),
            len: ByteLen::new(min_bytes.max(4)),
        });
    }
    let min_aligned = (min_bytes.saturating_add(3)) & !3;
    let mut tmp = Vec::new();
    bus.resolve_gpu_physical_ranges(
        GpuVAddr::new(aligned_base),
        ByteLen::new(min_aligned),
        &mut tmp,
    )?;
    if tmp.is_empty() {
        return Ok(None);
    }

    let mut lo = min_aligned;
    let mut step = 4096u64.max(min_aligned);
    let mut hi_unmapped: Option<u64> = None;
    while lo < MAX_SSBO_BIND_RANGE {
        let candidate = lo.saturating_add(step).min(MAX_SSBO_BIND_RANGE) & !3;
        if candidate <= lo {
            break;
        }
        tmp.clear();
        let mapped = aligned_base.checked_add(lo).is_some_and(|va| {
            bus.resolve_gpu_physical_ranges(
                GpuVAddr::new(va),
                ByteLen::new(candidate.saturating_sub(lo)),
                &mut tmp,
            )
            .is_ok()
                && !tmp.is_empty()
        });
        if mapped {
            lo = candidate;
            step = step.saturating_mul(2);
            continue;
        }
        hi_unmapped = Some(candidate);
        break;
    }

    if let Some(mut hi) = hi_unmapped {
        while hi.saturating_sub(lo) > 4 {
            let mid = lo.saturating_add(hi.saturating_sub(lo) >> 1) & !3;
            if mid <= lo {
                break;
            }
            tmp.clear();
            let mapped = aligned_base.checked_add(lo).is_some_and(|va| {
                bus.resolve_gpu_physical_ranges(
                    GpuVAddr::new(va),
                    ByteLen::new(mid.saturating_sub(lo)),
                    &mut tmp,
                )
                .is_ok()
                    && !tmp.is_empty()
            });
            if mapped {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }

    let mut cap_hit = lo == MAX_SSBO_BIND_RANGE
        && aligned_base
            .checked_add(MAX_SSBO_BIND_RANGE)
            .is_some_and(|beyond| {
                tmp.clear();
                bus.resolve_gpu_physical_ranges(GpuVAddr::new(beyond), ByteLen::new(4), &mut tmp)
                    .is_ok()
                    && !tmp.is_empty()
            });

    // Stop the speculative greedy tail `[min_aligned..lo)` before any dirty resident surface so
    // probing a buffer inside a shared GPU heap never forces unrelated dirty RTs to land to RAM.
    if lo > min_aligned
        && let Some(dirty) = dirty_surfaces
        && dirty.count() > 0
        && let Some(tail_va) = aligned_base.checked_add(min_aligned)
    {
        tmp.clear();
        if bus
            .resolve_gpu_physical_ranges(
                GpuVAddr::new(tail_va),
                ByteLen::new(lo.saturating_sub(min_aligned)),
                &mut tmp,
            )
            .is_ok()
            && dirty.overlaps(&tmp)
        {
            // At a page of the guest, wherever the window starts: see `ssbo_tail_extended`.
            let mut clean = tail_va;
            let mut drawn = aligned_base.saturating_add(lo);
            loop {
                let half = clean.midpoint(drawn) & !(PAGE - 1);
                let mid = half.max((clean & !(PAGE - 1)).saturating_add(PAGE));
                if mid >= drawn {
                    break;
                }
                tmp.clear();
                let tail_overlaps = bus
                    .resolve_gpu_physical_ranges(
                        GpuVAddr::new(tail_va),
                        ByteLen::new(mid.saturating_sub(tail_va)),
                        &mut tmp,
                    )
                    .is_ok()
                    && dirty.overlaps(&tmp);
                if tail_overlaps {
                    drawn = mid;
                } else {
                    clean = mid;
                }
            }
            lo = clean.saturating_sub(aligned_base);
            // Stopped at a dirty resident surface boundary rather than the 16 MiB cap.
            cap_hit = false;
        }
    }

    Ok(Some((lo, cap_hit)))
}

#[cfg(test)]
pub(super) fn probe_contiguous_mapped_ssbo(
    aligned_base: u64,
    min_bytes: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, bool), GpuExecError> {
    probe_contiguous_mapped_ssbo_with_dirty(aligned_base, min_bytes, None, None, bus)
}

/// Reads a buffer from `aligned_base` to where memory stops being mapped, or to `declared` bytes
/// where the guest gave a size: up to 16 MiB follow a buffer in its heap, and reading them for every
/// draw took longer than the rest of the draw.
fn probe_contiguous_mapped_ssbo_with_dirty(
    aligned_base: u64,
    min_bytes: u64,
    declared: Option<usize>,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, bool), GpuExecError> {
    if let Some((lo, cap_hit)) =
        probe_contiguous_mapped_len(aligned_base, min_bytes, dirty_surfaces, bus)?
    {
        let mapped = usize::try_from(lo)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        let len = declared.map_or(mapped, |declared| declared.min(mapped));
        let mut bytes = vec![0u8; len];
        bus.read_gpu(GpuVAddr::new(aligned_base), &mut bytes)?;
        return Ok((bytes, cap_hit && len == mapped));
    }
    probe_contiguous_mapped_ssbo_fallback(aligned_base, min_bytes, bus)
}

pub(super) fn probe_contiguous_mapped_ssbo_fallback(
    aligned_base: u64,
    min_bytes: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, bool), GpuExecError> {
    if min_bytes > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_exceeds_16mib_cap",
        });
    }
    if aligned_base == 0 || min_bytes == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va: GpuVAddr::new(aligned_base),
            len: ByteLen::new(min_bytes.max(4)),
        });
    }
    let min_aligned = (min_bytes.saturating_add(3)) & !3;
    let min_usize = usize::try_from(min_aligned)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let mut initial = vec![0u8; min_usize];
    bus.read_gpu(GpuVAddr::new(aligned_base), &mut initial)?;

    // Expand exponentially to discover the contiguous mapped region (4-byte granularity).
    let mut lo = min_aligned;
    let mut step = 4096u64.max(min_aligned);
    let mut hi_unmapped: Option<u64> = None;
    let mut probe = [0u8; 4];
    while lo < MAX_SSBO_BIND_RANGE {
        let candidate = lo.saturating_add(step).min(MAX_SSBO_BIND_RANGE) & !3;
        if candidate <= lo {
            break;
        }
        let Some(check_va) = aligned_base.checked_add(candidate.saturating_sub(4)) else {
            hi_unmapped = Some(candidate);
            break;
        };
        if bus.read_gpu(GpuVAddr::new(check_va), &mut probe).is_ok() {
            // Confirm full contiguous span before advancing `lo`.
            let span_len = usize::try_from(candidate.saturating_sub(lo)).unwrap_or(0);
            let mut span = vec![0u8; span_len];
            if aligned_base
                .checked_add(lo)
                .is_some_and(|va| bus.read_gpu(GpuVAddr::new(va), &mut span).is_ok())
            {
                lo = candidate;
                step = step.saturating_mul(2);
                continue;
            }
        }
        hi_unmapped = Some(candidate);
        break;
    }

    if let Some(mut hi) = hi_unmapped {
        while hi.saturating_sub(lo) > 4 {
            let mid = lo.saturating_add(hi.saturating_sub(lo) >> 1) & !3;
            if mid <= lo {
                break;
            }
            let span_len = usize::try_from(mid.saturating_sub(lo)).unwrap_or(0);
            let mut span = vec![0u8; span_len];
            if aligned_base
                .checked_add(lo)
                .is_some_and(|va| bus.read_gpu(GpuVAddr::new(va), &mut span).is_ok())
            {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }

    let cap_hit = lo == MAX_SSBO_BIND_RANGE
        && aligned_base
            .checked_add(MAX_SSBO_BIND_RANGE)
            .is_some_and(|beyond| bus.read_gpu(GpuVAddr::new(beyond), &mut probe).is_ok());

    if lo == min_aligned {
        return Ok((initial, cap_hit));
    }
    let total_usize = usize::try_from(lo)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let mut full = vec![0u8; total_usize];
    bus.read_gpu(GpuVAddr::new(aligned_base), &mut full)?;
    Ok((full, cap_hit))
}

/// Guest bytes bound to one SSBO. Shared, so a cached read-only range reaches the worker without a
/// copy per draw; `content_id` (non-zero only for [`SsboContentCache`] entries) names that content
/// for the worker's resident buffers. Trimming lowers `len` and never touches the shared bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SsboBytes {
    data: Arc<Vec<u8>>,
    pub(crate) offset: usize,
    len: usize,
    pub(crate) content_id: u64,
}

impl SsboBytes {
    pub(crate) fn shared(data: Arc<Vec<u8>>, content_id: u64) -> Self {
        Self {
            len: data.len(),
            offset: 0,
            data,
            content_id,
        }
    }

    pub(crate) fn shared_subrange(
        data: Arc<Vec<u8>>,
        offset: usize,
        len: usize,
        content_id: u64,
    ) -> Self {
        let clamped_off = offset.min(data.len());
        let clamped_len = len.min(data.len().saturating_sub(clamped_off));
        Self {
            data,
            offset: clamped_off,
            len: clamped_len,
            content_id,
        }
    }

    pub(crate) fn resident_only(offset: usize, len: usize, content_id: u64) -> Self {
        static EMPTY_VEC: std::sync::OnceLock<Arc<Vec<u8>>> = std::sync::OnceLock::new();
        Self {
            data: Arc::clone(EMPTY_VEC.get_or_init(|| Arc::new(Vec::new()))),
            offset,
            len,
            content_id,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Leaves out the first `count` bytes.
    pub(crate) fn skip(&mut self, count: usize) {
        let count = count.min(self.len);
        self.offset = self.offset.saturating_add(count);
        self.len = self.len.saturating_sub(count);
    }
}

impl From<Vec<u8>> for SsboBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self::shared(Arc::new(bytes), 0)
    }
}

impl std::ops::Deref for SsboBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.data
            .get(self.offset..self.offset.saturating_add(self.len))
            .unwrap_or(&[])
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SsboWritebackEntry {
    pub(crate) binding: u32,
    pub(crate) guest_va: GpuVAddr,
    pub(crate) sub_offset: usize,
    pub(crate) upload_logical: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct StageSsboAcc {
    pub(crate) slices: Vec<(ShaderStage, u32, SsboBytes)>,
    pub(crate) writebacks: Vec<SsboWritebackEntry>,
    pub(crate) ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    /// Minimum required guest end VA (`aligned_base + min_aligned`) per slice for safe greedy-tail
    /// trimming on large contiguous NVN buffer heaps.
    pub(crate) min_ends: Vec<u64>,
    /// Optional per-slice proven writable GPU VA interval `(guest_va, end_va)` (parallel to `ranges`).
    pub(crate) dirty_spans: Vec<(u64, u64)>,
    /// Zero-filled stand-ins for NULL (`guest_va == 0`) SSBO pointers, and what the host itself
    /// tells the program ([`LocatedSsbo::Own`]). They name no guest memory,
    /// so they stay out of `slices`/`ranges`/`min_ends` (which are index-parallel), never cluster
    /// or write back, and are still bound so the pipeline layout covers every shader SSBO.
    pub(crate) null_slices: Vec<(ShaderStage, u32, SsboBytes)>,
    pub(crate) any_cap_hit: bool,
    pub(crate) probed_bytes: u64,
    /// Whether what the shader writes may stay in the cached buffers of the GPU.
    pub(crate) keep_writes_on_gpu: bool,
}

impl StageSsboAcc {
    /// Binds zeros in place of a buffer the guest left without an address.
    ///
    /// Shaders commonly leave optional or disabled pointers as zero; hardware reads zero through
    /// them and ignores writes rather than faulting the draw or dispatch.
    pub(super) fn push_null(&mut self, stage: ShaderStage, ssbo: &SsboBinding) {
        static ZEROS: std::sync::OnceLock<Arc<Vec<u8>>> = std::sync::OnceLock::new();
        let len = usize::try_from(ssbo.min_byte_range.clamp(4, 4096)).unwrap_or(64);
        let len = len.saturating_add(3) & !3;
        // What a shader writes here must not show up in the zeros that everything else reads.
        let content_id = if ssbo.writable {
            crate::maxwell_3d::SCRATCH_SSBO_CONTENT_ID
        } else {
            crate::maxwell_3d::NULL_SSBO_CONTENT_ID
        };
        let zeros = ZEROS.get_or_init(|| Arc::new(crate::maxwell_3d::NULL_SSBO_BYTES.to_vec()));
        let mut bytes = SsboBytes::shared(Arc::clone(zeros), content_id);
        bytes.truncate(len);
        self.null_slices.push((stage, ssbo.binding, bytes));
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.slices.clear();
        self.writebacks.clear();
        self.ranges.clear();
        self.min_ends.clear();
        self.dirty_spans.clear();
        self.null_slices.clear();
        self.any_cap_hit = false;
        self.probed_bytes = 0;
        self.keep_writes_on_gpu = false;
    }
}

#[cfg(test)]
pub(crate) fn fetch_stage_ssbos(
    stage: ShaderStage,
    ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageSsboAcc,
) -> Result<(), GpuExecError> {
    fetch_stage_ssbos_with_root_tables(
        stage,
        ssbos,
        cbufs,
        None,
        effective_align,
        bus,
        acc,
        None,
        None,
        None,
    )
}

pub(crate) fn fetch_stage_ssbos_with_cache(
    stage: ShaderStage,
    ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageSsboAcc,
    content_cache: &mut SsboContentCache,
) -> Result<(), GpuExecError> {
    fetch_stage_ssbos_with_root_tables(
        stage,
        ssbos,
        cbufs,
        None,
        effective_align,
        bus,
        acc,
        Some(content_cache),
        None,
        None,
    )
}

/// Turns the failed probe of a buffer that starts at an address nothing is mapped at into `None`,
/// and counts it.
///
/// A program declares every buffer it can reach, so this does not mean that it reads this one: the
/// address can be a field of a null structure or an element past the end of an array, behind a
/// branch that is not taken. Refusing the draw for it would be stricter than the hardware, which
/// only looks at an address when it is used.
pub(super) fn mapped_or_null<T>(
    probed: Result<T, GpuExecError>,
    ssbo: &SsboBinding,
    aligned_base: u64,
    bus: &mut dyn GpuMemoryBus,
    perf: Option<&Vk3dPerfAtomics>,
) -> Result<Option<T>, GpuExecError> {
    match probed {
        Err(GpuExecError::UnmappedGpuVa { .. })
            if matches!(
                bus.read_gpu(GpuVAddr::new(aligned_base), &mut [0u8; 4]),
                Err(GpuExecError::UnmappedGpuVa { .. })
            ) =>
        {
            // An array element is expected to be no address at all.
            if let Some(p) = perf.filter(|_| ssbo.array.is_none()) {
                p.unmapped_ssbos.fetch_add(1, Ordering::Relaxed);
            }
            Ok(None)
        }
        other => other.map(Some),
    }
}

/// Guest address of `ssbo`: the pointer in the constant buffer bytes `cbuf`, or the entry of the
/// table that pointer leads to. Zero is a null buffer.
///
/// The entry is read from guest memory on every draw, because the table can change while the
/// constant buffer that leads to it stays the same. Hardware reads zero through a null or unmapped
/// pointer, so an entry that cannot be read is a null buffer too.
pub(super) fn ssbo_guest_address(
    ssbo: &SsboBinding,
    cbuf: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<u64, GpuExecError> {
    const OOB: GpuExecError = GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob");
    let (pointer_offset, entry) = split_table_entry(ssbo.cbuf_byte_offset);
    let off = usize::try_from(pointer_offset).map_err(|_| OOB)?;
    let pointer = cbuf
        .get(off..off.saturating_add(8))
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes);
    let Some(pointer) = pointer else {
        return if ssbo.array.is_some() {
            Ok(0)
        } else {
            Err(OOB)
        };
    };
    let Some(entry_offset) = entry else {
        return Ok(pointer);
    };
    let Some(entry_va) = pointer
        .checked_add(u64::from(entry_offset))
        .filter(|_| pointer != 0)
    else {
        return Ok(0);
    };
    let mut raw = [0u8; 8];
    match bus.read_gpu(GpuVAddr::new(entry_va), &mut raw) {
        Ok(()) => Ok(u64::from_le_bytes(raw)),
        Err(GpuExecError::UnmappedGpuVa { .. }) => Ok(0),
        Err(e) => Err(e),
    }
}

/// Size that the guest's driver wrote behind the address at `address_offset` of a constant buffer.
pub(super) fn declared_size(address_offset: u32, cbuf: &[u8]) -> Option<u64> {
    let address = usize::try_from(address_offset).ok()?;
    let word = cbuf.get(address.checked_add(8)?..address.checked_add(16)?)?;
    // Zero, or bits past the first word: something else is stored there.
    Some(u64::from_le_bytes(word.try_into().ok()?))
        .filter(|&size| size != 0 && u32::try_from(size).is_ok())
}

/// A storage buffer in guest memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct GuestBuffer {
    pub(super) address: u64,
    /// The size that the guest declared for it. What follows it in a heap belongs to something else:
    /// bound with it, it joins this buffer to its neighbours and counts as written when the shader
    /// writes.
    size: Option<u64>,
    /// The bytes that the shader is known to reach.
    pub(super) reached: u64,
}

impl GuestBuffer {
    /// Bytes to bind, counted from `sub_offset` before the buffer: up to the declared size but no
    /// less than `min_len`. `None` where the guest declared none.
    fn declared_len(self, sub_offset: u64, min_len: u64) -> Option<usize> {
        let end = sub_offset.saturating_add(self.size?).saturating_add(3) & !3;
        usize::try_from(end.max(min_len)).ok()
    }

    /// What a binding that starts `sub_offset` before the buffer may use, `min_bytes` for sure.
    pub(super) fn reach(self, sub_offset: u64, min_bytes: u64) -> BindingReach {
        let end = self.declared_len(sub_offset, min_bytes);
        BindingReach::declared(min_bytes, end.and_then(|end| u64::try_from(end).ok()))
    }

    /// Ends `bytes`, which start `sub_offset` before the buffer and run as far as memory is mapped,
    /// at [`Self::declared_len`]. Returns whether that shortened them.
    pub(super) fn cut_at_declared_size(
        self,
        sub_offset: u64,
        min_len: u64,
        bytes: &mut SsboBytes,
    ) -> bool {
        let Some(len) = self.declared_len(sub_offset, min_len) else {
            return false;
        };
        let shorter = len < bytes.len();
        bytes.truncate(len);
        shorter
    }
}

/// What to bind for a storage buffer.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum LocatedSsbo {
    Null,
    Guest(GuestBuffer),
    /// Bytes that are nowhere in guest memory.
    Own(Vec<u8>),
}

/// Finds `ssbo`, one of `ssbos`, from the constant buffer bytes `cbuf`.
pub(super) fn locate_ssbo(
    ssbo: &SsboBinding,
    ssbos: &[SsboBinding],
    cbuf: &[u8],
    align: u64,
    tables: &mut TableMemories,
    bus: &mut dyn GpuMemoryBus,
) -> Result<LocatedSsbo, GpuExecError> {
    if let Some((table, part)) = PointerTable::unpack(ssbo.cbuf_byte_offset) {
        let memory = tables.of(ssbo.cbuf_binding, table, ssbos, cbuf, align, bus)?;
        return Ok(match (part, memory) {
            (TablePart::Place, _) => LocatedSsbo::Own(TableMemory::place(memory)),
            (TablePart::Memory, None) => LocatedSsbo::Null,
            (TablePart::Memory, Some(memory)) => LocatedSsbo::Guest(GuestBuffer {
                address: memory.start,
                size: memory.exact.then_some(memory.reached),
                reached: memory.reached,
            }),
        });
    }
    Ok(match ssbo_guest_address(ssbo, cbuf, bus)? {
        0 => LocatedSsbo::Null,
        address => LocatedSsbo::Guest(GuestBuffer {
            address,
            size: declared_size(ssbo.cbuf_byte_offset, cbuf).filter(|_| ssbo.size_follows),
            reached: u64::from(ssbo.min_byte_range),
        }),
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches per-stage SSBOs with optional root tables, RO content cache, dirty-surface guard, and perf atomics"
)]
pub(super) fn fetch_stage_ssbos_with_root_tables<C: AsRef<[u8]>>(
    stage: ShaderStage,
    ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, C)],
    native_root_tables: Option<&NativeRootTables>,
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageSsboAcc,
    mut content_cache: Option<&mut SsboContentCache>,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    perf: Option<&Vk3dPerfAtomics>,
) -> Result<(), GpuExecError> {
    let align_u64 = u64::from(effective_align.max(16));
    let align_mask = align_u64.saturating_sub(1);
    let mut tables = TableMemories::default();
    let mut cached_rt_bank: u32 = u32::MAX;
    let mut cached_rt_bytes = [0u8; NativeRootTables::SIZE_BYTES];
    let mut cached_cb_slot: Option<(u32, &[u8])> = None;
    for ssbo in ssbos {
        let mut locate =
            |cbuf: &[u8]| locate_ssbo(ssbo, ssbos, cbuf, align_u64, &mut tables, &mut *bus);
        let located = if NativeRootTables::is_bank(ssbo.cbuf_binding) {
            if let Some(words) = native_root_tables.and_then(|rt| rt.data(ssbo.cbuf_binding)) {
                if cached_rt_bank != ssbo.cbuf_binding {
                    for (dst, &w) in cached_rt_bytes
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(words.iter())
                    {
                        *dst = w.to_le_bytes();
                    }
                    cached_rt_bank = ssbo.cbuf_binding;
                }
                locate(&cached_rt_bytes)?
            } else if let Some(cbuf_bytes) = cbufs
                .iter()
                .find(|(st, slot, _)| *st == stage && *slot == ssbo.cbuf_binding)
                .map(|(_, _, data)| data.as_ref())
            {
                locate(cbuf_bytes)?
            } else {
                LocatedSsbo::Null
            }
        } else {
            let cbuf_bytes = match cached_cb_slot {
                Some((s, bytes)) if s == ssbo.cbuf_binding => bytes,
                _ => {
                    let found = cbufs
                        .iter()
                        .find(|(st, slot, _)| *st == stage && *slot == ssbo.cbuf_binding)
                        .map(|(_, _, data)| data.as_ref())
                        .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_ssbo_cbuf"))?;
                    cached_cb_slot = Some((ssbo.cbuf_binding, found));
                    found
                }
            };
            locate(cbuf_bytes)?
        };
        let buffer = match located {
            LocatedSsbo::Guest(buffer) => buffer,
            LocatedSsbo::Null => {
                acc.push_null(stage, ssbo);
                continue;
            }
            LocatedSsbo::Own(bytes) => {
                acc.null_slices.push((stage, ssbo.binding, bytes.into()));
                continue;
            }
        };
        let guest_va = buffer.address;
        let aligned_base = guest_va & !align_mask;
        let sub_offset = guest_va & align_mask;
        let min_bytes = buffer
            .reached
            .checked_add(sub_offset)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
            .max(4);
        let min_aligned = (min_bytes.saturating_add(3)) & !3;
        let probed = match content_cache.as_deref_mut() {
            Some(cache) if !ssbo.writable || acc.keep_writes_on_gpu => cache
                .get_or_probe_for_access(
                    aligned_base,
                    buffer.reach(sub_offset, min_bytes),
                    align_u64,
                    ssbo.writable,
                    dirty_surfaces,
                    perf,
                    bus,
                ),
            _ => {
                if ssbo.writable
                    && let Some(p) = perf
                {
                    p.ssbo_rw_count.fetch_add(1, Ordering::Relaxed);
                }
                probe_contiguous_mapped_ssbo_with_dirty(
                    aligned_base,
                    min_bytes,
                    buffer.declared_len(sub_offset, min_aligned),
                    dirty_surfaces,
                    bus,
                )
                .map(|(bytes, cap_hit)| (SsboBytes::from(bytes), cap_hit))
            }
        };
        let Some((mut bytes, cap_hit)) = mapped_or_null(probed, ssbo, aligned_base, bus, perf)?
        else {
            acc.push_null(stage, ssbo);
            continue;
        };
        let cut = buffer.cut_at_declared_size(sub_offset, min_aligned, &mut bytes);
        acc.any_cap_hit |= cap_hit && !cut;
        let phys_len = u64::try_from(bytes.len())
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        acc.probed_bytes = acc.probed_bytes.saturating_add(phys_len);
        let phys_range = viberden_gpu_core::GpuVAddrRange::new(
            GpuVAddr::new(aligned_base),
            ByteLen::new(phys_len),
        )
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        acc.ranges.push((phys_range, ssbo.writable));
        acc.min_ends
            .push(aligned_base.saturating_add(min_aligned.min(phys_len)));
        if ssbo.writable {
            let sub_usize = usize::try_from(sub_offset)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let available = phys_len.saturating_sub(sub_offset);
            let written = ssbo
                .write_extent
                .of_any_invocation()
                .map_or(available, |reach| reach.min(available));
            acc.dirty_spans
                .push((guest_va, guest_va.saturating_add(written)));
            let upload_logical = if bytes.content_id == 0 {
                bytes
                    .get(sub_usize..)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                    .to_vec()
            } else {
                Vec::new()
            };
            acc.writebacks.push(SsboWritebackEntry {
                binding: ssbo.binding,
                guest_va: GpuVAddr::new(guest_va),
                sub_offset: sub_usize,
                upload_logical,
            });
        } else {
            acc.dirty_spans.push((0, 0));
        }
        acc.slices.push((stage, ssbo.binding, bytes));
    }
    Ok(())
}

/// Conservative pre-draw SSBO alias check (`docs/architecture.md:1322-1324`, `#285 [B1]`):
/// rejects any physically overlapping pair where at least one binding is writable (`RW+RW` or
/// `RW+RO`, whether same GPU VA or distinct GPU VAs aliasing the same physical backing) fail-closed
/// before the draw so independent per-binding snapshots can never tear atomic/writeback state.
pub(crate) fn find_overlapping_writable_alias_pair(
    ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    bus: &dyn GpuMemoryBus,
) -> Result<Option<(usize, usize)>, GpuExecError> {
    let mut resolved_ends = Vec::new();
    let mut spans = Vec::new();
    let mut raw_scratch = Vec::new();
    find_overlapping_writable_alias_pair_with_scratch(
        ranges,
        bus,
        &mut resolved_ends,
        &mut spans,
        &mut raw_scratch,
    )
}

pub(super) fn find_overlapping_writable_alias_pair_with_scratch(
    ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    bus: &dyn GpuMemoryBus,
    resolved_ends: &mut Vec<(u64, u64)>,
    spans: &mut Vec<Option<(usize, usize)>>,
    raw_scratch: &mut Vec<(u64, u64)>,
) -> Result<Option<(usize, usize)>, GpuExecError> {
    if ranges.len() < 2 || !ranges.iter().any(|&(_, writable)| writable) {
        return Ok(None);
    }
    if let &[(first, _), (second, _)] = ranges {
        return Ok(gpu_ranges_alias(first, second, bus)?.then_some((0, 1)));
    }
    resolved_ends.clear();
    spans.clear();
    spans.resize(ranges.len(), None);
    let ensure_resolved = |idx: usize,
                           range: viberden_gpu_core::GpuVAddrRange,
                           bus: &dyn GpuMemoryBus,
                           resolved_ends: &mut Vec<(u64, u64)>,
                           spans: &mut [Option<(usize, usize)>],
                           raw_scratch: &mut Vec<(u64, u64)>|
     -> Result<(usize, usize), GpuExecError> {
        if let Some(span) = spans.get(idx).copied().flatten() {
            return Ok(span);
        }
        raw_scratch.clear();
        bus.resolve_backing_ranges(range.gpu_va(), range.len().get(), raw_scratch)?;
        let start_pos = resolved_ends.len();
        for &(start, len) in raw_scratch.iter() {
            if len == 0 {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_backing_range",
                ));
            }
            let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
            resolved_ends.push((start, end));
        }
        let end_pos = resolved_ends.len();
        if let Some(resolved) = resolved_ends.get_mut(start_pos..) {
            resolved.sort_unstable();
        }
        if let Some(span) = spans.get_mut(idx) {
            *span = Some((start_pos, end_pos));
        }
        Ok((start_pos, end_pos))
    };
    for (i, &(range_i, writable_i)) in ranges.iter().enumerate() {
        for (j, &(range_j, writable_j)) in ranges.iter().enumerate().skip(i.saturating_add(1)) {
            if !(writable_i || writable_j) {
                continue;
            }
            let (ai0, ai1) = ensure_resolved(i, range_i, bus, resolved_ends, spans, raw_scratch)?;
            let (bi0, bi1) = ensure_resolved(j, range_j, bus, resolved_ends, spans, raw_scratch)?;
            let ends_i = resolved_ends.get(ai0..ai1).unwrap_or_default();
            let ends_j = resolved_ends.get(bi0..bi1).unwrap_or_default();
            if sorted_end_ranges_overlap(ends_i, ends_j) {
                return Ok(Some((i, j)));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
pub(crate) fn reject_overlapping_writable_ssbos(
    ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    bus: &dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    reject_overlapping_writable_ssbos_diag(ranges, bus, None)
}

pub(crate) fn reject_overlapping_writable_ssbos_diag(
    ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    bus: &dyn GpuMemoryBus,
    last_err: Option<&mut Option<String>>,
) -> Result<(), GpuExecError> {
    if let Some((i, j)) = find_overlapping_writable_alias_pair(ranges, bus)? {
        if let (Some(&(range_i, writable_i)), Some(&(range_j, writable_j))) =
            (ranges.get(i), ranges.get(j))
            && let Some(slot) = last_err
        {
            *slot = Some(format!(
                "maxwell3d_ssbo_overlapping_writable_alias: range_a=0x{:x}+0x{:x} (writable={}) aliases range_b=0x{:x}+0x{:x} (writable={})",
                range_i.gpu_va().get(),
                range_i.len().get(),
                writable_i,
                range_j.gpu_va().get(),
                range_j.len().get(),
                writable_j,
            ));
        }
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias",
        });
    }
    Ok(())
}

/// Trims greedy 16 MiB SSBO probe tails inside an over-cap (`> MAX_SSBO_BIND_RANGE`) cluster at
/// the next sorted member's start VA whenever that boundary lies at or past the member's minimum
/// required range (`min_ends[idx]`). Preserves every genuine overlap and never truncates below
/// shader-declared `min_byte_range`.
pub(crate) fn trim_overcap_ssbo_cluster_tails(
    acc: &mut StageSsboAcc,
    members_idx: &[usize],
) -> bool {
    let mut trimmed = false;
    for (pos, &idx) in members_idx.iter().enumerate() {
        let Some(&(range, _)) = acc.ranges.get(idx) else {
            continue;
        };
        let start = range.gpu_va().get();
        let end = start.saturating_add(range.len().get());
        let min_end = acc.min_ends.get(idx).copied().unwrap_or(end).min(end);
        let mut cut: Option<u64> = None;
        for &other_idx in members_idx.get(pos.saturating_add(1)..).unwrap_or(&[]) {
            if let Some(&(other_range, _)) = acc.ranges.get(other_idx) {
                let other_start = other_range.gpu_va().get();
                if other_start >= min_end && other_start < end {
                    cut = Some(cut.map_or(other_start, |c| c.min(other_start)));
                }
            }
        }
        let Some(cut_va) = cut else { continue };
        let new_end = cut_va & !3;
        if new_end < min_end || new_end >= end {
            continue;
        }
        let new_len = new_end.saturating_sub(start);
        if let Ok(new_len_usize) = usize::try_from(new_len)
            && let Ok(new_range) =
                viberden_gpu_core::GpuVAddrRange::new(range.gpu_va(), ByteLen::new(new_len))
        {
            if let Some(entry) = acc.ranges.get_mut(idx) {
                entry.0 = new_range;
            }
            if let Some((_, binding, bytes)) = acc.slices.get_mut(idx) {
                bytes.truncate(new_len_usize);
                let b = *binding;
                if let Some(wb) = acc.writebacks.iter_mut().find(|w| w.binding == b) {
                    wb.upload_logical
                        .truncate(new_len_usize.saturating_sub(wb.sub_offset));
                }
            }
            trimmed = true;
        }
    }
    trimmed
}

/// Streams contiguous changed byte spans `[start..end)` between `before` and `after` without
/// allocating an intermediate `Vec<Range<usize>>` (`#261 [D]`).
pub(crate) fn for_each_changed_byte_span(
    before: &[u8],
    after: &[u8],
    mut f: impl FnMut(std::ops::Range<usize>) -> Result<(), GpuExecError>,
) -> Result<(), GpuExecError> {
    const CHUNK: usize = 4096;
    if before.len() != after.len() {
        return Err(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"));
    }
    let mut cur_start: Option<usize> = None;
    let mut base = 0usize;
    let total = before.len();
    for (bc, ac) in before.chunks(CHUNK).zip(after.chunks(CHUNK)) {
        if bc == ac {
            if let Some(start) = cur_start.take() {
                f(start..base)?;
            }
        } else {
            for (rel, (&b, &a)) in bc.iter().zip(ac.iter()).enumerate() {
                let idx = base.saturating_add(rel);
                if b != a {
                    if cur_start.is_none() {
                        cur_start = Some(idx);
                    }
                } else if let Some(start) = cur_start.take() {
                    f(start..idx)?;
                }
            }
        }
        base = base.saturating_add(bc.len());
    }
    if let Some(start) = cur_start {
        f(start..total)?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn diff_changed_byte_spans(
    before: &[u8],
    after: &[u8],
) -> Result<Vec<std::ops::Range<usize>>, GpuExecError> {
    let mut spans = Vec::new();
    for_each_changed_byte_span(before, after, |span| {
        spans.push(span);
        Ok(())
    })?;
    Ok(spans)
}

pub(super) fn merge_depth_fallback_logs(dst: &mut Vec<String>, src: &[String]) {
    for log in src {
        if !dst.iter().any(|existing| existing == log) {
            dst.push(log.clone());
        }
    }
}

pub(crate) fn record_ssbo_alias_reject<T>(
    res: Result<T, GpuExecError>,
    rejects: &mut u64,
) -> Result<T, GpuExecError> {
    if matches!(
        res,
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias"
        })
    ) {
        *rejects = rejects.saturating_add(1);
    }
    res
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SsboRangeOwner {
    /// `count` slices from `first` on: one buffer, or several over the same cached window.
    Slices {
        first: usize,
        count: usize,
    },
    SharedGroup(usize),
}

impl SsboRangeOwner {
    pub(crate) const fn slice(index: usize) -> Self {
        Self::Slices {
            first: index,
            count: 1,
        }
    }
}

/// Bytes that a draw may write through a slice whose buffer stays on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WrittenSlice {
    pub(super) slice: usize,
    /// Guest address of the cached window that holds the slice.
    pub(super) entry_base: u64,
    /// First written byte and the number of them, counted from the start of the slice.
    pub(super) offset: usize,
    pub(super) len: usize,
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct FetchedDrawSsbos {
    pub(super) slices: Vec<(ShaderStage, u32, SsboBytes)>,
    pub(super) shared_groups: Vec<OwnedSharedSsboGroup>,
    pub(super) writebacks: Vec<SsboWritebackEntry>,
    pub(super) ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    pub(super) range_min_ends: Vec<u64>,
    pub(super) range_owners: Vec<SsboRangeOwner>,
    pub(super) written: Vec<WrittenSlice>,
    pub(super) any_cap_hit: bool,
    #[cfg(test)]
    pub(super) probed_bytes: u64,
}

impl FetchedDrawSsbos {
    /// Collects what the draw may write in buffers that stay on the GPU.
    pub(super) fn written_ranges_into(&self, out: &mut Vec<WrittenRange>) {
        out.clear();
        for written in &self.written {
            // A surface behind the buffer may have cut the slice short since.
            if let Some((_, _, bytes)) = self.slices.get(written.slice) {
                let left = bytes.len().saturating_sub(written.offset);
                add_written_range(
                    out,
                    written.entry_base,
                    bytes.content_id,
                    bytes.offset.saturating_add(written.offset) as u64,
                    written.len.min(left) as u64,
                );
            }
        }
    }
}

pub(super) fn validate_coalesced_ssbo_span(span_len: u64) -> Result<usize, GpuExecError> {
    if span_len > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias",
        });
    }
    usize::try_from(span_len)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))
}

fn build_ssbo_clusters(acc: &StageSsboAcc) -> Vec<(u64, u64, bool, Vec<usize>)> {
    let n = acc.slices.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| acc.ranges.get(i).map_or(0, |(r, _)| r.gpu_va().get()));
    let mut clusters: Vec<(u64, u64, bool, Vec<usize>)> = Vec::new();
    for idx in order {
        let Some(&(range, writable)) = acc.ranges.get(idx) else {
            continue;
        };
        let start = range.gpu_va().get();
        let end = start.saturating_add(range.len().get());
        if let Some(last) = clusters.last_mut()
            && start < last.1
        {
            last.1 = last.1.max(end);
            last.2 |= writable;
            last.3.push(idx);
        } else {
            clusters.push((start, end, writable, vec![idx]));
        }
    }
    clusters
}

/// Whether every one of `members` is bound from the same cached window.
fn in_one_cached_window(
    slices: &[Option<(ShaderStage, u32, SsboBytes)>],
    members: &[usize],
) -> bool {
    let content = |idx: &usize| {
        let (_, _, bytes) = slices.get(*idx)?.as_ref()?;
        (bytes.content_id != 0).then_some(bytes.content_id)
    };
    let Some(first) = members.first().and_then(content) else {
        return false;
    };
    members.iter().all(|idx| content(idx) == Some(first))
}

/// Coalesces intra-class VA-overlapping SSBO intervals (where at least one member is writable)
/// into shared-backing groups backed by a single `vk::Buffer` (`#286(a)`). Distinct GPU VAs that
/// alias the same physical page are NOT merged here and remain rejected fail-closed by
/// `reject_overlapping_writable_ssbos`.
#[cfg(test)]
pub(super) fn coalesce_overlapping_va_ssbos(
    acc: StageSsboAcc,
    bus: &mut dyn GpuMemoryBus,
    last_err: Option<&mut Option<String>>,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    coalesce_overlapping_va_ssbos_into(acc, Vec::new(), bus, last_err)
}

#[expect(
    clippy::too_many_lines,
    reason = "finds the overlapping buffers of a draw and gives each group one place"
)]
fn coalesce_overlapping_va_ssbos_into(
    mut acc: StageSsboAcc,
    mut out_owners: Vec<SsboRangeOwner>,
    bus: &mut dyn GpuMemoryBus,
    mut last_err: Option<&mut Option<String>>,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    // Fast path for read-only SSBO binds (all 3D draws in practice): no cluster can have
    // `any_writable == true`, so skip cluster building, BTreeMap, and intermediate Vec clones.
    if acc.writebacks.is_empty() && !acc.ranges.iter().any(|&(_, w)| w) {
        let n = acc.slices.len();
        out_owners.clear();
        out_owners.reserve(n);
        for i in 0..n {
            out_owners.push(SsboRangeOwner::slice(i));
            if let (Some((range, _)), Some(min_end)) = (acc.ranges.get(i), acc.min_ends.get_mut(i))
            {
                let end_va = range.gpu_va().get().saturating_add(range.len().get());
                *min_end = (*min_end).min(end_va);
            }
        }
        acc.slices.extend(acc.null_slices);
        return Ok(FetchedDrawSsbos {
            slices: acc.slices,
            shared_groups: Vec::new(),
            writebacks: acc.writebacks,
            ranges: acc.ranges,
            range_min_ends: acc.min_ends,
            range_owners: out_owners,
            written: Vec::new(),
            any_cap_hit: acc.any_cap_hit,
            #[cfg(test)]
            probed_bytes: acc.probed_bytes,
        });
    }
    let mut clusters = build_ssbo_clusters(&acc);
    let mut trimmed_any = false;
    for (start, end, any_writable, members_idx) in &clusters {
        if members_idx.len() >= 2
            && *any_writable
            && end.saturating_sub(*start) > MAX_SSBO_BIND_RANGE
        {
            trimmed_any |= trim_overcap_ssbo_cluster_tails(&mut acc, members_idx);
        }
    }
    if trimmed_any {
        clusters = build_ssbo_clusters(&acc);
    }
    let mut wb_by_binding: BTreeMap<u32, SsboWritebackEntry> = acc
        .writebacks
        .into_iter()
        .map(|wb| (wb.binding, wb))
        .collect();
    let mut slices_opt: Vec<Option<(ShaderStage, u32, SsboBytes)>> =
        acc.slices.into_iter().map(Some).collect();
    let mut out_slices = Vec::new();
    let mut shared_groups = Vec::new();
    let mut out_writebacks = Vec::new();
    let mut out_ranges = Vec::new();
    let mut out_min_ends = Vec::new();
    let mut out_owners = Vec::new();
    let mut out_written = Vec::new();

    for (start, end, any_writable, members_idx) in clusters {
        if any_writable && in_one_cached_window(&slices_opt, &members_idx) {
            // The descriptors name one buffer already, so what one of them writes is what the
            // others read, and the bytes stay where the shader puts them.
            let first = out_slices.len();
            let mut min_end = start;
            for idx in members_idx {
                let (Some(&(range, _)), Some(slice)) = (
                    acc.ranges.get(idx),
                    slices_opt.get_mut(idx).and_then(Option::take),
                ) else {
                    continue;
                };
                let base = range.gpu_va().get();
                let slice_end = base.saturating_add(range.len().get());
                min_end = min_end.max(acc.min_ends.get(idx).copied().unwrap_or(slice_end));
                if let Some(&(from, to)) = acc.dirty_spans.get(idx).filter(|(from, to)| from < to) {
                    wb_by_binding.remove(&slice.1);
                    out_written.push(WrittenSlice {
                        slice: out_slices.len(),
                        entry_base: base.saturating_sub(slice.2.offset as u64),
                        offset: usize::try_from(from.saturating_sub(base))
                            .map_err(|_| SIZE_OVERFLOW)?,
                        len: usize::try_from(to.saturating_sub(from)).map_err(|_| SIZE_OVERFLOW)?,
                    });
                }
                out_slices.push(slice);
            }
            let range = viberden_gpu_core::GpuVAddrRange::new(
                GpuVAddr::new(start),
                ByteLen::new(end.saturating_sub(start)),
            )
            .map_err(|_| SIZE_OVERFLOW)?;
            out_ranges.push((range, true));
            out_min_ends.push(min_end.min(end));
            out_owners.push(SsboRangeOwner::Slices {
                first,
                count: out_slices.len().saturating_sub(first),
            });
        } else if members_idx.len() >= 2 && any_writable {
            let span_len = end.saturating_sub(start);
            let span_usize = match validate_coalesced_ssbo_span(span_len) {
                Ok(v) => v,
                Err(err) => {
                    if let Some(slot) = last_err.as_deref_mut() {
                        *slot = Some(format!(
                            "maxwell3d_ssbo_overlapping_writable_alias: coalesced SSBO cluster 0x{start:x}..0x{end:x} span=0x{span_len:x} exceeds MAX_SSBO_BIND_RANGE=0x{MAX_SSBO_BIND_RANGE:x} (members={})",
                            members_idx.len()
                        ));
                    }
                    return Err(err);
                }
            };
            let mut group_bytes = vec![0u8; span_usize];
            bus.read_gpu(GpuVAddr::new(start), &mut group_bytes)?;
            let mut group_members = Vec::with_capacity(members_idx.len());
            let mut readback_binding = None;
            let mut min_logical_va: Option<u64> = None;
            let mut group_min_end = start;
            for idx in members_idx {
                let Some(&(range, writable)) = acc.ranges.get(idx) else {
                    continue;
                };
                let member_end = range.gpu_va().get().saturating_add(range.len().get());
                let member_min_end = acc.min_ends.get(idx).copied().unwrap_or(member_end);
                group_min_end = group_min_end.max(member_min_end);
                if let Some((stage, binding, _)) = slices_opt.get_mut(idx).and_then(Option::take) {
                    let offset = range.gpu_va().get().saturating_sub(start);
                    group_members.push((stage, binding, offset, range.len().get()));
                    if writable && readback_binding.is_none() {
                        readback_binding = Some(binding);
                    }
                    if let Some(wb) = wb_by_binding.remove(&binding) {
                        let va = wb.guest_va.get();
                        min_logical_va = Some(min_logical_va.map_or(va, |m| m.min(va)));
                    }
                }
            }
            let rb_binding = readback_binding
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let wb_va = min_logical_va.unwrap_or(start).max(start);
            let wb_sub_offset = usize::try_from(wb_va.saturating_sub(start))
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let upload_logical = group_bytes
                .get(wb_sub_offset..)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                .to_vec();
            let group_range =
                viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(start), ByteLen::new(span_len))
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let group_idx = shared_groups.len();
            out_ranges.push((group_range, true));
            out_min_ends.push(group_min_end.min(end));
            out_owners.push(SsboRangeOwner::SharedGroup(group_idx));
            out_writebacks.push(SsboWritebackEntry {
                binding: rb_binding,
                guest_va: GpuVAddr::new(wb_va),
                sub_offset: wb_sub_offset,
                upload_logical,
            });
            shared_groups.push(OwnedSharedSsboGroup {
                readback_binding: rb_binding,
                writable: true,
                bytes: group_bytes,
                members: group_members,
            });
        } else {
            for idx in members_idx {
                if let Some(&(range, writable)) = acc.ranges.get(idx) {
                    let end_va = range.gpu_va().get().saturating_add(range.len().get());
                    let min_end = acc.min_ends.get(idx).copied().unwrap_or(end_va).min(end_va);
                    if let Some(slice) = slices_opt.get_mut(idx).and_then(Option::take) {
                        let slice_idx = out_slices.len();
                        out_ranges.push((range, writable));
                        out_min_ends.push(min_end);
                        out_owners.push(SsboRangeOwner::slice(slice_idx));
                        if writable && let Some(wb) = wb_by_binding.remove(&slice.1) {
                            out_writebacks.push(wb);
                        }
                        out_slices.push(slice);
                    }
                }
            }
        }
    }
    out_slices.extend(acc.null_slices);
    Ok(FetchedDrawSsbos {
        slices: out_slices,
        shared_groups,
        writebacks: out_writebacks,
        ranges: out_ranges,
        range_min_ends: out_min_ends,
        range_owners: out_owners,
        written: out_written,
        any_cap_hit: acc.any_cap_hit,
        #[cfg(test)]
        probed_bytes: acc.probed_bytes,
    })
}

/// Trims greedy SSBO probe tails that extend past the start of a non-SSBO resource (texture,
/// storage image, RT, or ZETA) whenever that resource starts at or past the SSBO's required
/// `min_end`. Genuine overlaps (`other_start < min_end`) are untouched and fail closed.
pub(super) fn trim_greedy_draw_ssbos_against_non_ssbos(
    ssbos: &mut FetchedDrawSsbos,
    non_ssbo_ranges: &[viberden_gpu_core::GpuVAddrRange],
) {
    if non_ssbo_ranges.is_empty() {
        return;
    }
    for (slot_idx, (range, _writable)) in ssbos.ranges.iter_mut().enumerate() {
        let start = range.gpu_va().get();
        let end = start.saturating_add(range.len().get());
        let min_end = ssbos
            .range_min_ends
            .get(slot_idx)
            .copied()
            .unwrap_or(end)
            .min(end);
        let mut cut: Option<u64> = None;
        for other in non_ssbo_ranges {
            let other_start = other.gpu_va().get();
            if other_start >= min_end && other_start < end {
                cut = Some(cut.map_or(other_start, |c| c.min(other_start)));
            }
        }
        let Some(cut_va) = cut else { continue };
        let new_end = cut_va & !3;
        if new_end < min_end || new_end >= end {
            continue;
        }
        let new_len = new_end.saturating_sub(start);
        let Ok(new_len_usize) = usize::try_from(new_len) else {
            continue;
        };
        let Ok(new_range) =
            viberden_gpu_core::GpuVAddrRange::new(range.gpu_va(), ByteLen::new(new_len))
        else {
            continue;
        };
        *range = new_range;
        match ssbos.range_owners.get(slot_idx).copied() {
            Some(SsboRangeOwner::Slices { first, count }) => {
                let owned = ssbos.slices.iter().skip(first).take(count);
                let base = owned.map(|(_, _, bytes)| bytes.offset).min().unwrap_or(0);
                for (_, binding, bytes) in ssbos.slices.iter_mut().skip(first).take(count) {
                    let into_range = bytes.offset.saturating_sub(base);
                    bytes.truncate(new_len_usize.saturating_sub(into_range));
                    let b = *binding;
                    if let Some(wb) = ssbos.writebacks.iter_mut().find(|w| w.binding == b) {
                        wb.upload_logical
                            .truncate(new_len_usize.saturating_sub(wb.sub_offset));
                    }
                }
            }
            Some(SsboRangeOwner::SharedGroup(g_idx)) => {
                if let Some(group) = ssbos.shared_groups.get_mut(g_idx) {
                    group.bytes.truncate(new_len_usize);
                    for &mut (_, _, offset, ref mut member_len) in &mut group.members {
                        let max_member = new_len.saturating_sub(offset);
                        if *member_len > max_member {
                            *member_len = max_member;
                        }
                    }
                    let rb = group.readback_binding;
                    if let Some(wb) = ssbos.writebacks.iter_mut().find(|w| w.binding == rb) {
                        wb.upload_logical
                            .truncate(new_len_usize.saturating_sub(wb.sub_offset));
                    }
                }
            }
            None => {}
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches VS and FS SSBOs with optional Ampere inline root tables and alias tracking"
)]
pub(super) fn fetch_all_draw_ssbos_recorded_into<C: AsRef<[u8]>>(
    first_stage: ShaderStage,
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    opt_stages: Option<&OptionalDrawStages>,
    cbufs: &[(ShaderStage, u32, C)],
    native_root_tables: Option<&NativeRootTables>,
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    probed_bytes: &mut u64,
    alias_rejects: &mut u64,
    mut last_err: Option<&mut Option<String>>,
    mut content_cache: Option<&mut SsboContentCache>,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    perf: Option<&Vk3dPerfAtomics>,
    mut acc: StageSsboAcc,
    out_owners: Vec<SsboRangeOwner>,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    let mut pass = 0usize;
    loop {
        let mut fetch_res = fetch_stage_ssbos_with_root_tables(
            first_stage,
            vs_ssbos,
            cbufs,
            native_root_tables,
            effective_align,
            bus,
            &mut acc,
            content_cache.as_deref_mut(),
            dirty_surfaces,
            perf,
        );
        if fetch_res.is_ok()
            && let Some(opt) = opt_stages
        {
            fetch_res = opt.try_for_each_stage(|stage, _, tr| {
                fetch_stage_ssbos_with_root_tables(
                    stage,
                    &tr.resources.ssbos,
                    cbufs,
                    native_root_tables,
                    effective_align,
                    bus,
                    &mut acc,
                    content_cache.as_deref_mut(),
                    dirty_surfaces,
                    perf,
                )
            });
        }
        let fetch_res = fetch_res.and_then(|()| {
            fetch_stage_ssbos_with_root_tables(
                ShaderStage::Fragment,
                fs_ssbos,
                cbufs,
                native_root_tables,
                effective_align,
                bus,
                &mut acc,
                content_cache.as_deref_mut(),
                dirty_surfaces,
                perf,
            )
        });
        // #286 [D2]: Always account for bytes already probed from guest memory, even if a later
        // binding fails or the draw is subsequently rejected for overlapping writable SSBO aliases.
        *probed_bytes = probed_bytes.saturating_add(acc.probed_bytes);
        fetch_res?;
        // Looking up one buffer may replace the window of an earlier one, and a write through the
        // replaced buffer would be lost.
        let replaced = acc.keep_writes_on_gpu
            && !acc.writebacks.is_empty()
            && content_cache.as_deref().is_some_and(|cache| {
                cache.any_retired(acc.slices.iter().map(|(_, _, bytes)| bytes.content_id))
            });
        if !replaced {
            break;
        }
        pass = pass.saturating_add(1);
        acc.clear();
        acc.keep_writes_on_gpu = pass < SETTLE_PASSES;
    }
    let coalesced = record_ssbo_alias_reject(
        coalesce_overlapping_va_ssbos_into(acc, out_owners, bus, last_err.as_deref_mut()),
        alias_rejects,
    )?;
    record_ssbo_alias_reject(
        reject_overlapping_writable_ssbos_diag(&coalesced.ranges, bus, last_err),
        alias_rejects,
    )?;
    Ok(coalesced)
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test entry point that passes each production input through"
)]
fn fetch_all_draw_ssbos_recorded<C: AsRef<[u8]>>(
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, C)],
    native_root_tables: Option<&NativeRootTables>,
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    probed_bytes: &mut u64,
    alias_rejects: &mut u64,
    last_err: Option<&mut Option<String>>,
    content_cache: Option<&mut SsboContentCache>,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    perf: Option<&Vk3dPerfAtomics>,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    fetch_all_draw_ssbos_recorded_into(
        ShaderStage::Vertex,
        vs_ssbos,
        fs_ssbos,
        None,
        cbufs,
        native_root_tables,
        effective_align,
        bus,
        probed_bytes,
        alias_rejects,
        last_err,
        content_cache,
        dirty_surfaces,
        perf,
        StageSsboAcc::default(),
        Vec::new(),
    )
}

const DRAW_SSBO_MEMO_CAP: usize = 4096;

pub(super) fn draw_ssbos_memo_eligible(vs_ssbos: &[SsboBinding], fs_ssbos: &[SsboBinding]) -> bool {
    if vs_ssbos.is_empty() && fs_ssbos.is_empty() {
        return false;
    }
    vs_ssbos.iter().chain(fs_ssbos.iter()).all(|ssbo| {
        !ssbo.writable
            && PointerTable::unpack(ssbo.cbuf_byte_offset).is_none()
            && split_table_entry(ssbo.cbuf_byte_offset).1.is_none()
    })
}

fn find_cbuf_id<C: AsRef<[u8]>>(
    cbufs: &[(ShaderStage, u32, C)],
    cbuf_ids: &[u64],
    stage: ShaderStage,
    slot: u32,
) -> Option<u64> {
    if cbufs.len() != cbuf_ids.len() {
        return None;
    }
    for ((st, b, _), &cid) in cbufs.iter().zip(cbuf_ids.iter()) {
        if *st == stage && *b == slot {
            return (cid != 0).then_some(cid);
        }
    }
    None
}

fn hash_draw_ssbo_memo_key<C: AsRef<[u8]>>(
    vs_key: ShaderCacheKey,
    fs_key: ShaderCacheKey,
    first_stage: ShaderStage,
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, C)],
    cbuf_ids: &[u64],
    native_root_tables: Option<&NativeRootTables>,
) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let mut h = crate::resident_surfaces::FxHasher::default();
    vs_key.hash(&mut h);
    fs_key.hash(&mut h);
    first_stage.hash(&mut h);
    let mut seen_cbufs: [(ShaderStage, u32); 16] = [(ShaderStage::Vertex, 0); 16];
    let mut seen_cbuf_len = 0usize;
    let mut seen_roots: [u32; 8] = [0; 8];
    let mut seen_root_len = 0usize;
    for (stage, list) in [(first_stage, vs_ssbos), (ShaderStage::Fragment, fs_ssbos)] {
        for ssbo in list {
            if NativeRootTables::is_bank(ssbo.cbuf_binding) {
                if seen_roots
                    .get(..seen_root_len)
                    .is_some_and(|s| s.contains(&ssbo.cbuf_binding))
                {
                    continue;
                }
                let slot = seen_roots.get_mut(seen_root_len)?;
                *slot = ssbo.cbuf_binding;
                seen_root_len = seen_root_len.saturating_add(1);
                ssbo.cbuf_binding.hash(&mut h);
                native_root_tables
                    .and_then(|rt| rt.data(ssbo.cbuf_binding))
                    .hash(&mut h);
            } else {
                if seen_cbufs
                    .get(..seen_cbuf_len)
                    .is_some_and(|s| s.contains(&(stage, ssbo.cbuf_binding)))
                {
                    continue;
                }
                let cid = find_cbuf_id(cbufs, cbuf_ids, stage, ssbo.cbuf_binding)?;
                let slot = seen_cbufs.get_mut(seen_cbuf_len)?;
                *slot = (stage, ssbo.cbuf_binding);
                seen_cbuf_len = seen_cbuf_len.saturating_add(1);
                stage.hash(&mut h);
                ssbo.cbuf_binding.hash(&mut h);
                cid.hash(&mut h);
            }
        }
    }
    Some(h.finish())
}

struct DrawSsboMemoEntry {
    vs_key: ShaderCacheKey,
    fs_key: ShaderCacheKey,
    first_stage: ShaderStage,
    ssbo_cbuf_ids: Box<[(ShaderStage, u32, u64)]>,
    root_banks: Box<[(u32, Option<[u32; NativeRootTables::WORDS_PER_TABLE]>)]>,
    cache_mutation_gen: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    ro_entries: Box<[(u64, u64)]>,
    slices: Box<[(ShaderStage, u32, SsboBytes)]>,
    ranges: Box<[(viberden_gpu_core::GpuVAddrRange, bool)]>,
    range_min_ends: Box<[u64]>,
    range_owners: Box<[SsboRangeOwner]>,
    any_cap_hit: bool,
}

#[derive(Default)]
pub(super) struct DrawSsboMemoTable {
    last: Option<(u64, DrawSsboMemoEntry)>,
    map: FxHashMap<u64, DrawSsboMemoEntry>,
}

impl DrawSsboMemoTable {
    fn get_mut(&mut self, hash: u64) -> Option<&mut DrawSsboMemoEntry> {
        if self.last.as_ref().is_some_and(|(h, _)| *h == hash) {
            return self.last.as_mut().map(|(_, e)| e);
        }
        if let Some(entry) = self.map.remove(&hash) {
            if let Some((old_hash, old_entry)) = self.last.replace((hash, entry)) {
                if self.map.len() >= DRAW_SSBO_MEMO_CAP {
                    self.map.clear();
                }
                self.map.insert(old_hash, old_entry);
            }
            return self.last.as_mut().map(|(_, e)| e);
        }
        None
    }

    fn insert(&mut self, hash: u64, entry: DrawSsboMemoEntry) {
        if let Some((old_hash, old_entry)) = self.last.replace((hash, entry))
            && old_hash != hash
        {
            if self.map.len() >= DRAW_SSBO_MEMO_CAP {
                self.map.clear();
            }
            self.map.insert(old_hash, old_entry);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validates RO draw SSBO memo against shader/cbuf/root-table identity and cache epochs"
    )]
    pub(super) fn try_get_into<C: AsRef<[u8]>>(
        &mut self,
        hash: u64,
        vs_key: ShaderCacheKey,
        fs_key: ShaderCacheKey,
        first_stage: ShaderStage,
        cbufs: &[(ShaderStage, u32, C)],
        cbuf_ids: &[u64],
        native_root_tables: Option<&NativeRootTables>,
        ssbo_cache: &mut SsboContentCache,
        dirty_ssbos: &DirtySsboIndex,
        bus: &dyn GpuMemoryBus,
        mut acc: StageSsboAcc,
        mut owners: Vec<SsboRangeOwner>,
    ) -> Result<FetchedDrawSsbos, (StageSsboAcc, Vec<SsboRangeOwner>)> {
        let Some(m) = self.get_mut(hash) else {
            return Err((acc, owners));
        };
        if m.vs_key != vs_key
            || m.fs_key != fs_key
            || m.first_stage != first_stage
            || m.cache_mutation_gen != ssbo_cache.mutation_gen()
        {
            return Err((acc, owners));
        }
        for &(stage, slot, saved_cid) in &m.ssbo_cbuf_ids {
            if find_cbuf_id(cbufs, cbuf_ids, stage, slot) != Some(saved_cid) {
                return Err((acc, owners));
            }
        }
        for (bank, saved_words) in &m.root_banks {
            if saved_words.as_ref() != native_root_tables.and_then(|rt| rt.data(*bank)) {
                return Err((acc, owners));
            }
        }
        let (cur_gmmu, cur_host) = if m.any_cap_hit {
            effective_mapping_epochs(bus)
        } else {
            (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
        };
        if cur_gmmu != Some(m.gmmu_gen) || cur_host != m.host_epoch {
            return Err((acc, owners));
        }
        let cur_armed = bus.armed_invalidation_epoch();
        let cur_global = bus.global_write_epoch();
        let cur_dirty_ssbo_gen = dirty_ssbos.mutation_gen();
        for &(entry_base, cid) in &m.ro_entries {
            if !ssbo_cache.validate_ro_entry_unchanged(
                entry_base,
                cid,
                cur_gmmu,
                cur_host,
                cur_armed,
                cur_global,
                cur_dirty_ssbo_gen,
                bus,
            ) {
                return Err((acc, owners));
            }
        }
        acc.slices.extend(m.slices.iter().cloned());
        acc.ranges.extend(m.ranges.iter().copied());
        acc.min_ends.extend(m.range_min_ends.iter().copied());
        owners.extend(m.range_owners.iter().copied());
        Ok(FetchedDrawSsbos {
            slices: acc.slices,
            shared_groups: Vec::new(),
            writebacks: acc.writebacks,
            ranges: acc.ranges,
            range_min_ends: acc.min_ends,
            range_owners: owners,
            written: Vec::new(),
            any_cap_hit: m.any_cap_hit,
            #[cfg(test)]
            probed_bytes: 0,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "stores validated RO draw SSBO memo entry from freshly fetched bindings"
    )]
    pub(super) fn store_from<C: AsRef<[u8]>>(
        &mut self,
        hash: u64,
        vs_key: ShaderCacheKey,
        fs_key: ShaderCacheKey,
        first_stage: ShaderStage,
        vs_ssbos: &[SsboBinding],
        fs_ssbos: &[SsboBinding],
        cbufs: &[(ShaderStage, u32, C)],
        cbuf_ids: &[u64],
        native_root_tables: Option<&NativeRootTables>,
        ssbo_cache: &SsboContentCache,
        bus: &dyn GpuMemoryBus,
        fetched: &FetchedDrawSsbos,
    ) {
        if !fetched.writebacks.is_empty()
            || !fetched.shared_groups.is_empty()
            || !fetched.written.is_empty()
            || fetched.ranges.iter().any(|&(_, w)| w)
        {
            return;
        }
        let (cur_gmmu, cur_host) = if fetched.any_cap_hit {
            effective_mapping_epochs(bus)
        } else {
            (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
        };
        let Some(gmmu_gen) = cur_gmmu else {
            return;
        };
        let mut ro_entries: Vec<(u64, u64)> = Vec::with_capacity(fetched.ranges.len());
        for (i, &(range, _)) in fetched.ranges.iter().enumerate() {
            let Some((_, _, bytes)) = fetched.slices.get(i) else {
                return;
            };
            if bytes.content_id == 0 {
                return;
            }
            let Ok(off_u64) = u64::try_from(bytes.offset) else {
                return;
            };
            let entry_base = range.gpu_va().get().saturating_sub(off_u64);
            let pair = (entry_base, bytes.content_id);
            if !ro_entries.contains(&pair) {
                ro_entries.push(pair);
            }
        }
        let mut ssbo_cbuf_ids: Vec<(ShaderStage, u32, u64)> = Vec::new();
        let mut root_banks: Vec<(u32, Option<[u32; NativeRootTables::WORDS_PER_TABLE]>)> =
            Vec::new();
        for (stage, list) in [(first_stage, vs_ssbos), (ShaderStage::Fragment, fs_ssbos)] {
            for ssbo in list {
                if NativeRootTables::is_bank(ssbo.cbuf_binding) {
                    if !root_banks.iter().any(|(b, _)| *b == ssbo.cbuf_binding) {
                        let words = native_root_tables
                            .and_then(|rt| rt.data(ssbo.cbuf_binding))
                            .copied();
                        root_banks.push((ssbo.cbuf_binding, words));
                    }
                } else if !ssbo_cbuf_ids
                    .iter()
                    .any(|(st, s, _)| *st == stage && *s == ssbo.cbuf_binding)
                {
                    let Some(cid) = find_cbuf_id(cbufs, cbuf_ids, stage, ssbo.cbuf_binding) else {
                        return;
                    };
                    ssbo_cbuf_ids.push((stage, ssbo.cbuf_binding, cid));
                }
            }
        }
        self.insert(
            hash,
            DrawSsboMemoEntry {
                vs_key,
                fs_key,
                first_stage,
                ssbo_cbuf_ids: ssbo_cbuf_ids.into_boxed_slice(),
                root_banks: root_banks.into_boxed_slice(),
                cache_mutation_gen: ssbo_cache.mutation_gen(),
                gmmu_gen,
                host_epoch: cur_host,
                ro_entries: ro_entries.into_boxed_slice(),
                slices: fetched.slices.clone().into_boxed_slice(),
                ranges: fetched.ranges.clone().into_boxed_slice(),
                range_min_ends: fetched.range_min_ends.clone().into_boxed_slice(),
                range_owners: fetched.range_owners.clone().into_boxed_slice(),
                any_cap_hit: fetched.any_cap_hit,
            },
        );
    }
}

pub(super) fn hash_draw_ssbo_memo_for<C: AsRef<[u8]>>(
    vs_key: ShaderCacheKey,
    fs_key: ShaderCacheKey,
    first_stage: ShaderStage,
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, C)],
    cbuf_ids: &[u64],
    native_root_tables: Option<&NativeRootTables>,
) -> Option<u64> {
    hash_draw_ssbo_memo_key(
        vs_key,
        fs_key,
        first_stage,
        vs_ssbos,
        fs_ssbos,
        cbufs,
        cbuf_ids,
        native_root_tables,
    )
}

#[cfg(test)]
type LegacyFetchedDrawSsbos = (
    Vec<(ShaderStage, u32, Vec<u8>)>,
    Vec<SsboWritebackEntry>,
    bool,
    u64,
);

#[cfg(test)]
pub(super) fn fetch_all_draw_ssbos(
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<LegacyFetchedDrawSsbos, GpuExecError> {
    let mut probed = 0u64;
    let mut rejects = 0u64;
    let res = fetch_all_draw_ssbos_recorded(
        vs_ssbos,
        fs_ssbos,
        cbufs,
        None,
        effective_align,
        bus,
        &mut probed,
        &mut rejects,
        None,
        None,
        None,
        None,
    )?;
    Ok((
        res.slices
            .into_iter()
            .map(|(st, b, bytes)| (st, b, bytes.to_vec()))
            .collect(),
        res.writebacks,
        res.any_cap_hit,
        res.probed_bytes,
    ))
}

#[cfg(test)]
mod draw_ssbo_memo_tests {
    use viberden_gpu_core::maxwell::GpuMemoryReader;

    use super::*;

    const BASE_VA: u64 = 0x1_0000_0000;

    struct MemoBus {
        ram: Vec<u8>,
        global_ep: u64,
        region_ep: u64,
        armed_ep: u64,
    }

    impl MemoBus {
        fn new(size: usize) -> Self {
            Self {
                ram: vec![0x42u8; size],
                global_ep: 1,
                region_ep: 1,
                armed_ep: 1,
            }
        }
    }

    impl GpuMemoryReader for MemoBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let off = usize::try_from(gpu_va.get().checked_sub(BASE_VA).ok_or(
                GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(dst.len() as u64),
                },
            )?)
            .unwrap_or(usize::MAX);
            let src = self.ram.get(off..off.saturating_add(dst.len())).ok_or(
                GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(dst.len() as u64),
                },
            )?;
            dst.copy_from_slice(src);
            Ok(())
        }
    }

    impl GpuMemoryBus for MemoBus {
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn global_write_epoch(&self) -> Option<u64> {
            Some(self.global_ep)
        }
        fn armed_invalidation_epoch(&self) -> Option<u64> {
            Some(self.armed_ep)
        }
        fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
            (region_idx == 0).then_some(self.region_ep)
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(1)
        }
        fn host_mapping_epoch(&self) -> Option<u64> {
            Some(1)
        }
        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            let off = gpu_va
                .get()
                .checked_sub(BASE_VA)
                .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
            if off.saturating_add(len.get()) > self.ram.len() as u64 {
                return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
            }
            out.push((off, len.get()));
            Ok(())
        }
        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            len: ByteLen,
        ) -> Result<Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>, GpuExecError>
        {
            let first = gpu_va.get() >> 12;
            let last = gpu_va.get().saturating_add(len.get()).saturating_sub(1) >> 12;
            Ok(Some(
                (first..=last)
                    .map(|p| {
                        (
                            viberden_types::PageIndex::new(p),
                            viberden_types::ContentEpoch::new(self.region_ep),
                        )
                    })
                    .collect(),
            ))
        }
    }

    #[test]
    fn draw_ssbo_memo_hits_and_invalidates_on_cache_mutation_or_epoch() {
        let ro_vs = SsboBinding {
            binding: 0,
            cbuf_binding: 2,
            cbuf_byte_offset: 0,
            min_byte_range: 16,
            size_follows: true,
            writable: false,
            array: None,
            write_extent: viberden_shader::SsboWriteExtent::default(),
        };
        let ro_root = SsboBinding {
            binding: 1,
            cbuf_binding: NativeRootTables::FIRST_BANK,
            cbuf_byte_offset: 0,
            min_byte_range: 16,
            size_follows: true,
            writable: false,
            array: None,
            write_extent: viberden_shader::SsboWriteExtent::default(),
        };
        let mut rw = ro_vs.clone();
        rw.writable = true;
        let mut indirect = ro_vs.clone();
        indirect.cbuf_byte_offset = viberden_shader::ir::pack_table_entry(0, 8).unwrap();
        let mut ptab = ro_vs.clone();
        ptab.cbuf_byte_offset = PointerTable {
            holder: 0,
            first: 0,
            stride: 0,
        }
        .pack(TablePart::Memory)
        .unwrap();

        assert!(draw_ssbos_memo_eligible(&[ro_vs.clone()], &[ro_root.clone()]));
        assert!(!draw_ssbos_memo_eligible(&[], &[]));
        assert!(!draw_ssbos_memo_eligible(&[rw], &[]));
        assert!(!draw_ssbos_memo_eligible(&[indirect], &[]));
        assert!(!draw_ssbos_memo_eligible(&[ptab], &[]));

        let mut bus = MemoBus::new(0x4000);
        let dirty_ssbos = Arc::new(DirtySsboIndex::default());
        let mut ssbo_cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            ..SsboContentCache::default()
        };
        let mut memo = DrawSsboMemoTable::default();
        let vs_key = ShaderCacheKey([1u8; 32]);
        let fs_key = ShaderCacheKey([2u8; 32]);

        let mut cbuf0 = [0u8; 16];
        cbuf0[0..8].copy_from_slice(&(BASE_VA + 0x100).to_le_bytes());
        cbuf0[8..16].copy_from_slice(&0x40u64.to_le_bytes());
        let cbufs = vec![(ShaderStage::Vertex, 2u32, cbuf0.to_vec())];
        let cbuf_ids = vec![101u64];

        let mut rt = NativeRootTables::new();
        rt.select(0);
        let addr_root = BASE_VA + 0x200;
        let _ = rt.load(addr_root as u32);
        let _ = rt.load((addr_root >> 32) as u32);
        let _ = rt.load(0x40);
        let _ = rt.load(0);

        let vs_ssbos = [ro_vs];
        let fs_ssbos = [ro_root];
        let hash = hash_draw_ssbo_memo_for(
            vs_key,
            fs_key,
            ShaderStage::Vertex,
            &vs_ssbos,
            &fs_ssbos,
            &cbufs,
            &cbuf_ids,
            Some(&rt),
        )
        .unwrap();

        let mut probed = 0u64;
        let mut rejects = 0u64;
        let fetched = fetch_all_draw_ssbos_recorded_into(
            ShaderStage::Vertex,
            &vs_ssbos,
            &fs_ssbos,
            None,
            &cbufs,
            Some(&rt),
            16,
            &mut bus,
            &mut probed,
            &mut rejects,
            None,
            Some(&mut ssbo_cache),
            None,
            None,
            StageSsboAcc::default(),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(fetched.slices.len(), 2);
        memo.store_from(
            hash,
            vs_key,
            fs_key,
            ShaderStage::Vertex,
            &vs_ssbos,
            &fs_ssbos,
            &cbufs,
            &cbuf_ids,
            Some(&rt),
            &ssbo_cache,
            &bus,
            &fetched,
        );

        // 1. Exact RO hit returns both slices.
        let Ok(hit) = memo.try_get_into(
            hash,
            vs_key,
            fs_key,
            ShaderStage::Vertex,
            &cbufs,
            &cbuf_ids,
            Some(&rt),
            &mut ssbo_cache,
            &dirty_ssbos,
            &bus,
            StageSsboAcc::default(),
            Vec::new(),
        ) else {
            panic!("expected draw SSBO memo hit");
        };
        assert_eq!(hit.slices.len(), 2);

        // 2. Changed cbuf_id misses.
        assert!(
            memo.try_get_into(
                hash,
                vs_key,
                fs_key,
                ShaderStage::Vertex,
                &cbufs,
                &[102u64],
                Some(&rt),
                &mut ssbo_cache,
                &dirty_ssbos,
                &bus,
                StageSsboAcc::default(),
                Vec::new(),
            )
            .is_err()
        );

        // 3. Changed NativeRootTables bank 24 misses.
        let mut rt2 = rt.clone();
        rt2.select(0);
        let _ = rt2.load((BASE_VA + 0x300) as u32);
        assert!(
            memo.try_get_into(
                hash,
                vs_key,
                fs_key,
                ShaderStage::Vertex,
                &cbufs,
                &cbuf_ids,
                Some(&rt2),
                &mut ssbo_cache,
                &dirty_ssbos,
                &bus,
                StageSsboAcc::default(),
                Vec::new(),
            )
            .is_err()
        );

        // 4. CPU write bumping epoch invalidates memo.
        bus.global_ep += 1;
        bus.armed_ep += 1;
        bus.region_ep += 1;
        assert!(
            memo.try_get_into(
                hash,
                vs_key,
                fs_key,
                ShaderStage::Vertex,
                &cbufs,
                &cbuf_ids,
                Some(&rt),
                &mut ssbo_cache,
                &dirty_ssbos,
                &bus,
                StageSsboAcc::default(),
                Vec::new(),
            )
            .is_err()
        );

        // 5. `ssbo_cache` mutation (`sync_landed_ssbos`) invalidates memo even at unchanged epochs.
        let mut bus2 = MemoBus::new(0x4000);
        let cid0 = fetched.slices[0].2.content_id;
        dirty_ssbos.push_host_sync(BASE_VA, cid0);
        ssbo_cache.sync_landed_ssbos(&mut bus2);
        assert!(
            memo.try_get_into(
                hash,
                vs_key,
                fs_key,
                ShaderStage::Vertex,
                &cbufs,
                &cbuf_ids,
                Some(&rt),
                &mut ssbo_cache,
                &dirty_ssbos,
                &bus2,
                StageSsboAcc::default(),
                Vec::new(),
            )
            .is_err()
        );
    }
}
