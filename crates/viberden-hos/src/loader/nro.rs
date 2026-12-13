//! Fail-closed `NRO0` + optional `MOD0` parser and `KPageTable` 3-step `PendingZero` loader.
//!
//! Binary layout verified against `Vibeden/src/core/loader/nro.cpp` and Horizon NRO0/MOD0 ABI.

use std::error::Error;
use std::fmt;

use viberden_memory_model::KernelZeroKind;
use viberden_types::{ByteLen, GUEST_PAGE_MASK, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr};

use crate::loader::{LoaderError, check_bounds, read_array, read_u32_le, slice_at};
use crate::memory_types::{MemoryPermission, MemoryState};
use crate::page_table::{FreshMapReservation, KPageTable, PageTableError, ZeroedPhysicalReceipt};
use crate::published_table::{MappingChangeBatch, PublishedPageTable};

/// Size of the `NRO0` binary header in bytes (`0x80`).
pub const NRO_HEADER_SIZE: usize = 0x80;
/// Size of the optional `MOD0` header in bytes (`0x1C`).
pub const MOD0_HEADER_SIZE: usize = 0x1C;

const NRO0_MAGIC: [u8; 4] = *b"NRO0";
const MOD0_MAGIC: [u8; 4] = *b"MOD0";

/// Segment `(file_offset, size)` pair inside an [`NroHeader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NroSegment {
    /// Offset from the start of the NRO image in bytes.
    pub file_offset: u32,
    /// Segment byte length in the file.
    pub size: u32,
}

/// Parsed `NRO0` header (`0x80` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NroHeader {
    /// Offset to the optional `MOD0` header (`0` when absent).
    pub mod_offset: u32,
    /// Total NRO image size in bytes (excluding any trailing `ASET` asset section).
    pub size: u32,
    /// Executable `.text` segment.
    pub text: NroSegment,
    /// Read-only `.rodata` segment.
    pub ro: NroSegment,
    /// Initialized read-write `.data` segment.
    pub data: NroSegment,
    /// Zero-initialized `.bss` size in bytes.
    pub bss_size: u32,
    /// 32-byte module build identifier (`0x40..0x60`).
    pub build_id: [u8; 32],
}

/// Parsed optional `MOD0` dynamic-linking header (`0x1C` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mod0Header {
    /// Relative offset to `.dynamic`.
    pub dynamic_offset: u32,
    /// Relative offset to `.bss` start.
    pub bss_start_offset: u32,
    /// Relative offset to `.bss` end.
    pub bss_end_offset: u32,
    /// Relative offset to `.eh_frame_hdr` start.
    pub eh_frame_hdr_start_offset: u32,
    /// Relative offset to `.eh_frame_hdr` end.
    pub eh_frame_hdr_end_offset: u32,
    /// Relative offset to the runtime `nn::ro::detail::Module` object.
    pub runtime_module_offset: u32,
}

/// Validated `NRO0` image metadata plus optional `MOD0` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NroImage {
    /// Validated `NRO0` header.
    pub header: NroHeader,
    /// Optional validated `MOD0` header when `header.mod_offset != 0`.
    pub mod0: Option<Mod0Header>,
}

/// Single planned virtual segment for loading an [`NroImage`] into [`KPageTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NroLoadSegment {
    /// Target guest virtual address.
    pub va: GuestVAddr,
    /// Source offset in the raw NRO byte buffer.
    pub file_offset: u32,
    /// Number of initialized bytes copied from the NRO file.
    pub file_size: u32,
    /// Total mapped virtual/physical byte length (`file_size + bss_size`).
    pub mem_size: ByteLen,
    /// Trailing zero-initialized `.bss` byte length.
    pub bss_size: ByteLen,
    /// Horizon [`MemoryState`] (`Code` or `CodeData`).
    pub state: MemoryState,
    /// Horizon [`MemoryPermission`] (`READ_EXECUTE`, `READ`, or `READ_WRITE`).
    pub permission: MemoryPermission,
}

/// Pure, pre-validated virtual memory layout plan for an [`NroImage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NroLoadPlan {
    /// Base virtual address at which the NRO is loaded.
    pub base_va: GuestVAddr,
    /// Total virtual span from `base_va` to the end of the last segment.
    pub total_size: ByteLen,
    /// Non-empty segments to reserve and map (`.text`, optional `.ro`, optional `.data + .bss`).
    pub segments: Vec<NroLoadSegment>,
}

/// Outcome of [`load_nro_into_page_table`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NroLoadResult {
    /// Validated load plan that was mapped.
    pub plan: NroLoadPlan,
    /// Ordered [`MappingChangeBatch`]es committed to `KPageTable` and applied to `PublishedPageTable`.
    pub batches: Vec<MappingChangeBatch>,
}

/// Structured error returned by [`load_nro_into_page_table`], returning every uncommitted physical
/// allocation so callers never leak physical frames and surfacing any rollback [`PageTableError`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NroLoadError {
    /// Primary failure that aborted the NRO load.
    pub cause: LoaderError,
    /// Every `(paddr, len)` allocated by `alloc_paddr` that was not committed to `KPageTable`.
    pub unmapped_paddrs: Vec<(GuestPAddr, ByteLen)>,
    /// Any [`PageTableError`] returned while aborting pending `PendingZero` reservations.
    pub abort_errors: Vec<PageTableError>,
}

impl fmt::Display for NroLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NRO load failed: {} (unmapped_paddrs={}, abort_errors={})",
            self.cause,
            self.unmapped_paddrs.len(),
            self.abort_errors.len()
        )
    }
}

impl Error for NroLoadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.cause)
    }
}

impl NroImage {
    /// Parses and validates an `NRO0` binary (and optional `MOD0` header) fail-closed.
    pub fn parse(data: &[u8]) -> Result<Self, LoaderError> {
        if data.len() < NRO_HEADER_SIZE {
            return Err(LoaderError::Truncated {
                needed: NRO_HEADER_SIZE,
                actual: data.len(),
            });
        }

        let magic = read_array::<4>(data, 0x10)?;
        if magic != NRO0_MAGIC {
            return Err(LoaderError::InvalidMagic {
                expected: NRO0_MAGIC,
                found: magic,
            });
        }

        let mod_offset = read_u32_le(data, 0x04)?;
        let size = read_u32_le(data, 0x18)?;
        let text = NroSegment {
            file_offset: read_u32_le(data, 0x20)?,
            size: read_u32_le(data, 0x24)?,
        };
        let ro = NroSegment {
            file_offset: read_u32_le(data, 0x28)?,
            size: read_u32_le(data, 0x2C)?,
        };
        let data_seg = NroSegment {
            file_offset: read_u32_le(data, 0x30)?,
            size: read_u32_le(data, 0x34)?,
        };
        let bss_size = read_u32_le(data, 0x38)?;
        let build_id = read_array::<32>(data, 0x40)?;

        let size_usize = usize::try_from(size).map_err(|_| LoaderError::Overflow)?;
        if size_usize < NRO_HEADER_SIZE {
            return Err(LoaderError::InvalidField("nro size smaller than header"));
        }
        if size_usize > data.len() {
            return Err(LoaderError::Truncated {
                needed: size_usize,
                actual: data.len(),
            });
        }
        require_page_aligned(u64::from(size))?;
        require_page_aligned(u64::from(bss_size))?;

        if text.size == 0 {
            return Err(LoaderError::EmptySegment);
        }

        let size_u64 = u64::from(size);
        let segs = [text, ro, data_seg];
        for seg in segs {
            require_page_aligned(u64::from(seg.file_offset))?;
            require_page_aligned(u64::from(seg.size))?;
            if seg.size > 0 {
                let _ = check_bounds(u64::from(seg.file_offset), u64::from(seg.size), size_u64)?;
            }
        }
        let data_mem_size = u64::from(data_seg.size)
            .checked_add(u64::from(bss_size))
            .ok_or(LoaderError::Overflow)?;
        let data_virt_offset = if data_seg.size > 0 {
            u64::from(data_seg.file_offset)
        } else {
            size_u64
        };
        check_non_overlapping_ranges(&[
            (u64::from(text.file_offset), u64::from(text.size)),
            (u64::from(ro.file_offset), u64::from(ro.size)),
            (data_virt_offset, data_mem_size),
        ])?;

        let mod0 = if mod_offset == 0 {
            None
        } else {
            Some(parse_mod0(data, mod_offset, size_u64)?)
        };

        Ok(Self {
            header: NroHeader {
                mod_offset,
                size,
                text,
                ro,
                data: data_seg,
                bss_size,
                build_id,
            },
            mod0,
        })
    }
}

/// Computes the validated virtual memory segment plan for loading `image` at `base_va`.
pub fn plan_nro_load(image: &NroImage, base_va: GuestVAddr) -> Result<NroLoadPlan, LoaderError> {
    require_page_aligned(base_va.get())?;

    let mut segments = Vec::with_capacity(3);
    let mut max_end = base_va.get();

    // .text (ReadExecute)
    let text_va = base_va
        .get()
        .checked_add(u64::from(image.header.text.file_offset))
        .ok_or(LoaderError::Overflow)?;
    let text_end = text_va
        .checked_add(u64::from(image.header.text.size))
        .ok_or(LoaderError::Overflow)?;
    max_end = max_end.max(text_end);
    segments.push(NroLoadSegment {
        va: GuestVAddr::new(text_va),
        file_offset: image.header.text.file_offset,
        file_size: image.header.text.size,
        mem_size: ByteLen::new(u64::from(image.header.text.size)),
        bss_size: ByteLen::ZERO,
        state: MemoryState::Code,
        permission: MemoryPermission::READ_EXECUTE,
    });

    // .ro (Read)
    if image.header.ro.size > 0 {
        let ro_va = base_va
            .get()
            .checked_add(u64::from(image.header.ro.file_offset))
            .ok_or(LoaderError::Overflow)?;
        let ro_end = ro_va
            .checked_add(u64::from(image.header.ro.size))
            .ok_or(LoaderError::Overflow)?;
        max_end = max_end.max(ro_end);
        segments.push(NroLoadSegment {
            va: GuestVAddr::new(ro_va),
            file_offset: image.header.ro.file_offset,
            file_size: image.header.ro.size,
            mem_size: ByteLen::new(u64::from(image.header.ro.size)),
            bss_size: ByteLen::ZERO,
            state: MemoryState::Code,
            permission: MemoryPermission::READ,
        });
    }

    // .data + .bss (ReadWrite)
    let data_mem_size = u64::from(image.header.data.size)
        .checked_add(u64::from(image.header.bss_size))
        .ok_or(LoaderError::Overflow)?;
    if data_mem_size > 0 {
        let data_file_offset = if image.header.data.size > 0 {
            image.header.data.file_offset
        } else {
            image.header.size
        };
        let data_va = base_va
            .get()
            .checked_add(u64::from(data_file_offset))
            .ok_or(LoaderError::Overflow)?;
        let data_end = data_va
            .checked_add(data_mem_size)
            .ok_or(LoaderError::Overflow)?;
        max_end = max_end.max(data_end);
        segments.push(NroLoadSegment {
            va: GuestVAddr::new(data_va),
            file_offset: data_file_offset,
            file_size: image.header.data.size,
            mem_size: ByteLen::new(data_mem_size),
            bss_size: ByteLen::new(u64::from(image.header.bss_size)),
            state: MemoryState::CodeData,
            permission: MemoryPermission::READ_WRITE,
        });
    }

    let total_size = max_end
        .checked_sub(base_va.get())
        .ok_or(LoaderError::Overflow)?;
    Ok(NroLoadPlan {
        base_va,
        total_size: ByteLen::new(total_size),
        segments,
    })
}

/// Loads a validated [`NroImage`] into `page_table` and `published` using the 3-step `PendingZero`
/// protocol (`.bss` and physical pages zeroed via `populate_physical` outside the kernel lock).
///
/// If any reservation, physical zero/copy, pre-validation, or commit fails, all remaining
/// `PendingZero` reservations are aborted, any rollback errors are collected in
/// [`NroLoadError::abort_errors`], and every uncommitted `(GuestPAddr, ByteLen)` allocated by
/// `alloc_paddr` is returned in [`NroLoadError::unmapped_paddrs`] for caller reclamation.
pub fn load_nro_into_page_table<A, P>(
    page_table: &mut KPageTable,
    published: &mut PublishedPageTable,
    image: &NroImage,
    raw_bytes: &[u8],
    base_va: GuestVAddr,
    mut alloc_paddr: A,
    mut populate_physical: P,
) -> Result<NroLoadResult, NroLoadError>
where
    A: FnMut(ByteLen) -> Option<GuestPAddr>,
    P: FnMut(
        GuestPAddr,
        ByteLen,
        KernelZeroKind,
        &[u8],
        ByteLen,
    ) -> Result<ZeroedPhysicalReceipt, LoaderError>,
{
    let plan = plan_nro_load(image, base_va).map_err(|cause| NroLoadError {
        cause,
        unmapped_paddrs: Vec::new(),
        abort_errors: Vec::new(),
    })?;
    validate_plan_containment(page_table, &plan)?;

    // Step 1: reserve all segments as PendingZero inside KPageTable.
    let mut reservations: Vec<FreshMapReservation> = Vec::with_capacity(plan.segments.len());
    for seg in &plan.segments {
        let Some(paddr) = alloc_paddr(seg.mem_size) else {
            return Err(abort_with_error(
                page_table,
                reservations,
                LoaderError::AllocationFailed,
            ));
        };
        match page_table.reserve_fresh_pages(
            seg.va,
            paddr,
            seg.mem_size,
            seg.state,
            seg.permission,
            KernelZeroKind::ProcessImageBssZero,
        ) {
            Ok(res) => reservations.push(res),
            Err(err) => {
                let mut load_err =
                    abort_with_error(page_table, reservations, LoaderError::PageTable(err));
                load_err.unmapped_paddrs.push((paddr, seg.mem_size));
                return Err(load_err);
            }
        }
    }

    // Step 2: zero physical pages (including .bss) and copy segment bytes outside KernelLock.
    let mut receipts: Vec<ZeroedPhysicalReceipt> = Vec::with_capacity(reservations.len());
    for (res, seg) in reservations.iter().zip(plan.segments.iter()) {
        let (Ok(file_off), Ok(file_len)) = (
            usize::try_from(seg.file_offset),
            usize::try_from(seg.file_size),
        ) else {
            return Err(abort_with_error(
                page_table,
                reservations,
                LoaderError::Overflow,
            ));
        };
        let file_slice = match slice_at(raw_bytes, file_off, file_len) {
            Ok(s) => s,
            Err(cause) => return Err(abort_with_error(page_table, reservations, cause)),
        };
        match populate_physical(res.paddr, res.len, res.zero_kind, file_slice, seg.bss_size) {
            Ok(receipt) => receipts.push(receipt),
            Err(cause) => return Err(abort_with_error(page_table, reservations, cause)),
        }
    }

    // Pre-validate published epoch monotonicity and all (reservation, receipt) pairs before
    // committing segment 0 so no partial mapping can remain in KPageTable or PublishedPageTable.
    if let Err(err) = validate_pre_commit(page_table, published, &reservations, &receipts) {
        return Err(abort_with_error(
            page_table,
            reservations,
            LoaderError::PageTable(err),
        ));
    }

    // Step 3: commit all reservations and publish MappingChangeBatches.
    let mut batches = Vec::with_capacity(reservations.len());
    let mut res_iter = reservations.into_iter();
    let mut rec_iter = receipts.into_iter();
    while let (Some(res), Some(receipt)) = (res_iter.next(), rec_iter.next()) {
        match page_table.commit_fresh_pages(res, receipt) {
            Ok(batch) => {
                if let Err(err) = published.apply_batch(&batch) {
                    return Err(abort_with_error(
                        page_table,
                        res_iter.collect(),
                        LoaderError::PageTable(err),
                    ));
                }
                batches.push(batch);
            }
            Err((returned_res, err)) => {
                let mut remaining = Vec::new();
                remaining.push(returned_res);
                remaining.extend(res_iter);
                return Err(abort_with_error(
                    page_table,
                    remaining,
                    LoaderError::PageTable(err),
                ));
            }
        }
    }

    Ok(NroLoadResult { plan, batches })
}

fn parse_mod0(data: &[u8], mod_offset: u32, image_size: u64) -> Result<Mod0Header, LoaderError> {
    if (mod_offset & 0x3) != 0 {
        return Err(LoaderError::Misaligned {
            value: u64::from(mod_offset),
            align: 4,
        });
    }
    let _ = check_bounds(
        u64::from(mod_offset),
        u64::try_from(MOD0_HEADER_SIZE).map_err(|_| LoaderError::Overflow)?,
        image_size,
    )?;
    let off = usize::try_from(mod_offset).map_err(|_| LoaderError::Overflow)?;
    let mod_magic = read_array::<4>(data, off)?;
    if mod_magic != MOD0_MAGIC {
        return Err(LoaderError::InvalidMagic {
            expected: MOD0_MAGIC,
            found: mod_magic,
        });
    }
    let dynamic_offset = read_u32_le(data, off.checked_add(0x04).ok_or(LoaderError::Overflow)?)?;
    let bss_start_offset = read_u32_le(data, off.checked_add(0x08).ok_or(LoaderError::Overflow)?)?;
    let bss_end_offset = read_u32_le(data, off.checked_add(0x0C).ok_or(LoaderError::Overflow)?)?;
    let eh_frame_hdr_start_offset =
        read_u32_le(data, off.checked_add(0x10).ok_or(LoaderError::Overflow)?)?;
    let eh_frame_hdr_end_offset =
        read_u32_le(data, off.checked_add(0x14).ok_or(LoaderError::Overflow)?)?;
    let runtime_module_offset =
        read_u32_le(data, off.checked_add(0x18).ok_or(LoaderError::Overflow)?)?;
    if bss_end_offset < bss_start_offset {
        return Err(LoaderError::InvalidField("MOD0 bss_end < bss_start"));
    }
    if eh_frame_hdr_end_offset < eh_frame_hdr_start_offset {
        return Err(LoaderError::InvalidField("MOD0 eh_frame_hdr_end < start"));
    }
    Ok(Mod0Header {
        dynamic_offset,
        bss_start_offset,
        bss_end_offset,
        eh_frame_hdr_start_offset,
        eh_frame_hdr_end_offset,
        runtime_module_offset,
    })
}

fn validate_plan_containment(
    page_table: &KPageTable,
    plan: &NroLoadPlan,
) -> Result<(), NroLoadError> {
    for seg in &plan.segments {
        if !page_table.can_contain(seg.va, seg.mem_size, seg.state) {
            return Err(NroLoadError {
                cause: LoaderError::PageTable(PageTableError::InvalidMemoryRegion {
                    addr: seg.va,
                    len: seg.mem_size,
                }),
                unmapped_paddrs: Vec::new(),
                abort_errors: Vec::new(),
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_pre_commit(
    page_table: &KPageTable,
    published: &PublishedPageTable,
    reservations: &[FreshMapReservation],
    receipts: &[ZeroedPhysicalReceipt],
) -> Result<(), PageTableError> {
    if published.current_epoch() > page_table.epoch() {
        return Err(PageTableError::NonMonotonicEpoch {
            current: published.current_epoch(),
            proposed: page_table.epoch(),
        });
    }
    for (res, receipt) in reservations.iter().zip(receipts.iter()) {
        if receipt.paddr != res.paddr || receipt.len != res.len || receipt.kind != res.zero_kind {
            return Err(PageTableError::PendingZeroMismatch);
        }
    }
    Ok(())
}

pub(crate) fn abort_with_error(
    page_table: &mut KPageTable,
    reservations: Vec<FreshMapReservation>,
    cause: LoaderError,
) -> NroLoadError {
    let (unmapped_paddrs, abort_errors) = abort_all(page_table, reservations);
    NroLoadError {
        cause,
        unmapped_paddrs,
        abort_errors,
    }
}

fn abort_all(
    page_table: &mut KPageTable,
    reservations: Vec<FreshMapReservation>,
) -> (Vec<(GuestPAddr, ByteLen)>, Vec<PageTableError>) {
    let mut unmapped_paddrs = Vec::with_capacity(reservations.len());
    let mut abort_errors = Vec::new();
    for res in reservations {
        unmapped_paddrs.push((res.paddr, res.len));
        if let Err(err) = page_table.abort_fresh_pages(res) {
            abort_errors.push(err);
        }
    }
    (unmapped_paddrs, abort_errors)
}

pub(crate) fn require_page_aligned(value: u64) -> Result<(), LoaderError> {
    if (value & GUEST_PAGE_MASK) != 0 {
        return Err(LoaderError::Misaligned {
            value,
            align: GUEST_PAGE_SIZE,
        });
    }
    Ok(())
}

pub(crate) fn check_non_overlapping_ranges(ranges: &[(u64, u64); 3]) -> Result<(), LoaderError> {
    for (i, &(a_start, a_len)) in ranges.iter().enumerate() {
        if a_len == 0 {
            continue;
        }
        let a_end = a_start.checked_add(a_len).ok_or(LoaderError::Overflow)?;
        for &(b_start, b_len) in ranges.get(i.saturating_add(1)..).unwrap_or(&[]) {
            if b_len == 0 {
                continue;
            }
            let b_end = b_start.checked_add(b_len).ok_or(LoaderError::Overflow)?;
            if a_start < b_end && b_start < a_end {
                return Err(LoaderError::OverlappingSegments);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{KernelZeroKind, MappingEpochClock};
    use viberden_types::{ByteLen, GuestPAddr, GuestVAddr};

    use super::{
        MOD0_HEADER_SIZE, Mod0Header, NRO_HEADER_SIZE, NroImage, NroSegment,
        load_nro_into_page_table, plan_nro_load,
    };
    use crate::loader::LoaderError;
    use crate::memory_types::{AddressSpaceKind, MemoryPermission, MemoryState, RegionBounds};
    use crate::page_table::{
        DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_39, KPageTable, PageTableConfig, PageTableError,
        ZeroedPhysicalReceipt,
    };
    use crate::published_table::{PublishedPageTable, VaTranslation};

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off.saturating_add(4)].copy_from_slice(&val.to_le_bytes());
    }

    fn build_synthetic_nro(
        with_mod0: bool,
        with_ro: bool,
        data_size: u32,
        bss_size: u32,
    ) -> Vec<u8> {
        let text_off: u32 = 0x0000;
        let text_size: u32 = 0x1000;
        let ro_off: u32 = text_off.saturating_add(text_size);
        let ro_size: u32 = if with_ro { 0x1000 } else { 0 };
        let data_off: u32 = ro_off.saturating_add(ro_size);
        let total_size: u32 = data_off.saturating_add(data_size);

        let mut buf = vec![0u8; total_size as usize];
        write_u32(&mut buf, 0x00, 0x1400_0020);
        let mod_off: u32 = if with_mod0 { 0x80 } else { 0 };
        write_u32(&mut buf, 0x04, mod_off);
        buf[0x10..0x14].copy_from_slice(b"NRO0");
        write_u32(&mut buf, 0x18, total_size);
        write_u32(&mut buf, 0x20, text_off);
        write_u32(&mut buf, 0x24, text_size);
        write_u32(&mut buf, 0x28, ro_off);
        write_u32(&mut buf, 0x2C, ro_size);
        write_u32(&mut buf, 0x30, data_off);
        write_u32(&mut buf, 0x34, data_size);
        write_u32(&mut buf, 0x38, bss_size);
        for (i, b) in buf[0x40..0x60].iter_mut().enumerate() {
            *b = u8::try_from(0xA0usize.saturating_add(i)).unwrap();
        }

        if with_mod0 {
            let m = mod_off as usize;
            buf[m..m.saturating_add(4)].copy_from_slice(b"MOD0");
            write_u32(&mut buf, m.saturating_add(0x04), 0x200);
            write_u32(&mut buf, m.saturating_add(0x08), 0x3000);
            write_u32(
                &mut buf,
                m.saturating_add(0x0C),
                0x3000u32.saturating_add(bss_size),
            );
            write_u32(&mut buf, m.saturating_add(0x10), 0x100);
            write_u32(&mut buf, m.saturating_add(0x14), 0x180);
            write_u32(&mut buf, m.saturating_add(0x18), 0x3000);
        }

        buf[0x100..0x104].copy_from_slice(&0xD400_00E1_u32.to_le_bytes());
        if with_ro {
            let r = ro_off as usize;
            buf[r..r.saturating_add(6)].copy_from_slice(b"RODATA");
        }
        if data_size > 0 {
            let d = data_off as usize;
            buf[d..d.saturating_add(4)].copy_from_slice(&0xCAFE_BABE_u32.to_le_bytes());
        }
        buf
    }

    fn make_page_table(code_start: u64, code_size: u64) -> (KPageTable, PublishedPageTable) {
        let clock = MappingEpochClock::new();
        let cfg = PageTableConfig {
            address_space_kind: AddressSpaceKind::Bit64,
            platform: PlatformFacts::SWITCH1,
            dram_layout: DramLayout::Gb4,
            code_range: RegionBounds {
                start: GuestVAddr::new(code_start),
                size: ByteLen::new(code_size),
            },
            max_regions: DEFAULT_MAX_VM_REGIONS,
            application_memory_cap: None,
        };
        let pt = KPageTable::new(cfg, clock).unwrap();
        let published = PublishedPageTable::new(pt.epoch());
        (pt, published)
    }

    #[test]
    fn parse_nro0_and_mod0_headers() {
        let raw = build_synthetic_nro(true, true, 0x1000, 0x2000);
        let img = NroImage::parse(&raw).unwrap();
        assert_eq!(img.header.size, 0x3000);
        assert_eq!(
            img.header.text,
            NroSegment {
                file_offset: 0,
                size: 0x1000
            }
        );
        assert_eq!(
            img.header.ro,
            NroSegment {
                file_offset: 0x1000,
                size: 0x1000
            }
        );
        assert_eq!(
            img.header.data,
            NroSegment {
                file_offset: 0x2000,
                size: 0x1000
            }
        );
        assert_eq!(img.header.bss_size, 0x2000);
        assert_eq!(img.header.build_id[0], 0xA0);
        assert_eq!(img.header.build_id[31], 0xBF);
        assert_eq!(
            img.mod0,
            Some(Mod0Header {
                dynamic_offset: 0x200,
                bss_start_offset: 0x3000,
                bss_end_offset: 0x5000,
                eh_frame_hdr_start_offset: 0x100,
                eh_frame_hdr_end_offset: 0x180,
                runtime_module_offset: 0x3000,
            })
        );
    }

    #[test]
    fn load_nro0_into_page_table_verifies_permissions_and_zeroed_bss() {
        let raw = build_synthetic_nro(true, true, 0x1000, 0x2000);
        let img = NroImage::parse(&raw).unwrap();
        let base_va = GuestVAddr::new(HOS_ASLR_START_39);
        let (mut pt, mut published) = make_page_table(base_va.get(), 0x10_0000);

        let mut phys_ram = vec![0xCCu8; 0x1_0000];
        let mut next_pa: u64 = 0x1000;
        let mut zero_calls = 0usize;

        let res = load_nro_into_page_table(
            &mut pt,
            &mut published,
            &img,
            &raw,
            base_va,
            |len| {
                let pa = next_pa;
                next_pa = next_pa.saturating_add(len.get());
                Some(GuestPAddr::new(pa))
            },
            |paddr, len, zero_kind, file_slice, _bss_len| {
                assert_eq!(zero_kind, KernelZeroKind::ProcessImageBssZero);
                zero_calls = zero_calls.saturating_add(1);
                let start = usize::try_from(paddr.get()).unwrap();
                let end = start.saturating_add(usize::try_from(len.get()).unwrap());
                phys_ram[start..end].fill(0);
                phys_ram[start..start.saturating_add(file_slice.len())].copy_from_slice(file_slice);
                Ok(ZeroedPhysicalReceipt {
                    paddr,
                    len,
                    kind: zero_kind,
                })
            },
        )
        .unwrap();

        assert_eq!(zero_calls, 3);
        assert_eq!(res.plan.total_size, ByteLen::new(0x5000));
        assert_eq!(res.batches.len(), 3);
        assert_eq!(pt.stats().pending_zero_count, 0);

        let (text_info, _) = pt.query_memory(base_va);
        assert_eq!(text_info.state(), Some(MemoryState::Code));
        assert_eq!(text_info.permission, MemoryPermission::READ_EXECUTE);
        assert_eq!(text_info.size, ByteLen::new(0x1000));

        let (ro_info, _) = pt.query_memory(GuestVAddr::new(base_va.get().saturating_add(0x1000)));
        assert_eq!(ro_info.state(), Some(MemoryState::Code));
        assert_eq!(ro_info.permission, MemoryPermission::READ);
        assert_eq!(ro_info.size, ByteLen::new(0x1000));

        let (data_info, _) = pt.query_memory(GuestVAddr::new(base_va.get().saturating_add(0x2000)));
        assert_eq!(data_info.state(), Some(MemoryState::CodeData));
        assert_eq!(data_info.permission, MemoryPermission::READ_WRITE);
        assert_eq!(data_info.size, ByteLen::new(0x3000));

        let mut out: Vec<VaTranslation> = Vec::new();
        let _ = published
            .translate_range(base_va, ByteLen::new(0x5000), &mut out)
            .unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].permission, MemoryPermission::READ_EXECUTE);
        assert_eq!(out[1].permission, MemoryPermission::READ);
        assert_eq!(out[2].permission, MemoryPermission::READ_WRITE);

        let text_phys = usize::try_from(out[0].paddr.get()).unwrap();
        assert_eq!(
            &phys_ram[text_phys.saturating_add(0x100)..text_phys.saturating_add(0x104)],
            &0xD400_00E1_u32.to_le_bytes()
        );
        let ro_phys = usize::try_from(out[1].paddr.get()).unwrap();
        assert_eq!(&phys_ram[ro_phys..ro_phys.saturating_add(6)], b"RODATA");
        let data_phys = usize::try_from(out[2].paddr.get()).unwrap();
        assert_eq!(
            &phys_ram[data_phys..data_phys.saturating_add(4)],
            &0xCAFE_BABE_u32.to_le_bytes()
        );
        assert!(
            phys_ram[data_phys.saturating_add(0x1000)..data_phys.saturating_add(0x3000)]
                .iter()
                .all(|&b| b == 0)
        );
    }

    #[test]
    fn parse_and_plan_nro_without_mod0_ro_or_data_only_bss() {
        let mut raw = build_synthetic_nro(false, false, 0, 0x2000);
        // Empty .ro with out-of-range offset and empty .data with offset 0 must both be accepted,
        // and .bss-only segment must be placed at base_va + header.size (0x1000).
        write_u32(&mut raw, 0x28, 0x9000);
        write_u32(&mut raw, 0x30, 0x0000);
        let img = NroImage::parse(&raw).unwrap();
        assert_eq!(img.mod0, None);
        assert_eq!(img.header.ro.size, 0);
        assert_eq!(img.header.data.size, 0);
        assert_eq!(img.header.bss_size, 0x2000);

        let base_va = GuestVAddr::new(HOS_ASLR_START_39);
        let plan = plan_nro_load(&img, base_va).unwrap();
        assert_eq!(plan.segments.len(), 2);
        assert_eq!(plan.segments[0].permission, MemoryPermission::READ_EXECUTE);
        assert_eq!(plan.segments[1].permission, MemoryPermission::READ_WRITE);
        assert_eq!(
            plan.segments[1].va,
            GuestVAddr::new(base_va.get().saturating_add(0x1000))
        );
        assert_eq!(plan.segments[1].file_size, 0);
        assert_eq!(plan.segments[1].mem_size, ByteLen::new(0x2000));
        assert_eq!(plan.segments[1].bss_size, ByteLen::new(0x2000));
        assert_eq!(plan.total_size, ByteLen::new(0x3000));

        // Text-only NRO (data.size == 0, bss_size == 0) produces exactly 1 planned segment.
        let text_only = build_synthetic_nro(false, false, 0, 0);
        let text_only_img = NroImage::parse(&text_only).unwrap();
        let text_only_plan = plan_nro_load(&text_only_img, base_va).unwrap();
        assert_eq!(text_only_plan.segments.len(), 1);

        // MOD0 with empty bss/eh_frame_hdr ranges (start == end) and reverse-order adjacent
        // segments (.ro at 0..0x1000, .text at 0x1000..0x2000) are valid.
        let mut rev = build_synthetic_nro(true, true, 0, 0);
        write_u32(&mut rev, 0x20, 0x1000); // .text at 0x1000..0x2000
        write_u32(&mut rev, 0x28, 0x0000); // .ro at 0x0000..0x1000
        write_u32(&mut rev, 0x94, 0x100); // eh_frame_hdr_end == eh_frame_hdr_start
        let rev_img = NroImage::parse(&rev).unwrap();
        assert!(rev_img.mod0.is_some());
    }

    #[test]
    fn nro_parser_rejects_malformed_headers_and_segments() {
        assert_eq!(
            NroImage::parse(&[0u8; NRO_HEADER_SIZE.saturating_sub(1)]),
            Err(LoaderError::Truncated {
                needed: NRO_HEADER_SIZE,
                actual: NRO_HEADER_SIZE.saturating_sub(1),
            })
        );

        let mut bad_magic = build_synthetic_nro(false, true, 0x1000, 0);
        bad_magic[0x10..0x14].copy_from_slice(b"NOPE");
        assert_eq!(
            NroImage::parse(&bad_magic),
            Err(LoaderError::InvalidMagic {
                expected: *b"NRO0",
                found: *b"NOPE",
            })
        );

        let mut small_size = build_synthetic_nro(false, false, 0, 0);
        write_u32(&mut small_size, 0x18, 0x40);
        assert!(matches!(
            NroImage::parse(&small_size),
            Err(LoaderError::InvalidField(_))
        ));

        // Exact NRO_HEADER_SIZE (0x80) with size == 0x80 passes truncation and header-size checks
        // and fails specifically on 4 KiB alignment.
        let mut exact_hdr = vec![0u8; NRO_HEADER_SIZE];
        exact_hdr[0x10..0x14].copy_from_slice(b"NRO0");
        write_u32(
            &mut exact_hdr,
            0x18,
            u32::try_from(NRO_HEADER_SIZE).unwrap(),
        );
        assert_eq!(
            NroImage::parse(&exact_hdr),
            Err(LoaderError::Misaligned {
                value: NRO_HEADER_SIZE as u64,
                align: 0x1000,
            })
        );

        let mut trunc_payload = build_synthetic_nro(false, false, 0, 0);
        write_u32(&mut trunc_payload, 0x18, 0x2000);
        assert_eq!(
            NroImage::parse(&trunc_payload),
            Err(LoaderError::Truncated {
                needed: 0x2000,
                actual: 0x1000,
            })
        );

        let mut bad_align = build_synthetic_nro(false, false, 0, 0);
        write_u32(&mut bad_align, 0x38, 0x100);
        assert_eq!(
            NroImage::parse(&bad_align),
            Err(LoaderError::Misaligned {
                value: 0x100,
                align: 0x1000,
            })
        );

        let mut empty_text = build_synthetic_nro(false, false, 0, 0);
        write_u32(&mut empty_text, 0x24, 0);
        assert_eq!(NroImage::parse(&empty_text), Err(LoaderError::EmptySegment));

        let mut overlap = build_synthetic_nro(false, true, 0, 0);
        write_u32(&mut overlap, 0x28, 0);
        assert_eq!(
            NroImage::parse(&overlap),
            Err(LoaderError::OverlappingSegments)
        );

        let mut oob_seg = build_synthetic_nro(false, true, 0, 0);
        write_u32(&mut oob_seg, 0x2C, 0x2000);
        assert!(matches!(
            NroImage::parse(&oob_seg),
            Err(LoaderError::OutOfBounds { .. })
        ));
    }

    #[test]
    fn nro_parser_rejects_malformed_mod0() {
        let mut bad_mod_align = build_synthetic_nro(true, false, 0, 0);
        write_u32(&mut bad_mod_align, 0x04, 0x82);
        assert_eq!(
            NroImage::parse(&bad_mod_align),
            Err(LoaderError::Misaligned {
                value: 0x82,
                align: 4,
            })
        );

        let mut oob_mod = build_synthetic_nro(true, false, 0, 0);
        let bad_off = 0x1000u32
            .saturating_sub(u32::try_from(MOD0_HEADER_SIZE).unwrap())
            .saturating_add(4);
        write_u32(&mut oob_mod, 0x04, bad_off);
        assert!(matches!(
            NroImage::parse(&oob_mod),
            Err(LoaderError::OutOfBounds { .. })
        ));

        let mut bad_mod_magic = build_synthetic_nro(true, false, 0, 0);
        bad_mod_magic[0x80..0x84].copy_from_slice(b"MODX");
        assert_eq!(
            NroImage::parse(&bad_mod_magic),
            Err(LoaderError::InvalidMagic {
                expected: *b"MOD0",
                found: *b"MODX",
            })
        );

        let mut bad_mod_bss = build_synthetic_nro(true, false, 0, 0x1000);
        write_u32(&mut bad_mod_bss, 0x8C, 0x2000);
        assert!(matches!(
            NroImage::parse(&bad_mod_bss),
            Err(LoaderError::InvalidField(_))
        ));
        let mut bad_mod_eh = build_synthetic_nro(true, false, 0, 0x1000);
        write_u32(&mut bad_mod_eh, 0x94, 0x80);
        assert!(matches!(
            NroImage::parse(&bad_mod_eh),
            Err(LoaderError::InvalidField(_))
        ));
    }

    #[test]
    fn nro_loader_rejects_bad_base_va_and_rolls_back_pending_zero_on_error() {
        let raw = build_synthetic_nro(true, true, 0x1000, 0x1000);
        let img = NroImage::parse(&raw).unwrap();
        assert_eq!(
            plan_nro_load(&img, GuestVAddr::new(0x1234)),
            Err(LoaderError::Misaligned {
                value: 0x1234,
                align: 0x1000,
            })
        );
        assert_eq!(
            plan_nro_load(&img, GuestVAddr::new(u64::MAX.saturating_sub(0xFFF))),
            Err(LoaderError::Overflow)
        );

        let base_va = GuestVAddr::new(HOS_ASLR_START_39);
        let (mut pt, mut published) = make_page_table(base_va.get(), 0x10_0000);
        let mut calls = 0usize;
        let alloc_err = load_nro_into_page_table(
            &mut pt,
            &mut published,
            &img,
            &raw,
            base_va,
            |_| {
                calls = calls.saturating_add(1);
                if calls == 1 {
                    Some(GuestPAddr::new(0x1000))
                } else {
                    None
                }
            },
            |paddr, len, kind, _, _| Ok(ZeroedPhysicalReceipt { paddr, len, kind }),
        )
        .unwrap_err();
        assert_eq!(alloc_err.cause, LoaderError::AllocationFailed);
        assert_eq!(
            alloc_err.unmapped_paddrs,
            vec![(GuestPAddr::new(0x1000), ByteLen::new(0x1000))]
        );
        assert_eq!(alloc_err.abort_errors, Vec::new());
        assert_eq!(pt.stats().pending_zero_count, 0);
        assert!(published.is_empty());

        let mut pa = 0x1000u64;
        let pop_err = load_nro_into_page_table(
            &mut pt,
            &mut published,
            &img,
            &raw,
            base_va,
            |len| {
                let cur = pa;
                pa = pa.saturating_add(len.get());
                Some(GuestPAddr::new(cur))
            },
            |_, _, _, _, _| Err(LoaderError::AllocationFailed),
        )
        .unwrap_err();
        let expected_all = vec![
            (GuestPAddr::new(0x1000), ByteLen::new(0x1000)),
            (GuestPAddr::new(0x2000), ByteLen::new(0x1000)),
            (GuestPAddr::new(0x3000), ByteLen::new(0x2000)),
        ];
        assert_eq!(pop_err.cause, LoaderError::AllocationFailed);
        assert_eq!(pop_err.unmapped_paddrs, expected_all);
        assert_eq!(pop_err.abort_errors, Vec::new());
        assert_eq!(pt.stats().pending_zero_count, 0);

        let mut pa2 = 0x1000u64;
        let rec_err = load_nro_into_page_table(
            &mut pt,
            &mut published,
            &img,
            &raw,
            base_va,
            |len| {
                let cur = pa2;
                pa2 = pa2.saturating_add(len.get());
                Some(GuestPAddr::new(cur))
            },
            |_, len, kind, _, _| {
                Ok(ZeroedPhysicalReceipt {
                    paddr: GuestPAddr::new(0xDEAD_0000),
                    len,
                    kind,
                })
            },
        )
        .unwrap_err();
        assert_eq!(
            rec_err.cause,
            LoaderError::PageTable(PageTableError::PendingZeroMismatch)
        );
        assert_eq!(rec_err.unmapped_paddrs, expected_all);
        assert_eq!(rec_err.abort_errors, Vec::new());
        assert_eq!(pt.stats().pending_zero_count, 0);
    }

    #[test]
    fn nro_parser_rejects_data_plus_bss_overlapping_other_segment() {
        // Place .data at 0x0000..0x1000, .ro at 0x1000..0x2000, .text at 0x2000..0x3000.
        let mut raw = build_synthetic_nro(false, true, 0x1000, 0);
        write_u32(&mut raw, 0x20, 0x2000); // .text
        write_u32(&mut raw, 0x28, 0x1000); // .ro
        write_u32(&mut raw, 0x30, 0x0000); // .data
        assert!(NroImage::parse(&raw).is_ok());

        // Adding 0x1000 of .bss makes .data + .bss span [0x0000..0x2000), invading .ro.
        write_u32(&mut raw, 0x38, 0x1000);
        assert_eq!(NroImage::parse(&raw), Err(LoaderError::OverlappingSegments));
    }

    #[test]
    fn nro_loader_aborts_all_segments_atomically_on_second_segment_receipt_mismatch() {
        let raw = build_synthetic_nro(false, true, 0x1000, 0x1000);
        let img = NroImage::parse(&raw).unwrap();
        let base_va = GuestVAddr::new(HOS_ASLR_START_39);

        // Test paddr mismatch, len mismatch, and zero_kind mismatch on the 2nd segment:
        // segment 0 must NEVER be partially committed into KPageTable or PublishedPageTable.
        for mismatch_case in 0u8..3u8 {
            let (mut pt, mut published) = make_page_table(base_va.get(), 0x10_0000);
            let mut next_pa = 0x1000u64;
            let mut seg_idx = 0usize;
            let err = load_nro_into_page_table(
                &mut pt,
                &mut published,
                &img,
                &raw,
                base_va,
                |len| {
                    let pa = next_pa;
                    next_pa = next_pa.saturating_add(len.get());
                    Some(GuestPAddr::new(pa))
                },
                |paddr, len, kind, _, _| {
                    let cur = seg_idx;
                    seg_idx = seg_idx.saturating_add(1);
                    if cur == 1 {
                        let bad = match mismatch_case {
                            0 => ZeroedPhysicalReceipt {
                                paddr: GuestPAddr::new(0xBEEF_0000),
                                len,
                                kind,
                            },
                            1 => ZeroedPhysicalReceipt {
                                paddr,
                                len: ByteLen::new(len.get().saturating_add(0x1000)),
                                kind,
                            },
                            _ => ZeroedPhysicalReceipt {
                                paddr,
                                len,
                                kind: KernelZeroKind::HeapGrowthZero,
                            },
                        };
                        Ok(bad)
                    } else {
                        Ok(ZeroedPhysicalReceipt { paddr, len, kind })
                    }
                },
            )
            .unwrap_err();
            assert_eq!(
                err.cause,
                LoaderError::PageTable(PageTableError::PendingZeroMismatch)
            );
            assert_eq!(err.unmapped_paddrs.len(), 3);
            assert_eq!(err.abort_errors, Vec::new());
            assert_eq!(pt.stats().pending_zero_count, 0);
            assert_eq!(pt.query_memory(base_va).0.state(), Some(MemoryState::Free));
            assert!(published.is_empty());
        }
    }

    #[test]
    fn nro_loader_aborts_all_segments_when_published_epoch_is_ahead() {
        let raw = build_synthetic_nro(false, true, 0x1000, 0x1000);
        let img = NroImage::parse(&raw).unwrap();
        let base_va = GuestVAddr::new(HOS_ASLR_START_39);
        let (mut pt, _) = make_page_table(base_va.get(), 0x10_0000);
        let ahead_epoch = viberden_types::MappingEpoch::new(10);
        let mut published = PublishedPageTable::new(ahead_epoch);
        let mut next_pa = 0x1000u64;

        let err = load_nro_into_page_table(
            &mut pt,
            &mut published,
            &img,
            &raw,
            base_va,
            |len| {
                let pa = next_pa;
                next_pa = next_pa.saturating_add(len.get());
                Some(GuestPAddr::new(pa))
            },
            |paddr, len, kind, _, _| Ok(ZeroedPhysicalReceipt { paddr, len, kind }),
        )
        .unwrap_err();

        assert_eq!(
            err.cause,
            LoaderError::PageTable(PageTableError::NonMonotonicEpoch {
                current: ahead_epoch,
                proposed: viberden_types::MappingEpoch::ZERO,
            })
        );
        assert_eq!(err.unmapped_paddrs.len(), 3);
        assert_eq!(err.abort_errors, Vec::new());
        assert_eq!(pt.stats().pending_zero_count, 0);
        assert_eq!(pt.query_memory(base_va).0.state(), Some(MemoryState::Free));
        assert!(published.is_empty());
        assert_eq!(published.current_epoch(), ahead_epoch);
    }

    #[test]
    fn nro_loader_reclaims_all_paddrs_on_second_segment_reserve_failure_and_surfaces_abort_errors()
    {
        use std::error::Error as _;

        let raw = build_synthetic_nro(false, true, 0x1000, 0x1000);
        let img = NroImage::parse(&raw).unwrap();
        let base_va = GuestVAddr::new(HOS_ASLR_START_39);

        // Pre-occupy the 2nd segment VA so segment 0 reserves cleanly while segment 1's
        // reserve_fresh_pages fails AFTER alloc_paddr has already allocated physical memory.
        let (mut pt, mut published) = make_page_table(base_va.get(), 0x10_0000);
        let blocker_va = GuestVAddr::new(base_va.get().saturating_add(0x1000));
        let blocker_res = pt
            .reserve_fresh_pages(
                blocker_va,
                GuestPAddr::new(0x1000),
                ByteLen::new(0x1000),
                MemoryState::Code,
                MemoryPermission::READ,
                KernelZeroKind::ProcessImageBssZero,
            )
            .unwrap();
        let blocker_batch = pt
            .commit_fresh_pages(
                blocker_res,
                ZeroedPhysicalReceipt {
                    paddr: blocker_res.paddr,
                    len: blocker_res.len,
                    kind: blocker_res.zero_kind,
                },
            )
            .unwrap();
        published.apply_batch(&blocker_batch).unwrap();

        let mut allocated = Vec::new();
        let mut next_pa = 0x5000u64;
        let err = load_nro_into_page_table(
            &mut pt,
            &mut published,
            &img,
            &raw,
            base_va,
            |len| {
                let pa = GuestPAddr::new(next_pa);
                next_pa = next_pa.saturating_add(len.get());
                allocated.push((pa, len));
                Some(pa)
            },
            |paddr, len, kind, _, _| Ok(ZeroedPhysicalReceipt { paddr, len, kind }),
        )
        .unwrap_err();

        assert!(matches!(
            err.cause,
            LoaderError::PageTable(PageTableError::InvalidCurrentMemory { .. })
        ));
        assert_eq!(allocated.len(), 2);
        // Zero paddr leaks: both segment 0 (reserved & aborted) and segment 1 (allocated & failed
        // reserve) are returned in unmapped_paddrs.
        assert_eq!(err.unmapped_paddrs, allocated);
        assert_eq!(err.abort_errors, Vec::new());
        assert_eq!(pt.stats().pending_zero_count, 0);
        assert!(err.source().is_some());
        assert!(err.to_string().contains("unmapped_paddrs=2"));

        // Truncated raw_bytes during Step 2 also reclaims every reserved paddr.
        let (mut pt2, mut pub2) = make_page_table(base_va.get(), 0x10_0000);
        let mut next_pa2 = 0x1000u64;
        let mut allocated2 = Vec::new();
        let trunc_err = load_nro_into_page_table(
            &mut pt2,
            &mut pub2,
            &img,
            &raw[..0x1000],
            base_va,
            |len| {
                let pa = GuestPAddr::new(next_pa2);
                next_pa2 = next_pa2.saturating_add(len.get());
                allocated2.push((pa, len));
                Some(pa)
            },
            |paddr, len, kind, _, _| Ok(ZeroedPhysicalReceipt { paddr, len, kind }),
        )
        .unwrap_err();
        assert!(matches!(trunc_err.cause, LoaderError::Truncated { .. }));
        assert_eq!(trunc_err.unmapped_paddrs, allocated2);
        assert_eq!(pt2.stats().pending_zero_count, 0);

        // Direct test of abort_all: a stale reservation surfaces PageTableError in abort_errors
        // instead of discarding it with `let _ =`.
        let (mut pt3, _) = make_page_table(base_va.get(), 0x10_0000);
        let res = pt3
            .reserve_fresh_pages(
                base_va,
                GuestPAddr::new(0x9000),
                ByteLen::new(0x1000),
                MemoryState::Code,
                MemoryPermission::READ_EXECUTE,
                KernelZeroKind::ProcessImageBssZero,
            )
            .unwrap();
        // Commit it first so abort_all observes a stale/mismatched reservation.
        let receipt = ZeroedPhysicalReceipt {
            paddr: res.paddr,
            len: res.len,
            kind: res.zero_kind,
        };
        let _ = pt3.commit_fresh_pages(res, receipt).unwrap();
        let (unmapped, abort_errors) = super::abort_all(&mut pt3, vec![res]);
        assert_eq!(
            unmapped,
            vec![(GuestPAddr::new(0x9000), ByteLen::new(0x1000))]
        );
        assert_eq!(abort_errors, vec![PageTableError::PendingZeroMismatch]);
    }

    #[test]
    fn nro_loader_rejects_bss_overflowing_code_range_before_allocation_and_accepts_exact_fit() {
        let raw = build_synthetic_nro(false, false, 0x1000, 0x1000);
        let img = NroImage::parse(&raw).unwrap();
        let base_va = GuestVAddr::new(HOS_ASLR_START_39);
        let data_va = GuestVAddr::new(base_va.get().saturating_add(0x1000));
        let bss_va = GuestVAddr::new(base_va.get().saturating_add(0x2000));

        // 0x1000 text + 0x1000 data + 0x1000 BSS = 0x3000 total; code_range of 0x2000 must fail
        // before any allocation, epoch advance, or page-table / published-table mutation.
        let (mut pt, mut published) = make_page_table(base_va.get(), 0x2000);
        let epoch_before = pt.epoch();
        let mut alloc_calls = 0usize;
        let mut populate_calls = 0usize;
        let err = load_nro_into_page_table(
            &mut pt,
            &mut published,
            &img,
            &raw,
            base_va,
            |_| {
                alloc_calls = alloc_calls.saturating_add(1);
                Some(GuestPAddr::new(0x1000))
            },
            |paddr, len, kind, _, _| {
                populate_calls = populate_calls.saturating_add(1);
                Ok(ZeroedPhysicalReceipt { paddr, len, kind })
            },
        )
        .unwrap_err();

        assert_eq!(
            err.cause,
            LoaderError::PageTable(PageTableError::InvalidMemoryRegion {
                addr: data_va,
                len: ByteLen::new(0x2000),
            })
        );
        assert_eq!(err.unmapped_paddrs, Vec::new());
        assert_eq!(err.abort_errors, Vec::new());
        assert_eq!(alloc_calls, 0);
        assert_eq!(populate_calls, 0);
        assert_eq!(pt.epoch(), epoch_before);
        assert_eq!(pt.stats().pending_zero_count, 0);
        assert!(published.is_empty());
        assert_eq!(published.current_epoch(), epoch_before);
        assert_eq!(pt.query_memory(base_va).0.state(), Some(MemoryState::Free));
        assert_eq!(pt.query_memory(bss_va).0.state(), Some(MemoryState::Free));

        // Exact boundary: code_range of 0x3000 fits text (0x1000) + data (0x1000) + BSS (0x1000).
        let (mut pt_ok, mut pub_ok) = make_page_table(base_va.get(), 0x3000);
        let mut next_pa = 0x1000u64;
        let res = load_nro_into_page_table(
            &mut pt_ok,
            &mut pub_ok,
            &img,
            &raw,
            base_va,
            |len| {
                let pa = next_pa;
                next_pa = next_pa.saturating_add(len.get());
                Some(GuestPAddr::new(pa))
            },
            |paddr, len, kind, _, _| Ok(ZeroedPhysicalReceipt { paddr, len, kind }),
        )
        .unwrap();

        assert_eq!(res.plan.total_size, ByteLen::new(0x3000));
        assert_eq!(res.batches.len(), 2);
        assert_eq!(
            pt_ok.query_memory(base_va).0.state(),
            Some(MemoryState::Code)
        );
        assert_eq!(
            pt_ok.query_memory(bss_va).0.state(),
            Some(MemoryState::CodeData)
        );
    }
}
