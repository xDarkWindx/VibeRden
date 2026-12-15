//! Pure Horizon OS multi-NSO `ExeFS` loader (`rtld`, `main`, `subsdk0..9`, `sdk`) over
//! [`KPageTable`] and [`PublishedPageTable`].
//!
//! Load ordering and segment permission rules follow Horizon OS `ldr`
//! (`Vibeden/src/core/loader/nso.{h,cpp}`).

use viberden_memory_model::KernelZeroKind;
use viberden_types::{ByteLen, GUEST_PAGE_MASK, GuestPAddr, GuestVAddr};

use crate::loader::LoaderError;
use crate::loader::npdm::NpdmMetadata;
use crate::loader::nro::{
    NroLoadError, abort_with_error, check_non_overlapping_ranges, require_page_aligned,
    validate_pre_commit,
};
use crate::loader::nso::{NsoImage, NsoSegmentKind};
use crate::memory_types::{AddressSpaceKind, MemoryPermission, MemoryState};
use crate::page_table::{FreshMapReservation, KPageTable, PageTableError, ZeroedPhysicalReceipt};
use crate::published_table::{MappingChangeBatch, PublishedPageTable};

/// Canonical Horizon OS `ldr` load order for `ExeFS` NSO modules.
pub const EXEFS_NSO_LOAD_ORDER: [&str; 13] = [
    "rtld", "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4", "subsdk5", "subsdk6",
    "subsdk7", "subsdk8", "subsdk9", "sdk",
];

const MAIN_MODULE_SLOT: usize = 1;

/// Raw `ExeFS` NSO module input (`name` + raw `NSO0` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExefsModuleInput {
    /// `ExeFS` filename (e.g. `"rtld"`, `"main"`, `"subsdk0"`, `"sdk"`).
    pub name: String,
    /// Raw `NSO0` binary bytes.
    pub bytes: Vec<u8>,
}

/// Planned virtual memory segment for one NSO inside an `ExeFS` bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExefsLoadSegment {
    /// NSO segment kind (`.text`, `.rodata`, or `.data`+`.bss`).
    pub kind: NsoSegmentKind,
    /// Page-aligned guest virtual start address.
    pub va: GuestVAddr,
    /// Page-aligned mapped virtual memory size in bytes.
    pub mem_size: ByteLen,
    /// Uninitialized `.bss` tail size in bytes (non-zero only for `.data`).
    pub bss_size: ByteLen,
    /// Horizon OS `MemoryState` (`Code` or `CodeData`).
    pub state: MemoryState,
    /// Guest page permissions (`RX`, `R`, or `RW`).
    pub permission: MemoryPermission,
}

/// Planned layout for a single NSO module inside an `ExeFS` bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExefsPlannedModule {
    /// Canonical `ExeFS` module name.
    pub name: String,
    /// Index of this module in the caller's `&[ExefsModuleInput]` slice.
    pub source_index: usize,
    /// Parsed `NSO0` metadata header.
    pub image: NsoImage,
    /// Page-aligned virtual base address where this module will be mapped.
    pub base_va: GuestVAddr,
    /// Total page-aligned virtual span of this module in bytes.
    pub size: ByteLen,
    /// Planned segments (`.text`, optional `.rodata`, optional `.data`+`.bss`).
    pub segments: Vec<ExefsLoadSegment>,
}

/// Complete validated plan for loading a multi-NSO `ExeFS` bundle into a code region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExefsLoadPlan {
    /// Initial program entry VA (`rtld.base_va` if present, otherwise `main.base_va`).
    pub entry_va: GuestVAddr,
    /// Total contiguous virtual code bytes spanned by all planned modules.
    pub total_code_bytes: ByteLen,
    /// Validated 64-bit `NPDM` metadata.
    pub npdm: NpdmMetadata,
    /// Modules ordered strictly by [`EXEFS_NSO_LOAD_ORDER`].
    pub modules: Vec<ExefsPlannedModule>,
}

/// Summary of one loaded NSO module returned by [`load_exefs_into_page_table`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExefsLoadedModule {
    /// Canonical `ExeFS` module name.
    pub name: String,
    /// Virtual base address where this module was mapped.
    pub base_va: GuestVAddr,
    /// Total virtual span of this module in bytes.
    pub size: ByteLen,
    /// Mapped segments of this module.
    pub segments: Vec<ExefsLoadSegment>,
}

/// Result of loading a multi-NSO `ExeFS` bundle into [`KPageTable`] and [`PublishedPageTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExefsLoadResult {
    /// Initial program entry VA (`rtld.base_va` if present, otherwise `main.base_va`).
    pub entry_va: GuestVAddr,
    /// Loaded modules in canonical [`EXEFS_NSO_LOAD_ORDER`].
    pub modules: Vec<ExefsLoadedModule>,
    /// Total virtual code bytes spanned by all loaded modules.
    pub total_code_bytes: ByteLen,
    /// Validated 64-bit `NPDM` metadata.
    pub npdm: NpdmMetadata,
    /// Ordered [`MappingChangeBatch`] list published to [`PublishedPageTable`].
    pub batches: Vec<MappingChangeBatch>,
}

const fn align_up_page(size: u64) -> Result<u64, LoaderError> {
    match size.checked_add(GUEST_PAGE_MASK) {
        Some(v) => Ok(v & !GUEST_PAGE_MASK),
        None => Err(LoaderError::Overflow),
    }
}

fn canonical_slot(name: &str) -> Option<usize> {
    EXEFS_NSO_LOAD_ORDER.iter().position(|&cand| cand == name)
}

fn plan_single_nso_module(
    name: &str,
    source_index: usize,
    raw_bytes: &[u8],
    base_va: GuestVAddr,
) -> Result<ExefsPlannedModule, LoaderError> {
    let image = NsoImage::parse(raw_bytes)?;
    let hdr = image.header;
    if hdr.text.decompressed_size == 0 {
        return Err(LoaderError::EmptySegment);
    }
    // Entry VA is anchored at `base_va`, so every NSO module must begin `.text` at offset 0.
    if hdr.text.memory_offset != 0 {
        return Err(LoaderError::InvalidField("nso_text_memory_offset_nonzero"));
    }

    let mut segments = Vec::with_capacity(3);
    let mut ranges = [(0u64, 0u64); 3];
    let mut max_end = base_va.get();

    let specs = [
        (
            NsoSegmentKind::Text,
            u64::from(hdr.text.memory_offset),
            u64::from(hdr.text.decompressed_size),
            0u64,
            MemoryState::Code,
            MemoryPermission::READ_EXECUTE,
        ),
        (
            NsoSegmentKind::Ro,
            u64::from(hdr.ro.memory_offset),
            u64::from(hdr.ro.decompressed_size),
            0u64,
            MemoryState::Code,
            MemoryPermission::READ,
        ),
        (
            NsoSegmentKind::Data,
            u64::from(hdr.data.memory_offset),
            u64::from(hdr.data.decompressed_size)
                .checked_add(u64::from(hdr.bss_size()))
                .ok_or(LoaderError::Overflow)?,
            u64::from(hdr.bss_size()),
            MemoryState::CodeData,
            MemoryPermission::READ_WRITE,
        ),
    ];

    for (idx, (kind, mem_off, raw_mem_len, bss_bytes, state, permission)) in
        specs.into_iter().enumerate()
    {
        if raw_mem_len == 0 {
            continue;
        }
        require_page_aligned(mem_off)?;
        let mem_size = align_up_page(raw_mem_len)?;
        let seg_va = base_va
            .get()
            .checked_add(mem_off)
            .ok_or(LoaderError::Overflow)?;
        let seg_end = seg_va.checked_add(mem_size).ok_or(LoaderError::Overflow)?;
        if let Some(slot) = ranges.get_mut(idx) {
            *slot = (mem_off, mem_size);
        }
        max_end = max_end.max(seg_end);
        segments.push(ExefsLoadSegment {
            kind,
            va: GuestVAddr::new(seg_va),
            mem_size: ByteLen::new(mem_size),
            bss_size: ByteLen::new(bss_bytes),
            state,
            permission,
        });
    }

    check_non_overlapping_ranges(&ranges)?;
    let size = max_end
        .checked_sub(base_va.get())
        .ok_or(LoaderError::Overflow)?;
    Ok(ExefsPlannedModule {
        name: String::from(name),
        source_index,
        image,
        base_va,
        size: ByteLen::new(size),
        segments,
    })
}

/// Validates an `ExeFS` `NPDM` + multi-NSO module set and computes a sequential 4 KiB-aligned
/// virtual layout inside `[code_region_start, code_region_start + code_region_size)`.
pub fn plan_exefs_load(
    code_region_start: GuestVAddr,
    code_region_size: ByteLen,
    npdm_bytes: &[u8],
    modules: &[ExefsModuleInput],
) -> Result<ExefsLoadPlan, LoaderError> {
    require_page_aligned(code_region_start.get())?;
    require_page_aligned(code_region_size.get())?;
    let code_region_end = code_region_start
        .get()
        .checked_add(code_region_size.get())
        .ok_or(LoaderError::Overflow)?;

    let npdm = NpdmMetadata::parse(npdm_bytes)?;
    match (npdm.header.is_64_bit, npdm.header.address_space_kind) {
        (true, AddressSpaceKind::Bit64)
        | (false, AddressSpaceKind::Bit32 | AddressSpaceKind::Bit32WithoutAlias) => {}
        _ => {
            return Err(LoaderError::InvalidField(
                "unsupported NPDM address space kind",
            ));
        }
    }
    if crate::validate_thread_priority(npdm.header.main_thread_priority).is_err() {
        return Err(LoaderError::InvalidField(
            "invalid NPDM main thread priority",
        ));
    }

    let mut ordered_slots: [Option<usize>; 13] = [None; 13];
    for (idx, module) in modules.iter().enumerate() {
        let slot = canonical_slot(&module.name)
            .ok_or(LoaderError::InvalidField("unknown ExeFS NSO module name"))?;
        let target = ordered_slots
            .get_mut(slot)
            .ok_or(LoaderError::InvalidField("unknown ExeFS NSO module name"))?;
        if target.is_some() {
            return Err(LoaderError::InvalidField("duplicate ExeFS NSO module name"));
        }
        *target = Some(idx);
    }

    if ordered_slots
        .get(MAIN_MODULE_SLOT)
        .copied()
        .flatten()
        .is_none()
    {
        return Err(LoaderError::InvalidField("missing required main NSO"));
    }

    let mut planned_modules = Vec::new();
    let mut cursor_va = code_region_start.get();
    for (&name, slot) in EXEFS_NSO_LOAD_ORDER.iter().zip(ordered_slots.iter()) {
        let Some(source_index) = *slot else {
            continue;
        };
        let input = modules
            .get(source_index)
            .ok_or(LoaderError::InvalidField("invalid module index"))?;
        let planned =
            plan_single_nso_module(name, source_index, &input.bytes, GuestVAddr::new(cursor_va))?;
        let next_va = cursor_va
            .checked_add(planned.size.get())
            .ok_or(LoaderError::Overflow)?;
        if next_va > code_region_end {
            let rel_off = cursor_va
                .checked_sub(code_region_start.get())
                .ok_or(LoaderError::Overflow)?;
            return Err(LoaderError::OutOfBounds {
                offset: rel_off,
                size: planned.size.get(),
                limit: code_region_size.get(),
            });
        }
        cursor_va = next_va;
        planned_modules.push(planned);
    }

    let entry_va = planned_modules
        .first()
        .map(|m| m.base_va)
        .ok_or(LoaderError::InvalidField("missing required main NSO"))?;
    let total_code_bytes = cursor_va
        .checked_sub(code_region_start.get())
        .ok_or(LoaderError::Overflow)?;

    Ok(ExefsLoadPlan {
        entry_va,
        total_code_bytes: ByteLen::new(total_code_bytes),
        npdm,
        modules: planned_modules,
    })
}

/// Loads a validated [`ExefsLoadPlan`] into `page_table` and `published` using the 3-step
/// `PendingZero` protocol (physical zeroing + decompressed segment copy outside the kernel lock).
pub fn load_exefs_into_page_table<A, P>(
    page_table: &mut KPageTable,
    published: &mut PublishedPageTable,
    plan: &ExefsLoadPlan,
    modules: &[ExefsModuleInput],
    mut alloc_paddr: A,
    mut populate_physical: P,
) -> Result<ExefsLoadResult, NroLoadError>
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
    let mut flat_segments: Vec<(ExefsLoadSegment, Vec<u8>)> = Vec::new();
    for planned in &plan.modules {
        let input = modules
            .get(planned.source_index)
            .ok_or_else(|| fail_load(LoaderError::InvalidField("invalid module index")))?;
        for &seg in &planned.segments {
            if !page_table.can_contain(seg.va, seg.mem_size, seg.state) {
                return Err(fail_load(LoaderError::PageTable(
                    PageTableError::InvalidMemoryRegion {
                        addr: seg.va,
                        len: seg.mem_size,
                    },
                )));
            }
            let payload = planned
                .image
                .decompress_segment(&input.bytes, seg.kind)
                .map_err(fail_load)?;
            flat_segments.push((seg, payload));
        }
    }

    // Step 1: reserve all segments as PendingZero inside KPageTable.
    let mut reservations: Vec<FreshMapReservation> = Vec::with_capacity(flat_segments.len());
    for (seg, _) in &flat_segments {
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

    // Step 2: zero physical pages and write decompressed payloads outside KernelLock.
    let mut receipts: Vec<ZeroedPhysicalReceipt> = Vec::with_capacity(reservations.len());
    for (res, (seg, payload)) in reservations.iter().zip(flat_segments.iter()) {
        match populate_physical(res.paddr, res.len, res.zero_kind, payload, seg.bss_size) {
            Ok(receipt) => receipts.push(receipt),
            Err(cause) => return Err(abort_with_error(page_table, reservations, cause)),
        }
    }

    // Pre-validate published epoch and receipts so commit cannot leave partial mappings.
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

    let loaded_modules = plan
        .modules
        .iter()
        .map(|m| ExefsLoadedModule {
            name: m.name.clone(),
            base_va: m.base_va,
            size: m.size,
            segments: m.segments.clone(),
        })
        .collect();

    Ok(ExefsLoadResult {
        entry_va: plan.entry_va,
        modules: loaded_modules,
        total_code_bytes: plan.total_code_bytes,
        npdm: plan.npdm.clone(),
        batches,
    })
}

const fn fail_load(cause: LoaderError) -> NroLoadError {
    NroLoadError {
        cause,
        unmapped_paddrs: Vec::new(),
        abort_errors: Vec::new(),
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "synthetic ExeFS NSO/NPDM builders in unit tests use concise offset arithmetic"
)]
mod tests {
    use std::collections::BTreeMap;

    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{KernelZeroKind, MappingEpochClock};
    use viberden_types::{
        ByteLen, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr, MappingEpoch, Platform,
    };

    use super::{
        EXEFS_NSO_LOAD_ORDER, ExefsModuleInput, load_exefs_into_page_table, plan_exefs_load,
    };
    use crate::loader::LoaderError;
    use crate::loader::npdm::{ACID_BODY_OFFSET_SWITCH1, NPDM_HEADER_SIZE};
    use crate::loader::nso::{NSO_HEADER_SIZE, NsoSegmentKind};
    use crate::memory_types::{AddressSpaceKind, MemoryPermission, RegionBounds};
    use crate::page_table::{
        DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_39, HOS_REGION_ALIGNMENT, KPageTable,
        PageTableConfig, PageTableError, ZeroedPhysicalReceipt,
    };
    use crate::published_table::PublishedPageTable;

    fn build_synthetic_npdm(is_64_bit: bool) -> Vec<u8> {
        let aci_off = NPDM_HEADER_SIZE;
        let aci_size = 0x40;
        let signed_off = aci_off + aci_size;
        let signed_size = ACID_BODY_OFFSET_SWITCH1 + 0x40;
        let total = signed_off + signed_size;
        let mut buf = vec![0u8; total];

        buf[0..4].copy_from_slice(b"META");
        // flags: bit0 = is_64_bit, bits[3:1] = AddressSpaceKind::Bit64 (3)
        buf[0x0C] = u8::from(is_64_bit) | (3 << 1);
        buf[0x0E] = 44; // main thread priority
        buf[0x0F] = 0; // default core
        buf[0x1C..0x20].copy_from_slice(&0x0010_0000_u32.to_le_bytes());
        buf[0x20..0x28].copy_from_slice(b"TestApp\0");
        buf[0x70..0x74].copy_from_slice(&(aci_off as u32).to_le_bytes());
        buf[0x74..0x78].copy_from_slice(&(aci_size as u32).to_le_bytes());
        buf[0x78..0x7C].copy_from_slice(&(signed_off as u32).to_le_bytes());
        buf[0x7C..0x80].copy_from_slice(&(signed_size as u32).to_le_bytes());

        buf[aci_off..aci_off + 4].copy_from_slice(b"ACI0");
        buf[aci_off + 0x10..aci_off + 0x18]
            .copy_from_slice(&0x0100_0000_0000_1000_u64.to_le_bytes());

        let acid_body = signed_off + ACID_BODY_OFFSET_SWITCH1;
        buf[acid_body..acid_body + 4].copy_from_slice(b"ACID");
        buf[acid_body + 0x04..acid_body + 0x08].copy_from_slice(&0x40_u32.to_le_bytes());
        buf[acid_body + 0x10..acid_body + 0x18]
            .copy_from_slice(&0x0100_0000_0000_0000_u64.to_le_bytes());
        buf[acid_body + 0x18..acid_body + 0x20]
            .copy_from_slice(&0x0100_FFFF_FFFF_FFFF_u64.to_le_bytes());
        buf
    }

    fn lz4_encode_literals_only(src: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        if src.len() < 15 {
            out.push((src.len() as u8) << 4);
        } else {
            out.push(0xF0);
            let mut rem = src.len() - 15;
            while rem >= 255 {
                out.push(255);
                rem -= 255;
            }
            out.push(rem as u8);
        }
        out.extend_from_slice(src);
        out
    }

    fn build_synthetic_nso(
        text: &[u8],
        ro: &[u8],
        data: &[u8],
        bss_size: u32,
        compress_text: bool,
    ) -> Vec<u8> {
        let text_off = NSO_HEADER_SIZE as u32;
        let stored_text = if compress_text {
            lz4_encode_literals_only(text)
        } else {
            text.to_vec()
        };
        let ro_off = text_off + stored_text.len() as u32;
        let data_off = ro_off + ro.len() as u32;

        let text_mem_off = 0u32;
        let text_mem_span = ((text.len() as u32) + 0xFFF) & !0xFFF;
        let ro_mem_off = text_mem_span;
        let ro_mem_span = ((ro.len() as u32) + 0xFFF) & !0xFFF;
        let data_mem_off = ro_mem_off + ro_mem_span;

        let mut buf = vec![0u8; NSO_HEADER_SIZE];
        buf[0..4].copy_from_slice(b"NSO0");
        let flags: u32 = u32::from(compress_text);
        buf[0x0C..0x10].copy_from_slice(&flags.to_le_bytes());

        // .text header
        buf[0x10..0x14].copy_from_slice(&text_off.to_le_bytes());
        buf[0x14..0x18].copy_from_slice(&text_mem_off.to_le_bytes());
        buf[0x18..0x1C].copy_from_slice(&(text.len() as u32).to_le_bytes());
        buf[0x1C..0x20].copy_from_slice(&1u32.to_le_bytes());

        // .ro header
        buf[0x20..0x24].copy_from_slice(&ro_off.to_le_bytes());
        buf[0x24..0x28].copy_from_slice(&ro_mem_off.to_le_bytes());
        buf[0x28..0x2C].copy_from_slice(&(ro.len() as u32).to_le_bytes());
        buf[0x2C..0x30].copy_from_slice(&1u32.to_le_bytes());

        // .data header
        buf[0x30..0x34].copy_from_slice(&data_off.to_le_bytes());
        buf[0x34..0x38].copy_from_slice(&data_mem_off.to_le_bytes());
        buf[0x38..0x3C].copy_from_slice(&(data.len() as u32).to_le_bytes());
        buf[0x3C..0x40].copy_from_slice(&bss_size.to_le_bytes());

        // compressed sizes
        buf[0x60..0x64].copy_from_slice(&(stored_text.len() as u32).to_le_bytes());
        buf[0x64..0x68].copy_from_slice(&(ro.len() as u32).to_le_bytes());
        buf[0x68..0x6C].copy_from_slice(&(data.len() as u32).to_le_bytes());

        buf.extend_from_slice(&stored_text);
        buf.extend_from_slice(ro);
        buf.extend_from_slice(data);
        buf
    }

    fn test_page_table(code_start: u64, code_size: u64) -> KPageTable {
        KPageTable::new(
            PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::for_platform(Platform::Switch1),
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(GuestVAddr::new(code_start), ByteLen::new(code_size)),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            MappingEpochClock::new(),
        )
        .unwrap()
    }

    #[test]
    fn multi_nso_exefs_loads_in_canonical_order_with_lz4_permissions_and_bss_zeroing() {
        assert_eq!(EXEFS_NSO_LOAD_ORDER[0], "rtld");
        assert_eq!(EXEFS_NSO_LOAD_ORDER[1], "main");
        assert_eq!(EXEFS_NSO_LOAD_ORDER[12], "sdk");

        let npdm = build_synthetic_npdm(true);
        let rtld_bytes = build_synthetic_nso(&[0x11; 64], &[], &[], 0, false);
        let main_bytes = build_synthetic_nso(&[0x22; 128], &[0x33; 48], &[0x44; 32], 0x1000, true);
        let subsdk0_bytes = build_synthetic_nso(&[0x55; 16], &[0x66; 16], &[], 0, false);
        let sdk_bytes = build_synthetic_nso(&[0x77; 32], &[], &[0x88; 16], 0, true);

        // Intentionally pass out-of-order inputs; loader must sort by canonical EXEFS_NSO_LOAD_ORDER.
        let inputs = vec![
            ExefsModuleInput {
                name: String::from("sdk"),
                bytes: sdk_bytes,
            },
            ExefsModuleInput {
                name: String::from("main"),
                bytes: main_bytes,
            },
            ExefsModuleInput {
                name: String::from("subsdk0"),
                bytes: subsdk0_bytes,
            },
            ExefsModuleInput {
                name: String::from("rtld"),
                bytes: rtld_bytes,
            },
        ];

        let code_start = GuestVAddr::new(HOS_ASLR_START_39);
        let code_size = ByteLen::new(HOS_REGION_ALIGNMENT);
        let plan = plan_exefs_load(code_start, code_size, &npdm, &inputs).unwrap();

        let names: Vec<&str> = plan.modules.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["rtld", "main", "subsdk0", "sdk"]);
        assert_eq!(plan.entry_va, plan.modules[0].base_va);
        assert_eq!(plan.entry_va, code_start);

        // Verify sequential page-aligned VAs with zero gaps/overlaps.
        let mut expected_va = code_start.get();
        for m in &plan.modules {
            assert_eq!(m.base_va.get(), expected_va);
            assert_eq!(m.base_va.get() & 0xFFF, 0);
            assert_eq!(m.size.get() & 0xFFF, 0);
            expected_va += m.size.get();
        }
        assert_eq!(plan.total_code_bytes.get(), expected_va - code_start.get());

        let mut pt = test_page_table(code_start.get(), code_size.get());
        let mut published = PublishedPageTable::new(MappingEpoch::new(0));
        let mut next_paddr = 0x8000_0000u64;
        let mut phys_mem: BTreeMap<u64, Vec<u8>> = BTreeMap::new();

        let res = load_exefs_into_page_table(
            &mut pt,
            &mut published,
            &plan,
            &inputs,
            |len| {
                let pa = GuestPAddr::new(next_paddr);
                next_paddr += len.get();
                Some(pa)
            },
            |paddr, len, kind, payload, _bss| {
                assert_eq!(kind, KernelZeroKind::ProcessImageBssZero);
                let mut page_buf = vec![0u8; len.get() as usize];
                page_buf[..payload.len()].copy_from_slice(payload);
                phys_mem.insert(paddr.get(), page_buf);
                Ok(ZeroedPhysicalReceipt { paddr, len, kind })
            },
        )
        .unwrap();

        assert_eq!(res.entry_va, code_start);
        assert_eq!(res.modules.len(), 4);
        assert_eq!(res.total_code_bytes, plan.total_code_bytes);
        assert_eq!(res.batches.len(), 8);

        // Verify main module segment permissions, states, and physical bytes (including LZ4 + .bss).
        let main_mod = &res.modules[1];
        assert_eq!(main_mod.name, "main");
        assert_eq!(main_mod.segments.len(), 3);
        assert_eq!(main_mod.segments[0].kind, NsoSegmentKind::Text);
        assert_eq!(
            main_mod.segments[0].permission,
            MemoryPermission::READ_EXECUTE
        );
        assert_eq!(main_mod.segments[1].kind, NsoSegmentKind::Ro);
        assert_eq!(main_mod.segments[1].permission, MemoryPermission::READ);
        assert_eq!(main_mod.segments[2].kind, NsoSegmentKind::Data);
        assert_eq!(
            main_mod.segments[2].permission,
            MemoryPermission::READ_WRITE
        );
        assert_eq!(main_mod.segments[2].mem_size.get(), 2 * GUEST_PAGE_SIZE);

        for seg in &main_mod.segments {
            let (info, _page_info) = pt.query_memory(seg.va);
            assert_eq!(info.state(), Some(seg.state));
            assert_eq!(info.permission, seg.permission);
            let mut trs = Vec::new();
            let _ = published
                .translate_range(seg.va, seg.mem_size, &mut trs)
                .unwrap();
            let raw = phys_mem.get(&trs[0].paddr.get()).unwrap();
            match seg.kind {
                NsoSegmentKind::Text => assert_eq!(&raw[..128], &[0x22; 128]),
                NsoSegmentKind::Ro => assert_eq!(&raw[..48], &[0x33; 48]),
                NsoSegmentKind::Data => {
                    assert_eq!(&raw[..32], &[0x44; 32]);
                    assert!(raw[32..].iter().all(|&b| b == 0));
                }
            }
        }
    }

    #[test]
    fn plan_exefs_entry_without_rtld_and_validation_fail_closed() {
        let npdm_64 = build_synthetic_npdm(true);
        let npdm_32 = build_synthetic_npdm(false);
        let main_bytes = build_synthetic_nso(&[0xAA; 16], &[], &[], 0, false);

        // Without rtld, entry_va == main.base_va.
        let main_only = vec![ExefsModuleInput {
            name: String::from("main"),
            bytes: main_bytes.clone(),
        }];
        let plan = plan_exefs_load(
            GuestVAddr::new(0x0080_0000),
            ByteLen::new(0x0001_0000),
            &npdm_64,
            &main_only,
        )
        .unwrap();
        assert_eq!(plan.entry_va, GuestVAddr::new(0x0080_0000));
        assert_eq!(plan.modules.len(), 1);
        assert_eq!(plan.modules[0].name, "main");

        // 32-bit NPDM with Bit64 address space mismatches and fails closed;
        // 32-bit NPDM with Bit32 / Bit32WithoutAlias succeeds.
        assert!(matches!(
            plan_exefs_load(
                GuestVAddr::new(0x0020_0000),
                ByteLen::new(0x0001_0000),
                &npdm_32,
                &main_only,
            ),
            Err(LoaderError::InvalidField(_))
        ));
        let mut npdm_32_valid = npdm_32.clone();
        npdm_32_valid[0x0C] = 0x00; // is_64_bit = false, AddressSpaceKind::Bit32 (0)
        let plan_32 = plan_exefs_load(
            GuestVAddr::new(0x0020_0000),
            ByteLen::new(0x0001_0000),
            &npdm_32_valid,
            &main_only,
        )
        .unwrap();
        assert!(!plan_32.npdm.header.is_64_bit);
        assert_eq!(
            plan_32.npdm.header.address_space_kind,
            AddressSpaceKind::Bit32
        );
        let mut npdm_32_no_alias = npdm_32.clone();
        npdm_32_no_alias[0x0C] = 0x04; // is_64_bit = false, AddressSpaceKind::Bit32WithoutAlias (2 << 1)
        let plan_32_na = plan_exefs_load(
            GuestVAddr::new(0x0020_0000),
            ByteLen::new(0x0001_0000),
            &npdm_32_no_alias,
            &main_only,
        )
        .unwrap();
        assert_eq!(
            plan_32_na.npdm.header.address_space_kind,
            AddressSpaceKind::Bit32WithoutAlias
        );

        // Missing main fails closed.
        let rtld_only = vec![ExefsModuleInput {
            name: String::from("rtld"),
            bytes: main_bytes.clone(),
        }];
        assert!(matches!(
            plan_exefs_load(
                GuestVAddr::new(0x0080_0000),
                ByteLen::new(0x0001_0000),
                &npdm_64,
                &rtld_only,
            ),
            Err(LoaderError::InvalidField(_))
        ));

        // Unknown module name fails closed.
        let unknown = vec![
            ExefsModuleInput {
                name: String::from("main"),
                bytes: main_bytes.clone(),
            },
            ExefsModuleInput {
                name: String::from("subsdk99"),
                bytes: main_bytes.clone(),
            },
        ];
        assert!(matches!(
            plan_exefs_load(
                GuestVAddr::new(0x0080_0000),
                ByteLen::new(0x0001_0000),
                &npdm_64,
                &unknown,
            ),
            Err(LoaderError::InvalidField(_))
        ));

        // Duplicate module name fails closed.
        let dup = vec![
            ExefsModuleInput {
                name: String::from("main"),
                bytes: main_bytes.clone(),
            },
            ExefsModuleInput {
                name: String::from("main"),
                bytes: main_bytes.clone(),
            },
        ];
        assert!(matches!(
            plan_exefs_load(
                GuestVAddr::new(0x0080_0000),
                ByteLen::new(0x0001_0000),
                &npdm_64,
                &dup,
            ),
            Err(LoaderError::InvalidField(_))
        ));

        // Empty .text fails closed.
        let empty_text = vec![ExefsModuleInput {
            name: String::from("main"),
            bytes: build_synthetic_nso(&[], &[0x11; 16], &[], 0, false),
        }];
        assert_eq!(
            plan_exefs_load(
                GuestVAddr::new(0x0080_0000),
                ByteLen::new(0x0001_0000),
                &npdm_64,
                &empty_text,
            ),
            Err(LoaderError::EmptySegment)
        );

        // Code-region overflow fails closed (1 page region, 2 modules needing 2 pages).
        let two_mods = vec![
            ExefsModuleInput {
                name: String::from("rtld"),
                bytes: main_bytes.clone(),
            },
            ExefsModuleInput {
                name: String::from("main"),
                bytes: main_bytes,
            },
        ];
        assert!(matches!(
            plan_exefs_load(
                GuestVAddr::new(0x0080_0000),
                ByteLen::new(GUEST_PAGE_SIZE),
                &npdm_64,
                &two_mods,
            ),
            Err(LoaderError::OutOfBounds { .. })
        ));
        // Exact boundary (2 pages for 2 1-page modules) succeeds.
        assert!(
            plan_exefs_load(
                GuestVAddr::new(0x0080_0000),
                ByteLen::new(2 * GUEST_PAGE_SIZE),
                &npdm_64,
                &two_mods,
            )
            .is_ok()
        );
    }

    #[test]
    fn rejects_mismatched_is_64_bit_and_address_space_combinations() {
        let npdm_64 = build_synthetic_npdm(true);
        let main_only = vec![ExefsModuleInput {
            name: String::from("main"),
            bytes: build_synthetic_nso(&[0x1F, 0x20, 0x03, 0xD5], &[], &[], 0, false),
        }];
        for bad_flags in [
            0x01_u8,         // is_64_bit=true, Bit32 (0)
            0x01 | (2 << 1), // is_64_bit=true, Bit32WithoutAlias (2)
            0x01 | (1 << 1), // is_64_bit=true, Bit64Deprecated (1)
            1 << 1,          // is_64_bit=false, Bit64Deprecated (1)
        ] {
            let mut bad_npdm = npdm_64.clone();
            bad_npdm[0x0C] = bad_flags;
            assert!(
                matches!(
                    plan_exefs_load(
                        GuestVAddr::new(0x0020_0000),
                        ByteLen::new(0x0001_0000),
                        &bad_npdm,
                        &main_only,
                    ),
                    Err(LoaderError::InvalidField(_))
                ),
                "expected fail-closed for NPDM flags=0x{bad_flags:02x}"
            );
        }
    }

    #[test]
    fn load_exefs_rollback_and_fail_closed_paths() {
        let npdm_64 = build_synthetic_npdm(true);
        let main_bytes = build_synthetic_nso(&[0xAA; 16], &[], &[], 0, false);
        let main_only = vec![ExefsModuleInput {
            name: String::from("main"),
            bytes: main_bytes.clone(),
        }];
        let two_mods = vec![
            ExefsModuleInput {
                name: String::from("rtld"),
                bytes: main_bytes.clone(),
            },
            ExefsModuleInput {
                name: String::from("main"),
                bytes: main_bytes,
            },
        ];
        let code_start = GuestVAddr::new(HOS_ASLR_START_39);
        let plan = plan_exefs_load(
            code_start,
            ByteLen::new(HOS_REGION_ALIGNMENT),
            &npdm_64,
            &main_only,
        )
        .unwrap();
        let plan2 = plan_exefs_load(
            code_start,
            ByteLen::new(HOS_REGION_ALIGNMENT),
            &npdm_64,
            &two_mods,
        )
        .unwrap();

        let mut pt = test_page_table(code_start.get(), HOS_REGION_ALIGNMENT);
        let mut published = PublishedPageTable::new(MappingEpoch::new(0));
        let mut alloc_count = 0usize;
        let err = load_exefs_into_page_table(
            &mut pt,
            &mut published,
            &plan2,
            &two_mods,
            |len| {
                alloc_count += 1;
                if alloc_count == 1 {
                    Some(GuestPAddr::new(0x9000_0000))
                } else {
                    let _ = len;
                    None
                }
            },
            |paddr, len, kind, _, _| Ok(ZeroedPhysicalReceipt { paddr, len, kind }),
        )
        .unwrap_err();
        assert_eq!(err.cause, LoaderError::AllocationFailed);
        assert_eq!(
            err.unmapped_paddrs,
            vec![(GuestPAddr::new(0x9000_0000), ByteLen::new(GUEST_PAGE_SIZE))]
        );
        assert_eq!(err.abort_errors.len(), 0);

        // Out-of-range page_table fails closed before allocation.
        let oob_plan = plan_exefs_load(
            GuestVAddr::new(code_start.get() + HOS_REGION_ALIGNMENT),
            ByteLen::new(HOS_REGION_ALIGNMENT),
            &npdm_64,
            &two_mods,
        )
        .unwrap();
        let err_oob = load_exefs_into_page_table(
            &mut pt,
            &mut published,
            &oob_plan,
            &two_mods,
            |_| Some(GuestPAddr::new(0x9000_0000)),
            |paddr, len, kind, _, _| Ok(ZeroedPhysicalReceipt { paddr, len, kind }),
        )
        .unwrap_err();
        assert!(matches!(
            err_oob.cause,
            LoaderError::PageTable(PageTableError::InvalidMemoryRegion { .. })
        ));
        assert_eq!(err_oob.unmapped_paddrs.len(), 0);

        // Populate error rolls back cleanly.
        let err_pop = load_exefs_into_page_table(
            &mut pt,
            &mut published,
            &plan,
            &main_only,
            |_| Some(GuestPAddr::new(0x9100_0000)),
            |_, _, _, _, _| Err(LoaderError::AllocationFailed),
        )
        .unwrap_err();
        assert_eq!(err_pop.cause, LoaderError::AllocationFailed);
        assert_eq!(
            err_pop.unmapped_paddrs,
            vec![(GuestPAddr::new(0x9100_0000), ByteLen::new(GUEST_PAGE_SIZE))]
        );

        // Pre-commit receipt mismatch fails closed and rolls back.
        let err_rec = load_exefs_into_page_table(
            &mut pt,
            &mut published,
            &plan,
            &main_only,
            |_| Some(GuestPAddr::new(0x9200_0000)),
            |_paddr, len, kind, _, _| {
                Ok(ZeroedPhysicalReceipt {
                    paddr: GuestPAddr::new(0x9999_0000),
                    len,
                    kind,
                })
            },
        )
        .unwrap_err();
        assert!(matches!(err_rec.cause, LoaderError::PageTable(_)));
        assert_eq!(
            err_rec.unmapped_paddrs,
            vec![(GuestPAddr::new(0x9200_0000), ByteLen::new(GUEST_PAGE_SIZE))]
        );
    }

    #[test]
    fn rejects_nonzero_text_memory_offset_for_main_only_and_rtld_main_before_reservation() {
        let npdm_64 = build_synthetic_npdm(true);
        let code_start = GuestVAddr::new(HOS_ASLR_START_39);
        let code_size = ByteLen::new(HOS_REGION_ALIGNMENT);

        let valid_nso = build_synthetic_nso(&[0xAA; 16], &[], &[], 0, false);
        let mut shifted_nso = build_synthetic_nso(&[0xBB; 16], &[], &[], 0, false);
        // Set `.text.memory_offset` (0x14..0x18) to 0x1000 while keeping `.ro`/`.data` empty.
        shifted_nso[0x14..0x18].copy_from_slice(&0x1000_u32.to_le_bytes());

        let expected = Err(LoaderError::InvalidField("nso_text_memory_offset_nonzero"));

        // 1. main-only ExeFS with text.memory_offset = 0x1000 fails in planning before any mapping.
        let main_only_bad = vec![ExefsModuleInput {
            name: String::from("main"),
            bytes: shifted_nso.clone(),
        }];
        let pt = test_page_table(code_start.get(), code_size.get());
        let epoch_before = pt.epoch();
        assert_eq!(
            plan_exefs_load(code_start, code_size, &npdm_64, &main_only_bad),
            expected
        );
        assert_eq!(pt.epoch(), epoch_before);
        let (info, _) = pt.query_memory(code_start);
        assert_eq!(info.state(), Some(crate::memory_types::MemoryState::Free));

        // 2. rtld + main where rtld has text.memory_offset = 0x1000 fails before reservation.
        let rtld_bad = vec![
            ExefsModuleInput {
                name: String::from("rtld"),
                bytes: shifted_nso.clone(),
            },
            ExefsModuleInput {
                name: String::from("main"),
                bytes: valid_nso.clone(),
            },
        ];
        assert_eq!(
            plan_exefs_load(code_start, code_size, &npdm_64, &rtld_bad),
            expected
        );

        // 3. rtld + main where main has text.memory_offset = 0x1000 fails before reservation.
        let main_bad = vec![
            ExefsModuleInput {
                name: String::from("rtld"),
                bytes: valid_nso,
            },
            ExefsModuleInput {
                name: String::from("main"),
                bytes: shifted_nso,
            },
        ];
        assert_eq!(
            plan_exefs_load(code_start, code_size, &npdm_64, &main_bad),
            expected
        );
    }

    #[test]
    fn rejects_unsupported_npdm_address_space_and_priority_while_accepting_max_valid() {
        let code_start = GuestVAddr::new(HOS_ASLR_START_39);
        let code_size = ByteLen::new(HOS_REGION_ALIGNMENT);
        let valid_modules = vec![ExefsModuleInput {
            name: String::from("main"),
            bytes: build_synthetic_nso(&[0xAA; 16], &[], &[], 0, false),
        }];

        // 1. A64 36-bit `Bit64Deprecated` (flags = 0x03) must fail closed before reservation.
        let mut npdm_bit64_deprecated = build_synthetic_npdm(true);
        npdm_bit64_deprecated[0x0C] = 0x03;
        assert_eq!(
            plan_exefs_load(
                code_start,
                code_size,
                &npdm_bit64_deprecated,
                &valid_modules
            ),
            Err(LoaderError::InvalidField(
                "unsupported NPDM address space kind"
            ))
        );

        // 2. Out-of-range main thread priority (64) must fail closed.
        let mut npdm_bad_prio = build_synthetic_npdm(true);
        npdm_bad_prio[0x0E] = 64;
        assert_eq!(
            plan_exefs_load(code_start, code_size, &npdm_bad_prio, &valid_modules),
            Err(LoaderError::InvalidField(
                "invalid NPDM main thread priority"
            ))
        );

        // 3. Valid 39-bit `Bit64` (flags = 0x07) with max valid priority 63 succeeds.
        let mut npdm_max_prio = build_synthetic_npdm(true);
        npdm_max_prio[0x0C] = 0x07;
        npdm_max_prio[0x0E] = 63;
        let plan = plan_exefs_load(code_start, code_size, &npdm_max_prio, &valid_modules).unwrap();
        assert_eq!(plan.npdm.header.address_space_kind, AddressSpaceKind::Bit64);
        assert_eq!(plan.npdm.header.main_thread_priority, 63);
    }
}
