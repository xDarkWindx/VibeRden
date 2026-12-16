//! Unix-only shared-physical view map/unmap helpers for [`crate::FastmemArena`].
//!
//! Kept in a `#[cfg(unix)]` submodule so Windows mutation testing only mutates active Windows
//! placeholder code and Linux mutation testing mutates active POSIX `mmap` code.

use std::collections::BTreeMap;

use crate::fastmem::{FastmemArena, MappedView};
use crate::os_vm::{OsVmError, PlaceholderOps, SharedMemorySection, VmProtect, to_usize};

pub(crate) fn unmap_view_unix(
    arena: &FastmemArena,
    ops: PlaceholderOps,
    mapped_views: &mut BTreeMap<u64, MappedView>,
    view_va: u64,
    view: MappedView,
    cut: (u64, u64),
) -> Result<(), OsVmError> {
    let (cut_start, cut_end) = cut;
    let view_end = view_va.saturating_add(view.len);
    let split_left = cut_start > view_va;
    let split_right = cut_end < view_end;
    let cut_len = cut_end.saturating_sub(cut_start);
    let cut_ptr = arena.subrange_ptr(cut_start)?;
    let cut_len_usize = to_usize(cut_len)?;
    // SAFETY: `[cut_ptr, cut_ptr + cut_len_usize)` is aligned to `view_granularity` (`host_page_size`)
    // and lies strictly within `arena.base` under the `state` lock.
    unsafe { ops.unmap_section_view(cut_ptr, cut_len_usize) }?;
    let _ = mapped_views.remove(&view_va);
    if split_left {
        mapped_views.insert(
            view_va,
            MappedView {
                len: cut_start.saturating_sub(view_va),
                paddr_start: view.paddr_start,
            },
        );
    }
    if split_right {
        let right_paddr = view
            .paddr_start
            .saturating_add(cut_end.saturating_sub(view_va));
        mapped_views.insert(
            cut_end,
            MappedView {
                len: view_end.saturating_sub(cut_end),
                paddr_start: right_paddr,
            },
        );
    }
    Ok(())
}

pub(crate) fn map_view_unix(
    arena: &FastmemArena,
    ops: PlaceholderOps,
    section: &SharedMemorySection,
    va_offset: u64,
    view: MappedView,
    page_protects: &[VmProtect],
) -> Result<(), OsVmError> {
    let ptr = arena.subrange_ptr(va_offset)?;
    let len_usize = to_usize(view.len)?;
    let initial_prot = page_protects
        .first()
        .copied()
        .unwrap_or(VmProtect::NoAccess);
    let uniform = page_protects.iter().all(|&p| p == initial_prot);
    let map_prot = if uniform {
        initial_prot
    } else {
        VmProtect::ReadWrite
    };
    // SAFETY: `[ptr, ptr + len_usize)` is page-aligned inside `arena.base` and
    // `[view.paddr_start, view.paddr_start + view.len)` is validated within `section`.
    unsafe { ops.map_section_view(section, ptr, view.paddr_start, len_usize, map_prot) }?;
    if !uniform && let Err(err) = arena.apply_subpage_protections_in_view(va_offset, page_protects)
    {
        // SAFETY: Roll back the freshly mapped view so physical DRAM is never left exposed as RW
        // outside `mapped_views`.
        let _ = unsafe { ops.unmap_section_view(ptr, len_usize) };
        return Err(err);
    }
    Ok(())
}
