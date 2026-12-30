//! The memory that the pointers of a table lead to, found when a draw or a dispatch is prepared
//! ([`PointerTable`]).

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_shader::{MAX_SSBO_BIND_RANGE, PointerTable, SsboBinding, TablePart};
use viberden_types::{ByteLen, GpuVAddr};

use super::ssbos::declared_size;

/// Largest table read. The table is read again at every use.
pub(super) const MAX_TABLE_BYTES: u64 = 1024 * 1024;

/// Guest memory that holds what all the pointers of a table lead to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TableMemory {
    /// Aligned for the host.
    pub(super) start: u64,
    /// Bytes that the program is known to reach.
    pub(super) reached: u64,
    /// Whether it reaches no more than that.
    pub(super) exact: bool,
}

impl TableMemory {
    /// What the program reads to turn an address into an offset.
    pub(super) fn place(memory: Option<Self>) -> Vec<u8> {
        memory.map_or(0, |m| m.start).to_le_bytes().to_vec()
    }
}

/// The memories found for one stage. Its bindings must all speak of the same one, so a table that
/// changes meanwhile is not read again.
#[derive(Debug, Default)]
pub(super) struct TableMemories(Vec<(u32, PointerTable, Option<TableMemory>)>);

impl TableMemories {
    /// Memory of `table`, one of those that `ssbos` name. `None` when no pointer leads anywhere.
    pub(super) fn of(
        &mut self,
        bank: u32,
        table: PointerTable,
        ssbos: &[SsboBinding],
        cbuf: &[u8],
        align: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<TableMemory>, GpuExecError> {
        let known = self.0.iter().find(|(b, t, _)| (*b, *t) == (bank, table));
        if let Some(&(_, _, memory)) = known {
            return Ok(memory);
        }
        let location = table.pack(TablePart::Memory);
        let reach = ssbos
            .iter()
            .find(|s| s.cbuf_binding == bank && Some(s.cbuf_byte_offset) == location)
            .map_or(0, |s| s.min_byte_range);
        let memory = find_memory(table, reach, cbuf, align, bus)?;
        self.0.push((bank, table, memory));
        Ok(memory)
    }
}

/// `reach` is the most bytes that the program takes from one pointer, or zero when nobody knows.
pub(super) fn find_memory(
    table: PointerTable,
    reach: u32,
    cbuf: &[u8],
    align: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Option<TableMemory>, GpuExecError> {
    let holder = usize::try_from(table.holder).unwrap_or(usize::MAX);
    let address = holder
        .checked_add(8)
        .and_then(|end| cbuf.get(holder..end)?.first_chunk::<8>())
        .map_or(0, |bytes| u64::from_le_bytes(*bytes));
    if address == 0 {
        return Ok(None);
    }
    let size = declared_size(table.holder, cbuf).ok_or(GpuExecError::UnsupportedOp {
        op: "pointer_table_without_size",
    })?;
    if size > MAX_TABLE_BYTES {
        return Err(GpuExecError::UnsupportedOp {
            op: "pointer_table_over_1mib",
        });
    }
    let mut bytes = vec![0u8; usize::try_from(size).unwrap_or(0)];
    match bus.read_gpu(GpuVAddr::new(address), &mut bytes) {
        // As through any other pointer to nowhere, hardware reads zero.
        Err(GpuExecError::UnmappedGpuVa { .. }) => return Ok(None),
        other => other?,
    }
    // An entry the program does not use can be a leftover, or not a pointer at all.
    let mut found = Vec::new();
    let mut last_page: Option<(u64, bool)> = None;
    let mut mapped = |pointer: u64| {
        let page = pointer & !0xFFF;
        if let Some((p, ok)) = last_page
            && p == page
        {
            return ok;
        }
        let va = GpuVAddr::new(pointer);
        found.clear();
        let ok = match bus.resolve_gpu_physical_ranges(va, ByteLen::new(4), &mut found) {
            // A bus that knows no physical addresses.
            Ok(()) if found.is_empty() => bus.read_gpu(va, &mut [0u8; 4]).is_ok(),
            resolved => resolved.is_ok(),
        };
        last_page = Some((page, ok));
        ok
    };
    let bounds = table
        .pointers(&bytes)
        .filter(|&pointer| mapped(pointer))
        .fold(None, |bounds, pointer| {
            let (first, last) = bounds.unwrap_or((pointer, pointer));
            Some((pointer.min(first), pointer.max(last)))
        });
    let Some((first, last)) = bounds else {
        return Ok(None);
    };
    let start = first & !align.saturating_sub(1);
    let reached = last
        .saturating_add(u64::from(reach.max(4)))
        .saturating_sub(start);
    if reached > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "pointer_table_leads_too_far_apart",
        });
    }
    Ok(Some(TableMemory {
        start,
        reached,
        exact: reach != 0,
    }))
}
