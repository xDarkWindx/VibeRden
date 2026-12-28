//! Memory reached through pointers that a program loads from a table.

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus as _, Maxwell3dConstBufferBinding, Maxwell3dDrawSink as _,
};
use viberden_policy::GpuResidencyMode;
use viberden_shader::{MAX_SSBO_BIND_RANGE, PointerTable, SsboBinding, TablePart};
use viberden_types::{ByteLen, GpuVAddr};

use super::super::pointer_tables::{MAX_TABLE_BYTES, TableMemories, TableMemory, find_memory};
use super::written_ssbos::{assert_clean, draw_without_targets, sink};
use super::{ResidentTestBus, SparseBus, enc_ald};

const HOLDER: usize = 0x110;
const TABLE_AT: u64 = 0x2_0000;
const TABLE: PointerTable = PointerTable {
    holder: 0x110,
    first: 0,
    stride: 8,
};

fn cbuf(address: u64, size: u64) -> Vec<u8> {
    let mut cbuf = vec![0u8; HOLDER + 16];
    cbuf[HOLDER..HOLDER + 8].copy_from_slice(&address.to_le_bytes());
    cbuf[HOLDER + 8..].copy_from_slice(&size.to_le_bytes());
    cbuf
}

fn bus(pointers: &[u64]) -> SparseBus {
    let mut bus = SparseBus::default();
    bus.map_zero(TABLE_AT, 64);
    bus.map_zero(0x5_0000, 0x2000);
    for (at, pointer) in (TABLE_AT..).step_by(8).zip(pointers) {
        bus.write_bytes(at, &pointer.to_le_bytes());
    }
    bus
}

fn find(pointers: &[u64], reach: u32) -> Result<Option<TableMemory>, GpuExecError> {
    find_memory(TABLE, reach, &cbuf(TABLE_AT, 64), 16, &mut bus(pointers))
}

#[test]
fn the_memory_goes_from_the_first_pointer_past_the_last() {
    let memory = |start, reached, exact| {
        Ok(Some(TableMemory {
            start,
            reached,
            exact,
        }))
    };
    let pointers = [0x5_0824, 0, 0x5_0128, 0x5_0400];
    assert_eq!(find(&pointers, 20), memory(0x5_0120, 0x704 + 20, true));
    assert_eq!(find(&pointers, 0), memory(0x5_0120, 0x704 + 4, false));
    // A leftover that leads nowhere does not count.
    assert_eq!(find(&[0x5_0010, 0x99_0000], 4), memory(0x5_0010, 4, true));
    assert_eq!(find(&[0x99_0000], 4), Ok(None));
    assert_eq!(find(&[], 4), Ok(None));
}

#[test]
fn a_table_that_cannot_be_read_leads_nowhere_and_one_too_large_is_refused() {
    let mut bus = bus(&[0x5_0000]);
    let mut with = |address, size| find_memory(TABLE, 4, &cbuf(address, size), 16, &mut bus);
    assert_eq!(with(0, 64), Ok(None));
    assert_eq!(with(0x77_0000, 64), Ok(None));
    let refused = |op| Err(GpuExecError::UnsupportedOp { op });
    assert_eq!(with(TABLE_AT, 0), refused("pointer_table_without_size"));
    assert_eq!(
        with(TABLE_AT, MAX_TABLE_BYTES + 8),
        refused("pointer_table_over_64kib")
    );
}

#[test]
fn pointers_too_far_apart_for_one_buffer_are_refused() {
    let far = 0x5_0000 + MAX_SSBO_BIND_RANGE;
    let mut bus = bus(&[0x5_0000, far]);
    bus.map_zero(far, 64);
    let mut with = |reach| find_memory(TABLE, reach, &cbuf(TABLE_AT, 64), 16, &mut bus);
    assert_eq!(
        with(4),
        Err(GpuExecError::UnsupportedOp {
            op: "pointer_table_leads_too_far_apart"
        })
    );
}

#[test]
fn all_the_bindings_of_a_stage_speak_of_one_memory() {
    let binding = |part| SsboBinding {
        binding: 0,
        cbuf_binding: 0,
        cbuf_byte_offset: TABLE.pack(part).unwrap(),
        writable: false,
        min_byte_range: 20,
        write_extent: viberden_shader::SsboWriteExtent::default(),
        array: None,
        size_follows: false,
    };
    let ssbos = [binding(TablePart::Memory), binding(TablePart::Place)];
    let cbuf = cbuf(TABLE_AT, 64);
    let mut bus = bus(&[0x5_0200]);
    let mut memories = TableMemories::default();
    let first = memories.of(0, TABLE, &ssbos, &cbuf, 16, &mut bus).unwrap();
    assert_eq!(first.map(|m| (m.start, m.reached)), Some((0x5_0200, 20)));
    bus.write_bytes(TABLE_AT, &0x5_0100u64.to_le_bytes());
    assert_eq!(
        memories.of(0, TABLE, &ssbos, &cbuf, 16, &mut bus),
        Ok(first)
    );
    // Another use reads the table again.
    let later = TableMemories::default().of(0, TABLE, &ssbos, &cbuf, 16, &mut bus);
    assert_eq!(later.unwrap().map(|m| m.start), Some(0x5_0100));
    assert_eq!(TableMemory::place(first), 0x5_0200u64.to_le_bytes());
    assert_eq!(TableMemory::place(None), [0; 8]);
}

/// Each vertex loads the pointer at its place in the table and leaves the two words `0, 1` there.
///
/// Games clear the counts of indirect draws like this before other programs add to them.
const CLEAR_WHAT_THE_TABLE_LEADS_TO: [u64; 6] = [
    0x4C18_8180_0447_0000, // iscadd.cc r0, r0, c0[0x110], 3
    0x4C10_0800_0457_FF01, // iadd.x r1, rz, c0[0x114]
    0xEED5_2000_0007_0000, // ldg.e.b64 r0, [r0]
    0x0100_0000_0017_F002, // mov32i r2, 1
    0xEEDC_2000_0047_0002, // stg.e.u32 r2, [r0 + 4]
    0xEEDC_2000_0007_00FF, // stg.e.u32 rz, [r0]
];

#[test]
fn a_draw_writes_where_the_pointers_of_a_table_lead() {
    const VS_VA: u64 = 0x10_0000;
    const DESCRIPTORS_VA: u64 = 0x14_0000;
    // The low word of the addresses wraps on the way.
    const TARGETS_VA: u64 = 0x1_FFFF_F000;
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut bus = ResidentTestBus::new(0xF_0000_0000);
        let mut code = vec![enc_ald(0, 0x2FC, 0)];
        code.extend(CLEAR_WHAT_THE_TABLE_LEADS_TO);
        let mut cmd = draw_without_targets(&mut bus, VS_VA, code, &[]);
        bus.inner.write_bytes(DESCRIPTORS_VA, &cbuf(TABLE_AT, 64));
        cmd.const_buffers[0][0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(DESCRIPTORS_VA),
            size: 0x120,
        });
        cmd.topology = 0; // points: every vertex counts
        cmd.vertex_count = 4;
        bus.inner.write_bytes(TARGETS_VA, &[0xFF; 0x2000]);
        bus.inner.map_zero(TABLE_AT, 64);
        // The third vertex finds a null pointer. Nobody uses the last two.
        let pointers = [0x1820, 0x24, u64::MAX, 0x400, 0x1000, 0x9_0000];
        for (at, offset) in (TABLE_AT..).step_by(8).zip(pointers) {
            let pointer = TARGETS_VA.checked_add(offset).unwrap_or(0);
            bus.inner.write_bytes(at, &pointer.to_le_bytes());
        }
        let cleared = |bus: &ResidentTestBus| {
            let words = bus.inner.read_bytes(TARGETS_VA, 0x2000);
            let words = words
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w));
            let changed = (0u64..).step_by(4).zip(words).filter(|w| w.1 != u32::MAX);
            changed.collect::<Vec<_>>()
        };
        let clears = |offsets: &[u64]| {
            let words = offsets.iter().flat_map(|&at| [(at, 0), (at + 4, 1)]);
            words.collect::<Vec<_>>()
        };

        let mut sink = sink(mode);
        sink.draw(&cmd, &mut bus).unwrap();
        if mode == GpuResidencyMode::Resident {
            let written = |offset| {
                let mut at = Vec::new();
                bus.resolve_gpu_physical_ranges(
                    GpuVAddr::new(TARGETS_VA + offset),
                    ByteLen::new(4),
                    &mut at,
                )
                .unwrap();
                sink.land_handle()
                    .overlaps_dirty_ssbo_exact_phys_ranges(&at)
            };
            assert!(written(0x1820));
            assert!(!written(0x1840), "past what the last pointer leads to");
        }
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        assert_eq!(cleared(&bus), clears(&[0x24, 0x400, 0x1820]), "{mode:?}");

        // The table changes while the constant buffer that leads to it stays the same.
        bus.cpu_write(TABLE_AT + 16, &(TARGETS_VA + 0x800).to_le_bytes());
        bus.cpu_write(TABLE_AT + 8, &(TARGETS_VA + 0x10).to_le_bytes());
        sink.draw(&cmd, &mut bus).unwrap();
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        let all = [0x10, 0x24, 0x400, 0x800, 0x1820];
        assert_eq!(cleared(&bus), clears(&all), "{mode:?}");
        if mode == GpuResidencyMode::Exact {
            // Its draws carry their bytes, and nobody else would ever take what waits here.
            let waiting = sink.data.ssbo_content_cache.take_pending_updates();
            assert!(waiting.is_empty());
        }
        assert_clean(sink);
    }
}
