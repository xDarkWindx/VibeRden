//! Storage buffers that draws write and that stay on the GPU.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use viberden_gpu_core::GpuVAddrRange;
use viberden_gpu_core::maxwell::{
    GpuMemoryBus as _, Maxwell3dConstBufferBinding, Maxwell3dDrawSink as _, Maxwell3dDrawSnapshot,
    Maxwell3dRenderTarget, Maxwell3dShaderProgramSnapshot, Maxwell3dSurfaceLayout,
};
use viberden_policy::{GpuResidencyMode, PolicySet};
use viberden_shader::{MaxwellHeader, ShaderStage, SsboWriteExtent};
use viberden_types::{ByteLen, GpuVAddr};

use super::super::compute_ssbos::tests::{GrowingBus, MIB, VA, binding};
use super::super::dirty_records::PIECE_BYTES;
use super::super::dirty_ssbo::{SpeculativeRead, ssbo_producer_id};
use super::super::ssbo_cache::SsboContentCache;
use super::super::ssbos::{
    FetchedDrawSsbos, SsboBytes, SsboRangeOwner, StageSsboAcc, WrittenSlice,
    coalesce_overlapping_va_ssbos, fetch_all_draw_ssbos_recorded_into,
    fetch_stage_ssbos_with_root_tables, trim_greedy_draw_ssbos_against_non_ssbos,
};
use super::super::worker::WorkerMsg;
use super::super::written_ssbos::{EarlyPart, WrittenRange, add_written_range};
use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::{
    ResidentTestBus, SparseBus, build_shader_stream, enc_ast, enc_exit, enc_mov32i,
    sample_draw_snapshot,
};
use crate::maxwell_3d::EarlyCopy;

const VS_VA: u64 = 0x10_0000;
const FS_VA: u64 = 0x11_0000;
const CBUF_VA: u64 = 0x12_0000;
const COUNTERS_VA: u64 = 0x13_0000;

/// Vertices of a draw, each of which adds one.
const VERTICES: u32 = 3;

/// `ldc.b64` of a pointer in the first constant buffer.
fn enc_ldc_pointer(dest: u8, byte_off: u64) -> u64 {
    (0xEF95u64 << 48) | (byte_off << 20) | (7 << 16) | (255 << 8) | u64::from(dest)
}

/// `red.e.add.u32 [r0], r2`
const RED_ADD_R0_R2: u64 = 0xEBF9_0000_0007_0002;

/// `stg.e.u32 r2, [r0]`
const STG_R0_R2: u64 = 0xEEDC_2000_0007_0002;

/// `ldg.e.u32 r4, [r0]`
const LDG_R4_R0: u64 = 0xEED4_2000_0007_0004;

/// `iadd r2, r2, r4`
const IADD_R2_R2_R4: u64 = 0x5C10_0000_0047_0202;

/// Primitive topology of a draw that runs its vertex shader once per vertex.
const POINTS: u32 = 0;

/// A draw without targets whose vertex shader adds one, atomically, through each of the pointers.
pub(super) fn counting_draw(bus: &mut ResidentTestBus, pointers: &[u64]) -> Maxwell3dDrawSnapshot {
    let mut code = Vec::new();
    for slot in 0..pointers.len() as u64 {
        code.extend([
            enc_ldc_pointer(0, slot * 8),
            enc_mov32i(2, 1),
            RED_ADD_R0_R2,
        ]);
    }
    draw_without_targets(bus, VS_VA, code, pointers)
}

pub(super) fn draw_without_targets(
    bus: &mut ResidentTestBus,
    vs_va: u64,
    mut code: Vec<u64>,
    pointers: &[u64],
) -> Maxwell3dDrawSnapshot {
    code.push(enc_exit());
    let vs = build_shader_stream(MaxwellHeader::synthetic_vertex(&[], 0xF, &[]), &code);
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    bus.inner.write_bytes(vs_va, &vs);
    bus.inner.write_bytes(FS_VA, &fs);
    bus.inner.map_zero(CBUF_VA, 64);
    for (slot, pointer) in pointers.iter().enumerate() {
        bus.inner
            .write_bytes(CBUF_VA + slot as u64 * 8, &pointer.to_le_bytes());
    }

    let program = |va: u64| Maxwell3dShaderProgramSnapshot {
        enabled: true,
        offset: 0,
        gpu_va: GpuVAddr::new(va),
    };
    let mut cmd = sample_draw_snapshot(Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x20_0000),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(0x20_0000), ByteLen::new(64)).unwrap(),
    });
    cmd.rt0 = None;
    cmd.render_targets.clear();
    cmd.zeta = None;
    cmd.rasterize_enable = false;
    cmd.viewport.clip.width = 0;
    cmd.viewport.clip.height = 0;
    cmd.surface_clip.width = 0;
    cmd.surface_clip.height = 0;
    cmd.vertex_program = program(vs_va);
    cmd.fragment_program = program(FS_VA);
    cmd.const_buffers[0][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(CBUF_VA),
        size: 64,
    });
    cmd.vertex_streams = Vec::new();
    cmd.vertex_attribs = Vec::new();
    cmd.vertex_count = VERTICES;
    cmd
}

pub(super) fn sink(residency_mode: GpuResidencyMode) -> VkMaxwell3dSink {
    VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        residency_mode,
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    })
}

fn counter(bus: &ResidentTestBus, va: u64) -> u32 {
    u32::from_le_bytes(bus.inner.read_bytes(va, 4).try_into().unwrap())
}

pub(super) fn assert_clean(sink: VkMaxwell3dSink) {
    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
    assert_eq!(report.warning_count, 0, "{:?}", report.messages);
}

#[test]
fn what_draws_write_stays_on_the_gpu_until_somebody_reads_it() {
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut bus = ResidentTestBus::new(0xF_0000_0000);
        bus.inner.map_zero(COUNTERS_VA, 0x2000);
        bus.inner.write_bytes(COUNTERS_VA, &100u32.to_le_bytes());
        let cmd = counting_draw(&mut bus, &[COUNTERS_VA]);
        let mut sink = sink(mode);
        let mut nothing = cmd.clone();
        nothing.vertex_count = 0;
        sink.draw(&nothing, &mut bus).unwrap();
        assert_eq!(sink.land_handle().dirty_ssbo_count(), 0);
        for _ in 0..3 {
            sink.draw(&cmd, &mut bus).unwrap();
        }
        if mode == GpuResidencyMode::Resident {
            assert_eq!(counter(&bus, COUNTERS_VA), 100, "nobody read it yet");
            assert_eq!(sink.land_handle().dirty_ssbo_count(), 1);
            sink.flush_dirty_ssbos(&mut bus).unwrap();
            assert_eq!(sink.land_handle().dirty_ssbo_count(), 0);
            let waits = &sink.image.perf.vk_defer_reject_writable;
            assert_eq!(waits.load(Ordering::Relaxed), 0);
        }
        assert_eq!(counter(&bus, COUNTERS_VA), 100 + 3 * VERTICES, "{mode:?}");

        // What the CPU writes after that is what the next draw counts from.
        bus.cpu_write(COUNTERS_VA, &7u32.to_le_bytes());
        sink.draw(&cmd, &mut bus).unwrap();
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        assert_eq!(counter(&bus, COUNTERS_VA), 7 + VERTICES, "{mode:?}");
        assert_clean(sink);
    }
}

#[test]
fn a_large_pass_without_targets_needs_no_image() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(COUNTERS_VA, 0x2000);
    let small = counting_draw(&mut bus, &[COUNTERS_VA]);
    let mut large = small.clone();
    large.rasterize_enable = true;
    large.surface_clip.width = 16_384;
    large.surface_clip.height = 16_384;
    let mut sink = sink(GpuResidencyMode::Resident);
    for cmd in [&small, &large, &small, &large] {
        sink.draw(cmd, &mut bus).unwrap();
    }
    // An image for the place of a target would have been made anew for the larger pass, after
    // everything before it was drawn.
    let (reply, done) = std::sync::mpsc::sync_channel(1);
    let worker = sink.image.ensure_worker_flushed().unwrap();
    (worker.send(WorkerMsg::QueryResidentSurfaces { reply })).unwrap();
    done.recv().unwrap().unwrap();
    assert_eq!(sink.resident_batch_flushes(), 0);
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    assert_eq!(counter(&bus, COUNTERS_VA), 4 * VERTICES);
    assert_clean(sink);
}

#[test]
fn what_a_draw_writes_through_a_null_pointer_is_gone_and_nobody_waits_for_it() {
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut bus = ResidentTestBus::new(0xF_0000_0000);
        bus.inner.map_zero(COUNTERS_VA, 0x2000);
        // `1 + [null]` goes to the counters, after a draw that writes nine through that pointer.
        let writes = vec![enc_ldc_pointer(0, 0), enc_mov32i(2, 9), STG_R0_R2];
        let writes = draw_without_targets(&mut bus, VS_VA, writes, &[0, COUNTERS_VA]);
        let adds_what_it_reads = vec![
            enc_ldc_pointer(0, 0),
            LDG_R4_R0,
            enc_mov32i(2, 1),
            IADD_R2_R2_R4,
            STG_R0_R2,
            enc_ldc_pointer(0, 8),
            RED_ADD_R0_R2,
        ];
        let reads = draw_without_targets(
            &mut bus,
            VS_VA + 0x1000,
            adds_what_it_reads,
            &[0, COUNTERS_VA],
        );
        let reads = Maxwell3dDrawSnapshot {
            vertex_count: 1,
            topology: POINTS,
            ..reads
        };
        let mut sink = sink(mode);
        for cmd in [&writes, &reads, &writes, &reads, &reads] {
            sink.draw(cmd, &mut bus).unwrap();
        }
        if mode == GpuResidencyMode::Resident {
            let waits = &sink.image.perf.vk_defer_reject_writable;
            assert_eq!(waits.load(Ordering::Relaxed), 0);
        }
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        assert_eq!(counter(&bus, COUNTERS_VA), 3, "{mode:?}");
        assert_clean(sink);
    }
}

#[test]
fn buffers_that_overlap_share_what_a_draw_writes() {
    // The guest gives no sizes here, so each buffer reaches to the end of the mapped memory and the
    // first one holds the second. The last pointer names the same counter as the first.
    let second = COUNTERS_VA + 0x100;
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut bus = ResidentTestBus::new(0xF_0000_0000);
        bus.inner.map_zero(COUNTERS_VA, 0x2000);
        let cmd = counting_draw(&mut bus, &[COUNTERS_VA, second, COUNTERS_VA]);
        let mut sink = sink(mode);
        for _ in 0..2 {
            sink.draw(&cmd, &mut bus).unwrap();
        }
        if mode == GpuResidencyMode::Resident {
            assert_eq!(counter(&bus, second), 0, "nobody read it yet");
            let waits = &sink.image.perf.vk_defer_reject_writable;
            assert_eq!(waits.load(Ordering::Relaxed), 0);
        }
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        assert_eq!(counter(&bus, COUNTERS_VA), 4 * VERTICES, "{mode:?}");
        assert_eq!(counter(&bus, second), 2 * VERTICES, "{mode:?}");
        assert_clean(sink);
    }
}

#[test]
fn a_draw_waits_for_the_ones_that_still_read_what_it_writes() {
    // The validation layer reports an access that nothing orders. It does not look at atomic ones.
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(COUNTERS_VA, 0x2000);
    let writes = draw_without_targets(
        &mut bus,
        VS_VA,
        vec![enc_ldc_pointer(0, 0), enc_mov32i(2, 9), STG_R0_R2],
        &[COUNTERS_VA],
    );
    let reads = draw_without_targets(
        &mut bus,
        VS_VA + 0x1000,
        vec![enc_ldc_pointer(0, 0), LDG_R4_R0, enc_ast(4, 0x70, 0)],
        &[COUNTERS_VA],
    );
    let mut sink = sink(GpuResidencyMode::Resident);
    for cmd in [&reads, &writes, &reads, &reads, &writes] {
        sink.draw(cmd, &mut bus).unwrap();
    }
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    assert_eq!(counter(&bus, COUNTERS_VA), 9);
    assert_clean(sink);
}

/// A draw that counts at the start of a page and one that counts in the middle of it.
fn two_on_a_page(bus: &mut ResidentTestBus) -> (Maxwell3dDrawSnapshot, Maxwell3dDrawSnapshot) {
    bus.inner.map_zero(COUNTERS_VA, 0x2000);
    let first = counting_draw(bus, &[COUNTERS_VA]);
    let mut second = first.clone();
    second.const_buffers[0][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(CBUF_VA + 0x100),
        size: 64,
    });
    bus.inner.map_zero(CBUF_VA + 0x100, 64);
    let pointer = COUNTERS_VA + 0x800;
    bus.inner
        .write_bytes(CBUF_VA + 0x100, &pointer.to_le_bytes());
    (first, second)
}

#[test]
fn a_draw_after_a_landing_registers_what_it_writes_again() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    let (whole, late) = two_on_a_page(&mut bus);
    let second = COUNTERS_VA + 0x800;
    let phys = |bus: &ResidentTestBus, va: u64| {
        let mut phys = Vec::new();
        bus.resolve_gpu_physical_ranges(GpuVAddr::new(va), ByteLen::new(4), &mut phys)
            .unwrap();
        phys
    };
    let (at_start, at_second) = (phys(&bus, COUNTERS_VA), phys(&bus, second));

    let mut sink = sink(GpuResidencyMode::Resident);
    let handle = sink.land_handle();
    for round in 1..=2_u32 {
        // Only the bytes that a draw writes are the GPU's, not the rest of their page.
        sink.draw(&whole, &mut bus).unwrap();
        assert!(bus.owes_physical_range(at_start[0].0, 4), "round {round}");
        assert!(!bus.owes_physical_range(at_second[0].0, 4), "round {round}");
        assert!(handle.overlaps_dirty_ssbo_exact_phys_ranges(&at_start));
        assert!(!handle.overlaps_dirty_ssbo_exact_phys_ranges(&at_second));
        sink.draw(&late, &mut bus).unwrap();
        assert!(handle.overlaps_dirty_ssbo_exact_phys_ranges(&at_second));
        for at in [&at_start, &at_second] {
            assert!(bus.owes_physical_range(at[0].0, 4), "round {round}");
        }
        // Writes over bytes that are the GPU's already have nothing new to say.
        let marks = bus.mark_calls;
        for cmd in [&whole, &late] {
            sink.draw(cmd, &mut bus).unwrap();
        }
        assert_eq!(bus.mark_calls, marks, "round {round}");

        // Another thread takes the bytes, so the sink is not told.
        let landed = handle
            .readback_overlapping_dirty_ssbos_exact("test", &at_start)
            .unwrap();
        assert_eq!(landed.entries.len(), 1);
        landed
            .commit(|entry| {
                bus.producer_ranges.remove(&entry.producer_id);
                for (offset, bytes) in &entry.spans {
                    bus.inner
                        .write_bytes(entry.entry_base + *offset as u64, bytes);
                }
                Ok::<_, std::convert::Infallible>(())
            })
            .unwrap();
        assert_eq!(counter(&bus, COUNTERS_VA), 2 * round * VERTICES);
        assert_eq!(counter(&bus, second), 2 * round * VERTICES);
    }
    assert_clean(sink);
}

#[test]
fn what_came_back_before_a_write_does_not_count_as_that_write() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(COUNTERS_VA, 0x2000);
    let cmd = counting_draw(&mut bus, &[COUNTERS_VA]);
    let mut sink = sink(GpuResidencyMode::Resident);
    sink.draw(&cmd, &mut bus).unwrap();
    let entry = |sink: &VkMaxwell3dSink| {
        let (&base, entry) = sink.data.ssbo_content_cache.entries.iter().next().unwrap();
        (base, entry.content_id, entry.gpu_dirty)
    };
    let (entry_base, content_id, _) = entry(&sink);
    // Another thread brings the buffer back while the next draw is prepared.
    sink.data.dirty_ssbos.push_host_sync(entry_base, content_id);
    let start = COUNTERS_VA - entry_base;
    let written = [WrittenRange {
        entry_base,
        content_id,
        start,
        end: start + 4,
        write_bounded: true,
    }];
    let op_seq = sink.data.next_op_seq();
    sink.data
        .register_written_ssbos(&written, &mut Vec::new(), op_seq, &mut bus)
        .unwrap();
    sink.data.ssbo_content_cache.sync_landed_ssbos(&mut bus);
    assert_eq!(entry(&sink), (entry_base, content_id, true));
    // The write itself comes back. Its bytes are still in the buffer when the news of the one
    // before arrives.
    let taken = sink.data.dirty_ssbos.take_all();
    sink.data.dirty_ssbos.push_host_sync(entry_base, content_id);
    sink.data.ssbo_content_cache.sync_landed_ssbos(&mut bus);
    assert_eq!(entry(&sink), (entry_base, content_id, true));
    drop(taken);
    sink.data.dirty_ssbos.push_host_sync(entry_base, content_id);
    sink.data.ssbo_content_cache.sync_landed_ssbos(&mut bus);
    assert_eq!(entry(&sink), (entry_base, content_id, false));
    assert_clean(sink);
}

#[test]
fn a_released_value_is_not_known_once_a_shader_wrote_over_it() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(COUNTERS_VA, 0x2000);
    let cmd = counting_draw(&mut bus, &[COUNTERS_VA]);
    let mut sink = sink(GpuResidencyMode::Resident);
    sink.draw(&cmd, &mut bus).unwrap();
    let mut phys = Vec::new();
    bus.resolve_gpu_physical_ranges(GpuVAddr::new(COUNTERS_VA), ByteLen::new(8), &mut phys)
        .unwrap();
    let (&entry_base, entry) = sink.data.ssbo_content_cache.entries.iter().next().unwrap();
    let start = COUNTERS_VA - entry_base;
    let written = [WrittenRange {
        entry_base,
        content_id: entry.content_id,
        start,
        end: start + 4,
        write_bounded: true,
    }];
    let shader = 10;
    sink.data
        .register_written_ssbos(&written, &mut Vec::new(), shader, &mut bus)
        .unwrap();

    let handle = sink.land_handle();
    let told = |at: u64, release: u64| {
        let writes = super::super::SharedImageWrites::new();
        writes.insert_with_sig(release, 0, &[(at, 16)], 0);
        writes.note_known(release, at, 7, 0);
        handle.known_value(&writes, at, 0)
    };
    let at = phys[0].0;
    assert_eq!(told(at, shader - 1), None);
    assert_eq!(told(at, shader + 1), Some(7));
    assert_eq!(told(at + 0x100, shader - 1), Some(7));
    assert_clean(sink);
}

#[test]
fn a_buffer_whose_window_is_gone_stays_until_every_landing_has_read_it() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(COUNTERS_VA, 0x2000);
    let cmd = counting_draw(&mut bus, &[COUNTERS_VA]);
    let mut sink = sink(GpuResidencyMode::Resident);
    sink.draw(&cmd, &mut bus).unwrap();
    let mut phys = Vec::new();
    bus.resolve_gpu_physical_ranges(GpuVAddr::new(COUNTERS_VA), ByteLen::new(4), &mut phys)
        .unwrap();
    let (&base, window) = (sink.data.ssbo_content_cache.entries.iter().next()).unwrap();
    let content_id = window.content_id;
    sink.data.ssbo_content_cache.set_aside(base);
    let held = |sink: &VkMaxwell3dSink| {
        let cache = &sink.data.ssbo_content_cache;
        (cache.owing.len(), cache.retired.clone())
    };
    assert_eq!(held(&sink), (1, vec![]));

    let landed = (sink.land_handle())
        .readback_overlapping_dirty_ssbos_exact("test", &phys)
        .unwrap();
    // News of a landing before this one, whose bytes are not in memory yet.
    sink.data.dirty_ssbos.push_host_sync(base, content_id);
    sink.data.ssbo_content_cache.sync_landed_ssbos(&mut bus);
    assert_eq!(held(&sink), (1, vec![]));

    landed
        .commit(|entry| {
            bus.producer_ranges.remove(&entry.producer_id);
            for (offset, bytes) in &entry.spans {
                bus.inner
                    .write_bytes(entry.entry_base + *offset as u64, bytes);
            }
            Ok::<_, std::convert::Infallible>(())
        })
        .unwrap();
    assert_eq!(counter(&bus, COUNTERS_VA), VERTICES);
    sink.data.ssbo_content_cache.sync_landed_ssbos(&mut bus);
    assert_eq!(held(&sink), (0, vec![content_id]));

    // The same for all of them at once.
    sink.draw(&cmd, &mut bus).unwrap();
    let (&base, window) = (sink.data.ssbo_content_cache.entries.iter().next()).unwrap();
    let content_id = window.content_id;
    sink.data.ssbo_content_cache.set_aside(base);
    assert_eq!(held(&sink), (1, vec![]));
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    assert_eq!(held(&sink), (0, vec![content_id]));
    assert_eq!(counter(&bus, COUNTERS_VA), 2 * VERTICES);
    assert_clean(sink);
}

#[test]
fn a_window_that_no_write_was_registered_for_owes_nothing() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(COUNTERS_VA, 0x2000);
    let cmd = counting_draw(&mut bus, &[COUNTERS_VA]);
    let mut sink = sink(GpuResidencyMode::Resident);
    sink.draw(&cmd, &mut bus).unwrap();
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    let (&entry_base, window) = (sink.data.ssbo_content_cache.entries.iter().next()).unwrap();
    let content_id = window.content_id;
    assert!(!window.gpu_dirty);
    let len = (sink.data.ssbo_content_cache)
        .window_len(entry_base, content_id)
        .unwrap();

    let start = COUNTERS_VA - entry_base;
    let mut register = |start: u64, bus: &mut ResidentTestBus| {
        let written = [WrittenRange {
            entry_base,
            content_id,
            start,
            end: start + 4,
            write_bounded: true,
        }];
        let op_seq = sink.data.next_op_seq();
        sink.data
            .register_written_ssbos(&written, &mut Vec::new(), op_seq, bus)
            .unwrap();
        sink.data.ssbo_content_cache.entries[&entry_base].gpu_dirty
    };
    assert!(!register(len, &mut bus), "past the end of the window");
    let memory = std::mem::take(&mut bus.inner.mem);
    bus.mapping_gen += 1;
    bus.moved_mappings += 1;
    assert!(!register(start, &mut bus), "not mapped any more");
    bus.inner.mem = memory;
    bus.mapping_gen += 1;
    bus.moved_mappings += 1;
    assert!(register(start, &mut bus));
    assert_clean(sink);
}

#[test]
fn an_early_copy_never_stands_for_the_writes_of_a_later_submission() {
    let policies = PolicySet::resolve(&[], Some("readback_eager=history"));
    assert!(policies.problems.is_empty(), "{:?}", policies.problems);
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    let (cmd, beside) = two_on_a_page(&mut bus);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        residency_mode: GpuResidencyMode::Resident,
        policies: policies.effective,
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.data
        .dirty_ssbos
        .record_read_history(COUNTERS_VA / PIECE_BYTES);
    // The number of the last write, as the index and as memory have it.
    let number = |sink: &VkMaxwell3dSink, bus: &ResidentTestBus| {
        let window = sink
            .data
            .ssbo_content_cache
            .entries
            .values()
            .next()
            .unwrap();
        let id = window.content_id;
        let records = sink.data.dirty_ssbos.records();
        let last = records.get(id).unwrap().write_seq;
        (id, last, bus.producer_ranges[&ssbo_producer_id(id)].1)
    };
    let all = [(0, u64::MAX)];
    sink.draw(&cmd, &mut bus).unwrap();
    let (id, first, marked) = number(&sink, &bus);
    assert_eq!(first, marked);
    // The copy may be made between two writes of one submission, so that they need two numbers.
    // Memory asks for the last write only when it has to know of bytes, or while a copy lands.
    sink.draw(&cmd, &mut bus).unwrap();
    let (_, second, marked) = number(&sink, &bus);
    assert!(second > first);
    assert_eq!(marked, first);
    let copy_of = |sink: &VkMaxwell3dSink, number| {
        (sink.data.dirty_ssbos).begin_early_land(id, number, &all, &[])
    };
    assert_eq!(copy_of(&sink, first), None);
    sink.draw(&beside, &mut bus).unwrap();
    let (_, last, marked) = number(&sink, &bus);
    assert!(last > second);
    assert_eq!(marked, last, "bytes that memory did not know of");
    assert!(
        sink.data
            .eager_ssbo_written_in_submit
            .load(Ordering::Acquire)
    );
    sink.flush_pending_async_msgs().unwrap();
    assert!(
        !sink
            .data
            .eager_ssbo_written_in_submit
            .load(Ordering::Acquire)
    );

    copy_of(&sink, last).unwrap();
    sink.draw(&cmd, &mut bus).unwrap();
    let (_, during, marked) = number(&sink, &bus);
    assert!(during > last);
    assert_eq!(marked, during);
    sink.data
        .dirty_ssbos
        .finish_early_land(id, last, &all, true);
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    assert_eq!(counter(&bus, COUNTERS_VA), 3 * VERTICES);
    assert_eq!(counter(&bus, COUNTERS_VA + 0x800), VERTICES);
    assert_clean(sink);
}

fn sink_that_copies_early(copies: bool) -> VkMaxwell3dSink {
    let mode = if copies { "history" } else { "off" };
    let policies = PolicySet::resolve(&[], Some(&format!("readback_eager={mode}")));
    assert!(policies.problems.is_empty(), "{:?}", policies.problems);
    VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        residency_mode: GpuResidencyMode::Resident,
        policies: policies.effective,
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    })
}

#[test]
fn a_write_on_pages_that_land_meanwhile_registers_them_again() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    let (cmd, _) = two_on_a_page(&mut bus);
    let mut sink = sink_that_copies_early(true);
    sink.draw(&cmd, &mut bus).unwrap();
    let window = sink
        .data
        .ssbo_content_cache
        .entries
        .values()
        .next()
        .unwrap();
    let id = window.content_id;
    let last = sink.data.dirty_ssbos.records().get(id).unwrap().write_seq;
    let all = [(0, u64::MAX)];
    // The copy lands without the sink taking notice, like one that ends between two of its looks.
    (sink.data.dirty_ssbos)
        .begin_early_land(id, last, &all, &[])
        .unwrap();
    bus.inner.write_bytes(COUNTERS_VA, &VERTICES.to_le_bytes());
    sink.data
        .dirty_ssbos
        .finish_early_land(id, last, &all, true);
    bus.producer_ranges.clear();
    sink.data.local_dirty_ssbo_gen = sink.data.dirty_ssbos.non_report_inval_gen();
    assert!(!sink.data.local_dirty_ssbo_spans.is_empty());
    sink.draw(&cmd, &mut bus).unwrap();
    assert!(sink.data.dirty_ssbos.records().get(id).is_some());
    assert_ne!(bus.producer_ranges[&ssbo_producer_id(id)].0, []);
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    assert_eq!(counter(&bus, COUNTERS_VA), 2 * VERTICES);
    assert_clean(sink);
}

/// What the worker brought to memory by itself, as physical address and bytes.
type Brought = Arc<Mutex<Vec<(u64, Vec<u8>)>>>;

fn note_early_landings(sink: &VkMaxwell3dSink) -> Brought {
    let brought = Brought::default();
    let seen = Arc::clone(&brought);
    sink.land_handle().attach_early_ssbo_lander(Arc::new(
        move |_, segments: &[(u64, u64, u64)], runs: &[(usize, Vec<u8>)], _| {
            for (at, bytes) in runs {
                let at = *at as u64;
                let (offset, place, _) = (segments.iter())
                    .find(|(offset, _, len)| (*offset..offset + len).contains(&at))
                    .unwrap();
                (seen.lock().unwrap()).push((place + at - offset, bytes.clone()));
            }
            Ok(true)
        },
    ));
    brought
}

#[test]
fn whoever_waits_for_a_buffer_finds_it_in_memory_unless_it_was_written_again() {
    for copies in [true, false] {
        let mut bus = ResidentTestBus::new(0xF_0000_0000);
        let (cmd, _) = two_on_a_page(&mut bus);
        let mut sink = sink_that_copies_early(copies);
        let brought = note_early_landings(&sink);
        let handle = sink.land_handle();
        let mut page = Vec::new();
        bus.resolve_gpu_physical_ranges(GpuVAddr::new(COUNTERS_VA), ByteLen::new(4), &mut page)
            .unwrap();
        let there = |brought: &Brought| {
            let brought = brought.lock().unwrap();
            let last = brought.iter().rev().find(|(at, _)| *at == page[0].0);
            last.map(|(_, bytes)| u32::from_le_bytes(bytes[..4].try_into().unwrap()))
        };
        // Nobody read it before, so no copy of it is on the way.
        sink.draw(&cmd, &mut bus).unwrap();
        sink.flush_pending_async_msgs().unwrap();
        handle.wait_for_dirty_ssbos(&[(page[0].0 + 0x1_0000, 4)]);
        assert_eq!(handle.dirty_ssbo_count(), 1, "another page");
        handle.wait_for_dirty_ssbos(&page);
        // Without early copies the worker does not hear of every write, so it brings nothing.
        assert_eq!(handle.dirty_ssbo_count(), u64::from(!copies));
        assert_eq!(there(&brought), copies.then_some(VERTICES));
        if copies {
            bus.inner.write_bytes(COUNTERS_VA, &VERTICES.to_le_bytes());
        }

        // The worker does not know of the last write yet.
        sink.draw(&cmd, &mut bus).unwrap();
        sink.flush_pending_async_msgs().unwrap();
        sink.draw(&cmd, &mut bus).unwrap();
        handle.wait_for_dirty_ssbos(&page);
        assert_eq!(handle.dirty_ssbo_count(), 1);
        // What the draw before it wrote may have come while nothing newer was known.
        let came = there(&brought);
        assert_eq!(came.is_some(), copies);
        assert!(came.is_none_or(|count| [VERTICES, 2 * VERTICES].contains(&count)));
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        assert_eq!(counter(&bus, COUNTERS_VA), 3 * VERTICES);
        assert_clean(sink);
    }
}

#[test]
fn a_write_without_usual_readers_tells_its_number_and_asks_for_no_copy() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    let (cmd, _) = two_on_a_page(&mut bus);
    let mut sink = sink_that_copies_early(true);
    sink.draw(&cmd, &mut bus).unwrap();
    assert!(
        !sink
            .data
            .eager_ssbo_written_in_submit
            .load(Ordering::Acquire)
    );
    let (&entry_base, window) = (sink.data.ssbo_content_cache.entries.iter().next()).unwrap();
    let start = COUNTERS_VA - entry_base;
    let written = [WrittenRange {
        entry_base,
        content_id: window.content_id,
        start,
        end: start + 4,
        write_bounded: true,
    }];
    let mut copies = Vec::new();
    let op_seq = sink.data.next_op_seq();
    sink.data
        .register_written_ssbos(&written, &mut copies, op_seq, &mut bus)
        .unwrap();
    let last = (sink.data.dirty_ssbos.records())
        .get(written[0].content_id)
        .unwrap()
        .write_seq;
    assert_eq!(copies.len(), 1);
    assert_eq!((copies[0].write_seq, copies[0].has_bytes()), (last, false));
    assert_clean(sink);
}

#[test]
fn a_write_while_an_early_copy_lands_gives_each_byte_its_number_once() {
    const PAGE: u64 = 0x1000;
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    let (cmd, beside) = two_on_a_page(&mut bus);
    let mut sink = sink_that_copies_early(true);
    sink.draw(&cmd, &mut bus).unwrap();
    let (&entry_base, window) = (sink.data.ssbo_content_cache.entries.iter().next()).unwrap();
    let id = window.content_id;
    let start = COUNTERS_VA - entry_base;
    let mut at = Vec::new();
    bus.resolve_gpu_physical_ranges(GpuVAddr::new(COUNTERS_VA), ByteLen::new(2 * PAGE), &mut at)
        .unwrap();
    let place = |offset: u64| {
        let mut before = 0;
        for &(phys, len) in &at {
            if offset < before + len {
                return phys + offset - before;
            }
            before += len;
        }
        panic!("{offset:#x} is not mapped");
    };
    let number = |bus: &ResidentTestBus| bus.producer_ranges[&ssbo_producer_id(id)].1;
    let marked = |bus: &ResidentTestBus, offset: u64| {
        let place = place(offset);
        (bus.marked_at[&number(bus)].iter()).any(|&(at, end)| at <= place && place < end)
    };
    let all = [(0, u64::MAX)];

    // Bytes on a page that is registered.
    sink.flush_pending_async_msgs().unwrap();
    let first = number(&bus);
    sink.data
        .dirty_ssbos
        .begin_early_land(id, first, &all, &[])
        .unwrap();
    sink.draw(&beside, &mut bus).unwrap();
    let second = number(&bus);
    assert!(second > first);
    assert!(marked(&bus, 0) && marked(&bus, 0x800) && !marked(&bus, 0x400));
    sink.data
        .dirty_ssbos
        .finish_early_land(id, first, &all, true);
    assert_eq!(
        sink.data.dirty_ssbos.begin_early_land(id, first, &all, &[]),
        None
    );

    // And on a page that is not.
    sink.flush_pending_async_msgs().unwrap();
    sink.data
        .dirty_ssbos
        .begin_early_land(id, second, &all, &[])
        .unwrap();
    let written = [WrittenRange {
        entry_base,
        content_id: id,
        start: start + 0x800,
        end: start + PAGE + 4,
        write_bounded: true,
    }];
    let op_seq = sink.data.next_op_seq();
    sink.data
        .register_written_ssbos(&written, &mut Vec::new(), op_seq, &mut bus)
        .unwrap();
    assert!(number(&bus) > second);
    assert!(marked(&bus, 0) && marked(&bus, 0x800) && marked(&bus, PAGE));
    sink.data
        .dirty_ssbos
        .finish_early_land(id, second, &all, true);
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    assert_eq!(counter(&bus, COUNTERS_VA), VERTICES);
    assert_eq!(counter(&bus, COUNTERS_VA + 0x800), VERTICES);
    assert_clean(sink);
}

#[test]
fn a_write_that_nobody_copies_early_still_ends_the_copies_of_those_before() {
    for copies in [true, false] {
        let mut bus = ResidentTestBus::new(0xF_0000_0000);
        let (cmd, _) = two_on_a_page(&mut bus);
        let mut sink = sink_that_copies_early(copies);
        // Nobody read these bytes, or not for long.
        sink.draw(&cmd, &mut bus).unwrap();
        let (&id, &(_, first)) = bus.producer_ranges.iter().next().unwrap();
        let id = id & 0xFFFF_FFFF;
        sink.flush_pending_async_msgs().unwrap();
        sink.draw(&cmd, &mut bus).unwrap();
        let copy = sink
            .data
            .dirty_ssbos
            .begin_early_land(id, first, &[(0, u64::MAX)], &[]);
        assert_eq!(
            copy.is_none(),
            copies,
            "without early copies it costs nothing"
        );
        assert_clean(sink);
    }
}

#[test]
fn what_others_change_in_the_index_is_not_taken_for_a_change_from_here() {
    let mut sink = sink_that_copies_early(false);
    let mut follow = |known: u64, gens: (u64, u64)| {
        sink.data.local_dirty_ssbo_gen = known;
        sink.data.local_dirty_ssbo_spans.insert(
            7,
            super::super::data_stage::LocalDirtySsboState {
                held: (vec![(0, 4)], vec![(0, 4)]),
                last_op_seq: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1)),
                published_meta_rev: 1,
            },
        );
        sink.data.follow_dirty_ssbo_gen(gens);
        assert_eq!(sink.data.local_dirty_ssbo_gen, gens.1);
        sink.data.local_dirty_ssbo_spans.remove(&7).is_some()
    };
    assert!(follow(5, (5, 5)));
    assert!(follow(5, (5, 6)));
    assert!(!follow(5, (6, 6)), "somebody else, and nothing from here");
    assert!(!follow(5, (6, 7)));
}

/// Brings the piece of a buffer at `va` to memory, as a read of 4 bytes there does.
fn read_piece(sink: &VkMaxwell3dSink, bus: &mut ResidentTestBus, va: u64) {
    let mut near = Vec::new();
    bus.resolve_gpu_physical_ranges(GpuVAddr::new(va), ByteLen::new(4), &mut near)
        .unwrap();
    let landed = sink
        .land_handle()
        .readback_overlapping_dirty_ssbos_exact("test", &near)
        .unwrap();
    landed
        .commit(|entry| {
            let gone: Vec<_> = (entry.phys_segments.iter())
                .map(|&(_, address, len)| (address, address + len))
                .collect();
            let owed = &mut bus.producer_ranges.get_mut(&entry.producer_id).unwrap().0;
            let before: Vec<_> = owed.iter().map(|&(at, len)| (at, at + len)).collect();
            let left = crate::spans::without(&before, &gone);
            *owed = left.iter().map(|&(at, end)| (at, end - at)).collect();
            for (offset, bytes) in &entry.spans {
                bus.inner
                    .write_bytes(entry.entry_base + *offset as u64, bytes);
            }
            Ok::<_, std::convert::Infallible>(())
        })
        .unwrap();
}

#[test]
fn reading_one_piece_of_a_buffer_leaves_the_others_on_the_gpu() {
    let policies = PolicySet::resolve(&[], Some("readback_eager=history"));
    let far = COUNTERS_VA + 2 * PIECE_BYTES;
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(COUNTERS_VA, 0x4_0000);
    let cmd = counting_draw(&mut bus, &[COUNTERS_VA, far]);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        residency_mode: GpuResidencyMode::Resident,
        policies: policies.effective,
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let handle = sink.land_handle();
    sink.draw(&cmd, &mut bus).unwrap();
    assert_eq!(handle.dirty_ssbo_count(), 1, "one buffer has both");

    read_piece(&sink, &mut bus, COUNTERS_VA);
    assert_eq!(counter(&bus, COUNTERS_VA), VERTICES);
    assert_eq!(counter(&bus, far), 0, "nobody read it yet");
    assert_eq!(handle.dirty_ssbo_count(), 1);
    let read = |va: u64| sink.data.dirty_ssbos.is_in_read_history(va / PIECE_BYTES);
    assert_eq!([read(COUNTERS_VA), read(far)], [true, false]);

    // What the CPU writes to the piece that came back is what the next draw counts from.
    bus.cpu_write(COUNTERS_VA, &7u32.to_le_bytes());
    sink.draw(&cmd, &mut bus).unwrap();

    // Only the piece that was read comes back early.
    let (&entry_base, entry) = sink.data.ssbo_content_cache.entries.iter().next().unwrap();
    let start = COUNTERS_VA - entry_base;
    let written = [WrittenRange {
        entry_base,
        content_id: entry.content_id,
        start,
        end: start + 0x4_0000,
        write_bounded: true,
    }];
    let mut copies = Vec::new();
    let op_seq = sink.data.next_op_seq();
    sink.data
        .register_written_ssbos(&written, &mut copies, op_seq, &mut bus)
        .unwrap();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].part.spans, [(start, start + PIECE_BYTES)]);

    sink.flush_dirty_ssbos(&mut bus).unwrap();
    assert_eq!(counter(&bus, COUNTERS_VA), 7 + VERTICES);
    assert_eq!(counter(&bus, far), 2 * VERTICES);
    assert_clean(sink);
}

#[test]
fn what_is_read_just_in_case_does_not_come_back_early() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(COUNTERS_VA, 0x1000);
    let cmd = counting_draw(&mut bus, &[COUNTERS_VA]);
    let mut sink = sink_that_copies_early(true);
    let is_usually_read = |sink: &VkMaxwell3dSink| {
        let index = &sink.data.dirty_ssbos;
        index.is_in_read_history(COUNTERS_VA / PIECE_BYTES)
    };
    sink.draw(&cmd, &mut bus).unwrap();
    {
        let _outer = SpeculativeRead::enter();
        drop(SpeculativeRead::enter());
        read_piece(&sink, &mut bus, COUNTERS_VA);
    }
    assert_eq!(counter(&bus, COUNTERS_VA), VERTICES);
    assert!(!is_usually_read(&sink));

    sink.draw(&cmd, &mut bus).unwrap();
    read_piece(&sink, &mut bus, COUNTERS_VA);
    assert_eq!(counter(&bus, COUNTERS_VA), 2 * VERTICES);
    assert!(is_usually_read(&sink));
    assert_clean(sink);
}

#[test]
fn pieces_that_are_read_are_found_from_either_side() {
    let mut sink = sink(GpuResidencyMode::Resident);
    let entry_base = 7 * PIECE_BYTES + 0x4000;
    let mut found = |start, end, others: u64| {
        sink.data.local_read_pieces = vec![6, 7, 9, 10, 12];
        sink.data
            .local_read_pieces
            .extend((0..others).map(|i| 1_000 + i));
        sink.data.usually_read(&WrittenRange {
            entry_base,
            content_id: 1,
            start,
            end,
            write_bounded: true,
        })
    };
    for others in [0, 100] {
        let piece = |piece: u64| piece * PIECE_BYTES - entry_base;
        let all = found(0, piece(13), others);
        assert_eq!(
            all,
            [(0, piece(8)), (piece(9), piece(11)), (piece(12), piece(13))]
        );
        let last_is_not_in = found(piece(8), piece(12), others);
        assert_eq!(last_is_not_in, [(piece(9), piece(11))]);
        assert_eq!(found(piece(8), piece(9), others), []);
    }
    assert_clean(sink);
}

#[test]
fn an_early_copy_is_asked_for_once_with_all_of_its_pieces() {
    let mut copies = Vec::new();
    let ask = |copies: &mut Vec<EarlyCopy>, id, write_seq, span| {
        let spans = vec![span];
        EarlyPart { copies, spans }.ask(id, write_seq);
    };
    ask(&mut copies, 1, 5, (0, 16));
    ask(&mut copies, 2, 6, (0, 16));
    ask(&mut copies, 1, 4, (32, 48));
    assert_eq!(copies.len(), 2);
    assert_eq!(copies[0].part.spans, [(0, 16), (32, 48)]);
    assert_eq!(copies[0].write_seq, 5);
}

/// Buffers at the start and one MiB later, the first one written, as the draw ends up with them.
fn fetch_two(cache: &mut SsboContentCache, bus: &mut GrowingBus) -> FetchedDrawSsbos {
    let cbuf: Vec<u8> = [VA, VA + MIB]
        .iter()
        .flat_map(|p| p.to_le_bytes())
        .collect();
    let acc = StageSsboAcc {
        keep_writes_on_gpu: true,
        ..StageSsboAcc::default()
    };
    fetch_all_draw_ssbos_recorded_into(
        ShaderStage::Vertex,
        &[binding(0, true), binding(1, false)],
        &[],
        None,
        &[(ShaderStage::Vertex, 0, cbuf)],
        None,
        16,
        bus,
        &mut 0,
        &mut 0,
        None,
        Some(cache),
        None,
        None,
        acc,
        Vec::new(),
    )
    .unwrap()
}

#[test]
fn what_each_invocation_writes_of_its_own_counts_as_the_whole_buffer() {
    let reach_of = |write_extent| {
        let mut buffer = binding(0, true);
        buffer.write_extent = write_extent;
        let mut bus = GrowingBus {
            mapped: MIB,
            grows_to: Vec::new(),
            generation: 1,
        };
        let mut acc = StageSsboAcc::default();
        fetch_stage_ssbos_with_root_tables(
            ShaderStage::Mesh,
            &[buffer],
            &[(ShaderStage::Mesh, 0, VA.to_le_bytes().to_vec())],
            None,
            16,
            &mut bus,
            &mut acc,
            None,
            None,
            None,
        )
        .unwrap();
        acc.dirty_spans[0].1 - acc.dirty_spans[0].0
    };
    let same = SsboWriteExtent {
        bounded: true,
        const_end: 64,
        ..SsboWriteExtent::default()
    };
    assert_eq!(reach_of(same), 64);
    let each_vertex = SsboWriteExtent {
        local_stride: [16, 0, 0],
        ..same
    };
    let each_group = SsboWriteExtent {
        group_stride: [0, 0, 256],
        ..same
    };
    for different in [each_vertex, each_group, SsboWriteExtent::default()] {
        assert_eq!(reach_of(different), MIB);
    }
}

#[test]
fn a_draw_writes_no_buffer_that_was_replaced_while_it_was_prepared() {
    let mut cache = SsboContentCache::default();
    let mut bus = GrowingBus {
        mapped: 2 * MIB,
        grows_to: vec![3 * MIB],
        generation: 1,
    };
    let found = fetch_two(&mut cache, &mut bus);
    assert_eq!(found.written.len(), 1);
    assert_eq!(found.writebacks, []);
    let named: Vec<u64> = found.slices.iter().map(|(_, _, b)| b.content_id).collect();
    assert_eq!(named, [cache.next_content_id; 2]);
}

#[test]
fn a_draw_whose_memory_never_stops_changing_brings_its_writes_back() {
    let mut cache = SsboContentCache::default();
    let mut bus = GrowingBus {
        mapped: 2 * MIB,
        grows_to: (3..99).rev().map(|mib| mib * MIB).collect(),
        generation: 1,
    };
    let found = fetch_two(&mut cache, &mut bus);
    assert_eq!(found.written, []);
    assert_eq!(found.writebacks.len(), 1);
}

fn range(va: u64, len: u64) -> GpuVAddrRange {
    GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(len)).unwrap()
}

/// Two buffers of one cached window that starts at 0x1000: one that is only read, and one that is
/// written from its byte 0x40 on.
fn two_of_one_window(contents: [u64; 2]) -> FetchedDrawSsbos {
    let slice = |binding, offset, len, content| {
        (
            ShaderStage::Fragment,
            binding,
            SsboBytes::resident_only(offset, len, content),
        )
    };
    let acc = StageSsboAcc {
        slices: vec![
            slice(40, 0x100, 0x1000, contents[0]),
            slice(41, 0x300, 0x1000, contents[1]),
        ],
        ranges: vec![
            (range(0x1100, 0x1000), false),
            (range(0x1300, 0x1000), true),
        ],
        min_ends: vec![0x1180, 0x1380],
        dirty_spans: vec![(0, 0), (0x1340, 0x2300)],
        keep_writes_on_gpu: true,
        ..StageSsboAcc::default()
    };
    let mut bus = SparseBus::default();
    bus.map_zero(0x1000, 0x2000);
    coalesce_overlapping_va_ssbos(acc, &mut bus, None).unwrap()
}

#[test]
fn a_surface_behind_the_buffers_of_a_window_cuts_all_of_them_at_one_address() {
    let mut ssbos = two_of_one_window([5, 5]);
    assert_eq!(ssbos.shared_groups, []);
    assert_eq!(ssbos.ranges, [(range(0x1100, 0x1200), true)]);
    assert_eq!(
        ssbos.range_owners,
        [SsboRangeOwner::Slices { first: 0, count: 2 }]
    );
    assert_eq!(
        ssbos.written,
        [WrittenSlice {
            slice: 1,
            entry_base: 0x1000,
            offset: 0x40,
            len: 0xFC0,
        }]
    );
    let lens = |ssbos: &FetchedDrawSsbos| -> Vec<usize> {
        ssbos.slices.iter().map(|(_, _, b)| b.len()).collect()
    };
    // Before the bytes that the second one needs nothing can be cut.
    trim_greedy_draw_ssbos_against_non_ssbos(&mut ssbos, &[range(0x1200, 0x100)]);
    assert_eq!(lens(&ssbos), [0x1000, 0x1000]);
    trim_greedy_draw_ssbos_against_non_ssbos(&mut ssbos, &[range(0x1800, 0x100)]);
    assert_eq!(lens(&ssbos), [0x700, 0x500]);
    let mut written = Vec::new();
    ssbos.written_ranges_into(&mut written);
    assert_eq!(
        written,
        [WrittenRange {
            entry_base: 0x1000,
            content_id: 5,
            start: 0x340,
            end: 0x800,
            write_bounded: true,
        }]
    );
}

#[test]
fn buffers_of_two_windows_that_overlap_are_joined_in_memory() {
    let ssbos = two_of_one_window([5, 6]);
    assert_eq!(ssbos.written, []);
    assert_eq!(ssbos.slices, []);
    assert_eq!(ssbos.shared_groups.len(), 1);
}

#[test]
fn written_ranges_of_one_window_join_where_they_touch() {
    let mut ranges = Vec::new();
    let written = |content_id, start, end| WrittenRange {
        entry_base: 0x1000,
        content_id,
        start,
        end,
        write_bounded: true,
    };
    add_written_range(&mut ranges, 0x1000, 5, 0x100, 0x100);
    add_written_range(&mut ranges, 0x1000, 5, 0x80, 0);
    assert_eq!(ranges, [written(5, 0x100, 0x200)]);
    add_written_range(&mut ranges, 0x1000, 5, 0x200, 0x10);
    add_written_range(&mut ranges, 0x1000, 5, 0xF0, 0x20);
    assert_eq!(ranges, [written(5, 0xF0, 0x210)]);
    // Neither a gap nor another buffer is bridged, and a write has at least one word.
    add_written_range(&mut ranges, 0x1000, 5, 0x300, 1);
    add_written_range(&mut ranges, 0x1000, 6, 0x210, 0x10);
    assert_eq!(
        ranges,
        [
            written(5, 0xF0, 0x210),
            written(5, 0x300, 0x304),
            written(6, 0x210, 0x220)
        ]
    );
}

#[test]
fn repeated_registered_write_advances_last_op_seq_and_publishes_meta_rev_changes() {
    use super::super::written_ssbos::WrittenRange;

    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    let (cmd, _) = two_on_a_page(&mut bus);
    let mut sink = sink_that_copies_early(false);
    // First draw populates SsboContentCache and registers the dirty SSBO record.
    sink.draw(&cmd, &mut bus).unwrap();
    let (&entry_base, window) = sink.data.ssbo_content_cache.entries.iter().next().unwrap();
    let content_id = window.content_id;
    let first_op = sink
        .data
        .dirty_ssbos
        .records()
        .get(content_id)
        .unwrap()
        .first_op_seq;
    assert!(first_op > 0);
    assert_eq!(
        sink.data
            .dirty_ssbos
            .records()
            .get(content_id)
            .unwrap()
            .last_op_seq(),
        first_op
    );

    // Repeated write on the already-registered span takes the lock-free fast path and advances
    // `last_op_seq` atomically without changing `first_op_seq`.
    let wr = WrittenRange {
        entry_base,
        content_id,
        start: 0,
        end: 4,
        write_bounded: true,
    };
    let next_op = first_op.saturating_add(15);
    let mut early = Vec::new();
    sink.data
        .register_written_ssbos(&[wr], &mut early, next_op, &mut bus)
        .expect("second register");
    assert_eq!(
        sink.data
            .dirty_ssbos
            .records()
            .get(content_id)
            .unwrap()
            .last_op_seq(),
        next_op
    );
    assert_eq!(
        sink.data
            .dirty_ssbos
            .records()
            .get(content_id)
            .unwrap()
            .first_op_seq,
        first_op
    );
    assert!(
        sink.data
            .dirty_ssbos
            .records()
            .get(content_id)
            .unwrap()
            .written_meta
            .is_some()
    );
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    assert_clean(sink);
}
