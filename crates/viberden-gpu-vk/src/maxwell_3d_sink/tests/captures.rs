//! Vertices that draws capture (transform feedback) and later draws read.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use viberden_gpu_core::GpuVAddrRange;
use viberden_gpu_core::maxwell::{
    GpuMemoryBus as _, Maxwell3dConstBufferBinding, Maxwell3dDrawSink as _, Maxwell3dDrawSnapshot,
    Maxwell3dTransformFeedback, Maxwell3dTransformFeedbackBuffer,
    Maxwell3dTransformFeedbackControl, Maxwell3dVertexAttrib, Maxwell3dVertexStream,
    pipeline_queue::BackStageProgress,
};
use viberden_policy::GpuResidencyMode;
use viberden_shader::MaxwellHeader;
use viberden_types::{ByteLen, GpuVAddr};

use super::super::VkMaxwell3dSink;
use super::super::captures::CaptureTarget;
use super::super::undo_journal::UndoJournal;
use super::written_ssbos::{assert_clean, draw_without_targets, sink};
use super::{
    PRED_PT, ResidentTestBus, build_shader_stream, enc_ald, enc_ast, enc_exit, enc_ldc_b32,
    enc_mov32i,
};
use crate::kepler_compute_sink::{VkKeplerComputeSink, VkKeplerComputeSinkConfig};

const CAPTURES: u64 = 0x10_0000;
const COPIES: u64 = 0x10_1000;
const CONSTANTS: u64 = 0x14_0000;
/// The captured vertices start here, past the start of their page.
const CAPTURED: u64 = 0x20_0040;
const RESULT: u64 = 0x30_0000;
const VERTICES: u32 = 5;
/// Every float from here on differs from the one before it by one bit.
const TWO: u32 = 0x4000_0000;

/// Captures `(two + number of the vertex, constant)` for each vertex at `address`, by a program at
/// `program` that does what `first` says before.
fn capture_at(
    bus: &mut ResidentTestBus,
    program: u64,
    first: &[u64],
    address: u64,
) -> Maxwell3dDrawSnapshot {
    const IADD_R2_R2_R4: u64 = 0x5C10_0000_0047_0202;
    let vertex = [
        enc_ald(4, 0x2FC, 0),
        enc_mov32i(2, TWO),
        IADD_R2_R2_R4,
        enc_ast(2, 0x80, 0),
        enc_ldc_b32(3, 0, 0),
        enc_ast(3, 0x84, 0),
        enc_exit(),
    ];
    let mut cmd = draw_without_targets(bus, program, Vec::new(), &[]);
    let header = MaxwellHeader::synthetic_vertex(&[], 0xF, &[(0, 0x3)]);
    let code = build_shader_stream(header, &[first, &vertex].concat());
    bus.inner.write_bytes(program, &code);
    let mut feedback = Maxwell3dTransformFeedback::default();
    feedback.buffers[1] = Maxwell3dTransformFeedbackBuffer {
        enable: true,
        address: GpuVAddr::new(address - 0x18),
        size: 0x1000,
        start_offset: 0x18,
    };
    feedback.controls[1] = Maxwell3dTransformFeedbackControl {
        stream: 0,
        varying_count: 2,
        stride: 8,
    };
    feedback.layout[1][0] = u32::from_le_bytes([32, 33, 0, 0]);
    cmd.transform_feedback = Some(Box::new(feedback));
    points(cmd)
}

fn capture(bus: &mut ResidentTestBus) -> Maxwell3dDrawSnapshot {
    capture_at(bus, CAPTURES, &[], CAPTURED)
}

fn vertices(constant: f32) -> Vec<u8> {
    let words = (0..VERTICES).flat_map(|n| [TWO + n, constant.to_bits()]);
    words.flat_map(u32::to_le_bytes).collect()
}

/// Copies each captured vertex to its place in the result.
fn copy(bus: &mut ResidentTestBus) -> Maxwell3dDrawSnapshot {
    let store_r4 = |offset: u64| 0xEEDC_2000_0007_0004 | offset << 20;
    let code = [
        enc_ald(0, 0x2FC, 0),
        0x4C18_8180_0447_0000, // iscadd.cc r0, r0, c0[0x110], 3
        0x4C10_0800_0457_FF01, // iadd.x r1, rz, c0[0x114]
        enc_ald(4, 0x80, 0),
        store_r4(0),
        enc_ald(4, 0x84, 0),
        store_r4(4),
        enc_exit(),
    ];
    let mut cmd = draw_without_targets(bus, COPIES, Vec::new(), &[]);
    let header = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
    let program = build_shader_stream(header, &code);
    bus.inner.write_bytes(COPIES, &program);
    let len = u64::from(VERTICES) * 8;
    cmd.vertex_streams = vec![Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(CAPTURED),
        limit: GpuVAddr::new(CAPTURED + len - 1),
        stride: 8,
        divisor: 0,
        instanced: false,
        range: GpuVAddrRange::new(GpuVAddr::new(CAPTURED), ByteLen::new(len)).unwrap(),
    }];
    cmd.vertex_attribs = vec![Maxwell3dVertexAttrib {
        location: 0,
        stream: 0,
        offset: 0,
        format: 7,
        size: 0x04,
        bgra: false,
        constant: false,
    }];
    points(cmd)
}

/// Runs the vertex program once per vertex, with the constants of these tests.
fn points(mut cmd: Maxwell3dDrawSnapshot) -> Maxwell3dDrawSnapshot {
    cmd.topology = 0;
    cmd.vertex_count = VERTICES;
    cmd.const_buffers[0][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(CONSTANTS),
        size: 0x120,
    });
    cmd
}

#[test]
fn the_vertices_that_a_draw_captures_stay_on_the_card_for_the_draws_that_read_them() {
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut bus = ResidentTestBus::new(0xF_0000_0000);
        bus.inner.map_zero(CONSTANTS, 0x1000);
        bus.inner.map_zero(CAPTURED & !0xFFF, 0x2000);
        bus.inner.map_zero(RESULT, 0x1000);
        let descriptor = [RESULT.to_le_bytes(), 0x1000u64.to_le_bytes()].concat();
        bus.inner.write_bytes(CONSTANTS + 0x110, &descriptor);
        let (captures, copies) = (capture(&mut bus), copy(&mut bus));
        let len = VERTICES as usize * 8;

        let mut sink = sink(mode);
        let mut before = vec![0; len];
        for constant in [3.0_f32, 5.0, 7.0] {
            // The validation layer reports accesses that nothing orders.
            for constant in [constant + 1.0, constant] {
                bus.cpu_write(CONSTANTS, &constant.to_bits().to_le_bytes());
                let drawn = sink.draw(&captures, &mut bus);
                assert!(drawn.is_ok(), "{drawn:?} {:?}", sink.last_vk_error());
                sink.draw(&copies, &mut bus).unwrap();
            }
            if mode == GpuResidencyMode::Resident {
                let in_memory = bus.inner.read_bytes(CAPTURED, len);
                assert_eq!(in_memory, before, "nobody read them yet");
                let waits = &sink.image.perf.vk_defer_reject_writable;
                assert_eq!(waits.load(Ordering::Relaxed), 0);
            }
            sink.flush_dirty_ssbos(&mut bus).unwrap();
            before = vertices(constant);
            assert_eq!(bus.inner.read_bytes(RESULT, len), before, "{mode:?}");
            assert_eq!(bus.inner.read_bytes(CAPTURED, len), before, "{mode:?}");
            // Nothing before the first vertex nor after the last one changes.
            assert_eq!(bus.inner.read_bytes(CAPTURED - 8, 8), [0; 8]);
            assert_eq!(bus.inner.read_bytes(CAPTURED + len as u64, 8), [0; 8]);
        }
        // What the CPU writes there after that is what the next draw reads.
        let written = vertices(9.0);
        bus.cpu_write(CAPTURED, &written);
        sink.draw(&copies, &mut bus).unwrap();
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        assert_eq!(bus.inner.read_bytes(RESULT, len), written, "{mode:?}");
        assert_clean(sink);
    }
}

#[test]
fn a_draw_brings_its_vertices_back_when_its_buffer_cannot_be_kept() {
    const LONGER: u64 = 0x3000;
    let page = CAPTURED & !0xFFF;
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(CONSTANTS, 0x1000);
    bus.inner.map_zero(page, 0x1000);
    bus.cpu_write(CONSTANTS, &3.0_f32.to_bits().to_le_bytes());
    let descriptor = [page.to_le_bytes(), 0x4000u64.to_le_bytes()].concat();
    bus.inner.write_bytes(CONSTANTS + 0x110, &descriptor);
    let mut sink = sink(GpuResidencyMode::Resident);
    let first = capture(&mut bus);
    sink.draw(&first, &mut bus).unwrap();

    // A view cannot start inside a word.
    let inside = capture_at(&mut bus, CAPTURES, &[], CAPTURED + 0x102);
    sink.draw(&inside, &mut bus).unwrap();
    let len = VERTICES as usize * 8;
    assert_eq!(bus.inner.read_bytes(CAPTURED + 0x102, len), vertices(3.0));

    // The guest maps more behind it, and the program reads that far. The buffer that holds it all
    // takes the place of the one that the capture was found in.
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    bus.inner.map_zero(page + 0x1000, 0x3000);
    bus.cpu_write(CONSTANTS, &5.0_f32.to_bits().to_le_bytes());
    let reads_far = [
        (0xEF95 << 48) | (0x110 << 20) | PRED_PT | (255 << 8), // ldc.b64 r0, c0[0x110]
        0xEED4_2000_0007_0005 | LONGER << 20,                  // ldg.e.u32 r5, [r0 + longer]
    ];
    let far = capture_at(&mut bus, CAPTURES + 0x2000, &reads_far, CAPTURED);
    sink.draw(&far, &mut bus).unwrap();
    sink.flush_dirty_ssbos(&mut bus).unwrap();
    assert_eq!(bus.inner.read_bytes(CAPTURED, len), vertices(5.0));
    assert_clean(sink);
}

#[test]
fn the_vertices_that_a_draw_brings_back_are_a_write_in_flight() {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(CONSTANTS, 0x1000);
    bus.inner.map_zero(CAPTURED & !0xFFF, 0x1000);
    bus.cpu_write(CONSTANTS, &3.0_f32.to_bits().to_le_bytes());
    let (mut data, mut image) = sink(GpuResidencyMode::Resident).split_into_data_image(
        VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default()),
        Arc::new(UndoJournal::new()),
        Arc::new(BackStageProgress::new()),
    );
    let len = VERTICES as usize * 8;
    // A buffer that is kept has its record among the dirty ones. A view cannot start inside a word.
    for (epoch, address, comes_back) in [(1, CAPTURED, false), (2, CAPTURED + 0x102, true)] {
        let draw = capture_at(&mut bus, CAPTURES, &[], address);
        let mut captured = Vec::new();
        bus.resolve_gpu_physical_ranges(
            GpuVAddr::new(address),
            ByteLen::new(len as u64),
            &mut captured,
        )
        .unwrap();
        let op = data
            .prepare_draw(
                &draw,
                epoch,
                &mut |op| image.execute_op_no_bus(op),
                &mut |wait| wait(),
                &mut bus,
            )
            .unwrap();
        let writes = data.image_writes();
        let told = writes.overlap_op_seq(&captured, op.op_seq().saturating_sub(1));
        assert_eq!(told, comes_back.then_some(op.op_seq()));
        assert_eq!(image.execute_op(op, &mut bus), Ok(()));
        let in_memory = bus.inner.read_bytes(address, len);
        assert_eq!(in_memory == vertices(3.0), comes_back);
    }
}

#[test]
fn captures_are_kept_together_and_only_in_buffers_that_hold_all_of_them() {
    const FAR: u64 = CAPTURED + 0x10_0000;
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    for start in [CAPTURED, FAR] {
        bus.inner.map_zero(start & !0xFFF, 0x1000);
    }
    let mut sink = sink(GpuResidencyMode::Resident);
    let target = |slot, address, size| CaptureTarget::new(slot, GpuVAddr::new(address), size);
    let kept = |sink: &mut VkMaxwell3dSink, bus: &mut ResidentTestBus, targets: &mut [_]| {
        sink.data.keep_captures(targets, bus);
        targets
            .iter()
            .map(CaptureTarget::is_kept)
            .collect::<Vec<_>>()
    };
    // The buffer of this one starts where the page does, so it holds the next one as well.
    let mut first = [target(0, CAPTURED & !0xFFF, 4)];
    assert_eq!(kept(&mut sink, &mut bus, &mut first), [true]);
    let mut both = [target(0, CAPTURED + 4, 40), target(2, FAR, 0x100)];
    assert_eq!(kept(&mut sink, &mut bus, &mut both), [true; 2]);
    let content = |target: &CaptureTarget| target.bound().kept.unwrap();
    assert_ne!(content(&both[0]).0, content(&both[1]).0);
    let mut written = Vec::new();
    both[0].add_written(&mut written);
    let range = (
        written[0].entry_base + written[0].start,
        written[0].end - written[0].start,
    );
    assert_eq!(range, (CAPTURED + 4, 40));
    // One of them ends past the memory, or starts inside a word.
    for bad in [target(0, FAR, 0x2000), target(0, FAR + 2, 40)] {
        let mut targets = [both[1], bad];
        assert_eq!(kept(&mut sink, &mut bus, &mut targets), [false; 2]);
    }

    // The guest maps what lies between them, so one buffer takes the place of both.
    sink.data.check_captures(&mut both);
    assert!(both.iter().all(CaptureTarget::is_kept));
    bus.inner.map_zero(CAPTURED & !0xFFF, 0x10_2000);
    let mut whole = [target(0, CAPTURED, 40), target(1, CAPTURED, 0x10_0000)];
    assert_eq!(kept(&mut sink, &mut bus, &mut whole), [true; 2]);
    assert_eq!(content(&whole[0]), content(&whole[1]));
    sink.data.check_captures(&mut both);
    assert!(!both.iter().any(CaptureTarget::is_kept));
    assert_clean(sink);
}
