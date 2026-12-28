//! Compute programs that run beside the draws, on what those left on the card.

use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use viberden_gpu_core::maxwell::{
    GpuMemoryBus as _, GpuMemoryReader, Maxwell3dDescriptorPool, Maxwell3dDrawSink as _,
    pipeline_queue::BackStageProgress,
};
use viberden_gpu_core::{KeplerComputeDispatchSnapshot, KeplerComputeSink as _};
use viberden_hw_spec::maxwell::TicDescriptor;
use viberden_policy::GpuResidencyMode;
use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_types::{ByteLen, GpuVAddr};

use super::super::VkMaxwell3dSink;
use super::super::hand_over::drawn_snapshot;
use super::super::texel_windows::WrittenBuffers;
use super::super::undo_journal::UndoJournal;
use super::super::worker::WorkerMsg;
use super::drawn_textures::{
    ARRAY, BLUE, CUBE, GREEN, HEADERS, PLAIN, RED, SAMPLERS, SIDE, SIDES, Scene, TEXTURE,
    block_surface, bytes_of, faces, header_of,
};
use super::hand_over::noise;
use super::written_ssbos::draw_without_targets;
use super::{PRED_PT, ResidentTestBus, enc_ast, enc_exit, enc_mov32i, make_tic_a8b8g8r8, make_tsc};
use crate::cache_budget::CacheBudget;
use crate::kepler_compute_sink::{
    VkKeplerComputeSink, VkKeplerComputeSinkConfig, tests::sample_qmd,
};

const PROGRAM: u64 = 0x0050_0000;
const ARGUMENTS: u64 = 0x0051_0000;
const RESULT: u64 = 0x0052_0000;

/// A renderer with a compute program that tells the colour of a texture.
pub(super) struct Computer {
    pub(super) scene: Scene,
    dispatches: VkKeplerComputeSink,
    /// Reads of the counted memory for the programs that run beside the draws.
    reads: u64,
}

impl Computer {
    fn new() -> Self {
        Self::beside(Scene::new(GpuResidencyMode::Resident))
    }

    pub(super) fn beside(mut scene: Scene) -> Self {
        scene.bus.inner.map_zero(RESULT, 0x1000);
        let sampler = make_tsc(2, 2, 1, 1).map(u32::to_le_bytes).concat();
        scene.bus.cpu_write(SAMPLERS, &sampler);
        Self {
            scene,
            dispatches: VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
                validation: true,
                ..VkKeplerComputeSinkConfig::default()
            }),
            reads: 0,
        }
    }

    /// A run of `program`, whose texture or image is the one of `header`.
    fn program(&mut self, program: &[u64], header: [u32; 8]) -> KeplerComputeDispatchSnapshot {
        let bus = &mut self.scene.bus;
        bus.cpu_write(PROGRAM, &pack_bundles(program));
        let mut arguments = [0; 32];
        arguments[..8].copy_from_slice(&RESULT.to_le_bytes());
        bus.cpu_write(ARGUMENTS, &arguments);
        bus.cpu_write(HEADERS, &header.map(u32::to_le_bytes).concat());

        let mut qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd.constant_buffers[0].address = GpuVAddr::new(ARGUMENTS);
        qmd.constant_buffers[0].size = 32;
        qmd.constant_buffers[0].valid = true;
        let pool = |at| viberden_gpu_core::ComputeDescriptorPool {
            address: GpuVAddr::new(at),
            limit: 0,
        };
        KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(PROGRAM),
            qmd,
            tex_header_pool: pool(HEADERS),
            tex_sampler_pool: pool(SAMPLERS),
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        }
    }

    /// A run of `program`, which finds the number of each of `headers` in the words of its arguments
    /// from the fourth on.
    fn program_with(
        &mut self,
        program: &[u64],
        headers: &[[u32; 8]],
    ) -> KeplerComputeDispatchSnapshot {
        let mut dispatch = self.program(program, headers[0]);
        dispatch.tex_header_pool.limit = u32::try_from(headers.len() - 1).unwrap();
        for (number, header) in (0_u32..).zip(headers) {
            let bus = &mut self.scene.bus;
            let bytes = header.map(u32::to_le_bytes).concat();
            bus.cpu_write(HEADERS + 32 * u64::from(number), &bytes);
            let word = ARGUMENTS + 4 * u64::from(4 + number);
            bus.cpu_write(word, &number.to_le_bytes());
        }
        dispatch
    }

    /// Runs `dispatch` beside the draws, to the end.
    fn run_beside(&mut self, dispatch: &KeplerComputeDispatchSnapshot) {
        let Scene { sink, bus, .. } = &mut self.scene;
        let done = sink.try_resident_compute_dispatch(dispatch, &mut self.dispatches, bus);
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error());
        sink.flush_dirty_ssbos(bus).unwrap();
        sink.image.check_async_error().unwrap();
    }

    /// Stores `color` at `coordinates` of the image of `header`, beside the draws.
    pub(super) fn store(&mut self, header: [u32; 8], coordinates: [u32; 2], color: [f32; 4]) {
        let registers = color.map(f32::to_bits).into_iter().chain(coordinates);
        let mut program: Vec<u64> = (0..)
            .zip(registers)
            .map(|(register, value)| enc_mov32i(register, value))
            .collect();
        program.extend([store_color(4), enc_exit()]);
        let dispatch = self.program(&program, header);
        let Scene { sink, bus, .. } = &mut self.scene;
        let done = sink.try_resident_compute_dispatch(&dispatch, &mut self.dispatches, bus);
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error());
    }

    /// A run of a program that tells what is at `coordinates` of the texture of `header`, seen as
    /// `kind`.
    fn reader(
        &mut self,
        header: [u32; 8],
        kind: u64,
        coordinates: &[u32],
    ) -> KeplerComputeDispatchSnapshot {
        // The first level, from the coordinates in register four on into the first four.
        const TEX_LZ: u64 =
            (0xC0B8 << 48) | (4 << 36) | (0xF << 31) | (0xFF << 20) | PRED_PT | (4 << 8);
        const LDC_ADDRESS_R8: u64 = (0xEF95 << 48) | PRED_PT | (255 << 8) | 8;
        const STORE_AT_R8: u64 = (0xEEDC << 48) | (1 << 45) | PRED_PT | (8 << 8);
        let mut program: Vec<u64> = (4..)
            .zip(coordinates)
            .map(|(register, &coordinate)| enc_mov32i(register, coordinate))
            .collect();
        program.extend([TEX_LZ | (kind << 28), LDC_ADDRESS_R8]);
        program.extend((0..4).map(|component| STORE_AT_R8 | (component * 4) << 20 | component));
        program.push(enc_exit());
        self.program(&program, header)
    }

    /// The result of `dispatch`, run beside the draws.
    fn result_beside(&mut self, dispatch: &KeplerComputeDispatchSnapshot) -> [f32; 4] {
        let Scene { sink, bus, .. } = &mut self.scene;
        bus.cpu_write(RESULT, &[0; 16]);
        let before = bus.counted_reads;
        let done = sink.try_resident_compute_dispatch(dispatch, &mut self.dispatches, bus);
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error());
        self.reads += bus.counted_reads - before;
        sink.flush_dirty_ssbos(bus).unwrap();
        result(bus)
    }

    /// What a program reads at `coordinates` of the texture of `header`, seen as `kind`.
    fn read(&mut self, header: [u32; 8], kind: u64, coordinates: &[u32]) -> [f32; 4] {
        let dispatch = self.reader(header, kind, coordinates);
        let bus = &mut self.scene.bus;
        self.dispatches.dispatch(&dispatch, bus).unwrap();
        let exact = result(bus);
        let beside = self.result_beside(&dispatch);
        assert_eq!(beside, exact, "the two ways of running a program agree");
        exact
    }

    pub(super) fn finish(self) {
        let report = self.dispatches.finish().unwrap();
        assert_eq!((report.error_count, report.warning_count), (0, 0));
        self.scene.finish();
    }
}

/// Stores the color in the first four registers at registers four and five of the image whose header
/// `word` of the arguments names.
fn store_color(word: u64) -> u64 {
    (0xEB20 << 48) | (1 << 51) | (word << 36) | (3 << 33) | (0xF << 20) | PRED_PT | (4 << 8)
}

/// Loads the texel at registers four and five of the image whose header `word` of the arguments
/// names, as an integer.
fn load_texel(word: u64, to: u64) -> u64 {
    let of_image = (0xEB00 << 48) | (1 << 52) | (1 << 51) | (word << 36) | (3 << 33);
    of_image | (4 << 20) | PRED_PT | (4 << 8) | to
}

/// Loads the address of the result into register eight.
const LOAD_R8: u64 = (0xEF95 << 48) | PRED_PT | (255 << 8) | 8;

/// Stores a register at its own place in the result.
fn store_at_r8(from: u64) -> u64 {
    (0xEEDC << 48) | (1 << 45) | PRED_PT | (from * 4) << 20 | (8 << 8) | from
}

fn result(bus: &mut ResidentTestBus) -> [f32; 4] {
    let mut bytes = [0; 16];
    bus.read_gpu(GpuVAddr::new(RESULT), &mut bytes).unwrap();
    [0, 4, 8, 12].map(|at| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()))
}

#[test]
fn a_program_reads_a_cube_from_the_layers_of_a_surface() {
    let colors = [RED, GREEN, BLUE, BLUE, RED, GREEN];
    let header = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 1, 3);
    let mut computer = Computer::new();
    computer.scene.paint_layers(faces(), &colors).unwrap();
    let landings = computer.scene.bus.land_calls;
    for (color, direction) in colors.into_iter().zip(SIDES) {
        let dispatch = computer.reader(header, CUBE, &direction.map(f32::to_bits));
        assert_eq!(computer.result_beside(&dispatch), color);
    }
    assert_eq!(computer.scene.bus.land_calls, landings);
    computer.finish();
}

#[test]
fn a_compute_program_reads_the_layer_and_the_kind_that_it_names() {
    const LAYER: u64 = 0x400;
    let half = 0.5_f32.to_bits();
    let mut computer = Computer::new();
    for (number, color) in (0..).zip([RED, GREEN]) {
        let texels = bytes_of(color).repeat(LAYER as usize / 4);
        computer
            .scene
            .bus
            .cpu_write(TEXTURE + number * LAYER, &texels);
    }
    let mut array = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 1, 5);
    array[5] |= 1 << 16;
    computer.scene.bus.counted = TEXTURE..TEXTURE + 2 * LAYER;
    for _ in 0..2 {
        assert_eq!(computer.read(array, ARRAY, &[1, half, half]), GREEN);
        assert_eq!(computer.read(array, PLAIN, &[half, half]), RED);
        assert_eq!(computer.reads, 1);
    }
    computer.finish();
}

#[test]
fn a_program_that_follows_draws_is_translated_for_the_device_on_two_threads_too() {
    // Samples integers, so the image stage translates it again, and stores to an image whose format
    // it does not name, which not every device can.
    const TEX_LZ: u64 =
        (0xC0B8 << 48) | (4 << 36) | (0xF << 31) | (PLAIN << 28) | (0xFF << 20) | PRED_PT | 4 << 8;
    let half = 0.5_f32.to_bits();
    let program = [
        enc_mov32i(4, half),
        enc_mov32i(5, half),
        TEX_LZ,
        enc_mov32i(4, 0),
        enc_mov32i(5, 0),
        store_color(5),
        enc_exit(),
    ];
    let integers = header_of(TEXTURE, (SIDE, SIDE), 1, 0x08, 4);
    let image = header_of(RESULT, (SIDE, SIDE), 1, 0x08, 2);
    let mut computer = Computer::new();
    computer.scene.paint_layers(faces(), &[RED; 6]).unwrap();
    let dispatch = computer.program_with(&program, &[integers, image]);

    let Computer {
        scene: Scene { sink, mut bus, .. },
        dispatches,
        ..
    } = computer;
    let (mut data, mut image) = sink.split_into_data_image(
        dispatches,
        Arc::new(UndoJournal::new()),
        Arc::new(BackStageProgress::new()),
    );
    let op = data
        .prepare_compute(
            &dispatch,
            &mut |op| image.execute_op_no_bus(op),
            &mut |wait| wait(),
            &mut bus,
        )
        .unwrap();
    assert_eq!(image.execute_op(op, &mut bus), Ok(()));
}

#[test]
fn what_the_image_stage_brings_back_by_itself_is_a_write_in_flight() {
    const LDC_RESULT_R8: u64 = (0xEF95 << 48) | PRED_PT | (255 << 8) | 8;
    const STORE_R2_AT_R8: u64 = (0xEEDC << 48) | (1 << 45) | PRED_PT | (8 << 8) | 2;
    let program = [LDC_RESULT_R8, enc_mov32i(2, 9), STORE_R2_AT_R8, enc_exit()];
    for is_kept in [true, false] {
        let mut computer = Computer::new();
        let dispatch = computer.program(&program, [0; 8]);
        let Computer {
            scene: Scene { sink, mut bus, .. },
            dispatches,
            ..
        } = computer;
        bus.refuses_watches = !is_kept;
        let mut result = Vec::new();
        let at = GpuVAddr::new(RESULT);
        bus.resolve_gpu_physical_ranges(at, ByteLen::new(4), &mut result)
            .unwrap();
        let (mut data, mut image) = sink.split_into_data_image(
            dispatches,
            Arc::new(UndoJournal::new()),
            Arc::new(BackStageProgress::new()),
        );
        let op = data
            .prepare_compute(
                &dispatch,
                &mut |op| image.execute_op_no_bus(op),
                &mut |wait| wait(),
                &mut bus,
            )
            .unwrap();
        let writes = data.image_writes();
        let told = writes.overlap_op_seq(&result, op.op_seq().saturating_sub(1));
        // The dirty buffers tell of a window that is kept.
        assert_eq!(told, (!is_kept).then_some(op.op_seq()));
        assert_eq!(image.execute_op(op, &mut bus), Ok(()));
        let in_memory = bus.inner.read_bytes(RESULT, 4);
        assert_eq!(in_memory, [if is_kept { 0 } else { 9 }, 0, 0, 0]);
    }
}

#[test]
fn what_a_program_writes_through_a_null_pointer_is_gone_and_nobody_waits_for_it() {
    const LDC_NULL_R0: u64 = (0xEF95 << 48) | (8 << 20) | PRED_PT | (255 << 8);
    const LDC_RESULT_R8: u64 = (0xEF95 << 48) | PRED_PT | (255 << 8) | 8;
    const LOAD_R4_AT_R0: u64 = (0xEED4 << 48) | (1 << 45) | PRED_PT | 4;
    const STORE_R2_AT_R0: u64 = (0xEEDC << 48) | (1 << 45) | PRED_PT | 2;
    const STORE_R4_AT_R8: u64 = (0xEEDC << 48) | (1 << 45) | PRED_PT | (8 << 8) | 4;
    let mut computer = Computer::new();
    let program = [
        LDC_NULL_R0,
        LOAD_R4_AT_R0,
        enc_mov32i(2, 9),
        STORE_R2_AT_R0,
        LDC_RESULT_R8,
        STORE_R4_AT_R8,
        enc_exit(),
    ];
    let dispatch = computer.program(&program, [0; 8]);
    for _ in 0..3 {
        let Scene { sink, bus, .. } = &mut computer.scene;
        bus.cpu_write(RESULT, &[7; 4]);
        let done = sink.try_resident_compute_dispatch(&dispatch, &mut computer.dispatches, bus);
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error());
        sink.flush_dirty_ssbos(bus).unwrap();
        assert_eq!(bus.inner.read_bytes(RESULT, 4), [0; 4]);
    }
    let waits = computer.dispatches.perf_mut().sync_wr_ssbo_dispatches;
    assert_eq!(waits, 0);
    computer.finish();
}

#[test]
fn a_program_waits_for_the_draws_and_the_programs_that_still_read_what_it_writes() {
    // The validation layer reports accesses that nothing orders.
    const OTHER: u64 = 0x0053_0000;
    const LOAD_R4_AT_R0: u64 = (0xEED4 << 48) | (1 << 45) | PRED_PT | 4;
    const STORE_R4_AT_R8: u64 = (0xEEDC << 48) | (1 << 45) | PRED_PT | (8 << 8) | 4;
    let load = |to: u8, slot: u64| {
        (0xEF95 << 48) | (slot * 8) << 20 | PRED_PT | (255 << 8) | u64::from(to)
    };
    let mut computer = Computer::new();
    computer.scene.bus.inner.map_zero(OTHER, 0x1000);
    let programs = [
        // Writes what the others read.
        vec![load(8, 0), enc_mov32i(4, 9), STORE_R4_AT_R8, enc_exit()],
        // Copies it elsewhere.
        vec![
            load(0, 0),
            LOAD_R4_AT_R0,
            load(8, 1),
            STORE_R4_AT_R8,
            enc_exit(),
        ],
    ];
    let [writes, copies] = [0, 1].map(|i: usize| {
        let mut dispatch = computer.program(&programs[i], [0; 8]);
        let at = PROGRAM + 0x1000 * (i as u64 + 1);
        let bus = &mut computer.scene.bus;
        bus.cpu_write(at, &pack_bundles(&programs[i]));
        dispatch.program_address = GpuVAddr::new(at);
        dispatch
    });
    computer
        .scene
        .bus
        .cpu_write(ARGUMENTS + 8, &OTHER.to_le_bytes());
    let reads = draw_without_targets(
        &mut computer.scene.bus,
        0x0054_0000,
        vec![load(0, 0), LOAD_R4_AT_R0, enc_ast(4, 0x70, 0)],
        &[RESULT],
    );
    let Scene { sink, bus, .. } = &mut computer.scene;
    let mut run = |sink: &mut VkMaxwell3dSink, bus: &mut ResidentTestBus, dispatch| {
        let done = sink.try_resident_compute_dispatch(dispatch, &mut computer.dispatches, bus);
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error());
    };
    sink.draw(&reads, bus).unwrap();
    for dispatch in [&writes, &copies, &writes] {
        run(sink, bus, dispatch);
    }
    sink.draw(&reads, bus).unwrap();
    for dispatch in [&writes, &copies] {
        run(sink, bus, dispatch);
    }
    sink.flush_dirty_ssbos(bus).unwrap();
    assert_eq!(bus.inner.read_bytes(OTHER, 4), [9, 0, 0, 0]);
    // A program between them that only reads: what it writes goes through a null pointer.
    bus.cpu_write(ARGUMENTS + 8, &[0; 8]);
    for dispatch in [&writes, &copies] {
        run(sink, bus, dispatch);
    }
    sink.draw(&reads, bus).unwrap();
    sink.flush_dirty_ssbos(bus).unwrap();
    computer.finish();
}

/// A program writes one texel of an image over what others drew on the same memory, and the rest of
/// it stays what they drew, without a stop at guest memory.
#[test]
fn an_image_that_a_program_writes_takes_what_was_drawn_on_its_memory() {
    const LEN: usize = 0x2000;
    let taller = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE * 2, true, 0, 1);
    let [through_memory, on_the_card] = ["land", "gpu"].map(|alias| {
        let policy = format!("image_alias={alias}");
        let scene = Scene::with_policy(GpuResidencyMode::Resident, &policy);
        let mut computer = Computer::beside(scene);
        let half = u64::from(SIDE * SIDE * 4);
        for (at, color) in [(TEXTURE, RED), (TEXTURE + half, GREEN)] {
            let surface = block_surface(at, SIDE, SIDE, 0);
            computer.scene.paint(surface, 0, color);
        }
        if alias == "land" {
            // This bus leaves to the test what a read of guest memory lands.
            let Scene { sink, bus, .. } = &mut computer.scene;
            sink.land_handle().land_all_dirty_surfaces(bus).unwrap();
        }
        let before = computer.scene.bus.land_calls;
        for coordinates in [[3, 2], [5, SIDE + 1]] {
            computer.store(taller, coordinates, BLUE);
        }
        let Scene { sink, bus, .. } = &mut computer.scene;
        let landings = bus.land_calls - before;
        let handed_over = sink.image.perf.hand_overs.load(Ordering::Relaxed);
        sink.land_handle().land_all_dirty_surfaces(bus).unwrap();
        let mut bytes = vec![0; LEN];
        bus.read_gpu(GpuVAddr::new(TEXTURE), &mut bytes).unwrap();
        computer.finish();
        (bytes, landings, handed_over)
    });
    assert!(through_memory.0 == on_the_card.0, "guest memory");
    let texels = on_the_card.0.as_chunks::<4>().0;
    let count = |color: [f32; 4]| {
        texels
            .iter()
            .filter(|&&texel| texel == bytes_of(color))
            .count()
    };
    let half = usize::try_from(SIDE * SIDE).unwrap();
    assert_eq!([RED, GREEN, BLUE].map(count), [half - 1, half - 1, 2]);
    assert_eq!((on_the_card.1, on_the_card.2), (0, 1));
}

fn hand_overs(sink: &VkMaxwell3dSink) -> u64 {
    sink.image.perf.hand_overs.load(Ordering::Relaxed)
}

/// Guest memory with one or two images of [`SIDE`] texels at [`TEXTURE`], once the card owes none.
fn landed(scene: &mut Scene, images: u32) -> Vec<[u8; 4]> {
    let Scene { sink, bus, .. } = scene;
    sink.land_handle().land_all_dirty_surfaces(bus).unwrap();
    let len = usize::try_from(SIDE * SIDE * images).unwrap() * 4;
    let bytes = bus.inner.read_bytes(TEXTURE, len);
    bytes.as_chunks::<4>().0.to_vec()
}

/// Stops the worker until the time is up or the result is dropped.
fn stop_worker(sink: &mut VkMaxwell3dSink, time: Duration) -> mpsc::Sender<()> {
    let (reply, answer) = mpsc::sync_channel(0);
    let worker = sink.image.ensure_worker_flushed().unwrap();
    worker
        .send(WorkerMsg::QueryResidentSurfaces { reply })
        .unwrap();
    let (go_on, wait) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = wait.recv_timeout(time);
        let _ = answer.recv();
    });
    go_on
}

#[test]
fn nobody_waits_for_the_first_write_of_a_program_to_an_image() {
    let mut computer = Computer::new();
    let image = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 0, 1);
    let texels = usize::try_from(SIDE * SIDE).unwrap();
    let red = bytes_of(RED).repeat(texels);
    computer.scene.bus.cpu_write(TEXTURE, &red);
    let count =
        |texels: &[[u8; 4]], color| texels.iter().filter(|t| **t == bytes_of(color)).count();

    // The card does not have it, then has it, then has what is also in guest memory.
    for (written, x) in (1..).zip([3, 5, 6]) {
        let sink = &mut computer.scene.sink;
        let target = sink.image.compute_dummy_target;
        sink.image.query_resident_surfaces(&target).unwrap();
        let stopped = Duration::from_secs(5);
        let go_on = stop_worker(sink, stopped);
        let start = Instant::now();
        computer.store(image, [x, 2], BLUE);
        assert!(start.elapsed() < stopped / 2);
        drop(go_on);
        assert_eq!(computer.scene.sink.land_handle().dirty_surface_count(), 1);
        if written > 1 {
            let texels = landed(&mut computer.scene, 1);
            assert_eq!(count(&texels, BLUE), written);
        }
    }
    // The CPU wrote it in between.
    computer.scene.bus.cpu_write(TEXTURE, &red);
    computer.store(image, [1, 1], GREEN);
    let now = landed(&mut computer.scene, 1);
    let counts = [RED, GREEN, BLUE].map(|color| count(&now, color));
    assert_eq!(counts, [texels - 1, 1, 0]);
    computer.finish();
}

#[test]
fn an_image_of_a_format_that_programs_cannot_write_goes_through_memory() {
    let scene = Scene::with_policy(GpuResidencyMode::Resident, "image_alias=gpu");
    let mut computer = Computer::beside(scene);
    for (at, color) in [(TEXTURE, RED), (TEXTURE + 0x1000, GREEN)] {
        let surface = block_surface(at, SIDE, SIDE, 0);
        computer.scene.paint(surface, 0, color);
    }
    let Scene { sink, bus, .. } = &mut computer.scene;
    // This bus leaves to the test what a read of guest memory lands.
    sink.land_handle().land_all_dirty_surfaces(bus).unwrap();
    let format = ash::vk::Format::R8G8B8A8_UNORM;
    assert_eq!(sink.image.lookup_color_supports_storage(format), Some(true));
    sink.image.local_format_storage_cache.insert(format, false);
    let taller = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE * 2, true, 0, 1);
    computer.store(taller, [3, 2], BLUE);
    let sink = &computer.scene.sink;
    assert_eq!(hand_overs(sink), 0);
    assert_eq!(sink.land_handle().dirty_surface_count(), 0);
    let texels = landed(&mut computer.scene, 1);
    let blue = texels.iter().filter(|texel| **texel == bytes_of(BLUE));
    assert_eq!(blue.count(), 1);
    computer.finish();
}

#[test]
fn an_image_does_not_take_the_place_of_another_one_of_the_same_program() {
    let scene = Scene::with_policy(GpuResidencyMode::Resident, "image_alias=gpu");
    let mut computer = Computer::beside(scene);
    for (at, color) in [(TEXTURE, RED), (TEXTURE + 0x1000, GREEN)] {
        let surface = block_surface(at, SIDE, SIDE, 0);
        computer.scene.paint(surface, 0, color);
    }
    let program = [
        enc_mov32i(4, 3),
        enc_mov32i(5, 2),
        load_texel(4, 0),
        load_texel(5, 1),
        LOAD_R8,
        store_at_r8(0),
        store_at_r8(1),
        enc_exit(),
    ];
    let first = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 0, 1);
    let taller = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE * 2, true, 0, 1);
    let dispatch = computer.program_with(&program, &[first, taller]);
    let Scene { sink, bus, .. } = &mut computer.scene;
    // The second image is read from guest memory, which this bus does not land.
    sink.land_handle().land_all_dirty_surfaces(bus).unwrap();
    computer
        .scene
        .paint(block_surface(TEXTURE, SIDE, SIDE, 0), 0, RED);
    let Scene { sink, bus, .. } = &mut computer.scene;
    let done = sink.try_resident_compute_dispatch(&dispatch, &mut computer.dispatches, bus);
    assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error());
    // The first image takes the texels, which it sees as integers. The other one leaves it there.
    assert_eq!(hand_overs(sink), 1);
    sink.flush_dirty_ssbos(bus).unwrap();
    let red = bytes_of(RED);
    assert_eq!(bus.inner.read_bytes(RESULT, 8), [red, red].concat());
    computer.finish();
}

/// Making the image of one header takes another one that covers a part of it away, unless the same
/// program uses that one.
#[test]
fn an_image_that_a_program_reads_stays_while_the_others_of_it_are_made() {
    const TEX_LZ: u64 = (0xC0B8 << 48)
        | (4 << 36)
        | (0xF << 31)
        | (PLAIN << 28)
        | (0xFF << 20)
        | PRED_PT
        | (4 << 8);
    let half = 0.5_f32.to_bits();
    let small = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 0, 1);
    let taller = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE * 2, true, 0, 1);
    let wide = make_tic_a8b8g8r8(TEXTURE, SIDE * 2, SIDE / 2, true, 0, 1);
    let at = [enc_mov32i(4, 3), enc_mov32i(5, 2)];
    let load = |word, to| [&at[..], &[load_texel(word, to)]].concat();
    let sample = vec![enc_mov32i(4, half), enc_mov32i(5, half), TEX_LZ];
    let red = u32::from_le_bytes(bytes_of(RED));
    let one = 1.0_f32.to_bits();
    for (reads, headers, first) in [
        ([load(4, 0), load(5, 6)], [small, taller], red),
        ([load(4, 0), load(5, 6)], [taller, small], red),
        // The same memory, but not the same image.
        ([load(4, 0), load(5, 6)], [wide, small], red),
        ([sample, load(5, 6)], [small, taller], one),
    ] {
        let mut computer = Computer::new();
        let texels = usize::try_from(SIDE * SIDE * 2).unwrap();
        let bytes = bytes_of(RED).repeat(texels);
        computer.scene.bus.cpu_write(TEXTURE, &bytes);
        let end = [LOAD_R8, store_at_r8(0), store_at_r8(6), enc_exit()];
        // The small one gets its image first.
        let program = [&load(4, 0)[..], &load(4, 6), &end].concat();
        let dispatch = computer.program_with(&program, &[small]);
        computer.run_beside(&dispatch);
        assert_eq!(computer.scene.sink.image.mirror.len(), 1);

        let program = [&reads.concat()[..], &end].concat();
        let dispatch = computer.program_with(&program, &headers);
        computer.run_beside(&dispatch);
        let result = computer.scene.bus.inner.read_bytes(RESULT, 28);
        let words = result.as_chunks::<4>().0;
        assert_eq!([0, 6].map(|r| u32::from_le_bytes(words[r])), [first, red]);
        computer.finish();
    }
}

#[test]
fn a_dispatch_that_does_not_run_leaves_no_owner_behind() {
    let mut computer = Computer::new();
    let images = [0, 0x2000].map(|at| make_tic_a8b8g8r8(TEXTURE + at, SIDE, SIDE, true, 0, 1));
    let program = [
        enc_mov32i(4, 3),
        enc_mov32i(5, 2),
        store_color(4),
        store_color(5),
        enc_exit(),
    ];
    let dispatch = computer.program_with(&program, &images);
    let Scene { sink, bus, .. } = &mut computer.scene;
    // The ledger takes the first image and refuses the second one.
    bus.failing_mark = Some(bus.mark_calls + 2);
    let done = sink.try_resident_compute_dispatch(&dispatch, &mut computer.dispatches, bus);
    assert!(done.is_err());
    assert_eq!(bus.producer_ranges.len(), 0);
    assert_eq!(sink.land_handle().dirty_surface_count(), 0);
    computer.run_beside(&dispatch);
    assert_eq!(computer.scene.bus.producer_ranges.len(), 2);
    let _ = landed(&mut computer.scene, 1);
    computer.finish();
}

#[test]
fn a_program_waits_for_an_image_that_takes_the_place_of_others() {
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.paint(block_surface(TEXTURE, SIDE, SIDE, 0), 0, RED);
    let sink = &scene.sink;
    let there = sink.image.mirror.list();
    let small = &there.iter().next().unwrap().key;
    let mut large = small.clone();
    assert!(sink.image.has_room_for([small]));
    (large.width, large.height, large.depth) = (0x1000, 0x1000, 0x1000);
    assert!(!sink.image.has_room_for([&large]));
    let format = ash::vk::Format::R8G8B8A8_UNORM;
    assert_eq!(
        drawn_snapshot(&large, 1, format, true).footprint_bytes,
        4 << 36
    );
    scene.finish();
}

#[test]
fn a_list_of_surfaces_is_current_also_with_work_on_its_way() {
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    let surface = block_surface(TEXTURE, SIDE, SIDE, 0);
    scene.paint(surface, 0, RED);
    let target = scene.sink.image.compute_dummy_target;
    let Scene { sink, bus, .. } = &mut scene;
    sink.land_handle().land_all_dirty_surfaces(bus).unwrap();
    let known = sink.image.query_resident_surfaces(&target).unwrap();
    let go_on = stop_worker(sink, Duration::from_millis(50));
    // A landing of another thread ends before the worker gives the list.
    let (reply, _answer) = mpsc::sync_channel(1);
    let landing = WorkerMsg::MarkSurfaceClean {
        image_id: known.iter().next().unwrap().image_id,
        expected_producer_gen: 0,
        fresh_page_stamps: Arc::from([]),
        fresh_region_write_epoch: None,
        reply,
    };
    sink.image
        .ensure_worker_flushed()
        .unwrap()
        .send(landing)
        .unwrap();
    sink.image.cached_mirror_epoch = 0;
    let before = sink.image.mirror_epoch.load(Ordering::Acquire);
    let list = sink.image.query_resident_surfaces(&target).unwrap();
    drop(go_on);
    let epoch = sink.image.mirror_epoch.load(Ordering::Acquire);
    assert_ne!(epoch, before);
    assert_eq!(sink.image.cached_mirror_epoch, epoch);
    assert!(sink.image.mirror.surfaces(&list).are_current());
    let now = [&sink.image.topology_epoch, &sink.image.land_epoch]
        .map(|epoch| epoch.load(Ordering::Acquire));
    assert_eq!([sink.image.listed.topology, sink.image.listed.land], now);
    assert_eq!(list.len(), 1);
    scene.finish();
}

/// The header of a buffer texture of `texels` texels at `address`.
fn buffer_of_texels(address: u64, texels: u32) -> [u32; 8] {
    let mut header = make_tic_a8b8g8r8(address, texels, 1, false, 0, 6);
    header[2] &= 0xFFFF;
    header
}

#[test]
fn a_program_reads_as_integers_the_texels_that_it_writes_as_colors() {
    // Both use the texel in register four, of the header that the fourth word names.
    const TEXEL: u64 = (1 << 51) | (4 << 36) | (1 << 33) | PRED_PT | (4 << 8);
    const STORE_TEXEL_R0: u64 = (0xEB20 << 48) | (0xF << 20) | TEXEL;
    const LOAD_BITS_R5: u64 = (0xEB00 << 48) | (1 << 52) | (4 << 20) | TEXEL | 5;
    let mut computer = Computer::new();
    computer.scene.bus.cpu_write(TEXTURE, &[7; 80 * 4]);
    let mut before = [7; 4].to_vec();
    // The second place is not one where a storage buffer can start.
    for (color, first) in [
        (RED, 0),
        (GREEN, 0),
        (BLUE, 0),
        (RED, 16 + 4),
        (BLUE, 16 + 4),
    ] {
        let first = TEXTURE + first;
        let header = buffer_of_texels(first, 64);
        if color == RED {
            before = computer.scene.bus.inner.read_bytes(first + 8, 4);
        }
        let registers = (0..).zip(color.map(f32::to_bits)).chain([(4, 2)]);
        let mut code: Vec<_> = registers.map(|(r, value)| enc_mov32i(r, value)).collect();
        code.extend([LOAD_BITS_R5, STORE_TEXEL_R0]);
        code.push((0xEF95 << 48) | PRED_PT | (255 << 8) | 8); // ldc.b64 r8, c0[0]
        code.push((0xEEDC << 48) | (1 << 45) | PRED_PT | (8 << 8) | 5); // stg.e.u32 r5, [r8]
        code.push(enc_exit());
        let dispatch = computer.program(&code, header);
        let Scene { sink, bus, .. } = &mut computer.scene;
        let done = sink.try_resident_compute_dispatch(&dispatch, &mut computer.dispatches, bus);
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error());
        sink.flush_dirty_ssbos(bus).unwrap();
        assert_eq!(bus.inner.read_bytes(RESULT, 4), before);
        before = bytes_of(color).to_vec();
        assert_eq!(bus.inner.read_bytes(first + 8, 4), before);
    }
    computer.finish();
}

#[test]
fn the_texels_that_a_program_writes_to_a_buffer_stay_on_the_card_for_programs_and_draws() {
    const TEXELS: u32 = 64;
    const DRAWN: u64 = RESULT + 0x800;
    const ELSEWHERE: u64 = 0x0080_0000;
    // The texel in register four, of the header that the fourth word of the arguments names.
    const STORE_TEXEL_R0: u64 =
        (0xEB20 << 48) | (1 << 51) | (4 << 36) | (1 << 33) | (0xF << 20) | PRED_PT | (4 << 8);
    const FETCH_TEXEL_R0: u64 =
        (0xDC00 << 48) | (7 << 51) | (4 << 36) | (0xF << 31) | (0xFF << 20) | PRED_PT | (4 << 8);
    let load_r8 = |slot: u64| (0xEF95 << 48) | (slot * 8) << 20 | PRED_PT | (255 << 8) | 8;
    let store_at_r8 = |register: u64, offset: u64| {
        (0xEEDC << 48) | (1 << 45) | PRED_PT | offset << 20 | (8 << 8) | register
    };
    let header = buffer_of_texels(TEXTURE, TEXELS);
    let mut computer = Computer::new();
    let bus = &mut computer.scene.bus;
    bus.cpu_write(TEXTURE, &[7; TEXELS as usize * 4]);
    bus.inner.map_zero(ELSEWHERE, 0x1000);
    bus.counted = TEXTURE..TEXTURE + 4 * u64::from(TEXELS);

    // Shows the texel at the first pointer of the arguments.
    let mut fetch = vec![enc_mov32i(4, 2), FETCH_TEXEL_R0, load_r8(0)];
    fetch.extend((0..4).map(|component| store_at_r8(component, component * 4)));
    let mut draws = draw_without_targets(bus, 0x0054_0000, fetch.clone(), &[DRAWN, 0, 0]);
    // A draw that writes orders all of its stages. This one only reads.
    let looks = [&fetch[..2], &[enc_ast(0, 0x70, 0)]].concat();
    let mut looks = draw_without_targets(bus, 0x0056_0000, looks, &[DRAWN, 0, 0]);
    let pool = |at| Maxwell3dDescriptorPool {
        address: GpuVAddr::new(at),
        limit: 0,
    };
    for draw in [&mut draws, &mut looks] {
        (draw.tic_pool, draw.tsc_pool) = (pool(HEADERS), pool(SAMPLERS));
    }
    let reads = [fetch, vec![enc_exit()]].concat();
    // The first texel is written as a storage buffer over the same memory when it has a `number`.
    let writes = |color: [f32; 4], number: Option<u32>| {
        let registers = (0..).zip(color.map(f32::to_bits)).chain([(4, 2)]);
        let mut code: Vec<_> = registers.map(|(r, value)| enc_mov32i(r, value)).collect();
        code.push(STORE_TEXEL_R0);
        if let Some(number) = number {
            code.extend([load_r8(1), enc_mov32i(5, number), store_at_r8(5, 0)]);
        }
        code.push(enc_exit());
        code
    };
    let run = |computer: &mut Computer, program: &[u64], second_pointer: u64| {
        let dispatch = computer.program(program, header);
        let Scene { sink, bus, .. } = &mut computer.scene;
        bus.cpu_write(ARGUMENTS + 8, &second_pointer.to_le_bytes());
        let done = sink.try_resident_compute_dispatch(&dispatch, &mut computer.dispatches, bus);
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error());
        let unsent = sink.image.pending_async.count.load(Ordering::Relaxed);
        assert_ne!(unsent, 0, "it does not wait for the worker");
    };

    let mut first_texel = [7; 4];
    let rounds = [Some(1), None, Some(2), None];
    for (number, colors) in rounds
        .into_iter()
        .zip([[RED, GREEN, BLUE], [BLUE, RED, GREEN]].repeat(2))
    {
        // The validation layer reports accesses that nothing orders.
        run(&mut computer, &writes(colors[0], number), TEXTURE);
        let before = computer.scene.bus.counted_reads;
        run(&mut computer, &reads, TEXTURE);
        run(&mut computer, &writes(colors[1], number), TEXTURE);
        let Scene { sink, bus, .. } = &mut computer.scene;
        sink.draw(&draws, bus).unwrap();
        sink.draw(&looks, bus).unwrap();
        run(&mut computer, &writes(colors[2], number), TEXTURE);

        let Scene { sink, bus, .. } = &mut computer.scene;
        assert_eq!(bus.counted_reads, before);
        sink.flush_dirty_ssbos(bus).unwrap();
        let bytes = |color: [f32; 4]| color.map(f32::to_le_bytes).concat();
        assert_eq!(bus.inner.read_bytes(RESULT, 16), bytes(colors[0]));
        assert_eq!(bus.inner.read_bytes(DRAWN, 16), bytes(colors[1]));
        first_texel = number.map_or(first_texel, u32::to_le_bytes);
        let mut texels = [7; TEXELS as usize * 4];
        texels[..4].copy_from_slice(&first_texel);
        texels[8..12].copy_from_slice(&bytes_of(colors[2]));
        assert_eq!(bus.inner.read_bytes(TEXTURE, texels.len()), texels);
    }
    let perf = computer.dispatches.perf_mut();
    let waits = perf.sync_wr_simg_dispatches + perf.sync_wr_ssbo_dispatches;
    assert_eq!((waits, perf.sync_other_dispatches), (0, 0));

    // Writes what memory has, so landing it changes nothing that a kept answer would look at.
    run(&mut computer, &writes(GREEN, None), TEXTURE);
    let Scene { sink, bus, .. } = &mut computer.scene;
    for _ in 0..2 {
        sink.draw(&draws, bus).unwrap();
    }
    sink.flush_dirty_ssbos(bus).unwrap();
    sink.data.ssbo_content_cache.budget = CacheBudget {
        expected: 0,
        minimum: 0,
    };
    let clears = [load_r8(1), store_at_r8(255, 0), enc_exit()];
    run(&mut computer, &clears, ELSEWHERE);
    let Scene { sink, bus, .. } = &mut computer.scene;
    bus.cpu_write(DRAWN, &[0; 16]);
    sink.draw(&draws, bus).unwrap();
    sink.flush_dirty_ssbos(bus).unwrap();
    let green = GREEN.map(f32::to_le_bytes).concat();
    assert_eq!(bus.inner.read_bytes(DRAWN, 16), green);
    computer.finish();
}

#[test]
fn a_view_of_written_texels_starts_where_the_device_can_start_one() {
    const STORE_TEXEL_R0: u64 =
        (0xEB20 << 48) | (1 << 51) | (4 << 36) | (1 << 33) | (0xF << 20) | PRED_PT | (4 << 8);
    let mut computer = Computer::new();
    computer.scene.bus.cpu_write(TEXTURE, &[7; 256]);
    let program = [enc_mov32i(4, 0), STORE_TEXEL_R0, enc_exit()];
    let dispatch = computer.program(&program, buffer_of_texels(TEXTURE, 64));
    let Scene { sink, bus, .. } = &mut computer.scene;
    let done = sink.try_resident_compute_dispatch(&dispatch, &mut computer.dispatches, bus);
    assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error());
    let mut texels = |header: [u32; 8], texel_align| {
        let mut written = WrittenBuffers {
            dirty_ssbos: &sink.data.dirty_ssbos,
            dirty_surfaces: &sink.image.dirty_surfaces,
            op_seq: u64::MAX,
            texel_align,
        };
        let window = written.texels(&TicDescriptor::decode(header).unwrap(), bus);
        window.map(|window| (window.offset, window.len))
    };
    assert_eq!(
        texels(buffer_of_texels(TEXTURE + 16, 8), 16),
        Some((16, 32))
    );
    assert_eq!(texels(buffer_of_texels(TEXTURE + 16, 8), 64), None);
    let image = make_tic_a8b8g8r8(TEXTURE, 8, 8, false, 32, 1);
    assert_eq!(texels(image, 1), None);
    computer.finish();
}

/// What is beside the surfaces is only in guest memory, where the guest may write to it.
#[test]
fn a_program_reads_a_texture_that_surfaces_and_memory_have_in_pieces() {
    // In the first surface, in memory, in the second surface and in memory again.
    const PLACES: [[u16; 2]; 4] = [[3, 9], [40, 18], [70, 40], [70, 50]];
    let pieces = [
        block_surface(TEXTURE, 64, 16, 1),
        block_surface(TEXTURE + 0x3000, 128, 16, 0),
    ];
    let header = header_of(TEXTURE, (100, 60), 1, 0x08, 2);
    let read = ["image_alias=land", "image_alias=gpu"].map(|policy| {
        let scene = Scene::with_policy(GpuResidencyMode::Resident, policy);
        let mut computer = Computer::beside(scene);
        computer.scene.bus.cpu_write(TEXTURE, &noise(5, 0x7000));
        computer.scene.paint(pieces[0], 0, RED);
        computer.scene.paint(pieces[1], 0, BLUE);
        let mut read = Vec::new();
        for step in 0..3 {
            match step {
                1 => (computer.scene.bus).cpu_write(TEXTURE + 0x1000, &noise(6, 0x2000)),
                2 => computer.scene.paint(pieces[1], 0, GREEN),
                _ => {}
            }
            let before = computer.scene.bus.land_calls;
            for [x, y] in PLACES {
                let at = [(x, 100.0), (y, 60.0)].map(|(at, size)| (f32::from(at) / size).to_bits());
                let dispatch = computer.reader(header, PLAIN, &at);
                read.push(computer.result_beside(&dispatch));
            }
            let landings = computer.scene.bus.land_calls - before;
            assert!(landings == 0 || policy == "image_alias=land", "step {step}");
        }
        computer.finish();
        read
    });
    let [through_memory, on_gpu] = read;
    assert_eq!(on_gpu, through_memory);
    let steps = on_gpu.as_chunks::<4>().0;
    for (step, second) in steps.iter().zip([BLUE, BLUE, GREEN]) {
        assert_eq!((step[0], step[2]), (RED, second));
        assert_ne!(step[1], step[3], "both pieces of memory are noise");
    }
    assert_ne!(steps[0][1], steps[1][1], "the guest wrote there");
    assert_eq!(steps[0][3], steps[1][3], "and not there");
}

#[test]
fn inline_zero_overlay_then_compute_increment_lands_gpu_value_on_bus_read() {
    use viberden_gpu_core::maxwell::GpuMemoryBus as _;
    use viberden_types::ByteLen;

    const LDG_R0_R8: u64 = (0xEED4_u64 << 48) | (1_u64 << 45) | PRED_PT | (8_u64 << 8);
    const IADD_R0_R0_R1: u64 = (0x5C10_u64 << 48) | PRED_PT | (1_u64 << 20);

    let write_42 = [LOAD_R8, enc_mov32i(0, 42), store_at_r8(0), enc_exit()];
    let increment = [
        LOAD_R8,
        LDG_R0_R8,
        enc_mov32i(1, 1),
        IADD_R0_R0_R1,
        store_at_r8(0),
        enc_exit(),
    ];
    let dummy_header = buffer_of_texels(TEXTURE, 4);

    let mut computer = Computer::new();
    let mut phys_ranges = Vec::new();
    computer
        .scene
        .bus
        .resolve_gpu_physical_ranges(GpuVAddr::new(RESULT), ByteLen::new(4), &mut phys_ranges)
        .unwrap();
    let &[(pa, 4)] = phys_ranges.as_slice() else {
        panic!("expected single 4-byte physical range, got {phys_ranges:?}");
    };

    // Round 1: bus `read_gpu` triggers `readback_dirty_ssbo_records` while the compute dispatch
    // carrying the overlay `Patch` is still queued (unacked) in `pending_async`.
    let seed_dispatch = computer.program(&write_42, dummy_header);
    {
        let Scene { sink, bus, .. } = &mut computer.scene;
        assert_eq!(
            sink.try_resident_compute_dispatch(&seed_dispatch, &mut computer.dispatches, bus),
            Ok(true),
            "{:?}",
            sink.last_vk_error()
        );
        assert!(
            sink.land_handle()
                .try_overlay_cpu_writes(&[(pa, &0_u32.to_le_bytes())]),
            "inline zero must record as overlay on GPU-dirty RESULT"
        );
        bus.cpu_write(RESULT, &0_u32.to_le_bytes());
    }
    let inc_dispatch = computer.program(&increment, dummy_header);
    {
        let Scene { sink, bus, .. } = &mut computer.scene;
        assert_eq!(
            sink.try_resident_compute_dispatch(&inc_dispatch, &mut computer.dispatches, bus),
            Ok(true),
            "{:?}",
            sink.last_vk_error()
        );
        assert_ne!(
            sink.image.pending_async.count.load(Ordering::Relaxed),
            0,
            "dispatch carrying overlay Patch must still be queued before bus read"
        );
        let landed = sink
            .land_handle()
            .readback_overlapping_dirty_ssbos_exact("test", &[(pa, 4)])
            .unwrap();
        assert_eq!(landed.entries.len(), 1);
        for entry in &landed.entries {
            for (offset, bytes) in &entry.spans {
                bus.cpu_write(entry.entry_base.saturating_add(*offset as u64), bytes);
            }
        }
        drop(landed);
        let mut out = [0_u8; 4];
        bus.read_gpu(GpuVAddr::new(RESULT), &mut out).unwrap();
        assert_eq!(
            u32::from_le_bytes(out),
            1,
            "requested landing must keep GPU increment (1) instead of overwriting with old zero overlay"
        );
    }

    // Round 2: same sequence landed via `flush_dirty_ssbos`.
    let seed_dispatch = computer.program(&write_42, dummy_header);
    {
        let Scene { sink, bus, .. } = &mut computer.scene;
        assert_eq!(
            sink.try_resident_compute_dispatch(&seed_dispatch, &mut computer.dispatches, bus),
            Ok(true),
            "{:?}",
            sink.last_vk_error()
        );
        assert!(
            sink.land_handle()
                .try_overlay_cpu_writes(&[(pa, &0_u32.to_le_bytes())]),
            "inline zero must record as overlay on GPU-dirty RESULT (round 2)"
        );
        bus.cpu_write(RESULT, &0_u32.to_le_bytes());
    }
    let inc_dispatch = computer.program(&increment, dummy_header);
    {
        let Scene { sink, bus, .. } = &mut computer.scene;
        assert_eq!(
            sink.try_resident_compute_dispatch(&inc_dispatch, &mut computer.dispatches, bus),
            Ok(true),
            "{:?}",
            sink.last_vk_error()
        );
        assert_ne!(
            sink.image.pending_async.count.load(Ordering::Relaxed),
            0,
            "dispatch carrying overlay Patch must still be queued before flush_dirty_ssbos"
        );
        sink.flush_dirty_ssbos(bus).unwrap();
        let mut out = [0_u8; 4];
        bus.read_gpu(GpuVAddr::new(RESULT), &mut out).unwrap();
        assert_eq!(
            u32::from_le_bytes(out),
            1,
            "flush_dirty_ssbos must keep GPU increment (1) instead of overwriting with old zero overlay"
        );
    }

    computer.finish();
}

#[test]
fn an_early_land_keeps_an_inline_zero_that_the_worker_does_not_have_yet() {
    use viberden_gpu_core::maxwell::GpuMemoryBus as _;
    use viberden_types::ByteLen;

    const LDG_R0_R8: u64 = (0xEED4_u64 << 48) | (1_u64 << 45) | PRED_PT | (8_u64 << 8);

    let write_42 = [LOAD_R8, enc_mov32i(0, 42), store_at_r8(0), enc_exit()];
    let read_only = [LOAD_R8, LDG_R0_R8, enc_exit()];
    let dummy_header = buffer_of_texels(TEXTURE, 4);
    let all = [(0, u64::MAX)];

    let mut computer = Computer::new();
    let mut phys_ranges = Vec::new();
    computer
        .scene
        .bus
        .resolve_gpu_physical_ranges(GpuVAddr::new(RESULT), ByteLen::new(4), &mut phys_ranges)
        .unwrap();
    let &[(pa, 4)] = phys_ranges.as_slice() else {
        panic!("expected single 4-byte physical range, got {phys_ranges:?}");
    };

    let seed_dispatch = computer.program(&write_42, dummy_header);
    let (cid, write_seq) = {
        let Scene { sink, bus, .. } = &mut computer.scene;
        assert_eq!(
            sink.try_resident_compute_dispatch(&seed_dispatch, &mut computer.dispatches, bus),
            Ok(true),
            "{:?}",
            sink.last_vk_error()
        );
        let (cid, write_seq) = {
            let guard = sink.data.dirty_ssbos.records();
            let rec = guard.iter().next().expect("dirty record for RESULT");
            (rec.content_id, rec.write_seq)
        };
        assert!(
            sink.land_handle()
                .try_overlay_cpu_writes(&[(pa, &0_u32.to_le_bytes())]),
            "inline zero must record as overlay on GPU-dirty RESULT"
        );
        bus.cpu_write(RESULT, &0_u32.to_le_bytes());
        (cid, write_seq)
    };

    let ro_dispatch = computer.program(&read_only, dummy_header);
    {
        let Scene { sink, bus, .. } = &mut computer.scene;
        assert_eq!(
            sink.try_resident_compute_dispatch(&ro_dispatch, &mut computer.dispatches, bus),
            Ok(true),
            "{:?}",
            sink.last_vk_error()
        );
        assert_ne!(
            sink.image.pending_async.count.load(Ordering::Relaxed),
            0,
            "read-only dispatch carrying overlay Patch must still be queued"
        );
        assert!(
            !sink.data.dirty_ssbos.has_pending_overlays(),
            "read-only dispatch must have taken pending_overlays"
        );
        assert_eq!(
            sink.data.dirty_ssbos.records().get(cid).unwrap().write_seq,
            write_seq,
            "read-only dispatch must not advance write_seq"
        );
        let early = |sink: &VkMaxwell3dSink| {
            let records = &sink.data.dirty_ssbos;
            let target = records
                .begin_early_land(cid, write_seq, &all, &[])
                .expect("nobody wrote to the buffer since");
            records.finish_early_land(cid, write_seq, &all, false);
            target.masked_overlays
        };
        // The copy would be of the bytes from before the zero, which only memory has by now.
        assert_eq!(early(sink), [(0, 4)]);

        sink.flush_pending_batch().unwrap();
        assert_eq!(early(sink), [], "the worker put the zero in the buffer");
        sink.flush_dirty_ssbos(bus).unwrap();

        let mut out = [0_u8; 4];
        bus.read_gpu(GpuVAddr::new(RESULT), &mut out).unwrap();
        assert_eq!(
            u32::from_le_bytes(out),
            0,
            "guest memory must keep CPU zero overlay after patch delivery and landing"
        );
    }

    computer.finish();
}

#[test]
fn rejected_compute_still_flushes_pending_ssbo_updates_and_overlay_patch_rule7() {
    use viberden_gpu_core::maxwell::GpuMemoryBus as _;
    use viberden_types::ByteLen;

    let write_42 = [LOAD_R8, enc_mov32i(0, 42), store_at_r8(0), enc_exit()];
    // Writes BOTH to RESULT via SSBO (binding 0 -> takes overlay Patch in Data phase) AND to a
    // 2D storage image aliased onto RESULT (rejected in ImageStage alias check -> Rule 7).
    let aliased_store = [
        LOAD_R8,
        enc_mov32i(0, 777),
        store_at_r8(0),
        enc_mov32i(4, 0),
        enc_mov32i(5, 0),
        store_color(4),
        enc_exit(),
    ];
    let dummy_header = buffer_of_texels(TEXTURE, 4);
    let aliased_img_header = header_of(RESULT, (64, 16), 1, 0x08, 2);

    let mut computer = Computer::new();
    let mut phys_ranges = Vec::new();
    computer
        .scene
        .bus
        .resolve_gpu_physical_ranges(GpuVAddr::new(RESULT), ByteLen::new(4), &mut phys_ranges)
        .unwrap();
    let &[(pa, 4)] = phys_ranges.as_slice() else {
        panic!("expected single 4-byte physical range, got {phys_ranges:?}");
    };

    // 1) Make RESULT GPU-dirty with value 42.
    let seed = computer.program(&write_42, dummy_header);
    {
        let Scene { sink, bus, .. } = &mut computer.scene;
        assert_eq!(
            sink.try_resident_compute_dispatch(&seed, &mut computer.dispatches, bus),
            Ok(true),
            "{:?}",
            sink.last_vk_error()
        );
        // 2) Record an inline overlay writing 99 to RESULT.
        assert!(
            sink.land_handle()
                .try_overlay_cpu_writes(&[(pa, &99_u32.to_le_bytes())]),
            "inline overlay must record on GPU-dirty RESULT"
        );
        bus.cpu_write(RESULT, &99_u32.to_le_bytes());
    }

    // 3) Dispatch aliased compute: Data phase takes overlay 99 into `ssbo_updates` (Patch), then
    //    ImageStage rejects due to writable SSBO/storage-image alias -> Rule 7 must still send
    //    `ApplyBufferUpdates` so the worker applies and acknowledges Patch(99).
    let bad = computer.program(&aliased_store, aliased_img_header);
    {
        let Scene { sink, bus, .. } = &mut computer.scene;
        let res = sink.try_resident_compute_dispatch(&bad, &mut computer.dispatches, bus);
        assert!(
            res.is_err(),
            "aliased SSBO + writable storage image must fail in ImageStage, got {res:?}"
        );
        // Flush and read back: RAM must observe 99 (from the delivered Patch), NOT stale 42 or 777.
        sink.flush_dirty_ssbos(bus).unwrap();
        let mut out = [0_u8; 4];
        bus.read_gpu(GpuVAddr::new(RESULT), &mut out).unwrap();
        assert_eq!(
            u32::from_le_bytes(out),
            99,
            "Rule 7 ApplyBufferUpdates must deliver overlay Patch (99) even when ImageStage rejects"
        );
        assert_eq!(
            sink.early_land_blocked_in_flight_overlay(),
            0,
            "overlay Patch must be acknowledged by ApplyBufferUpdates"
        );
    }

    computer.finish();
}
