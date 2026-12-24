//! Compute programs that run beside the draws, on what those left on the card.

use viberden_gpu_core::maxwell::{GpuMemoryReader, Maxwell3dDrawSink as _};
use viberden_gpu_core::{KeplerComputeDispatchSnapshot, KeplerComputeSink as _};
use viberden_policy::GpuResidencyMode;
use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_types::GpuVAddr;

use super::super::VkMaxwell3dSink;
use super::drawn_textures::{
    ARRAY, GREEN, HEADERS, PLAIN, RED, SAMPLERS, SIDE, Scene, TEXTURE, bytes_of,
};
use super::written_ssbos::draw_without_targets;
use super::{PRED_PT, ResidentTestBus, enc_ast, enc_exit, enc_mov32i, make_tic_a8b8g8r8, make_tsc};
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

    /// Stores `color` at `coordinates` of the image of `header`, beside the draws.
    pub(super) fn store(&mut self, header: [u32; 8], coordinates: &[u32; 2], color: [f32; 4]) {
        const SUST_2D: u64 =
            (0xEB20 << 48) | (1 << 51) | (4 << 36) | (3 << 33) | (0xF << 20) | PRED_PT | (4 << 8);
        let registers = color.map(f32::to_bits).into_iter().chain(*coordinates);
        let mut program: Vec<u64> = (0..)
            .zip(registers)
            .map(|(register, value)| enc_mov32i(register, value))
            .collect();
        program.extend([SUST_2D, enc_exit()]);
        let dispatch = self.program(&program, header);
        let Scene { sink, bus, .. } = &mut self.scene;
        let done = sink.try_resident_compute_dispatch(&dispatch, &mut self.dispatches, bus);
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error);
    }

    /// What a program reads at `coordinates` of the texture of `header`, seen as `kind`.
    fn read(&mut self, header: [u32; 8], kind: u64, coordinates: &[u32]) -> [f32; 4] {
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
        let dispatch = self.program(&program, header);
        let bus = &mut self.scene.bus;
        let read = |bus: &mut ResidentTestBus| {
            let mut bytes = [0; 16];
            bus.read_gpu(GpuVAddr::new(RESULT), &mut bytes).unwrap();
            [0, 4, 8, 12].map(|at| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()))
        };
        self.dispatches.dispatch(&dispatch, bus).unwrap();
        let exact = read(bus);
        bus.cpu_write(RESULT, &[0; 16]);
        let before = bus.counted_reads;
        let sink = &mut self.scene.sink;
        let done = sink.try_resident_compute_dispatch(&dispatch, &mut self.dispatches, bus);
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error);
        self.reads += bus.counted_reads - before;
        sink.flush_dirty_ssbos(bus).unwrap();
        assert_eq!(read(bus), exact, "the two ways of running a program agree");
        exact
    }

    pub(super) fn finish(self) {
        let report = self.dispatches.finish().unwrap();
        assert_eq!((report.error_count, report.warning_count), (0, 0));
        self.scene.finish();
    }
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
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error);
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
    let load = |to: u8, slot: u64| {
        (0xEF95 << 48) | (slot * 8) << 20 | PRED_PT | (255 << 8) | u64::from(to)
    };
    const LOAD_R4_AT_R0: u64 = (0xEED4 << 48) | (1 << 45) | PRED_PT | 4;
    const STORE_R4_AT_R8: u64 = (0xEEDC << 48) | (1 << 45) | PRED_PT | (8 << 8) | 4;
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
        assert_eq!(done, Ok(true), "{:?}", sink.last_vk_error);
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
    computer.finish();
}
