//! Compute programs that run beside the draws, on what those left on the card.

use viberden_gpu_core::maxwell::GpuMemoryReader;
use viberden_gpu_core::{KeplerComputeDispatchSnapshot, KeplerComputeSink as _};
use viberden_policy::GpuResidencyMode;
use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_types::GpuVAddr;

use super::drawn_textures::{
    ARRAY, GREEN, HEADERS, PLAIN, RED, SAMPLERS, SIDE, Scene, TEXTURE, bytes_of,
};
use super::{PRED_PT, ResidentTestBus, enc_exit, enc_mov32i, make_tic_a8b8g8r8, make_tsc};
use crate::kepler_compute_sink::{
    VkKeplerComputeSink, VkKeplerComputeSinkConfig, tests::sample_qmd,
};

const PROGRAM: u64 = 0x0050_0000;
const ARGUMENTS: u64 = 0x0051_0000;
const RESULT: u64 = 0x0052_0000;

/// A renderer with a compute program that tells the colour of a texture.
struct Computer {
    scene: Scene,
    dispatches: VkKeplerComputeSink,
    /// Reads of the counted memory for the programs that run beside the draws.
    reads: u64,
}

impl Computer {
    fn new() -> Self {
        let mut scene = Scene::new(GpuResidencyMode::Resident);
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
        let bus = &mut self.scene.bus;
        bus.cpu_write(PROGRAM, &pack_bundles(&program));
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
        let dispatch = KeplerComputeDispatchSnapshot {
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(PROGRAM),
            qmd,
            tex_header_pool: pool(HEADERS),
            tex_sampler_pool: pool(SAMPLERS),
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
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

    fn finish(self) {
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
