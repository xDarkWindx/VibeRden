//! Textures that the GPU drew, sampled without a trip through guest memory.

use std::cell::RefCell;
use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{
    BlockLinearSurfaceDesc, GpuExecError, GpuMemoryBus, GpuMemoryReader, block_linear_byte_offset,
    block_linear_footprint_bytes,
};
use viberden_gpu_core::maxwell::{
    Maxwell3dClearSnapshot, Maxwell3dConstBufferBinding, Maxwell3dDescriptorPool,
    Maxwell3dDrawSink, Maxwell3dDrawSnapshot, Maxwell3dRenderTarget,
    Maxwell3dScissor as CoreScissor, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
    Maxwell3dVertexAttrib, Maxwell3dVertexStream, Maxwell3dWindowOrigin, Maxwell3dZetaTarget,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::{MaxwellRtFormat, MaxwellZetaFormat, TicDescriptor};
use viberden_policy::{GpuResidencyMode, PolicySet};
use viberden_shader::{MaxwellHeader, PixelImap, TexTarget};
use viberden_types::{ByteLen, GpuVAddr};

use super::super::bindless_heap::heap_tic_target;
use super::super::target_layers::read_rt_layers;
use super::super::tic::compute_block_linear_mip_layout_stack;
use super::super::{BIND_GROUP_STAGE_FRAGMENT, VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::draw::setup_texs_depth_blend_bus;
use super::hand_over::noise;
use super::{
    ResidentTestBus, build_shader_stream, enc_ald, enc_ast, enc_exit, enc_ipa, enc_ldc_b32,
    enc_mov32i, enc_texs_rgba_2d, encode_f32s, make_tic_a8b8g8r8, make_tsc, sample_draw_snapshot,
};

pub(super) const TARGET: u64 = 0x0032_0000;
pub(super) const TEXTURE: u64 = 0x0040_0000;
pub(super) const HEADERS: u64 = 0x0023_0000;
pub(super) const SAMPLERS: u64 = 0x0024_0000;
pub(super) const CONSTANTS: u64 = 0x0022_0000;
const VERTICES: u64 = 0x0020_0000;
pub(super) const PROGRAMS: u64 = 0x0011_0000;
const COLORS: u64 = 0x0026_0000;
pub(super) const SIDE: u32 = 16;

/// Kinds of texture in a TEX instruction.
pub(super) const PLAIN: u64 = 0b010;
pub(super) const ARRAY: u64 = 0b011;
pub(super) const LINE: u64 = 0;
pub(super) const CUBE: u64 = 0b110;
const CUBE_ARRAY: u64 = 0b111;
/// Directions along which a cube shows its faces, in the order of its layers.
pub(super) const SIDES: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
];

pub(super) const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
pub(super) const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
pub(super) const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// A surface of `width` x `height` texels in blocks of `1 << block_height_log2` rows of GOBs.
pub(super) fn block_surface(
    at: u64,
    width: u32,
    height: u32,
    block_height_log2: u8,
) -> Maxwell3dRenderTarget {
    let len = block_linear_footprint_bytes(width * 4, height, 1, block_height_log2, 0).unwrap();
    Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(at),
        width,
        height,
        depth: 1,
        format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
        layout: Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2: 0,
        },
        range: GpuVAddrRange::new(GpuVAddr::new(at), len).unwrap(),
    }
}

/// One renderer with a program that shows one texture at a time.
pub(super) struct Scene {
    pub(super) bus: ResidentTestBus,
    pub(super) sink: VkMaxwell3dSink,
    pub(super) show: Maxwell3dDrawSnapshot,
}

impl Scene {
    pub(super) fn new(residency_mode: GpuResidencyMode) -> Self {
        Self::with_policy(residency_mode, "image_alias=land")
    }

    pub(super) fn with_policy(residency_mode: GpuResidencyMode, policy: &str) -> Self {
        let policies = PolicySet::resolve(&[], Some(policy));
        assert!(policies.problems.is_empty(), "{:?}", policies.problems);
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        let (vertices, _) = setup_texs_depth_blend_bus(&mut bus.inner, SIDE, SIDE);
        let vertices = u64::try_from(vertices).unwrap();
        bus.inner.map_zero(TARGET, 0x1000);
        bus.inner.map_zero(TEXTURE, 0x1_0000);
        bus.inner.write_words(CONSTANTS, &[0]);

        let target = Maxwell3dRenderTarget {
            width: SIDE * 4,
            layout: Maxwell3dSurfaceLayout::Linear,
            ..block_surface(TARGET, SIDE, SIDE, 0)
        };
        let mut show = sample_draw_snapshot(target);
        show.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
        show.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
        show.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(CONSTANTS),
            size: 16,
        });
        show.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(VERTICES),
            limit: GpuVAddr::new(VERTICES + vertices - 1),
            stride: 0x18,
            divisor: 0,
            instanced: false,
            range: GpuVAddrRange::new(GpuVAddr::new(VERTICES), ByteLen::new(vertices)).unwrap(),
        }];
        let attribute = |location, offset, size| Maxwell3dVertexAttrib {
            location,
            stream: 0,
            offset,
            format: 7,
            size,
            bgra: false,
            constant: false,
        };
        show.vertex_attribs = vec![attribute(0, 0, 0x01), attribute(1, 16, 0x04)];
        let side = u16::try_from(SIDE).unwrap();
        show.viewport.clip.width = side;
        show.viewport.clip.height = side;
        show.tic_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(HEADERS),
            limit: 0,
        };
        show.tsc_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(SAMPLERS),
            limit: 0,
        };
        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            policies: policies.effective,
            validation: true,
            residency_mode,
            ..VkMaxwell3dSinkConfig::default()
        });
        Self { bus, sink, show }
    }

    /// The program that decides the colours of `show`.
    pub(super) fn set_fragment_program(&mut self, fragment: &[u8]) {
        self.bus.inner.write_bytes(PROGRAMS + 0x800, fragment);
        self.show.fragment_program.gpu_va = GpuVAddr::new(PROGRAMS + 0x800);
    }

    /// Paints the rows from `first_row` of `surface`.
    pub(super) fn paint(
        &mut self,
        surface: Maxwell3dRenderTarget,
        first_row: u32,
        clear_color: [f32; 4],
    ) {
        let clear = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(surface),
            zeta: None,
            clear_color,
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: (first_row > 0).then(|| CoreScissor {
                enabled: true,
                min_x: 0,
                max_x: u16::try_from(surface.width).unwrap(),
                min_y: u16::try_from(first_row).unwrap(),
                max_y: u16::try_from(surface.height).unwrap(),
            }),
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        self.sink.clear(&clear, &mut self.bus).unwrap();
    }

    /// Sets the whole of `surface` to `depth`.
    pub(super) fn paint_depth(&mut self, surface: Maxwell3dZetaTarget, depth: f32) {
        let clear = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: None,
            zeta: Some(surface),
            clear_color: [0.0; 4],
            clear_color_bits: [0; 4],
            clear_depth: depth,
            clear_stencil: 0x5A,
            clear_r: false,
            clear_g: false,
            clear_b: false,
            clear_a: false,
            clear_z: true,
            clear_s: true,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        self.sink.clear(&clear, &mut self.bus).unwrap();
    }

    /// The colour that level `level` of the texture of `header` has at a quarter of its width and
    /// height, and how many times the GPU's work was brought to guest memory for that.
    pub(super) fn sample(&mut self, header: [u32; 8], level: u32) -> ([u8; 4], u64) {
        let landings = self.draw_texture(header, level);
        let mut texel = [0; 4];
        self.bus
            .read_gpu(GpuVAddr::new(TARGET), &mut texel)
            .unwrap();
        (texel, landings)
    }

    /// Draws the texture of `header`, brings the target to guest memory and gives how many times
    /// that was done with the GPU's work before the draw.
    fn draw_texture(&mut self, header: [u32; 8], level: u32) -> u64 {
        let bytes = |words: [u32; 8]| words.map(u32::to_le_bytes).concat();
        // The nearest texel of one level, whatever the size of the triangle.
        let mut sampler = make_tsc(2, 2, 1, 1);
        sampler[1] = (sampler[1] & !(3 << 6)) | (2 << 6);
        sampler[2] = (level << 8) | (level << 20);
        self.bus.cpu_write(HEADERS, &bytes(header));
        self.bus.cpu_write(SAMPLERS, &bytes(sampler));
        let before = self.bus.land_calls;
        self.sink.draw(&self.show, &mut self.bus).unwrap();
        let landings = self.bus.land_calls - before;
        let target = [(self.bus.phys_offset + TARGET, u64::from(SIDE * SIDE * 4))];
        self.sink
            .land_handle()
            .land_overlapping_phys_ranges(&target, &mut self.bus)
            .unwrap();
        landings
    }

    /// Fills each layer of `surface` with one of `colors`, all in one draw.
    pub(super) fn paint_layers(
        &mut self,
        surface: Maxwell3dRenderTarget,
        colors: &[[f32; 4]],
    ) -> Result<(), GpuExecError> {
        let draw = self.draw_of_layers(surface, colors);
        self.sink.draw(&draw, &mut self.bus).map(drop)
    }

    /// A draw whose vertex program sends each instance, with one of `colors`, to a layer.
    pub(super) fn draw_of_layers(
        &mut self,
        surface: Maxwell3dRenderTarget,
        colors: &[[f32; 4]],
    ) -> Maxwell3dDrawSnapshot {
        let vertex = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0xF)], 0xF, &[(0, 0xF)]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_ald(4, 0x90, 3),
                enc_ast(4, 0x80, 3),
                enc_ald(8, 0x2F8, 0),
                enc_ast(8, 0x64, 0),
                enc_exit(),
            ],
        );
        let fragment = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::ScreenLinear; 4])], 0xF, false),
            &[
                enc_ipa(0, 0x20),
                enc_ipa(1, 0x21),
                enc_ipa(2, 0x22),
                enc_ipa(3, 0x23),
                enc_exit(),
            ],
        );
        self.bus.inner.write_bytes(PROGRAMS, &vertex);
        self.bus.inner.write_bytes(PROGRAMS + 0x400, &fragment);
        let bytes = encode_f32s(colors.as_flattened());
        self.bus.cpu_write(COLORS, &bytes);
        let len = u64::try_from(bytes.len()).unwrap();

        let mut draw = self.show.clone();
        draw.rt0 = Some(surface);
        draw.render_targets = vec![Some(surface)];
        draw.vertex_program.gpu_va = GpuVAddr::new(PROGRAMS);
        draw.fragment_program.gpu_va = GpuVAddr::new(PROGRAMS + 0x400);
        draw.vertex_streams.push(Maxwell3dVertexStream {
            index: 1,
            gpu_va: GpuVAddr::new(COLORS),
            limit: GpuVAddr::new(COLORS + len - 1),
            stride: 16,
            divisor: 1,
            instanced: true,
            range: GpuVAddrRange::new(GpuVAddr::new(COLORS), ByteLen::new(len)).unwrap(),
        });
        draw.vertex_attribs[1] = Maxwell3dVertexAttrib {
            stream: 1,
            offset: 0,
            size: 0x01,
            ..draw.vertex_attribs[1]
        };
        draw.instance_count = u32::try_from(colors.len()).unwrap();
        draw.viewport.scale = [8.0, 8.0, 1.0];
        draw.viewport.translate = [8.0, 8.0, 0.0];
        draw
    }

    /// Makes the program that shows a texture read cube `cube` of an array, along `direction`.
    fn show_cube(&mut self, cube: u32, direction: [f32; 3]) {
        let [x, y, z] = direction.map(f32::to_bits);
        self.show_at(CUBE_ARRAY, &[cube, x, y, z]);
    }

    /// Makes the program that shows a texture read it as `kind` at one place, `coordinates`.
    pub(super) fn show_at(&mut self, kind: u64, coordinates: &[u32]) {
        // TEX, with the coordinates from register four on.
        const TEX: u64 = (0xC038 << 48) | (0xF << 31) | (0xFF << 20) | (0b111 << 16) | (4 << 8);
        let mut program: Vec<u64> = (4..)
            .zip(coordinates)
            .map(|(register, &coordinate)| enc_mov32i(register, coordinate))
            .collect();
        program.extend([TEX | (kind << 28), enc_exit()]);
        let header = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        let fragment = build_shader_stream(header, &program);
        self.bus.cpu_write(PROGRAMS + 0x800, &fragment);
        self.show.fragment_program.gpu_va = GpuVAddr::new(PROGRAMS + 0x800);
    }

    /// Makes the program that shows a texture divide its first component, a byte, by 255.
    fn show_byte(&mut self) {
        const ALWAYS: u64 = 7 << 16;
        const I2F_F32_U32: u64 = (0x5CB8 << 48) | (2 << 10) | (2 << 8) | ALWAYS;
        const FMUL32I: u64 = (0x1E << 56) | ALWAYS;
        let scale = u64::from((1.0_f32 / 255.0).to_bits());
        let interpolated = [
            PixelImap::Perspective,
            PixelImap::Perspective,
            PixelImap::Unused,
            PixelImap::Unused,
        ];
        let fragment = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[(0, interpolated)], 0xF, false),
            &[
                enc_ipa(4, 0x20),
                enc_ipa(5, 0x21),
                enc_texs_rgba_2d(0, 2, 4, 5, 0),
                I2F_F32_U32,
                FMUL32I | (scale << 20),
                enc_exit(),
            ],
        );
        self.bus.inner.write_bytes(PROGRAMS + 0x800, &fragment);
        self.show.fragment_program.gpu_va = GpuVAddr::new(PROGRAMS + 0x800);
    }

    /// Makes the program that shows a texture read depth `r` of a volume.
    fn show_depth(&mut self, r: f32) {
        let interpolated = [
            PixelImap::Perspective,
            PixelImap::Perspective,
            PixelImap::Unused,
            PixelImap::Unused,
        ];
        let volume = (enc_texs_rgba_2d(0, 2, 4, 6, 0) & !(0xF << 53)) | (11 << 53);
        let fragment = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[(0, interpolated)], 0xF, false),
            &[
                enc_ipa(4, 0x20),
                enc_ipa(5, 0x21),
                enc_ldc_b32(6, 0, 4),
                volume,
                enc_exit(),
            ],
        );
        self.bus.inner.write_bytes(PROGRAMS + 0x800, &fragment);
        self.show.fragment_program.gpu_va = GpuVAddr::new(PROGRAMS + 0x800);
        self.bus.cpu_write(CONSTANTS + 4, &r.to_le_bytes());
    }

    /// The pixels that guest memory gets of the first `layers` layers of `surface`.
    fn land_layers(&mut self, surface: Maxwell3dRenderTarget, layers: usize) -> Vec<u8> {
        let start = self.bus.phys_offset + surface.address.get();
        self.sink
            .land_handle()
            .land_overlapping_phys_ranges(&[(start, surface.range.len().get())], &mut self.bus)
            .unwrap();
        let layers = u32::try_from(layers).unwrap();
        read_rt_layers(&surface, layers, false, &mut self.bus).unwrap()
    }

    /// Asserts that guest memory gets every layer of `surface` in its colour.
    pub(super) fn assert_layers_land(
        &mut self,
        surface: Maxwell3dRenderTarget,
        colors: &[[f32; 4]],
    ) {
        let pixels = self.land_layers(surface, colors.len());
        let texels = usize::try_from(surface.width * surface.height).unwrap();
        let expected: Vec<u8> = colors
            .iter()
            .flat_map(|&color| bytes_of(color).repeat(texels))
            .collect();
        assert!(pixels == expected, "a layer has another colour");
    }

    pub(super) fn finish(self) {
        assert_eq!(self.sink.finish().unwrap().error_count, 0);
    }
}

pub(super) const fn bytes_of(color: [f32; 4]) -> [u8; 4] {
    let mut bytes = [0; 4];
    let mut i = 0;
    while i < 4 {
        bytes[i] = if color[i] > 0.5 { 255 } else { 0 };
        i += 1;
    }
    bytes
}

#[test]
fn the_session_has_no_more_video_memory_than_the_player_left_it() {
    const LIMIT: u64 = 4 << 30;
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, "vram_limit=4gb");
    scene.paint_layers(faces(), &[RED; 6]).unwrap();
    let bytes = scene.sink.image.device_local_bytes.load(Ordering::Acquire);
    assert!((1..=LIMIT).contains(&bytes), "{bytes}");
    scene.finish();
}

#[test]
fn a_level_that_no_pass_drew_comes_from_memory() {
    const LEVELS: u32 = 3;
    let (layouts, _, _) =
        compute_block_linear_mip_layout_stack(64, 64, 1, 1, 1, 4, 3, 0, 0, false, false, LEVELS)
            .unwrap();
    let level = |i: usize| {
        let l = &layouts[i];
        block_surface(TEXTURE + l.offset, l.width, l.height, l.height_log2)
    };
    let mut header = make_tic_a8b8g8r8(TEXTURE, 64, 64, true, 3, 1);
    header[3] |= (LEVELS - 1) << 28;
    header[7] = (LEVELS - 1) << 4;
    let last = level(2);
    let fill = |color: [f32; 4]| {
        bytes_of(color).repeat(usize::try_from(last.range.len().get() / 4).unwrap())
    };

    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut scene = Scene::new(mode);
        scene.paint(level(0), 0, RED);
        scene.paint(level(1), 0, GREEN);
        scene.bus.cpu_write(last.address.get(), &fill(BLUE));
        for (i, color) in [RED, GREEN, BLUE].into_iter().enumerate() {
            let shown = scene.sample(header, u32::try_from(i).unwrap());
            assert_eq!(shown, (bytes_of(color), 0), "{mode:?} level {i}");
        }
        // What the guest writes there next, and what the GPU does.
        scene.bus.cpu_write(last.address.get(), &fill(GREEN));
        assert_eq!(scene.sample(header, 2), (bytes_of(GREEN), 0), "{mode:?}");
        scene.paint(last, 0, RED);
        assert_eq!(scene.sample(header, 2), (bytes_of(RED), 0), "{mode:?}");
        scene.paint(level(1), 0, BLUE);
        assert_eq!(scene.sample(header, 1), (bytes_of(BLUE), 0), "{mode:?}");
        scene.finish();
    }
}

#[test]
fn a_depth_level_that_no_pass_drew_comes_from_memory() {
    const LEVELS: u32 = 3;
    const FLOATS: u32 = 0x7;
    const UNORMS: u32 = 0x2;
    // Format of the surfaces and of the texture, its components and the texel of depth 0.8.
    let formats: [(u32, u32, u32, &[u8]); 3] = [
        (0x0A, 0x2F, FLOATS, &0.8_f32.to_le_bytes()),
        (0x16, 0x2B, UNORMS, &13_421_772_u32.to_le_bytes()),
        (0x13, 0x3A, UNORMS, &52_428_u16.to_le_bytes()),
    ];
    for (surface_format, texture_format, components, far) in formats {
        let texel_bytes = u32::try_from(far.len()).unwrap();
        let (layouts, _, _) = compute_block_linear_mip_layout_stack(
            64,
            64,
            1,
            1,
            1,
            texel_bytes,
            3,
            0,
            0,
            false,
            false,
            LEVELS,
        )
        .unwrap();
        let level = |i: usize| {
            let l = &layouts[i];
            let at = GpuVAddr::new(TEXTURE + l.offset);
            Maxwell3dZetaTarget {
                layer_stride: 0,
                is_volume: false,
                address: at,
                width: l.width,
                height: l.height,
                depth: 1,
                format: surface_format,
                layout: Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2: l.height_log2,
                    block_depth_log2: 0,
                },
                enabled: true,
                range: GpuVAddrRange::new(at, ByteLen::new(l.footprint)).unwrap(),
            }
        };
        let mut header = make_tic_a8b8g8r8(TEXTURE, 64, 64, true, 3, 1);
        header[0] = texture_format | (header[0] & (0xFFF << 19));
        for component in 0..4 {
            header[0] |= components << (7 + 3 * component);
        }
        header[3] |= (LEVELS - 1) << 28;
        header[7] = (LEVELS - 1) << 4;
        let last = level(2);
        let texels = usize::try_from(last.range.len().get()).unwrap() / far.len();

        for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
            let mut scene = Scene::new(mode);
            scene.paint_depth(level(0), 0.2);
            scene.paint_depth(level(1), 0.4);
            scene.bus.cpu_write(last.address.get(), &far.repeat(texels));
            for (i, red) in [(0, 51), (1, 102), (2, 204), (0, 51)] {
                let ([shown, ..], landings) = scene.sample(header, i);
                assert_eq!(
                    (shown, landings),
                    (red, 0),
                    "{mode:?} format {texture_format:#x} level {i}"
                );
            }
            scene.paint_depth(last, 0.2);
            let ([shown, ..], landings) = scene.sample(header, 2);
            assert_eq!((shown, landings), (51, 0), "{mode:?}");
            scene.finish();
        }
    }
}

#[test]
fn an_array_of_cubes_shows_the_faces_that_were_drawn_one_by_one() {
    const CUBES: u32 = 2;
    const LEVELS: u32 = 2;
    let (layouts, _, layer_stride) =
        compute_block_linear_mip_layout_stack(16, 16, 1, 1, 1, 4, 1, 0, 0, false, false, LEVELS)
            .unwrap();
    let face = |layer: u32, level: usize| {
        let l = &layouts[level];
        let at = TEXTURE + u64::from(layer) * layer_stride + l.offset;
        block_surface(at, l.width, l.height, l.height_log2)
    };
    // Every face and level has a red of its own.
    let red = |layer: u32, level: u32| layer * LEVELS * 10 + level * 10 + 5;
    let mut header = make_tic_a8b8g8r8(TEXTURE, 16, 16, true, 1, 8);
    header[3] |= (LEVELS - 1) << 28;
    header[5] |= (CUBES - 1) << 16;
    header[7] = (LEVELS - 1) << 4;

    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut scene = Scene::new(mode);
        // The last level of the last face comes from the guest.
        let (written_layer, written_level) = (CUBES * 6 - 1, LEVELS - 1);
        for layer in 0..CUBES * 6 {
            for level in 0..LEVELS {
                let surface = face(layer, usize::try_from(level).unwrap());
                let red = red(layer, level);
                if (layer, level) == (written_layer, written_level) {
                    let texels = usize::try_from(surface.range.len().get() / 4).unwrap();
                    let texel = [u8::try_from(red).unwrap(), 0, 0, 255];
                    scene
                        .bus
                        .cpu_write(surface.address.get(), &texel.repeat(texels));
                } else {
                    let red = f32::from(u16::try_from(red).unwrap()) / 255.0;
                    scene.paint(surface, 0, [red, 0.0, 0.0, 1.0]);
                }
            }
        }
        for cube in 0..CUBES {
            for (side, direction) in (0..).zip(SIDES) {
                scene.show_cube(cube, direction);
                for level in 0..LEVELS {
                    let ([shown, ..], landings) = scene.sample(header, level);
                    assert_eq!(
                        (u32::from(shown), landings),
                        (red(cube * 6 + side, level), 0),
                        "{mode:?} cube {cube} side {side} level {level}"
                    );
                }
            }
        }
        scene.finish();
    }
}

/// Six layers of one surface, the faces of a cube.
pub(super) fn faces() -> Maxwell3dRenderTarget {
    let len = ByteLen::new(6 * 0x400);
    Maxwell3dRenderTarget {
        depth: 6,
        layer_stride: 0x400,
        range: GpuVAddrRange::new(GpuVAddr::new(TEXTURE), len).unwrap(),
        ..block_surface(TEXTURE, SIDE, SIDE, 1)
    }
}

#[test]
fn a_cube_shows_the_layers_of_the_surface_that_it_is() {
    let mut reds = [51, 102, 153, 204, 255, 10];
    let colors = reds.map(|red: u8| [f32::from(red) / 255.0, 0.0, 0.0, 1.0]);
    let header = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 1, 3);
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.paint_layers(faces(), &colors).unwrap();
    for (red, direction) in reds.into_iter().zip(SIDES) {
        scene.show_at(CUBE, &direction.map(f32::to_bits));
        let ([shown, ..], landings) = scene.sample(header, 0);
        assert_eq!((shown, landings), (red, 0));
    }

    // The first face gets what the cube shows on the fourth side.
    let mut draw = scene.draw_of_layers(faces(), &[BLUE]);
    scene.show_at(CUBE, &SIDES[3].map(f32::to_bits));
    draw.fragment_program = scene.show.fragment_program;
    let landings = scene.bus.land_calls;
    scene.sink.draw(&draw, &mut scene.bus).unwrap();
    assert_eq!(scene.bus.land_calls, landings);
    reds[0] = reds[3];
    let pixels = scene.land_layers(faces(), reds.len());
    let layers = pixels.chunks_exact(pixels.len() / reds.len());
    assert!(layers.map(|layer| layer[0]).eq(reds));
    scene.finish();
}

#[test]
fn layers_that_are_not_square_are_no_faces_of_a_cube() {
    let (width, height) = (SIDE * 2, SIDE);
    let layers = Maxwell3dRenderTarget {
        depth: 6,
        layer_stride: 0x800,
        range: GpuVAddrRange::new(GpuVAddr::new(TEXTURE), ByteLen::new(6 * 0x800)).unwrap(),
        ..block_surface(TEXTURE, width, height, 1)
    };
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.paint_layers(layers, &[RED; 6]).unwrap();
    scene.show_at(CUBE, &SIDES[0].map(f32::to_bits));
    let header = make_tic_a8b8g8r8(TEXTURE, width, height, true, 1, 3);
    scene
        .bus
        .cpu_write(HEADERS, &header.map(u32::to_le_bytes).concat());
    let shown = scene.sink.draw(&scene.show, &mut scene.bus);
    assert_eq!(
        shown.err(),
        Some(GpuExecError::InvalidSurface(
            "maxwell3d_tex_cube_invalid_geometry"
        ))
    );
    // The validation layer has nothing to say of it.
    scene.finish();
}

#[test]
fn a_texture_shows_the_rows_that_it_has_of_a_taller_surface() {
    // A quarter of 12 rows is above the fourth row, a quarter of 16 is below it.
    let header = make_tic_a8b8g8r8(TEXTURE, 16, 12, true, 1, 1);
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut scene = Scene::new(mode);
        let surface = block_surface(TEXTURE, 16, 16, 1);
        scene.paint(surface, 0, RED);
        scene.paint(surface, 4, BLUE);
        assert_eq!(scene.sample(header, 0), (bytes_of(RED), 0), "{mode:?}");
        scene.finish();
    }
}

/// What the program shows of the texture that it showed before.
fn show_again(scene: &mut Scene) -> [u8; 4] {
    scene.sink.draw(&scene.show, &mut scene.bus).unwrap();
    land(scene, TARGET);
    let mut texel = [0; 4];
    scene
        .bus
        .read_gpu(GpuVAddr::new(TARGET), &mut texel)
        .unwrap();
    texel
}

/// Brings the surface at `at` to guest memory, whose pages are watched from then on.
fn land(scene: &mut Scene, at: u64) {
    let surface = [(scene.bus.phys_offset + at, u64::from(SIDE * SIDE * 4))];
    let offset = scene.bus.phys_offset;
    let bus = RefCell::new(&mut scene.bus);
    scene
        .sink
        .land_handle()
        .land_overlapping_phys_ranges_with_rearm(
            "",
            &surface,
            &mut |id, writes, still_current| {
                let mut bus = bus.borrow_mut();
                bus.land_gpu_image_producer_ranges(id, writes, still_current)
            },
            &mut |ranges| {
                let bus = bus.borrow();
                let pages = |&(start, len): &(u64, u64)| bus.page_stamps(start - offset, len);
                let stamps = ranges.iter().flat_map(pages).collect();
                (stamps, bus.global_write_epoch())
            },
        )
        .unwrap();
}

#[test]
fn draws_with_the_same_texture_follow_what_happens_to_its_surface() {
    const ELSEWHERE: u64 = TEXTURE + 0x4000;
    let surface = block_surface(TEXTURE, SIDE, SIDE, 0);
    let header = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 0, 1);
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.paint(surface, 0, RED);
    assert_eq!(scene.sample(header, 0).0, bytes_of(RED));
    assert_eq!(show_again(&mut scene), bytes_of(RED));
    // Others come and go around it.
    scene.paint(block_surface(ELSEWHERE, SIDE, SIDE, 0), 0, GREEN);
    assert_eq!(show_again(&mut scene), bytes_of(RED));
    scene.paint(surface, 0, BLUE);
    assert_eq!(show_again(&mut scene), bytes_of(BLUE));

    // The guest writes there, with and without a draw in between that finds it in memory.
    for (byte, draws) in [(0x55, 0), (0x66, 1), (0x77, 2)] {
        land(&mut scene, TEXTURE);
        for _ in 0..draws {
            assert_eq!(show_again(&mut scene), bytes_of(BLUE));
        }
        scene.bus.cpu_write(TEXTURE, &[byte; 0x1000]);
        assert_eq!(show_again(&mut scene), [byte; 4], "after {draws} draws");
        scene.paint(surface, 0, BLUE);
        assert_eq!(show_again(&mut scene), bytes_of(BLUE));
    }

    // Another image over the same memory.
    let mut twice_as_wide = block_surface(TEXTURE, SIDE * 2, SIDE, 0);
    twice_as_wide.slot = 0;
    scene.paint(twice_as_wide, 0, GREEN);
    assert_eq!(show_again(&mut scene), bytes_of(GREEN));
    scene.finish();
}

/// The surfaces of a texture may be in different regions of physical memory, of which only those
/// with guest memory that is up to date are watched. One more of them is, once it lands.
#[test]
fn a_surface_that_landed_is_watched_by_every_draw_that_shows_it() {
    let level = |at, side| block_surface(TEXTURE + at, side, side, 0);
    let (layouts, _, _) =
        compute_block_linear_mip_layout_stack(64, 64, 1, 1, 1, 4, 0, 0, 0, false, false, 2)
            .unwrap();
    let (large, small) = (level(0, 64), level(layouts[1].offset, 32));
    let mut header = make_tic_a8b8g8r8(TEXTURE, 64, 64, true, 0, 1);
    header[3] |= 1 << 28;
    header[7] = 1 << 4;
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.bus.is_watched = true;
    let small_at = small.address.get();
    assert_eq!(small_at % 0x1000, 0);
    let far = (scene.bus.phys_offset + small_at) / 0x1000 + 0x1000;
    scene.bus.moved_pages.insert(small_at / 0x1000, far);
    scene.bus.pages_moved_from.insert(far, small_at / 0x1000);

    // The same texture and sampler by two names, for each of which it is found separately.
    let name = |scene: &mut Scene, name: u32| {
        scene.bus.cpu_write(CONSTANTS, &(name << 20).to_le_bytes());
        show_again(scene)
    };
    let mut sampler = make_tsc(2, 2, 1, 1);
    sampler[1] = (sampler[1] & !(3 << 6)) | (2 << 6);
    sampler[2] = (1 << 8) | (1 << 20);
    let sampler = sampler.map(u32::to_le_bytes).concat();
    scene.bus.cpu_write(SAMPLERS, &sampler.repeat(2));
    scene
        .bus
        .cpu_write(HEADERS, &header.map(u32::to_le_bytes).concat());
    scene.show.tsc_pool.limit = 1;
    scene.paint(large, 0, RED);
    scene.paint(small, 0, GREEN);
    land(&mut scene, TEXTURE);
    for _ in 0..3 {
        assert_eq!([0, 1].map(|n| name(&mut scene, n)), [bytes_of(GREEN); 2]);
    }
    let small_far = far * 0x1000 - scene.bus.phys_offset;
    land(&mut scene, small_far);
    assert_eq!([0, 1].map(|n| name(&mut scene, n)), [bytes_of(GREEN); 2]);
    scene.bus.cpu_write(small_at, &[0x55; 0x1000]);
    assert_eq!([0, 1].map(|n| name(&mut scene, n)), [[0x55; 4]; 2]);
    scene.finish();
}

/// A header whose first level lies behind its last one shows the last. Its size is not known
/// beforehand, so that the decode cache does not keep it.
#[test]
fn a_small_texture_that_is_not_kept_is_read_again_in_the_next_submission() {
    let mut scene = scene_with_pools();
    let mut header = make_tic_a8b8g8r8(TEXTURE, 2, 2, true, 0, 1);
    header[7] |= 1;
    scene.sample(header, 0);
    for shade in [0x55, 0x66, 0x77] {
        scene.bus.cpu_write(TEXTURE, &[shade; 512]);
        for _ in 0..3 {
            assert_eq!(show_again(&mut scene), [shade; 4]);
        }
    }
    scene.finish();
}

/// A scene whose headers and samplers have the whole of their pages, which can be watched then.
fn scene_with_pools() -> Scene {
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    for pool in [HEADERS, SAMPLERS] {
        scene.bus.inner.map_zero(pool, 0x1000);
    }
    scene
}

/// Whether a draw with the texture before takes what the last one found, after `change`.
fn is_kept(scene: &mut Scene, change: impl FnOnce(&mut ResidentTestBus)) -> bool {
    const MARK: u64 = 1000;
    // What a draw finds is kept from the second time on.
    show_again(scene);
    show_again(scene);
    let found = &mut scene.sink.image.stage_tex_bank_memo[1];
    assert!(!found.is_empty());
    for textures in found.values_mut() {
        textures.as_tex_hits = MARK;
    }
    scene.bus.moved_mappings += 1;
    (scene.bus.moved, scene.bus.moved_physical) = (None, None);
    change(&mut scene.bus);
    let hits = |scene: &Scene| {
        scene
            .sink
            .image
            .resident_rt_as_tex_hits
            .load(Ordering::Relaxed)
    };
    let before = hits(scene);
    show_again(scene);
    hits(scene) - before >= MARK
}

#[test]
fn textures_are_found_again_only_when_their_own_memory_is_mapped_anew() {
    const ELSEWHERE: u64 = TEXTURE + 0x4000;
    let mut scene = scene_with_pools();
    let header = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 0, 1);
    for is_drawn in [false, true] {
        if is_drawn {
            scene.paint(block_surface(TEXTURE, SIDE, SIDE, 0), 0, RED);
        }
        scene.sample(header, 0);
        let last = TEXTURE + u64::from(SIDE * SIDE * 4);
        for (start, end, kept) in [
            (ELSEWHERE, ELSEWHERE + 0x1000, true),
            (last, last + 1, true),
            (last - 1, last, false),
            (TEXTURE - 0x1000, TEXTURE, true),
            (TEXTURE - 0x1000, TEXTURE + 1, false),
            (HEADERS, HEADERS + 0x1000, false),
            (SAMPLERS, SAMPLERS + 0x1000, false),
        ] {
            let case = format!("{is_drawn} {start:#x}..{end:#x}");
            let moved = Some((start, end));
            assert_eq!(is_kept(&mut scene, |bus| bus.moved = moved), kept, "{case}");
            let offset = scene.bus.phys_offset;
            let moved = Some((offset + start, offset + end));
            let is_kept = is_kept(&mut scene, |bus| bus.moved_physical = moved);
            assert_eq!(is_kept, kept, "physical {case}");
        }
        assert!(!is_kept(&mut scene, |_| ()), "nobody knows what changed");
    }
    scene.finish();
}

#[test]
fn a_header_that_may_only_lack_memory_is_looked_at_after_any_change() {
    // Leftovers in a pool: an address without memory and a texture that there is not.
    for (word, kept) in [(0, true), (0x7FBF_FFFF, false)] {
        let mut scene = scene_with_pools();
        assert_eq!(scene.sample([word; 8], 0).0, [0; 4]);
        let moved = Some((TEXTURE, TEXTURE + 0x1000));
        let is_kept = is_kept(&mut scene, |bus| bus.moved = moved);
        assert_eq!(is_kept, kept, "{word:#x}");
        scene.finish();
    }
}

#[test]
fn a_header_that_names_nothing_is_looked_at_again_when_its_address_gets_memory() {
    const NOWHERE: u64 = 0x7000_0000;
    let mut header = make_tic_a8b8g8r8(NOWHERE, SIDE, SIDE, true, 0, 1);
    header[0] = header[0] & !(7 << 19) | 1 << 19; // No such source of red.
    let mut scene = scene_with_pools();
    assert_eq!(scene.sample(header, 0).0, [0; 4]);
    assert_eq!(show_again(&mut scene), [0; 4]);
    // Nothing was mapped there, so nothing counts as taken away.
    scene.bus.inner.write_bytes(NOWHERE, &[0x55; 0x1000]);
    scene.bus.mapping_gen += 1;
    let drawn = scene.sink.draw(&scene.show, &mut scene.bus);
    let invalid = Err(GpuExecError::InvalidSurface("maxwell3d_invalid_tic"));
    assert_eq!(drawn, invalid);
    scene.finish();
}

#[test]
fn a_texture_that_lacks_memory_is_seen_when_it_gets_some() {
    const NOWHERE: u64 = 0x7000_0000;
    for moves_others in [true, false] {
        let mut scene = scene_with_pools();
        let mut header = make_tic_a8b8g8r8(NOWHERE, SIDE, SIDE, true, 0, 1);
        header[5] |= 1 << 30; // Sparse.
        assert_eq!(scene.sample(header, 0).0, [0; 4]);
        assert_eq!(show_again(&mut scene), [0; 4]);
        scene.bus.inner.write_bytes(NOWHERE, &[0x55; 0x1000]);
        scene.bus.mapping_gen += 1;
        if moves_others {
            scene.bus.moved_mappings += 1;
            scene.bus.moved = Some((TEXTURE, TEXTURE + 0x1000));
        }
        assert_eq!(show_again(&mut scene), [0x55; 4], "{moves_others}");
        scene.finish();
    }
}

#[test]
fn a_texture_that_a_draw_writes_to_is_copied_first() {
    let surface = block_surface(TEXTURE, SIDE, SIDE, 0);
    let header = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 0, 1);
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.paint(surface, 0, RED);
    assert_eq!(scene.sample(header, 0).0, bytes_of(RED));
    assert_eq!(show_again(&mut scene), bytes_of(RED));
    // The same texture and program, with the texture as the target.
    let elsewhere = scene.show.clone();
    scene.show.rt0 = Some(surface);
    scene.show.render_targets = vec![Some(surface)];
    for _ in 0..2 {
        scene.sink.draw(&scene.show, &mut scene.bus).unwrap();
    }
    scene.show = elsewhere;
    assert_eq!(show_again(&mut scene), bytes_of(RED));
    scene.finish();
}

#[test]
fn a_draw_may_leave_out_a_target_between_others() {
    let first = block_surface(TEXTURE, SIDE, SIDE, 0);
    let last = Maxwell3dRenderTarget {
        slot: 2,
        ..block_surface(TEXTURE + 0x10_0000, SIDE, SIDE, 0)
    };
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.paint(first, 0, RED);
    let elsewhere = scene.show.clone();
    scene.show.rt0 = Some(first);
    scene.show.render_targets = vec![Some(first), None, Some(last)];
    for _ in 0..2 {
        scene.sink.draw(&scene.show, &mut scene.bus).unwrap();
    }
    scene.show = elsewhere;
    // The validation layer has nothing to say about the pass.
    scene.finish();
}

#[test]
fn a_texture_reads_the_bytes_of_a_surface_with_the_channels_in_another_order() {
    let header = make_tic_a8b8g8r8(TEXTURE, 16, 16, true, 1, 1);
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut scene = Scene::new(mode);
        let surface = Maxwell3dRenderTarget {
            format: MaxwellRtFormat::A8R8G8B8Unorm.raw(),
            ..block_surface(TEXTURE, 16, 16, 1)
        };
        scene.paint(surface, 0, RED);
        assert_eq!(scene.sample(header, 0), (bytes_of(BLUE), 0), "{mode:?}");
        scene.finish();
    }
}

#[test]
fn the_heap_leaves_out_textures_that_are_not_read_as_float() {
    let color = make_tic_a8b8g8r8(TEXTURE, 16, 16, true, 1, 1);
    // G24R8 with unsigned stencil and normalized depth.
    let depth_stencil = |swizzle: u32| {
        let mut words = color;
        words[0] = 0x0E | (4 << 7) | (2 << 10) | (2 << 13) | (2 << 16) | ((swizzle * 0o1111) << 19);
        words
    };
    let integer = {
        let mut words = color;
        words[0] = (words[0] & !(0o7777 << 7)) | ((4 * 0o1111) << 7);
        words
    };
    let target = |words| heap_tic_target(&TicDescriptor::decode(words).unwrap());
    assert_eq!(target(color), Some(TexTarget::Color2D));
    assert_eq!(target(depth_stencil(3)), Some(TexTarget::Color2D));
    assert_eq!(target(depth_stencil(2)), None);
    assert_eq!(target(integer), None);
}

#[test]
fn one_draw_fills_every_slice_of_a_volume() {
    let colors = [RED, GREEN, BLUE, RED];
    let len = block_linear_footprint_bytes(SIDE * 4, SIDE, 4, 1, 2).unwrap();
    let volume = Maxwell3dRenderTarget {
        depth: 4,
        is_volume: true,
        layout: Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2: 1,
            block_depth_log2: 2,
        },
        range: GpuVAddrRange::new(GpuVAddr::new(TEXTURE), len).unwrap(),
        ..block_surface(TEXTURE, SIDE, SIDE, 1)
    };
    let mut header = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 1, 2);
    header[3] |= 2 << 6;
    header[5] |= 3 << 16;
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.paint_layers(volume, &colors).unwrap();
    for (slice, color) in (0u8..).zip(colors) {
        scene.show_depth((f32::from(slice) + 0.5) / 4.0);
        let shown = scene.sample(header, 0);
        assert_eq!(shown, (bytes_of(color), 0), "slice {slice}");
    }
    scene.assert_layers_land(volume, &colors);
    scene.finish();
}

#[test]
fn one_draw_fills_every_layer_of_an_array() {
    let first = block_surface(TEXTURE, SIDE, SIDE, 1);
    // Layers that follow each other, and layers with a gap between them.
    for stride in [0x400, 0x1000] {
        let array = Maxwell3dRenderTarget {
            depth: 3,
            layer_stride: stride,
            range: GpuVAddrRange::new(GpuVAddr::new(TEXTURE), ByteLen::new(3 * u64::from(stride)))
                .unwrap(),
            ..first
        };
        let mut scene = Scene::new(GpuResidencyMode::Resident);
        scene.bus.cpu_write(
            TEXTURE + u64::from(stride) * 2,
            &bytes_of(BLUE).repeat(usize::try_from(first.range.len().get() / 4).unwrap()),
        );
        // The last layer keeps what the guest wrote there.
        scene.paint_layers(array, &[RED, GREEN]).unwrap();
        scene.assert_layers_land(array, &[RED, GREEN, BLUE]);
        scene.finish();
    }
}

#[test]
fn a_draw_that_picks_no_layer_reaches_the_first() {
    let array = Maxwell3dRenderTarget {
        depth: 2,
        layer_stride: 0x400,
        range: GpuVAddrRange::new(GpuVAddr::new(TEXTURE), ByteLen::new(0x800)).unwrap(),
        ..block_surface(TEXTURE, SIDE, SIDE, 1)
    };
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.paint_layers(array, &[RED, GREEN]).unwrap();
    scene.paint(array, 0, BLUE);
    scene.assert_layers_land(array, &[BLUE, GREEN]);
    scene.finish();
}

#[test]
fn the_exact_path_refuses_what_it_cannot_draw() {
    let array = Maxwell3dRenderTarget {
        depth: 2,
        layer_stride: 0x400,
        range: GpuVAddrRange::new(GpuVAddr::new(TEXTURE), ByteLen::new(0x800)).unwrap(),
        ..block_surface(TEXTURE, SIDE, SIDE, 1)
    };
    let refused = Scene::new(GpuResidencyMode::Exact).paint_layers(array, &[RED, GREEN]);
    assert_eq!(
        refused,
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_layered_target_without_residency"
        })
    );
}

/// The header of a texture of `size` in blocks of `1 << block_height_log2` rows of GOBs, whose
/// components are all of type `component`.
pub(super) fn header_of(
    at: u64,
    (width, height): (u32, u32),
    block_height_log2: u32,
    format: u32,
    component: u32,
) -> [u32; 8] {
    let mut header = make_tic_a8b8g8r8(at, width, height, true, block_height_log2, 1);
    header[0] = format | (header[0] & (0xFFF << 19));
    for i in 0..4 {
        header[0] |= component << (7 + 3 * i);
    }
    header
}

/// A color whose bytes are neither the least nor the most of any of the formats.
const MIDDLE: [f32; 4] = [64.0 / 255.0, 144.0 / 255.0, 128.0 / 255.0, 62.0 / 255.0];

#[test]
fn a_texture_reads_a_surface_of_another_layout_or_format_without_guest_memory() {
    const UNORMS: u32 = 2;
    const FLOATS: u32 = 7;
    // The texels of the surface are random, but for a few rows that the GPU painted.
    let surface = block_surface(TEXTURE, 100, 60, 1);
    let len = usize::try_from(surface.range.len().get()).unwrap();
    // G24R8 whose red, the stencil, is the only component that the shader gets.
    let mut stencil = header_of(TEXTURE, (100, 60), 1, 0x0E, UNORMS);
    stencil[0] = 0x0E | (4 << 7) | (2 << 10) | (2 << 13) | (2 << 16) | (0o2222 << 19);
    // The other order of the two, under a name that has no stencil.
    let mut unnamed_stencil = header_of(TEXTURE, (100, 60), 1, 0x2A, UNORMS);
    unnamed_stencil[0] = 0x2A | (2 << 7) | (4 << 10) | (2 << 13) | (2 << 16) | (0o3333 << 19);
    let mut rows = make_tic_a8b8g8r8(TEXTURE + 0x400, 60, 30, false, 256, 1);
    rows[0] = header_of(0, (1, 1), 0, 0x0F, FLOATS)[0];
    // A texture of several levels, of which the shader gets the first.
    let mut first_of_many = header_of(TEXTURE, (100, 60), 1, 0x29, UNORMS);
    first_of_many[3] |= 3 << 28;
    let headers = [
        (
            "other blocks",
            header_of(TEXTURE, (100, 60), 0, 0x08, UNORMS),
        ),
        (
            "a part",
            header_of(TEXTURE + 0x1C00, (64, 16), 1, 0x08, UNORMS),
        ),
        ("wide texels", header_of(TEXTURE, (50, 60), 1, 0x03, UNORMS)),
        (
            "narrow texels",
            header_of(TEXTURE, (201, 40), 2, 0x1D, UNORMS),
        ),
        ("Z24S8", header_of(TEXTURE, (100, 60), 1, 0x29, UNORMS)),
        ("S8Z24", header_of(TEXTURE, (90, 50), 1, 0x2B, UNORMS)),
        ("Z32", header_of(TEXTURE, (100, 60), 1, 0x2F, FLOATS)),
        ("Z16", header_of(TEXTURE, (128, 30), 0, 0x3A, UNORMS)),
        ("X8Z24", header_of(TEXTURE, (90, 50), 1, 0x2A, UNORMS)),
        ("stencil", stencil),
        ("stencil of X8Z24", unnamed_stencil),
        ("rows", rows),
        ("first of many", first_of_many),
    ];
    for (name, header) in headers {
        let shown = ["image_alias=land", "image_alias=gpu"].map(|policy| {
            let mut scene = Scene::with_policy(GpuResidencyMode::Resident, policy);
            if name.starts_with("stencil") {
                scene.show_byte();
            }
            scene.bus.cpu_write(TEXTURE, &noise(5, len));
            scene.paint(surface, 50, RED);
            let mut shown = Vec::new();
            // The second time it is the same texture, and by the third one the surface has changed.
            for (color, first_row) in [(RED, 50), (RED, 50), (MIDDLE, 1)] {
                if color != RED {
                    scene.paint(surface, first_row, color);
                }
                let landings = scene.draw_texture(header, 0);
                assert!(
                    landings == 0 || policy == "image_alias=land",
                    "{name}: {landings}"
                );
                shown.push(scene.bus.inner.read_bytes(TARGET, 0x400));
            }
            // The surface still owes its bytes to guest memory.
            let range = (scene.bus.phys_offset + TEXTURE, surface.range.len().get());
            scene
                .sink
                .land_handle()
                .land_overlapping_phys_ranges(&[range], &mut scene.bus)
                .unwrap();
            shown.push(scene.bus.inner.read_bytes(TEXTURE, len));
            scene.finish();
            shown
        });
        let [through_memory, on_gpu] = shown;
        assert_eq!(through_memory[0], through_memory[1], "{name}");
        assert_ne!(through_memory[1], through_memory[2], "{name}");
        for (step, (expected, got)) in through_memory.iter().zip(&on_gpu).enumerate() {
            assert!(expected == got, "{name}, step {step}");
        }
    }
}

/// Memory that a game wrote to again in pieces, each as a surface of its own.
#[test]
fn a_texture_reads_the_bytes_of_several_surfaces_without_guest_memory() {
    const LEN: usize = 0x7000;
    let pieces = [
        block_surface(TEXTURE, 64, 16, 1),
        block_surface(TEXTURE + 0x1000, 128, 48, 0),
    ];
    for (format, component) in [(0x08, 2), (0x2F, 7)] {
        // A draw shows one texel: of the first piece for one size, of the second for the other.
        let headers =
            [(100, 60), (60, 100)].map(|size| header_of(TEXTURE, size, 1, format, component));
        let shown = ["image_alias=land", "image_alias=gpu"].map(|policy| {
            let mut scene = Scene::with_policy(GpuResidencyMode::Resident, policy);
            scene.bus.cpu_write(TEXTURE, &noise(5, LEN));
            scene.paint(pieces[0], 1, RED);
            scene.paint(pieces[1], 1, BLUE);
            let mut shown = Vec::new();
            // The second time nothing changed, and then one surface after the other does.
            for step in 0..4 {
                match step {
                    2 => scene.paint(pieces[1], 1, MIDDLE),
                    3 => scene.paint(pieces[0], 1, MIDDLE),
                    _ => {}
                }
                shown.push(headers.map(|header| {
                    let landings = scene.draw_texture(header, 0);
                    let through_memory = policy == "image_alias=land";
                    assert!(landings == 0 || through_memory, "{format:#x}, step {step}");
                    scene.bus.inner.read_bytes(TARGET, 0x400)
                }));
            }
            // They still owe their bytes to guest memory.
            let range = (scene.bus.phys_offset + TEXTURE, u64::try_from(LEN).unwrap());
            let handle = scene.sink.land_handle();
            let landed = handle.land_overlapping_phys_ranges(&[range], &mut scene.bus);
            if policy == "image_alias=gpu" {
                assert_eq!(landed.unwrap(), 2);
            }
            let memory = scene.bus.inner.read_bytes(TEXTURE, LEN);
            scene.finish();
            (shown, memory)
        });
        let [(expected, expected_memory), (got, memory)] = shown;
        for (step, changes) in [[false, false], [false, true], [true, false]]
            .iter()
            .enumerate()
        {
            for (texture, &changes) in changes.iter().enumerate() {
                let differs = expected[step][texture] != expected[step + 1][texture];
                assert_eq!(differs, changes, "{format:#x}, step {step}, {texture}");
            }
        }
        assert!(expected == got, "{format:#x}");
        assert!(
            expected_memory == memory,
            "{format:#x}: guest memory differs"
        );
    }
}

#[test]
fn a_surface_read_as_two_depth_formats_gives_two_textures() {
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, "image_alias=gpu");
    let surface = block_surface(TEXTURE, 64, 64, 1);
    scene.paint(surface, 0, [64.0 / 255.0, 0.0, 0.0, 128.0 / 255.0]);
    // Both read the depth, which is in the last three bytes for the first and in the first three
    // for the second.
    let [high, low] =
        [0x29, 0x2B].map(|format| scene.sample(header_of(TEXTURE, (64, 64), 1, format, 2), 0));
    assert_eq!((high.0[1], low.0[0]), (128, 0));
    assert_eq!((high.1, low.1), (0, 0));
    scene.finish();
}

#[test]
fn a_texture_that_goes_past_a_surface_shows_what_memory_has_there() {
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, "image_alias=gpu");
    scene
        .bus
        .cpu_write(TEXTURE + 0x1000, &bytes_of(GREEN).repeat(0xC00));
    scene.paint(block_surface(TEXTURE, 64, 16, 1), 0, RED);
    // The texel is in the first row after the surface.
    let header = header_of(TEXTURE, (64, 64), 0, 0x08, 2);
    assert_eq!(scene.sample(header, 0), (bytes_of(GREEN), 1));
    scene.finish();
}

#[test]
fn a_chain_with_depth_and_color_levels_goes_through_memory() {
    const FLOATS: u32 = 7;
    let (layouts, _, _) =
        compute_block_linear_mip_layout_stack(64, 64, 1, 1, 1, 4, 3, 0, 0, false, false, 2)
            .unwrap();
    let [first, second] = [0, 1].map(|i: usize| layouts[i]);
    let at = GpuVAddr::new(TEXTURE + first.offset);
    let depth = Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: at,
        width: first.width,
        height: first.height,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2: first.height_log2,
            block_depth_log2: 0,
        },
        enabled: true,
        range: GpuVAddrRange::new(at, ByteLen::new(first.footprint)).unwrap(),
    };
    let color = Maxwell3dRenderTarget {
        format: MaxwellRtFormat::R32Float.raw(),
        ..block_surface(
            TEXTURE + second.offset,
            second.width,
            second.height,
            second.height_log2,
        )
    };
    let mut header = header_of(TEXTURE, (64, 64), 3, 0x0F, FLOATS);
    header[3] |= 1 << 28;
    header[7] = 1 << 4;
    // Either of them may be the first one that the texture finds.
    let mut scene = Scene::new(GpuResidencyMode::Resident);
    scene.paint_depth(depth, 0.25);
    scene.paint(color, 0, [0.75, 0.0, 0.0, 0.0]);
    let levels = [0, 1].map(|level| scene.sample(header, level).0[0]);
    assert_eq!(levels, [64, 191]);
    scene.finish();
}

#[test]
fn the_image_of_a_chain_serves_the_next_surfaces_on_the_same_memory() {
    const LEVELS: u32 = 2;
    const ROUNDS: u64 = 4;
    let (levels, _, _) =
        compute_block_linear_mip_layout_stack(64, 64, 1, 1, 1, 4, 3, 0, 0, false, false, LEVELS)
            .unwrap();
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, "image_alias=gpu");
    let paint_levels = |scene: &mut Scene, texture: u64, colors: [[f32; 4]; 2]| {
        for (level, color) in levels.iter().zip(colors) {
            let at = texture + level.offset;
            let target = block_surface(at, level.width, level.height, level.height_log2);
            scene.paint(target, 0, color);
        }
    };
    let show = |scene: &mut Scene, texture: u64, colors: [[f32; 4]; 2]| {
        let mut header = header_of(texture, (64, 64), 3, 0x08, 2);
        header[3] |= (LEVELS - 1) << 28;
        header[7] = (LEVELS - 1) << 4;
        for (level, color) in (0..).zip(colors) {
            assert_eq!(scene.sample(header, level).0, bytes_of(color));
        }
    };
    let stays = TEXTURE + 0x2_0000;
    scene.bus.inner.map_zero(stays, 0x1_0000);
    paint_levels(&mut scene, stays, [GREEN, BLUE]);
    show(&mut scene, stays, [GREEN, BLUE]);
    for round in 0..ROUNDS {
        let colors = if round % 2 == 0 {
            [BLUE, RED]
        } else {
            [RED, GREEN]
        };
        // The other surface on the same memory takes the place of those of the levels.
        scene.paint(block_surface(TEXTURE, 256, 64, 0), 0, RED);
        paint_levels(&mut scene, TEXTURE, colors);
        show(&mut scene, TEXTURE, colors);
        show(&mut scene, stays, [GREEN, BLUE]);
    }
    let perf = &scene.sink.image.perf;
    assert_eq!(perf.wk_copy_images_made.load(Ordering::Relaxed), 2);
    // One for each texture, whatever the surfaces under it are.
    assert_eq!(perf.wk_mc_misses.load(Ordering::Relaxed), 2);
    scene.finish();
}

/// Every way to show a texture whose first two levels were drawn as such. The next two are in a
/// surface with rows of 512 bytes, or only in guest memory. Each draw is repeated with all `formats`.
fn show_partly_drawn_chain(formats: &[u32], in_rows: bool) {
    const PAINTED: [f32; 4] = [64.0 / 255.0, 144.0 / 255.0, 128.0 / 255.0, 62.0 / 255.0];
    const PITCH: u32 = 512;
    const LEVELS: u32 = 4;
    let is_color = formats == [0x08];
    let is_stencil = formats == [0x0E];
    let (levels, _, _) =
        compute_block_linear_mip_layout_stack(64, 64, 1, 1, 1, 4, 3, 0, 0, false, false, LEVELS)
            .unwrap();
    let rows_at = TEXTURE + levels[2].offset;
    let rows_len = levels[3].offset + levels[3].footprint - levels[2].offset;
    let rows = Maxwell3dRenderTarget {
        width: PITCH,
        height: u32::try_from(rows_len).unwrap() / PITCH,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rows_at), ByteLen::new(rows_len)).unwrap(),
        ..block_surface(rows_at, 64, 16, 0)
    };
    let headers = formats.iter().map(|&format| {
        let mut header = header_of(TEXTURE, (64, 64), 3, format, 2);
        header[3] |= (LEVELS - 1) << 28;
        header[7] = (LEVELS - 1) << 4;
        if is_stencil {
            // Red, which is the stencil, in every channel.
            header[0] = (header[0] & !(0xFFF << 19)) | (0o2222 << 19);
        }
        header
    });
    let headers: Vec<_> = headers.collect();
    let paint_level = |scene: &mut Scene, i: usize, value: f32| {
        let l = &levels[i];
        let color = block_surface(TEXTURE + l.offset, l.width, l.height, l.height_log2);
        if is_color {
            scene.paint(color, 0, [value; 4]);
        } else {
            let depth = Maxwell3dZetaTarget {
                layer_stride: 0,
                is_volume: false,
                address: color.address,
                width: l.width,
                height: l.height,
                depth: 1,
                format: MaxwellZetaFormat::Z24UnormS8Uint.raw(),
                layout: color.layout,
                enabled: true,
                range: color.range,
            };
            scene.paint_depth(depth, value);
        }
    };
    let ways = [
        (GpuResidencyMode::Exact, "image_alias=land"),
        (GpuResidencyMode::Resident, "image_alias=land"),
        (GpuResidencyMode::Resident, "image_alias=gpu"),
    ];
    let shown = ways.map(|(mode, policy)| {
        let mut scene = Scene::with_policy(mode, policy);
        if is_stencil {
            scene.show_byte();
        }
        let len = usize::try_from(rows_len).unwrap();
        scene.bus.cpu_write(rows_at, &noise(5, len));
        paint_level(&mut scene, 0, 0.2);
        paint_level(&mut scene, 1, 0.4);
        if in_rows {
            scene.paint(rows, 2, PAINTED);
        }
        let mut shown = Vec::new();
        for step in 0..3 {
            match step {
                // Nothing changed in the first step, and in the second one all of it does.
                1 if in_rows => scene.paint(rows, 0, PAINTED),
                1 => scene.bus.cpu_write(rows_at, &noise(6, len)),
                2 => paint_level(&mut scene, 0, 0.6),
                _ => {}
            }
            let draws = [2, 0, 3, 1, 2].map(|level| headers.iter().map(move |&h| (level, h)));
            for (level, header) in draws.into_iter().flatten() {
                let landings = scene.draw_texture(header, level);
                let may_land = in_rows && policy == "image_alias=land";
                assert!(
                    landings == 0 || may_land,
                    "{policy} level {level}: {landings}"
                );
                shown.push(scene.bus.inner.read_bytes(TARGET, 0x400));
            }
        }
        scene.finish();
        shown
    });
    let [exact, land, gpu] = shown;
    assert_ne!(
        exact[0],
        exact[5 * formats.len()],
        "the bytes did not change"
    );
    for (i, expected) in exact.iter().enumerate() {
        assert!(
            expected == &land[i],
            "formats {formats:x?}, through memory, draw {i}"
        );
        assert!(
            expected == &gpu[i],
            "formats {formats:x?}, on the GPU, draw {i}"
        );
    }
}

#[test]
fn levels_beside_drawn_ones_come_from_a_surface_that_has_their_bytes_in_another_way() {
    for format in [0x08, 0x29, 0x0E] {
        show_partly_drawn_chain(&[format], true);
    }
}

#[test]
fn the_stencil_of_levels_that_no_pass_drew_comes_from_memory() {
    for format in [0x29, 0x0E] {
        show_partly_drawn_chain(&[format], false);
    }
}

#[test]
fn a_converted_level_read_as_two_depth_formats_is_converted_for_both() {
    show_partly_drawn_chain(&[0x29, 0x2B], true);
}

#[test]
fn a_color_surface_of_floats_shows_as_such_only_a_depth_of_floats() {
    const LEVELS: u32 = 2;
    let (levels, _, _) =
        compute_block_linear_mip_layout_stack(64, 64, 1, 1, 1, 4, 3, 0, 0, false, false, LEVELS)
            .unwrap();
    let [first, second] = [0, 1].map(|i: usize| levels[i]);
    let surface = Maxwell3dRenderTarget {
        format: MaxwellRtFormat::R32Float.raw(),
        ..block_surface(TEXTURE, first.width, first.height, first.height_log2)
    };
    // Depth of floats, then depth and stencil of 24 and 8 bits.
    for (format, component) in [(0x2F, 7), (0x29, 2), (0x0E, 2)] {
        let mut header = header_of(TEXTURE, (64, 64), 3, format, component);
        header[3] |= (LEVELS - 1) << 28;
        header[7] = (LEVELS - 1) << 4;
        if format == 0x0E {
            header[0] = (header[0] & !(0xFFF << 19)) | (0o2222 << 19);
        }
        let ways = [
            (GpuResidencyMode::Exact, "image_alias=land"),
            (GpuResidencyMode::Resident, "image_alias=land"),
            (GpuResidencyMode::Resident, "image_alias=gpu"),
        ];
        let [exact, land, gpu] = ways.map(|(mode, policy)| {
            let mut scene = Scene::with_policy(mode, policy);
            if format == 0x0E {
                scene.show_byte();
            }
            let in_memory = 0.75_f32.to_le_bytes().repeat(second.footprint as usize / 4);
            scene.bus.cpu_write(TEXTURE + second.offset, &in_memory);
            scene.paint(surface, 0, [0.3, 0.0, 0.0, 0.0]);
            let shown = [0, 1].map(|level| scene.sample(header, level).0);
            scene.finish();
            shown
        });
        assert_ne!(exact[0], exact[1], "{format:#x}");
        assert_eq!(exact, land, "{format:#x}, through memory");
        assert_eq!(exact, gpu, "{format:#x}, on the GPU");
    }
}

#[test]
fn a_texture_that_programs_read_as_different_kinds_is_read_from_memory_once() {
    const LAYER: u64 = 0x400;
    let half = 0.5_f32.to_bits();
    let layer = |number: u32| [number, half, half];
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        // As the texture says and as a program says, whichever comes first.
        for array_first in [true, false] {
            let mut scene = Scene::new(mode);
            for (number, color) in (0..).zip([RED, GREEN]) {
                let texels = bytes_of(color).repeat(LAYER as usize / 4);
                scene.bus.cpu_write(TEXTURE + number * LAYER, &texels);
            }
            let mut array = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 1, 5);
            array[5] |= 1 << 16;
            scene.bus.counted = TEXTURE..TEXTURE + 2 * LAYER;
            let mut reads = Vec::new();
            for round in 0..4 {
                if (round % 2 == 0) == array_first {
                    scene.show_at(ARRAY, &layer(1));
                    assert_eq!(
                        scene.sample(array, 0).0,
                        bytes_of(GREEN),
                        "{mode:?} {round}"
                    );
                } else {
                    scene.show_at(PLAIN, &[half, half]);
                    assert_eq!(scene.sample(array, 0).0, bytes_of(RED), "{mode:?} {round}");
                }
                reads.push(scene.bus.counted_reads);
            }
            // The exact mode compares the bytes on every draw.
            let kept = mode == GpuResidencyMode::Resident;
            assert_eq!(reads == [reads[0]; 4], kept, "{mode:?} {reads:?}");

            // A plain texture is an array of one.
            let plain = make_tic_a8b8g8r8(TEXTURE + LAYER, SIDE, SIDE, true, 1, 1);
            scene.show_at(PLAIN, &[half, half]);
            assert_eq!(scene.sample(plain, 0).0, bytes_of(GREEN), "{mode:?}");
            let before = scene.bus.counted_reads;
            scene.show_at(ARRAY, &layer(0));
            assert_eq!(scene.sample(plain, 0).0, bytes_of(GREEN), "{mode:?}");
            assert_eq!(scene.bus.counted_reads == before, kept, "{mode:?}");
            scene.finish();
        }
    }
}

#[test]
fn a_texture_of_one_dimension_shows_the_first_row_of_what_was_drawn() {
    const WIDTH: u32 = 64;
    let texel = |x: u32, y: u32| [x * 3, y * 20, 0x55, 0xFF].map(|value| value as u8);
    let shown = |mode, policy| {
        let mut scene = Scene::with_policy(mode, policy);
        // The CPU makes the picture and a draw changes its last rows, so that only the image has
        // all of it.
        let blocks = BlockLinearSurfaceDesc {
            width_bytes: WIDTH * 4,
            height: 8,
            depth: 1,
            block_height_log2: 0,
            block_depth_log2: 0,
        };
        for (x, y) in (0..8).flat_map(|y| (0..WIDTH).map(move |x| (x, y))) {
            let at = block_linear_byte_offset(blocks, x * 4, y, 0).unwrap();
            scene.bus.cpu_write(TEXTURE + at as u64, &texel(x, y));
        }
        let surface = block_surface(TEXTURE, WIDTH, 8, 0);
        scene.paint(surface, 4, RED);
        // A line has one row, whatever its header says.
        let line = make_tic_a8b8g8r8(TEXTURE, WIDTH, 4, true, 0, 0);
        let shown = [5_u16, 40].map(|x| {
            let at = (f32::from(x) + 0.5) / f32::from(WIDTH as u16);
            scene.show_at(LINE, &[at.to_bits()]);
            scene.sample(line, 0)
        });
        scene.finish();
        shown
    };
    let colors = [5, 40].map(|x| texel(x, 0));
    let exact = shown(GpuResidencyMode::Exact, "");
    assert_eq!(exact.map(|(color, _)| color), colors);
    let land = shown(GpuResidencyMode::Resident, "image_alias=land");
    assert_eq!(land.map(|(color, _)| color), colors);
    let gpu = shown(GpuResidencyMode::Resident, "image_alias=gpu");
    assert_eq!(gpu, colors.map(|color| (color, 0)));
}

/// The font of Link's Awakening is one texture that the CPU adds letters to. Those that were new on a
/// screen stayed out of it.
#[test]
fn a_large_texture_shows_what_the_cpu_writes_after_its_header_page_changed() {
    const ATLAS: u64 = 0x0080_0000;
    const WIDTH: u32 = 512;
    const HEIGHT: u32 = 160;
    let bytes = (WIDTH * HEIGHT * 4) as usize;
    assert!(bytes / 4096 > super::super::textures::MAX_MEMO_WATCHED_PAGES);
    let mut scene = scene_with_pools();
    scene.bus.is_watched = true;
    scene.bus.inner.map_zero(ATLAS, bytes);
    scene.bus.cpu_write(ATLAS, &bytes_of(RED));
    // The first texel.
    scene.show_at(PLAIN, &[0, 0]);
    let header = make_tic_a8b8g8r8(ATLAS, WIDTH, HEIGHT, true, 0, 1);
    assert_eq!(scene.sample(header, 0).0, bytes_of(RED));
    assert_eq!(show_again(&mut scene), bytes_of(RED));

    for (round, color) in (1..).zip([GREEN, BLUE, RED]) {
        // The header of another texture, on the same page.
        scene.bus.cpu_write(HEADERS + 0x800, &[round; 4]);
        for _ in 0..2 {
            scene.sink.draw(&scene.show, &mut scene.bus).unwrap();
        }
        scene.bus.cpu_write(ATLAS, &bytes_of(color));
        assert_eq!(show_again(&mut scene), bytes_of(color), "round {round}");
    }
    scene.finish();
}

#[test]
fn volatile_stage_tex_bank_memo_hits_via_desc_region_epochs_within_same_submit() {
    const OTHER_REGION: u64 = 0x0100_0000;
    const TEXTURE_B: u64 = TEXTURE + 0x2_0000;
    let mut scene = scene_with_pools();
    scene.bus.is_watched = true;
    scene.bus.inner.map_zero(OTHER_REGION, 0x1000);
    scene.bus.inner.map_zero(TEXTURE_B, 0x1_0000);
    scene.paint(block_surface(TEXTURE, SIDE, SIDE, 0), 0, RED);
    scene.paint(block_surface(TEXTURE_B, SIDE, SIDE, 0), 0, BLUE);
    let header_red = make_tic_a8b8g8r8(TEXTURE, SIDE, SIDE, true, 0, 1);
    let header_blue = make_tic_a8b8g8r8(TEXTURE_B, SIDE, SIDE, true, 0, 1);
    assert_eq!(scene.sample(header_red, 0).0, bytes_of(RED));
    assert_eq!(show_again(&mut scene), bytes_of(RED));
    assert_eq!(show_again(&mut scene), bytes_of(RED));

    // Repeated sibling writes on the descriptor page hit the re-arm strike cap and latch
    // `desc_pages_volatile` without modifying TIC 0.
    for i in 1u8..=6 {
        scene.bus.cpu_write(HEADERS + 0x800, &[i; 4]);
        assert_eq!(show_again(&mut scene), bytes_of(RED));
    }
    assert!(
        scene.sink.image.stage_tex_bank_memo[1]
            .values()
            .any(|m| m.desc_pages_volatile),
        "sibling descriptor-page write should latch desc_pages_volatile"
    );

    // An unrelated 2 MiB region write preserves RED; overwriting TIC 0 loads BLUE.
    scene.sink.draw(&scene.show, &mut scene.bus).unwrap();
    scene.bus.cpu_write(OTHER_REGION, &[0xAB; 16]);
    assert_eq!(show_again(&mut scene), bytes_of(RED));

    // Overwriting TIC 0 in the descriptor region invalidates the memo and loads BLUE.
    let mut raw_blue = [0u8; 32];
    for (dst, word) in raw_blue.as_chunks_mut::<4>().0.iter_mut().zip(header_blue) {
        *dst = word.to_le_bytes();
    }
    scene.bus.cpu_write(HEADERS, &raw_blue);
    assert_eq!(show_again(&mut scene), bytes_of(BLUE));
    scene.finish();
}
