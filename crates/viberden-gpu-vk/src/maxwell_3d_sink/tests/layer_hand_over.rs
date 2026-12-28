//! A target with several layers and the surfaces of one layer on the same guest memory: they take
//! each other's bytes on the GPU, and guest memory ends with those that it gets when they go
//! through it.

use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{
    GpuMemoryReader, Maxwell3dDrawSink, Maxwell3dRenderTarget, Maxwell3dSurfaceLayout,
    Maxwell3dZetaTarget, block_linear_footprint_bytes,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::MaxwellZetaFormat;
use viberden_policy::GpuResidencyMode;
use viberden_types::{ByteLen, GpuVAddr};

use super::drawn_textures::{
    BLUE, GREEN, PLAIN, RED, SIDE, Scene, TEXTURE, block_surface, bytes_of,
};
use super::hand_over::noise;
use super::make_tic_a8b8g8r8;

const LAYERS: u16 = 3;
const DEPTHS: u64 = TEXTURE + 0x4000;
const MEMORY_LEN: usize = 0x1_0000;

fn range(at: u64, len: u64) -> GpuVAddrRange {
    GpuVAddrRange::new(GpuVAddr::new(at), ByteLen::new(len)).unwrap()
}

/// Colors in layers `stride` bytes apart.
fn colors(stride: u32) -> Maxwell3dRenderTarget {
    Maxwell3dRenderTarget {
        depth: LAYERS,
        layer_stride: stride,
        range: range(TEXTURE, u64::from(stride) * u64::from(LAYERS)),
        ..block_surface(TEXTURE, SIDE, SIDE, 1)
    }
}

/// One of the layers of [`colors`].
fn color(stride: u32, layer: u32) -> Maxwell3dRenderTarget {
    block_surface(TEXTURE + u64::from(stride * layer), SIDE, SIDE, 1)
}

/// One layer of depths, or all of them.
fn depths(format: MaxwellZetaFormat, stride: u32, layer: Option<u32>) -> Maxwell3dZetaTarget {
    let row = SIDE * format.bytes_per_pixel();
    let one = block_linear_footprint_bytes(row, SIDE, 1, 1, 0).unwrap();
    let at = DEPTHS + u64::from(stride * layer.unwrap_or(0));
    let (depth, layer_stride, len) = match layer {
        Some(_) => (1, 0, one.get()),
        None => (LAYERS, stride, u64::from(stride) * u64::from(LAYERS)),
    };
    Maxwell3dZetaTarget {
        address: GpuVAddr::new(at),
        width: SIDE,
        height: SIDE,
        depth,
        layer_stride,
        is_volume: false,
        format: format.raw(),
        layout: Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2: 1,
            block_depth_log2: 0,
        },
        enabled: true,
        range: range(at, len),
    }
}

/// Guest memory after draws to one layer and to all of them in turn, how many times a surface took
/// the bytes of others on the GPU, and how many times they went through guest memory.
fn draw_in_turn(alias: &str, stride: u32, format: MaxwellZetaFormat) -> (Vec<u8>, u64, u64) {
    let policy = format!("image_alias={alias}");
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, &policy);
    scene.bus.cpu_write(TEXTURE, &noise(5, MEMORY_LEN));
    for (layer, painted) in [(1, &[GREEN][..]), (2, &[BLUE, RED])] {
        // The rows above keep what they had.
        scene.paint(color(stride, layer), 4 * layer, RED);
        scene.paint_depth(depths(format, stride, Some(layer - 1)), 0.75);
        let mut draw = scene.draw_of_layers(colors(stride), painted);
        draw.zeta = Some(depths(format, stride, None));
        draw.depth_state.test_enable = true;
        draw.depth_state.write_enable = true;
        scene.sink.draw(&draw, &mut scene.bus).unwrap();
    }
    let landings = scene.bus.land_calls;
    let hand_overs = scene.sink.image.perf.hand_overs.load(Ordering::Relaxed);
    let land = scene.sink.land_handle();
    land.land_all_dirty_surfaces(&mut scene.bus).unwrap();
    let mut memory = vec![0; MEMORY_LEN];
    let at = GpuVAddr::new(TEXTURE);
    scene.bus.read_gpu(at, &mut memory).unwrap();
    scene.finish();
    (memory, hand_overs, landings)
}

#[test]
fn all_the_layers_and_one_of_them_take_each_other_s_bytes() {
    for format in [
        MaxwellZetaFormat::Z32Float,
        MaxwellZetaFormat::Z24UnormS8Uint,
        MaxwellZetaFormat::Z32FloatX24S8Uint,
        MaxwellZetaFormat::Z16Unorm,
    ] {
        // Layers that follow each other, except for the smallest ones, and layers with a gap.
        for stride in [0x800, 0x1000] {
            let (expected, hand_overs, landings) = draw_in_turn("land", stride, format);
            assert_eq!((hand_overs, landings > 0), (0, true));
            let (got, hand_overs, landings) = draw_in_turn("gpu", stride, format);
            // Colors and depths each go to all of the layers, to one, and to all again.
            assert_eq!((hand_overs, landings), (6, 0), "{format:?} {stride:#x}");
            let differs = expected.iter().zip(&got).position(|(a, b)| a != b);
            assert_eq!(differs, None, "{format:?} {stride:#x}");
        }
    }
}

#[test]
fn a_draw_of_depths_alone_reaches_the_same_layers_as_one_with_colors() {
    let format = MaxwellZetaFormat::Z32Float;
    let stride = 0x1000;
    let drawn = |with_colors: bool| {
        let mut scene = Scene::new(GpuResidencyMode::Resident);
        let mut draw = scene.draw_of_layers(colors(stride), &[RED, GREEN]);
        if !with_colors {
            draw.rt0 = None;
            draw.render_targets.clear();
        }
        draw.zeta = Some(depths(format, stride, None));
        draw.depth_state.write_enable = true;
        draw.depth_state.test_enable = true;
        draw.depth_state.compare_func = 0x207;
        draw.viewport.translate[2] = 0.625;
        scene.sink.draw(&draw, &mut scene.bus).unwrap();
        let land = scene.sink.land_handle();
        land.land_all_dirty_surfaces(&mut scene.bus).unwrap();
        let mut memory = vec![0; stride as usize * usize::from(LAYERS)];
        let at = GpuVAddr::new(DEPTHS);
        scene.bus.read_gpu(at, &mut memory).unwrap();
        scene.finish();
        memory
    };
    let expected = drawn(true);
    let layer = |n: usize| &expected[n * stride as usize..][..4];
    assert_eq!((layer(0), layer(1)), (layer(1), layer(0)));
    assert_ne!(layer(1), layer(2), "nobody drew in the last layer");
    assert!(drawn(false) == expected);
}

#[test]
fn a_texture_shows_one_layer_of_a_surface_that_has_several() {
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, "image_alias=gpu");
    let painted = [RED, GREEN, BLUE];
    scene.paint_layers(colors(0x400), &painted).unwrap();
    for (layer, expected) in (0..).zip(painted) {
        let at = color(0x400, layer).address.get();
        let header = make_tic_a8b8g8r8(at, SIDE, SIDE, true, 1, 1);
        scene.show_at(PLAIN, &[0.25_f32.to_bits(); 2]);
        let shown = scene.sample(header, 0);
        assert_eq!(shown, (bytes_of(expected), 0), "layer {layer}");
    }
    // One of the layers and all of them again. All count for the memory that surfaces take.
    scene.paint(color(0x400, 1), 0, BLUE);
    let painted = [GREEN, RED, GREEN];
    scene.paint_layers(colors(0x400), &painted).unwrap();
    let surfaces = scene.sink.image.mirror.list();
    let all = surfaces
        .iter()
        .find(|surface| surface.key.array_layers == u32::from(LAYERS));
    let bytes = usize::try_from(SIDE * SIDE * 4 * u32::from(LAYERS)).unwrap();
    assert_eq!(all.unwrap().footprint_bytes, bytes);
    scene.assert_layers_land(colors(0x400), &painted);
    scene.finish();
}
