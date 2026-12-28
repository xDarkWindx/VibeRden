//! Images that take on the GPU what others drew on the same guest memory: guest memory has to end
//! with the bytes that it gets when each of them goes through it.

use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{
    Maxwell3dClearSnapshot, Maxwell3dDrawSink, Maxwell3dRenderTarget,
    Maxwell3dScissor as CoreScissor, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
    Maxwell3dWindowOrigin, Maxwell3dZetaTarget, block_linear_footprint_bytes,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::{MaxwellRtFormat, MaxwellZetaFormat};
use viberden_policy::{GpuResidencyMode, PolicySet};
use viberden_types::{ByteLen, GpuVAddr};

use super::super::dirty_ssbo::ssbo_producer_id;
use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::ResidentTestBus;
use super::written_ssbos::{self, counting_draw};

const MEMORY: u64 = 0x0040_0000;
const MEMORY_LEN: usize = 0x4_0000;

/// Rows one after the other, or blocks of `1 << n` rows of GOBs.
#[derive(Debug, Clone, Copy)]
enum Rows {
    Pitch(u32),
    Blocks(u8),
}

#[derive(Debug, Clone, Copy)]
enum Format {
    Color(MaxwellRtFormat),
    Depth(MaxwellZetaFormat),
}

/// A surface `at` bytes from the start of the memory of the test.
#[derive(Debug, Clone, Copy)]
struct Surface {
    at: u64,
    size: (u32, u32),
    rows: Rows,
    format: Format,
}

const fn color(at: u64, size: (u32, u32), rows: Rows, format: MaxwellRtFormat) -> Surface {
    Surface {
        at,
        size,
        rows,
        format: Format::Color(format),
    }
}

const fn depth(at: u64, size: (u32, u32), rows: Rows, format: MaxwellZetaFormat) -> Surface {
    Surface {
        at,
        size,
        rows,
        format: Format::Depth(format),
    }
}

impl Surface {
    fn clear(&self) -> Maxwell3dClearSnapshot {
        let (width, height) = self.size;
        let texel = match self.format {
            Format::Color(format) => format.bytes_per_pixel(),
            Format::Depth(format) => format.bytes_per_pixel(),
        };
        let (layout, len) = match self.rows {
            Rows::Pitch(pitch) => (
                Maxwell3dSurfaceLayout::Linear,
                ByteLen::new(u64::from(pitch * height)),
            ),
            Rows::Blocks(block_height_log2) => (
                Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2: 0,
                },
                block_linear_footprint_bytes(width * texel, height, 1, block_height_log2, 0)
                    .unwrap(),
            ),
        };
        let address = GpuVAddr::new(MEMORY + self.at);
        let range = GpuVAddrRange::new(address, len).unwrap();
        let (mut rt, mut zeta) = (None, None);
        match self.format {
            Format::Color(format) => {
                rt = Some(Maxwell3dRenderTarget {
                    layer_stride: 0,
                    is_volume: false,
                    slot: 0,
                    address,
                    width: match self.rows {
                        Rows::Pitch(pitch) => pitch,
                        Rows::Blocks(_) => width,
                    },
                    height,
                    depth: 1,
                    format: format.raw(),
                    layout,
                    range,
                });
            }
            Format::Depth(format) => {
                zeta = Some(Maxwell3dZetaTarget {
                    address,
                    width,
                    height,
                    depth: 1,
                    layer_stride: 0,
                    is_volume: false,
                    format: format.raw(),
                    layout,
                    enabled: true,
                    range,
                });
            }
        }
        Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            clear_r: rt.is_some(),
            clear_g: rt.is_some(),
            clear_b: rt.is_some(),
            clear_a: rt.is_some(),
            clear_z: zeta.is_some(),
            clear_s: zeta.is_some(),
            rt,
            zeta,
            clear_color: [1.0, 0.0, 1.0, 0.0],
            clear_color_bits: [3, 2, 1, 0],
            clear_depth: 0.625,
            clear_stencil: 0x5A,
            // The rest of the surface keeps what memory had.
            scissor: Some(CoreScissor {
                enabled: true,
                min_x: 1,
                max_x: 7,
                min_y: 2,
                max_y: 5,
            }),
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        }
    }
}

/// Bytes that look random and are the same on every run.
pub(super) fn noise(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Half of the words are depths, so that a surface of them has no value to clamp.
        let bits = (state >> 32) as u32;
        if state & (1 << 20) == 0 {
            (f32::from((bits >> 16) as u16) / 65535.0).to_le_bytes()
        } else {
            (bits & 0x3F7F_FFFF).to_le_bytes()
        }
    };
    (0..len / 4).flat_map(|_| next()).collect()
}

struct Outcome {
    memory: Vec<u8>,
    hand_overs: u64,
    /// How many times the work of the GPU was brought to guest memory while drawing.
    landings: u64,
}

fn draw_all(alias: &str, turing_gob_swap: bool, surfaces: &[Surface]) -> Outcome {
    draw_all_on(
        ResidentTestBus::new(0x6_0000_0000),
        alias,
        turing_gob_swap,
        surfaces,
    )
}

fn draw_all_on(
    mut bus: ResidentTestBus,
    alias: &str,
    turing_gob_swap: bool,
    surfaces: &[Surface],
) -> Outcome {
    bus.inner.write_bytes(MEMORY, &noise(9, MEMORY_LEN));
    let policies = PolicySet::resolve(&[], Some(&format!("image_alias={alias}")));
    assert!(policies.problems.is_empty(), "{:?}", policies.problems);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        policies: policies.effective,
        validation: true,
        residency_mode: GpuResidencyMode::Resident,
        turing_gob_swap,
        ..VkMaxwell3dSinkConfig::default()
    });
    for surface in surfaces {
        sink.clear(&surface.clear(), &mut bus).unwrap();
    }
    let landings = bus.land_calls;
    let hand_overs = sink.image.perf.hand_overs.load(Ordering::Relaxed);
    sink.land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(sink.finish().unwrap().error_count, 0);
    Outcome {
        memory: bus.inner.read_bytes(MEMORY, MEMORY_LEN),
        hand_overs,
        landings,
    }
}

/// Draws a corner of each of `surfaces` in turn both ways. Every surface but the first takes the
/// bytes of the ones before.
fn assert_same_bytes(turing_gob_swap: bool, surfaces: &[Surface]) {
    let through_memory = draw_all("land", turing_gob_swap, surfaces);
    let on_gpu = draw_all("gpu", turing_gob_swap, surfaces);
    let expected = u64::try_from(surfaces.len()).unwrap() - 1;
    assert_eq!(
        (through_memory.hand_overs, through_memory.landings > 0),
        (0, true)
    );
    assert_eq!(
        (on_gpu.hand_overs, on_gpu.landings),
        (expected, 0),
        "{surfaces:?}"
    );
    let differs = through_memory
        .memory
        .iter()
        .zip(&on_gpu.memory)
        .position(|(a, b)| a != b);
    if let Some(at) = differs {
        let line = |bytes: &[u8]| bytes[at & !15..(at & !15) + 16].to_vec();
        panic!(
            "byte {at:#x}: {:02x?} through memory, {:02x?} on the GPU\nswap={turing_gob_swap} {surfaces:?}",
            line(&through_memory.memory),
            line(&on_gpu.memory),
        );
    }
}

#[test]
fn colors_of_every_size_take_each_other_s_bytes() {
    use MaxwellRtFormat as F;
    let old = color(0x1000, (100, 60), Rows::Blocks(1), F::A8B8G8R8Unorm);
    for new in [
        color(0x1000, (100, 60), Rows::Blocks(1), F::R32Uint),
        color(0x1000, (50, 60), Rows::Blocks(0), F::R16G16B16A16Uint),
        color(0x1000, (25, 60), Rows::Blocks(2), F::R32G32B32A32Uint),
        color(0x1000, (90, 33), Rows::Blocks(1), F::R16G16Uint),
        color(0x1000, (101, 40), Rows::Blocks(3), F::R16Uint),
        color(0x1000, (203, 40), Rows::Blocks(0), F::R8Uint),
        color(0x1000, (30, 21), Rows::Pitch(256), F::A8B8G8R8Unorm),
        color(0x1000, (64, 21), Rows::Pitch(256), F::R32Uint),
    ] {
        for turing_gob_swap in [false, true] {
            assert_same_bytes(turing_gob_swap, &[old, new, old]);
        }
    }
}

#[test]
fn what_is_left_on_either_side_is_kept() {
    use MaxwellRtFormat as F;
    let small = |at| color(at, (64, 16), Rows::Blocks(0), F::A8B8G8R8Unorm);
    let large = color(0x2000, (256, 64), Rows::Blocks(2), F::A8B8G8R8Unorm);
    // Inside, over the start and over the end of a drawn surface, and over two of them at once.
    assert_same_bytes(false, &[large, small(0x5200)]);
    assert_same_bytes(false, &[large, small(0x1C00)]);
    assert_same_bytes(false, &[large, small(0x1_1A00)]);
    let two = draw_all("gpu", false, &[small(0x1000), small(0x4000), large]);
    // The first one is apart, so only the other gives its bytes.
    assert_eq!((two.hand_overs, two.landings), (1, 0));
    assert_same_bytes(false, &[small(0x2200), small(0x2A00), small(0x2600)]);
}

#[test]
fn depth_takes_the_bytes_of_color_and_gives_them_back() {
    use MaxwellRtFormat as F;
    let old = color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm);
    for format in [
        MaxwellZetaFormat::Z32Float,
        MaxwellZetaFormat::Z24UnormS8Uint,
        MaxwellZetaFormat::S8Z24Unorm,
        MaxwellZetaFormat::X8Z24Unorm,
        MaxwellZetaFormat::V8Z24Unorm,
        MaxwellZetaFormat::Z32FloatX24S8Uint,
        MaxwellZetaFormat::Z16Unorm,
    ] {
        for (at, size, rows) in [
            (0x1000, (30, 50), Rows::Blocks(1)),
            (0x0E00, (61, 27), Rows::Blocks(2)),
        ] {
            let new = depth(at, size, rows, format);
            for turing_gob_swap in [false, true] {
                assert_same_bytes(turing_gob_swap, &[old, new, old]);
            }
        }
    }
}

#[test]
fn bytes_that_the_guest_wrote_later_come_from_memory() {
    use MaxwellRtFormat as F;
    // The new surface goes on past the end of the old one.
    let old = color(0x1000, (64, 32), Rows::Blocks(0), F::A8B8G8R8Unorm);
    let new = color(0x2000, (64, 64), Rows::Blocks(1), F::R32Uint);
    let mut outcomes = Vec::new();
    for alias in ["land", "gpu"] {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &noise(9, MEMORY_LEN));
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            policies: PolicySet::resolve(&[], Some(&format!("image_alias={alias}"))).effective,
            validation: true,
            residency_mode: GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        sink.clear(&old.clear(), &mut bus).unwrap();
        bus.cpu_write(MEMORY + 0x3000, &noise(77, 0x1000));
        sink.clear(&new.clear(), &mut bus).unwrap();
        let hand_overs = sink.image.perf.hand_overs.load(Ordering::Relaxed);
        assert_eq!(hand_overs, u64::from(alias == "gpu"));
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        outcomes.push(bus.inner.read_bytes(MEMORY, MEMORY_LEN));
    }
    assert!(outcomes[0] == outcomes[1], "guest memory differs");
}

#[test]
fn surfaces_in_pieces_of_memory_give_and_take_the_right_bytes() {
    use MaxwellRtFormat as F;
    let surfaces = [
        color(0, (256, 128), Rows::Blocks(3), F::A8B8G8R8Unorm),
        color(0x3000, (200, 100), Rows::Blocks(4), F::R16G16Uint),
        depth(
            0x5000,
            (128, 64),
            Rows::Blocks(2),
            MaxwellZetaFormat::S8Z24Unorm,
        ),
        // Rows as they are in memory, which are together only in virtual memory.
        color(0x2000, (256, 60), Rows::Pitch(1024), F::R32Uint),
        color(0, (256, 128), Rows::Blocks(3), F::A8B8G8R8Unorm),
    ];
    let in_one_piece = draw_all("land", false, &surfaces);
    for alias in ["land", "gpu"] {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.scatter(MEMORY, u64::try_from(MEMORY_LEN).unwrap(), 3);
        let outcome = draw_all_on(bus, alias, false, &surfaces);
        assert!(outcome.memory == in_one_piece.memory, "image_alias={alias}");
        let hand_overs = if alias == "gpu" { 4 } else { 0 };
        assert_eq!(outcome.hand_overs, hand_overs, "image_alias={alias}");
    }
}

#[test]
fn a_surface_that_is_written_whole_still_keeps_what_was_around_it() {
    use MaxwellRtFormat as F;
    let small = |at| color(at, (64, 16), Rows::Blocks(0), F::A8B8G8R8Unorm);
    // One is all under the new surface, and the other sticks out of its end.
    let old = [small(0x2400), small(0x3800)];
    let new = color(0x2000, (64, 32), Rows::Blocks(1), F::R32Uint);
    let outcomes = ["land", "gpu"].map(|alias| {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &noise(9, MEMORY_LEN));
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            policies: PolicySet::resolve(&[], Some(&format!("image_alias={alias}"))).effective,
            validation: true,
            residency_mode: GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        for surface in &old {
            sink.clear(&surface.clear(), &mut bus).unwrap();
        }
        let whole = Maxwell3dClearSnapshot {
            scissor: None,
            ..new.clear()
        };
        sink.clear(&whole, &mut bus).unwrap();
        let ways = (
            sink.image.perf.hand_overs.load(Ordering::Relaxed),
            bus.land_calls,
        );
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        (ways, bus.inner.read_bytes(MEMORY, MEMORY_LEN))
    });
    let [(through_memory, expected), (on_gpu, got)] = outcomes;
    assert_eq!((through_memory.0, on_gpu), (0, (1, 0)));
    assert!(expected == got, "guest memory differs");
}

fn sink_with(alias: &str) -> VkMaxwell3dSink {
    VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        policies: PolicySet::resolve(&[], Some(&format!("image_alias={alias}"))).effective,
        validation: true,
        residency_mode: GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    })
}

#[test]
fn a_write_of_the_guest_at_the_last_moment_is_not_lost() {
    use MaxwellRtFormat as F;
    // The new surface goes on past the end of the old one, and the guest writes there.
    let old = color(0x1000, (64, 32), Rows::Blocks(0), F::A8B8G8R8Unorm);
    let new = color(0x2000, (64, 64), Rows::Blocks(1), F::R32Uint);
    let written = noise(5, 0x100);
    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    bus.inner.write_bytes(MEMORY, &noise(9, MEMORY_LEN));
    let mut sink = sink_with("gpu");
    sink.clear(&old.clear(), &mut bus).unwrap();
    bus.write_before_mark = Some((MEMORY + 0x4F00, written.clone()));
    sink.clear(&new.clear(), &mut bus).unwrap();
    assert_eq!(sink.image.perf.hand_overs.load(Ordering::Relaxed), 1);
    sink.land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(sink.finish().unwrap().error_count, 0);
    assert_eq!(bus.inner.read_bytes(MEMORY + 0x4F00, 0x100), written);
}

#[test]
fn a_buffer_forgets_what_is_left_of_an_old_image_and_nothing_else() {
    use MaxwellRtFormat as F;
    // The new surface is in the middle of the old one, so there is a leftover on each side of it.
    let old = color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm);
    let new = color(0x2000, (64, 16), Rows::Blocks(1), F::R32Uint);
    let before = noise(9, MEMORY_LEN);
    let exact = draw_all("land", false, &[old, new]).memory;
    assert!(exact[0x1000..0x2000] != before[0x1000..0x2000]);
    for (mode, forgets) in [("land", false), ("forget", true)] {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &before);
        let mut sink = sink_with(&format!("gpu,image_to_buffer={mode}"));
        sink.clear(&old.clear(), &mut bus).unwrap();
        sink.clear(&new.clear(), &mut bus).unwrap();
        let owed: Vec<(u64, u64)> = (bus.producer_ranges.values())
            .flat_map(|(ranges, _)| ranges.iter().copied())
            .collect();
        let handle = sink.land_handle();

        let forgotten = handle.forget_leftovers(&owed).unwrap();
        assert_eq!(forgotten.len(), if forgets { 2 } else { 0 }, "{mode}");
        assert!(handle.forget_leftovers(&owed).unwrap().is_empty(), "{mode}");
        // The new surface owes its bytes as before, and the old ones stay out of guest memory.
        let landed = handle.land_all_dirty_surfaces(&mut bus).unwrap();
        assert_eq!(landed, if forgets { 1 } else { 3 }, "{mode}");
        let memory = bus.inner.read_bytes(MEMORY, MEMORY_LEN);
        assert!(memory[0x2000..0x3000] == exact[0x2000..0x3000], "{mode}");
        let around = if forgets { &before } else { &exact };
        assert!(memory[..0x2000] == around[..0x2000], "{mode}");
        assert!(memory[0x3000..] == around[0x3000..], "{mode}");
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }
}

#[test]
fn a_full_clear_ends_what_a_buffer_owes_under_it_and_nothing_else() {
    use MaxwellRtFormat as F;
    use MaxwellZetaFormat as Z;
    // One column of blocks of 0x400 bytes. The last one of the taller surface is only half full.
    let whole = color(0x1000, (16, 256), Rows::Blocks(1), F::A8B8G8R8Unorm);
    let taller = color(0x1000, (16, 312), Rows::Blocks(1), F::A8B8G8R8Unorm);
    let floats = depth(0x1000, (16, 256), Rows::Blocks(1), Z::Z32Float);
    let stencil = depth(0x1000, (16, 256), Rows::Blocks(1), Z::Z24UnormS8Uint);
    let full = |surface: Surface| Maxwell3dClearSnapshot {
        scissor: None,
        ..surface.clear()
    };
    let only_depth = Maxwell3dClearSnapshot {
        clear_s: false,
        ..full(stencil)
    };
    // Before the surfaces, in their full blocks, in the last rows, and in the room after those.
    let counters = [0x0800, 0x1400, 0x5D00, 0x5F00].map(|offset| MEMORY + offset);
    for (case, clear, drops, brings) in [
        ("color", full(whole), true, false),
        ("last block not full", full(taller), true, true),
        ("depth", full(floats), true, false),
        ("depth and stencil", full(stencil), true, false),
        ("a part of the pixels", whole.clear(), false, true),
        ("a part of the depth", floats.clear(), false, true),
        ("depth beside stencil", only_depth, false, true),
    ] {
        let run = |mode: GpuResidencyMode| {
            let mut bus = ResidentTestBus::new(0x6_0000_0000);
            bus.inner.write_bytes(MEMORY, &noise(9, MEMORY_LEN));
            let draw = counting_draw(&mut bus, &counters);
            let mut sink = written_ssbos::sink(mode);
            sink.draw(&draw, &mut bus).unwrap();
            sink.clear(&clear, &mut bus).unwrap();
            if mode == GpuResidencyMode::Resident {
                let buffers = sink.data.ssbo_content_cache.entries.values();
                let mut owners = buffers.map(|entry| ssbo_producer_id(entry.content_id));
                let owes = owners.any(|id| bus.producer_ranges.contains_key(&id));
                assert!(
                    !owes,
                    "{case}: memory waits for a buffer that nobody brings"
                );
                let dropped = &sink.image.perf.overwritten_buffers;
                assert_eq!(dropped.load(Ordering::Relaxed), u64::from(drops), "{case}");
                let piece = MEMORY / super::super::dirty_records::PIECE_BYTES;
                let was_read = sink.data.dirty_ssbos.is_in_read_history(piece);
                assert_eq!(was_read, brings, "{case}");
                // Whoever asks for a page gets all of its piece, which is the whole buffer here.
                let stays = sink.land_handle().dirty_ssbo_count();
                assert_eq!(stays, u64::from(!brings), "{case}");
            }
            sink.flush_dirty_ssbos(&mut bus).unwrap();
            sink.land_handle()
                .land_all_dirty_surfaces(&mut bus)
                .unwrap();
            written_ssbos::assert_clean(sink);
            bus.inner.read_bytes(MEMORY, MEMORY_LEN)
        };
        let expected = run(GpuResidencyMode::Exact);
        let got = run(GpuResidencyMode::Resident);
        let differs = expected.iter().zip(&got).position(|(a, b)| a != b);
        assert_eq!(differs, None, "{case}");
    }
}

#[test]
fn an_error_leaves_the_bytes_with_the_old_surface() {
    use MaxwellRtFormat as F;
    // The new surface is in the middle of the old one, so there are others for the rest.
    let old = color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm);
    let new = color(0x2000, (64, 16), Rows::Blocks(1), F::R32Uint);
    let through_memory = draw_all("land", false, &[old, new]);
    for failing in 1..=3 {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &noise(9, MEMORY_LEN));
        let mut sink = sink_with("gpu");
        sink.clear(&old.clear(), &mut bus).unwrap();
        let owners: Vec<u64> = bus.producer_ranges.keys().copied().collect();
        bus.failing_mark = Some(bus.mark_calls + failing);
        sink.clear(&new.clear(), &mut bus).unwrap_err();
        let left: Vec<u64> = bus.producer_ranges.keys().copied().collect();
        assert_eq!(left, owners, "mark {failing}");
        // The same operation works when it is tried again.
        sink.clear(&new.clear(), &mut bus).unwrap();
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        assert!(
            bus.inner.read_bytes(MEMORY, MEMORY_LEN) == through_memory.memory,
            "mark {failing}"
        );
    }
}

#[test]
fn try_hand_over_refuses_stale_snapshots() {
    use super::super::hand_over::{HandedOver, NextSurface};
    use crate::maxwell_3d::{SurfaceList, TargetFormat};
    use crate::maxwell_3d_state::Maxwell3dSampleCount;
    use crate::resident_surfaces::{
        ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta,
    };
    use std::sync::Arc;

    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    bus.inner.write_bytes(MEMORY, &noise(31, MEMORY_LEN));
    let mut sink = sink_with("gpu");
    let target = sink.image.compute_dummy_target;
    let key = ResidentSurfaceKey {
        phys_ranges: Arc::from([(MEMORY + 0x1000, 0x1000)]),
        width: 64,
        height: 16,
        depth: 1,
        is_3d: false,
        array_layers: 1,
        bpp_bytes: 4,
        layout: ResidentSurfaceLayout::Linear { pitch_bytes: 256 },
        sample_count: Maxwell3dSampleCount::S1,
        is_depth_stencil: false,
        canonical_format: ash::vk::Format::R8G8B8A8_UNORM,
        zeta_guest_format: None,
    };
    let packing = ResidentSurfacePackingMeta::Fermi2d {
        surface: viberden_gpu_core::maxwell::Fermi2dSurface {
            address: GpuVAddr::new(MEMORY + 0x1000),
            format: 0xD5,
            width: 64,
            height: 16,
            depth: 1,
            layer: 0,
            layout: viberden_gpu_core::maxwell::Fermi2dSurfaceLayout::Linear { pitch: 256 },
        },
        bpp_bytes: 4,
    };
    let next = NextSurface {
        key: &key,
        full_overwrite: false,
        image: Some((
            TargetFormat::Color(ash::vk::Format::R8G8B8A8_UNORM),
            &packing,
        )),
    };
    // Empty `SurfaceList` with `cached_mirror_epoch == 0` is stale relative to `mirror`.
    sink.image.cached_mirror_epoch = 0;
    let stale = SurfaceList::default();
    let mut work_seqs = sink.data.alloc_image_work_seqs();
    let res = sink
        .image
        .try_hand_over(&next, &[], &[], &target, &stale, &mut work_seqs, &mut bus)
        .unwrap();
    assert_eq!(res, HandedOver::Refused("old_snapshots"));
}

#[test]
fn try_hand_over_refuses_in_use_when_superseded_or_kept_whole() {
    use super::super::hand_over::{HandedOver, NextSurface};
    use crate::maxwell_3d::TargetFormat;
    use crate::maxwell_3d_state::Maxwell3dSampleCount;
    use crate::resident_surfaces::{
        ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta,
    };
    use std::sync::Arc;

    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    bus.inner.write_bytes(MEMORY, &noise(31, MEMORY_LEN));
    let mut sink = sink_with("gpu");
    let old = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(
            0x1000,
            (64, 64),
            Rows::Blocks(1),
            MaxwellRtFormat::A8B8G8R8Unorm,
        )
        .clear()
    };
    sink.clear(&old, &mut bus).unwrap();

    let old_snap = sink.image.mirror.list().iter().next().unwrap().clone();
    let old_id = old_snap.image_id;
    let old_key = old_snap.key.clone();
    let snapshots = sink.image.mirror.list().clone();
    let target = sink.image.compute_dummy_target;

    let next_key = ResidentSurfaceKey {
        phys_ranges: Arc::from([(bus.phys_offset + MEMORY + 0x1000, 0x1000)]),
        width: 64,
        height: 16,
        depth: 1,
        is_3d: false,
        array_layers: 1,
        bpp_bytes: 4,
        layout: ResidentSurfaceLayout::Linear { pitch_bytes: 256 },
        sample_count: Maxwell3dSampleCount::S1,
        is_depth_stencil: false,
        canonical_format: ash::vk::Format::R32_UINT,
        zeta_guest_format: None,
    };
    let packing = ResidentSurfacePackingMeta::Fermi2d {
        surface: viberden_gpu_core::maxwell::Fermi2dSurface {
            address: GpuVAddr::new(MEMORY + 0x1000),
            format: 0xE4,
            width: 64,
            height: 16,
            depth: 1,
            layer: 0,
            layout: viberden_gpu_core::maxwell::Fermi2dSurfaceLayout::Linear { pitch: 256 },
        },
        bpp_bytes: 4,
    };
    let next = NextSurface {
        key: &next_key,
        full_overwrite: true,
        image: Some((TargetFormat::Color(ash::vk::Format::R32_UINT), &packing)),
    };
    let kept_old = NextSurface {
        key: &old_key,
        full_overwrite: false,
        image: None,
    };
    let mut work_seqs = sink.data.alloc_image_work_seqs();
    let res_superseded = sink
        .image
        .try_hand_over(
            &next,
            &[],
            &[old_id],
            &target,
            &snapshots,
            &mut work_seqs,
            &mut bus,
        )
        .unwrap();
    assert_eq!(res_superseded, HandedOver::Refused("in_use"));

    let res_kept = sink
        .image
        .try_hand_over(
            &next,
            &[kept_old],
            &[],
            &target,
            &snapshots,
            &mut work_seqs,
            &mut bus,
        )
        .unwrap();
    assert_eq!(res_kept, HandedOver::Refused("in_use"));
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn chained_hand_overs_in_one_op_use_distinct_work_seqs() {
    use MaxwellRtFormat as F;
    // One 64x32 block-linear surface spans 0x1000..0x3000. A single combined clear of color
    // (0x1000..0x2000) and depth (0x2000..0x3000) triggers two chained hand-overs in one op:
    // the first splits the old surface into color + rest(0x2000..0x3000), and the second hands
    // rest over to depth. Both must get distinct WorkSeqs or the page ledger rejects the second
    // write as "two writers at one position".
    let old = color(0x1000, (64, 32), Rows::Blocks(0), F::A8B8G8R8Unorm);
    let rt_clear = color(0x1000, (64, 16), Rows::Blocks(0), F::A8B8G8R8Unorm).clear();
    let z_clear = depth(
        0x2000,
        (64, 16),
        Rows::Blocks(0),
        MaxwellZetaFormat::Z32Float,
    )
    .clear();
    let combined = Maxwell3dClearSnapshot {
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: true,
        clear_s: false,
        rt: rt_clear.rt,
        zeta: z_clear.zeta,
        ..rt_clear
    };
    let outcomes = ["land", "gpu"].map(|alias| {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &noise(9, MEMORY_LEN));
        let mut sink = sink_with(alias);
        sink.clear(&old.clear(), &mut bus).unwrap();
        sink.clear(&combined, &mut bus).unwrap();
        let ways = (
            sink.image.perf.hand_overs.load(Ordering::Relaxed),
            bus.land_calls,
        );
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        (ways, bus.inner.read_bytes(MEMORY, MEMORY_LEN))
    });
    let [(through_memory, expected), (on_gpu, got)] = outcomes;
    assert_eq!((through_memory.0, through_memory.1 > 0), (0, true));
    assert_eq!(on_gpu, (2, 0));
    assert!(expected == got, "guest memory differs");
}

#[test]
fn in_place_trim_full_overwrite_keeps_untouched_bytes_without_leftovers() {
    use MaxwellRtFormat as F;
    let old = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm).clear()
    };
    let new = color(0x1000, (64, 32), Rows::Blocks(1), F::R32Uint);
    let whole_new = Maxwell3dClearSnapshot {
        scissor: None,
        ..new.clear()
    };
    let outcomes = ["land", "gpu"].map(|alias| {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &noise(11, MEMORY_LEN));
        let mut sink = sink_with(alias);
        sink.clear(&old, &mut bus).unwrap();
        sink.clear(&whole_new, &mut bus).unwrap();
        let stats = (
            sink.image.perf.hand_overs.load(Ordering::Relaxed),
            sink.image.perf.in_place_trims.load(Ordering::Relaxed),
            bus.land_calls,
            sink.image.mirror.len(),
        );
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        (stats, bus.inner.read_bytes(MEMORY, MEMORY_LEN))
    });
    let [(_, expected), (on_gpu, got)] = outcomes;
    assert_eq!(on_gpu, (1, 1, 0, 2));
    assert!(expected == got, "guest memory differs after in-place trim");
}

#[test]
fn second_full_overwrite_covering_remaining_half_retires_trimmed_surface() {
    use MaxwellRtFormat as F;
    let old = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm).clear()
    };
    let first = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 32), Rows::Blocks(1), F::R32Uint).clear()
    };
    let second = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x3000, (64, 32), Rows::Blocks(1), F::R32Uint).clear()
    };
    let outcomes = ["land", "gpu"].map(|alias| {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &noise(13, MEMORY_LEN));
        let mut sink = sink_with(alias);
        sink.clear(&old, &mut bus).unwrap();
        sink.clear(&first, &mut bus).unwrap();
        sink.clear(&second, &mut bus).unwrap();
        let stats = (
            sink.image.perf.hand_overs.load(Ordering::Relaxed),
            sink.image.perf.in_place_trims.load(Ordering::Relaxed),
            bus.land_calls,
            sink.image.mirror.len(),
        );
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        (stats, bus.inner.read_bytes(MEMORY, MEMORY_LEN))
    });
    let [(_, expected), (on_gpu, got)] = outcomes;
    // First full overwrite trims `old` in place; second covers `old`'s remaining half and retires
    // it directly without another hand-over or landing.
    assert_eq!(on_gpu, (1, 1, 0, 2));
    assert!(
        expected == got,
        "guest memory differs after retiring trimmed surface"
    );
}

#[test]
fn partial_draw_spanning_trimmed_and_new_surface_combines_both_via_plan_owned() {
    use MaxwellRtFormat as F;
    let old = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm).clear()
    };
    let half = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 32), Rows::Blocks(1), F::R32Uint).clear()
    };
    // Partial clear (with scissor -> `full_overwrite == false`) spans both `half` ([0x2000..0x3000))
    // and the remaining trimmed `old` ([0x3000..0x4000)).
    let span = color(0x2000, (64, 32), Rows::Blocks(1), F::R16G16Uint).clear();
    let outcomes = ["land", "gpu"].map(|alias| {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &noise(17, MEMORY_LEN));
        let mut sink = sink_with(alias);
        sink.clear(&old, &mut bus).unwrap();
        sink.clear(&half, &mut bus).unwrap();
        sink.clear(&span, &mut bus).unwrap();
        let stats = (
            sink.image.perf.hand_overs.load(Ordering::Relaxed),
            sink.image.perf.in_place_trims.load(Ordering::Relaxed),
            bus.land_calls,
        );
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        (stats, bus.inner.read_bytes(MEMORY, MEMORY_LEN))
    });
    let [(_, expected), (on_gpu, got)] = outcomes;
    assert_eq!(on_gpu, (2, 1, 0));
    assert!(
        expected == got,
        "guest memory differs after partial draw over trimmed + new sources"
    );
}

#[test]
fn forget_leftovers_trims_partial_surface_in_place_without_landing() {
    use MaxwellRtFormat as F;
    let old = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm).clear()
    };
    let mid = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x2000, (64, 16), Rows::Blocks(1), F::R32Uint).clear()
    };
    let before = noise(19, MEMORY_LEN);
    let exact = {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &before);
        let mut sink = sink_with("land");
        sink.clear(&old, &mut bus).unwrap();
        sink.clear(&mid, &mut bus).unwrap();
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        bus.inner.read_bytes(MEMORY, MEMORY_LEN)
    };
    assert!(exact[0x1000..0x2000] != before[0x1000..0x2000]);
    assert!(exact[0x3000..0x5000] != before[0x3000..0x5000]);

    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    bus.inner.write_bytes(MEMORY, &before);
    let mut sink = sink_with("gpu,image_to_buffer=forget");
    sink.clear(&old, &mut bus).unwrap();
    sink.clear(&mid, &mut bus).unwrap();
    assert_eq!(sink.image.perf.in_place_trims.load(Ordering::Relaxed), 1);

    let handle = sink.land_handle();
    let lead_phys = bus.phys_offset + MEMORY + 0x1000;
    // Forget ONLY the leading slice [0x1000..0x2000) of trimmed `old`; keep [0x3000..0x5000).
    let forgotten = handle.forget_leftovers(&[(lead_phys, 0x1000)]).unwrap();
    assert_eq!(forgotten.discarded, [] as [u64; 0]);
    assert_eq!(forgotten.trimmed.len(), 1);
    assert_eq!(forgotten.trimmed[0].1, [(lead_phys, 0x1000)]);
    // Re-forgetting the same range is a no-op.
    assert!(
        handle
            .forget_leftovers(&[(lead_phys, 0x1000)])
            .unwrap()
            .is_empty()
    );

    let landed = handle.land_all_dirty_surfaces(&mut bus).unwrap();
    assert_eq!(landed, 2);
    let memory = bus.inner.read_bytes(MEMORY, MEMORY_LEN);
    assert!(
        memory[..0x2000] == before[..0x2000],
        "forgotten leading slice was written"
    );
    assert!(
        memory[0x2000..0x3000] == exact[0x2000..0x3000],
        "mid surface mismatch"
    );
    assert!(
        memory[0x3000..0x5000] == exact[0x3000..0x5000],
        "untouched trailing slice mismatch"
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn redrawing_same_key_after_in_place_trim_succeeds_without_in_use_refusal() {
    use MaxwellRtFormat as F;
    // Frame N draws K ([0x1000..0x5000)), then a smaller full overwrite trims K in place.
    // Frame N+1 redraws the exact same key K (both partial and full): partial K must NOT trigger
    // a false `in_use` refusal against `kept` containing K.
    let key_k = color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm);
    let initial_k = Maxwell3dClearSnapshot {
        scissor: None,
        ..key_k.clear()
    };
    let half = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 32), Rows::Blocks(1), F::R32Uint).clear()
    };
    for full_redraw in [false, true] {
        let redraw_k = if full_redraw {
            Maxwell3dClearSnapshot {
                scissor: None,
                ..key_k.clear()
            }
        } else {
            key_k.clear()
        };
        let outcomes = ["land", "gpu"].map(|alias| {
            let mut bus = ResidentTestBus::new(0x6_0000_0000);
            bus.inner.write_bytes(MEMORY, &noise(23, MEMORY_LEN));
            let mut sink = sink_with(alias);
            sink.clear(&initial_k, &mut bus).unwrap();
            sink.clear(&half, &mut bus).unwrap();
            sink.clear(&redraw_k, &mut bus).unwrap();
            let stats = (
                sink.image.perf.hand_overs.load(Ordering::Relaxed),
                sink.image.perf.in_place_trims.load(Ordering::Relaxed),
                bus.land_calls,
            );
            sink.land_handle()
                .land_all_dirty_surfaces(&mut bus)
                .unwrap();
            assert_eq!(sink.finish().unwrap().error_count, 0);
            (stats, bus.inner.read_bytes(MEMORY, MEMORY_LEN))
        });
        let [(_, expected), (on_gpu, got)] = outcomes;
        // Partial redraw triggers a second GPU hand-over (combining trimmed K + half) with 0
        // landings; full redraw supersedes both trimmed K and half directly with 0 landings.
        let expected_ho = if full_redraw { 1 } else { 2 };
        assert_eq!(on_gpu, (expected_ho, 1, 0), "full_redraw={full_redraw}");
        assert!(
            expected == got,
            "guest memory mismatch full_redraw={full_redraw}"
        );
    }
}

#[test]
fn stale_trim_after_forget_leftovers_does_not_restore_forgotten_range_and_advances_gen() {
    use super::super::worker::{ActiveSessionKey, OptimisticSurfaceSync, WorkerMsg};
    use crate::maxwell_3d::{TargetFormat, TrimAndCreateSurfaceReq};
    use crate::maxwell_3d_state::Maxwell3dSampleCount;
    use crate::resident_surfaces::{
        ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta,
    };
    use ash::vk;
    use std::sync::{Arc, mpsc};
    use viberden_gpu_core::maxwell::{Fermi2dSurface, Fermi2dSurfaceLayout};

    use MaxwellRtFormat as F;
    let old = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm).clear()
    };
    let mid = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x2000, (64, 16), Rows::Blocks(1), F::R32Uint).clear()
    };
    let before = noise(29, MEMORY_LEN);
    let exact = {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        bus.inner.write_bytes(MEMORY, &before);
        let mut sink = sink_with("land");
        sink.clear(&old, &mut bus).unwrap();
        sink.clear(&mid, &mut bus).unwrap();
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        bus.inner.read_bytes(MEMORY, MEMORY_LEN)
    };

    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    bus.inner.write_bytes(MEMORY, &before);
    let mut sink = sink_with("gpu,image_to_buffer=forget");
    sink.clear(&old, &mut bus).unwrap();
    sink.clear(&mid, &mut bus).unwrap();
    assert_eq!(sink.image.perf.in_place_trims.load(Ordering::Relaxed), 1);

    let old_id = sink
        .image
        .mirror
        .list()
        .iter()
        .find(|s| s.is_partial())
        .unwrap()
        .image_id;
    let query_gen = |sink: &mut VkMaxwell3dSink| {
        let (tx, rx) = mpsc::sync_channel(1);
        sink.image
            .ensure_worker_flushed()
            .unwrap()
            .send(WorkerMsg::CheckProducerGen {
                image_id: old_id,
                reply: tx,
            })
            .unwrap();
        rx.recv().unwrap().unwrap()
    };
    let gen1 = query_gen(&mut sink);

    let handle = sink.land_handle();
    let lead_phys = bus.phys_offset + MEMORY + 0x1000;
    assert_eq!(
        handle
            .forget_leftovers(&[(lead_phys, 0x1000)])
            .unwrap()
            .trimmed
            .len(),
        1
    );
    let gen2 = query_gen(&mut sink);
    assert!(gen2 > gen1, "forget_leftovers trim must bump producer_gen");

    let sentinel = [0x7Eu8; 0x1000];
    bus.inner.write_bytes(MEMORY + 0x1000, &sentinel);

    // Send a stale TrimAndCreateSurfaceAsync carrying `{R, A}` computed before `forget_leftovers`
    // removed `R`: the worker must intersect with current owned rows so `R` is NOT restored.
    let tail_key = ResidentSurfaceKey {
        phys_ranges: Arc::from([(lead_phys + 0x3000, 0x1000)]),
        width: 64,
        height: 16,
        depth: 1,
        is_3d: false,
        array_layers: 1,
        bpp_bytes: 4,
        layout: ResidentSurfaceLayout::Linear { pitch_bytes: 256 },
        sample_count: Maxwell3dSampleCount::S1,
        is_depth_stencil: false,
        canonical_format: vk::Format::R32_UINT,
        zeta_guest_format: None,
    };
    let tail_packing = ResidentSurfacePackingMeta::Fermi2d {
        surface: Fermi2dSurface {
            address: GpuVAddr::new(0),
            format: 0xE4,
            width: 64,
            height: 16,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::Linear { pitch: 256 },
        },
        bpp_bytes: 4,
    };
    let stale_owned = Arc::from([(lead_phys, 0x1000), (lead_phys + 0x2000, 0x1000)]);
    let sync = OptimisticSurfaceSync {
        pre_mark_seq: 0,
        expected_surface_count: 0,
        expected_dirty_count: 0,
    };
    sink.image
        .ensure_worker_flushed()
        .unwrap()
        .send(WorkerMsg::TrimAndCreateSurfaceAsync {
            target: ActiveSessionKey::single(64, 16, F::R32Uint, None, Maxwell3dSampleCount::S1),
            req: Box::new(TrimAndCreateSurfaceReq {
                target_key: tail_key,
                format: TargetFormat::Color(vk::Format::R32_UINT),
                packing: tail_packing,
                image_id: 999_001,
                removed_source_ids: Vec::new(),
                trimmed_sources: vec![(old_id, stale_owned)],
            }),
            optimistic_sync: sync,
        })
        .unwrap();
    assert!(
        query_gen(&mut sink) > gen2,
        "in-place trim must bump producer_gen"
    );

    let _ = handle.land_all_dirty_surfaces(&mut bus).unwrap();
    let memory = bus.inner.read_bytes(MEMORY, MEMORY_LEN);
    assert_eq!(&memory[0x1000..0x2000], &sentinel[..]);
    assert_eq!(&memory[0x3000..0x4000], &exact[0x3000..0x4000]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn evict_resident_surfaces_removes_clean_entry_and_reports_remaining_dirty_count() {
    use super::super::worker::WorkerMsg;
    use std::sync::mpsc;

    use MaxwellRtFormat as F;
    let s1 = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 16), Rows::Blocks(0), F::A8B8G8R8Unorm).clear()
    };
    let s2 = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x5000, (64, 16), Rows::Blocks(0), F::A8B8G8R8Unorm).clear()
    };
    let s3 = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x9000, (64, 16), Rows::Blocks(0), F::A8B8G8R8Unorm).clear()
    };
    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    bus.inner.write_bytes(MEMORY, &noise(41, MEMORY_LEN));
    let mut sink = sink_with("gpu");

    // Draw s1 and land it so it becomes clean, then draw s2 and s3 (2 dirty surfaces remain).
    sink.clear(&s1, &mut bus).unwrap();
    let clean_id = sink.image.mirror.list().iter().next().unwrap().image_id;
    sink.land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    sink.clear(&s2, &mut bus).unwrap();
    sink.clear(&s3, &mut bus).unwrap();

    let (tx, rx) = mpsc::sync_channel(1);
    sink.image
        .ensure_worker_flushed()
        .unwrap()
        .send(WorkerMsg::EvictResidentSurfaces {
            image_ids: vec![clean_id],
            reply: tx,
        })
        .unwrap();
    let remaining_dirty = rx.recv().unwrap();
    assert_eq!(remaining_dirty, 2);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn pre_land_and_optimistic_trim_handle_partial_eviction_supersede_and_topology() {
    use super::super::hand_over::NextSurface;
    use std::sync::Arc;

    use MaxwellRtFormat as F;
    let key_k = color(0x1000, (64, 64), Rows::Blocks(1), F::A8B8G8R8Unorm);
    let s1 = Maxwell3dClearSnapshot {
        scissor: None,
        ..key_k.clear()
    };
    let half = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x1000, (64, 32), Rows::Blocks(1), F::R32Uint).clear()
    };
    let s2 = Maxwell3dClearSnapshot {
        scissor: None,
        ..color(0x9000, (64, 16), Rows::Blocks(0), F::A8B8G8R8Unorm).clear()
    };
    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    bus.inner.write_bytes(MEMORY, &noise(43, MEMORY_LEN));
    let mut sink = sink_with("gpu");

    // 1) `apply_optimistic_surface_updates_with_trims` with ONLY `trimmed` non-empty must bump
    //    `topology_epoch`.
    sink.clear(&s1, &mut bus).unwrap();
    let k_snap = sink.image.mirror.list().iter().next().unwrap().clone();
    let topo_before = sink.image.topology_epoch.load(Ordering::Acquire);
    let _ = sink.image.apply_optimistic_surface_updates_with_trims(
        Vec::new(),
        &[],
        &[(
            k_snap.image_id,
            Arc::from([(bus.phys_offset + MEMORY + 0x3000, 0x2000)]),
        )],
        false,
    );
    assert!(sink.image.topology_epoch.load(Ordering::Acquire) > topo_before);

    // 2) `pre_land_for_resident_keys` with `full_overwrite = true`:
    //    - A whole surface with the SAME key `K` is NOT superseded.
    //    - A partial surface with the SAME key `K` IS superseded.
    let mut bus2 = ResidentTestBus::new(0x6_0000_0000);
    bus2.inner.write_bytes(MEMORY, &noise(43, MEMORY_LEN));
    let mut sink2 = sink_with("gpu");
    sink2.clear(&s1, &mut bus2).unwrap();
    let whole_k = sink2.image.mirror.list().iter().next().unwrap().clone();
    let target = sink2.image.compute_dummy_target;
    let next_k = NextSurface {
        key: &whole_k.key,
        full_overwrite: true,
        image: None,
    };
    let mut snaps2 = sink2.image.mirror.list();
    let mut work_seqs = sink2.data.alloc_image_work_seqs();
    let pre_whole = sink2
        .image
        .pre_land_for_resident_keys(&[next_k], &mut snaps2, &target, &mut work_seqs, &mut bus2)
        .unwrap();
    assert_eq!(pre_whole.superseded, [] as [u64; 0]);
    assert!(sink2.image.mirror.get(&whole_k.key).is_some());

    // Trim `K` in place via `half`, then call `pre_land_for_resident_keys` for full overwrite `K`:
    // partial `K` must be superseded.
    sink2.clear(&half, &mut bus2).unwrap();
    let partial_k_id = sink2
        .image
        .mirror
        .list()
        .iter()
        .find(|s| s.is_partial())
        .unwrap()
        .image_id;
    let next_k_again = NextSurface {
        key: &whole_k.key,
        full_overwrite: true,
        image: None,
    };
    let mut snaps2b = sink2.image.mirror.list();
    let mut work_seqs = sink2.data.alloc_image_work_seqs();
    let pre_partial = sink2
        .image
        .pre_land_for_resident_keys(
            &[next_k_again],
            &mut snaps2b,
            &target,
            &mut work_seqs,
            &mut bus2,
        )
        .unwrap();
    assert!(pre_partial.superseded.contains(&partial_k_id));

    // 3) Budget eviction in `pre_land_for_resident_keys`:
    //    With a tiny VRAM budget, an unrelated surface AND a partial surface with the same key as
    //    `target_keys[1]` are evicted, while a whole surface matching `target_keys[0]` is kept.
    let mut bus3 = ResidentTestBus::new(0x6_0000_0000);
    bus3.inner.write_bytes(MEMORY, &noise(43, MEMORY_LEN));
    let mut sink3 = sink_with("gpu");
    sink3.clear(&s1, &mut bus3).unwrap();
    sink3.clear(&half, &mut bus3).unwrap();
    sink3.clear(&s2, &mut bus3).unwrap();
    let s2_snap = sink3
        .image
        .mirror
        .list()
        .iter()
        .find(|s| !s.is_partial() && s.key.height == 16)
        .unwrap()
        .clone();
    let evicted_partial_id = sink3
        .image
        .mirror
        .list()
        .iter()
        .find(|s| s.is_partial())
        .unwrap()
        .image_id;
    sink3.image.device_local_bytes.store(1, Ordering::Release);
    sink3.image.pre_land_under_budget = false;
    let next_s2 = NextSurface {
        key: &s2_snap.key,
        full_overwrite: false,
        image: None,
    };
    let next_k_target = NextSurface {
        key: &whole_k.key,
        full_overwrite: false,
        image: None,
    };
    let mut snaps3: crate::maxwell_3d::SurfaceList = sink3
        .image
        .mirror
        .list()
        .iter()
        .cloned()
        .map(|mut s| {
            s.footprint_bytes = if s.image_id == s2_snap.image_id {
                1
            } else {
                2 << 30
            };
            s
        })
        .collect();
    let mut work_seqs = sink3.data.alloc_image_work_seqs();
    let _ = sink3
        .image
        .pre_land_for_resident_keys(
            &[next_s2, next_k_target],
            &mut snaps3,
            &target,
            &mut work_seqs,
            &mut bus3,
        )
        .unwrap();
    assert_eq!(sink3.image.perf.pre_land_evicts.load(Ordering::Relaxed), 2);
    assert!(snaps3.iter().any(|s| s.image_id == s2_snap.image_id));
    assert!(!snaps3.iter().any(|s| s.image_id == evicted_partial_id));

    assert_eq!(sink.finish().unwrap().error_count, 0);
    assert_eq!(sink2.finish().unwrap().error_count, 0);
    assert_eq!(sink3.finish().unwrap().error_count, 0);
}
