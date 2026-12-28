//! Textures whose handle a program computes, read through the heap that holds the guest's pool.

use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::Maxwell3dScissor as CoreScissor;
use viberden_gpu_core::maxwell::{GpuMemoryReader, Maxwell3dDescriptorPool, Maxwell3dDrawSink};
use viberden_policy::GpuResidencyMode;
use viberden_shader::{MaxwellHeader, PixelImap};
use viberden_types::GpuVAddr;

use super::super::tic::compute_block_linear_mip_layout_stack;
use super::drawn_textures::{
    BLUE, CONSTANTS, GREEN, LINE, PLAIN, RED, SIDE, Scene, TARGET, TEXTURE, block_surface, bytes_of,
};
use super::{
    PRED_PT, build_shader_stream, enc_exit, enc_ipa, enc_ldc_b32, enc_texs_rgba_2d,
    make_tic_a8b8g8r8, make_tsc,
};

const POOL: u64 = 0x0100_0000;
const TEXTURE_SAMPLERS: u64 = 0x0024_0000;
const NOTHING: [u8; 4] = [0; 4];

/// `TEX.B R0, [Rx], handle R4, RGBA` for the number of the register at bit 8.
const TEX_B: u64 = (0xDE80 << 48) | (7 << 51) | (0xF << 31) | (4 << 20) | PRED_PT;
/// `R4 = R4 & 0xFFFFF`
const HANDLE: u64 = (0x0400 << 48) | (0xF_FFFF << 20) | PRED_PT | (4 << 8) | 4;

/// A renderer whose program shows the texture in the slot of the pool that a constant names.
struct Heap {
    scene: Scene,
}

/// The colour of texture `number`.
fn color(number: u32) -> [u8; 4] {
    [0x40 + u8::try_from(number).unwrap(), 0x80, 0x20, 0xFF]
}

/// The descriptor of texture `number`.
fn header(number: u32) -> [u32; 8] {
    let at = TEXTURE + u64::from(number) * 0x1000;
    make_tic_a8b8g8r8(at, SIDE, SIDE, false, SIDE * 4, 1)
}

impl Heap {
    fn new(slots: u32) -> Self {
        Self::of_kind(PLAIN, slots, "image_alias=land")
    }

    /// The program reads textures of kind `kind`.
    fn of_kind(kind: u64, slots: u32, policy: &str) -> Self {
        let mut scene = Scene::with_policy(GpuResidencyMode::Resident, policy);
        let interpolated = [
            PixelImap::Perspective,
            PixelImap::Perspective,
            PixelImap::Unused,
            PixelImap::Unused,
        ];
        let fragment = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[(0, interpolated)], 0xF, false),
            &[
                enc_ldc_b32(4, 0, 0),
                HANDLE,
                enc_ipa(2, 0x20),
                enc_ipa(3, 0x21),
                TEX_B | (kind << 28) | (2 << 8),
                enc_exit(),
            ],
        );
        scene.set_fragment_program(&fragment);
        scene.bus.inner.map_zero(POOL, slots as usize * 32);
        scene.show.tic_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(POOL),
            limit: slots - 1,
        };
        let mut heap = Self { scene };
        heap.read_level(0);
        for number in 0..8 {
            let texels = color(number).repeat((SIDE * SIDE) as usize);
            let at = TEXTURE + u64::from(number) * 0x1000;
            heap.scene.bus.cpu_write(at, &texels);
        }
        heap
    }

    fn put(&mut self, slot: u32, header: [u32; 8]) {
        let words = header.map(u32::to_le_bytes).concat();
        self.scene
            .bus
            .cpu_write(POOL + u64::from(slot) * 32, &words);
    }

    /// Makes the program read level `level` of every texture.
    fn read_level(&mut self, level: u32) {
        let mut sampler = make_tsc(2, 2, 1, 1);
        sampler[1] = (sampler[1] & !(3 << 6)) | (2 << 6);
        sampler[2] = (level << 8) | (level << 20);
        let bytes = sampler.map(u32::to_le_bytes).concat();
        self.scene.bus.cpu_write(TEXTURE_SAMPLERS, &bytes);
    }

    fn draw(&mut self) {
        let Scene {
            sink, show, bus, ..
        } = &mut self.scene;
        sink.draw(show, bus).unwrap();
    }

    /// What a program reads through slot `slot`.
    fn show(&mut self, slot: u32) -> [u8; 4] {
        self.scene.bus.cpu_write(CONSTANTS, &slot.to_le_bytes());
        self.draw();
        self.target()
    }

    /// What the last draw left.
    fn target(&mut self) -> [u8; 4] {
        self.land(TARGET);
        let mut texel = [0; 4];
        self.scene
            .bus
            .read_gpu(GpuVAddr::new(TARGET), &mut texel)
            .unwrap();
        texel
    }

    /// Brings what the GPU drew at `at` to guest memory.
    fn land(&mut self, at: u64) {
        let bus = &mut self.scene.bus;
        let surface = [(bus.phys_offset + at, u64::from(SIDE * SIDE * 4))];
        self.scene
            .sink
            .land_handle()
            .land_overlapping_phys_ranges(&surface, bus)
            .unwrap();
    }

    /// How many times every descriptor was looked at.
    fn full_walks(&self) -> u64 {
        let perf = &self.scene.sink.image.perf;
        [
            &perf.heap_misses_tic,
            &perf.heap_misses_mirror,
            &perf.heap_misses_watch,
            &perf.heap_misses_other,
        ]
        .iter()
        .map(|count| count.load(Ordering::Relaxed))
        .sum()
    }

    fn finish(self) {
        let report = self.scene.sink.finish().unwrap();
        assert_eq!(report.error_count, 0, "{:?}", report.messages);
        assert_eq!(report.warning_count, 0, "{:?}", report.messages);
    }
}

#[test]
fn a_ring_of_descriptors_is_looked_at_once_and_shows_what_each_slot_says() {
    let mut heap = Heap::new(64);
    // Five textures written over and over into the next slots, one of them anew each time.
    for frame in 0..16 {
        let first = frame * 4 % 64;
        let new = 4 + frame / 4;
        for (slot, texture) in (first..).zip([0, 1, 2, new]) {
            heap.put(slot, header(texture));
        }
        for (slot, texture) in (first..).zip([0, 1, 2, new]) {
            assert_eq!(
                heap.show(slot),
                color(texture),
                "frame {frame}, slot {slot}"
            );
        }
        // Those of the first frame are still there.
        assert_eq!(heap.show(3), color(4), "frame {frame}");
        let kept = heap.scene.sink.image.cached_bindless_heap.as_ref().unwrap();
        let places = kept.places.taken().count();
        assert_eq!(places, 4 + frame as usize / 4, "frame {frame}");
    }
    heap.put(3, [0; 8]);
    assert_eq!(heap.show(3), NOTHING);
    assert_eq!(heap.show(7), color(4));
    assert_eq!(heap.full_walks(), 1);
    heap.finish();
}

#[test]
fn a_pool_larger_than_the_heap_is_read_to_its_end() {
    let slots = 33_000;
    let mut heap = Heap::new(slots);
    heap.put(slots - 1, header(5));
    heap.put(0, header(1));
    assert_eq!(heap.show(slots - 1), color(5));
    assert_eq!(heap.show(0), color(1));
    assert_eq!(heap.show(slots), NOTHING);
    assert_eq!(heap.show(0xF_FFFF), NOTHING);
    // It moves to another place, which the end of the pool shows as well.
    heap.put(slots - 1, header(6));
    assert_eq!(heap.show(slots - 1), color(6));
    heap.finish();
}

#[test]
fn a_texture_that_lacks_memory_shows_what_it_gets_after_its_slot_changed() {
    const PARTLY: u64 = 0x0060_0000;
    let page_of = |color: [f32; 4]| bytes_of(color).repeat(0x400);
    let mut sparse = make_tic_a8b8g8r8(PARTLY, 64, 32, false, 256, 1);
    sparse[5] |= 1 << 30;
    // Its slot is the only one that changes, or one of several.
    for others in [0, 2] {
        let mut heap = Heap::new(8);
        heap.put(1, header(1));
        assert_eq!(heap.show(1), color(1));
        let second_page = PARTLY + 0x1000;
        heap.scene.bus.inner.write_bytes(second_page, &page_of(RED));

        heap.put(2, sparse);
        for other in 0..others {
            heap.put(3 + other, header(3 + other));
        }
        assert_eq!(heap.show(2), NOTHING);
        assert_eq!(heap.show(1), color(1));
        // Nothing that was mapped before changes.
        heap.scene.bus.inner.write_bytes(PARTLY, &page_of(GREEN));
        heap.scene.bus.mapping_gen += 1;
        assert_eq!(heap.show(2), bytes_of(GREEN), "{others}");
        heap.scene.bus.cpu_write(PARTLY, &page_of(BLUE));
        assert_eq!(heap.show(2), bytes_of(BLUE), "{others}");
        heap.finish();
    }
}

#[test]
fn a_draw_of_no_vertices_leaves_the_heap_as_the_next_draw_expects_it() {
    let mut heap = Heap::new(8);
    heap.put(1, header(1));
    assert_eq!(heap.show(1), color(1));

    heap.put(2, header(2));
    let mut nothing = heap.scene.show.clone();
    nothing.vertex_count = 0;
    heap.scene.sink.draw(&nothing, &mut heap.scene.bus).unwrap();
    assert_eq!(heap.show(2), color(2));
    assert_eq!(heap.show(1), color(1));
    assert_eq!(heap.full_walks(), 1);
    heap.finish();
}

#[test]
fn a_draw_that_fails_on_its_way_does_not_take_descriptors_with_it() {
    let mut heap = Heap::new(8);
    heap.put(1, header(1));
    assert_eq!(heap.show(1), color(1));

    heap.put(2, header(2));
    // The target is in guest memory again, so the draw says first that it owes it.
    heap.scene.bus.failing_mark = Some(heap.scene.bus.mark_calls + 1);
    let failed = heap.scene.sink.draw(&heap.scene.show, &mut heap.scene.bus);
    assert!(failed.is_err());
    assert_eq!(heap.show(2), color(2));
    assert_eq!(heap.show(1), color(1));
    heap.finish();
}

#[test]
fn a_surface_shows_through_every_slot_over_its_memory_for_as_long_as_it_holds_the_latest() {
    const DRAWN: u64 = TEXTURE + 0x8000;
    let mut heap = Heap::new(16);
    let mut surfaces = Vec::new();
    for number in 0..3_u32 {
        let at = DRAWN + u64::from(number) * 0x1000;
        surfaces.push(block_surface(at, SIDE, SIDE, 0));
        let words = make_tic_a8b8g8r8(at, SIDE, SIDE, true, 0, 1);
        heap.put(number, words);
        heap.put(number + 8, words);
        heap.scene.bus.cpu_write(at, &[0x11; 0x1000]);
    }
    let shown = |heap: &mut Heap| [0, 1, 2, 8, 9, 10].map(|slot| heap.show(slot));
    let [guest, red, green, blue] = [[0x11; 4], bytes_of(RED), bytes_of(GREEN), bytes_of(BLUE)];
    assert_eq!(shown(&mut heap), [guest; 6]);

    // They come one by one, and are drawn into again.
    heap.scene.paint(surfaces[1], 0, RED);
    assert_eq!(shown(&mut heap), [guest, red, guest, guest, red, guest]);
    heap.scene.paint(surfaces[2], 0, GREEN);
    assert_eq!(shown(&mut heap), [guest, red, green, guest, red, green]);
    heap.scene.paint(surfaces[1], 0, BLUE);
    assert_eq!(shown(&mut heap), [guest, blue, green, guest, blue, green]);
    // A descriptor that only now names one of them.
    heap.put(0, make_tic_a8b8g8r8(DRAWN + 0x2000, SIDE, SIDE, true, 0, 1));
    assert_eq!(shown(&mut heap), [green, blue, green, guest, blue, green]);

    // Once it is in guest memory, the guest may write there.
    heap.land(DRAWN + 0x1000);
    assert_eq!(shown(&mut heap), [green, blue, green, guest, blue, green]);
    heap.scene.bus.cpu_write(DRAWN + 0x1000, &[0x77; 0x1000]);
    let written = [0x77; 4];
    let after_write = [green, written, green, guest, written, green];
    assert_eq!(shown(&mut heap), after_write);
    heap.scene.paint(surfaces[1], 0, RED);
    assert_eq!(shown(&mut heap), [green, red, green, guest, red, green]);
    assert_eq!(heap.full_walks(), 1);
    heap.finish();
}

/// A slot that gets a descriptor over an old surface shows memory until the surface is drawn again.
#[test]
fn a_new_slot_over_an_old_surface_shows_what_is_drawn_there_later() {
    const DRAWN: u64 = TEXTURE + 0x8000;
    let mut heap = Heap::new(16);
    let surface = block_surface(DRAWN, SIDE, SIDE, 0);
    heap.put(1, header(1));
    heap.scene.paint(surface, 0, RED);
    heap.land(DRAWN);
    heap.scene.bus.cpu_write(DRAWN, &[0x77; 0x1000]);
    assert_eq!(heap.show(1), color(1));
    heap.put(3, make_tic_a8b8g8r8(DRAWN, SIDE, SIDE, true, 0, 1));
    assert_eq!(heap.show(3), [0x77; 4]);
    heap.scene.paint(surface, 0, GREEN);
    assert_eq!(heap.show(3), bytes_of(GREEN));
    assert_eq!(heap.full_walks(), 1);
    heap.finish();
}

#[test]
fn a_line_over_a_surface_shows_its_latest_first_row_without_a_trip_through_memory() {
    const DRAWN: u64 = TEXTURE + 0x8000;
    let mut heap = Heap::of_kind(LINE, 4, "image_alias=gpu");
    heap.put(1, make_tic_a8b8g8r8(DRAWN, SIDE, 1, true, 0, 0));
    heap.scene.bus.cpu_write(DRAWN, &[0x11; 0x1000]);
    assert_eq!(heap.show(1), [0x11; 4]);

    let surface = block_surface(DRAWN, SIDE, 8, 0);
    let before = heap.scene.bus.land_calls;
    for (first_row, color, shown) in [(0, RED, RED), (4, GREEN, RED), (0, BLUE, BLUE)] {
        heap.scene.paint(surface, first_row, color);
        assert_eq!(heap.show(1), bytes_of(shown));
        assert_eq!(heap.show(1), bytes_of(shown));
    }
    // Only what was shown, once for each draw.
    assert_eq!(heap.scene.bus.land_calls - before, 6);
    let copies = |heap: &Heap| {
        heap.scene
            .sink
            .image
            .perf
            .wk_mc_copies
            .load(Ordering::Relaxed)
    };
    assert_eq!(copies(&heap), 3);

    // The guest gets the picture and writes over it.
    heap.land(DRAWN);
    heap.scene.bus.cpu_write(DRAWN, &[0x77; 0x1000]);
    assert_eq!(heap.show(1), [0x77; 4]);
    heap.scene.paint(surface, 0, GREEN);
    assert_eq!(heap.show(1), bytes_of(GREEN));
    assert_eq!(copies(&heap), 4);

    // A slot over a part of a surface costs no copy.
    heap.scene
        .paint(block_surface(DRAWN + 0x1000, SIDE, 16, 0), 0, RED);
    heap.put(2, make_tic_a8b8g8r8(DRAWN + 0x1000, SIDE, 1, true, 0, 0));
    assert_eq!(heap.show(1), bytes_of(GREEN));
    assert_eq!(heap.show(2), NOTHING);
    assert_eq!(copies(&heap), 4);
    // It has its texture once guest memory has the surface, and again when another one has all of it.
    heap.land(DRAWN + 0x1000);
    assert_eq!(heap.show(2), bytes_of(RED));
    heap.scene.bus.cpu_write(DRAWN + 0x1000, &[0x55; 0x1000]);
    assert_eq!(heap.show(2), [0x55; 4]);
    heap.scene
        .paint(block_surface(DRAWN + 0x1000, SIDE, 8, 0), 0, BLUE);
    assert_eq!(heap.show(2), bytes_of(BLUE));
    // Also when it never was in guest memory in between.
    for (rows, shown, left_out) in [(16, NOTHING, 1), (8, bytes_of(GREEN), 0)] {
        heap.scene
            .paint(block_surface(DRAWN + 0x1000, SIDE, rows, 0), 0, GREEN);
        heap.draw();
        let known = heap.scene.sink.image.cached_bindless_heap.as_ref().unwrap();
        assert_eq!(known.covered.len(), left_out);
        assert_eq!(heap.target(), shown);
    }
    assert_eq!(heap.full_walks(), 1);
    heap.finish();
}

#[test]
fn a_slot_left_out_shows_a_surface_that_lands_for_another_slot() {
    const DRAWN: u64 = TEXTURE + 0x8000;
    let mut heap = Heap::of_kind(LINE, 4, "image_alias=land");
    heap.scene.bus.cpu_write(CONSTANTS, &1_u32.to_le_bytes());
    heap.draw();
    heap.scene.paint(block_surface(DRAWN, SIDE, 16, 0), 0, RED);
    // The first has a part of the surface. The second has all of it, in a row that it cannot give.
    heap.put(1, make_tic_a8b8g8r8(DRAWN, SIDE, 1, true, 0, 0));
    heap.put(2, make_tic_a8b8g8r8(DRAWN, SIDE * 2, 1, true, 0, 0));
    heap.scene.sink.image.cached_bindless_heap = None;
    let landings = heap.scene.bus.land_calls;
    heap.draw();
    let known = heap.scene.sink.image.cached_bindless_heap.as_ref().unwrap();
    assert_eq!(known.covered.len(), 1);
    assert_eq!(heap.scene.bus.land_calls - landings, 1);

    // Nothing else changes for the next draw.
    heap.draw();
    assert_eq!(heap.target(), bytes_of(RED));
    let known = heap.scene.sink.image.cached_bindless_heap.as_ref().unwrap();
    assert!(known.covered.is_empty());
    assert_eq!(heap.full_walks(), 2);
    heap.finish();
}

#[test]
fn a_surface_that_lands_while_a_draw_is_prepared_is_seen_by_the_next_one() {
    const DRAWN: u64 = TEXTURE + 0x8000;
    const BOUND_SLOT: u32 = 3;
    // The place in the heap's texture comes from a texture that is bound: its descriptor is read
    // after the list of surfaces and before the heap is looked at.
    let interpolated = [
        PixelImap::Perspective,
        PixelImap::Perspective,
        PixelImap::Unused,
        PixelImap::Unused,
    ];
    let fragment = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[(0, interpolated)], 0xF, false),
        &[
            enc_ldc_b32(4, 0, 0),
            HANDLE,
            enc_ipa(2, 0x20),
            enc_ipa(3, 0x21),
            enc_texs_rgba_2d(6, 8, 2, 3, 1),
            TEX_B | (LINE << 28) | (6 << 8),
            enc_exit(),
        ],
    );
    for read in [POOL + u64::from(BOUND_SLOT) * 32, POOL] {
        for walks in [1, 2] {
            let mut heap = Heap::of_kind(LINE, 4, "image_alias=gpu");
            heap.scene.set_fragment_program(&fragment);
            let constants = [1, BOUND_SLOT].map(u32::to_le_bytes).concat();
            heap.scene.bus.cpu_write(CONSTANTS, &constants);
            heap.put(1, make_tic_a8b8g8r8(DRAWN, SIDE, 1, true, 0, 0));
            heap.put(BOUND_SLOT, header(1));
            heap.scene.paint(block_surface(DRAWN, SIDE, 16, 0), 0, RED);
            heap.draw();
            heap.draw();
            let bytes = (heap.scene.bus.phys_offset + DRAWN, 0x400);
            let handle = heap.scene.sink.land_handle();
            // It has to be read again.
            heap.scene.bus.note_change(read, 1);
            heap.scene.bus.land_before_read = Some((read, handle, bytes));
            if walks == 2 {
                heap.scene.sink.image.cached_bindless_heap = None;
            }
            heap.draw();
            let landed = heap.scene.bus.land_before_read.is_none();
            assert!(landed, "{read:#x}, {walks}");
            heap.draw();
            assert_eq!(heap.target(), bytes_of(RED), "{read:#x}, {walks}");
            assert_eq!(heap.full_walks(), walks);
            heap.finish();
        }
    }
}

#[test]
fn a_slot_over_a_part_of_a_surface_shows_the_memory_that_comes_to_its_address() {
    const DRAWN: u64 = TEXTURE + 0x8000;
    let place = (DRAWN, DRAWN + 0x2000);
    for moved in [None, Some(place)] {
        let mut heap = Heap::of_kind(LINE, 4, "image_alias=gpu");
        heap.put(1, make_tic_a8b8g8r8(DRAWN, SIDE, 1, true, 0, 0));
        heap.scene.bus.cpu_write(DRAWN, &[0x55; 0x2000]);
        heap.scene.paint(block_surface(DRAWN, SIDE, 16, 0), 0, RED);
        assert_eq!(heap.show(1), NOTHING);
        // Now nothing but the mapping is new for the next one.
        heap.draw();
        heap.draw();

        heap.scene.bus.scatter(DRAWN, 0x2000, 1);
        heap.scene.bus.mapping_gen += 1;
        heap.scene.bus.moved_mappings += 1;
        heap.scene.bus.moved = moved;
        assert_eq!(heap.show(1), [0x55; 4], "{moved:x?}");
        let known = heap.scene.sink.image.cached_bindless_heap.as_ref().unwrap();
        assert!(known.covered.is_empty());
        assert_eq!(heap.full_walks(), 1);
        heap.finish();
    }
}

#[test]
fn a_texture_whose_levels_are_drawn_one_by_one_shows_each_of_them() {
    const LEVELS: u32 = 3;
    const DRAWN: u64 = TEXTURE + 0x8000;
    let (layouts, _, _) =
        compute_block_linear_mip_layout_stack(64, 64, 1, 1, 1, 4, 3, 0, 0, false, false, LEVELS)
            .unwrap();
    let level = |i: usize| {
        let l = &layouts[i];
        block_surface(DRAWN + l.offset, l.width, l.height, l.height_log2)
    };
    let mut words = make_tic_a8b8g8r8(DRAWN, 64, 64, true, 3, 1);
    words[3] |= (LEVELS - 1) << 28;
    words[7] = (LEVELS - 1) << 4;
    let mut heap = Heap::new(16);
    heap.scene.bus.cpu_write(DRAWN, &vec![0x11; 0x8000]);
    heap.put(5, words);
    let shown = |heap: &mut Heap| {
        [0, 1, 2].map(|level| {
            heap.read_level(level);
            heap.show(5)
        })
    };
    let [guest, red, green, blue] = [[0x11; 4], bytes_of(RED), bytes_of(GREEN), bytes_of(BLUE)];
    assert_eq!(shown(&mut heap), [guest; 3]);
    for (i, color) in [RED, GREEN, BLUE].into_iter().enumerate() {
        heap.scene.paint(level(i), 0, color);
        heap.show(5);
    }
    assert_eq!(shown(&mut heap), [red, green, blue]);
    heap.scene.paint(level(0), 0, BLUE);
    assert_eq!(shown(&mut heap), [blue, green, blue]);
    heap.scene.paint(level(2), 0, RED);
    assert_eq!(shown(&mut heap), [blue, green, red]);
    assert_eq!(heap.full_walks(), 1);
    heap.finish();
}

#[test]
fn a_slot_that_changes_leaves_the_draws_before_it_alone() {
    // With and without the memory of what the heap holds.
    for forget in [false, true] {
        let mut heap = Heap::new(8);
        for (slot, texture) in [(1, 1), (2, 2), (3, 1)] {
            heap.put(slot, header(texture));
        }
        heap.scene.bus.cpu_write(CONSTANTS, &3_u32.to_le_bytes());
        let side = u16::try_from(SIDE).unwrap();
        // The second draw covers what the first one drew from row two on, in one pass.
        for (first_row, texture) in [(0, 1), (2, 2)] {
            heap.put(3, header(texture));
            if forget {
                heap.scene.sink.image.cached_bindless_heap = None;
            }
            let mut draw = heap.scene.show.clone();
            draw.scissor = CoreScissor {
                enabled: true,
                min_x: 0,
                max_x: side,
                min_y: first_row,
                max_y: side,
            };
            heap.scene.sink.draw(&draw, &mut heap.scene.bus).unwrap();
        }
        heap.land(TARGET);
        let texel = |row: u32| {
            let at = TARGET + u64::from(row * SIDE * 4);
            heap.scene.bus.inner.read_bytes(at, 4)
        };
        assert_eq!(texel(0), color(1), "{forget}");
        assert_eq!(texel(1), color(1), "{forget}");
        assert_eq!(texel(2), color(2), "{forget}");
        heap.finish();
    }
}
