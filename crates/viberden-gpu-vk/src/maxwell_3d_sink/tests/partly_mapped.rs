//! Textures that lack memory for some of their texels.

use viberden_hw_spec::maxwell::TicDescriptor;
use viberden_policy::GpuResidencyMode;
use viberden_types::{ByteLen, GpuVAddr};

use super::super::ranges::PhysRangeCache;
use super::super::texture_watch::{TextureWatch, Watched};
use super::super::tic::compute_block_linear_mip_layout_stack;
use super::drawn_textures::{BLUE, GREEN, RED, SIDE, Scene, TEXTURE, block_surface, bytes_of};
use super::{ResidentTestBus, make_tic_a8b8g8r8};

const PAGE: u64 = 0x1000;
/// Four pages, of which the second one may lack memory.
const PARTLY: u64 = 0x0060_0000;
const LEN: u64 = 4 * PAGE;

fn bus_with(pages: &[u64]) -> ResidentTestBus {
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    for page in pages {
        bus.inner.map_zero(PARTLY + page * PAGE, 0x1000);
    }
    bus
}

fn watch(bus: &mut ResidentTestBus, is_sparse: bool) -> Option<TextureWatch> {
    TextureWatch::new(GpuVAddr::new(PARTLY), LEN, is_sparse, bus).unwrap()
}

fn check(watch: &mut TextureWatch, bus: &ResidentTestBus) -> Watched {
    watch.check(GpuVAddr::new(PARTLY), LEN, bus)
}

#[test]
fn a_texture_that_lacks_memory_is_watched_where_it_has_some() {
    let mut bus = bus_with(&[0, 2, 3]);
    assert!(watch(&mut bus, false).is_none(), "reading it is an error");
    let mut of_parts = watch(&mut bus, true).unwrap();
    assert!(of_parts.is_complete());
    assert!(of_parts.pages().is_none() && of_parts.regions().is_empty());
    assert_eq!(check(&mut of_parts, &bus), Watched::Untouched);

    // What happens elsewhere.
    bus.cpu_write(TEXTURE, &[1]);
    assert_eq!(check(&mut of_parts, &bus), Watched::Unchanged);
    assert_eq!(check(&mut of_parts, &bus), Watched::Untouched);
    bus.mapping_gen += 1;
    assert_eq!(check(&mut of_parts, &bus), Watched::Untouched);
    bus.cpu_write(PARTLY + 3 * PAGE, &[1]);
    assert_eq!(check(&mut of_parts, &bus), Watched::Written);

    // Other memory with the same bytes, and memory where there was none.
    let mut again = watch(&mut bus, true).unwrap();
    bus.moved_pages.insert(PARTLY / PAGE, 7);
    bus.mapping_gen += 1;
    assert_eq!(check(&mut again, &bus), Watched::Unknown);
    let mut again = watch(&mut bus, true).unwrap();
    bus.inner.map_zero(PARTLY + PAGE, 0x1000);
    bus.mapping_gen += 1;
    assert_eq!(check(&mut again, &bus), Watched::Unknown);

    // Pages of physical memory that are apart are watched at once when their addresses are not.
    let mut apart = bus_with(&[0, 2, 3]);
    apart.moved_pages.insert((PARTLY + 3 * PAGE) / PAGE, 7);
    assert_eq!(watch(&mut apart, true).unwrap().parts().len(), 3);
    // The first try is for all of the texture.
    assert_eq!(apart.arm_calls, 1 + 2);

    // With all of its memory it is like any other.
    let mut whole = watch(&mut bus, true).unwrap();
    assert_eq!(whole.pages().unwrap().len(), 4);
    assert!(whole.is_complete() && !whole.regions().is_empty());
    assert_eq!(check(&mut whole, &bus), Watched::Untouched);
}

#[test]
fn a_texture_without_memory_stays_the_same_until_it_gets_some() {
    let mut bus = bus_with(&[]);
    let mut nothing = watch(&mut bus, true).unwrap();
    for _ in 0..2 {
        bus.cpu_write(TEXTURE, &[1]);
        assert_eq!(check(&mut nothing, &bus), Watched::Untouched);
    }
    bus.inner.map_zero(PARTLY, 0x1000);
    bus.mapping_gen += 1;
    assert_eq!(check(&mut nothing, &bus), Watched::Unknown);
}

#[test]
fn the_memory_of_a_texture_is_looked_up_again_when_it_gets_more() {
    let mut header = make_tic_a8b8g8r8(PARTLY, 64, 64, false, 256, 1);
    let whole = TicDescriptor::decode(header).unwrap();
    header[5] |= 1 << 30;
    let sparse = TicDescriptor::decode(header).unwrap();
    let mut bus = bus_with(&[0, 2, 3]);
    let first = bus.phys_offset + PARTLY;
    bus.moved_pages.insert((PARTLY + 3 * PAGE) / PAGE, 7);
    let mut cache = PhysRangeCache::default();
    let len = ByteLen::new(LEN);
    assert!(cache.resolve_texture(&whole, len, &bus).is_err());
    let places = |cache: &mut PhysRangeCache, bus: &ResidentTestBus| {
        cache.resolve_texture(&sparse, len, bus).unwrap().to_vec()
    };
    let expected = [(first, PAGE), (first + 2 * PAGE, PAGE), (7 * PAGE, PAGE)];
    for _ in 0..2 {
        assert_eq!(places(&mut cache, &bus), expected);
    }
    bus.inner.map_zero(PARTLY + PAGE, 0x1000);
    bus.mapping_gen += 1;
    let expected = [(first, 3 * PAGE), (7 * PAGE, PAGE)];
    assert_eq!(places(&mut cache, &bus), expected);
}

#[test]
fn a_texture_that_lacks_memory_is_read_once_and_shows_what_it_gets_later() {
    let page_of = |color: [f32; 4]| bytes_of(color).repeat(0x400);
    // The texel that `sample` shows is in the second page.
    let mut header = make_tic_a8b8g8r8(PARTLY, 64, 64 + 32, false, 256, 1);
    header[5] |= 1 << 30;
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut scene = Scene::new(mode);
        for page in [0, 2, 3, 4, 5] {
            let at = PARTLY + page * PAGE;
            scene.bus.inner.write_bytes(at, &page_of(RED));
        }
        scene.bus.counted = PARTLY..PARTLY + 6 * PAGE;
        assert_eq!(scene.sample(header, 0).0, [0; 4], "{mode:?}");
        let reads = scene.bus.counted_reads;
        for _ in 0..3 {
            // What the GPU drew elsewhere, and has not given back to memory.
            scene.paint(block_surface(TEXTURE, SIDE, SIDE, 0), 0, BLUE);
            assert_eq!(scene.sample(header, 0).0, [0; 4], "{mode:?}");
        }
        if mode == GpuResidencyMode::Resident {
            assert_eq!(scene.bus.counted_reads, reads);
            // The guest writes the bytes that are there already, so the texture is the same one.
            scene.bus.cpu_write(PARTLY, &page_of(RED));
            assert_eq!(scene.sample(header, 0).0, [0; 4]);
            let reads = scene.bus.counted_reads;
            assert_eq!(scene.sample(header, 0).0, [0; 4]);
            assert_eq!(scene.bus.counted_reads, reads);
        }
        // The guest gives memory to the second page. Nothing that was mapped before changes.
        let second = PARTLY + PAGE;
        scene.bus.inner.write_bytes(second, &page_of(GREEN));
        scene.bus.mapping_gen += 1;
        assert_eq!(scene.sample(header, 0).0, bytes_of(GREEN), "{mode:?}");
        scene.bus.cpu_write(second, &page_of(BLUE));
        assert_eq!(scene.sample(header, 0).0, bytes_of(BLUE), "{mode:?}");
        scene.finish();
    }
}

#[test]
fn the_levels_without_memory_of_a_drawn_texture_are_zero() {
    const LEVELS: u32 = 3;
    let (layouts, _, _) =
        compute_block_linear_mip_layout_stack(64, 64, 1, 1, 1, 4, 3, 0, 0, false, false, LEVELS)
            .unwrap();
    let first = block_surface(PARTLY, 64, 64, 3);
    let last = PARTLY + layouts[2].offset;
    assert!(last.is_multiple_of(PAGE) && layouts[2].footprint <= PAGE);
    let mut header = make_tic_a8b8g8r8(PARTLY, 64, 64, true, 3, 1);
    header[3] |= (LEVELS - 1) << 28;
    header[5] |= 1 << 30;
    header[7] = (LEVELS - 1) << 4;
    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut scene = Scene::new(mode);
        scene
            .bus
            .inner
            .map_zero(PARTLY, usize::try_from(last - PARTLY).unwrap());
        scene.paint(first, 0, RED);
        assert_eq!(scene.sample(header, 0).0, bytes_of(RED), "{mode:?}");
        assert_eq!(scene.sample(header, 2).0, [0; 4], "{mode:?}");
        scene.paint(first, 0, GREEN);
        assert_eq!(scene.sample(header, 0).0, bytes_of(GREEN), "{mode:?}");

        let texels = bytes_of(BLUE).repeat(0x400);
        scene.bus.inner.write_bytes(last, &texels);
        scene.bus.mapping_gen += 1;
        scene.paint(first, 0, RED);
        assert_eq!(scene.sample(header, 2).0, bytes_of(BLUE), "{mode:?}");
        assert_eq!(scene.sample(header, 0).0, bytes_of(RED), "{mode:?}");
        scene.finish();
    }
}
