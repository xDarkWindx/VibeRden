//! Copies of images that the CPU reads while the GPU goes on drawing them.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use viberden_gpu_core::maxwell::{
    Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
    Fermi2dSurfaceLayout, GpuMemoryBus as _, GpuMemoryReader as _, Maxwell2dBlitOp,
    Maxwell3dDrawSink as _, Maxwell3dRenderTarget, Maxwell3dSurfaceLayout,
};
use viberden_policy::GpuResidencyMode;
use viberden_types::GpuVAddr;

use super::super::cpu_copies::MAX_COPIED;
use super::super::handles::CPU_READ;
use super::compute::Computer;
use super::drawn_textures::{
    BLUE, GREEN, HEADERS, RED, SAMPLERS, SIDE, Scene, TEXTURE, block_surface,
};
use super::{ResidentTestBus, make_tic_a8b8g8r8, make_tsc};
use crate::maxwell_3d::SurfaceList;

const COPIES: &str = "readback_eager=history";

fn place_of(bus: &ResidentTestBus, surface: &Maxwell3dRenderTarget) -> (u64, u64) {
    let start = bus.phys_offset + surface.address.get();
    (start, surface.range.len().get())
}

/// The CPU reads `surface`, which brings it back from the GPU.
fn cpu_reads(scene: &mut Scene, surface: &Maxwell3dRenderTarget) -> Vec<u8> {
    bring_back(scene, surface, CPU_READ)
}

fn bring_back(scene: &mut Scene, surface: &Maxwell3dRenderTarget, by: &'static str) -> Vec<u8> {
    let Scene { bus, sink, .. } = scene;
    let place = place_of(bus, surface);
    let landed = sink.land_handle().land_overlapping_phys_ranges_with_rearm(
        by,
        &[place],
        &mut |id, writes, current| bus.land_gpu_image_producer_ranges(id, writes, current),
        &mut |_| (Vec::new(), None),
    );
    assert_eq!(landed, Ok(1));
    let mut bytes = vec![0; usize::try_from(place.1).unwrap()];
    bus.read_gpu(surface.address, &mut bytes).unwrap();
    bytes
}

/// The copy of what the ledger holds as the last write to `surface`, if there is one.
fn copy_of(scene: &Scene, surface: &Maxwell3dRenderTarget) -> Option<Vec<u8>> {
    let (start, len) = place_of(&scene.bus, surface);
    let (&image_id, &(_, written)) = scene
        .bus
        .producer_ranges
        .iter()
        .find(|(_, (ranges, _))| ranges.first().is_some_and(|range| range.0 == start))?;
    let written = viberden_types::WorkSeq::new(written);
    let handle = scene.sink.land_handle();
    let mut bytes = vec![0; usize::try_from(len).unwrap()];
    let limit = Instant::now() + Duration::from_secs(20);
    while scene.sink.image.cpu_copies.is_coming(image_id, written) {
        assert!(Instant::now() < limit, "nobody said how the copy went");
        let _ = handle.wait_for_cpu_copy(image_id, written);
    }
    let there = handle.wait_for_cpu_copy(image_id, written);
    assert_eq!(
        handle.read_cpu_copy(image_id, written, start, &mut bytes),
        there
    );
    there.then_some(bytes)
}

fn end_submit(scene: &mut Scene) {
    scene.sink.flush_pending_async_msgs().unwrap();
}

/// Ends a submit that wrote `surface`, and asserts that there is a copy then and not before, with
/// what guest memory would get.
fn assert_copied(scene: &mut Scene, surface: &Maxwell3dRenderTarget) -> Vec<u8> {
    assert_eq!(copy_of(scene, surface), None, "older than the last write");
    end_submit(scene);
    let landings = scene.bus.land_calls;
    let copy = copy_of(scene, surface).expect("a copy of the last write");
    assert_eq!(scene.bus.land_calls, landings);
    copy
}

fn linear_surface() -> Maxwell3dRenderTarget {
    Maxwell3dRenderTarget {
        width: SIDE * 4,
        layout: Maxwell3dSurfaceLayout::Linear,
        ..block_surface(TEXTURE, SIDE, SIDE, 0)
    }
}

#[test]
fn an_image_that_the_cpu_reads_is_copied_at_the_end_of_each_submit() {
    for surface in [linear_surface(), block_surface(TEXTURE, SIDE, SIDE * 2, 1)] {
        let mut scene = Scene::with_policy(GpuResidencyMode::Resident, COPIES);
        scene.paint(surface, 0, RED);
        end_submit(&mut scene);
        assert_eq!(copy_of(&scene, &surface), None, "nobody read it");
        assert!(!scene.sink.land_handle().has_cpu_copies());
        cpu_reads(&mut scene, &surface);
        assert!(scene.sink.land_handle().has_cpu_copies());

        for (row, color) in [(3, GREEN), (9, BLUE), (5, RED)] {
            let marks = scene.bus.mark_calls;
            scene.paint(surface, row, color);
            scene.paint(surface, row, color);
            assert_eq!(scene.bus.mark_calls, marks + 1, "once is enough");
            let copy = assert_copied(&mut scene, &surface);
            // A submit without draws changes nothing.
            end_submit(&mut scene);
            assert_eq!(copy_of(&scene, &surface).as_ref(), Some(&copy));
        }
        let copy = copy_of(&scene, &surface);
        assert_eq!(copy, Some(cpu_reads(&mut scene, &surface)));
        assert_eq!(copy_of(&scene, &surface), None, "guest memory has it");
        assert_eq!(scene.sink.cpu_copy_counts(), (3, 7));
        scene.finish();
    }
}

#[test]
fn images_are_not_copied_unless_the_policy_and_the_reason_say_so() {
    let surface = linear_surface();
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, "readback_eager=off");
    scene.paint(surface, 0, RED);
    cpu_reads(&mut scene, &surface);
    assert!(!scene.sink.land_handle().has_cpu_copies());
    scene.finish();

    // Memory that goes back for someone else says nothing about the CPU.
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, COPIES);
    scene.paint(surface, 0, RED);
    bring_back(&mut scene, &surface, "someone else");
    assert!(!scene.sink.land_handle().has_cpu_copies());
    scene.finish();
}

fn blit(from: &Maxwell3dRenderTarget, to: &Maxwell3dRenderTarget) -> Maxwell2dBlitOp {
    let surface = |of: &Maxwell3dRenderTarget| Fermi2dSurface {
        address: of.address,
        width: SIDE,
        height: SIDE,
        depth: 1,
        layer: 0,
        format: 0xD5,
        layout: Fermi2dSurfaceLayout::Linear { pitch: SIDE * 4 },
    };
    let whole = Fermi2dRect {
        x0: 0,
        y0: 0,
        x1: SIDE,
        y1: SIDE,
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: surface(from),
        dst: surface(to),
        src_rect: whole,
        dst_rect: whole,
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    }
}

#[test]
fn every_kind_of_write_makes_the_copy_old() {
    const OTHER: u64 = TEXTURE + 0x4000;
    let surface = linear_surface();
    let other = Maxwell3dRenderTarget {
        address: GpuVAddr::new(OTHER),
        range: block_surface(OTHER, SIDE, SIDE, 0).range,
        ..surface
    };
    let header = |at| make_tic_a8b8g8r8(at, SIDE, SIDE, false, SIDE * 4, 1);
    let mut computer = Computer::beside(Scene::with_policy(GpuResidencyMode::Resident, COPIES));
    let scene = &mut computer.scene;
    scene.paint(surface, 0, RED);
    cpu_reads(scene, &surface);
    scene.paint(surface, 0, RED);
    let red = assert_copied(scene, &surface);

    scene.paint(other, 0, GREEN);
    scene
        .bus
        .cpu_write(HEADERS, &header(OTHER).map(u32::to_le_bytes).concat());
    let sampler = make_tsc(2, 2, 1, 1).map(u32::to_le_bytes).concat();
    scene.bus.cpu_write(SAMPLERS, &sampler);
    let mut draw = scene.show.clone();
    draw.render_targets = vec![Some(surface)];
    draw.rt0 = Some(surface);
    // The last ones find their target in what is remembered of the ones before.
    for _ in 0..4 {
        scene.sink.draw(&draw, &mut scene.bus).unwrap();
        assert_ne!(assert_copied(scene, &surface), red);
    }
    let drawn = copy_of(scene, &surface).unwrap();

    scene.paint(other, 0, BLUE);
    let blit = blit(&other, &surface);
    assert_eq!(
        scene.sink.try_resident_blit_2d(&blit, &mut scene.bus),
        Ok(true)
    );
    let blitted = assert_copied(scene, &surface);
    assert_ne!(blitted, drawn);

    computer.store(header(TEXTURE), [3, 2], RED);
    let scene = &mut computer.scene;
    let stored = assert_copied(scene, &surface);
    let differs: Vec<usize> = (0..stored.len())
        .step_by(4)
        .filter(|&at| stored[at..at + 4] != blitted[at..at + 4])
        .collect();
    assert_eq!(differs, [usize::try_from((2 * SIDE + 3) * 4).unwrap()]);
    assert_eq!(stored, cpu_reads(scene, &surface));
    computer.finish();
}

#[test]
fn a_new_write_is_told_of_an_image_that_the_mirror_does_not_have_yet() {
    let surface = linear_surface();
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, COPIES);
    scene.paint(surface, 0, RED);
    cpu_reads(&mut scene, &surface);
    scene.paint(surface, 0, GREEN);
    assert_copied(&mut scene, &surface);
    let Scene { sink, bus, .. } = &mut scene;
    let surfaces = sink.image.mirror.list();
    let key = surfaces.iter().next().unwrap().key.clone();
    sink.image.mirror.replace(&SurfaceList::default());
    let marks = bus.mark_calls;
    let mut work_seqs = sink.data.alloc_image_work_seqs();
    sink.image
        .mark_written_again([&key], &surfaces, &mut work_seqs, bus)
        .unwrap();
    assert_eq!(bus.mark_calls, marks + 1);
    sink.image.mirror.replace(&surfaces);
    scene.finish();
}

#[test]
fn a_copy_is_not_made_of_an_image_that_cannot_be_copied() {
    // The write goes to guest memory before the submit ends, so there is nothing to copy.
    let surface = linear_surface();
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, COPIES);
    scene.paint(surface, 0, RED);
    cpu_reads(&mut scene, &surface);
    scene.paint(surface, 0, GREEN);
    let (&image_id, &(_, written)) = scene.bus.producer_ranges.iter().next().unwrap();
    cpu_reads(&mut scene, &surface);
    end_submit(&mut scene);
    scene
        .bus
        .producer_ranges
        .insert(image_id, (vec![place_of(&scene.bus, &surface)], written));
    assert_eq!(copy_of(&scene, &surface), None);
    assert_eq!(scene.sink.cpu_copy_counts(), (0, 0));
    scene.finish();
}

#[test]
fn an_image_that_takes_the_memory_of_a_copied_one_is_copied_too() {
    let policy = format!("image_alias=gpu,{COPIES}");
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, &policy);
    let surface = linear_surface();
    scene.paint(surface, 0, RED);
    cpu_reads(&mut scene, &surface);
    scene.paint(surface, 0, GREEN);
    let green = assert_copied(&mut scene, &surface);
    // The same bytes as half as many texels of twice the size, of which a draw changes the last.
    let wide = Maxwell3dRenderTarget {
        height: SIDE / 2,
        width: SIDE * 8,
        ..surface
    };
    scene.paint(wide, SIDE / 2 - 1, BLUE);
    let copy = assert_copied(&mut scene, &wide);
    assert_eq!(scene.bus.land_calls, 1, "guest memory was not in between");
    let kept = green.len() - 2 * 4 * SIDE as usize;
    assert_eq!(copy[..kept], green[..kept]);
    assert_ne!(copy[kept..], green[kept..]);
    scene.finish();
}

#[test]
fn images_that_left_the_gpu_are_forgotten_and_those_with_copies_are_not() {
    let surface = linear_surface();
    let mut scene = Scene::with_policy(GpuResidencyMode::Resident, COPIES);
    scene.paint(surface, 0, RED);
    cpu_reads(&mut scene, &surface);
    scene.paint(surface, 0, GREEN);
    assert_copied(&mut scene, &surface);
    let there = scene.sink.image.drawn_for_cpu.copied.clone();
    assert_eq!(there.len(), 1);
    let gone = 1_000_000..1_000_000 + MAX_COPIED as u64;
    scene.sink.image.drawn_for_cpu.copied.extend(gone);
    // Another image that is copied, after which only the two are left.
    let other = Maxwell3dRenderTarget {
        address: GpuVAddr::new(TEXTURE + 0x4000),
        range: block_surface(TEXTURE + 0x4000, SIDE, SIDE, 0).range,
        ..surface
    };
    scene.paint(other, 0, RED);
    cpu_reads(&mut scene, &other);
    scene.paint(other, 0, BLUE);
    assert_copied(&mut scene, &other);
    let left = &scene.sink.image.drawn_for_cpu.copied;
    assert_eq!((left.len(), left[0]), (2, there[0]));

    // What is not up to date does not tell which images left.
    let gone = 1_000_000..1_000_000 + MAX_COPIED as u64;
    scene.sink.image.drawn_for_cpu.copied.extend(gone);
    scene.paint(other, 0, GREEN);
    scene
        .sink
        .image
        .mirror_epoch
        .fetch_add(1, Ordering::Release);
    assert_copied(&mut scene, &other);
    assert_eq!(scene.sink.image.drawn_for_cpu.copied.len(), 2 + MAX_COPIED);
    assert_eq!(scene.sink.image.drawn_for_cpu.copied[0], there[0]);
    scene.finish();
}
