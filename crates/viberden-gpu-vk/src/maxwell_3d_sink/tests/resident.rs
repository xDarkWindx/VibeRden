//! Resident surfaces against the exact path.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use viberden_gpu_core::maxwell::{
    BlockLinearRuns, GpuExecLimits, GpuMemoryBus, GpuMemoryReader, Maxwell3dClearSnapshot,
    Maxwell3dConstBufferBinding, Maxwell3dDescriptorPool, Maxwell3dDrawSink, Maxwell3dRenderTarget,
    Maxwell3dScissor as CoreScissor, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
    Maxwell3dVertexAttrib, Maxwell3dVertexStream, Maxwell3dWindowOrigin, Maxwell3dZetaTarget,
    MaxwellChannelExecutor, maxwell3d_reg,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_gpu_core::{Maxwell3dReportValue, Maxwell3dReportWrite};
use viberden_hw_spec::maxwell::{MaxwellRtFormat, TicDescriptor};
use viberden_policy::GpuResidencyMode;
use viberden_shader::{MaxwellHeader, ShaderStage, TexTarget, texture_2d_descriptor_binding};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use super::super::ranges::PhysRangeCache;
use super::super::resident_textures::try_resolve_resident_tex_binding;
use super::super::textures::{ResidentTexLookupCtx, fetch_maxwell_textures_2d_inner};
use super::super::worker::{ActiveSessionKey, WorkerMsg, should_publish_resident_snapshot};
use super::super::{BIND_GROUP_STAGE_FRAGMENT, VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::draw::setup_texs_depth_blend_bus;
use super::fixed_function::build_user_clip_test_pb;
use super::{
    ResidentTestBus, build_shader_stream, enc_ald, enc_ast, enc_exit, enc_mov32i, encode_f32s,
    make_gpfifo_entry, make_tic_a8b8g8r8, make_tsc, push_inc, push_one, sample_draw_snapshot,
};
use crate::maxwell_3d::{ResidentTexBinding, ResidentTexSource};
use crate::maxwell_3d_state::{Maxwell3dSamplerConfig, SampleGrid, f32_to_z24};

#[test]
fn resident_clear_and_multi_draw_reuse_matches_exact_with_single_landing() {
    let (w, h) = (16u32, 16u32);
    let rt_va = 0x0030_0000u64;
    let rt_bytes = (w * h * 4) as usize;

    let make_rt = |va: u64| Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(rt_bytes as u64)).unwrap(),
    };

    let mut exact_bus = ResidentTestBus::new(0x1_0000_0000);
    let _ = setup_texs_depth_blend_bus(&mut exact_bus.inner, w, h);
    exact_bus.inner.map_zero(rt_va, rt_bytes);
    let mut exact_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Exact,
        ..VkMaxwell3dSinkConfig::default()
    });

    let rt = make_rt(rt_va);
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [0.25, 0.5, 0.75, 1.0],
        clear_color_bits: [
            0.25f32.to_bits(),
            0.5f32.to_bits(),
            0.75f32.to_bits(),
            1.0f32.to_bits(),
        ],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    exact_sink.clear(&clear_cmd, &mut exact_bus).unwrap();
    let mut exact_pixels = vec![0u8; rt_bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(rt_va), &mut exact_pixels)
        .unwrap();
    assert_eq!(exact_sink.finish().unwrap().error_count, 0);

    let mut res_bus = ResidentTestBus::new(0x1_0000_0000);
    let _ = setup_texs_depth_blend_bus(&mut res_bus.inner, w, h);
    res_bus.inner.map_zero(rt_va, rt_bytes);
    let mut res_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let land_handle = res_sink.land_handle();

    // Clear + partial-rect clear reuse: 0 RAM landings until explicit land_all_dirty_surfaces.
    res_sink.clear(&clear_cmd, &mut res_bus).unwrap();
    let mut partial_clear = clear_cmd.clone();
    partial_clear.scissor = Some(CoreScissor {
        enabled: true,
        min_x: 0,
        max_x: 8,
        min_y: 0,
        max_y: 8,
    });
    res_sink.clear(&partial_clear, &mut res_bus).unwrap();
    assert!(res_sink.resident_rt_hits() > 0);
    assert_eq!(land_handle.dirty_surface_count(), 1);
    assert_eq!(res_bus.land_calls, 0);

    let landed = land_handle.land_all_dirty_surfaces(&mut res_bus).unwrap();
    assert_eq!(landed, 1);
    assert_eq!(res_sink.resident_rt_landings(), 1);
    assert_eq!(land_handle.dirty_surface_count(), 0);

    let mut res_pixels = vec![0u8; rt_bytes];
    res_bus
        .read_gpu(GpuVAddr::new(rt_va), &mut res_pixels)
        .unwrap();
    assert_eq!(res_pixels, exact_pixels);
    assert_eq!(res_sink.finish().unwrap().error_count, 0);
}

/// Draws a full screen triangle and clears a corner in every slice of a volume, each slice as a
/// target of its own, and returns the memory of the volume and how many surfaces stayed on the GPU.
fn paint_volume_slices(
    mode: viberden_policy::GpuResidencyMode,
    (width, height): (u16, u16),
) -> (Vec<u8>, u64) {
    const BLOCK_DEPTH_LOG2: u8 = 2;
    const SLICES: u16 = 1 << BLOCK_DEPTH_LOG2;
    let volume_va = 0x0040_0000u64;
    let runs = BlockLinearRuns::new(
        u32::from(width) << 2,
        u32::from(height),
        1,
        0,
        BLOCK_DEPTH_LOG2,
    )
    .unwrap();
    let volume_bytes =
        usize::try_from(runs.total().get().saturating_mul(u64::from(SLICES))).unwrap();

    let mut bus = ResidentTestBus::new(0x1_0000_0000);
    // The memory ends with the volume, before what whole blocks would take from any slice but the
    // first.
    bus.inner.write_bytes(volume_va, &vec![0xEE; volume_bytes]);
    let color = [0.25f32, 0.5, 0.75, 1.0].map(f32::to_bits);
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let [r, g, b, a] = color;
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, r),
            enc_mov32i(1, g),
            enc_mov32i(2, b),
            enc_mov32i(3, a),
            enc_exit(),
        ],
    );
    bus.inner.write_bytes(0x9000, &vs);
    bus.inner.write_bytes(0xA000, &fs);
    let corners = [
        -1.0f32, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
    ];
    let vertices: Vec<u8> = corners.iter().flat_map(|v| v.to_le_bytes()).collect();
    bus.inner.write_bytes(0x0020_0000, &vertices);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: mode,
        ..VkMaxwell3dSinkConfig::default()
    });
    let mut kept = 0;
    for slice in 0..SLICES {
        let address = GpuVAddr::new(volume_va.saturating_add(u64::from(slice) << 9));
        let rt = Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: true,
            slot: 0,
            address,
            width: u32::from(width),
            height: u32::from(height),
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::BlockLinear {
                block_height_log2: 0,
                block_depth_log2: BLOCK_DEPTH_LOG2,
            },
            range: GpuVAddrRange::new(address, runs.extent()).unwrap(),
        };
        let mut draw = sample_draw_snapshot(rt);
        let (half_w, half_h) = (f32::from(width) / 2.0, f32::from(height) / 2.0);
        draw.viewport.scale = [half_w, half_h, 1.0];
        draw.viewport.translate = [half_w, half_h, 0.0];
        draw.viewport.clip.width = width;
        draw.viewport.clip.height = height;
        draw.framebuffer_srgb = false;
        let vertices_va = GpuVAddr::new(0x0020_0000);
        draw.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: vertices_va,
            limit: GpuVAddr::new(0x0020_002F),
            stride: 16,
            instanced: false,
            divisor: 0,
            range: GpuVAddrRange::new(vertices_va, ByteLen::new(48)).unwrap(),
        }];
        draw.vertex_attribs = vec![Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        }];
        sink.draw(&draw, &mut bus).unwrap();

        let level = (f32::from(slice) + 1.0) / 8.0;
        let clear = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: None,
            clear_color: [level; 4],
            clear_color_bits: [level.to_bits(); 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: Some(CoreScissor {
                enabled: true,
                min_x: 0,
                max_x: 8,
                min_y: 0,
                max_y: 4,
            }),
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        sink.clear(&clear, &mut bus).unwrap();
        kept = kept.max(sink.land_handle().dirty_surface_count());
    }
    sink.land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    let mut volume = vec![0u8; volume_bytes];
    bus.read_gpu(GpuVAddr::new(volume_va), &mut volume).unwrap();
    assert_eq!(sink.finish().unwrap().error_count, 0);
    (volume, kept)
}

#[test]
fn slices_of_a_volume_are_painted_without_touching_each_other() {
    use viberden_policy::GpuResidencyMode::{Exact, Resident};

    // 2 pieces a slice stay on the GPU; 128 pieces go through memory.
    for (size, kept_slices) in [((16, 16), 4), ((256, 64), 0)] {
        let (exact, _) = paint_volume_slices(Exact, size);
        let (resident, kept) = paint_volume_slices(Resident, size);
        assert_eq!(kept, kept_slices, "{size:?}");
        assert!(exact == resident, "{size:?}");

        let pixels = exact.as_chunks::<4>().0;
        assert!(!pixels.contains(&[0xEE; 4]), "{size:?}: a pixel was left");
        // The runs of the slices take turns, and the corner of each has a level of its own.
        for (slice, run) in (0u8..4).zip(exact.as_chunks::<512>().0) {
            let level = (f32::from(slice) + 1.0) / 8.0 * 255.0;
            assert!(
                (f32::from(run[0]) - level).abs() <= 1.0,
                "{size:?}: slice {slice}"
            );
        }
    }
}

#[test]
fn resident_srgb_unorm_alias_views_share_single_vk_image() {
    let (w, h) = (8u32, 8u32);
    let rt_va = 0x0030_0000u64;
    let rt_bytes = (w * h * 4) as usize;
    let mut bus = ResidentTestBus::new(0x2_0000_0000);
    bus.inner.map_zero(rt_va, rt_bytes);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(rt_bytes as u64)).unwrap(),
    };
    let mut cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [0.5, 0.25, 0.125, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&cmd, &mut bus).unwrap();
    cmd.framebuffer_srgb = true;
    sink.clear(&cmd, &mut bus).unwrap();

    assert_eq!(sink.land_handle().dirty_surface_count(), 1);
    assert_eq!(sink.resident_rt_misses(), 1);
    assert_eq!(sink.resident_rt_hits(), 1);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

/// Ends the GPFIFO submit as `GPUBack` does and waits until the worker has run what it queued:
/// clears only become visible outside the sink from that point on.
fn end_submit_and_sync_worker(sink: &mut VkMaxwell3dSink) {
    sink.flush_pending_async_msgs().unwrap();
    let (reply, done) = std::sync::mpsc::sync_channel(1);
    sink.image
        .ensure_worker()
        .unwrap()
        .send(WorkerMsg::QueryResidentSurfaces { reply })
        .unwrap();
    done.recv().unwrap().unwrap();
}

#[test]
fn resident_color_and_zeta_stay_resident_together_across_clears() {
    let (w, h) = (8u32, 8u32);
    let rt_va = 0x0030_0000u64;
    let zeta_va = 0x0031_0000u64;
    let bytes = (w * h * 4) as usize;
    let mut bus = ResidentTestBus::new(0x3_0000_0000);
    bus.inner.map_zero(rt_va, bytes);
    bus.inner.map_zero(zeta_va, bytes);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let zeta = Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(zeta_va),
        width: w,
        height: h,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(zeta_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: Some(zeta),
        clear_color: [0.0, 1.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 0.5,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: true,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&cmd, &mut bus).unwrap();
    sink.clear(&cmd, &mut bus).unwrap();
    end_submit_and_sync_worker(&mut sink);
    assert_eq!(sink.land_handle().dirty_surface_count(), 2);
    assert_eq!(sink.resident_rt_misses(), 2);
    assert_eq!(sink.resident_rt_hits(), 2);

    let landed = sink
        .land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(landed, 2);
    assert_eq!(sink.land_handle().dirty_surface_count(), 0);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "follows one surface from render target to texture"
)]
fn resident_rt_as_texture_and_feedback_loop_copy_zero_ram_bounce() {
    let mut bus = ResidentTestBus::new(0x4_0000_0000);
    let (w, h) = (16u32, 16u32);
    let (vb_len, ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
    let (rt0_va, rt1_va, zeta_va) = (0x0030_0000u64, 0x0032_0000u64, 0x0031_0000u64);
    let (ib_va, cb_va, header_va, sampler_va) = (
        0x0021_0000u64,
        0x0022_0000u64,
        0x0023_0000u64,
        0x0024_0000u64,
    );
    let rt_bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt0_va, rt_bytes);
    bus.inner.map_zero(rt1_va, rt_bytes);
    bus.inner.map_zero(zeta_va, rt_bytes);

    // Point TIC 0 at `rt0_va` (16x16 A8B8G8R8_UNORM).
    let tic_rt0 = make_tic_a8b8g8r8(rt0_va, w, h, false, w * 4, 1);
    let tic_bytes: Vec<u8> = tic_rt0.iter().flat_map(|w| w.to_le_bytes()).collect();
    bus.inner.write_bytes(header_va, &tic_bytes);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt0 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt0_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(rt_bytes as u64)).unwrap(),
    };
    let rt1 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt1_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(rt_bytes as u64)).unwrap(),
    };

    // 1. Clear RT0 and RT1 on GPU (resident).
    let clear_rt0 = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt0),
        zeta: None,
        clear_color: [1.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&clear_rt0, &mut bus).unwrap();
    let mut clear_rt1 = clear_rt0.clone();
    clear_rt1.rt = Some(rt1);
    sink.clear(&clear_rt1, &mut bus).unwrap();

    // 2. Draw into RT1 sampling RT0 -> resident_rt_as_tex_hits > 0.
    let mut draw_rt1 = sample_draw_snapshot(rt1);
    draw_rt1.viewport.clip.width = u16::try_from(w).unwrap();
    draw_rt1.viewport.clip.height = u16::try_from(h).unwrap();
    draw_rt1.scissor.max_x = u16::try_from(w).unwrap();
    draw_rt1.scissor.max_y = u16::try_from(h).unwrap();
    draw_rt1.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 4,
    };
    draw_rt1.tsc_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 4,
    };
    let _ = (vb_len, ib_len, ib_va, cb_va);
    // Verify RT-as-texture lookup directly via `try_resolve_resident_tex_binding` and feedback guard.
    let snapshots = sink
        .image
        .query_resident_surfaces(&ActiveSessionKey::single(
            w,
            h,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
        ))
        .unwrap();
    let tic = TicDescriptor::decode(tic_rt0).unwrap();
    let rt1_write_ranges = vec![(rt1_va + 0x4_0000_0000, rt_bytes as u64)];
    let mut phys_cache = PhysRangeCache::default();
    let land_handle_direct = sink.land_handle();
    let mut lookup_direct = ResidentTexLookupCtx {
        written: None,
        surfaces: sink.image.mirror.surfaces(&snapshots),
        topology_epoch: 0,
        land_epoch: 0,
        active_write_ranges: &rt1_write_ranges,
        land_handle: &land_handle_direct,
        phys_range_cache: &mut phys_cache,
        out_bindings: Vec::new(),
        out_guest_ranges: Vec::new(),
        as_tex_hits: &sink.image.resident_rt_as_tex_hits,
        feedback_copies: &sink.image.resident_rt_feedback_copies,
        skipped_stale_resident: false,
        any_clean_resident_hit: false,
        converts_with_gob_swap: None,
        completes_from_memory: false,
        through_memory: "",
        out_heap_candidates: Vec::new(),
        out_heap_mip_candidates: Vec::new(),
        out_covered: Vec::new(),
        perf: None,
    };
    assert!(
        try_resolve_resident_tex_binding(
            &tic,
            ShaderStage::Fragment,
            0,
            TexTarget::Color2D,
            Maxwell3dSamplerConfig::default(),
            false,
            &mut lookup_direct,
            &mut bus,
        )
        .unwrap()
        .0
    );
    assert_eq!(sink.resident_rt_as_tex_hits(), 1);
    assert_eq!(sink.resident_rt_feedback_copies(), 0);

    // The same target seen as a texture of 2x2 samples per pixel: half the pixels each way.
    let mut msaa_tic = tic_rt0;
    msaa_tic[4] = (msaa_tic[4] & !0xFFFF) | (w / 2 - 1);
    msaa_tic[5] = (msaa_tic[5] & !0xFFFF) | (h / 2 - 1);
    msaa_tic[7] |= 2 << 8;
    assert!(
        try_resolve_resident_tex_binding(
            &TicDescriptor::decode(msaa_tic).unwrap(),
            ShaderStage::Fragment,
            1,
            TexTarget::Color2DMs,
            Maxwell3dSamplerConfig::default(),
            false,
            &mut lookup_direct,
            &mut bus,
        )
        .unwrap()
        .0
    );
    let grids: Vec<_> = lookup_direct
        .out_bindings
        .iter()
        .map(|(binding, _)| (binding.view_type, binding.sample_grid))
        .collect();
    let view = ash::vk::ImageViewType::TYPE_2D;
    assert_eq!(grids, [(view, None), (view, Some(SampleGrid([2, 2])))]);
    assert_eq!(sink.resident_rt_as_tex_hits(), 2);

    let rt0_write_ranges = vec![(rt0_va + 0x4_0000_0000, rt_bytes as u64)];
    let land_handle_fb = sink.land_handle();
    let mut lookup_feedback = ResidentTexLookupCtx {
        written: None,
        surfaces: sink.image.mirror.surfaces(&snapshots),
        topology_epoch: 0,
        land_epoch: 0,
        active_write_ranges: &rt0_write_ranges,
        land_handle: &land_handle_fb,
        phys_range_cache: &mut phys_cache,
        out_bindings: Vec::new(),
        out_guest_ranges: Vec::new(),
        as_tex_hits: &sink.image.resident_rt_as_tex_hits,
        feedback_copies: &sink.image.resident_rt_feedback_copies,
        skipped_stale_resident: false,
        any_clean_resident_hit: false,
        converts_with_gob_swap: None,
        completes_from_memory: false,
        through_memory: "",
        out_heap_candidates: Vec::new(),
        out_heap_mip_candidates: Vec::new(),
        out_covered: Vec::new(),
        perf: None,
    };
    assert!(
        try_resolve_resident_tex_binding(
            &tic,
            ShaderStage::Fragment,
            0,
            TexTarget::Color2D,
            Maxwell3dSamplerConfig::default(),
            false,
            &mut lookup_feedback,
            &mut bus,
        )
        .unwrap()
        .0
    );
    assert_eq!(sink.resident_rt_feedback_copies(), 1);
    assert_eq!(bus.land_calls, 0);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_stale_producer_gen_landing_rejected_cleanly() {
    let mut bus = ResidentTestBus::new(0x5_0000_0000);
    let payload = [0xABu8; 64];
    bus.inner.write_bytes(0x1000, &[0x11u8; 64]);
    let committed = bus
        .land_gpu_image_producer_ranges(42, &[(0x5_0000_1000, &payload)], false)
        .unwrap();
    assert!(!committed);
    assert_eq!(bus.rejected_land_calls, 1);
    let mut check = [0u8; 64];
    bus.read_gpu(GpuVAddr::new(0x1000), &mut check).unwrap();
    assert_eq!(check, [0x11u8; 64]);
}

#[test]
fn resident_readonly_zeta_samples_directly_and_writable_zeta_copies() {
    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    let (w, h) = (16u32, 16u32);
    let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
    let (rt_va, zeta_va) = (0x0030_0000u64, 0x0031_0000u64);
    let (header_va, sampler_va) = (0x0023_0000u64, 0x0024_0000u64);
    let bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt_va, bytes);
    bus.inner.map_zero(zeta_va, bytes);

    // Point TIC 0 at `zeta_va` with Z32_FLOAT depth format (`0x2F`) and Float component types.
    let mut tic_zeta = make_tic_a8b8g8r8(zeta_va, w, h, false, w * 4, 1);
    let float_ct = viberden_hw_spec::maxwell::ComponentType::Float as u32;
    tic_zeta[0] = (tic_zeta[0] & !0x0007_FFFF)
        | 0x2F
        | (float_ct << 7)
        | (float_ct << 10)
        | (float_ct << 13)
        | (float_ct << 16);
    let tic_bytes: Vec<u8> = tic_zeta.iter().flat_map(|w| w.to_le_bytes()).collect();
    bus.inner.write_bytes(header_va, &tic_bytes);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let zeta = Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(zeta_va),
        width: w,
        height: h,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(zeta_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: Some(zeta),
        clear_color: [0.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 0.5,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: true,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&clear_cmd, &mut bus).unwrap();

    let mut draw_cmd = sample_draw_snapshot(rt);
    draw_cmd.zeta = Some(zeta);
    draw_cmd.depth_state.test_enable = true;
    draw_cmd.depth_state.write_enable = false;
    draw_cmd.stencil_enable = false;
    draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
    draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
    draw_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(0x0022_0000),
        size: 16,
    });
    let vb_u64 = u64::try_from(vb_len).unwrap();
    draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(0x0020_0000),
        limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
        stride: 0x18,
        divisor: 0,
        instanced: false,
        range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64)).unwrap(),
    }];
    draw_cmd.vertex_attribs = vec![
        Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        },
        Maxwell3dVertexAttrib {
            location: 1,
            stream: 0,
            offset: 16,
            format: 7,
            size: 0x12,
            bgra: false,
            constant: false,
        },
    ];
    draw_cmd.viewport.clip.width = u16::try_from(w).unwrap();
    draw_cmd.viewport.clip.height = u16::try_from(h).unwrap();
    draw_cmd.scissor.max_x = u16::try_from(w).unwrap();
    draw_cmd.scissor.max_y = u16::try_from(h).unwrap();
    draw_cmd.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 4,
    };
    draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 4,
    };
    if let Err(e) = sink.draw(&draw_cmd, &mut bus) {
        panic!(
            "draw failed: {e:?}, last_vk_error={:?}",
            sink.last_vk_error()
        );
    }

    // Read-only depth can be attached and sampled at once, so nothing is copied.
    assert_eq!(sink.resident_rt_feedback_copies(), 0);
    assert!(sink.resident_rt_as_tex_hits() > 0);

    // Writing the depth being sampled is a feedback loop and needs a copy.
    draw_cmd.depth_state.write_enable = true;
    sink.draw(&draw_cmd, &mut bus).unwrap();
    assert!(sink.resident_rt_feedback_copies() > 0);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end [B1] probe exercises initial read, red clear, and blue clear without helper fragmentation"
)]
fn probe_b1_texture_2d_no_mipmap_sees_updated_rt_after_clear() {
    let mut bus = ResidentTestBus::new(0x5_0000_0000);
    let (w, h) = (16u32, 16u32);
    let rt_va = 0x0030_0000u64;
    let header_va = 0x0023_0000u64;
    let sampler_va = 0x0024_0000u64;
    let cbuf_va = 0x0022_0000u64;
    let bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt_va, bytes);
    // `tex_type = 7` is `Texture2DNoMipmap`.
    let tic_nomip = make_tic_a8b8g8r8(rt_va, w, h, false, w * 4, 7);
    let decoded_tic = TicDescriptor::decode(tic_nomip).unwrap();
    assert_eq!(
        decoded_tic.texture_type,
        viberden_hw_spec::maxwell::TextureType::Texture2DNoMipmap
    );
    bus.inner.write_bytes(
        header_va,
        &tic_nomip
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    bus.inner.write_bytes(
        sampler_va,
        &make_tsc(0, 0, 1, 1)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    bus.inner.write_bytes(cbuf_va, &0u32.to_le_bytes());

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let mut clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [0.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.clear(&clear_cmd, &mut bus).unwrap();

    let bindings = [viberden_shader::Texture2dBinding {
        binding: texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
        cbuf_binding: Some(0),
        cbuf_byte_offset: 0,
        target: viberden_shader::TexTarget::Color2D,
        query_only: false,
    }];
    let mut cbufs = [None; 16];
    cbufs[0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cbuf_va),
        size: 16,
    });
    let hdr_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 4,
    };
    let smp_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 4,
    };
    let session_key = ActiveSessionKey::single(
        w,
        h,
        MaxwellRtFormat::A8B8G8R8Unorm,
        None,
        crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
    );

    // `Texture2DNoMipmap` binds the live surface, so each clear is what the next draw samples:
    // nothing is decoded from (stale) guest RAM.
    let mut phys_cache = PhysRangeCache::default();
    for (round, color) in [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    ]
    .into_iter()
    .enumerate()
    {
        clear_cmd.clear_color = color;
        sink.clear(&clear_cmd, &mut bus).unwrap();
        let snaps = sink.image.query_resident_surfaces(&session_key).unwrap();
        let land_handle = sink.land_handle();
        let mut ctx = ResidentTexLookupCtx {
            written: None,
            surfaces: sink.image.mirror.surfaces(&snaps),
            topology_epoch: 0,
            land_epoch: 0,
            active_write_ranges: &[],
            land_handle: &land_handle,
            phys_range_cache: &mut phys_cache,
            out_bindings: Vec::new(),
            out_guest_ranges: Vec::new(),
            as_tex_hits: &sink.image.resident_rt_as_tex_hits,
            feedback_copies: &sink.image.resident_rt_feedback_copies,
            skipped_stale_resident: false,
            any_clean_resident_hit: false,
            converts_with_gob_swap: None,
            completes_from_memory: false,
            through_memory: "",
            out_heap_candidates: Vec::new(),
            out_heap_mip_candidates: Vec::new(),
            out_covered: Vec::new(),
            perf: None,
        };
        let decoded = fetch_maxwell_textures_2d_inner(
            ShaderStage::Fragment,
            &bindings,
            &cbufs,
            None,
            0,
            true,
            hdr_pool,
            smp_pool,
            false,
            &mut bus,
            Some(&mut sink.image.texture_cache),
            None,
            None,
            Some(&mut ctx),
        )
        .unwrap();
        assert!(decoded.is_empty(), "round {round}");
        assert_eq!(snaps.len(), 1);
        assert!(snaps.get(0).unwrap().dirty_on_gpu);
        assert!(matches!(
            &ctx.out_bindings[..],
            [(
                ResidentTexBinding {
                    source: ResidentTexSource::Direct { surface_key, .. },
                    ..
                },
                _
            )] if *surface_key == snaps.get(0).unwrap().key
        ));
    }
    sink.land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(bus.inner.read_bytes(rt_va, 4), [0, 0, 255, 255]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end [B2] probe exercises both Direct color and Direct depth sampling with VL and exact comparison"
)]
fn probe_b2_direct_color_and_depth_sampling_passes_vl_and_matches_exact() {
    let (w, h) = (16u32, 16u32);
    let (rt0_va, rt1_va, zeta_va) = (0x0030_0000u64, 0x0032_0000u64, 0x0031_0000u64);
    let (header_va, sampler_va, cbuf_va) = (0x0023_0000u64, 0x0024_0000u64, 0x0022_0000u64);
    let bytes = (w * h * 4) as usize;

    let setup_bus = |bus: &mut ResidentTestBus| -> u64 {
        let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
        bus.inner.map_zero(rt0_va, bytes);
        bus.inner.map_zero(rt1_va, bytes);
        bus.inner.map_zero(zeta_va, bytes);
        bus.inner.write_bytes(
            sampler_va,
            &make_tsc(0, 0, 1, 1)
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        bus.inner.write_bytes(cbuf_va, &0u32.to_le_bytes());
        vb_len as u64
    };

    let rt0 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt0_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let rt1 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt1_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let zeta = viberden_gpu_core::Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(zeta_va),
        width: w,
        height: h,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(zeta_va), ByteLen::new(bytes as u64)).unwrap(),
    };

    let tic_color = make_tic_a8b8g8r8(rt0_va, w, h, false, w * 4, 1);
    let mut tic_z = make_tic_a8b8g8r8(zeta_va, w, h, false, w * 4, 1);
    let float_ct = viberden_hw_spec::maxwell::ComponentType::Float as u32;
    tic_z[0] = (tic_z[0] & !0x0007_FFFF)
        | 0x2F
        | (float_ct << 7)
        | (float_ct << 10)
        | (float_ct << 13)
        | (float_ct << 16);

    let make_draw = |vb_u64: u64| {
        let mut draw_cmd = sample_draw_snapshot(rt1);
        draw_cmd.zeta = None;
        draw_cmd.depth_state.test_enable = false;
        draw_cmd.depth_state.write_enable = false;
        draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
        draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
        draw_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cbuf_va),
            size: 16,
        });
        draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(0x0020_0000),
            limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
            stride: 0x18,
            divisor: 0,
            instanced: false,
            range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64)).unwrap(),
        }];
        draw_cmd.vertex_attribs = vec![
            Maxwell3dVertexAttrib {
                location: 0,
                stream: 0,
                offset: 0,
                format: 7,
                size: 0x01,
                bgra: false,
                constant: false,
            },
            Maxwell3dVertexAttrib {
                location: 1,
                stream: 0,
                offset: 16,
                format: 7,
                size: 0x12,
                bgra: false,
                constant: false,
            },
        ];
        draw_cmd.viewport.clip.width = u16::try_from(w).unwrap();
        draw_cmd.viewport.clip.height = u16::try_from(h).unwrap();
        draw_cmd.scissor.max_x = u16::try_from(w).unwrap();
        draw_cmd.scissor.max_y = u16::try_from(h).unwrap();
        draw_cmd.tic_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 4,
        };
        draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_va),
            limit: 4,
        };
        draw_cmd
    };

    let clear_rt0 = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt0),
        zeta: None,
        clear_color: [0.5, 0.25, 0.75, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let clear_rt1_zeta = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt1),
        zeta: Some(zeta),
        clear_color: [0.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 0.25,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: true,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };

    // Run sequence on Exact vs Resident:
    // 1) Color RT0 direct sampling into RT1.
    // 2) ZETA direct sampling into RT1 (no depth attachment).
    let mut exact_bus = ResidentTestBus::new(0x6_0000_0000);
    let exact_vb = setup_bus(&mut exact_bus);
    let exact_draw = make_draw(exact_vb);
    let mut exact_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Exact,
        ..VkMaxwell3dSinkConfig::default()
    });
    exact_sink.clear(&clear_rt0, &mut exact_bus).unwrap();
    exact_sink.clear(&clear_rt1_zeta, &mut exact_bus).unwrap();
    exact_bus.cpu_write(
        header_va,
        &tic_color
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    exact_sink.draw(&exact_draw, &mut exact_bus).unwrap();
    let mut exact_color_px = vec![0u8; bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(rt1_va), &mut exact_color_px)
        .unwrap();
    exact_bus.cpu_write(
        header_va,
        &tic_z
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    exact_sink.draw(&exact_draw, &mut exact_bus).unwrap();
    let mut exact_depth_px = vec![0u8; bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(rt1_va), &mut exact_depth_px)
        .unwrap();
    assert_eq!(exact_sink.finish().unwrap().error_count, 0);

    let mut res_bus = ResidentTestBus::new(0x6_1000_0000);
    let res_vb = setup_bus(&mut res_bus);
    let res_draw = make_draw(res_vb);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.clear(&clear_rt0, &mut res_bus).unwrap();
    sink.clear(&clear_rt1_zeta, &mut res_bus).unwrap();
    res_bus.cpu_write(
        header_va,
        &tic_color
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    sink.draw(&res_draw, &mut res_bus).unwrap();
    let color_hits = sink.resident_rt_as_tex_hits();
    assert!(color_hits > 0, "Color RT direct sampling must hit");
    // Land RT1 alone: a landed ZETA would be clean without page stamps, hence not sampled directly.
    let rt1_phys = [(0x6_1000_0000 + rt1_va, bytes as u64)];
    sink.land_handle()
        .land_overlapping_phys_ranges(&rt1_phys, &mut res_bus)
        .unwrap();
    let mut res_color_px = vec![0u8; bytes];
    res_bus
        .read_gpu(GpuVAddr::new(rt1_va), &mut res_color_px)
        .unwrap();
    assert_eq!(res_color_px, exact_color_px);

    res_bus.cpu_write(
        header_va,
        &tic_z
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    sink.draw(&res_draw, &mut res_bus).unwrap();
    assert!(
        sink.resident_rt_as_tex_hits() > color_hits,
        "ZETA depth direct sampling must hit"
    );
    sink.land_handle()
        .land_all_dirty_surfaces(&mut res_bus)
        .unwrap();
    let mut res_depth_px = vec![0u8; bytes];
    res_bus
        .read_gpu(GpuVAddr::new(rt1_va), &mut res_depth_px)
        .unwrap();
    assert_eq!(res_depth_px, exact_depth_px);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn probe_b3_same_phys_incompatible_format_color_and_zeta() {
    let (w, h) = (16u32, 16u32);
    let va = 0x0030_0000u64;
    let bytes = (w * h * 4) as usize;
    let mk_rt = |fmt: u32| Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(va),
        width: w * 4,
        height: h,
        depth: 1,
        format: fmt,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let mut clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(mk_rt(MaxwellRtFormat::A8B8G8R8Unorm.raw())),
        zeta: None,
        clear_color: [0.5, 0.25, 0.75, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let rgba8_full = clear_cmd.clone();
    // Same phys range, incompatible 4-bpp color format.
    clear_cmd.rt = Some(mk_rt(MaxwellRtFormat::A2B10G10R10Unorm.raw()));
    let a2b10_full = clear_cmd.clone();
    let mut rgba8_partial = rgba8_full.clone();
    rgba8_partial.scissor = Some(CoreScissor {
        enabled: true,
        min_x: 0,
        max_x: 8,
        min_y: 0,
        max_y: 8,
    });

    let run = |mode| {
        let mut bus = ResidentTestBus::new(0x7_0000_0000);
        bus.inner.map_zero(va, bytes);
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: mode,
            ..VkMaxwell3dSinkConfig::default()
        });
        sink.clear(&rgba8_full, &mut bus).unwrap();
        sink.clear(&a2b10_full, &mut bus).unwrap();
        // Nothing of the first surface survives a full overwrite, so it need not land.
        assert_eq!(bus.land_calls, 0);
        sink.clear(&rgba8_partial, &mut bus).unwrap();
        let lands = bus.land_calls;
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        (bus.inner.read_bytes(va, bytes), lands)
    };
    let (exact, _) = run(viberden_policy::GpuResidencyMode::Exact);
    let (resident, lands) = run(viberden_policy::GpuResidencyMode::Resident);
    assert_eq!(
        lands, 1,
        "a partial clear keeps the other format's pixels, so they must land first"
    );
    assert_eq!(resident, exact);
}

#[test]
fn probe_b4_mip_view_res_min_mip_level_1_returns_mip1_not_mip0() {
    let (w, h) = (16u32, 16u32);
    let rt_va = 0x0030_0000u64;
    let bytes = (w * h * 4) as usize;
    let mut bus = ResidentTestBus::new(0x8_0000_0000);
    bus.inner.map_zero(rt_va, bytes);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [1.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&clear_cmd, &mut bus).unwrap();

    let snaps = sink
        .image
        .query_resident_surfaces(&ActiveSessionKey::single(
            w,
            h,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
        ))
        .unwrap();
    let mut tic_words = make_tic_a8b8g8r8(rt_va, w, h, false, w * 4, 1);
    // Set res_min_mip_level = 1 (`w7[0..4)`).
    tic_words[7] = 1;
    let tic = TicDescriptor::decode(tic_words).unwrap();
    assert_eq!(tic.res_min_mip_level, 1);
    let mut phys_cache = PhysRangeCache::default();
    let lh = sink.land_handle();
    let mut ctx = ResidentTexLookupCtx {
        written: None,
        surfaces: sink.image.mirror.surfaces(&snaps),
        topology_epoch: 0,
        land_epoch: 0,
        active_write_ranges: &[],
        land_handle: &lh,
        phys_range_cache: &mut phys_cache,
        out_bindings: Vec::new(),
        out_guest_ranges: Vec::new(),
        as_tex_hits: &sink.image.resident_rt_as_tex_hits,
        feedback_copies: &sink.image.resident_rt_feedback_copies,
        skipped_stale_resident: false,
        any_clean_resident_hit: false,
        converts_with_gob_swap: None,
        completes_from_memory: false,
        through_memory: "",
        out_heap_candidates: Vec::new(),
        out_heap_mip_candidates: Vec::new(),
        out_covered: Vec::new(),
        perf: None,
    };
    assert!(
        !try_resolve_resident_tex_binding(
            &tic,
            ShaderStage::Fragment,
            0,
            TexTarget::Color2D,
            Maxwell3dSamplerConfig::default(),
            false,
            &mut ctx,
            &mut bus,
        )
        .unwrap()
        .0,
        "[B4] mip-1 view must NOT alias mip-0 resident surface"
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn probe_d1_high_watermark_evicts_to_75pct() {
    let (w, h) = (4u32, 4u32);
    let bytes = (w * h * 4) as usize;
    let mut bus = ResidentTestBus::new(0x9_0000_0000);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: false,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let high = crate::resident_surfaces::RESIDENT_SURFACE_MAX_ENTRIES - 64;
    // The clear that finds `high` surfaces already resident is the one that trims.
    for i in 0..=high as u64 {
        let va = 0x0040_0000 + i * 0x1000;
        bus.inner.map_zero(va, bytes);
        let rt = Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: false,
            slot: 0,
            address: GpuVAddr::new(va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let clear_cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: None,
            clear_color: [0.1, 0.2, 0.3, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        sink.clear(&clear_cmd, &mut bus).unwrap();
    }
    let snaps = sink
        .image
        .query_resident_surfaces(&ActiveSessionKey::single(
            w,
            h,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
        ))
        .unwrap();
    assert_eq!(snaps.len(), high / 4 * 3 + 1);
    assert_eq!(
        bus.land_calls,
        (high - high / 4 * 3) as u64,
        "every dirty victim lands before it is dropped"
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_draw_without_clear_triggers_rdc_capture_start() {
    let mut bus = ResidentTestBus::new(0x9_0000_0000);
    let (w, h) = (16u32, 16u32);
    let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
    let rt_va = 0x0030_0000u64;
    let bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt_va, bytes);

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let capture = std::sync::Arc::new(crate::rdc_capture::RdcCapture::default());
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.set_rdc_capture(Some(std::sync::Arc::clone(&capture)));
    // Warm up session so `vk_instance()` is live on the first draw without clear.
    let _ = sink
        .image
        .query_resident_surfaces(&ActiveSessionKey::single(
            w,
            h,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
        ))
        .unwrap();
    assert!(capture.request());
    capture.on_guest_present();
    assert_eq!(
        capture.state(),
        crate::rdc_capture::RdcCaptureState::Starting
    );

    let mut draw_cmd = sample_draw_snapshot(rt);
    draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
    draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
    draw_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(0x0022_0000),
        size: 16,
    });
    draw_cmd.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(0x0023_0000),
        limit: 4,
    };
    draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(0x0024_0000),
        limit: 4,
    };
    let vb_u64 = u64::try_from(vb_len).unwrap();
    draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(0x0020_0000),
        limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
        stride: 0x18,
        divisor: 0,
        instanced: false,
        range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64)).unwrap(),
    }];
    draw_cmd.vertex_attribs = vec![
        Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        },
        Maxwell3dVertexAttrib {
            location: 1,
            stream: 0,
            offset: 16,
            format: 7,
            size: 0x12,
            bgra: false,
            constant: false,
        },
    ];
    sink.draw(&draw_cmd, &mut bus).unwrap();
    assert_ne!(
        capture.state(),
        crate::rdc_capture::RdcCaptureState::Starting,
        "#385 [D1]: resident draw without clear must step RdcCapture out of Starting"
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn verify_resident_sampled_draw_compares_against_exact() {
    let mut bus = ResidentTestBus::new(0xA_0000_0000);
    let (w, h) = (16u32, 16u32);
    let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
    let (rt0_va, rt1_va) = (0x0030_0000u64, 0x0032_0000u64);
    let (header_va, sampler_va, cbuf_va) = (0x0023_0000u64, 0x0024_0000u64, 0x0022_0000u64);
    let bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt0_va, bytes);
    bus.inner.map_zero(rt1_va, bytes);
    let tic_rt0 = make_tic_a8b8g8r8(rt0_va, w, h, false, w * 4, 1);
    bus.inner.write_bytes(
        header_va,
        &tic_rt0
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    bus.inner.write_bytes(
        sampler_va,
        &make_tsc(0, 0, 1, 1)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    bus.inner.write_bytes(cbuf_va, &0u32.to_le_bytes());

    let rt0 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt0_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let rt1 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt1_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(bytes as u64)).unwrap(),
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Verify,
        ..VkMaxwell3dSinkConfig::default()
    });
    let clear_rt0 = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt0),
        zeta: None,
        clear_color: [0.25, 0.5, 0.75, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&clear_rt0, &mut bus).unwrap();
    let mut clear_rt1 = clear_rt0.clone();
    clear_rt1.rt = Some(rt1);
    clear_rt1.clear_color = [0.0, 0.0, 0.0, 1.0];
    sink.clear(&clear_rt1, &mut bus).unwrap();

    let vb_u64 = vb_len as u64;
    let mut draw_cmd = sample_draw_snapshot(rt1);
    draw_cmd.zeta = None;
    draw_cmd.depth_state.test_enable = false;
    draw_cmd.depth_state.write_enable = false;
    draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
    draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
    draw_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cbuf_va),
        size: 16,
    });
    draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(0x0020_0000),
        limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
        stride: 0x18,
        divisor: 0,
        instanced: false,
        range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64)).unwrap(),
    }];
    draw_cmd.vertex_attribs = vec![
        Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        },
        Maxwell3dVertexAttrib {
            location: 1,
            stream: 0,
            offset: 16,
            format: 7,
            size: 0x12,
            bgra: false,
            constant: false,
        },
    ];
    draw_cmd.viewport.clip.width = u16::try_from(w).unwrap();
    draw_cmd.viewport.clip.height = u16::try_from(h).unwrap();
    draw_cmd.scissor.max_x = u16::try_from(w).unwrap();
    draw_cmd.scissor.max_y = u16::try_from(h).unwrap();
    draw_cmd.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 4,
    };
    draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 4,
    };
    sink.draw(&draw_cmd, &mut bus).unwrap();

    assert!(sink.resident_rt_as_tex_hits() > 0);
    assert_eq!(sink.rt_verify_skipped(), 0);
    assert_eq!(sink.rt_verify_mismatches(), 0);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_blit_2d_stays_on_gpu_and_matches_exact_with_zero_landings() {
    use viberden_gpu_core::maxwell::{
        Fermi2dBlitSink, Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect,
        Fermi2dSurface, Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let (src_va, dst_va) = (0x0040_0000u64, 0x0041_0000u64);
    let bytes = (w * h * 4) as usize;

    let make_surf = |va: u64| Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xD5,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(src_va),
        dst: make_surf(dst_va),
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        dst_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };
    let mut src_px = vec![0u8; bytes];
    for (i, px) in src_px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *px = [u8::try_from(i % 256).unwrap(), 0x40, 0x80, 0xFF];
    }

    let mut exact_bus = ResidentTestBus::new(0x7_0000_0000);
    exact_bus.inner.write_bytes(src_va, &src_px);
    exact_bus.inner.map_zero(dst_va, bytes);
    let mut exact_2d =
        crate::fermi_2d_sink::VkFermi2dSink::new(crate::fermi_2d_sink::VkFermi2dSinkConfig {
            validation: true,
            ..crate::fermi_2d_sink::VkFermi2dSinkConfig::default()
        });
    exact_2d.blit_2d(&op, &mut exact_bus).unwrap();
    let mut exact_dst = vec![0u8; bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(dst_va), &mut exact_dst)
        .unwrap();
    assert_eq!(exact_2d.finish().unwrap().error_count, 0);

    let mut res_bus = ResidentTestBus::new(0x7_0000_0000);
    res_bus.inner.write_bytes(src_va, &src_px);
    res_bus.inner.map_zero(dst_va, bytes);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    assert!(sink.try_resident_blit_2d(&op, &mut res_bus).unwrap());
    assert_eq!(sink.resident_2d_blits(), 1);
    assert_eq!(res_bus.land_calls, 0);
    // Packed linear 1:1 non-overlapping copies stay on GPU as resident SSBO vkCmdCopyBuffer.
    assert_eq!(sink.perf_snapshot().rblit_linear_ssbo_ok, 1);
    assert_eq!(sink.land_handle().dirty_surface_count(), 0);
    assert_eq!(sink.land_handle().dirty_ssbo_count(), 1);

    sink.flush_dirty_ssbos(&mut res_bus).unwrap();
    assert_eq!(sink.land_handle().dirty_ssbo_count(), 0);
    let mut res_dst = vec![0u8; bytes];
    res_bus
        .read_gpu(GpuVAddr::new(dst_va), &mut res_dst)
        .unwrap();
    assert_eq!(res_dst, exact_dst);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_blit_2d_self_overlap_copy_passes_vl() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let va = 0x0042_0000u64;
    let bytes = (w * h * 4) as usize;
    let surf = Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xCF,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: surf,
        dst: surf,
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        dst_rect: Fermi2dRect {
            x0: 4,
            y0: 4,
            x1: 12,
            y1: 12,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };
    let mut bus = ResidentTestBus::new(0x8_0000_0000);
    bus.inner.write_bytes(va, &vec![0x5Au8; bytes]);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    assert!(sink.try_resident_blit_2d(&op, &mut bus).unwrap());
    assert_eq!(sink.resident_2d_blits(), 1);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_batched_multi_draw_clear_blit_matches_exact_and_flushes_on_readback() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let (rt_va, dst_va) = (0x0044_0000u64, 0x0045_0000u64);
    let bytes = (w * h * 4) as usize;

    let mut bus = ResidentTestBus::new(0x9_0000_0000);
    bus.inner.map_zero(rt_va, bytes);
    bus.inner.map_zero(dst_va, bytes);

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [1.0, 0.5, 0.25, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let make_surf = |va: u64| Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xD5,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let blit_op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(rt_va),
        dst: make_surf(dst_va),
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        dst_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    // Batched clear + blit stay deferred in one CB until explicit landing/readback flushes them.
    sink.clear(&clear_cmd, &mut bus).unwrap();
    assert!(sink.try_resident_blit_2d(&blit_op, &mut bus).unwrap());
    assert_eq!(bus.mark_calls, 2);
    assert_eq!(bus.land_calls, 0);

    let landed = sink
        .land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(landed, 2);
    let mut rt_out = vec![0u8; bytes];
    let mut dst_out = vec![0u8; bytes];
    bus.read_gpu(GpuVAddr::new(rt_va), &mut rt_out).unwrap();
    bus.read_gpu(GpuVAddr::new(dst_va), &mut dst_out).unwrap();
    assert_eq!(dst_out, rt_out);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_batching_combines_multiple_ops_into_single_submit() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let (rt_va, dst_va) = (0x0044_0000u64, 0x0045_0000u64);
    let bytes = (w * h * 4) as usize;

    let mut bus = ResidentTestBus::new(0xA_0000_0000);
    bus.inner.map_zero(rt_va, bytes);
    bus.inner.map_zero(dst_va, bytes);

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let make_clear = |clear_color: [f32; 4]| Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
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
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let make_surf = |va: u64| Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xD5,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let blit_op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(rt_va),
        dst: make_surf(dst_va),
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        dst_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    // Queue 3 clears + 1 resident 2D blit (4 ops) without any intermediate flush.
    sink.clear(&make_clear([0.1, 0.2, 0.3, 1.0]), &mut bus)
        .unwrap();
    sink.clear(&make_clear([0.2, 0.3, 0.4, 1.0]), &mut bus)
        .unwrap();
    sink.clear(&make_clear([1.0, 0.5, 0.25, 1.0]), &mut bus)
        .unwrap();
    assert!(sink.try_resident_blit_2d(&blit_op, &mut bus).unwrap());
    assert_eq!(sink.resident_batch_flushes(), 0);

    let landed = sink
        .land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(landed, 2);
    assert_eq!(sink.resident_batch_flushes(), 1);

    let mut rt_out = vec![0u8; bytes];
    let mut dst_out = vec![0u8; bytes];
    bus.read_gpu(GpuVAddr::new(rt_va), &mut rt_out).unwrap();
    bus.read_gpu(GpuVAddr::new(dst_va), &mut dst_out).unwrap();
    assert_eq!(dst_out, rt_out);
    assert_eq!(&dst_out[..4], &[255, 128, 64, 255]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

/// Zelda Echoes of Wisdom draws its last pass in `R11G11B10_FLOAT` and has the 2D engine write it
/// to the sRGB screen buffer; the bits were copied unconverted and the picture was noise.
#[test]
fn resident_blit_2d_between_formats_of_one_size_converts_like_the_exact_path() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let bytes = (w * h * 4) as usize;
    let (src_va, dst_va) = (0x0044_0000u64, 0x0045_0000u64);
    let mut bus = ResidentTestBus::new(0xB_0000_0000);
    for va in [src_va, dst_va] {
        bus.inner.map_zero(va, bytes);
    }
    let clear = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: false,
            slot: 0,
            address: GpuVAddr::new(src_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xE0,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(src_va), ByteLen::new(bytes as u64)).unwrap(),
        }),
        zeta: None,
        clear_color: [0.5, 0.25, 0.125, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let surface = |va: u64, format: u32| Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let rect = Fermi2dRect {
        x0: 0,
        y0: 0,
        x1: w,
        y1: h,
    };
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.clear(&clear, &mut bus).unwrap();
    let blit = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: surface(src_va, 0xE0),
        dst: surface(dst_va, 0xD6),
        src_rect: rect,
        dst_rect: rect,
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };
    assert!(sink.try_resident_blit_2d(&blit, &mut bus).unwrap());
    sink.land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    let mut texel = [0u8; 4];
    bus.read_gpu(GpuVAddr::new(dst_va), &mut texel).unwrap();
    // Linear 0.5, 0.25 and 0.125 encoded as sRGB.
    assert_eq!(texel, [188, 137, 99, 255]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_blit_2d_srgb_unorm_alias_copy_stays_on_gpu_with_exact_bytes() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let bytes = (w * h * 4) as usize;
    let rt_srgb_va = 0x0044_0000u64;
    let rt_unorm_va = 0x0045_0000u64;
    let dst_srgb_va = 0x0046_0000u64;
    let dst_unorm_va = 0x0047_0000u64;

    let mut bus = ResidentTestBus::new(0xB_0000_0000);
    for va in [rt_srgb_va, rt_unorm_va, dst_srgb_va, dst_unorm_va] {
        bus.inner.map_zero(va, bytes);
    }

    let make_clear = |va: u64, fmt: u32, framebuffer_srgb: bool| Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: false,
            slot: 0,
            address: GpuVAddr::new(va),
            width: w * 4,
            height: h,
            depth: 1,
            format: fmt,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(bytes as u64)).unwrap(),
        }),
        zeta: None,
        clear_color: [0.5, 0.25, 0.125, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb,
    };
    let make_surf = |va: u64, fmt: u32| Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: fmt,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let rect = Fermi2dRect {
        x0: 0,
        y0: 0,
        x1: w,
        y1: h,
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    // Direction 1: sRGB RT (0xD6) read by a 1:1 UNORM 2D copy (0xD5): the 2D engine moves the
    // bytes, so the resident path copies the image raw instead of a converting vkCmdBlitImage.
    sink.clear(&make_clear(rt_srgb_va, 0xD6, true), &mut bus)
        .unwrap();
    let blit_srgb_to_unorm = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(rt_srgb_va, 0xD5),
        dst: make_surf(dst_unorm_va, 0xD5),
        src_rect: rect,
        dst_rect: rect,
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };
    assert!(
        sink.try_resident_blit_2d(&blit_srgb_to_unorm, &mut bus)
            .unwrap()
    );

    // Direction 2: UNORM RT (0xD5) read by a 1:1 sRGB 2D copy (0xD6).
    sink.clear(&make_clear(rt_unorm_va, 0xD5, false), &mut bus)
        .unwrap();
    let blit_unorm_to_srgb = Maxwell2dBlitOp {
        src: make_surf(rt_unorm_va, 0xD6),
        dst: make_surf(dst_srgb_va, 0xD6),
        ..blit_srgb_to_unorm
    };
    assert!(
        sink.try_resident_blit_2d(&blit_unorm_to_srgb, &mut bus)
            .unwrap()
    );
    assert_eq!(sink.resident_2d_blits(), 2);
    sink.land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    let mut srgb_rt = [0u8; 4];
    let mut unorm_copy = [0u8; 4];
    let mut unorm_rt = [0u8; 4];
    let mut srgb_copy = [0u8; 4];
    bus.read_gpu(GpuVAddr::new(rt_srgb_va), &mut srgb_rt)
        .unwrap();
    bus.read_gpu(GpuVAddr::new(dst_unorm_va), &mut unorm_copy)
        .unwrap();
    bus.read_gpu(GpuVAddr::new(rt_unorm_va), &mut unorm_rt)
        .unwrap();
    bus.read_gpu(GpuVAddr::new(dst_srgb_va), &mut srgb_copy)
        .unwrap();
    // sRGB-encoded 0.5 is 188; a converting blit would store 128 in the UNORM copy.
    assert!(srgb_rt[0] > 170);
    assert_eq!(unorm_copy, srgb_rt);
    // UNORM8 of 0.5 may round either way (Vulkan conversion precision).
    assert!((127..=128).contains(&unorm_rt[0]));
    assert_eq!(srgb_copy, unorm_rt);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_blit_2d_overlapping_distinct_keys_falls_back_cleanly() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (src_w, src_h, dst_h) = (16u32, 16u32, 8u32);
    let pitch = src_w * 4;
    let src_bytes = (pitch * src_h) as usize;
    let shared_va = 0x0044_0000u64;

    let mut bus = ResidentTestBus::new(0xC_0000_0000);
    bus.inner.map_zero(shared_va, src_bytes);

    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: false,
            slot: 0,
            address: GpuVAddr::new(shared_va),
            width: pitch,
            height: src_h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(shared_va), ByteLen::new(src_bytes as u64))
                .unwrap(),
        }),
        zeta: None,
        clear_color: [0.0, 1.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let make_surf = |h: u32| Fermi2dSurface {
        address: GpuVAddr::new(shared_va),
        width: src_w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xD5,
        layout: Fermi2dSurfaceLayout::Linear { pitch },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let blit_op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(src_h),
        dst: make_surf(dst_h),
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: src_w,
            y1: dst_h,
        },
        dst_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: src_w,
            y1: dst_h,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.clear(&clear_cmd, &mut bus).unwrap();
    assert!(!sink.try_resident_blit_2d(&blit_op, &mut bus).unwrap());
    assert_eq!(sink.resident_2d_blits(), 0);
    // Overlapping dirty src surface must have been landed before returning Ok(false).
    let mut landed_bytes = [0u8; 4];
    bus.read_gpu(GpuVAddr::new(shared_va), &mut landed_bytes)
        .unwrap();
    assert_eq!(landed_bytes, [0, 255, 0, 255]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[cfg(windows)]
fn make_direct_present_clear(
    rt_va: u64,
    rt_w: u32,
    rt_h: u32,
    color: [f32; 4],
    scissor: Option<viberden_gpu_core::Maxwell3dScissor>,
) -> Maxwell3dClearSnapshot {
    let pitch = rt_w.saturating_mul(4);
    let rt_bytes = u64::from(pitch).saturating_mul(u64::from(rt_h));
    Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: pitch,
            height: rt_h,
            depth: 1,
            is_volume: false,
            layer_stride: 0,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(rt_bytes)).unwrap(),
        }),
        zeta: None,
        clear_color: color,
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    }
}

#[cfg(windows)]
fn screenshot_px_at(shot: &crate::PresentedScreenshot, x: usize, y: usize) -> [u8; 4] {
    let w = usize::try_from(shot.width).unwrap();
    let off = y.saturating_mul(w).saturating_add(x).saturating_mul(4);
    [
        shot.rgba8[off],
        shot.rgba8[off.saturating_add(1)],
        shot.rgba8[off.saturating_add(2)],
        shot.rgba8[off.saturating_add(3)],
    ]
}

#[cfg(windows)]
#[test]
fn resident_vram_direct_swapchain_present_and_flip_zero_vl_errors() {
    use viberden_gpu_core::{Maxwell3dScissor as CoreScissor, PresentFilterMode};
    use viberden_policy::GpuResidencyMode;
    use viberden_session::{DisplayConfig, PresentAaMode, VSyncMode};

    use super::super::VkMaxwell3dWindowPresentConfig;
    use crate::win32_headless::{ThreadDpiScope, Win32HiddenWindow};

    let _dpi = ThreadDpiScope::enter_per_monitor_v2();
    let win = Win32HiddenWindow::create().unwrap();
    win.resize(128, 128, 8192).unwrap();

    let (rt_w, rt_h) = (64u32, 64u32);
    let rt_bytes = usize::try_from(rt_w * rt_h * 4).unwrap();
    let rt_va = 0x0050_0000u64;

    let mut bus = ResidentTestBus::new(0xD_0000_0000);
    bus.inner.map_zero(rt_va, rt_bytes);
    let mut phys_ranges = Vec::new();
    bus.resolve_gpu_physical_ranges(
        GpuVAddr::new(rt_va),
        ByteLen::new(u64::try_from(rt_bytes).unwrap()),
        &mut phys_ranges,
    )
    .unwrap();

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: GpuResidencyMode::Resident,
        window_present: Some(VkMaxwell3dWindowPresentConfig {
            hwnd: win.hwnd(),
            display: DisplayConfig {
                present_filter: PresentFilterMode::ScaleForce,
                present_aa: PresentAaMode::None,
                vsync: VSyncMode::Fifo,
                background_rgba: [0, 0, 0, 255],
                ..DisplayConfig::default()
            },
        }),
        ..VkMaxwell3dSinkConfig::default()
    });
    let present_handle = sink
        .present_handle()
        .expect("present_handle must exist when window_present is configured");

    // Render top-half RED, bottom-half BLUE into resident Color RT (zero landings).
    sink.clear(
        &make_direct_present_clear(rt_va, rt_w, rt_h, [1.0, 0.0, 0.0, 1.0], None),
        &mut bus,
    )
    .unwrap();
    sink.clear(
        &make_direct_present_clear(
            rt_va,
            rt_w,
            rt_h,
            [0.0, 0.0, 1.0, 1.0],
            Some(CoreScissor {
                enabled: true,
                min_x: 0,
                min_y: 32,
                max_x: 64,
                max_y: 64,
            }),
        ),
        &mut bus,
    )
    .unwrap();
    sink.flush_pending_async_msgs().unwrap();
    assert_eq!(sink.resident_rt_landings(), 0);

    // 1. Direct zero-copy VRAM present (flip_v = false).
    assert!(
        present_handle
            .try_present_resident(phys_ranges.clone(), rt_w, rt_h, false)
            .unwrap()
    );
    assert_eq!(sink.resident_rt_landings(), 0);
    let stats1 = present_handle.stats();
    assert_eq!(stats1.resident_vram_presents, 1);
    assert_eq!(stats1.fallback_cpu_presents, 0);
    assert_eq!(stats1.frames_presented, 1);

    let shot_normal = present_handle.capture_screenshot().unwrap();
    assert_eq!((shot_normal.width, shot_normal.height), (128, 128));
    let top_normal = screenshot_px_at(&shot_normal, 64, 32);
    let bot_normal = screenshot_px_at(&shot_normal, 64, 96);
    assert!(top_normal[0] > 200 && top_normal[2] < 50, "{top_normal:?}");
    assert!(bot_normal[2] > 200 && bot_normal[0] < 50, "{bot_normal:?}");

    // 2. Direct zero-copy VRAM present with vertical flip (flip_v = true).
    assert!(
        present_handle
            .try_present_resident(phys_ranges.clone(), rt_w, rt_h, true)
            .unwrap()
    );
    assert_eq!(sink.resident_rt_landings(), 0);
    let shot_flipped = present_handle.capture_screenshot().unwrap();
    let top_flipped = screenshot_px_at(&shot_flipped, 64, 32);
    let bot_flipped = screenshot_px_at(&shot_flipped, 64, 96);
    assert!(
        top_flipped[2] > 200 && top_flipped[0] < 50,
        "{top_flipped:?}"
    );
    assert!(
        bot_flipped[0] > 200 && bot_flipped[2] < 50,
        "{bot_flipped:?}"
    );

    // A frame of fewer rows shows only those of the surface: two thirds of it are red. It covers
    // rows 28 to 100 of the window.
    for (flip_v, red, blue) in [(false, 72, 88), (true, 56, 40)] {
        assert!(
            present_handle
                .try_present_resident(phys_ranges.clone(), rt_w, 48, flip_v)
                .unwrap()
        );
        let shot = present_handle.capture_screenshot().unwrap();
        let (red, blue) = (
            screenshot_px_at(&shot, 64, red),
            screenshot_px_at(&shot, 64, blue),
        );
        assert!(red[0] > 200 && red[2] < 50, "{flip_v}: {red:?}");
        assert!(blue[2] > 200 && blue[0] < 50, "{flip_v}: {blue:?}");
    }
    assert_eq!(sink.resident_rt_landings(), 0);

    // 3. Post-present re-clear on the same resident Color RT (0 Sync Validation hazards).
    sink.clear(
        &make_direct_present_clear(rt_va, rt_w, rt_h, [0.0, 1.0, 0.0, 1.0], None),
        &mut bus,
    )
    .unwrap();
    sink.flush_pending_async_msgs().unwrap();
    assert!(
        present_handle
            .try_present_resident(phys_ranges, rt_w, rt_h, false)
            .unwrap()
    );
    let shot_green = present_handle.capture_screenshot().unwrap();
    let mid_green = screenshot_px_at(&shot_green, 64, 64);
    assert!(
        mid_green[1] > 200 && mid_green[0] < 50 && mid_green[2] < 50,
        "{mid_green:?}"
    );
    assert_eq!(sink.resident_rt_landings(), 0);

    // 4. Non-resident physical range returns Ok(false) and CPU fallback increments counter.
    assert!(
        !present_handle
            .try_present_resident(vec![(0x9_9999_0000, 0x4000)], rt_w, rt_h, false)
            .unwrap()
    );
    present_handle
        .present_rgba8_fallback(vec![255u8; 32 * 32 * 4], 32, 32, false)
        .unwrap();
    let stats_final = present_handle.stats();
    assert_eq!(stats_final.fallback_cpu_presents, 1);
    assert!(stats_final.resident_vram_presents >= 3);

    // 5. Clean teardown with 0 Validation Layer / Sync Validation errors and live external HWND.
    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
    assert_eq!(
        crate::win32_headless::query_hwnd_client_extent(win.hwnd()).unwrap(),
        (128, 128)
    );
    win.destroy();
}

/// The guest gets the image on screen back when it queues the next one, so a capture taken then
/// must come from the next one.
#[cfg(windows)]
#[test]
fn capture_waits_for_the_queued_frame_instead_of_reading_an_image_being_redrawn() {
    use viberden_policy::GpuResidencyMode;
    use viberden_session::DisplayConfig;

    use super::super::VkMaxwell3dWindowPresentConfig;
    use crate::win32_headless::{ThreadDpiScope, Win32HiddenWindow};

    let _dpi = ThreadDpiScope::enter_per_monitor_v2();
    let win = Win32HiddenWindow::create().unwrap();
    win.resize(128, 128, 8192).unwrap();

    let (w, h) = (64u32, 64u32);
    let bytes = usize::try_from(w * h * 4).unwrap();
    let (first_va, second_va) = (0x0050_0000u64, 0x0060_0000u64);
    let mut bus = ResidentTestBus::new(0xD_0000_0000);
    let mut phys = [Vec::new(), Vec::new()];
    for (va, ranges) in [first_va, second_va].into_iter().zip(&mut phys) {
        bus.inner.map_zero(va, bytes);
        bus.resolve_gpu_physical_ranges(
            GpuVAddr::new(va),
            ByteLen::new(u64::try_from(bytes).unwrap()),
            ranges,
        )
        .unwrap();
    }
    let [first, second] = phys;
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: GpuResidencyMode::Resident,
        window_present: Some(VkMaxwell3dWindowPresentConfig {
            hwnd: win.hwnd(),
            display: DisplayConfig::default(),
        }),
        ..VkMaxwell3dSinkConfig::default()
    });
    let handle = sink.present_handle().unwrap();
    let mut paint = |va: u64, rgba: [f32; 4]| {
        sink.clear(&make_direct_present_clear(va, w, h, rgba, None), &mut bus)
            .unwrap();
        sink.flush_pending_async_msgs().unwrap();
    };

    paint(first_va, [1.0, 0.0, 0.0, 1.0]);
    assert!(handle.try_present_resident(first, w, h, false).unwrap());

    // The guest queues the second frame, gets the first image back and starts drawing on it.
    let on_its_way = handle.frame_queued();
    paint(second_va, [0.0, 0.0, 1.0, 1.0]);
    paint(first_va, [0.0, 1.0, 0.0, 1.0]);
    let shot = std::thread::scope(|s| {
        let capture = s.spawn(|| handle.capture_screenshot().unwrap());
        // Long enough for a capture that does not wait to come back, and for the idle repaint.
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!capture.is_finished(), "the second frame is not shown yet");
        assert!(handle.try_present_resident(second, w, h, false).unwrap());
        capture.join().unwrap()
    });
    drop(on_its_way);
    let px = screenshot_px_at(&shot, 64, 64);
    assert!(px[2] > 200 && px[0] < 50 && px[1] < 50, "{px:?}");

    // With nothing on its way the frame on screen is safe to read again.
    let again = handle.capture_screenshot().unwrap();
    assert_eq!(screenshot_px_at(&again, 64, 64), px);

    // A queued frame that never gets shown must not hold a capture back.
    let given_up = handle.frame_queued();
    std::thread::scope(|s| {
        let capture = s.spawn(|| handle.capture_screenshot().unwrap());
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(given_up);
        assert_eq!(screenshot_px_at(&capture.join().unwrap(), 64, 64), px);
    });

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
    win.destroy();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end mixed-RT, depth-only, and high-water dummy growth parity test"
)]
fn resident_mixed_rt_formats_sizes_and_depth_only_zero_flushes_and_exact_parity() {
    let (rt64_va, rt32_va, rt96_va, zeta64_va, prog_va, vb_va) = (
        0x0010_0000u64,
        0x0020_0000u64,
        0x0030_0000u64,
        0x0040_0000u64,
        0x0050_0000u64,
        0x0060_0000u64,
    );
    let rt64_bytes = 64 * 64 * 4;
    let rt32_bytes = 32 * 32 * 8; // R16G16B16A16Float = 8 BPP
    let rt96_bytes = 96 * 96 * 4;
    let zeta64_bytes = 64 * 64 * 4;

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let make_solid_fs = |rgba: [f32; 4]| {
        build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, rgba[0].to_bits()),
                enc_mov32i(1, rgba[1].to_bits()),
                enc_mov32i(2, rgba[2].to_bits()),
                enc_mov32i(3, rgba[3].to_bits()),
                enc_exit(),
            ],
        )
    };
    let fs_green = make_solid_fs([0.0, 1.0, 0.0, 1.0]);
    let fs_half_blue = make_solid_fs([0.0, 0.0, 1.0, 0.5]);
    let fs_hdr = make_solid_fs([0.75, 0.25, 0.5, 1.0]);

    let make_tri_vb = |z: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(3 * 16);
        for (x, y) in [
            (-1.0_f32, -1.0_f32),
            (3.0_f32, -1.0_f32),
            (-1.0_f32, 3.0_f32),
        ] {
            for f in [x, y, z, 1.0_f32] {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        out
    };
    let vb_near = make_tri_vb(0.25);
    let vb_mid = make_tri_vb(0.5);

    let setup_bus = |bus: &mut ResidentTestBus| {
        bus.inner.map_zero(rt64_va, rt64_bytes);
        bus.inner.map_zero(rt32_va, rt32_bytes);
        bus.inner.map_zero(rt96_va, rt96_bytes);
        bus.inner.map_zero(zeta64_va, zeta64_bytes);
        bus.inner.write_bytes(prog_va, &vs);
        bus.inner.write_bytes(prog_va + 0x400, &fs_green);
        bus.inner.write_bytes(prog_va + 0x800, &fs_half_blue);
        bus.inner.write_bytes(prog_va + 0xC00, &fs_hdr);
        bus.inner.write_bytes(vb_va, &vb_near);
        bus.inner.write_bytes(vb_va + 0x100, &vb_mid);
    };

    let rt64 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt64_va),
        width: 64 * 4,
        height: 64,
        depth: 1,
        format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt64_va), ByteLen::new(rt64_bytes as u64)).unwrap(),
    };
    let rt32_f16 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt32_va),
        width: 32 * 8,
        height: 32,
        depth: 1,
        format: MaxwellRtFormat::R16G16B16A16Float.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt32_va), ByteLen::new(rt32_bytes as u64)).unwrap(),
    };
    let rt96 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt96_va),
        width: 96 * 4,
        height: 96,
        depth: 1,
        format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt96_va), ByteLen::new(rt96_bytes as u64)).unwrap(),
    };
    let zeta64 = viberden_gpu_core::Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(zeta64_va),
        width: 64,
        height: 64,
        depth: 1,
        format: 0x14, // S8Z24Unorm -> D24UnormS8Uint
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(zeta64_va), ByteLen::new(zeta64_bytes as u64))
            .unwrap(),
    };

    let make_clear = |rt: Option<Maxwell3dRenderTarget>,
                      zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
                      color: [f32; 4],
                      depth: Option<f32>| {
        Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt,
            zeta,
            clear_color: color,
            clear_color_bits: [0; 4],
            clear_depth: depth.unwrap_or(1.0),
            clear_stencil: 0,
            clear_r: rt.is_some(),
            clear_g: rt.is_some(),
            clear_b: rt.is_some(),
            clear_a: rt.is_some(),
            clear_z: depth.is_some(),
            clear_s: depth.is_some(),
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        }
    };

    let make_draw = |rt: Option<Maxwell3dRenderTarget>,
                     zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
                     w: u16,
                     h: u16,
                     fs_off: u64,
                     vb_off: u64,
                     blend_enable: bool,
                     depth_enable: bool| {
        let mut cmd = sample_draw_snapshot(rt.unwrap_or(rt64));
        if let Some(r) = rt {
            cmd.rt0 = Some(r);
            cmd.render_targets = vec![Some(r)];
        } else {
            cmd.rt0 = None;
            cmd.render_targets = Vec::new();
        }
        cmd.zeta = zeta;
        cmd.depth_state.test_enable = depth_enable;
        cmd.depth_state.write_enable = depth_enable;
        cmd.depth_state.compare_func = 0x201; // Less
        cmd.blend_state.enable = blend_enable;
        cmd.blend_state.src_color_factor = 0x5; // SrcAlpha
        cmd.blend_state.dst_color_factor = 0x6; // OneMinusSrcAlpha
        cmd.blend_state.src_alpha_factor = 2; // One
        cmd.blend_state.dst_alpha_factor = 1; // Zero
        cmd.blend_states[0] = cmd.blend_state;
        cmd.vertex_program.gpu_va = GpuVAddr::new(prog_va);
        cmd.fragment_program.gpu_va = GpuVAddr::new(prog_va + fs_off);
        let vb_addr = vb_va + vb_off;
        cmd.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(vb_addr),
            limit: GpuVAddr::new(vb_addr + 47),
            stride: 16,
            divisor: 0,
            instanced: false,
            range: GpuVAddrRange::new(GpuVAddr::new(vb_addr), ByteLen::new(48)).unwrap(),
        }];
        cmd.vertex_attribs = vec![Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        }];
        cmd.viewport.scale = [f32::from(w) * 0.5, f32::from(h) * 0.5, 1.0];
        cmd.viewport.translate = [f32::from(w) * 0.5, f32::from(h) * 0.5, 0.0];
        cmd.viewport.clip.width = w;
        cmd.viewport.clip.height = h;
        cmd.scissor.max_x = w;
        cmd.scissor.max_y = h;
        cmd
    };

    let clear_64_z = make_clear(Some(rt64), Some(zeta64), [1.0, 0.0, 0.0, 1.0], Some(0.75));
    let draw_64_z = make_draw(Some(rt64), Some(zeta64), 64, 64, 0x400, 0x100, false, true);
    let clear_32_f16 = make_clear(Some(rt32_f16), None, [0.0, 0.0, 0.0, 1.0], None);
    let draw_32_f16 = make_draw(Some(rt32_f16), None, 32, 32, 0xC00, 0x0, false, false);
    let draw_64_blend_noz = make_draw(Some(rt64), None, 64, 64, 0x800, 0x0, true, false);

    // 1. Run mixed-format, mixed-size sequence on Exact oracle.
    let mut exact_bus = ResidentTestBus::new(0xE_0000_0000);
    setup_bus(&mut exact_bus);
    let mut exact_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Exact,
        ..VkMaxwell3dSinkConfig::default()
    });
    exact_sink.clear(&clear_64_z, &mut exact_bus).unwrap();
    exact_sink.draw(&draw_64_z, &mut exact_bus).unwrap();
    exact_sink.clear(&clear_32_f16, &mut exact_bus).unwrap();
    exact_sink.draw(&draw_32_f16, &mut exact_bus).unwrap();
    exact_sink.draw(&draw_64_blend_noz, &mut exact_bus).unwrap();
    let exact_report = exact_sink.finish().unwrap();
    assert_eq!(exact_report.error_count, 0, "{:?}", exact_report.messages);

    let mut exact_rt64 = vec![0u8; rt64_bytes];
    let mut exact_rt32 = vec![0u8; rt32_bytes];
    let mut exact_zeta64 = vec![0u8; zeta64_bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(rt64_va), &mut exact_rt64)
        .unwrap();
    exact_bus
        .read_gpu(GpuVAddr::new(rt32_va), &mut exact_rt32)
        .unwrap();
    exact_bus
        .read_gpu(GpuVAddr::new(zeta64_va), &mut exact_zeta64)
        .unwrap();

    // Draws are queued to the worker, so its counter only means something once it has caught up.
    let synced_flushes = |sink: &mut VkMaxwell3dSink| {
        let (reply, done) = std::sync::mpsc::sync_channel(1);
        sink.image
            .ensure_worker_flushed()
            .unwrap()
            .send(WorkerMsg::QueryResidentSurfaces { reply })
            .unwrap();
        done.recv().unwrap().unwrap();
        sink.resident_batch_flushes()
    };

    // 2. Run the exact same mixed-format, mixed-size sequence in Resident mode.
    let mut res_bus = ResidentTestBus::new(0xE_1000_0000);
    setup_bus(&mut res_bus);
    let mut res_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    res_sink.clear(&clear_64_z, &mut res_bus).unwrap();
    res_sink.draw(&draw_64_z, &mut res_bus).unwrap();
    res_sink.clear(&clear_32_f16, &mut res_bus).unwrap();
    res_sink.draw(&draw_32_f16, &mut res_bus).unwrap();
    res_sink.draw(&draw_64_blend_noz, &mut res_bus).unwrap();

    // Zero spurious flushes across 64x64 RGBA8+D24S8 -> 32x32 RGBA16F(no-Z) -> 64x64 RGBA8(no-Z)!
    assert_eq!(
        synced_flushes(&mut res_sink),
        0,
        "switching RT sizes/formats must not flush the pending resident batch"
    );

    let landed = res_sink
        .land_handle()
        .land_all_dirty_surfaces(&mut res_bus)
        .unwrap();
    assert_eq!(landed, 3);
    assert_eq!(synced_flushes(&mut res_sink), 1);

    let mut res_rt64 = vec![0u8; rt64_bytes];
    let mut res_rt32 = vec![0u8; rt32_bytes];
    let mut res_zeta64 = vec![0u8; zeta64_bytes];
    res_bus
        .read_gpu(GpuVAddr::new(rt64_va), &mut res_rt64)
        .unwrap();
    res_bus
        .read_gpu(GpuVAddr::new(rt32_va), &mut res_rt32)
        .unwrap();
    res_bus
        .read_gpu(GpuVAddr::new(zeta64_va), &mut res_zeta64)
        .unwrap();
    assert_eq!(res_rt64, exact_rt64);
    assert_eq!(res_rt32, exact_rt32);
    assert_eq!(res_zeta64, exact_zeta64);

    // 3. Depth-only draw (no color RT) into 64x64 D24S8 at z=0.25 (< 0.5) must batch with 0 flushes.
    let draw_depth_only = make_draw(None, Some(zeta64), 64, 64, 0x400, 0x0, false, true);
    res_sink.draw(&draw_depth_only, &mut res_bus).unwrap();
    assert_eq!(synced_flushes(&mut res_sink), 1);

    // 4. Grow-only dummy depth target: drawing to a larger 96x96 RT with no depth grows dummy depth
    //    once, then alternating 96x96 -> 32x32 -> 64x64 -> 96x96 produces ZERO additional flushes.
    let clear_96 = make_clear(Some(rt96), None, [0.25, 0.5, 0.75, 1.0], None);
    let draw_96_noz = make_draw(Some(rt96), None, 96, 96, 0x400, 0x0, false, false);
    res_sink.clear(&clear_96, &mut res_bus).unwrap();
    res_sink.draw(&draw_96_noz, &mut res_bus).unwrap();
    let flushes_after_grow = synced_flushes(&mut res_sink);
    assert_eq!(
        flushes_after_grow, 2,
        "one grow-only flush for 96x96 dummy depth"
    );

    res_sink.draw(&draw_32_f16, &mut res_bus).unwrap();
    res_sink.draw(&draw_64_blend_noz, &mut res_bus).unwrap();
    res_sink.draw(&draw_96_noz, &mut res_bus).unwrap();
    res_sink.draw(&draw_depth_only, &mut res_bus).unwrap();
    assert_eq!(
        synced_flushes(&mut res_sink),
        flushes_after_grow,
        "once dummy targets reach 96x96 high-water mark, alternating sizes/formats must not flush"
    );

    res_sink
        .land_handle()
        .land_all_dirty_surfaces(&mut res_bus)
        .unwrap();
    let mut landed_z = vec![0u8; 4];
    res_bus
        .read_gpu(GpuVAddr::new(zeta64_va), &mut landed_z)
        .unwrap();
    let z24 = u32::from_le_bytes(landed_z.try_into().unwrap()) >> 8;
    assert_eq!(
        z24,
        f32_to_z24(0.25_f32),
        "depth-only draw must update resident ZETA to z=0.25"
    );

    let res_report = res_sink.finish().unwrap();
    assert_eq!(res_report.error_count, 0, "{:?}", res_report.messages);
    assert_eq!(res_report.warning_count, 0, "{:?}", res_report.messages);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "sets up two resident RTs and verifies steady-state mirror_epoch stability across clears, draws, landing, and re-dirtying"
)]
fn resident_steady_state_draws_and_clears_keep_mirror_epoch_warm() {
    let (rt0_va, rt1_va, prog_va, vb_va) = (
        0x0010_0000u64,
        0x0020_0000u64,
        0x0030_0000u64,
        0x0040_0000u64,
    );
    let rt0_bytes = 32 * 32 * 4;
    let rt1_bytes = 16 * 16 * 8;

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0.25_f32.to_bits()),
            enc_mov32i(1, 0.5_f32.to_bits()),
            enc_mov32i(2, 0.75_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let mut vb = Vec::with_capacity(48);
    for (x, y) in [
        (-1.0_f32, -1.0_f32),
        (3.0_f32, -1.0_f32),
        (-1.0_f32, 3.0_f32),
    ] {
        for f in [x, y, 0.0_f32, 1.0_f32] {
            vb.extend_from_slice(&f.to_le_bytes());
        }
    }

    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(rt0_va, rt0_bytes);
    bus.inner.map_zero(rt1_va, rt1_bytes);
    bus.inner.write_bytes(prog_va, &vs);
    bus.inner.write_bytes(prog_va + 0x400, &fs);
    bus.inner.write_bytes(vb_va, &vb);

    let rt0 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt0_va),
        width: 32 * 4,
        height: 32,
        depth: 1,
        format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(rt0_bytes as u64)).unwrap(),
    };
    let rt1 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt1_va),
        width: 16 * 8,
        height: 16,
        depth: 1,
        format: MaxwellRtFormat::R16G16B16A16Float.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(rt1_bytes as u64)).unwrap(),
    };
    let make_clear = |rt: Maxwell3dRenderTarget, c: [f32; 4]| Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: c,
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let make_draw = |rt: Maxwell3dRenderTarget, w: u16, h: u16| {
        let mut cmd = sample_draw_snapshot(rt);
        cmd.vertex_program.gpu_va = GpuVAddr::new(prog_va);
        cmd.fragment_program.gpu_va = GpuVAddr::new(prog_va + 0x400);
        cmd.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(vb_va),
            limit: GpuVAddr::new(vb_va + 47),
            stride: 16,
            divisor: 0,
            instanced: false,
            range: GpuVAddrRange::new(GpuVAddr::new(vb_va), ByteLen::new(48)).unwrap(),
        }];
        cmd.vertex_attribs = vec![Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        }];
        cmd.viewport.scale = [f32::from(w) * 0.5, f32::from(h) * 0.5, 1.0];
        cmd.viewport.translate = [f32::from(w) * 0.5, f32::from(h) * 0.5, 0.0];
        cmd.viewport.clip.width = w;
        cmd.viewport.clip.height = h;
        cmd.scissor.max_x = w;
        cmd.scissor.max_y = h;
        cmd
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });

    // Cold clears insert RT0 and RT1 and mark both dirty; one subsequent draw warms the cache.
    sink.clear(&make_clear(rt0, [1.0, 0.0, 0.0, 1.0]), &mut bus)
        .unwrap();
    sink.clear(&make_clear(rt1, [0.0, 1.0, 0.0, 1.0]), &mut bus)
        .unwrap();
    let draw_rt0 = make_draw(rt0, 32, 32);
    let draw_rt1 = make_draw(rt1, 16, 16);
    sink.draw(&draw_rt0, &mut bus).unwrap();

    let steady_epoch = sink.image.mirror_epoch.load(Ordering::Acquire);
    assert_eq!(sink.image.cached_mirror_epoch, steady_epoch);

    // Steady-state alternating clears and draws on already-dirty RTs must NOT bump mirror_epoch.
    for _ in 0..8 {
        sink.clear(&make_clear(rt0, [0.2, 0.4, 0.6, 1.0]), &mut bus)
            .unwrap();
        sink.draw(&draw_rt0, &mut bus).unwrap();
        sink.clear(&make_clear(rt1, [0.6, 0.4, 0.2, 1.0]), &mut bus)
            .unwrap();
        sink.draw(&draw_rt1, &mut bus).unwrap();
    }
    assert_eq!(
        sink.image.mirror_epoch.load(Ordering::Acquire),
        steady_epoch,
        "steady-state ops on already-dirty resident RTs must not invalidate cached snapshots"
    );
    assert_eq!(sink.image.cached_mirror_epoch, steady_epoch);
    assert_eq!(sink.resident_batch_flushes(), 0);

    // Landing marks surfaces clean -> mirror_epoch MUST advance.
    assert_eq!(
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap(),
        2
    );
    let epoch_after_land = sink.image.mirror_epoch.load(Ordering::Acquire);
    assert!(epoch_after_land > steady_epoch);

    // Re-clearing a now-clean RT makes it dirty again. The sink updates its own snapshots, so the
    // epoch their users compare (shared + local) MUST advance without waiting for the worker.
    let effective_after_land = sink.image.effective_mirror_epoch();
    sink.clear(&make_clear(rt0, [0.5, 0.5, 0.5, 1.0]), &mut bus)
        .unwrap();
    assert!(sink.image.effective_mirror_epoch() > effective_after_land);
    end_submit_and_sync_worker(&mut sink);
    assert_eq!(sink.land_handle().dirty_surface_count(), 1);

    // Pure snapshot-publish predicate covers error, session recreation, and revision change.
    assert!(!should_publish_resident_snapshot(
        false,
        false,
        Some(5),
        Some(5)
    ));
    assert!(should_publish_resident_snapshot(
        true,
        false,
        Some(5),
        Some(5)
    ));
    assert!(should_publish_resident_snapshot(
        false,
        true,
        Some(5),
        Some(5)
    ));
    assert!(should_publish_resident_snapshot(
        false,
        false,
        Some(5),
        Some(6)
    ));

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
    assert_eq!(report.warning_count, 0, "{:?}", report.messages);
}

/// Draws over a 4x4 target with the depth-test counter on and off, and four reports in between.
/// Before and after them come reports whose value is known at once.
fn push_counted_draws(pb: &mut Vec<u32>, reports_va: u32) {
    let draw = |pb: &mut Vec<u32>, w: u32, h: u32| {
        push_inc(pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_one(pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(pb, maxwell3d_reg::DRAW_END, 0);
    };
    let counter_report = |pb: &mut Vec<u32>, slot: u32, counter: u32| {
        let addr = reports_va.saturating_add(slot << 4);
        let query = 2 | (counter << 23);
        push_inc(
            pb,
            maxwell3d_reg::REPORT_SEMAPHORE_BASE,
            &[0, addr, 0x77, query],
        );
    };
    let report = |pb: &mut Vec<u32>, slot: u32| counter_report(pb, slot, 21);
    let shader_invocations = |pb: &mut Vec<u32>, slot: u32| counter_report(pb, slot, 5);
    shader_invocations(pb, 4);
    push_one(pb, maxwell3d_reg::CLEAR_REPORT_VALUE, 1);
    push_one(pb, maxwell3d_reg::ZPASS_PIXEL_COUNT_ENABLE, 1);
    report(pb, 0);
    draw(pb, 4, 4);
    draw(pb, 2, 1);
    report(pb, 1);
    push_one(pb, maxwell3d_reg::ZPASS_PIXEL_COUNT_ENABLE, 0);
    draw(pb, 4, 4);
    push_one(pb, maxwell3d_reg::ZPASS_PIXEL_COUNT_ENABLE, 1);
    draw(pb, 1, 3);
    report(pb, 2);
    push_one(pb, maxwell3d_reg::CLEAR_REPORT_VALUE, 1);
    draw(pb, 1, 1);
    report(pb, 3);
    // The last report of a place wins, whatever it counts.
    report(pb, 5);
    shader_invocations(pb, 5);
    // A semaphore release, which writes its payload.
    counter_report(pb, 6, 0);
}

const SCENE_COMMANDS_VA: u64 = 0x0020_0000;

/// Maps a scene with one target, its two shaders and a triangle. Returns the commands that set it
/// up and those of [`push_counted_draws`], with the reports at that address.
fn counted_scene(bus: &mut ResidentTestBus, reports_va: u32) -> (Vec<u32>, Vec<u32>) {
    let (rt_va, vb_va, prog_va) = (0x0010_0000u32, 0x0014_0000u32, 0x0018_0000u32);
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let setup = build_user_clip_test_pb([rt_va, vb_va, prog_va], (4, 4), 0, 0, true);
    let mut counted = Vec::new();
    push_counted_draws(&mut counted, reports_va);

    bus.inner.map_zero(u64::from(rt_va), 0x1000);
    bus.inner.map_zero(u64::from(vb_va), 0x1000);
    bus.inner.map_zero(u64::from(prog_va), 0x3000);
    bus.inner.map_zero(SCENE_COMMANDS_VA, 0x2000);
    bus.inner.map_zero(0x0030_0000, 0x1000);
    bus.inner.write_bytes(
        u64::from(vb_va),
        &encode_f32s(&[
            -1.0, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
        ]),
    );
    bus.inner.write_bytes(u64::from(prog_va), &vs);
    bus.inner.write_bytes(u64::from(prog_va + 0x1000), &fs);
    (setup, counted)
}

fn scene_submitter() -> impl FnMut(&mut ResidentTestBus, &mut VkMaxwell3dSink, &[u32]) {
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 32).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    move |bus, sink, pb| {
        bus.inner.write_words(SCENE_COMMANDS_VA, pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(SCENE_COMMANDS_VA, pb.len())],
            bus,
            sink,
        )
        .unwrap();
    }
}

#[test]
fn rtx_depth_test_counter_reports_reach_memory_in_stream_order() {
    const REPORTS: u32 = 0x0030_0F90;
    for mode in [
        GpuResidencyMode::Exact,
        GpuResidencyMode::Verify,
        GpuResidencyMode::Resident,
    ] {
        let mut bus = ResidentTestBus::new(0xE_0000_0000);
        let (setup, counted) = counted_scene(&mut bus, REPORTS);
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: mode,
            ..VkMaxwell3dSinkConfig::default()
        });
        let mut submit = scene_submitter();
        let reports = |bus: &ResidentTestBus| {
            [0u64, 1, 2, 3, 4, 5, 6].map(|slot| {
                let at = u64::from(REPORTS) + slot * 16;
                let word = |off| bus.inner.mem[&(at + off)];
                (
                    u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7].map(word)),
                    u64::from_le_bytes([8, 9, 10, 11, 12, 13, 14, 15].map(word)),
                )
            })
        };
        let want = [0, 18, 21, 1, 0, 0, 0x77].map(|value| (value, 1_000_000));
        submit(&mut bus, &mut sink, &setup);
        submit(&mut bus, &mut sink, &counted);
        if mode == GpuResidencyMode::Resident {
            // Only the zero that came before the page had to wait is there.
            let mut unread = [(0, 0); 7];
            unread[4] = want[4];
            assert_eq!(reports(&bus), unread, "nobody read them yet");
            assert_eq!(sink.land_handle().dirty_ssbo_count(), 1);
            // Whatever else is on the page can be read and watched without waiting for them.
            for slot in 0..7 {
                let mut at = Vec::new();
                let va = GpuVAddr::new(u64::from(REPORTS) + slot * 16);
                bus.resolve_gpu_physical_ranges(va, ByteLen::new(16), &mut at)
                    .unwrap();
                assert_eq!(bus.owes_physical_range(at[0].0, 16), slot != 4, "{slot}");
            }
            let page = bus.phys_offset + 0x0030_0000;
            assert!(!bus.owes_physical_range(page, u64::from(REPORTS & 0xFFF)));
            sink.flush_dirty_ssbos(&mut bus).unwrap();
            assert_eq!(sink.land_handle().dirty_ssbo_count(), 0);
        }
        assert_eq!(reports(&bus), want, "{mode:?}");

        // Someone else reads the page while the draws are still being recorded.
        bus.inner.write_bytes(u64::from(REPORTS), &[0xAA; 112]);
        submit(&mut bus, &mut sink, &counted);
        if mode == GpuResidencyMode::Resident {
            let mut phys = Vec::new();
            bus.resolve_gpu_physical_ranges(
                GpuVAddr::new(u64::from(REPORTS)),
                ByteLen::new(16),
                &mut phys,
            )
            .unwrap();
            let handle = sink.land_handle();
            assert!(handle.overlaps_dirty_ssbo_exact_phys_ranges(&phys));
            let landed = handle
                .readback_overlapping_dirty_ssbos_exact("test", &phys)
                .unwrap();
            assert_eq!(landed.entries.len(), 1);
            landed
                .commit(|entry| {
                    for (offset, bytes) in &entry.spans {
                        bus.inner
                            .write_bytes(entry.entry_base + *offset as u64, bytes);
                    }
                    Ok::<_, std::convert::Infallible>(())
                })
                .unwrap();
        }
        assert_eq!(reports(&bus), want, "{mode:?}, second time");

        // No count waits on the page any more, so a release has nothing to wait for.
        let mut release = Vec::new();
        push_inc(
            &mut release,
            maxwell3d_reg::REPORT_SEMAPHORE_BASE,
            &[0, REPORTS + 0x60, 0x78, 2],
        );
        submit(&mut bus, &mut sink, &release);
        assert_eq!(reports(&bus)[6].0, 0x78, "{mode:?}, release alone");
        assert_eq!(sink.land_handle().dirty_ssbo_count(), 0);
        assert_eq!(sink.rt_verify_mismatches(), 0);
        let report = sink.finish().unwrap();
        assert_eq!(
            (report.error_count, report.warning_count),
            (0, 0),
            "{report:?}"
        );
    }
}

/// Counts reach memory by themselves, so that whoever reads them there has nothing to wait for.
#[test]
fn rtx_finished_reports_reach_memory_before_somebody_asks() {
    reports_reach_memory(false);
}

#[test]
fn rtx_reports_that_somebody_waits_for_are_in_memory_after_that() {
    reports_reach_memory(true);
}

fn reports_reach_memory(somebody_waits: bool) {
    const REPORTS: u32 = 0x0030_0F90;
    let mut bus = ResidentTestBus::new(0xE_0000_0000);
    let (setup, counted) = counted_scene(&mut bus, REPORTS);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let landed = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&landed);
    sink.land_handle().attach_early_ssbo_lander(Arc::new(
        move |_, segments: &[(u64, u64, u64)], runs: &[(usize, Vec<u8>)], number| {
            let mut seen = seen.lock().unwrap();
            seen.push((segments.to_vec(), runs.to_vec(), number));
            Ok(true)
        },
    ));
    let mut submit = scene_submitter();
    submit(&mut bus, &mut sink, &setup);
    submit(&mut bus, &mut sink, &counted);
    sink.flush_pending_async_msgs().unwrap();
    if somebody_waits {
        let page = [(bus.phys_offset + 0x0030_0000, 0x1000)];
        sink.land_handle().wait_for_dirty_ssbos(&page);
        assert_eq!(sink.land_handle().dirty_ssbo_count(), 0);
    }
    let waited = std::time::Instant::now();
    while sink.land_handle().dirty_ssbo_count() > 0 {
        assert!(
            waited.elapsed() < Duration::from_secs(10),
            "nobody brought them"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let landed = std::mem::take(&mut *landed.lock().unwrap());
    let last = bus.producer_ranges.values().map(|(_, last)| *last).max();
    let [(segments, runs, number)] = &landed[..] else {
        panic!("{landed:?}");
    };
    assert_eq!(segments[..], [(0, bus.phys_offset + 0x0030_0000, 0x1000)]);
    assert_eq!(Some(*number), last, "older than what memory knows of");
    for (at, bytes) in runs {
        bus.inner.write_bytes(0x0030_0000 + *at as u64, bytes);
    }
    let count = |slot: u64| {
        let at = u64::from(REPORTS) + slot * 16;
        u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7].map(|byte| bus.inner.mem[&(at + byte)]))
    };
    assert_eq!([0, 1, 2, 3, 4, 5, 6].map(count), [0, 18, 21, 1, 0, 0, 0x77]);
    let report = sink.finish().unwrap();
    assert_eq!(
        (report.error_count, report.warning_count),
        (0, 0),
        "{report:?}"
    );
}

/// The worker may bring a report to memory as soon as it has it. Memory gave those bytes to the page
/// after that, and nobody was left who could give them back.
#[test]
fn a_report_goes_to_the_worker_after_memory_knows_whose_bytes_it_has() {
    const REPORTS: u64 = 0x30_0000;
    let mut bus = ResidentTestBus::new(0xE_0000_0000);
    bus.inner.map_zero(REPORTS, 0x1000);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        residency_mode: GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let counter = ChannelHandle::from_raw_parts(1, 32).unwrap();
    let mut report = |bus: &mut ResidentTestBus, slot: u64| {
        let report = Maxwell3dReportWrite {
            value: Maxwell3dReportValue::ZPass(counter),
            addr: GpuVAddr::new(REPORTS + slot * 16),
            byte_len: 16,
        };
        let before = sink.image.pending_async.count.load(Ordering::Relaxed);
        let done = sink.write_report_in_order(&report, bus);
        let after = sink.image.pending_async.count.load(Ordering::Relaxed);
        (done.is_ok(), after - before)
    };
    assert_eq!(report(&mut bus, 0), (true, 1));
    bus.failing_mark = Some(bus.mark_calls + 1);
    assert_eq!(report(&mut bus, 1), (false, 0));
}
