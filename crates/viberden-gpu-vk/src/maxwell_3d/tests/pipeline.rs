//! Pipeline keys, prefetch and caches.

use std::thread;
use std::time::{Duration, Instant};

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::PolicySet;
use viberden_shader::MaxwellHeader;

use super::super::limits::Maxwell3dDeviceLimits;
use super::super::pipeline::{
    AsyncPipelineCompileMode, PipelineCompileRequest, compute_pipeline_key,
    compute_pipeline_key_with_depth_policy_and_digests, nothing_is_emitted,
    resolve_pipeline_depth_contract, validate_depth_bias_params, validate_rasterizer_extras,
};
use super::super::pipeline_disk_cache::{
    MAX_PIPELINE_CACHE_BYTES, fnv1a_128_fast, load_pipeline_cache_from_disk_with_limit,
    reject_reparse_or_symlink_entry, save_pipeline_cache_to_disk_with_limit,
};
use super::super::target_io::{DEPTH_FALLBACK_D24_VIA_D32_LOG, record_depth_fallback_if_emulated};
use super::super::vertex::{
    Maxwell3dIndexType, Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat,
    Maxwell3dVertexLayout, validate_indexed_vertex_bounds_with_restart,
};
use super::super::viewport::{
    Maxwell3dScissor, Maxwell3dViewport, effective_vk_viewport_for_depth_clamp,
};
use super::super::{Maxwell3dDrawDesc, Maxwell3dSessionConfig, Maxwell3dVkSession};
use super::{
    build_stream, enc_ald, enc_ast, enc_exit, encode_f32s, fs_solid_color,
    fullscreen_triangle_verts, new_async_session, new_session, pixel_at, pos_only_layout,
    test_device_limits, val_ctx, vs_passthrough_pos,
};
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, BlendState, DepthState, ListRestart, MaxwellDepthFormat, RasterizerState,
    StencilState,
};
use crate::{VkBackendError, VkHeadlessConfig, VkHeadlessContext};

#[test]
fn rtx_pipeline_cache_bytes_export_and_round_trip() {
    let mut session1 = new_session(16, 16, PixelFormat::Rgba8Unorm);
    session1.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 0.5, 1.0, 1.0);
    let layout = pos_only_layout();
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0, //
    ]);
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session1.draw_arrays(&desc, 3, 0).unwrap();
    let cache_bytes = session1.export_pipeline_cache_bytes().unwrap();
    assert!(
        !cache_bytes.is_empty(),
        "driver VkPipelineCache export should return non-empty bytes"
    );
    assert_eq!(session1.finish().unwrap().error_count, 0);

    // Seed a brand-new session with the exported driver pipeline cache blob!
    let policies = PolicySet::resolve(&[], None).effective;
    let mut cfg =
        Maxwell3dSessionConfig::from_policy_set(16, 16, PixelFormat::Rgba8Unorm, &policies);
    cfg.initial_pipeline_cache = Some(cache_bytes);
    let mut session2 = Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap();
    session2.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    session2.draw_arrays(&desc, 3, 0).unwrap();
    let rgba = session2.readback_rgba().unwrap();
    let center = pixel_at(&rgba, 16, 8, 8);
    assert_eq!(center[0], 0);
    assert!((127..=128).contains(&center[1]));
    assert_eq!(center[2], 255);
    assert_eq!(center[3], 255);
    assert_eq!(session2.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_async_prefetch_pipeline_hits_cache_and_renders_exact_pixels() {
    let mut session = new_async_session(16, 16);
    assert_eq!(
        session.async_compile_mode(),
        AsyncPipelineCompileMode::Graphics
    );
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 1.0, 1.0);
    let layout = pos_only_layout();
    session
        .prefetch_pipeline(PipelineCompileRequest {
            vs_bytecode: vs.clone(),
            gs_bytecode: None,
            fs_bytecode: fs.clone(),
            target_format: MaxwellRtFormat::A8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout.clone(),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        })
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    while session.async_prefetches_completed() < 1 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        session.async_prefetches_completed() >= 1,
        "background worker must complete prefetched Maxwell pipeline"
    );

    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0, //
    ]);
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc, 3, 0).unwrap();
    assert!(session.pipeline_cache_hits() >= 1);
    assert_eq!(session.pipeline_cache_misses(), 0);

    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 8, 8), [0, 255, 255, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_async_prefetch_deduplicates_inflight_and_never_drops_draw() {
    let mut session = new_async_session(16, 16);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 1.0, 1.0);
    let layout = pos_only_layout();
    let req = PipelineCompileRequest {
        vs_bytecode: vs.clone(),
        gs_bytecode: None,
        fs_bytecode: fs.clone(),
        target_format: MaxwellRtFormat::A8B8G8R8Unorm,
        depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: layout.clone(),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    // Duplicate prefetches + immediate draw on the same key must compile once and never drop.
    session.prefetch_pipeline(req.clone()).unwrap();
    session.prefetch_pipeline(req).unwrap();

    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0, //
    ]);
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc, 3, 0).unwrap();
    assert_eq!(session.pipeline_cache_len(), 1);
    assert!(session.async_prefetches_completed() <= 1);
    assert!(
        session.pipeline_cache_hits() + session.async_waits_on_inflight() >= 1,
        "draw must either hit prefetched pipeline or wait on its in-flight condvar"
    );

    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 8, 8), [255, 0, 255, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_async_clean_drop_and_finish_while_prefetches_in_flight_zero_leaks() {
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();

    // 1. Implicit Drop while 6 distinct prefetches are in flight.
    {
        let session = new_async_session(16, 16);
        for i in 0..6u8 {
            let r = f32::from(i) / 6.0;
            session
                .prefetch_pipeline(PipelineCompileRequest {
                    vs_bytecode: vs.clone(),
                    gs_bytecode: None,
                    fs_bytecode: fs_solid_color(r, 0.25, 0.75, 1.0),
                    target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                    depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                    topology: Maxwell3dTopology::TriangleList,
                    vertex_layout: layout.clone(),
                    depth_state: DepthState::default(),
                    stencil_state: StencilState::default(),
                    blend_state: BlendState::default(),
                    rasterizer_state: RasterizerState::default(),
                })
                .unwrap();
        }
    }

    // 2. Explicit finish() while 6 distinct prefetches are in flight -> 0 validation errors/leaks.
    let session = new_async_session(16, 16);
    for i in 0..6u8 {
        let g = f32::from(i) / 6.0;
        session
            .prefetch_pipeline(PipelineCompileRequest {
                vs_bytecode: vs.clone(),
                gs_bytecode: None,
                fs_bytecode: fs_solid_color(0.5, g, 0.25, 1.0),
                target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: layout.clone(),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            })
            .unwrap();
    }
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
}

#[test]
fn rtx_d_w8b_3_bounded_prefetch_queue_drops_cleanly_without_poison() {
    let policies = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
    let mut cfg =
        Maxwell3dSessionConfig::from_policy_set(16, 16, PixelFormat::Rgba8Unorm, &policies);
    cfg.max_prefetch_queue_depth = 0;
    let mut session = Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap();
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let layout = pos_only_layout();
    assert_eq!(session.prefetch_queue_full_drops(), 0);
    session
        .prefetch_pipeline(PipelineCompileRequest {
            vs_bytecode: vs.clone(),
            gs_bytecode: None,
            fs_bytecode: fs.clone(),
            target_format: MaxwellRtFormat::A8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout.clone(),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        })
        .unwrap();
    assert_eq!(session.prefetch_queue_full_drops(), 1);
    session
        .prefetch_pipeline(PipelineCompileRequest {
            vs_bytecode: vs.clone(),
            gs_bytecode: None,
            fs_bytecode: fs.clone(),
            target_format: MaxwellRtFormat::A8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout.clone(),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        })
        .unwrap();
    assert_eq!(session.prefetch_queue_full_drops(), 2);
    assert_eq!(session.pipeline_cache_len(), 0);

    // Dropping the prefetch did not poison the cache: subsequent draw compiles and renders cleanly.
    let verts = fullscreen_triangle_verts();
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc, 3, 0).unwrap();
    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 8, 8), [0, 255, 0, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn what_a_guest_left_in_the_depth_tests_is_nothing_without_a_depth_image() {
    let mut limits = test_device_limits();
    limits.depth_bounds = false;
    let key = |depth_format, depth_state, stencil_state| {
        compute_pipeline_key_with_depth_policy_and_digests(
            &vs_passthrough_pos(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            &fs_solid_color(1.0, 0.0, 0.0, 1.0),
            None,
            &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
            depth_format,
            Maxwell3dTopology::TriangleList,
            &pos_only_layout(),
            depth_state,
            stencil_state,
            &[BlendState::default()],
            &RasterizerState::default(),
            &limits,
            &viberden_shader::TranslateConfig::default(),
            viberden_policy::DepthD24EarlyZMode::default(),
            crate::Maxwell3dSampleCount::S1,
            None,
        )
    };
    let tested = DepthState {
        test_enable: true,
        write_enable: true,
        ..DepthState::default()
    };
    let bounded = DepthState {
        bounds_test_enable: true,
        ..tested
    };
    let stencil = StencilState {
        enable: true,
        ..StencilState::default()
    };
    let depth = Some(MaxwellDepthFormat::D32SfloatS8Uint);
    let plain = (DepthState::default(), StencilState::default());
    assert_ne!(key(depth, tested, plain.1), key(depth, plain.0, plain.1));
    assert_ne!(key(depth, plain.0, stencil), key(depth, plain.0, plain.1));
    assert!(key(depth, bounded, plain.1).is_err());
    let without = key(None, plain.0, plain.1);
    assert!(without.is_ok());
    assert_eq!(key(None, tested, plain.1), without);
    assert_eq!(key(None, plain.0, stencil), without);
    assert_eq!(key(None, bounded, stencil), without);
}

#[test]
fn d1_d2_pipeline_key_normalizes_color_mask_and_device_limits_cap_textures() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let limits = test_device_limits();
    let cfg = viberden_shader::TranslateConfig::default();

    let key_rgba = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState {
            color_write_mask: 0x0F,
            ..BlendState::default()
        }],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    let key_all_bits = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState {
            color_write_mask: 0xFF,
            ..BlendState::default()
        }],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    let key_rgb_only = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState {
            color_write_mask: 0x07,
            ..BlendState::default()
        }],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    assert_eq!(key_rgba, key_all_bits);
    assert_eq!(key_all_bits.blend_states[0].color_write_mask, 0x0F);
    assert_ne!(key_rgba, key_rgb_only);

    let mut lim_a = test_device_limits();
    lim_a.max_per_stage_descriptor_samplers = 4;
    lim_a.max_per_stage_descriptor_sampled_images = 12;
    assert_eq!(lim_a.max_per_stage_combined_image_samplers(), 4);

    let mut lim_b = test_device_limits();
    lim_b.max_per_stage_descriptor_samplers = 12;
    lim_b.max_per_stage_descriptor_sampled_images = 6;
    assert_eq!(lim_b.max_per_stage_combined_image_samplers(), 6);
}

#[test]
fn compute_pipeline_key_rejects_dst_alpha_on_ignored_alpha_rt() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let limits = test_device_limits();
    let cfg = viberden_shader::TranslateConfig::default();
    for bad_blend in [
        BlendState {
            enable: true,
            src_color: BlendFactor::DstAlpha,
            ..BlendState::default()
        },
        BlendState {
            enable: true,
            src_color: BlendFactor::SrcAlphaSaturate,
            ..BlendState::default()
        },
        BlendState {
            enable: true,
            src_alpha: BlendFactor::DstColor,
            ..BlendState::default()
        },
        BlendState {
            enable: true,
            dst_alpha: BlendFactor::OneMinusDstColor,
            ..BlendState::default()
        },
    ] {
        assert_eq!(
            compute_pipeline_key(
                &vs,
                &fs,
                &[Some(MaxwellRtFormat::X8B8G8R8Unorm)],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[bad_blend],
                &RasterizerState::default(),
                &limits,
                &cfg,
            ),
            Err(VkBackendError::UnsupportedPacket(
                "blend_dst_alpha_on_ignored_alpha_rt"
            ))
        );
    }
    // Color-equation DstColor/OneMinusDstColor reads RGB (not X alpha) and is allowed.
    assert!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[Some(MaxwellRtFormat::X8B8G8R8Unorm)],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState {
                enable: true,
                src_color: BlendFactor::DstColor,
                dst_color: BlendFactor::OneMinusDstColor,
                ..BlendState::default()
            }],
            &RasterizerState::default(),
            &limits,
            &cfg,
        )
        .is_ok()
    );
}

#[test]
fn rtx_w14_bounded_pipeline_pool_eviction_and_recompile() {
    let policies = PolicySet::resolve(&[], None).effective;
    let ctx_zero = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let mut bad_cfg =
        Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
    bad_cfg.max_compiled_pipelines = 0;
    assert!(matches!(
        Maxwell3dVkSession::new(ctx_zero, &bad_cfg),
        Err(VkBackendError::RecorderStateViolation(
            "zero_max_compiled_pipelines"
        ))
    ));

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let mut cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
    cfg.max_compiled_pipelines = 2;
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs_red = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let fs_green = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let fs_blue = fs_solid_color(0.0, 0.0, 1.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let vbs = [(0, verts.as_slice())];
    let base_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_red,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &vbs,
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let desc_green = Maxwell3dDrawDesc {
        fs_bytecode: &fs_green,
        ..base_desc
    };
    let desc_blue = Maxwell3dDrawDesc {
        fs_bytecode: &fs_blue,
        ..base_desc
    };

    // 1) Compile red & green (cap = 2 -> no eviction yet).
    session.draw_arrays(&base_desc, 3, 0).unwrap();
    assert_eq!(session.pool.ready_pipeline_count(), 1);
    assert_eq!(session.pipelines_evicted(), 0);
    session.draw_arrays(&desc_green, 3, 0).unwrap();
    assert_eq!(session.pool.ready_pipeline_count(), 2);
    assert_eq!(session.pipelines_evicted(), 0);

    // 2) Touch red (LRU hit -> green is now oldest).
    session.draw_arrays(&base_desc, 3, 0).unwrap();
    assert_eq!(session.pipeline_cache_hits(), 1);
    assert_eq!(session.pipelines_evicted(), 0);

    // 3) Compile blue -> evicts green, retains red + blue.
    session.draw_arrays(&desc_blue, 3, 0).unwrap();
    assert_eq!(session.pool.ready_pipeline_count(), 2);
    assert_eq!(session.pipelines_evicted(), 1);

    // 4) Red is still cached (hit); green must recompile and evict blue.
    session.draw_arrays(&base_desc, 3, 0).unwrap();
    assert_eq!(session.pipeline_cache_hits(), 2);
    assert_eq!(session.pipelines_evicted(), 1);

    session.draw_arrays(&desc_green, 3, 0).unwrap();
    assert_eq!(session.pool.ready_pipeline_count(), 2);
    assert_eq!(session.pipelines_evicted(), 2);
    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 4, 2, 2), [0, 255, 0, 255]);

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn independent_blend_gating_enforces_identical_mrt_blends_when_disabled() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let cfg = viberden_shader::TranslateConfig::default();
    let mut limits_no_indep = test_device_limits();
    limits_no_indep.independent_blend = false;
    let limits_indep = test_device_limits();

    let fmts = [
        Some(MaxwellRtFormat::A8B8G8R8Unorm),
        Some(MaxwellRtFormat::A8B8G8R8Unorm),
    ];
    // 1) independent_blend = false ACCEPTS identical normalized blends, including disabled blends
    //    whose disabled-only fields differ (canonicalized identically).
    let disabled_a = BlendState {
        enable: false,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::OneMinusSrcAlpha,
        color_op: BlendOp::Subtract,
        src_alpha: BlendFactor::DstAlpha,
        dst_alpha: BlendFactor::Zero,
        alpha_op: BlendOp::Max,
        color_write_mask: 0xFF, // upper bits masked to 0x0F
    };
    let disabled_b = BlendState {
        enable: false,
        src_color: BlendFactor::One,
        dst_color: BlendFactor::Zero,
        color_op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::Zero,
        alpha_op: BlendOp::Add,
        color_write_mask: 0x0F,
    };
    assert!(
        compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[disabled_a, disabled_b],
            &RasterizerState::default(),
            &limits_no_indep,
            &cfg,
        )
        .is_ok()
    );
    let alpha_a = BlendState::alpha_blend();
    let alpha_a_upper_bits = BlendState {
        color_write_mask: 0xFF,
        ..alpha_a
    };
    assert!(
        compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[alpha_a, alpha_a_upper_bits],
            &RasterizerState::default(),
            &limits_no_indep,
            &cfg,
        )
        .is_ok()
    );

    // 2) independent_blend = false REJECTS distinct color_write_mask or distinct enabled blend ops/factors.
    let mask_b = BlendState {
        color_write_mask: 0x07,
        ..BlendState::default()
    };
    let alpha_diff_op = BlendState {
        color_op: BlendOp::Subtract,
        ..BlendState::alpha_blend()
    };
    for pair in [[BlendState::default(), mask_b], [alpha_a, alpha_diff_op]] {
        assert_eq!(
            compute_pipeline_key(
                &vs,
                &fs,
                &fmts,
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &pair,
                &RasterizerState::default(),
                &limits_no_indep,
                &cfg,
            ),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_independent_blend_unsupported"
            ))
        );
        // 3) independent_blend = true ACCEPTS both identical and distinct per-RT blend states.
        assert!(
            compute_pipeline_key(
                &vs,
                &fs,
                &fmts,
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &pair,
                &RasterizerState::default(),
                &limits_indep,
                &cfg,
            )
            .is_ok()
        );
    }
}

#[test]
fn rtx_w15_b2_no_independent_blend_canonicalizes_disabled_and_rejects_distinct() {
    let ctx = VkHeadlessContext::new_with_independent_blend(
        &VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        },
        false,
    )
    .unwrap();
    assert!(!ctx.independent_blend_enabled());
    let cfg = Maxwell3dSessionConfig::from_policy_set(
        4,
        4,
        PixelFormat::Rgba8Unorm,
        &PolicySet::resolve(&[], None).effective,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    assert!(!session.device_limits.independent_blend);
    session
        .reconfigure_targets(
            4,
            4,
            &[
                MaxwellRtFormat::A8B8G8R8Unorm,
                MaxwellRtFormat::A8B8G8R8Unorm,
            ],
            None,
        )
        .unwrap();
    session.upload_color_target_raw_at(0, &[0u8; 64]).unwrap();
    session.upload_color_target_raw_at(1, &[0u8; 64]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let disabled_other = BlendState {
        enable: false,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::OneMinusSrcAlpha,
        color_op: BlendOp::Subtract,
        ..BlendState::default()
    };
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    // Canonicalized disabled blend states pass Vulkan validation (VUID-00605) even without independentBlend.
    session
        .draw_arrays_instanced_mrt(&desc, &[disabled_other], 3, 1, 0, 0)
        .unwrap();
    // Distinct color_write_mask fails closed before Vulkan pipeline creation.
    let distinct_mask = BlendState {
        color_write_mask: 0x07,
        ..BlendState::default()
    };
    assert_eq!(
        session.draw_arrays_instanced_mrt(&desc, &[distinct_mask], 3, 1, 0, 0),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_independent_blend_unsupported"
        ))
    );
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn resolve_pipeline_depth_contract_covers_emulation_and_discard() {
    let limits_native = test_device_limits();
    let limits_emulated = Maxwell3dDeviceLimits {
        d24_unorm_s8_supported: false,
        d32_sfloat_s8_supported: true,
        ..limits_native
    };
    let limits_none = Maxwell3dDeviceLimits {
        d24_unorm_s8_supported: false,
        d32_sfloat_s8_supported: false,
        ..limits_native
    };

    let ds_off = DepthState::default();
    let ds_test = DepthState {
        test_enable: true,
        ..ds_off
    };
    let ds_write = DepthState {
        write_enable: true,
        ..ds_off
    };
    let rs_default = RasterizerState::default();
    let rs_discard = RasterizerState {
        rasterizer_discard_enable: true,
        ..rs_default
    };
    let rs_early_z = RasterizerState {
        mandated_early_z: true,
        ..rs_default
    };

    let preserved = viberden_policy::DepthD24EarlyZMode::EarlyZPreserved;
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D32SfloatS8Uint),
            &limits_native,
            ds_test,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, false, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_native,
            ds_test,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D24_UNORM_S8_UINT, false, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_emulated,
            ds_off,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_emulated,
            ds_test,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, true))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_emulated,
            ds_write,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, true))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_emulated,
            ds_test,
            &rs_discard,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_emulated,
            ds_test,
            &rs_early_z,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_emulated,
            ds_write,
            &rs_early_z,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_none,
            ds_test,
            &rs_default,
            preserved,
        ),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_d24_format_unsupported"
        ))
    );
}

#[test]
fn resolve_pipeline_depth_contract_honors_depth_d24_early_z_policy() {
    use viberden_policy::DepthD24EarlyZMode;

    let limits_native = test_device_limits();
    let limits_emulated = Maxwell3dDeviceLimits {
        d24_unorm_s8_supported: false,
        d32_sfloat_s8_supported: true,
        ..limits_native
    };
    let ds_off = DepthState::default();
    let ds_test = DepthState {
        test_enable: true,
        ..ds_off
    };
    let ds_write = DepthState {
        write_enable: true,
        ..ds_off
    };
    let rs_default = RasterizerState::default();
    let rs_discard = RasterizerState {
        rasterizer_discard_enable: true,
        mandated_early_z: true,
        ..rs_default
    };
    let rs_early_z = RasterizerState {
        mandated_early_z: true,
        ..rs_default
    };
    let fail_conflict = DepthD24EarlyZMode::FailOnConflict;

    // Native D24, depth off, rasterizer discard, or non-early-Z never conflict.
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_native,
            ds_test,
            &rs_early_z,
            fail_conflict,
        ),
        Ok((vk::Format::D24_UNORM_S8_UINT, false, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_emulated,
            ds_off,
            &rs_early_z,
            fail_conflict,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_emulated,
            ds_test,
            &rs_default,
            fail_conflict,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, true))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            Some(MaxwellDepthFormat::D24UnormS8Uint),
            &limits_emulated,
            ds_test,
            &rs_discard,
            fail_conflict,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    // Active emulated D24 + mandated_early_z fails closed under FailOnConflict.
    for ds in [ds_test, ds_write] {
        assert_eq!(
            resolve_pipeline_depth_contract(
                Some(MaxwellDepthFormat::D24UnormS8Uint),
                &limits_emulated,
                ds,
                &rs_early_z,
                fail_conflict,
            ),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_mandated_early_z_conflict_on_emulated_d24"
            ))
        );
    }

    // Policy coherence: PolicySet::format_effective_log() matches Maxwell3dSessionConfig.
    let p_def = PolicySet::resolve(&[], None).effective;
    let cfg_def = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &p_def);
    assert_eq!(
        cfg_def.depth_d24_early_z,
        DepthD24EarlyZMode::EarlyZPreserved
    );
    assert!(
        p_def
            .format_effective_log()
            .contains("depth_d24_early_z=early_z_preserved")
    );
    let p_fail = PolicySet::resolve(&[], Some("depth_d24_early_z=fail_on_conflict")).effective;
    let cfg_fail = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &p_fail);
    assert_eq!(
        cfg_fail.depth_d24_early_z,
        DepthD24EarlyZMode::FailOnConflict
    );
    assert!(
        p_fail
            .format_effective_log()
            .contains("depth_d24_early_z=fail_on_conflict")
    );
}

#[test]
fn compute_pipeline_key_distinguishes_emulated_d24_and_fallback_log_dedups() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let tcfg = viberden_shader::TranslateConfig::default();

    let limits_native = test_device_limits();
    let limits_emulated = Maxwell3dDeviceLimits {
        d24_unorm_s8_supported: false,
        d32_sfloat_s8_supported: true,
        ..limits_native
    };
    let ds_off = DepthState::default();
    let ds_test = DepthState {
        test_enable: true,
        ..ds_off
    };
    let rs_default = RasterizerState::default();
    let rs_discard = RasterizerState {
        rasterizer_discard_enable: true,
        ..rs_default
    };

    // Stencil-only (test_enable=false, write_enable=false) STILL separates D32, D24-native,
    // and D24-emulated via `depth_emulated_via_d32`.
    let key_for = |fmt: MaxwellDepthFormat,
                   lim: &Maxwell3dDeviceLimits,
                   ds: DepthState,
                   rs: RasterizerState| {
        compute_pipeline_key(
            &vs,
            &fs,
            &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
            fmt,
            Maxwell3dTopology::TriangleList,
            &layout,
            ds,
            StencilState::default(),
            &[BlendState::default()],
            &rs,
            lim,
            &tcfg,
        )
        .unwrap()
    };
    let k32 = key_for(
        MaxwellDepthFormat::D32SfloatS8Uint,
        &limits_native,
        ds_off,
        rs_default,
    );
    let k24_native = key_for(
        MaxwellDepthFormat::D24UnormS8Uint,
        &limits_native,
        ds_off,
        rs_default,
    );
    let k24_emulated = key_for(
        MaxwellDepthFormat::D24UnormS8Uint,
        &limits_emulated,
        ds_off,
        rs_default,
    );
    assert!(!k32.depth_emulated_via_d32);
    assert!(!k24_native.depth_emulated_via_d32);
    assert!(k24_emulated.depth_emulated_via_d32);
    assert_ne!(k32, k24_native);
    assert_ne!(k32, k24_emulated);
    assert_ne!(k24_native, k24_emulated);
    // Stencil-only emulated does not quantize FragDepth, whereas active depth test/write does;
    // rasterizer discard suppresses quantization again.
    let k24_emul_depth = key_for(
        MaxwellDepthFormat::D24UnormS8Uint,
        &limits_emulated,
        ds_test,
        rs_default,
    );
    let k24_emul_discard = key_for(
        MaxwellDepthFormat::D24UnormS8Uint,
        &limits_emulated,
        ds_test,
        rs_discard,
    );
    assert_eq!(k24_emulated.fs_cache_key, k24_native.fs_cache_key);
    assert_ne!(k24_emul_depth.fs_cache_key, k24_native.fs_cache_key);
    assert_eq!(k24_emul_discard.fs_cache_key, k24_native.fs_cache_key);

    // Fallback log helper counts every emulated target creation while deduplicating log entries.
    let mut count = 0u64;
    let mut logs = Vec::new();
    record_depth_fallback_if_emulated(false, &mut count, &mut logs);
    assert_eq!(count, 0);
    assert_eq!(logs, Vec::<String>::new());
    record_depth_fallback_if_emulated(true, &mut count, &mut logs);
    record_depth_fallback_if_emulated(true, &mut count, &mut logs);
    assert_eq!(count, 2);
    assert_eq!(logs, vec![String::from(DEPTH_FALLBACK_D24_VIA_D32_LOG)]);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "every state with and without its feature"
)]
fn w19_rasterizer_extras_and_depth_bias_validators_gate_features() {
    use crate::maxwell_3d_state::{
        DepthBiasMode, DepthBiasParams, LogicOp, PolygonMode, PrimitiveRestartMode,
    };
    use viberden_policy::DepthD24EarlyZMode::{EarlyZPreserved, FailOnConflict};
    let mut limits = test_device_limits();
    let line_rs = RasterizerState {
        polygon_mode: PolygonMode::Line,
        ..RasterizerState::default()
    };
    assert!(validate_rasterizer_extras(Maxwell3dTopology::TriangleList, &line_rs, &limits).is_ok());
    let logic_rs = RasterizerState {
        logic_op: Some(LogicOp::Xor),
        ..RasterizerState::default()
    };
    assert!(
        validate_rasterizer_extras(Maxwell3dTopology::TriangleList, &logic_rs, &limits).is_ok()
    );
    let restart_rs = RasterizerState {
        primitive_restart_mode: PrimitiveRestartMode::Enabled,
        ..RasterizerState::default()
    };
    assert!(
        validate_rasterizer_extras(Maxwell3dTopology::TriangleStrip, &restart_rs, &limits).is_ok()
    );
    // A list restarts only where the device says so, patches apart from the rest.
    for (list_restart, topology, restarts) in [
        ((false, false), Maxwell3dTopology::TriangleList, false),
        ((false, false), Maxwell3dTopology::Patches, false),
        ((true, false), Maxwell3dTopology::TriangleList, true),
        ((true, false), Maxwell3dTopology::PointList, true),
        ((true, false), Maxwell3dTopology::Patches, false),
        ((true, true), Maxwell3dTopology::Patches, true),
    ] {
        limits.list_restart = ListRestart {
            lists: list_restart.0,
            patches: list_restart.1,
        };
        assert_eq!(
            validate_rasterizer_extras(topology, &restart_rs, &limits),
            if restarts {
                Ok(())
            } else {
                Err(VkBackendError::UnsupportedDeviceFeature(
                    "maxwell3d_list_restart_unsupported",
                ))
            },
            "{topology:?}"
        );
    }
    limits.extra_features = 0;
    assert_eq!(
        validate_rasterizer_extras(Maxwell3dTopology::TriangleList, &line_rs, &limits),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_fill_mode_non_solid_unsupported"
        ))
    );
    // Non-polygon topologies canonicalize polygon_mode to Fill, so they never require fillModeNonSolid.
    for non_poly in [
        Maxwell3dTopology::PointList,
        Maxwell3dTopology::LineList,
        Maxwell3dTopology::LineStrip,
    ] {
        assert!(
            validate_rasterizer_extras(non_poly, &line_rs, &limits).is_ok(),
            "non-polygon topology {non_poly:?} must ignore PolygonMode::Line"
        );
    }
    assert_eq!(
        validate_rasterizer_extras(Maxwell3dTopology::TriangleList, &logic_rs, &limits),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_logic_op_unsupported"
        ))
    );
    let bias = DepthBiasParams {
        constant_factor_bits: 2.0_f32.to_bits(),
        clamp_bits: 0.1_f32.to_bits(),
        slope_factor_bits: 1.0_f32.to_bits(),
    };
    assert_eq!(
        validate_depth_bias_params(DepthBiasMode::Enabled, bias, &limits),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_bias_clamp_unsupported"
        ))
    );
    for nan_bias in [
        DepthBiasParams {
            constant_factor_bits: f32::NAN.to_bits(),
            clamp_bits: 0,
            slope_factor_bits: 0,
        },
        DepthBiasParams {
            constant_factor_bits: 0,
            clamp_bits: f32::NAN.to_bits(),
            slope_factor_bits: 0,
        },
        DepthBiasParams {
            constant_factor_bits: 0,
            clamp_bits: 0,
            slope_factor_bits: f32::NAN.to_bits(),
        },
    ] {
        assert_eq!(
            validate_depth_bias_params(DepthBiasMode::Enabled, nan_bias, &limits),
            Err(VkBackendError::RecorderStateViolation("invalid_depth_bias"))
        );
    }
    limits.extra_features = Maxwell3dDeviceLimits::FEAT_ALL_EXTRA;
    assert_eq!(
        validate_depth_bias_params(DepthBiasMode::Enabled, bias, &limits),
        Ok((2.0, 0.1, 1.0))
    );
    assert_eq!(
        validate_depth_bias_params(DepthBiasMode::Disabled, bias, &limits),
        Ok((0.0, 0.0, 0.0))
    );
    // D-Δ14-1 [D3]: depth bias on emulated D24 follows the DepthD24EarlyZ policy, and is always
    // allowed on native D24 and D32.
    let bias_rs = RasterizerState {
        depth_bias_mode: DepthBiasMode::Enabled,
        ..RasterizerState::default()
    };
    let mut emu_limits = test_device_limits();
    emu_limits.d24_unorm_s8_supported = false;
    emu_limits.depth_bias_force_unorm = false;
    let chk_bias = |fmt, lim, d24_mode| {
        resolve_pipeline_depth_contract(Some(fmt), lim, DepthState::default(), &bias_rs, d24_mode)
    };
    assert_eq!(
        chk_bias(
            MaxwellDepthFormat::D24UnormS8Uint,
            &emu_limits,
            FailOnConflict
        ),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_bias_unsupported_on_emulated_d24"
        ))
    );
    let native = test_device_limits();
    for (fmt, lim, mode) in [
        (
            MaxwellDepthFormat::D24UnormS8Uint,
            &emu_limits,
            EarlyZPreserved,
        ),
        (
            MaxwellDepthFormat::D32SfloatS8Uint,
            &emu_limits,
            FailOnConflict,
        ),
        (MaxwellDepthFormat::D24UnormS8Uint, &native, FailOnConflict),
    ] {
        assert!(chk_bias(fmt, lim, mode).is_ok(), "{fmt:?} {mode:?}");
    }

    // Live Maxwell3dDeviceLimits::from_context enables all 3 extra features on RTX.
    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let live_limits = Maxwell3dDeviceLimits::from_context(&ctx).unwrap();
    assert!(live_limits.fill_mode_non_solid());
    assert!(live_limits.depth_bias_clamp());
    assert!(live_limits.logic_op());
    assert_eq!(ctx.finish().unwrap().error_count, 0);
}

#[test]
fn w19_restart_bounds_and_swizzle_pipeline_key() {
    use crate::maxwell_3d_state::PrimitiveRestartMode;
    let limits = test_device_limits();
    // validate_indexed_vertex_bounds_with_restart handles U16 (0xFFFF) and U32 (u32::MAX) sentinels.
    let layout = Maxwell3dVertexLayout::single_stream(
        16,
        vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Float4,
            offset: 0,
        }],
    );
    let vb = vec![0u8; 48]; // 3 vertices
    let u16_idx: Vec<u8> = [0u16, 1, 2, u16::MAX]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        validate_indexed_vertex_bounds_with_restart(
            &layout,
            &[(0, &vb)],
            &u16_idx,
            Maxwell3dIndexType::U16,
            0,
            4,
            0,
            0,
            1,
            PrimitiveRestartMode::Enabled,
        ),
        Ok(true)
    );
    assert_eq!(
        validate_indexed_vertex_bounds_with_restart(
            &layout,
            &[(0, &vb)],
            &u16_idx,
            Maxwell3dIndexType::U16,
            0,
            4,
            0,
            0,
            1,
            PrimitiveRestartMode::Disabled,
        ),
        Ok(false)
    );
    let u32_idx: Vec<u8> = [0u32, 1, 2, u32::MAX]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        validate_indexed_vertex_bounds_with_restart(
            &layout,
            &[(0, &vb)],
            &u32_idx,
            Maxwell3dIndexType::U32,
            0,
            4,
            0,
            0,
            1,
            PrimitiveRestartMode::Enabled,
        ),
        Ok(true)
    );
    assert_eq!(
        validate_indexed_vertex_bounds_with_restart(
            &layout,
            &[(0, &vb)],
            &u32_idx,
            Maxwell3dIndexType::U32,
            0,
            4,
            0,
            0,
            1,
            PrimitiveRestartMode::Disabled,
        ),
        Ok(false)
    );

    // compute_pipeline_key distinguishes viewport_swizzle and convert_depth_mode_minus_one_to_one.
    let vs = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_exit()],
    );
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    let tcfg = viberden_shader::TranslateConfig::default();
    let k_base = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &tcfg,
    )
    .unwrap();
    let k_swiz = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            viewport_swizzle: viberden_shader::ViewportSwizzle::from_maxwell_raw(0x6430),
            ..RasterizerState::default()
        },
        &limits,
        &tcfg,
    )
    .unwrap();
    let k_depth = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            convert_depth_mode_minus_one_to_one: true,
            ..RasterizerState::default()
        },
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_ne!(k_base.vs_cache_key, k_swiz.vs_cache_key);
    assert_ne!(k_base.vs_cache_key, k_depth.vs_cache_key);
    assert_ne!(k_swiz.vs_cache_key, k_depth.vs_cache_key);
}

#[test]
fn w19_non_polygon_topology_canonicalizes_polygon_mode_in_pipeline_key() {
    let vs = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_exit()],
    );
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    let layout = Maxwell3dVertexLayout::default();
    let limits = test_device_limits();
    let tcfg = viberden_shader::TranslateConfig::default();
    // Non-polygon topologies canonicalize polygon_mode to Fill in Maxwell3dPipelineKey.
    let k_pt_fill = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::PointList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &tcfg,
    )
    .unwrap();
    let k_pt_line = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::PointList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            polygon_mode: crate::maxwell_3d_state::PolygonMode::Line,
            ..RasterizerState::default()
        },
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_eq!(k_pt_fill, k_pt_line);
}

#[test]
fn w20a_depth_clamp_feature_gate_lower_left_key_and_depth_bounds_normalization() {
    let vs = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_exit()],
    );
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    let layout = Maxwell3dVertexLayout::default();
    let limits = test_device_limits();
    let mut limits_no_clamp = limits;
    limits_no_clamp.extra_features &= !Maxwell3dDeviceLimits::FEAT_DEPTH_CLAMP;
    assert!(limits.depth_clamp());
    assert!(!limits_no_clamp.depth_clamp());
    let tcfg = viberden_shader::TranslateConfig::default();

    // 1) depth_clamp_enable fails closed when device lacks features.depthClamp.
    let rs_clamp = RasterizerState {
        depth_clamp_enable: true,
        ..RasterizerState::default()
    };
    assert_eq!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            &rs_clamp,
            &limits_no_clamp,
            &tcfg,
        ),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_clamp_unsupported"
        ))
    );

    let k_base = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &tcfg,
    )
    .unwrap();
    let k_clamp = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &rs_clamp,
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_ne!(k_base, k_clamp);

    // 2) lower_left_frag_coord_height_bits enters fs_cache_key.
    let k_ll = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            lower_left_frag_coord_height_bits: Some(480.0_f32.to_bits()),
            ..RasterizerState::default()
        },
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_ne!(k_base.fs_cache_key, k_ll.fs_cache_key);

    // 3) D-W18-3: DepthState with !bounds_test_enable normalizes min/max bounds bits in key.
    let ds_stale = DepthState {
        bounds_test_enable: false,
        min_depth_bounds_bits: f32::NAN.to_bits(),
        max_depth_bounds_bits: 0.75_f32.to_bits(),
        ..DepthState::default()
    };
    let k_stale = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        ds_stale,
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_eq!(k_base, k_stale);

    // 4) [B1] D-Δ14-1 emulated D24 + depthClampEnable quantizes vk_vp.min_depth/max_depth.
    let raw_vp = vk::Viewport {
        x: 1.0,
        y: 2.0,
        width: 4.0,
        height: 8.0,
        min_depth: 0.3125_f32, // 0x3EA0_0000 -> quantizes to 0x3EA0_0001
        max_depth: 0.4375_f32, // 0x3EE0_0000 -> quantizes to 0x3EE0_0001
    };
    let q_vp = effective_vk_viewport_for_depth_clamp(raw_vp, true, true);
    assert_eq!(q_vp.x, 1.0);
    assert_eq!(q_vp.y, 2.0);
    assert_eq!(q_vp.width, 4.0);
    assert_eq!(q_vp.height, 8.0);
    assert_eq!(q_vp.min_depth.to_bits(), 0x3EA0_0001);
    assert_eq!(q_vp.max_depth.to_bits(), 0x3EE0_0001);
    for (emu, clamp) in [(false, true), (true, false), (false, false)] {
        let unq = effective_vk_viewport_for_depth_clamp(raw_vp, emu, clamp);
        assert_eq!(unq.min_depth.to_bits(), 0.3125_f32.to_bits());
        assert_eq!(unq.max_depth.to_bits(), 0.4375_f32.to_bits());
    }
}

#[test]
fn w22c_b7_pipeline_key_unnormalized_masks() {
    // [B7] compute_pipeline_key must distinguish vs_unnormalized_tex_mask and fs_unnormalized_tex_mask.
    let layout = pos_only_layout();
    let vs = vs_passthrough_pos();
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    let tcfg = viberden_shader::TranslateConfig::default();
    let key_lim = test_device_limits();
    let base_key = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::default(),
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &key_lim,
        &tcfg,
    )
    .unwrap();
    let vs_unnorm_key = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::default(),
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            vs_unnormalized_tex_mask: 1,
            ..RasterizerState::default()
        },
        &key_lim,
        &tcfg,
    )
    .unwrap();
    let fs_unnorm_key = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::default(),
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            fs_unnormalized_tex_mask: 1,
            ..RasterizerState::default()
        },
        &key_lim,
        &tcfg,
    )
    .unwrap();
    assert_ne!(base_key, vs_unnorm_key);
    assert_ne!(base_key, fs_unnorm_key);
    assert_ne!(vs_unnorm_key, fs_unnorm_key);
    assert_ne!(base_key.vs_cache_key, vs_unnorm_key.vs_cache_key);
    assert_eq!(base_key.fs_cache_key, vs_unnorm_key.fs_cache_key);
    assert_ne!(base_key.fs_cache_key, fs_unnorm_key.fs_cache_key);
    assert_eq!(base_key.vs_cache_key, fs_unnorm_key.vs_cache_key);
}

#[test]
fn w25_delta1_pipeline_key_vs_cache_key_tracks_user_clip_enable() {
    let mut lim = test_device_limits();
    lim.shader_clip_distance = true;
    let tcfg = viberden_shader::TranslateConfig {
        device_caps: lim.to_shader_device_caps(),
        ..viberden_shader::TranslateConfig::default()
    };
    let vs = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let make_key = |mask: u8| {
        compute_pipeline_key(
            &vs,
            &fs,
            &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            &RasterizerState {
                user_clip_enable: mask,
                ..RasterizerState::default()
            },
            &lim,
            &tcfg,
        )
        .unwrap()
    };
    let k0 = make_key(0x00);
    let k1 = make_key(0x01);
    let k5 = make_key(0x05);
    assert_ne!(k0.vs_cache_key, k1.vs_cache_key);
    assert_ne!(k1.vs_cache_key, k5.vs_cache_key);
}

#[test]
fn w26a1_pipeline_cache_disk_roundtrip_and_corruption_fail_closed() {
    use super::super::pipeline_disk_cache::{
        PipelineCacheIdentity, decode_pipeline_cache_blob, encode_pipeline_cache_blob,
        load_pipeline_cache_from_disk, save_pipeline_cache_to_disk,
    };

    let id = PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x7550,
        pipeline_cache_uuid: [0xA5; 16],
    };
    let payload = b"vk-driver-cache-blob-v1";
    let encoded = encode_pipeline_cache_blob(&id, payload);
    assert_eq!(decode_pipeline_cache_blob(&id, &encoded), Ok(&payload[..]));

    // Truncated header, bad magic, wrong vendor/device/UUID, length mismatch, checksum mismatch.
    assert_eq!(
        decode_pipeline_cache_blob(&id, &encoded[..16]),
        Err("pipeline_cache_truncated_header")
    );
    let mut bad_magic = encoded.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        decode_pipeline_cache_blob(&id, &bad_magic),
        Err("pipeline_cache_bad_magic")
    );
    let other_vendor = PipelineCacheIdentity {
        vendor_id: 0x10DE,
        ..id
    };
    assert_eq!(
        decode_pipeline_cache_blob(&other_vendor, &encoded),
        Err("pipeline_cache_device_identity_mismatch")
    );
    let mut bad_len = encoded.clone();
    bad_len.push(0x99);
    assert_eq!(
        decode_pipeline_cache_blob(&id, &bad_len),
        Err("pipeline_cache_length_mismatch")
    );
    let mut bad_crc = encoded.clone();
    *bad_crc.last_mut().unwrap() ^= 0x01;
    assert_eq!(
        decode_pipeline_cache_blob(&id, &bad_crc),
        Err("pipeline_cache_checksum_mismatch")
    );

    // Disk save/load roundtrip (including nested dir creation) + absent file + dir read error
    // + corrupted file + per-field device identity mismatches fail-closed with diagnostic.
    let mut bad_vendor = id;
    bad_vendor.vendor_id ^= 1;
    assert_eq!(
        decode_pipeline_cache_blob(&bad_vendor, &encoded),
        Err("pipeline_cache_device_identity_mismatch")
    );
    let mut bad_dev = id;
    bad_dev.device_id ^= 1;
    assert_eq!(
        decode_pipeline_cache_blob(&bad_dev, &encoded),
        Err("pipeline_cache_device_identity_mismatch")
    );
    let mut bad_uuid = id;
    bad_uuid.pipeline_cache_uuid[0] ^= 0xFF;
    assert_eq!(
        decode_pipeline_cache_blob(&bad_uuid, &encoded),
        Err("pipeline_cache_device_identity_mismatch")
    );

    let dir =
        std::env::temp_dir().join(format!("viberden-w26a1-pcache-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("nested").join("cache.vbpca");
    assert_eq!(load_pipeline_cache_from_disk(&path, &id), (None, None));

    save_pipeline_cache_to_disk(&path, &id, payload).unwrap();
    let (loaded, diag) = load_pipeline_cache_from_disk(&path, &id);
    assert_eq!(loaded.as_deref(), Some(&payload[..]));
    assert!(diag.is_none());

    // Non-NotFound IO error (reading a directory) returns diagnostic, NOT silent (None, None).
    let (loaded_dir, diag_dir) = load_pipeline_cache_from_disk(&dir, &id);
    assert!(loaded_dir.is_none());
    assert!(
        diag_dir
            .as_deref()
            .is_some_and(|s| s.contains("read error"))
    );

    std::fs::write(&path, &bad_crc).unwrap();
    let (loaded_bad, diag_bad) = load_pipeline_cache_from_disk(&path, &id);
    assert!(loaded_bad.is_none());
    assert!(
        diag_bad
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_checksum_mismatch"))
    );

    // Bounded read cap (#322 [B2]): exact limit passes; limit + 1 fails closed before full alloc.
    let exact_payload = vec![0x5Au8; 64];
    save_pipeline_cache_to_disk(&path, &id, &exact_payload).unwrap();
    let (ok_lim, ok_diag) = load_pipeline_cache_from_disk_with_limit(&path, &id, 64);
    assert_eq!(ok_lim.as_deref(), Some(exact_payload.as_slice()));
    assert!(ok_diag.is_none());
    let over_payload = vec![0x5Au8; 65];
    // save_pipeline_cache_to_disk_with_limit rejects oversize blobs before writing (#322 [D1]).
    assert!(save_pipeline_cache_to_disk_with_limit(&path, &id, &exact_payload, 64).is_ok());
    assert!(save_pipeline_cache_to_disk_with_limit(&path, &id, &over_payload, 64).is_err());
    save_pipeline_cache_to_disk(&path, &id, &over_payload).unwrap();
    let (over_lim, over_diag) = load_pipeline_cache_from_disk_with_limit(&path, &id, 64);
    assert!(over_lim.is_none());
    assert!(
        over_diag
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_exceeds_max_size"))
    );
    // Header payload_len > MAX_PIPELINE_CACHE_BYTES is rejected; exact cap reaches length check.
    assert_eq!(MAX_PIPELINE_CACHE_BYTES, 256 * 1024 * 1024);
    let mut exact_cap_hdr = encode_pipeline_cache_blob(&id, &[]);
    let cap_len = u64::try_from(MAX_PIPELINE_CACHE_BYTES).unwrap();
    exact_cap_hdr[32..40].copy_from_slice(&cap_len.to_le_bytes());
    assert_eq!(
        decode_pipeline_cache_blob(&id, &exact_cap_hdr),
        Err("pipeline_cache_length_mismatch")
    );
    let mut huge_hdr = encode_pipeline_cache_blob(&id, &[]);
    let huge_len = cap_len + 1;
    huge_hdr[32..40].copy_from_slice(&huge_len.to_le_bytes());
    assert_eq!(
        decode_pipeline_cache_blob(&id, &huge_hdr),
        Err("pipeline_cache_exceeds_max_size")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn w27_d2_pipeline_cache_rejects_reparse_point_or_symlink() {
    use super::super::pipeline_disk_cache::{
        PipelineCacheIdentity, is_symlink_or_reparse_point, load_pipeline_cache_from_disk,
        save_pipeline_cache_to_disk,
    };

    let id = PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x7550,
        pipeline_cache_uuid: [0x5A; 16],
    };
    let root = std::env::temp_dir().join(format!(
        "viberden-w27-d2-reparse-guard-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let real_dir = root.join("real_target");
    let missing_dir = root.join("missing_target");
    let parent_link = root.join("parent_link");
    let dangling_parent = root.join("dangling_parent");
    let target_link = root.join("target_link");
    std::fs::create_dir_all(&real_dir).unwrap();

    let make_link = |link: &std::path::Path, target: &std::path::Path| -> bool {
        #[cfg(windows)]
        {
            std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &link.to_string_lossy(),
                    &target.to_string_lossy(),
                ])
                .status()
                .is_ok_and(|s| s.success())
        }
        #[cfg(not(windows))]
        {
            std::os::unix::fs::symlink(target, link).is_ok()
        }
    };
    assert!(make_link(&parent_link, &real_dir));
    assert!(make_link(&dangling_parent, &missing_dir));
    assert!(make_link(&target_link, &real_dir));

    assert!(!is_symlink_or_reparse_point(&real_dir).unwrap());
    assert!(is_symlink_or_reparse_point(&parent_link).unwrap());
    assert!(is_symlink_or_reparse_point(&dangling_parent).unwrap());
    assert!(is_symlink_or_reparse_point(&target_link).unwrap());

    // Save/load through a junction/symlink parent MUST fail closed before touching target_dir.
    let via_parent = parent_link.join("maxwell3d.vkcache");
    let err_save_parent = save_pipeline_cache_to_disk(&via_parent, &id, b"blob").unwrap_err();
    assert!(format!("{err_save_parent:?}").contains("pipeline_cache_reparse_or_symlink_rejected"));
    assert!(!real_dir.join("maxwell3d.vkcache").exists());
    let (loaded_p, diag_p) = load_pipeline_cache_from_disk(&via_parent, &id);
    assert!(loaded_p.is_none());
    assert!(
        diag_p
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_reparse_or_symlink_rejected"))
    );

    // Save/load through a dangling junction/symlink parent MUST fail closed.
    let via_dangling = dangling_parent.join("maxwell3d.vkcache");
    let err_save_dangling = save_pipeline_cache_to_disk(&via_dangling, &id, b"blob").unwrap_err();
    assert!(
        format!("{err_save_dangling:?}").contains("pipeline_cache_reparse_or_symlink_rejected")
    );
    let (loaded_d, diag_d) = load_pipeline_cache_from_disk(&via_dangling, &id);
    assert!(loaded_d.is_none());
    assert!(
        diag_d
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_reparse_or_symlink_rejected"))
    );

    // Save/load when the target path itself is a junction/symlink MUST fail closed.
    let err_save_target = save_pipeline_cache_to_disk(&target_link, &id, b"blob").unwrap_err();
    assert!(format!("{err_save_target:?}").contains("pipeline_cache_reparse_or_symlink_rejected"));
    let (loaded_t, diag_t) = load_pipeline_cache_from_disk(&target_link, &id);
    assert!(loaded_t.is_none());
    assert!(
        diag_t
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_reparse_or_symlink_rejected"))
    );

    // Legitimate path inside real_dir continues to round-trip cleanly.
    let legit = real_dir.join("maxwell3d.vkcache");
    save_pipeline_cache_to_disk(&legit, &id, b"legit-blob").unwrap();
    let (loaded_ok, diag_ok) = load_pipeline_cache_from_disk(&legit, &id);
    assert_eq!(loaded_ok.as_deref(), Some(&b"legit-blob"[..]));
    assert!(diag_ok.is_none());

    // Non-NotFound metadata error (e.g., NUL byte -> InvalidInput) MUST fail closed.
    let bad_nul = std::path::Path::new("invalid\0cache_path");
    assert!(
        reject_reparse_or_symlink_entry(bad_nul)
            .unwrap_err()
            .contains("pipeline_cache_metadata_error")
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn fnv1a_128_fast_detects_single_byte_changes_head_mid_tail() {
    let mut data = [0u8; 37];
    for (i, b) in data.iter_mut().enumerate() {
        *b = u8::try_from(i.wrapping_mul(13).wrapping_add(7) & 0xFF).unwrap();
    }
    let base = fnv1a_128_fast(&data);
    for idx in [0usize, 19, 31, 36] {
        let mut mutated = data;
        mutated[idx] ^= 0x01;
        let got = fnv1a_128_fast(&mutated);
        assert_ne!(
            got.0, base.0,
            "single-byte flip at offset {idx} must change h1"
        );
        assert_ne!(
            got.1, base.1,
            "single-byte flip at offset {idx} must change h2"
        );
    }
}

#[test]
fn switch2_pipeline_key_distinguishes_shader_isa_and_normalizes_alpha_test_ref() {
    use viberden_shader::{AlphaTestConfig, AlphaTestFunc, ShaderIsa};

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let lim = test_device_limits();
    let tc = viberden_shader::TranslateConfig::default();
    let vl = pos_only_layout();
    let fmts = [Some(MaxwellRtFormat::A8B8G8R8Unorm)];
    let blends = [BlendState::default()];

    // 1. ShaderIsa::Maxwell vs ShaderIsa::Ampere must never collide in Maxwell3dPipelineKey.
    let k_maxwell = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            shader_isa: ShaderIsa::Maxwell,
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    let k_ampere = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            shader_isa: ShaderIsa::Ampere,
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    assert_eq!(k_maxwell.isa, ShaderIsa::Maxwell);
    assert_eq!(k_ampere.isa, ShaderIsa::Ampere);
    assert_ne!(k_maxwell, k_ampere);
    assert_ne!(k_maxwell.vs_cache_key, k_ampere.vs_cache_key);
    assert_ne!(k_maxwell.fs_cache_key, k_ampere.fs_cache_key);

    // 2. alpha_test_ref must be normalized/zeroed when alpha test is disabled (Always/Never)
    //    to prevent shader rebuild storms on Switch 2 (Vibeden commit 0b1ba0db).
    let k_at_always_a = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Always,
                ref_bits: 0.25_f32.to_bits(),
            }),
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    let k_at_always_b = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Always,
                ref_bits: 0.75_f32.to_bits(),
            }),
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    assert_eq!(k_at_always_a, k_maxwell);
    assert_eq!(k_at_always_b, k_maxwell);
    assert_eq!(k_at_always_a.rasterizer_state.alpha_test, None);

    let k_at_never_a = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Never,
                ref_bits: 0.25_f32.to_bits(),
            }),
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    let k_at_never_b = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Never,
                ref_bits: 0.75_f32.to_bits(),
            }),
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    assert_eq!(k_at_never_a, k_at_never_b);
    assert_eq!(
        k_at_never_a.rasterizer_state.alpha_test,
        Some(AlphaTestConfig {
            func: AlphaTestFunc::Never,
            ref_bits: 0,
        })
    );
}

#[test]
fn only_a_geometry_program_that_writes_no_vertex_leaves_the_fragment_program_out() {
    let silent = viberden_shader::ResourceInfo::default();
    let writes = viberden_shader::ResourceInfo {
        emits_vertices: true,
        ..silent.clone()
    };
    let triangles = Maxwell3dTopology::TriangleList;
    assert!(nothing_is_emitted(triangles, Some(&silent)));
    assert!(!nothing_is_emitted(triangles, Some(&writes)));
    // Without a geometry program the vertices go straight to the rasterizer, and a mesh program
    // writes its own by other means.
    assert!(!nothing_is_emitted(triangles, None));
    let mesh = Maxwell3dTopology::MeshGroups { task: false };
    assert!(!nothing_is_emitted(mesh, Some(&silent)));
}

#[test]
fn pipeline_key_with_optional_stage_digests_matches_bytecode_parsed_key() {
    use super::super::pipeline::compute_pipeline_key_with_depth_policy_and_digests;
    use viberden_shader::{
        MAXWELL_HEADER_BYTES, MaxwellHeader, ShaderBytecodeDigest, TranslateConfig,
    };

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let mut gs = vs.clone();
    // Rewrite SPH shader type field to Geometry (stage 4 in bits 10..12 of word 0: 4 << 10).
    let w0_slice = gs.get_mut(..4).expect("gs header word 0");
    let w0 = u32::from_le_bytes([w0_slice[0], w0_slice[1], w0_slice[2], w0_slice[3]]);
    let new_w0 = (w0 & !(0x7 << 10)) | (4 << 10);
    w0_slice.copy_from_slice(&new_w0.to_le_bytes());

    let digest_of = |bc: &[u8]| {
        let hdr = MaxwellHeader::parse(bc).expect("parse header");
        let code = bc.get(MAXWELL_HEADER_BYTES..).expect("shader code");
        ShaderBytecodeDigest::compute(code, hdr.stage, &hdr.raw)
    };
    let vs_d = digest_of(&vs);
    let gs_d = digest_of(&gs);
    let fs_d = digest_of(&fs);
    let fmts = [Some(MaxwellRtFormat::A8B8G8R8Unorm)];
    let layout = pos_only_layout();
    let blends = [BlendState::default()];
    let rast = RasterizerState::default();
    let limits = test_device_limits();
    let tc = TranslateConfig::default();

    let key_parsed = compute_pipeline_key_with_depth_policy_and_digests(
        &vs,
        None,
        None,
        None,
        None,
        None,
        Some(&gs),
        None,
        &fs,
        None,
        &fmts,
        Some(MaxwellDepthFormat::D32SfloatS8Uint),
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &rast,
        &limits,
        &tc,
        viberden_policy::DepthD24EarlyZMode::EarlyZPreserved,
        crate::Maxwell3dSampleCount::S1,
        None,
    )
    .expect("parsed key");
    let key_digest = compute_pipeline_key_with_depth_policy_and_digests(
        &vs,
        Some(vs_d),
        None,
        None,
        None,
        None,
        Some(&gs),
        Some(gs_d),
        &fs,
        Some(fs_d),
        &fmts,
        Some(MaxwellDepthFormat::D32SfloatS8Uint),
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &rast,
        &limits,
        &tc,
        viberden_policy::DepthD24EarlyZMode::EarlyZPreserved,
        crate::Maxwell3dSampleCount::S1,
        None,
    )
    .expect("digest key");
    assert_eq!(key_parsed, key_digest);
    assert!(key_digest.gs_cache_key.is_some());
}
