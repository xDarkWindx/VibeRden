//! Shader translation, device capabilities and shader dumps.

use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError, mpsc};

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell3dDrawSnapshot, Maxwell3dWindowOriginMode,
};
use viberden_shader::{
    AttrId, AttributeWords, DeviceCaps as ShaderDeviceCaps, MAXWELL_HEADER_BYTES, MaxwellHeader,
    ShaderBytecodeDigest, ShaderCacheKey, ShaderIsa, ShaderStage, TranslateConfig, TranslateResult,
    XfbConfig, translate_to_spirv, validate_spirv_structure,
};

use super::by_draw_state::ByDrawState;
use super::cbufs::stage_const_buffers;
use super::exact_draw::{ValidatedDrawContext, build_vertex_input_types_from_attribs};
use super::mesh_programs::MeshDrawState;
use super::worker::{
    ActiveSessionKey, CachedShaderTranslation, CachedStageTranslation, OptionalDrawStages,
    WorkerMsg,
};
use super::{
    BIND_GROUP_STAGE_GEOMETRY, BIND_GROUP_STAGE_TESS_CONTROL, BIND_GROUP_STAGE_TESS_EVAL,
    TranslatedStage, VkMaxwell3dSink,
};
use crate::maxwell_3d::{Maxwell3dTopology, Vk3dPerfAtomics, translate_config_for_rts};
use crate::maxwell_3d_state::Maxwell3dSampleCount;

impl super::data_stage::DataStage {
    fn dump_failed_shader(
        &self,
        bytecode: &[u8],
        config: &TranslateConfig,
        err_tag: &'static str,
        err_msg: &str,
    ) -> Result<(), String> {
        let Some(dir) = self.shader_dump.as_ref().map(|t| &t.dir) else {
            return Ok(());
        };
        let stage = if err_tag.contains("vs") { "vs" } else { "fs" };
        let stem = format!("{stage}_{:016x}", fnv1a64(bytecode));
        std::fs::create_dir_all(dir).map_err(|err| {
            format!(
                "failed to create failed-shader dump dir `{}`: {err}",
                dir.display()
            )
        })?;
        let bin_path = dir.join(format!("{stem}.bin"));
        std::fs::write(&bin_path, bytecode).map_err(|err| {
            format!(
                "failed to write failed shader binary `{}`: {err}",
                bin_path.display()
            )
        })?;
        let err_path = dir.join(format!("{stem}.err.txt"));
        std::fs::write(
            &err_path,
            // The config is part of the translation input: without it the failure may not
            // reproduce offline.
            format!("stage={stage}\ntag={err_tag}\nerror={err_msg}\nconfig={config:?}\n"),
        )
        .map_err(|err| {
            format!(
                "failed to write failed shader error report `{}`: {err}",
                err_path.display()
            )
        })?;
        Ok(())
    }

    /// Writes the guest bytecode (`.bin`) and its SPIR-V (`.spv`) once per distinct shader.
    fn dump_translated_shader(&self, bytecode: &[u8], res: &TranslateResult) -> Result<(), String> {
        let Some(target) = self.shader_dump.as_ref().filter(|t| t.all) else {
            return Ok(());
        };
        let stage = match res.stage {
            ShaderStage::Vertex => "vs",
            ShaderStage::TessControl => "tcs",
            ShaderStage::TessEval => "tes",
            ShaderStage::Geometry => "gs",
            ShaderStage::Fragment => "fs",
            ShaderStage::Compute => "cs",
            ShaderStage::Task => "ts",
            ShaderStage::Mesh => "ms",
        };
        let stem = format!("{stage}_{:016x}", fnv1a64(bytecode));
        let spv_path = target.dir.join(format!("{stem}.spv"));
        if spv_path.exists() {
            return Ok(());
        }
        std::fs::create_dir_all(&target.dir).map_err(|err| {
            format!(
                "failed to create shader dump dir `{}`: {err}",
                target.dir.display()
            )
        })?;
        let bin_path = target.dir.join(format!("{stem}.bin"));
        std::fs::write(&bin_path, bytecode)
            .map_err(|err| format!("failed to write `{}`: {err}", bin_path.display()))?;
        let spv: Vec<u8> = res.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&spv_path, spv)
            .map_err(|err| format!("failed to write `{}`: {err}", spv_path.display()))
    }

    pub(super) fn apply_device_caps(&mut self, caps: ShaderDeviceCaps) {
        self.translate_config.device_caps = caps;
        self.cbuf_read_cache.zero_past_range = caps.supports_robust_buffer_access2;
        self.device_caps_synced = true;
        self.draw_shaders_cache.clear();
        self.draw_preambles = ByDrawState::default();
    }

    pub(super) fn translate_stage_shader_with_digest(
        &mut self,
        bytecode: &[u8],
        bytecode_arc: Option<&Arc<[u8]>>,
        pre_digest: Option<ShaderBytecodeDigest>,
        config: &TranslateConfig,
        err_tag: &'static str,
    ) -> Result<CachedStageTranslation, GpuExecError> {
        let digest = pre_digest.or_else(|| {
            MaxwellHeader::parse(bytecode).ok().and_then(|header| {
                bytecode
                    .get(MAXWELL_HEADER_BYTES..)
                    .map(|code| ShaderBytecodeDigest::compute(code, header.stage, &header.raw))
            })
        });
        let cache_key = digest.map(|d| ShaderCacheKey::compute_from_digest(d, config));
        if let Some(key) = cache_key
            && let Some(cached) = self.shader_translation_cache.get(&key)
            && (bytecode_arc.is_some_and(|arc| Arc::ptr_eq(&cached.bytecode, arc))
                || cached.bytecode.as_ref() == bytecode)
        {
            self.perf.shader_tr_hits.fetch_add(1, Ordering::Relaxed);
            return Ok((
                Some(key),
                Arc::clone(&cached.result),
                Arc::clone(&cached.bytecode),
                digest,
            ));
        }
        let t_tr = self.perf.start_timer();
        let on_disk = cache_key.zip(self.shader_disk_cache.as_deref());
        let kept = on_disk.and_then(|(key, disk)| disk.load(&key, bytecode));
        let is_kept = kept.is_some();
        if !is_kept {
            self.perf.shader_tr_misses.fetch_add(1, Ordering::Relaxed);
        }
        // Checked here, once per shader, and not again for every pipeline it is part of.
        let made = match kept {
            Some(res) => Ok(res),
            None => translate_to_spirv(bytecode, config)
                .and_then(|res| validate_spirv_structure(&res.spirv).map(|()| res)),
        };
        let res = made.map_err(|err| {
            let err_msg = err.to_string();
            match self.dump_failed_shader(bytecode, config, err_tag, &err_msg) {
                Ok(()) => {
                    self.last_vk_error = Some(err_msg);
                }
                Err(dump_err) => {
                    self.failed_shader_dump_errors =
                        self.failed_shader_dump_errors.saturating_add(1);
                    self.last_vk_error = Some(format!(
                        "{err_msg} (failed shader dump I/O error: {dump_err})"
                    ));
                    self.last_failed_shader_dump_error = Some(dump_err);
                }
            }
            GpuExecError::InvalidSurface(err_tag)
        })?;
        self.shaders_ignoring_shading_rate = self
            .shaders_ignoring_shading_rate
            .saturating_add(u64::from(res.resources.ignores_shading_rate));
        for alert in &res.stats.watchdog_alerts {
            self.shader_watchdog_reports = self.shader_watchdog_reports.saturating_add(1);
            let h = alert.shader_hash.0;
            self.last_shader_watchdog = Some(format!(
                "pass={} elapsed_ms={} ir_nodes={} hash={:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                alert.pass_name,
                alert.elapsed_ms,
                alert.ir_nodes,
                h[0],
                h[1],
                h[2],
                h[3],
                h[4],
                h[5],
                h[6],
                h[7],
            ));
        }
        if let Err(dump_err) = self.dump_translated_shader(bytecode, &res) {
            self.failed_shader_dump_errors = self.failed_shader_dump_errors.saturating_add(1);
            self.last_failed_shader_dump_error = Some(dump_err);
        }
        if !is_kept && let Some((key, disk)) = cache_key.zip(self.shader_disk_cache.as_deref()) {
            disk.add(key, bytecode, &res);
        }
        let arc_res = Arc::new(res);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.shader_tr_ns, t_tr);
        let arc_bytecode: Arc<[u8]> = bytecode_arc.map_or_else(|| Arc::from(bytecode), Arc::clone);
        if let Some(key) = cache_key {
            if !self.shader_translation_cache.contains_key(&key) {
                while self.shader_translation_cache.len() >= 16_384 {
                    let Some(oldest) = self.shader_translation_fifo.pop_front() else {
                        break;
                    };
                    self.shader_translation_cache.remove(&oldest);
                    self.perf.shader_tr_evicts.fetch_add(1, Ordering::Relaxed);
                }
                self.shader_translation_fifo.push_back(key);
            }
            self.shader_translation_cache.insert(
                key,
                CachedShaderTranslation {
                    bytecode: Arc::clone(&arc_bytecode),
                    result: Arc::clone(&arc_res),
                },
            );
        }
        Ok((cache_key, arc_res, arc_bytecode, digest))
    }

    fn translate_stage_with_caps_sync<F>(
        &mut self,
        bytecode: &Arc<[u8]>,
        digest: Option<ShaderBytecodeDigest>,
        ctx: &ValidatedDrawContext,
        err_tag: &'static str,
        sync_caps: &mut dyn FnMut(&ActiveSessionKey) -> Result<ShaderDeviceCaps, GpuExecError>,
        build_cfg: F,
    ) -> Result<CachedStageTranslation, GpuExecError>
    where
        F: Fn(&TranslateConfig) -> TranslateConfig,
    {
        let cfg = build_cfg(&self.translate_config);
        match self.translate_stage_shader_with_digest(
            bytecode,
            Some(bytecode),
            digest,
            &cfg,
            err_tag,
        ) {
            Ok(tr) => Ok(tr),
            Err(_)
                if !self.device_caps_synced
                    && self.last_vk_error.as_deref().is_some_and(|m| {
                        m.contains("shaderBufferFloat32AtomicAdd")
                            || m.contains("unsupported shader feature")
                            || m.contains("DeviceCaps::")
                    }) =>
            {
                let target_key = ActiveSessionKey::from_slice(
                    ctx.pixel_width,
                    ctx.height,
                    &ctx.formats,
                    None,
                    Maxwell3dSampleCount::S1,
                );
                let caps = sync_caps(&target_key)?;
                self.apply_device_caps(caps);
                let cfg = build_cfg(&self.translate_config);
                self.translate_stage_shader_with_digest(
                    bytecode,
                    Some(bytecode),
                    digest,
                    &cfg,
                    err_tag,
                )
            }
            Err(err) => Err(err),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "translates VS and FS stages with cached bytecode arcs, precomputed digests, and draw config"
    )]
    pub(super) fn translate_draw_shaders(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        ctx: &ValidatedDrawContext,
        vs_bytecode: &Arc<[u8]>,
        vs_digest: Option<ShaderBytecodeDigest>,
        fs_bytecode: &Arc<[u8]>,
        fs_digest: Option<ShaderBytecodeDigest>,
        alpha_test: Option<viberden_shader::AlphaTestConfig>,
        dual_source_blend: bool,
        xfb_config: Option<&Arc<XfbConfig>>,
        mesh: Option<&MeshDrawState>,
        demote: bool,
        dual_src_supported: bool,
        sync_caps: &mut dyn FnMut(&ActiveSessionKey) -> Result<ShaderDeviceCaps, GpuExecError>,
    ) -> Result<(CachedStageTranslation, CachedStageTranslation), GpuExecError> {
        let invert_point_coord_y = !cmd.point_sprite_origin_top;
        let y_negate = cmd.window_origin.mode == Maxwell3dWindowOriginMode::LowerLeft;
        let shader_isa = if cmd.is_ampere_shader {
            ShaderIsa::Ampere
        } else {
            ShaderIsa::Maxwell
        };
        let vertex_input_types = build_vertex_input_types_from_attribs(&cmd.vertex_attribs);
        // Heap samplers are indexed by the TIC index when the sampler pool is linked.
        let linked_tsc = ctx.via_header_index;
        let dual_src = dual_source_blend && dual_src_supported;
        let vs_is_last_geo = !cmd.tes_program.enabled && !cmd.gs_program.enabled;
        let vs_tr = self.translate_stage_with_caps_sync(
            vs_bytecode,
            vs_digest,
            ctx,
            "maxwell3d_vs_translate_failed",
            sync_caps,
            |base| {
                let mut c = base.clone();
                c.isa = shader_isa;
                if vs_is_last_geo {
                    c.viewport_swizzle = viberden_shader::ViewportSwizzle::from_maxwell_raw(
                        cmd.viewport_swizzle_raw,
                    );
                    c.convert_depth_mode_minus_one_to_one = cmd.depth_mode_minus_one_to_one;
                    c.y_negate = y_negate;
                    c.user_clip_enable = cmd.user_clip_enable;
                    c.xfb = xfb_config.cloned();
                } else {
                    c.xfb = None;
                }
                c.vertex_input_types = vertex_input_types;
                c.linked_tsc = linked_tsc;
                c
            },
        )?;
        let fs_tr = self.translate_stage_with_caps_sync(
            fs_bytecode,
            fs_digest,
            ctx,
            "maxwell3d_fs_translate_failed",
            sync_caps,
            |base| {
                let mut c = translate_config_for_rts(base, ctx.formats.iter().copied().map(Some));
                c.isa = shader_isa;
                c.invert_point_coord_y = invert_point_coord_y;
                c.y_negate = y_negate;
                c.alpha_test = alpha_test;
                c.mandated_early_z = cmd.mandated_early_z;
                c.user_clip_enable = cmd.user_clip_enable;
                c.dual_source_blend = dual_src;
                c.demote_to_helper_invocation = demote;
                c.linked_tsc = linked_tsc;
                c.per_primitive_generics = mesh.map_or(0, MeshDrawState::per_primitive_generics);
                c
            },
        )?;
        if (!vs_tr.1.resources.ssbos.is_empty() || !fs_tr.1.resources.ssbos.is_empty())
            && !self.device_caps_synced
        {
            let target_key = ActiveSessionKey::from_slice(
                ctx.pixel_width,
                ctx.height,
                &ctx.formats,
                None,
                Maxwell3dSampleCount::S1,
            );
            let caps = sync_caps(&target_key)?;
            self.apply_device_caps(caps);
        }
        Ok((vs_tr, fs_tr))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one independent fact about the draw"
    )]
    pub(super) fn fetch_and_translate_optional_draw_stages(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        ctx: &ValidatedDrawContext,
        topology: Maxwell3dTopology,
        xfb_config: Option<&Arc<XfbConfig>>,
        mesh: Option<&MeshDrawState>,
        vertex_outputs: &[AttrId],
        bus: &mut dyn GpuMemoryBus,
        sync_caps: &mut dyn FnMut(&ActiveSessionKey) -> Result<ShaderDeviceCaps, GpuExecError>,
    ) -> Result<OptionalDrawStages, GpuExecError> {
        let y_negate = cmd.window_origin.mode == Maxwell3dWindowOriginMode::LowerLeft;
        let shader_isa = if cmd.is_ampere_shader {
            ShaderIsa::Ampere
        } else {
            ShaderIsa::Maxwell
        };
        let linked_tsc = ctx.via_header_index;
        let last_geo = if mesh.is_some() {
            ShaderStage::Mesh
        } else if cmd.gs_program.enabled {
            ShaderStage::Geometry
        } else if cmd.tes_program.enabled {
            ShaderStage::TessEval
        } else {
            ShaderStage::Vertex
        };
        let mut fetch_one = |prog: viberden_gpu_core::Maxwell3dShaderProgramSnapshot,
                             stage: ShaderStage,
                             bg_stage: usize,
                             written: &[AttrId],
                             err_op: &'static str|
         -> Result<Option<TranslatedStage>, GpuExecError> {
            if !prog.enabled {
                return Ok(None);
            }
            let (bc, dig) = self.shader_bytecode_cache.fetch_graphics_with_jump_tables(
                prog.gpu_va,
                stage,
                cmd.is_ampere_shader,
                stage_const_buffers(cmd, bg_stage),
                cmd.native_root_tables.as_deref(),
                &self.dirty_ssbos,
                bus,
            )?;
            let (stage, bc, dig) = match mesh {
                Some(state) => {
                    let (bc, dig) = self.mesh_programs.attach(
                        prog.gpu_va.get(),
                        &bc,
                        ShaderStage::Mesh,
                        state,
                    )?;
                    (ShaderStage::Mesh, bc, dig)
                }
                None => (stage, bc, dig),
            };
            let passthrough = passthrough_words(&bc, written, cmd.attribute_skip_mask);
            let is_last_geo = stage == last_geo;
            let (_, tr, bc_out, dig_out) =
                self.translate_stage_with_caps_sync(&bc, dig, ctx, err_op, sync_caps, |base| {
                    let mut c = base.clone();
                    c.isa = shader_isa;
                    c.linked_tsc = linked_tsc;
                    if stage == ShaderStage::Geometry {
                        c.geometry_input_topology = topology.to_geometry_input_topology();
                        c.geometry_passthrough = passthrough;
                    }
                    if is_last_geo {
                        c.viewport_swizzle = viberden_shader::ViewportSwizzle::from_maxwell_raw(
                            cmd.viewport_swizzle_raw,
                        );
                        c.convert_depth_mode_minus_one_to_one = cmd.depth_mode_minus_one_to_one;
                        c.y_negate = y_negate;
                        c.user_clip_enable = cmd.user_clip_enable;
                        c.xfb = xfb_config.cloned();
                    } else {
                        c.xfb = None;
                    }
                    c
                })?;
            Ok(Some((bc_out, tr, dig_out)))
        };
        let tcs = fetch_one(
            cmd.tcs_program,
            ShaderStage::TessControl,
            BIND_GROUP_STAGE_TESS_CONTROL,
            &[],
            "maxwell3d_tcs_translate_failed",
        )?;
        let tes = fetch_one(
            cmd.tes_program,
            ShaderStage::TessEval,
            BIND_GROUP_STAGE_TESS_EVAL,
            &[],
            "maxwell3d_tes_translate_failed",
        )?;
        let written = tes.as_ref().map_or(vertex_outputs, |(_, tr, _)| {
            tr.resources.output_attrs.as_slice()
        });
        let gs = fetch_one(
            cmd.gs_program,
            ShaderStage::Geometry,
            BIND_GROUP_STAGE_GEOMETRY,
            written,
            "maxwell3d_gs_translate_failed",
        )?;
        let passthrough = gs
            .as_ref()
            .map_or_default(|(bc, _, _)| passthrough_words(bc, written, cmd.attribute_skip_mask));
        // Task and mesh are the first and last stages of a mesh pipeline, so the mesh program goes
        // where a geometry program would.
        let out = if mesh.is_some() {
            OptionalDrawStages {
                tcs,
                tes: None,
                gs: tes,
                passthrough: AttributeWords::default(),
            }
        } else {
            OptionalDrawStages {
                tcs,
                tes,
                gs,
                passthrough,
            }
        };
        if out.has_ssbos() && !self.device_caps_synced {
            let target_key = ActiveSessionKey::from_slice(
                ctx.pixel_width,
                ctx.height,
                &ctx.formats,
                None,
                Maxwell3dSampleCount::S1,
            );
            let caps = sync_caps(&target_key)?;
            self.apply_device_caps(caps);
        }
        Ok(out)
    }
}

impl VkMaxwell3dSink {
    #[cfg(test)]
    pub(super) fn translate_stage_shader(
        &mut self,
        bytecode: &[u8],
        config: &TranslateConfig,
        err_tag: &'static str,
    ) -> Result<CachedStageTranslation, GpuExecError> {
        let res = self
            .data
            .translate_stage_shader_with_digest(bytecode, None, None, config, err_tag);
        if res.is_err() {
            self.image.last_vk_error = None;
        }
        res
    }

    pub(super) fn apply_device_caps(&mut self, caps: ShaderDeviceCaps) {
        self.data.apply_device_caps(caps);
        self.image.device_caps_synced = true;
    }

    pub(super) fn try_pull_cached_device_caps(&mut self) {
        if self.data.device_caps_synced {
            return;
        }
        let cached = *self
            .image
            .synced_device_caps
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(caps) = cached {
            self.apply_device_caps(caps);
        }
    }

    pub(super) fn sync_device_caps(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<(), GpuExecError> {
        self.try_pull_cached_device_caps();
        if self.data.device_caps_synced {
            return Ok(());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .image
            .ensure_worker_flushed()?
            .send(WorkerMsg::QueryDeviceCaps(Box::new(
                super::worker::QueryDeviceCapsMsg {
                    target: *target,
                    reply: reply_tx,
                },
            )));
        if send_res.is_err() {
            self.image.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let caps = self.image.finish_worker_reply(reply_rx.recv())?;
        self.apply_device_caps(caps);
        Ok(())
    }
}

/// What the geometry program `bytecode` copies from a stage that writes `written`: nothing, unless
/// its header says so.
pub(super) fn passthrough_words(
    bytecode: &[u8],
    written: &[AttrId],
    skipped: [u32; 8],
) -> AttributeWords {
    if MaxwellHeader::parse(bytecode).is_ok_and(|header| header.geometry_passthrough()) {
        AttributeWords::of(written).without(AttributeWords(skipped))
    } else {
        AttributeWords::default()
    }
}

/// Host destination for guest shader dumps (`--dump-failed-shaders` / `--dump-shaders`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderDumpTarget {
    /// Directory receiving `<stage>_<fnv64>.{bin,spv,err.txt}` files.
    pub dir: std::path::PathBuf,
    /// Dump every freshly translated shader, not only failed translations.
    pub all: bool,
}

/// FNV-1a 64 of the guest bytecode: stable file names across runs.
pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
