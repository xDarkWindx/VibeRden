//! Data-phase preparation for resident draws, compute dispatches, and ZPass query reports
//! (`docs/architecture.md` §5.4, M15 Stage 2).
//!
//! Separates guest-buffer validation and `DirtySsboIndex` registration (`CbufReadCache`,
//! `SsboContentCache`, `GeomBufferCache`, `ZPassReports` data half) from the image-residency and
//! `VulkanWorker` submission phase (`TextureDecodeCache`, `SurfaceMirror`, `DirtySurfaceIndex`)
//! while still running sequentially on the same thread.

use std::sync::atomic::Ordering;
use std::time::Instant;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, Maxwell3dDrawSnapshot};
use viberden_gpu_core::{KeplerComputeDispatchSnapshot, Maxwell3dReportValue, Maxwell3dReportWrite};
use viberden_policy::GpuResidencyMode;
use viberden_shader::{ShaderStage, Texture2dBinding};
use viberden_types::{ByteLen, GpuVAddr, WorkSeq};

use super::{BIND_GROUP_STAGE_FRAGMENT, BIND_GROUP_STAGE_VERTEX, VkMaxwell3dSink};
use super::captures::CaptureTarget;
use super::cbufs::fetch_compute_cbufs_cached_into;
use super::compute_ssbos::{DispatchSsbos, SsboLookup, WrittenWindow};
use super::dirty_ssbo::ssbo_producer_id;
use super::geometry::{
    GeomEpochSnapshot, fetch_draw_vertex_buffers_cached_into, resolve_worker_draw_kind_cached,
};
use super::exact_draw::ValidatedDrawContext;
use super::ssbos::{FetchedDrawSsbos, StageSsboAcc, trim_greedy_draw_ssbos_against_non_ssbos};
use super::state::first_stage;
use super::texel_windows::{buffer_images, kept_bindings};
use super::textures::read_stage_tex_handles;
use super::worker::{ActiveSessionKey, CbufData, WorkerDrawKind};
use super::written_ssbos::{add_written_range_bounded, others};
use super::zpass_reports::PAGE_BYTES;
use crate::kepler_compute_sink::{
    FetchedComputeSsbos, ResidentComputeShader, VkKeplerComputeSink,
};
use crate::maxwell_3d::{
    EarlyCopy, MaxIndexScan, Maxwell3dVertexLayout, ResidentSsboUpdate, SCRATCH_SSBO_CONTENT_ID,
    Vk3dPerfAtomics, ZPassReportTarget,
};
use crate::maxwell_3d_state::{DepthState, ListRestart};

/// Pre-allocated `WorkSeq` pair handed from Data phase to Image phase so `ImageStage` never
/// mutates `work_seq`: `hand_over` orders any surface handover copy before `write`, which orders
/// the draw/compute/clear/blit write itself.
#[derive(Debug, Clone, Copy)]
pub(super) struct ImageWorkSeqs {
    pub(super) hand_over: WorkSeq,
    pub(super) write: WorkSeq,
}

impl Default for ImageWorkSeqs {
    fn default() -> Self {
        Self {
            hand_over: WorkSeq::new(0),
            write: WorkSeq::new(0),
        }
    }
}

/// Pre-resolved stage texture handles (`(tic_index, tsc_index)`) read in the Data phase using
/// `CbufReadCache` so `ImageStage` never touches `cbuf_read_cache`.
#[derive(Default)]
pub(super) struct PreparedDrawTexHandles {
    pub(super) vs: Vec<(u32, u32)>,
    pub(super) fs: Vec<(u32, u32)>,
}

/// Pre-resolved vertex and index geometry (plus stage texture handles, `op_seq`, and pending
/// buffer updates) handed from the Data phase to the Image phase for a resident 3D draw.
pub(super) struct PreparedDrawGeometry {
    pub(super) kind: WorkerDrawKind,
    pub(super) resident_ib: Option<(u64, u64, u64)>,
    pub(super) cached_max_index: MaxIndexScan,
    pub(super) vertex_buffers: Vec<(u32, Vec<u8>)>,
    pub(super) resident_vbs: Vec<(u32, u64, u64, u64)>,
    pub(super) host_restart: ListRestart,
    pub(super) tex_handles: PreparedDrawTexHandles,
    pub(super) op_seq: u64,
    pub(super) work_seqs: ImageWorkSeqs,
    pub(super) zero_draw: bool,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(super) early_copies: Vec<EarlyCopy>,
}

/// Pre-resolved shader, constant-buffer, and SSBO state handed from the Data phase to the Image
/// phase for a resident compute dispatch.
pub(super) struct PreparedComputeData {
    pub(super) target: ActiveSessionKey,
    pub(super) op_seq: u64,
    pub(super) work_seqs: ImageWorkSeqs,
    pub(super) shader: ResidentComputeShader,
    pub(super) cbufs: Vec<(ShaderStage, u32, CbufData)>,
    pub(super) resident_ubos: Vec<(u32, u64, u64, usize, u64)>,
    pub(super) fetched_ssbos: FetchedComputeSsbos,
    pub(super) resident_rw_meta: Vec<WrittenWindow>,
    pub(super) in_buffers: Vec<u32>,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(super) early_copies: Vec<EarlyCopy>,
    pub(super) probed_bytes: u64,
    pub(super) timers_enabled: bool,
}

/// Result of Data-phase preparation for a Maxwell 3D query/counter report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PreparedZPassReport {
    /// Registered in `DirtySsboIndex` and `HostMemory`; Image phase only sends `ZPassMsg::Report`.
    Deferred(Maxwell3dReportValue, ZPassReportTarget),
    /// Must be written synchronously by the Image phase (`Known` write or `ZPassMsg::Read`).
    Immediate,
}

impl VkMaxwell3dSink {
    /// Allocates a strictly ordered `(hand_over, write)` `WorkSeq` pair in the Data phase for an
    /// upcoming Image-phase operation (`hand_over < write`).
    pub(super) fn alloc_image_work_seqs(&mut self) -> ImageWorkSeqs {
        let hand_over = self.next_work_seq();
        let write = self.next_work_seq();
        ImageWorkSeqs { hand_over, write }
    }

    /// Resolves draw kind, index buffer, and vertex buffers in the Data phase (`GeomBufferCache` +
    /// `SsboContentCache`) before entering the Image phase of a resident draw.
    pub(super) fn prepare_resident_draw_geometry(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        vertex_layout_ref: &Maxwell3dVertexLayout,
        precomputed_attr_ends: Option<&[u64; 32]>,
        host_restart: ListRestart,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<PreparedDrawGeometry, GpuExecError> {
        let t_geom = self.perf.start_timer();
        let allow_resident_geom = self.config.residency_mode != GpuResidencyMode::Verify;
        self.geom_buffer_cache.begin_draw();
        let geom_epochs = GeomEpochSnapshot::capture(bus, &self.dirty_ssbos);
        let has_dirty_ssbos_geom = self.dirty_ssbos.count() > 0;
        let (mut kind, resident_ib, cached_max_index, mut vertex_end) =
            resolve_worker_draw_kind_cached(
                cmd,
                geom_epochs,
                has_dirty_ssbos_geom,
                &mut self.geom_buffer_cache,
                allow_resident_geom,
                host_restart,
                bus,
            )?;
        // Only the GPU knows how many vertices a list that it wrote draws.
        if let WorkerDrawKind::Arrays {
            vertex_count,
            first_vertex,
            indirect_slot,
        } = &mut kind
            && let Some(slot) = self.list_slots.draw_slot(*vertex_count, *first_vertex)
        {
            *indirect_slot = Some(slot);
            vertex_end = u64::MAX;
        }
        let mut vertex_buffers = std::mem::take(&mut self.scratch_vertex_buffers);
        let mut resident_vbs = std::mem::take(&mut self.scratch_resident_vbs);
        let vb_res = fetch_draw_vertex_buffers_cached_into(
            vertex_layout_ref,
            precomputed_attr_ends,
            cmd,
            vertex_end,
            geom_epochs,
            has_dirty_ssbos_geom,
            Some(&self.dirty_surfaces),
            &mut self.geom_buffer_cache,
            &mut self.ssbo_content_cache,
            allow_resident_geom,
            Some(&self.perf),
            bus,
            &mut vertex_buffers,
            &mut resident_vbs,
        );
        if let Err(err) = vb_res {
            self.scratch_vertex_buffers = vertex_buffers;
            self.scratch_resident_vbs = resident_vbs;
            Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_geom_ns, t_geom);
            return Err(err);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_geom_ns, t_geom);
        Ok(PreparedDrawGeometry {
            kind,
            resident_ib,
            cached_max_index,
            vertex_buffers,
            resident_vbs,
            host_restart,
            tex_handles: PreparedDrawTexHandles::default(),
            op_seq: 0,
            work_seqs: ImageWorkSeqs::default(),
            zero_draw: false,
            ssbo_updates: Vec::new(),
            early_copies: Vec::new(),
        })
    }

    /// Completes Data-phase SSBO registration and drains pending SSBO/geometry buffer updates for
    /// a resident 3D draw before handing off to `resident_draw` (`ImageStage`).
    #[expect(
        clippy::too_many_arguments,
        reason = "pre-trims greedy SSBOs against known RT/ZETA targets, registers writes, and drains buffer updates"
    )]
    pub(super) fn finalize_resident_draw_data(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        ctx: &ValidatedDrawContext,
        depth_state: DepthState,
        fetched_ssbos: &mut FetchedDrawSsbos,
        xfb_targets: &[CaptureTarget],
        geom: &mut PreparedDrawGeometry,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let any_greedy = fetched_ssbos.ranges.iter().enumerate().any(|(i, (r, _))| {
            fetched_ssbos
                .range_min_ends
                .get(i)
                .copied()
                .unwrap_or(u64::MAX)
                < r.gpu_va().get().saturating_add(r.len().get())
        });
        if any_greedy {
            let need_ds = depth_state.test_enable
                || depth_state.write_enable
                || depth_state.bounds_test_enable
                || ctx.stencil_state.enable;
            let non_ssbo_ranges = &mut self.scratch_non_ssbo_ranges;
            non_ssbo_ranges.clear();
            non_ssbo_ranges.extend(ctx.rts.iter().flatten().map(|rt| rt.range));
            if need_ds && let Some(z) = cmd.zeta {
                non_ssbo_ranges.push(z.range);
            }
            trim_greedy_draw_ssbos_against_non_ssbos(fetched_ssbos, non_ssbo_ranges);
        }

        let op_seq = self.next_op_seq();
        let zero_draw = cmd.instance_count == 0
            || match &geom.kind {
                WorkerDrawKind::Arrays {
                    vertex_count,
                    indirect_slot,
                    ..
                } => indirect_slot.is_none() && *vertex_count == 0,
                WorkerDrawKind::Indexed { index_count, .. } => *index_count == 0,
            };
        let mut early_copies = std::mem::take(&mut self.scratch_early_copies);
        early_copies.clear();
        if !zero_draw {
            let mut written = std::mem::take(&mut self.scratch_written_ranges);
            fetched_ssbos.written_ranges_into(&mut written);
            for target in xfb_targets {
                target.add_written(&mut written);
            }
            let reg_res = if written.is_empty() {
                Ok(())
            } else {
                self.register_written_ssbos(&written, &mut early_copies, op_seq, bus)
            };
            self.scratch_written_ranges = written;
            if let Err(err) = reg_res {
                self.scratch_early_copies = early_copies;
                return Err(err);
            }
            self.eager_ssbo_written_in_submit |= early_copies.iter().any(EarlyCopy::has_bytes);
        }
        let mut ssbo_updates = self.ssbo_content_cache.take_pending_updates();
        ssbo_updates.extend(self.geom_buffer_cache.take_pending_updates());
        let work_seqs = self.alloc_image_work_seqs();
        geom.op_seq = op_seq;
        geom.work_seqs = work_seqs;
        geom.zero_draw = zero_draw;
        geom.ssbo_updates = ssbo_updates;
        geom.early_copies = early_copies;
        Ok(())
    }

    /// Reads vertex/mesh and fragment stage texture handles in the Data phase via `cbuf_read_cache`
    /// so `resident_draw` (`ImageStage`) never touches `CbufReadCache`.
    pub(super) fn prepare_resident_draw_tex_handles(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        via_header_index: bool,
        vs_textures: &[Texture2dBinding],
        fs_textures: &[Texture2dBinding],
        cbufs: &[(ShaderStage, u32, CbufData)],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<PreparedDrawTexHandles, GpuExecError> {
        let root_tables = cmd.native_root_tables.as_deref();
        let mut vs = std::mem::take(&mut self.scratch_tex_handles_vs);
        let mut fs = std::mem::take(&mut self.scratch_tex_handles_fs);
        vs.clear();
        fs.clear();
        if !vs_textures.is_empty()
            && let Err(err) = read_stage_tex_handles(
                first_stage(cmd),
                vs_textures,
                &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
                cbufs,
                root_tables,
                cmd.bindless_texture_cb_slot,
                via_header_index,
                Some(&mut self.cbuf_read_cache),
                bus,
                &mut vs,
            )
        {
            self.scratch_tex_handles_vs = vs;
            self.scratch_tex_handles_fs = fs;
            return Err(err);
        }
        if !fs_textures.is_empty()
            && let Err(err) = read_stage_tex_handles(
                ShaderStage::Fragment,
                fs_textures,
                &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
                cbufs,
                root_tables,
                cmd.bindless_texture_cb_slot,
                via_header_index,
                Some(&mut self.cbuf_read_cache),
                bus,
                &mut fs,
            )
        {
            self.scratch_tex_handles_vs = vs;
            self.scratch_tex_handles_fs = fs;
            return Err(err);
        }
        Ok(PreparedDrawTexHandles { vs, fs })
    }

    /// Runs the Data phase of a resident compute dispatch (shader prep, constant buffers, and
    /// SSBO/texel-buffer resolution) before handing off to the Image phase.
    #[expect(
        clippy::too_many_lines,
        reason = "prepares shader, cbufs, and SSBOs for a resident compute dispatch in one phase"
    )]
    pub(super) fn prepare_resident_compute_data(
        &mut self,
        snapshot: &KeplerComputeDispatchSnapshot,
        compute_sink: &mut VkKeplerComputeSink,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<PreparedComputeData, GpuExecError> {
        let target = self.compute_dummy_target;
        let timers_enabled = self.perf.timing_enabled();
        let shader = compute_sink.prepare_shader_for_resident(snapshot, bus, timers_enabled)?;
        let tr = &shader.3;
        self.ssbo_content_cache.sync_landed_ssbos(bus);
        let t_cb = timers_enabled.then(Instant::now);
        let mut cbufs = std::mem::take(&mut self.scratch_compute_cbufs);
        cbufs.clear();
        let mut cpu_read_cbuf_mask = 0u32;
        for ssbo in &tr.resources.ssbos {
            if let Some(bit) = 1u32.checked_shl(ssbo.cbuf_binding) {
                cpu_read_cbuf_mask |= bit;
            }
        }
        for tex in &tr.resources.textures_2d {
            let slot = tex.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
            if let Some(bit) = 1u32.checked_shl(slot) {
                cpu_read_cbuf_mask |= bit;
            }
        }
        for img in &tr.resources.storage_images {
            let slot = img.handle.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
            if let Some(bit) = 1u32.checked_shl(slot) {
                cpu_read_cbuf_mask |= bit;
            }
        }
        let mut resident_ubos: Vec<(u32, u64, u64, usize, u64)> = Vec::new();
        let mut cp_cb_read_bytes = 0u64;
        let mut cp_cb_hits = 0u64;
        let mut cp_cb_misses = 0u64;
        let mut cp_cb_dirty = 0u64;
        let cb_res = fetch_compute_cbufs_cached_into(
            &tr.resources,
            snapshot.bindless_cb_slot,
            &snapshot.qmd.constant_buffers,
            cpu_read_cbuf_mask,
            &mut self.ssbo_content_cache,
            Some(&self.dirty_surfaces),
            bus,
            &mut self.cbuf_read_cache,
            Some(compute_sink.zero_cbuf_counter_mut()),
            &mut cbufs,
            &mut resident_ubos,
            &mut cp_cb_read_bytes,
            &mut cp_cb_hits,
            &mut cp_cb_misses,
            &mut cp_cb_dirty,
        );
        if let Err(err) = cb_res {
            cbufs.clear();
            self.scratch_compute_cbufs = cbufs;
            return Err(err);
        }
        {
            let cp = compute_sink.perf_mut();
            cp.cbuf_read_bytes = cp.cbuf_read_bytes.saturating_add(cp_cb_read_bytes);
            cp.cbuf_hits = cp.cbuf_hits.saturating_add(cp_cb_hits);
            cp.cbuf_misses = cp.cbuf_misses.saturating_add(cp_cb_misses);
            cp.cbuf_dirty_bypasses = cp.cbuf_dirty_bypasses.saturating_add(cp_cb_dirty);
            if let Some(t) = t_cb {
                cp.cbuf_ns = cp
                    .cbuf_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
        }

        // Fetch SSBOs via the 3D sink's unified SsboContentCache (caching both RO and RW SSBOs).
        let t_ssbo = timers_enabled.then(Instant::now);
        let ssbo_acc = std::mem::take(&mut self.scratch_compute_ssbo_acc);
        let mut resident_rw_meta = std::mem::take(&mut self.scratch_compute_rw_meta);
        let limits = *compute_sink.compute_limits();
        let texels = buffer_images(&tr.resources.storage_images, &cbufs, snapshot, &limits, bus);
        let mut dispatch = DispatchSsbos {
            bindings: &tr.resources.ssbos,
            texels: &texels,
            texel_align: limits.texel_buffer_offset_align,
            cbufs: &cbufs,
            cta_thread_dim: snapshot.qmd.cta_thread_dim.map(u32::from),
            cta_raster_dim: snapshot
                .indirect_list_slot
                .is_none()
                .then_some(snapshot.qmd.cta_raster_dim),
            align: self
                .translate_config
                .device_caps
                .effective_ssbo_offset_align(),
        };
        let mut lookup = SsboLookup {
            cache: &mut self.ssbo_content_cache,
            dirty_surfaces: &self.dirty_surfaces,
            perf: &self.perf,
            last_err: compute_sink.last_vk_error_mut(),
        };
        let mut resolved = dispatch.resolve(&mut lookup, bus, ssbo_acc, &mut resident_rw_meta);
        let mut in_buffers = match &resolved {
            Ok((fetched, _)) => kept_bindings(&texels, dispatch.texel_align, fetched),
            Err(_) if texels.is_empty() => Some(Vec::new()),
            Err(_) => None,
        };
        if in_buffers.is_none() {
            dispatch.texels = &[];
            let acc = StageSsboAcc::default();
            resolved = dispatch.resolve(&mut lookup, bus, acc, &mut resident_rw_meta);
        }
        let in_buffers = in_buffers.take().unwrap_or_default();
        let (fetched_ssbos, probed_bytes) = match resolved {
            Ok(v) => v,
            Err(err) => {
                cbufs.clear();
                self.scratch_compute_cbufs = cbufs;
                resident_rw_meta.clear();
                self.scratch_compute_rw_meta = resident_rw_meta;
                if matches!(
                    err,
                    GpuExecError::UnsupportedOp {
                        op: "maxwell3d_ssbo_overlapping_writable_alias"
                    }
                ) {
                    compute_sink.note_resident_alias_reject(
                        compute_sink
                            .last_vk_error()
                            .unwrap_or("maxwell3d_ssbo_overlapping_writable_alias")
                            .to_owned(),
                    );
                }
                return Err(err);
            }
        };
        {
            let cp = compute_sink.perf_mut();
            for (_, b, wr) in &fetched_ssbos.ssbos {
                if *wr {
                    cp.ssbo_rw_bytes = cp.ssbo_rw_bytes.saturating_add(b.len() as u64);
                } else {
                    cp.ssbo_ro_bytes = cp.ssbo_ro_bytes.saturating_add(b.len() as u64);
                }
            }
            for g in &fetched_ssbos.shared_groups {
                if let Some(meta) = g.resident {
                    let g_dirty_len = meta.span_len.saturating_sub(meta.sub_offset);
                    if let Some(slot) = resident_rw_meta
                        .iter_mut()
                        .find(|m| m.0 == g.readback_binding)
                    {
                        *slot = (
                            g.readback_binding,
                            meta.entry_base,
                            meta.content_id,
                            meta.sub_offset,
                            g_dirty_len,
                            !g.dirty_spans.is_empty(),
                        );
                    } else {
                        resident_rw_meta.push((
                            g.readback_binding,
                            meta.entry_base,
                            meta.content_id,
                            meta.sub_offset,
                            g_dirty_len,
                            !g.dirty_spans.is_empty(),
                        ));
                    }
                }
                let g_len = g.resident.map_or(g.bytes.len(), |m| m.span_len) as u64;
                if g.writable {
                    cp.ssbo_rw_bytes = cp.ssbo_rw_bytes.saturating_add(g_len);
                } else {
                    cp.ssbo_ro_bytes = cp.ssbo_ro_bytes.saturating_add(g_len);
                }
            }
            if let Some(t) = t_ssbo {
                cp.ssbo_ns = cp
                    .ssbo_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
        }
        // Register exact writable SSBO subranges and drain pending SSBO updates in the Data phase.
        let op_seq = self.next_op_seq();
        let mut dirty_rw_targets = std::mem::take(&mut self.scratch_written_ranges);
        dirty_rw_targets.clear();
        for &(binding, ref sb, writable) in &fetched_ssbos.ssbos {
            if writable
                && sb.content_id != 0
                && sb.content_id != SCRATCH_SSBO_CONTENT_ID
                && let Some(&(_, entry_base, _, sub_offset, meta_dirty_len, write_bounded)) =
                    resident_rw_meta.iter().find(|m| m.0 == binding)
            {
                let dirty_len = meta_dirty_len.min(sb.len().saturating_sub(sub_offset));
                add_written_range_bounded(
                    &mut dirty_rw_targets,
                    entry_base,
                    sb.content_id,
                    (sb.offset as u64).saturating_add(sub_offset as u64),
                    dirty_len as u64,
                    write_bounded,
                );
            }
        }
        for g in &fetched_ssbos.shared_groups {
            if g.writable
                && let Some(meta) = g.resident
            {
                if g.dirty_spans.is_empty() {
                    let sub = u64::try_from(meta.sub_offset).unwrap_or(0);
                    let wr_off = meta.buf_offset.saturating_add(sub);
                    let wr_len = (meta.span_len as u64).saturating_sub(sub);
                    add_written_range_bounded(
                        &mut dirty_rw_targets,
                        meta.entry_base,
                        meta.content_id,
                        wr_off,
                        wr_len,
                        false,
                    );
                } else {
                    for &(rel_off, span_len) in &g.dirty_spans {
                        let wr_off = meta.buf_offset.saturating_add(rel_off as u64);
                        add_written_range_bounded(
                            &mut dirty_rw_targets,
                            meta.entry_base,
                            meta.content_id,
                            wr_off,
                            span_len as u64,
                            true,
                        );
                    }
                }
            }
        }
        let mut early_copies = Vec::new();
        let reg_res = if dirty_rw_targets.is_empty() {
            Ok(())
        } else {
            self.register_written_ssbos(&dirty_rw_targets, &mut early_copies, op_seq, bus)
        };
        self.scratch_written_ranges = dirty_rw_targets;
        if let Err(err) = reg_res {
            cbufs.clear();
            self.scratch_compute_cbufs = cbufs;
            resident_rw_meta.clear();
            self.scratch_compute_rw_meta = resident_rw_meta;
            return Err(err);
        }
        let ssbo_updates = self.ssbo_content_cache.take_pending_updates();
        let work_seqs = self.alloc_image_work_seqs();
        Ok(PreparedComputeData {
            target,
            op_seq,
            work_seqs,
            shader,
            cbufs,
            resident_ubos,
            fetched_ssbos,
            resident_rw_meta,
            in_buffers,
            ssbo_updates,
            early_copies,
            probed_bytes,
            timers_enabled,
        })
    }

    /// Runs the Data phase of a Maxwell 3D query/counter report: decides deferral, assigns
    /// `WorkSeq`, inserts into `DirtySsboIndex`, and marks/advances `HostMemory` producer ranges.
    /// Does not send any `WorkerMsg`.
    pub(super) fn prepare_zpass_report(
        &mut self,
        report: &Maxwell3dReportWrite,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<PreparedZPassReport, GpuExecError> {
        if self.config.residency_mode != GpuResidencyMode::Resident {
            return Ok(PreparedZPassReport::Immediate);
        }
        let addr = report.addr.get();
        let start = addr % PAGE_BYTES;
        let page_va = addr.saturating_sub(start);
        let end = start.saturating_add(u64::from(report.byte_len));
        if end > PAGE_BYTES {
            return Ok(PreparedZPassReport::Immediate);
        }
        let ep = bus.bus_epoch_snapshot(false);
        let gmmu_gen = ep.gmmu_raw;
        let host_epoch = ep.host_raw;
        let cur_dirty_surf_gen = self.dirty_surfaces.generation();
        let (frame, page, verified_surf_gen) = if let Some((cached_frame, cached_page, surf_gen)) =
            self.zpass_reports
                .lookup_cached_page(page_va, gmmu_gen, host_epoch)
        {
            (cached_frame, cached_page, surf_gen)
        } else {
            let phys = self.phys_range_cache.resolve_slice(
                GpuVAddr::new(page_va),
                ByteLen::new(PAGE_BYTES),
                &*bus,
            )?;
            let &[(frame, PAGE_BYTES)] = phys else {
                return Ok(PreparedZPassReport::Immediate);
            };
            let page = match report.value {
                Maxwell3dReportValue::ZPass(_) => self.zpass_reports.page_id((page_va, frame)),
                // Only waits when the page does: writing it at once would make this thread wait for
                // the draws that the reports beside it count.
                Maxwell3dReportValue::Known(_) => {
                    self.zpass_reports.known_page_id((page_va, frame))
                }
            };
            let Some(page) = page else {
                return Ok(PreparedZPassReport::Immediate);
            };
            self.zpass_reports.store_cached_page(
                page_va,
                frame,
                page,
                gmmu_gen,
                host_epoch,
                u64::MAX,
            );
            (frame, page, u64::MAX)
        };
        let must_be_there = matches!(report.value, Maxwell3dReportValue::Known(_));
        // Bytes the GPU wrote there before the report must reach memory first.
        if verified_surf_gen != cur_dirty_surf_gen {
            if self.dirty_surfaces.overlaps(&[(frame, PAGE_BYTES)]) {
                if self.perf.timing_enabled() {
                    self.perf
                        .d2i_data_on_dirty_surf
                        .fetch_add(1, Ordering::Relaxed);
                    self.perf
                        .d2i_any_bus_on_dirty_surf
                        .fetch_add(1, Ordering::Relaxed);
                }
                return Ok(PreparedZPassReport::Immediate);
            }
            self.zpass_reports
                .mark_verified_no_dirty_surface(page_va, cur_dirty_surf_gen);
        }
        let Ok(offset) = u16::try_from(start) else {
            return Ok(PreparedZPassReport::Immediate);
        };
        let work_seq = self.next_work_seq();
        let target = ZPassReportTarget {
            page,
            offset,
            byte_len: report.byte_len,
            write_seq: work_seq.get(),
            gpu_ticks: bus.gpu_ticks(),
        };
        let Some(added) = self.dirty_ssbos.try_insert_report(
            page,
            (page_va, frame),
            (start, end),
            work_seq.get(),
            must_be_there,
        ) else {
            return Ok(PreparedZPassReport::Immediate);
        };
        let producer = ssbo_producer_id(page);
        if added.is_new_record {
            if added.allow_whole_page {
                let exact = (frame.saturating_add(start), end.saturating_sub(start));
                let whole = bus.mark_report_page_or_exact(producer, frame, exact, work_seq)?;
                if whole {
                    self.dirty_ssbos.set_whole_page_report(page, true);
                    self.perf.zpass_whole_reg.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.perf.zpass_exact_watched.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                // Sibling reads/watches previously shared this 4 KiB page; keep bytes exact.
                bus.mark_gpu_image_producer_ranges(producer, added.new_phys.as_slice(), work_seq)?;
                self.perf.zpass_exact_banned.fetch_add(1, Ordering::Relaxed);
            }
            let _ = self.zpass_reports.should_advance_work_seq(
                page,
                true,
                false,
                self.dirty_ssbo_surface_overlap_gen,
            );
        } else {
            if added.whole_page_registered {
                self.perf.zpass_sub_whole.fetch_add(1, Ordering::Relaxed);
            } else {
                self.perf.zpass_sub_exact.fetch_add(1, Ordering::Relaxed);
            }
            if !added.whole_page_registered && !added.new_phys.is_empty() {
                // Newly written exact sub-report bytes must be marked as producer-owned so
                // HostMemory and sibling watches track them before work_seq advances.
                bus.mark_gpu_image_producer_ranges(producer, added.new_phys.as_slice(), work_seq)?;
            }
            if self.zpass_reports.should_advance_work_seq(
                page,
                false,
                added.landing.is_some(),
                self.dirty_ssbo_surface_overlap_gen,
            ) {
                if added.whole_page_registered {
                    let whole = [(frame, PAGE_BYTES)];
                    bus.advance_gpu_image_producer_work_seq(producer, &whole, work_seq)?;
                } else {
                    let owned;
                    let all: &[(u64, u64)] = if let Some(landing) = added.landing.as_deref() {
                        landing
                    } else {
                        owned = self.dirty_ssbos.exact_phys_ranges_of(page);
                        owned.as_deref().unwrap_or(&[])
                    };
                    let rest = others(all, added.new_phys.as_slice());
                    if !rest.is_empty() {
                        bus.advance_gpu_image_producer_work_seq(producer, &rest, work_seq)?;
                    }
                }
            }
        }
        Ok(PreparedZPassReport::Deferred(report.value, target))
    }
}
