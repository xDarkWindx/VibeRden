//! Sink tests by subject, with the fake buses and pushbuffer builders they share.
#![expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "sizes, offsets and colours of the scenes are small constants"
)]

mod buffers;
mod captures;
mod clear;
mod compute;
mod cpu_copies;
mod draw;
mod drawn_textures;
mod fixed_function;
mod hand_over;
mod heap;
mod layer_hand_over;
mod partly_mapped;
mod pointer_tables;
mod resident;
mod shaders;
mod state;
mod storage_images;
mod surfaces;
mod switch2;
mod textures;
mod written_ssbos;

use std::collections::BTreeMap;

use viberden_gpu_core::maxwell::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, GpuExecError, GpuMemoryBus, GpuMemoryReader,
    MAX_CONST_BUFFER_SLOTS, Maxwell3dBlendState, Maxwell3dDepthState, Maxwell3dDescriptorPool,
    Maxwell3dDrawSnapshot, Maxwell3dRenderTarget, Maxwell3dScissor as CoreScissor,
    Maxwell3dShaderProgramSnapshot, Maxwell3dSurfaceClip, Maxwell3dViewport as CoreViewport,
    Maxwell3dViewportSnapshot, Maxwell3dWindowOrigin, NUM_BIND_GROUP_STAGES, maxwell3d_reg,
};
use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_types::{ByteLen, GpuVAddr, WorkSeq};

const PRED_PT: u64 = 7 << 16;

fn enc_exit() -> u64 {
    (0xE300u64 << 48) | PRED_PT | 0x0F
}

fn enc_nop() -> u64 {
    (0x50B0u64 << 48) | PRED_PT
}

fn enc_bra(pred_idx: u8, negated: bool, rel_bytes: i32) -> u64 {
    let field = u64::from(pred_idx & 7) | (u64::from(negated) << 3);
    let imm24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
    (0xE240u64 << 48) | (imm24 << 20) | (field << 16) | 0x0F
}

fn enc_ald(dest: u8, byte_off: u16, size_code: u8) -> u64 {
    (0xEFD8u64 << 48)
        | (u64::from(size_code & 3) << 47)
        | (u64::from(byte_off & 0x3FF) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(dest)
}

fn enc_ast(src: u8, byte_off: u16, size_code: u8) -> u64 {
    (0xEFF0u64 << 48)
        | (u64::from(size_code & 3) << 47)
        | (u64::from(byte_off & 0x3FF) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(src)
}

fn enc_ipa(dest: u8, attr_word: u8) -> u64 {
    (0xE000u64 << 48) | (u64::from(attr_word) << 30) | PRED_PT | (255u64 << 8) | u64::from(dest)
}

fn enc_ldc_b32(dest: u8, binding: u8, byte_off: u16) -> u64 {
    (0xEF90u64 << 48)
        | (4u64 << 48)
        | (u64::from(binding & 0x1F) << 36)
        | (u64::from(byte_off) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(dest)
}

fn enc_texs_rgba_2d(dest_a: u8, dest_b: u8, reg_u: u8, reg_v: u8, cbuf_word_off: u16) -> u64 {
    (0xD000u64 << 48)
        | (1u64 << 59)
        | (1u64 << 53)
        | (4u64 << 50)
        | (u64::from(cbuf_word_off & 0x1FFF) << 36)
        | (u64::from(dest_b) << 28)
        | (u64::from(reg_v) << 20)
        | PRED_PT
        | (u64::from(reg_u) << 8)
        | u64::from(dest_a)
}

fn build_shader_stream(header: [u8; 80], insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::from(header);
    out.extend_from_slice(&pack_bundles(insns));
    out
}

#[derive(Default)]
struct SparseBus {
    mem: BTreeMap<u64, u8>,
    syncpoints: Vec<u32>,
    speculative_reads: u32,
}

impl SparseBus {
    fn map_zero(&mut self, va: u64, len: usize) {
        for i in 0..len {
            self.mem.insert(va.wrapping_add(i as u64), 0);
        }
    }

    fn write_bytes(&mut self, va: u64, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            self.mem.insert(va.wrapping_add(i as u64), b);
        }
    }

    fn write_words(&mut self, va: u64, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let off = u64::try_from(i).unwrap().wrapping_mul(4);
            self.write_bytes(va.wrapping_add(off), &w.to_le_bytes());
        }
    }

    fn read_bytes(&self, va: u64, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| *self.mem.get(&va.wrapping_add(i as u64)).unwrap())
            .collect()
    }
}

impl GpuMemoryReader for SparseBus {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        self.speculative_reads += u32::from(super::dirty_ssbo::SpeculativeRead::is_active());
        let len = ByteLen::new(dst.len() as u64);
        for (i, slot) in dst.iter_mut().enumerate() {
            let addr = gpu_va.get().wrapping_add(i as u64);
            *slot = *self
                .mem
                .get(&addr)
                .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
        }
        Ok(())
    }
}

impl GpuMemoryBus for SparseBus {
    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        let len = ByteLen::new(src.len() as u64);
        for (i, &b) in src.iter().enumerate() {
            let addr = gpu_va.get().wrapping_add(i as u64);
            let slot = self
                .mem
                .get_mut(&addr)
                .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
            *slot = b;
        }
        Ok(())
    }

    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        self.syncpoints.push(id);
        Ok(())
    }

    fn gpu_ticks(&self) -> u64 {
        1_000_000
    }
}

fn make_gpfifo_entry(addr: u64, word_count: usize) -> u64 {
    let lo = u32::try_from(addr & 0xFFFF_FFFC).unwrap();
    let hi = u32::try_from((addr >> 32) & 0xFF).unwrap();
    let len_bits = (u32::try_from(word_count).unwrap() & 0x001F_FFFF) << 10;
    u64::from(lo) | (u64::from(hi | len_bits) << 32)
}

fn push_one(words: &mut Vec<u32>, method: u16, arg: u32) {
    let hdr = (1u32 << 29) | (1u32 << 16) | u32::from(method);
    words.push(hdr);
    words.push(arg);
}

fn push_inc(words: &mut Vec<u32>, method: u16, args: &[u32]) {
    let count = u32::try_from(args.len()).unwrap();
    let hdr = (1u32 << 29) | (count << 16) | u32::from(method);
    words.push(hdr);
    words.extend_from_slice(args);
}

fn push_non_inc(words: &mut Vec<u32>, method: u16, args: &[u32]) {
    let count = u32::try_from(args.len()).unwrap();
    let hdr = (3u32 << 29) | (count << 16) | u32::from(method);
    words.push(hdr);
    words.extend_from_slice(args);
}

fn va_hi(va: u64) -> u32 {
    u32::try_from((va >> 32) & 0xFFFF_FFFF).unwrap()
}

fn va_lo(va: u64) -> u32 {
    u32::try_from(va & 0xFFFF_FFFF).unwrap()
}

fn encode_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_tic_a8b8g8r8(
    addr: u64,
    width: u32,
    height: u32,
    is_block_linear: bool,
    pitch_or_block_h: u32,
    tex_type: u32,
) -> [u32; 8] {
    // format=0x08 (A8B8G8R8), comp=[Unorm(2);4], swizzle=[R(2),G(3),B(4),A(5)]
    let w0 = 0x08u32
        | (2 << 7)
        | (2 << 10)
        | (2 << 13)
        | (2 << 16)
        | (2 << 19)
        | (3 << 22)
        | (4 << 25)
        | (5 << 28);
    let w1 = va_lo(addr);
    let hdr_ver = if is_block_linear { 3u32 } else { 2u32 };
    let w2 = (va_hi(addr) & 0xFFFF) | (hdr_ver << 21);
    let w3 = if is_block_linear {
        (pitch_or_block_h & 7) << 3
    } else {
        (pitch_or_block_h >> 5) & 0xFFFF
    };
    let w4 = (width.wrapping_sub(1) & 0xFFFF) | ((tex_type & 0xF) << 23);
    let w5 = (height.wrapping_sub(1) & 0xFFFF) | (1 << 31);
    [w0, w1, w2, w3, w4, w5, 0, 0]
}

fn make_tsc(wrap_u: u32, wrap_v: u32, mag: u32, min: u32) -> [u32; 8] {
    let w0 = (wrap_u & 7) | ((wrap_v & 7) << 3) | (2 << 6);
    let w1 = (mag & 3) | ((min & 3) << 4) | (1 << 6);
    [w0, w1, 0, 0, 0, 0, 0, 0]
}

fn encode_vertex_attrib(location: u8, stream: u8, offset: u16, size: u8, format: u8) -> u32 {
    let _ = location;
    u32::from(stream & 0x1F)
        | (u32::from(offset & 0x3FFF) << 7)
        | (u32::from(size & 0x3F) << 21)
        | (u32::from(format & 0x07) << 27)
}

fn push_bind_rt0(
    words: &mut Vec<u32>,
    addr: u64,
    width_or_pitch: u32,
    height: u32,
    format: u32,
    tile_mode: u32,
) {
    push_inc(
        words,
        maxwell3d_reg::RT_BASE,
        &[
            va_hi(addr),
            va_lo(addr),
            width_or_pitch,
            height,
            format,
            tile_mode,
            1,
        ],
    );
    push_one(words, maxwell3d_reg::RT_CONTROL, 1);
}

fn push_bind_viewport(words: &mut Vec<u32>, w: u32, h: u32) {
    let half_w = f32::from(u16::try_from(w).unwrap()) * 0.5;
    let half_h = f32::from(u16::try_from(h).unwrap()) * 0.5;
    push_inc(
        words,
        maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
        &[
            half_w.to_bits(),
            half_h.to_bits(),
            1.0f32.to_bits(),
            half_w.to_bits(),
            half_h.to_bits(),
            0.0f32.to_bits(),
        ],
    );
    push_inc(
        words,
        maxwell3d_reg::VIEWPORT_BASE,
        &[w << 16, h << 16, 0.0f32.to_bits(), 1.0f32.to_bits()],
    );
}

fn push_programs_and_vb(
    words: &mut Vec<u32>,
    prog_base: u64,
    vs_off: u32,
    fs_off: u32,
    vb_va: u64,
    vb_len: usize,
    stride: u32,
) {
    push_inc(
        words,
        maxwell3d_reg::PROGRAM_REGION_BASE,
        &[va_hi(prog_base), va_lo(prog_base)],
    );
    push_inc(words, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, vs_off]);
    push_inc(words, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, fs_off]);
    push_inc(
        words,
        maxwell3d_reg::VERTEX_STREAMS_BASE,
        &[(1 << 12) | stride, va_hi(vb_va), va_lo(vb_va)],
    );
    let vb_limit = vb_va
        .wrapping_add(u64::try_from(vb_len).unwrap())
        .wrapping_sub(1);
    push_inc(
        words,
        maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
        &[va_hi(vb_limit), va_lo(vb_limit)],
    );
}

fn bl_full_rect(width_bytes: u32, height: u32) -> BlockLinearSubrect {
    BlockLinearSubrect {
        surface: BlockLinearSurfaceDesc {
            width_bytes,
            height,
            depth: 1,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        origin_x_bytes: 0,
        origin_y: 0,
        origin_z: 0,
        extent_x_bytes: width_bytes,
        num_lines: height,
        pitch_linear: width_bytes,
        reverse_linear_rows: false,
    }
}

pub(super) fn sample_draw_snapshot(rt: Maxwell3dRenderTarget) -> Maxwell3dDrawSnapshot {
    Maxwell3dDrawSnapshot {
        mesh: None,
        rt0: Some(rt),
        render_targets: vec![Some(rt)],
        zeta: None,
        viewport: Maxwell3dViewportSnapshot {
            scale: [2.0, 2.0, 1.0],
            translate: [2.0, 2.0, 0.0],
            clip: CoreViewport {
                x: 0,
                width: 4,
                y: 0,
                height: 4,
                depth_near_bits: 0.0f32.to_bits(),
                depth_far_bits: 1.0f32.to_bits(),
                clip_control: viberden_gpu_core::Maxwell3dViewportClipControl::default(),
            },
        },
        viewport_swizzle_raw: 0x6420,
        attribute_skip_mask: [0; 8],
        viewport_scale_offset_enable: true,
        depth_mode_minus_one_to_one: false,
        scissor: CoreScissor {
            enabled: false,
            min_x: 0,
            max_x: 0,
            min_y: 0,
            max_y: 0,
        },
        depth_state: Maxwell3dDepthState {
            test_enable: false,
            write_enable: false,
            compare_func: 2,
            bounds_test_enable: false,
            bounds_min_bits: 0,
            bounds_max_bits: 1.0_f32.to_bits(),
        },
        alpha_test: viberden_gpu_core::maxwell::Maxwell3dAlphaTestState::default(),
        stencil_state: viberden_gpu_core::maxwell::Maxwell3dStencilState::default(),
        blend_state: Maxwell3dBlendState {
            enable: false,
            color_op: 1,
            src_color_factor: 2,
            dst_color_factor: 1,
            alpha_op: 1,
            src_alpha_factor: 2,
            dst_alpha_factor: 1,
            color_write_mask: 0x0F,
        },
        blend_states: [Maxwell3dBlendState {
            enable: false,
            color_op: 1,
            src_color_factor: 2,
            dst_color_factor: 1,
            alpha_op: 1,
            src_alpha_factor: 2,
            dst_alpha_factor: 1,
            color_write_mask: 0x0F,
        }; 8],
        blend_color_bits: [0; 4],
        vertex_program: Maxwell3dShaderProgramSnapshot {
            enabled: true,
            gpu_va: GpuVAddr::new(0x9000),
            offset: 0,
        },
        tcs_program: Maxwell3dShaderProgramSnapshot {
            enabled: false,
            gpu_va: GpuVAddr::ZERO,
            offset: 0,
        },
        tes_program: Maxwell3dShaderProgramSnapshot {
            enabled: false,
            gpu_va: GpuVAddr::ZERO,
            offset: 0,
        },
        gs_program: Maxwell3dShaderProgramSnapshot {
            enabled: false,
            gpu_va: GpuVAddr::ZERO,
            offset: 0,
        },
        fragment_program: Maxwell3dShaderProgramSnapshot {
            enabled: true,
            gpu_va: GpuVAddr::new(0xA000),
            offset: 0,
        },
        const_buffers: Box::new([[None; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES]),
        tic_pool: Maxwell3dDescriptorPool {
            address: GpuVAddr::ZERO,
            limit: 0,
        },
        tsc_pool: Maxwell3dDescriptorPool {
            address: GpuVAddr::ZERO,
            limit: 0,
        },
        vertex_streams: Vec::new(),
        vertex_attribs: Vec::new(),
        index_buffer: None,
        topology: 4,
        vertex_first: 0,
        vertex_count: 3,
        instance_count: 1,
        base_vertex: 0,
        base_instance: 0,
        draw_instance_offset: 0,
        cull_test_enable: false,
        front_face: 0x0901,
        cull_face: 0x0405,
        stencil_enable: false,
        color_mask_common: false,
        bindless_texture_cb_slot: 0,
        sampler_binding: 0,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: true,
        point_size_bits: 1.0_f32.to_bits(),
        point_size_program_enable: false,
        point_sprite_enable: false,
        point_sprite_origin_top: false,
        rasterize_enable: true,
        polygon_mode_front: 0x1B02,
        polygon_mode_back: 0x1B02,
        polygon_offset: viberden_gpu_core::maxwell::Maxwell3dPolygonOffsetState::default(),
        primitive_restart: viberden_gpu_core::maxwell::Maxwell3dPrimitiveRestartState::default(),
        patch_vertices: 0,
        logic_op: viberden_gpu_core::maxwell::Maxwell3dLogicOpState {
            enable: false,
            op: 0x1503,
        },
        mandated_early_z: false,
        user_clip_enable: 0,
        user_clip_op: 0,
        msaa_mode: viberden_gpu_core::Maxwell3dMsaaMode::Ms1x1,
        alpha_to_coverage: false,
        is_ampere_shader: false,
        native_root_tables: None,
        transform_feedback: None,
    }
}

fn enc_mov32i(dest: u8, imm: u32) -> u64 {
    (0x0100u64 << 48) | (u64::from(imm) << 20) | PRED_PT | (0x0Fu64 << 12) | u64::from(dest)
}

struct AliasingBus {
    inner: SparseBus,
    alias_va: u64,
    target_va: u64,
    alias_len: u64,
}

impl GpuMemoryReader for AliasingBus {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        let va = if gpu_va.get() >= self.alias_va
            && gpu_va.get() < self.alias_va.saturating_add(self.alias_len)
        {
            self.target_va
                .saturating_add(gpu_va.get().saturating_sub(self.alias_va))
        } else {
            gpu_va.get()
        };
        self.inner.read_gpu(GpuVAddr::new(va), dst)
    }
}

impl GpuMemoryBus for AliasingBus {
    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        self.inner.write_gpu(gpu_va, src)
    }
    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        self.inner.increment_syncpoint(id)
    }
    fn gpu_ticks(&self) -> u64 {
        self.inner.gpu_ticks()
    }
    fn resolve_backing_ranges(
        &self,
        gpu_va: GpuVAddr,
        len_bytes: u64,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        if gpu_va.get() >= self.alias_va
            && gpu_va.get() < self.alias_va.saturating_add(self.alias_len)
        {
            let phys = self
                .target_va
                .saturating_add(gpu_va.get().saturating_sub(self.alias_va));
            out.push((phys, len_bytes));
            return Ok(());
        }
        self.inner.resolve_backing_ranges(gpu_va, len_bytes, out)
    }
}

struct ResidentTestBus {
    inner: SparseBus,
    phys_offset: u64,
    /// Virtual pages whose physical page is not the one at `phys_offset`, from both sides.
    moved_pages: std::collections::HashMap<u64, u64>,
    pages_moved_from: std::collections::HashMap<u64, u64>,
    producer_ranges: std::collections::HashMap<u64, (Vec<(u64, u64)>, u64)>,
    /// The bytes that were marked at each position, as places with an end.
    marked_at: std::collections::HashMap<u64, Vec<(u64, u64)>>,
    mark_calls: u64,
    /// The mark that fails, counted from one.
    failing_mark: Option<u64>,
    /// What the guest writes right before the next mark.
    write_before_mark: Option<(u64, Vec<u8>)>,
    /// The surfaces on these physical bytes land when something at the address is read, as if the
    /// guest had asked for them on another thread.
    land_before_read: Option<(u64, super::VkMaxwell3dLandHandle, (u64, u64))>,
    land_calls: u64,
    rejected_land_calls: u64,
    write_epoch: u64,
    /// Counts new mappings as well, unlike the epochs of what stopped being mapped.
    mapping_gen: u64,
    /// Counts mappings that went away or changed.
    moved_mappings: u64,
    /// Physical memory that has another place since then, as `moved` at the addresses of the GPU.
    moved_physical: Option<(u64, u64)>,
    /// The only virtual addresses whose mapping moved, for who asks which.
    moved: Option<(u64, u64)>,
    /// Memory whose reads are counted.
    counted: std::ops::Range<u64>,
    counted_reads: u64,
    arm_calls: u64,
    /// Whether nobody may watch memory, so that no window of it is kept.
    refuses_watches: bool,
    /// What a CPU core stores right before the page is watched, which nobody hears of.
    store_before_watch: Option<(u64, Vec<u8>)>,
    /// Virtual addresses that nobody tells about when they are written.
    untold: std::ops::Range<u64>,
    /// Pages written through `cpu_write`; every other page is still at epoch 1.
    page_epochs: std::collections::HashMap<u64, u64>,
    /// Whether somebody who watches memory hears of writes, for each region of 2 MiB.
    is_watched: bool,
    region_epochs: std::collections::HashMap<u64, u64>,
}

impl ResidentTestBus {
    fn new(phys_offset: u64) -> Self {
        Self {
            inner: SparseBus::default(),
            phys_offset,
            moved_pages: std::collections::HashMap::new(),
            pages_moved_from: std::collections::HashMap::new(),
            producer_ranges: std::collections::HashMap::new(),
            marked_at: std::collections::HashMap::new(),
            mark_calls: 0,
            failing_mark: None,
            write_before_mark: None,
            land_before_read: None,
            land_calls: 0,
            rejected_land_calls: 0,
            write_epoch: 1,
            mapping_gen: 1,
            moved_mappings: 1,
            moved_physical: None,
            moved: None,
            counted: 0..0,
            counted_reads: 0,
            arm_calls: 0,
            refuses_watches: false,
            store_before_watch: None,
            untold: 0..0,
            page_epochs: std::collections::HashMap::new(),
            is_watched: false,
            region_epochs: std::collections::HashMap::new(),
        }
    }

    /// The number of the last write to a region of 2 MiB.
    fn region_epoch(&self, region: usize) -> u64 {
        let epoch = self.region_epochs.get(&(region as u64));
        epoch.copied().unwrap_or(1)
    }

    /// Puts the groups of `group` pages of these virtual addresses in physical memory from the last
    /// one to the first one.
    fn scatter(&mut self, va: u64, len: u64, group: u64) {
        let (first, groups) = (va / 4096, len / 4096 / group);
        for page in 0..groups * group {
            let moved = (groups - 1 - page / group) * group + page % group;
            let physical = self.phys_offset / 4096 + first + moved;
            self.moved_pages.insert(first + page, physical);
            self.pages_moved_from.insert(physical, first + page);
        }
    }

    /// Calls `each` with the part of every page of these physical addresses: its virtual address
    /// and its place among them.
    fn for_each_page(
        &self,
        phys: u64,
        len: usize,
        mut each: impl FnMut(u64, std::ops::Range<usize>),
    ) {
        let mut done = 0;
        while done < len {
            let at = phys + done as u64;
            let part = (4096 - usize::try_from(at % 4096).unwrap()).min(len - done);
            let va = match self.pages_moved_from.get(&(at / 4096)) {
                Some(page) => page * 4096 + at % 4096,
                None => at.saturating_sub(self.phys_offset),
            };
            each(va, done..done + part);
            done += part;
        }
    }

    /// Guest CPU write: unlike `inner.write_bytes`, it is visible to epoch-validated caches.
    fn cpu_write(&mut self, va: u64, bytes: &[u8]) {
        self.inner.write_bytes(va, bytes);
        self.note_change(va, bytes.len() as u64);
    }

    /// Takes back what was said of the pages of these bytes.
    fn note_change(&mut self, va: u64, len: u64) {
        self.write_epoch = self.write_epoch.saturating_add(1);
        for (page, _) in self.page_stamps(va, len) {
            self.page_epochs.insert(page.get(), self.write_epoch);
            (self.region_epochs).insert(page.get() >> 9, self.write_epoch);
        }
    }

    /// The physical pages of these virtual addresses with the epoch of each, in order.
    fn page_stamps(
        &self,
        va: u64,
        len: u64,
    ) -> Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)> {
        let last = va.saturating_add(len.saturating_sub(1));
        let mut stamps: Vec<_> = (va / 4096..=last / 4096)
            .map(|page| {
                let physical = page.saturating_add(self.phys_offset / 4096);
                let page = self.moved_pages.get(&page).copied().unwrap_or(physical);
                let epoch = self.page_epochs.get(&page).copied().unwrap_or(1);
                (
                    viberden_types::PageIndex::new(page),
                    viberden_types::ContentEpoch::new(epoch),
                )
            })
            .collect();
        stamps.sort_unstable();
        stamps
    }
}

impl GpuMemoryReader for ResidentTestBus {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        if self.counted.contains(&gpu_va.get()) {
            self.counted_reads += 1;
        }
        if let Some((_, handle, bytes)) =
            (self.land_before_read).take_if(|(at, ..)| *at == gpu_va.get())
        {
            assert_ne!(handle.land_overlapping_phys_ranges(&[bytes], self)?, 0);
        }
        self.inner.read_gpu(gpu_va, dst)
    }
}

impl GpuMemoryBus for ResidentTestBus {
    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        self.inner.write_gpu(gpu_va, src)?;
        self.note_change(gpu_va.get(), src.len() as u64);
        Ok(())
    }

    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        self.inner.increment_syncpoint(id)
    }

    fn gpu_ticks(&self) -> u64 {
        self.inner.gpu_ticks()
    }

    fn resolve_gpu_physical_ranges(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        if len.get() == 0 {
            return Ok(());
        }
        // The real bus fails on any unmapped byte; extent probes stop on that error.
        let end = gpu_va.get().saturating_add(len.get());
        let mapped = self.inner.mem.range(gpu_va.get()..end).count();
        if mapped as u64 != len.get() {
            return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
        }
        let mut at = gpu_va.get();
        while at < end {
            let next = (at / 4096 + 1).saturating_mul(4096).min(end);
            let physical = match self.moved_pages.get(&(at / 4096)) {
                Some(page) => page * 4096 + at % 4096,
                None => at.saturating_add(self.phys_offset),
            };
            match out.last_mut() {
                Some((start, len)) if *start + *len == physical => *len += next - at,
                _ => out.push((physical, next - at)),
            }
            at = next;
        }
        Ok(())
    }

    fn mark_gpu_image_producer_ranges(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
    ) -> Result<(), GpuExecError> {
        if let Some((va, bytes)) = self.write_before_mark.take() {
            self.cpu_write(va, &bytes);
        }
        self.mark_calls = self.mark_calls.saturating_add(1);
        if self.failing_mark == Some(self.mark_calls) {
            return Err(GpuExecError::InvalidSurface("mark_that_fails"));
        }
        // Like the real one, which could not tell which of two writes came last.
        let marked = self.marked_at.entry(work_seq.get()).or_default();
        let mut marks: Vec<(u64, u64)> = Vec::new();
        for &(at, len) in phys_ranges.iter().filter(|range| range.1 != 0) {
            crate::spans::merge(&mut marks, &[(at, at + len)]);
        }
        for &(start, end) in &marks {
            if marked.iter().any(|&(s, e)| s < end && start < e) {
                return Err(GpuExecError::InvalidSurface("marked_twice_at_one_position"));
            }
        }
        marked.extend(marks);
        let (held, last) = self.producer_ranges.entry(image_id).or_default();
        let new = phys_ranges.iter().filter(|range| !held.contains(range));
        let new: Vec<_> = new.copied().collect();
        held.extend(new);
        *last = work_seq.get();
        let mut parts = Vec::new();
        for &(phys, len) in phys_ranges {
            let len = usize::try_from(len).unwrap();
            self.for_each_page(phys, len, |va, part| parts.push((va, part.len() as u64)));
        }
        for (va, len) in parts {
            self.note_change(va, len);
        }
        Ok(())
    }

    /// It tells nobody to look again, so all these bytes must have a mark already, of any image.
    fn advance_gpu_image_producer_work_seq(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
    ) -> Result<(), GpuExecError> {
        for &(start, len) in phys_ranges {
            let marked = || self.producer_ranges.values().flat_map(|(held, _)| held);
            let mut at = start;
            while at < start + len {
                let covers = |&&(from, len): &&(u64, u64)| (from..from + len).contains(&at);
                let range = marked().find(covers);
                let &(from, len) = range.unwrap_or_else(|| panic!("{at:#x} has no mark"));
                at = from + len;
            }
        }
        self.mark_gpu_image_producer_ranges(image_id, phys_ranges, work_seq)
    }

    fn discard_gpu_image_producer(&mut self, image_id: u64) -> Result<(), GpuExecError> {
        self.producer_ranges.remove(&image_id);
        Ok(())
    }

    fn trim_gpu_image_producers_batch(
        &mut self,
        trims: &[(u64, &[(u64, u64)])],
    ) -> Result<(), GpuExecError> {
        for &(image_id, cut_ranges) in trims {
            if let Some((held, _)) = self.producer_ranges.get_mut(&image_id) {
                let next = crate::surface_bytes::subtract_ranges(held, cut_ranges);
                if next.is_empty() {
                    self.producer_ranges.remove(&image_id);
                } else {
                    *held = next;
                }
            }
        }
        Ok(())
    }

    /// Fails on bytes that an image still owes, like the real one.
    fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
        !self.owes_physical_range(phys, dst.len() as u64)
            && self.read_marked_physical_bytes(phys, dst)
    }

    fn owes_physical_range(&self, phys: u64, len: u64) -> bool {
        let end = phys.saturating_add(len);
        self.producer_ranges.values().any(|(ranges, _)| {
            ranges
                .iter()
                .any(|&(start, len)| start < end && phys < start.saturating_add(len))
        })
    }

    fn read_marked_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
        let mut there = 0;
        self.for_each_page(phys, dst.len(), |va, part| {
            let bytes = self.inner.mem.range(va..va + part.len() as u64);
            for (byte, (_, value)) in dst[part].iter_mut().zip(bytes) {
                *byte = *value;
                there += 1;
            }
        });
        there == dst.len()
    }

    fn land_gpu_image_producer_ranges(
        &mut self,
        image_id: u64,
        writes: &[(u64, &[u8])],
        still_current: bool,
    ) -> Result<bool, GpuExecError> {
        if !still_current {
            self.rejected_land_calls = self.rejected_land_calls.saturating_add(1);
            return Ok(false);
        }
        self.land_calls = self.land_calls.saturating_add(1);
        for &(phys_addr, bytes) in writes {
            let mut parts = Vec::new();
            self.for_each_page(phys_addr, bytes.len(), |va, part| parts.push((va, part)));
            for (va, part) in parts {
                self.cpu_write(va, &bytes[part]);
            }
        }
        let _ = self.producer_ranges.remove(&image_id);
        Ok(true)
    }

    fn global_write_epoch(&self) -> Option<u64> {
        Some(self.write_epoch)
    }

    fn gmmu_mapping_generation(&self) -> Option<u64> {
        // Mappings that go away count, too.
        Some(self.mapping_gen + self.moved_mappings)
    }

    fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
        Some((self.moved_mappings, 1))
    }

    fn invalidated_ranges_since(
        &self,
        _prev_gmmu_inval: u64,
        _prev_host_inval: u64,
        out_gpu_vas: &mut Vec<(u64, u64)>,
        out_phys: &mut Vec<(u64, u64)>,
    ) -> bool {
        out_gpu_vas.extend(self.moved);
        out_phys.extend(self.moved_physical);
        self.moved.is_some() || self.moved_physical.is_some()
    }

    fn dma_segment(&self, va: GpuVAddr, len: usize) -> Option<(usize, bool)> {
        let is_mapped = |at: usize| {
            let at = va.get().saturating_add(at as u64);
            self.inner.mem.contains_key(&at)
        };
        let first = is_mapped(0);
        let same = (1..len).take_while(|&at| is_mapped(at) == first).count();
        Some((same + 1, first))
    }

    fn region_write_epoch_for_gpu_range(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
        let resolved = self.resolve_gpu_physical_ranges(gpu_va, len, &mut Vec::new());
        let told = !self.untold.contains(&gpu_va.get());
        resolved.ok().filter(|()| told).map(|()| self.write_epoch)
    }

    /// All memory is one region unless it is watched, so the sink has to ask for the pages after
    /// any write.
    fn physical_region_write_epoch(&self, region: usize) -> Option<u64> {
        Some(if self.is_watched {
            self.region_epoch(region)
        } else {
            self.write_epoch
        })
    }

    /// Every page that was written counts as one that was watched.
    fn armed_invalidation_epoch(&self) -> Option<u64> {
        self.is_watched.then_some(self.write_epoch)
    }

    fn physical_region_armed_invalidation_epoch(&self, region: usize) -> Option<u64> {
        self.is_watched.then(|| self.region_epoch(region))
    }

    fn arm_ro_gpu_range(
        &mut self,
        gpu_va: GpuVAddr,
        len: ByteLen,
    ) -> Result<Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>, GpuExecError>
    {
        self.arm_calls += 1;
        if self.refuses_watches {
            return Ok(None);
        }
        let watched = gpu_va.get()..gpu_va.get() + len.get();
        if let Some((at, bytes)) = (self.store_before_watch).take_if(|(at, _)| watched.contains(at))
        {
            self.inner.write_bytes(at, &bytes);
        }
        self.resolve_gpu_physical_ranges(gpu_va, len, &mut Vec::new())?;
        Ok(Some(self.page_stamps(gpu_va.get(), len.get())))
    }

    fn validate_gpu_page_epochs_for_range(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
    ) -> bool {
        self.page_stamps(gpu_va.get(), len.get()) == stamps
    }

    fn validate_gpu_page_epochs(
        &self,
        stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
    ) -> bool {
        stamps.iter().all(|&(page, epoch)| {
            let now = self.page_epochs.get(&page.get()).copied().unwrap_or(1);
            now == epoch.get()
        })
    }

    fn find_dirty_gpu_pages(
        &self,
        stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        out_dirty: &mut Vec<viberden_types::PageIndex>,
    ) -> bool {
        let changed = stamps
            .iter()
            .filter(|&&stamp| !self.validate_gpu_page_epochs(&[stamp]));
        out_dirty.extend(changed.map(|&(page, _)| page));
        true
    }
}
