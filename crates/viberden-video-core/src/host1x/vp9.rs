//! Tegra X1 NVDEC VP9 uncompressed + compressed header synthesizer (`Vibeden/codecs/vp9.cpp`).
//!
//! Pure Layer 1 (`#![forbid(unsafe_code)]`). Reconstructs valid VP9 frame packets from Tegra's
//! hardware `PictureInfo` (`0x100` bytes) and `EntropyProbs` (`0xEA0` bytes) buffers so standard
//! libavcodec VP9 decoding produces exact frames.

use super::nvdec::{FrameOffsets, read_i16_le, read_u32_le, reg};
use super::{Host1xMemory, Host1xVideoError, MAX_NVDEC_BITSTREAM_BYTES};

const VP9_PIC_INFO_BYTES: usize = 0x100;
const VP9_ENTROPY_BYTES: usize = 0xEA0;
const DIFF_UPDATE_PROBABILITY: i32 = 252;
const FRAME_SYNC_CODE: u32 = 0x49_8342;

const FLAG_IS_KEY_FRAME: u32 = 1 << 0;
const FLAG_ERROR_RESILIENT_MODE: u32 = 1 << 3;
const FLAG_LAST_SHOW_FRAME: u32 = 1 << 4;
const FLAG_INTRA_ONLY: u32 = 1 << 5;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Vp9EntropyProbs {
    y_mode_prob: [u8; 36],
    partition_prob: [u8; 64],
    coef_probs: [u8; 1728],
    switchable_interp_prob: [u8; 8],
    inter_mode_prob: [u8; 28],
    intra_inter_prob: [u8; 4],
    comp_inter_prob: [u8; 5],
    single_ref_prob: [u8; 10],
    comp_ref_prob: [u8; 5],
    tx_32x32_prob: [u8; 6],
    tx_16x16_prob: [u8; 4],
    tx_8x8_prob: [u8; 2],
    skip_probs: [u8; 3],
    joints: [u8; 3],
    sign: [u8; 2],
    classes: [u8; 20],
    class_0: [u8; 2],
    prob_bits: [u8; 20],
    class_0_fr: [u8; 12],
    fr: [u8; 6],
    class_0_hp: [u8; 2],
    high_precision: [u8; 2],
}

impl Default for Vp9EntropyProbs {
    fn default() -> Self {
        DEFAULT_PROBS.clone()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent VP9 bitstream flags"
)]
struct Vp9Segmentation {
    enabled: bool,
    update_map: bool,
    temporal_update: bool,
    abs_delta: bool,
    feature_enabled: [[u8; 4]; 8],
    feature_data: [[i16; 4]; 8],
    tree_probs: [u8; 7],
    pred_probs: [u8; 3],
}

#[derive(Debug, Clone, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent VP9 bitstream flags"
)]
struct Vp9PictureInfo {
    frame_offsets: [u64; 4],
    ref_frame_sign_bias: [i8; 4],
    base_q_index: u8,
    y_dc_delta_q: u8,
    uv_dc_delta_q: u8,
    uv_ac_delta_q: u8,
    transform_mode: u8,
    interp_filter: u8,
    reference_mode: u8,
    log2_tile_cols: u8,
    log2_tile_rows: u8,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
    entropy: Vp9EntropyProbs,
    width: i16,
    height: i16,
    first_level: u8,
    sharpness_level: u8,
    is_key_frame: bool,
    intra_only: bool,
    error_resilient_mode: bool,
    last_frame_shown: bool,
    show_frame: bool,
    lossless: bool,
    allow_high_precision_mv: bool,
    segmentation: Vp9Segmentation,
    mode_ref_delta_enabled: bool,
}

#[derive(Debug, Clone, Default)]
struct Vp9FrameContainer {
    info: Vp9PictureInfo,
    bitstream: Vec<u8>,
}

/// Stateful per-channel VP9 header composer matching Tegra NVDEC semantics.
#[derive(Debug)]
pub(crate) struct Vp9Composer {
    next_frame: Vp9FrameContainer,
    prev_frame_probs: Vp9EntropyProbs,
    frame_ctxs: [Vp9EntropyProbs; 4],
    loop_filter_ref_deltas: [i8; 4],
    loop_filter_mode_deltas: [i8; 2],
    last_segmentation: Vp9Segmentation,
    swap_ref_indices: bool,
}

impl Default for Vp9Composer {
    fn default() -> Self {
        Self {
            next_frame: Vp9FrameContainer::default(),
            prev_frame_probs: DEFAULT_PROBS.clone(),
            frame_ctxs: [
                DEFAULT_PROBS.clone(),
                DEFAULT_PROBS.clone(),
                DEFAULT_PROBS.clone(),
                DEFAULT_PROBS.clone(),
            ],
            loop_filter_ref_deltas: [0; 4],
            loop_filter_mode_deltas: [0; 2],
            last_segmentation: Vp9Segmentation::default(),
            swap_ref_indices: false,
        }
    }
}

impl Vp9Composer {
    pub(crate) fn compose(
        &mut self,
        pic_info_addr: u64,
        bitstream_addr: u64,
        prob_tab_addr: u64,
        luma_addrs: &[u64; reg::SURFACE_LUMA_COUNT],
        mem: &dyn Host1xMemory,
        out: &mut Vec<u8>,
    ) -> Result<FrameOffsets, Host1xVideoError> {
        let mut current = Self::read_current_frame(
            pic_info_addr,
            bitstream_addr,
            prob_tab_addr,
            luma_addrs,
            mem,
        )?;

        // 1-frame lookahead determines `show_frame` and `refresh_frame_flags` from the next frame.
        if self.next_frame.bitstream.is_empty() {
            self.next_frame = current.clone();
        } else {
            let incoming = current;
            self.next_frame.info.show_frame = incoming.info.last_frame_shown;
            current = std::mem::replace(&mut self.next_frame, incoming);
        }

        let was_hidden = !current.info.show_frame;
        let current_luma = current.info.frame_offsets[3];
        let mut uncomp_writer = self.compose_uncompressed_header(&mut current.info);
        let compressed_header = self.compose_compressed_header(&current.info);

        uncomp_writer.write_u(u32::try_from(compressed_header.len()).unwrap_or(0), 16);
        uncomp_writer.flush();
        let uncomp = uncomp_writer.into_bytes();

        out.clear();
        out.reserve(
            uncomp
                .len()
                .saturating_add(compressed_header.len())
                .saturating_add(current.bitstream.len()),
        );
        out.extend_from_slice(&uncomp);
        out.extend_from_slice(&compressed_header);
        out.extend_from_slice(&current.bitstream);

        Ok(FrameOffsets {
            luma: current_luma,
            luma_bottom: 0,
            interlaced: false,
            hidden: was_hidden,
        })
    }

    fn read_current_frame(
        pic_info_addr: u64,
        bitstream_addr: u64,
        prob_tab_addr: u64,
        luma_addrs: &[u64; reg::SURFACE_LUMA_COUNT],
        mem: &dyn Host1xMemory,
    ) -> Result<Vp9FrameContainer, Host1xVideoError> {
        let mut raw = [0u8; VP9_PIC_INFO_BYTES];
        mem.read_bytes(pic_info_addr, &mut raw)?;

        let bitstream_size = usize::try_from(read_u32_le(&raw, 0x30)).unwrap_or(usize::MAX);
        if bitstream_size > MAX_NVDEC_BITSTREAM_BYTES {
            return Err(Host1xVideoError::DecodeFailed(format!(
                "VP9 bitstream_size {bitstream_size} exceeds cap"
            )));
        }

        let mut entropy_raw = [0u8; VP9_ENTROPY_BYTES];
        mem.read_bytes(prob_tab_addr, &mut entropy_raw)?;
        let (entropy, tree_probs, pred_probs) = parse_entropy_probs(&entropy_raw);

        let flags = read_u32_le(&raw, 0x68);
        let mut seg = Vp9Segmentation {
            enabled: raw.get(0x80).copied().unwrap_or(0) != 0,
            update_map: raw.get(0x81).copied().unwrap_or(0) != 0,
            temporal_update: raw.get(0x82).copied().unwrap_or(0) != 0,
            abs_delta: raw.get(0x83).copied().unwrap_or(0) != 0,
            feature_enabled: [[0; 4]; 8],
            feature_data: [[0; 4]; 8],
            tree_probs,
            pred_probs,
        };
        for (i, row) in seg.feature_enabled.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let off = 0x84usize
                    .saturating_add(i.saturating_mul(4))
                    .saturating_add(j);
                *cell = raw.get(off).copied().unwrap_or(0);
            }
        }
        for (i, row) in seg.feature_data.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let off = 0xA4usize
                    .saturating_add(i.saturating_mul(8))
                    .saturating_add(j.saturating_mul(2));
                *cell = read_i16_le(&raw, off);
            }
        }

        let ref_frame_sign_bias = [
            raw.get(0x6C).copied().unwrap_or(0).cast_signed(),
            raw.get(0x6D).copied().unwrap_or(0).cast_signed(),
            raw.get(0x6E).copied().unwrap_or(0).cast_signed(),
            raw.get(0x6F).copied().unwrap_or(0).cast_signed(),
        ];
        let ref_deltas = [
            raw.get(0xE5).copied().unwrap_or(0).cast_signed(),
            raw.get(0xE6).copied().unwrap_or(0).cast_signed(),
            raw.get(0xE7).copied().unwrap_or(0).cast_signed(),
            raw.get(0xE8).copied().unwrap_or(0).cast_signed(),
        ];
        let mode_deltas = [
            raw.get(0xE9).copied().unwrap_or(0).cast_signed(),
            raw.get(0xEA).copied().unwrap_or(0).cast_signed(),
        ];
        let frame_offsets = [
            luma_addrs.first().copied().unwrap_or(0),
            luma_addrs.get(1).copied().unwrap_or(0),
            luma_addrs.get(2).copied().unwrap_or(0),
            luma_addrs.get(3).copied().unwrap_or(0),
        ];

        let info = Vp9PictureInfo {
            frame_offsets,
            ref_frame_sign_bias,
            base_q_index: raw.get(0x72).copied().unwrap_or(0),
            y_dc_delta_q: raw.get(0x73).copied().unwrap_or(0),
            uv_ac_delta_q: raw.get(0x74).copied().unwrap_or(0),
            uv_dc_delta_q: raw.get(0x75).copied().unwrap_or(0),
            lossless: raw.get(0x76).copied().unwrap_or(0) != 0,
            transform_mode: raw.get(0x77).copied().unwrap_or(0),
            allow_high_precision_mv: raw.get(0x78).copied().unwrap_or(0) != 0,
            interp_filter: raw.get(0x79).copied().unwrap_or(0),
            reference_mode: raw.get(0x7A).copied().unwrap_or(0),
            log2_tile_cols: raw.get(0x7E).copied().unwrap_or(0),
            log2_tile_rows: raw.get(0x7F).copied().unwrap_or(0),
            ref_deltas,
            mode_deltas,
            entropy,
            width: read_i16_le(&raw, 0x60),
            height: read_i16_le(&raw, 0x62),
            first_level: raw.get(0x70).copied().unwrap_or(0),
            sharpness_level: raw.get(0x71).copied().unwrap_or(0),
            is_key_frame: (flags & FLAG_IS_KEY_FRAME) != 0,
            intra_only: (flags & FLAG_INTRA_ONLY) != 0,
            error_resilient_mode: (flags & FLAG_ERROR_RESILIENT_MODE) != 0,
            last_frame_shown: (flags & FLAG_LAST_SHOW_FRAME) != 0,
            show_frame: true,
            segmentation: seg,
            mode_ref_delta_enabled: raw.get(0xE4).copied().unwrap_or(0) != 0,
        };

        let mut bitstream = vec![0u8; bitstream_size];
        if bitstream_size > 0 {
            mem.read_bytes(bitstream_addr, &mut bitstream)?;
        }
        Ok(Vp9FrameContainer { info, bitstream })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "writes the header field by field in bitstream order"
    )]
    fn compose_uncompressed_header(&mut self, info: &mut Vp9PictureInfo) -> VpxBitStreamWriter {
        let mut w = VpxBitStreamWriter::new();
        w.write_u(2, 2); // frame_marker
        w.write_u(0, 2); // profile 0
        w.write_bit(false); // show_existing_frame
        w.write_bit(!info.is_key_frame); // frame_type
        w.write_bit(info.show_frame);
        w.write_bit(info.error_resilient_mode);

        let width_u32 = u32::try_from(info.width.max(1)).unwrap_or(1);
        let height_u32 = u32::try_from(info.height.max(1)).unwrap_or(1);

        if info.is_key_frame {
            w.write_u(FRAME_SYNC_CODE, 24);
            w.write_u(0, 3); // color_space
            w.write_u(0, 1); // color_range
            w.write_u(width_u32.saturating_sub(1), 16);
            w.write_u(height_u32.saturating_sub(1), 16);
            w.write_bit(false); // render_and_frame_size_different

            self.prev_frame_probs = DEFAULT_PROBS.clone();
            self.swap_ref_indices = false;
            self.loop_filter_ref_deltas = [0; 4];
            self.loop_filter_mode_deltas = [0; 2];
            for ctx in &mut self.frame_ctxs {
                *ctx = DEFAULT_PROBS.clone();
            }
            info.intra_only = true;
        } else {
            if info.show_frame {
                info.intra_only = false;
            } else {
                w.write_bit(info.intra_only);
            }
            if !info.error_resilient_mode {
                w.write_u(0, 2); // reset_frame_context
            }
            let curr_offsets = info.frame_offsets;
            let next_offsets = self.next_frame.info.frame_offsets;
            let ref_frames_different = curr_offsets[1] != curr_offsets[2];
            let next_references_swap =
                (next_offsets[1] == curr_offsets[2]) || (next_offsets[2] == curr_offsets[1]);
            let needs_ref_swap = ref_frames_different && next_references_swap;
            if needs_ref_swap {
                self.swap_ref_indices = !self.swap_ref_indices;
            }
            let mut refresh_flags = 0u32;
            for idx in 0..3usize {
                if curr_offsets[3] == next_offsets.get(idx).copied().unwrap_or(0) {
                    refresh_flags |= 1u32 << idx;
                }
            }
            if self.swap_ref_indices {
                let golden = (refresh_flags >> 1) & 1;
                let alt = (refresh_flags >> 2) & 1;
                refresh_flags = (refresh_flags & !0b110) | (alt << 1) | (golden << 2);
            }
            if info.intra_only {
                w.write_u(FRAME_SYNC_CODE, 24);
                w.write_u(refresh_flags, 8);
                w.write_u(width_u32.saturating_sub(1), 16);
                w.write_u(height_u32.saturating_sub(1), 16);
                w.write_bit(false);
            } else {
                let swap_indices = needs_ref_swap ^ self.swap_ref_indices;
                let ref_frame_index: [u32; 3] = if swap_indices { [0, 2, 1] } else { [0, 1, 2] };
                w.write_u(refresh_flags, 8);
                for (i, &ref_idx) in ref_frame_index.iter().enumerate() {
                    w.write_u(ref_idx, 3);
                    let bias = info
                        .ref_frame_sign_bias
                        .get(i.saturating_add(1))
                        .copied()
                        .unwrap_or(0);
                    w.write_u(u32::from(bias.cast_unsigned()), 1);
                }
                w.write_bit(true); // frame_size_with_refs
                w.write_bit(false); // render_and_frame_size_different
                w.write_bit(info.allow_high_precision_mv);
                w.write_bit(info.interp_filter == 4);
                if info.interp_filter != 4 {
                    w.write_u(u32::from(info.interp_filter), 2);
                }
            }
        }

        if !info.error_resilient_mode {
            w.write_bit(true); // refresh_frame_context
            w.write_bit(true); // frame_parallel_decoding_mode
        }

        let frame_ctx_idx: usize = usize::from(!info.show_frame);
        w.write_u(u32::try_from(frame_ctx_idx).unwrap_or(0), 2);
        if let Some(ctx) = self.frame_ctxs.get_mut(frame_ctx_idx) {
            self.prev_frame_probs = ctx.clone();
            *ctx = info.entropy.clone();
        }

        w.write_u(u32::from(info.first_level), 6);
        w.write_u(u32::from(info.sharpness_level), 3);
        w.write_bit(info.mode_ref_delta_enabled);
        if info.mode_ref_delta_enabled {
            let mut update_ref = [false; 4];
            let mut update_mode = [false; 2];
            let mut any_delta = false;
            for ((upd, &old), &new_v) in update_ref
                .iter_mut()
                .zip(self.loop_filter_ref_deltas.iter())
                .zip(info.ref_deltas.iter())
            {
                let diff = old != new_v;
                *upd = diff;
                any_delta |= diff;
            }
            for ((upd, &old), &new_v) in update_mode
                .iter_mut()
                .zip(self.loop_filter_mode_deltas.iter())
                .zip(info.mode_deltas.iter())
            {
                let diff = old != new_v;
                *upd = diff;
                any_delta |= diff;
            }
            w.write_bit(any_delta);
            if any_delta {
                for (&upd, &val) in update_ref.iter().zip(info.ref_deltas.iter()) {
                    w.write_bit(upd);
                    if upd {
                        w.write_s(i32::from(val), 6);
                    }
                }
                for (&upd, &val) in update_mode.iter().zip(info.mode_deltas.iter()) {
                    w.write_bit(upd);
                    if upd {
                        w.write_s(i32::from(val), 6);
                    }
                }
                self.loop_filter_ref_deltas = info.ref_deltas;
                self.loop_filter_mode_deltas = info.mode_deltas;
            }
        }

        w.write_u(u32::from(info.base_q_index), 8);
        w.write_delta_q(u32::from(info.y_dc_delta_q));
        w.write_delta_q(u32::from(info.uv_dc_delta_q));
        w.write_delta_q(u32::from(info.uv_ac_delta_q));

        self.write_segmentation(&mut w, &info.segmentation);

        let min_log2 = calc_min_log2_tile_cols(i32::from(info.width));
        let max_log2 = calc_max_log2_tile_cols(i32::from(info.width));
        let cols_log2 = i32::from(info.log2_tile_cols);
        let diff = u32::try_from(cols_log2.saturating_sub(min_log2).clamp(0, 16)).unwrap_or(0);
        let inc_mask = (1u32 << diff).saturating_sub(1);
        if cols_log2 < max_log2 {
            w.write_u(inc_mask << 1, diff.saturating_add(1));
        } else {
            w.write_u(inc_mask, diff);
        }

        let tile_rows_nz = info.log2_tile_rows != 0;
        w.write_bit(tile_rows_nz);
        if tile_rows_nz {
            w.write_bit(info.log2_tile_rows > 1);
        }
        w
    }

    fn write_segmentation(&mut self, w: &mut VpxBitStreamWriter, seg: &Vp9Segmentation) {
        w.write_bit(seg.enabled);
        if !seg.enabled {
            return;
        }
        w.write_bit(seg.update_map);
        if seg.update_map {
            for &prob in &seg.tree_probs {
                let coded = prob != 255;
                w.write_bit(coded);
                if coded {
                    w.write_u(u32::from(prob), 8);
                }
            }
            w.write_bit(seg.temporal_update);
            if seg.temporal_update {
                for &prob in &seg.pred_probs {
                    let coded = prob != 255;
                    w.write_bit(coded);
                    if coded {
                        w.write_u(u32::from(prob), 8);
                    }
                }
            }
        }
        if self.last_segmentation.enabled == seg.enabled
            && self.last_segmentation.update_map == seg.update_map
            && self.last_segmentation.temporal_update == seg.temporal_update
            && self.last_segmentation.abs_delta == seg.abs_delta
            && self.last_segmentation.feature_enabled == seg.feature_enabled
            && self.last_segmentation.feature_data == seg.feature_data
        {
            w.write_bit(false);
            return;
        }
        self.last_segmentation = seg.clone();
        w.write_bit(true);
        w.write_bit(seg.abs_delta);
        for (en_row, data_row) in seg.feature_enabled.iter().zip(seg.feature_data.iter()) {
            let q_en = en_row[0] != 0;
            w.write_bit(q_en);
            if q_en {
                w.write_s(i32::from(data_row[0]), 8);
            }
            let lf_en = en_row[1] != 0;
            w.write_bit(lf_en);
            if lf_en {
                w.write_s(i32::from(data_row[1]), 6);
            }
            let ref_en = en_row[2] != 0;
            w.write_bit(ref_en);
            if ref_en {
                w.write_u(u32::try_from(data_row[2].max(0)).unwrap_or(0), 2);
            }
            let skip_en = en_row[3] != 0;
            w.write_bit(skip_en);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "writes the header field by field in bitstream order"
    )]
    fn compose_compressed_header(&mut self, info: &Vp9PictureInfo) -> Vec<u8> {
        let mut w = VpxRangeEncoder::new();
        let update_probs = !info.is_key_frame && info.show_frame;
        if !info.lossless {
            if info.transform_mode >= 3 {
                w.write_bits(3, 2);
                w.write_bool(info.transform_mode == 4);
            } else {
                w.write_bits(i32::from(info.transform_mode), 2);
            }
        }
        if info.transform_mode == 4 {
            write_prob_slice(
                &mut w,
                &info.entropy.tx_8x8_prob,
                &self.prev_frame_probs.tx_8x8_prob,
            );
            write_prob_slice(
                &mut w,
                &info.entropy.tx_16x16_prob,
                &self.prev_frame_probs.tx_16x16_prob,
            );
            write_prob_slice(
                &mut w,
                &info.entropy.tx_32x32_prob,
                &self.prev_frame_probs.tx_32x32_prob,
            );
            if update_probs {
                self.prev_frame_probs.tx_8x8_prob = info.entropy.tx_8x8_prob;
                self.prev_frame_probs.tx_16x16_prob = info.entropy.tx_16x16_prob;
                self.prev_frame_probs.tx_32x32_prob = info.entropy.tx_32x32_prob;
            }
        }
        write_coef_prob_update(
            &mut w,
            usize::from(info.transform_mode),
            &info.entropy.coef_probs,
            &self.prev_frame_probs.coef_probs,
        );
        write_prob_slice(
            &mut w,
            &info.entropy.skip_probs,
            &self.prev_frame_probs.skip_probs,
        );
        if update_probs {
            self.prev_frame_probs.coef_probs = info.entropy.coef_probs;
            self.prev_frame_probs.skip_probs = info.entropy.skip_probs;
        }

        if !info.intra_only {
            write_prob_aligned4(
                &mut w,
                &info.entropy.inter_mode_prob,
                &self.prev_frame_probs.inter_mode_prob,
            );
            if info.interp_filter == 4 {
                write_prob_slice(
                    &mut w,
                    &info.entropy.switchable_interp_prob,
                    &self.prev_frame_probs.switchable_interp_prob,
                );
                if update_probs {
                    self.prev_frame_probs.switchable_interp_prob =
                        info.entropy.switchable_interp_prob;
                }
            }
            write_prob_slice(
                &mut w,
                &info.entropy.intra_inter_prob,
                &self.prev_frame_probs.intra_inter_prob,
            );
            if (info.ref_frame_sign_bias[1] & 1) != (info.ref_frame_sign_bias[2] & 1)
                || (info.ref_frame_sign_bias[1] & 1) != (info.ref_frame_sign_bias[3] & 1)
            {
                if info.reference_mode >= 1 {
                    w.write_bits(1, 1);
                    w.write_bool(info.reference_mode == 2);
                } else {
                    w.write_bits(0, 1);
                }
            }
            if info.reference_mode == 2 {
                write_prob_slice(
                    &mut w,
                    &info.entropy.comp_inter_prob,
                    &self.prev_frame_probs.comp_inter_prob,
                );
                if update_probs {
                    self.prev_frame_probs.comp_inter_prob = info.entropy.comp_inter_prob;
                }
            }
            if info.reference_mode != 1 {
                write_prob_slice(
                    &mut w,
                    &info.entropy.single_ref_prob,
                    &self.prev_frame_probs.single_ref_prob,
                );
                if update_probs {
                    self.prev_frame_probs.single_ref_prob = info.entropy.single_ref_prob;
                }
            }
            if info.reference_mode != 0 {
                write_prob_slice(
                    &mut w,
                    &info.entropy.comp_ref_prob,
                    &self.prev_frame_probs.comp_ref_prob,
                );
                if update_probs {
                    self.prev_frame_probs.comp_ref_prob = info.entropy.comp_ref_prob;
                }
            }
            write_prob_slice(
                &mut w,
                &info.entropy.y_mode_prob,
                &self.prev_frame_probs.y_mode_prob,
            );
            write_prob_aligned4(
                &mut w,
                &info.entropy.partition_prob,
                &self.prev_frame_probs.partition_prob,
            );
            for (&n, &o) in info
                .entropy
                .joints
                .iter()
                .zip(self.prev_frame_probs.joints.iter())
            {
                write_mv_prob_update(&mut w, n, o);
            }
            if update_probs {
                self.prev_frame_probs.inter_mode_prob = info.entropy.inter_mode_prob;
                self.prev_frame_probs.intra_inter_prob = info.entropy.intra_inter_prob;
                self.prev_frame_probs.y_mode_prob = info.entropy.y_mode_prob;
                self.prev_frame_probs.partition_prob = info.entropy.partition_prob;
                self.prev_frame_probs.joints = info.entropy.joints;
            }
            for i in 0..2usize {
                write_mv_prob_update(
                    &mut w,
                    info.entropy.sign.get(i).copied().unwrap_or(0),
                    self.prev_frame_probs.sign.get(i).copied().unwrap_or(0),
                );
                let base10 = i.saturating_mul(10);
                for j in 0..10usize {
                    let idx = base10.saturating_add(j);
                    write_mv_prob_update(
                        &mut w,
                        info.entropy.classes.get(idx).copied().unwrap_or(0),
                        self.prev_frame_probs.classes.get(idx).copied().unwrap_or(0),
                    );
                }
                write_mv_prob_update(
                    &mut w,
                    info.entropy.class_0.get(i).copied().unwrap_or(0),
                    self.prev_frame_probs.class_0.get(i).copied().unwrap_or(0),
                );
                for j in 0..10usize {
                    let idx = base10.saturating_add(j);
                    write_mv_prob_update(
                        &mut w,
                        info.entropy.prob_bits.get(idx).copied().unwrap_or(0),
                        self.prev_frame_probs
                            .prob_bits
                            .get(idx)
                            .copied()
                            .unwrap_or(0),
                    );
                }
            }
            for i in 0..2usize {
                for j in 0..2usize {
                    for k in 0..3usize {
                        let idx = i
                            .saturating_mul(6)
                            .saturating_add(j.saturating_mul(3))
                            .saturating_add(k);
                        write_mv_prob_update(
                            &mut w,
                            info.entropy.class_0_fr.get(idx).copied().unwrap_or(0),
                            self.prev_frame_probs
                                .class_0_fr
                                .get(idx)
                                .copied()
                                .unwrap_or(0),
                        );
                    }
                }
                for j in 0..3usize {
                    let idx = i.saturating_mul(3).saturating_add(j);
                    write_mv_prob_update(
                        &mut w,
                        info.entropy.fr.get(idx).copied().unwrap_or(0),
                        self.prev_frame_probs.fr.get(idx).copied().unwrap_or(0),
                    );
                }
            }
            if info.allow_high_precision_mv {
                for ((&nc0, &oc0), (&nhp, &ohp)) in info
                    .entropy
                    .class_0_hp
                    .iter()
                    .zip(self.prev_frame_probs.class_0_hp.iter())
                    .zip(
                        info.entropy
                            .high_precision
                            .iter()
                            .zip(self.prev_frame_probs.high_precision.iter()),
                    )
                {
                    write_mv_prob_update(&mut w, nc0, oc0);
                    write_mv_prob_update(&mut w, nhp, ohp);
                }
            }
            if update_probs {
                self.prev_frame_probs.sign = info.entropy.sign;
                self.prev_frame_probs.classes = info.entropy.classes;
                self.prev_frame_probs.class_0 = info.entropy.class_0;
                self.prev_frame_probs.prob_bits = info.entropy.prob_bits;
                self.prev_frame_probs.class_0_fr = info.entropy.class_0_fr;
                self.prev_frame_probs.fr = info.entropy.fr;
                self.prev_frame_probs.class_0_hp = info.entropy.class_0_hp;
                self.prev_frame_probs.high_precision = info.entropy.high_precision;
            }
        }
        w.end();
        w.into_bytes()
    }
}

fn copy_array<const N: usize>(src: &[u8], off: usize) -> [u8; N] {
    let mut out = [0u8; N];
    if let Some(slice) = src.get(off..off.saturating_add(N)) {
        out.copy_from_slice(slice);
    }
    out
}

fn parse_entropy_probs(raw: &[u8; VP9_ENTROPY_BYTES]) -> (Vp9EntropyProbs, [u8; 7], [u8; 3]) {
    let tree_probs = copy_array::<7>(raw, 0x387);
    let pred_probs = copy_array::<3>(raw, 0x38E);
    let mut fc = Vp9EntropyProbs {
        inter_mode_prob: copy_array::<28>(raw, 0x400),
        intra_inter_prob: copy_array::<4>(raw, 0x41C),
        tx_8x8_prob: copy_array::<2>(raw, 0x470),
        tx_16x16_prob: copy_array::<4>(raw, 0x472),
        tx_32x32_prob: copy_array::<6>(raw, 0x476),
        y_mode_prob: [0; 36],
        partition_prob: copy_array::<64>(raw, 0x4E0),
        switchable_interp_prob: copy_array::<8>(raw, 0x52A),
        comp_inter_prob: copy_array::<5>(raw, 0x532),
        skip_probs: copy_array::<3>(raw, 0x537),
        joints: copy_array::<3>(raw, 0x53B),
        sign: copy_array::<2>(raw, 0x53E),
        class_0: copy_array::<2>(raw, 0x540),
        fr: copy_array::<6>(raw, 0x542),
        class_0_hp: copy_array::<2>(raw, 0x548),
        high_precision: copy_array::<2>(raw, 0x54A),
        classes: copy_array::<20>(raw, 0x54C),
        class_0_fr: copy_array::<12>(raw, 0x560),
        prob_bits: copy_array::<20>(raw, 0x56C),
        single_ref_prob: copy_array::<10>(raw, 0x580),
        comp_ref_prob: copy_array::<5>(raw, 0x58A),
        coef_probs: [0; 1728],
    };
    let y_e8 = copy_array::<4>(raw, 0x47C);
    for (i, &y8) in y_e8.iter().enumerate() {
        for j in 0..9usize {
            let val = if j < 8 {
                raw.get(
                    0x480usize
                        .saturating_add(i.saturating_mul(8))
                        .saturating_add(j),
                )
                .copied()
                .unwrap_or(0)
            } else {
                y8
            };
            if let Some(dst) = fc
                .y_mode_prob
                .get_mut(i.saturating_mul(9).saturating_add(j))
            {
                *dst = val;
            }
        }
    }
    for (block_idx, chunk) in raw
        .get(0x5A0..0xEA0)
        .unwrap_or(&[])
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
    {
        let j = block_idx.saturating_mul(3);
        if let Some(dst) = fc.coef_probs.get_mut(j..j.saturating_add(3))
            && let Some(src) = chunk.get(..3)
        {
            dst.copy_from_slice(src);
        }
    }
    (fc, tree_probs, pred_probs)
}

fn calc_min_log2_tile_cols(frame_width: i32) -> i32 {
    let sb64_cols = frame_width.max(1).saturating_add(63) / 64;
    let mut min_log2 = 0i32;
    while (64i32.wrapping_shl(u32::try_from(min_log2).unwrap_or(0))) < sb64_cols && min_log2 < 16 {
        min_log2 = min_log2.saturating_add(1);
    }
    min_log2
}

fn calc_max_log2_tile_cols(frame_width: i32) -> i32 {
    let sb64_cols = frame_width.max(1).saturating_add(63) / 64;
    let mut max_log2 = 1i32;
    while (sb64_cols >> u32::try_from(max_log2).unwrap_or(0)) >= 4 && max_log2 < 16 {
        max_log2 = max_log2.saturating_add(1);
    }
    max_log2.saturating_sub(1)
}

fn recenter_non_neg(new_prob: i32, old_prob: i32) -> i32 {
    if new_prob > old_prob.saturating_mul(2) {
        new_prob
    } else if new_prob >= old_prob {
        new_prob.saturating_sub(old_prob).saturating_mul(2)
    } else {
        old_prob
            .saturating_sub(new_prob)
            .saturating_mul(2)
            .saturating_sub(1)
    }
}

fn remap_probability(new_prob: u8, old_prob: u8) -> i32 {
    let np = i32::from(new_prob).saturating_sub(1);
    let op = i32::from(old_prob).saturating_sub(1);
    let raw = if op.saturating_mul(2) <= 0xFF {
        recenter_non_neg(np, op).saturating_sub(1).max(0)
    } else {
        recenter_non_neg(254i32.saturating_sub(np), 254i32.saturating_sub(op))
            .saturating_sub(1)
            .max(0)
    };
    let i = raw & 0xFF;
    let i7 = i.saturating_add(7);
    if i7 % 13 == 0 {
        (i7 / 13).saturating_sub(1)
    } else {
        i.saturating_add(20).saturating_sub(i7 / 13)
    }
}

fn write_prob_update(w: &mut VpxRangeEncoder, new_prob: u8, old_prob: u8) {
    let update = new_prob != old_prob;
    w.write_prob(update, DIFF_UPDATE_PROBABILITY);
    if update {
        let delta = remap_probability(new_prob, old_prob);
        encode_term_sub_exp(w, delta);
    }
}

fn write_prob_slice(w: &mut VpxRangeEncoder, new_probs: &[u8], old_probs: &[u8]) {
    for (&n, &o) in new_probs.iter().zip(old_probs.iter()) {
        write_prob_update(w, n, o);
    }
}

fn write_prob_aligned4(w: &mut VpxRangeEncoder, new_probs: &[u8], old_probs: &[u8]) {
    for ([n0, n1, n2, _], [o0, o1, o2, _]) in new_probs
        .as_chunks::<4>()
        .0
        .iter()
        .zip(old_probs.as_chunks::<4>().0)
    {
        write_prob_update(w, *n0, *o0);
        write_prob_update(w, *n1, *o1);
        write_prob_update(w, *n2, *o2);
    }
}

fn write_mv_prob_update(w: &mut VpxRangeEncoder, new_prob: u8, old_prob: u8) {
    let update = new_prob != old_prob;
    w.write_prob(update, DIFF_UPDATE_PROBABILITY);
    if update {
        w.write_bits(i32::from(new_prob >> 1), 7);
    }
}

fn write_less_than(w: &mut VpxRangeEncoder, value: i32, test: i32) -> bool {
    let is_lt = value < test;
    w.write_bool(!is_lt);
    is_lt
}

fn encode_term_sub_exp(w: &mut VpxRangeEncoder, mut value: i32) {
    if write_less_than(w, value, 16) {
        w.write_bits(value, 4);
    } else if write_less_than(w, value, 32) {
        w.write_bits(value.saturating_sub(16), 4);
    } else if write_less_than(w, value, 64) {
        w.write_bits(value.saturating_sub(32), 5);
    } else {
        value = value.saturating_sub(64);
        let mask = 256i32.saturating_sub(191);
        let delta = value.saturating_sub(mask);
        if delta < 0 {
            w.write_bits(value, 7);
        } else {
            w.write_bits((delta / 2).saturating_add(mask), 7);
            w.write_bits(delta & 1, 1);
        }
    }
}

fn write_coef_prob_update(
    w: &mut VpxRangeEncoder,
    tx_mode: usize,
    new_prob: &[u8; 1728],
    old_prob: &[u8; 1728],
) {
    const BLOCK_BYTES: usize = 2 * 2 * 6 * 6 * 3;
    for block_index in 0..4usize {
        let base = block_index.saturating_mul(BLOCK_BYTES);
        let end = base.saturating_add(BLOCK_BYTES);
        let update = new_prob.get(base..end) != old_prob.get(base..end);
        w.write_bool(update);
        if update {
            let mut idx = base;
            for _ in 0..2 {
                for _ in 0..2 {
                    for k in 0..6 {
                        for l in 0..6 {
                            if k != 0 || l < 3 {
                                for c in 0..3usize {
                                    let pos = idx.saturating_add(c);
                                    write_prob_update(
                                        w,
                                        new_prob.get(pos).copied().unwrap_or(0),
                                        old_prob.get(pos).copied().unwrap_or(0),
                                    );
                                }
                            }
                            idx = idx.saturating_add(3);
                        }
                    }
                }
            }
        }
        if block_index == tx_mode {
            break;
        }
    }
}

struct VpxRangeEncoder {
    bytes: Vec<u8>,
    low_value: u32,
    range: u32,
    count: i32,
}

impl VpxRangeEncoder {
    fn new() -> Self {
        let mut enc = Self {
            bytes: Vec::with_capacity(512),
            low_value: 0,
            range: 0xFF,
            count: -24,
        };
        enc.write_bool(false);
        enc
    }

    fn write_bits(&mut self, value: i32, value_size: u32) {
        for bit in (0..value_size).rev() {
            self.write_bool(((value >> bit) & 1) != 0);
        }
    }

    fn write_bool(&mut self, bit: bool) {
        self.write_prob(bit, 128);
    }

    fn write_prob(&mut self, bit: bool, probability: i32) {
        let prob = u32::try_from(probability.clamp(0, 255)).unwrap_or(128);
        let split = 1u32.saturating_add((self.range.saturating_sub(1).saturating_mul(prob)) >> 8);
        let mut local_range = split;
        if bit {
            self.low_value = self.low_value.wrapping_add(split);
            local_range = self.range.saturating_sub(split);
        }
        let mut shift = if local_range == 0 {
            0i32
        } else {
            i32::try_from(local_range.leading_zeros())
                .unwrap_or(24)
                .saturating_sub(24)
        };
        let shift_u = u32::try_from(shift.max(0)).unwrap_or(0);
        local_range = local_range.wrapping_shl(shift_u);
        self.count = self.count.saturating_add(shift);

        if self.count >= 0 {
            let offset = shift.saturating_sub(self.count);
            let offset_u = u32::try_from(offset.max(0)).unwrap_or(0);
            if offset > 0 && ((self.low_value.wrapping_shl(offset_u.saturating_sub(1))) >> 31) != 0
            {
                // Propagate carry backwards through trailing 0xFF bytes.
                let mut pos = self.bytes.len();
                while pos > 0 {
                    pos = pos.saturating_sub(1);
                    if let Some(slot) = self.bytes.get_mut(pos) {
                        if *slot == 0xFF {
                            *slot = 0;
                        } else {
                            *slot = slot.wrapping_add(1);
                            break;
                        }
                    }
                }
            }
            let rshift = u32::try_from(24i32.saturating_sub(offset).clamp(0, 31)).unwrap_or(24);
            let out_byte = u8::try_from((self.low_value >> rshift) & 0xFF).unwrap_or(0);
            self.bytes.push(out_byte);
            self.low_value = self.low_value.wrapping_shl(offset_u);
            shift = self.count;
            self.low_value &= 0x00FF_FFFF;
            self.count = self.count.saturating_sub(8);
        }
        let final_shift = u32::try_from(shift.max(0)).unwrap_or(0);
        self.low_value = self.low_value.wrapping_shl(final_shift);
        self.range = local_range;
    }

    fn end(&mut self) {
        for _ in 0..32 {
            self.write_bool(false);
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

struct VpxBitStreamWriter {
    buffer: u8,
    bits_used: u32,
    bytes: Vec<u8>,
}

impl VpxBitStreamWriter {
    fn new() -> Self {
        Self {
            buffer: 0,
            bits_used: 0,
            bytes: Vec::with_capacity(64),
        }
    }

    fn write_u(&mut self, value: u32, bit_count: u32) {
        if bit_count == 0 {
            return;
        }
        for shift in (0..bit_count).rev() {
            self.push_bit(((value >> shift) & 1) as u8);
        }
    }

    fn write_s(&mut self, value: i32, bit_count: u32) {
        let sign = value < 0;
        let mag = value.unsigned_abs();
        self.write_u((mag << 1) | u32::from(sign), bit_count.saturating_add(1));
    }

    fn write_delta_q(&mut self, value: u32) {
        let delta_coded = value != 0;
        self.write_bit(delta_coded);
        if delta_coded {
            self.write_u(value, 4);
        }
    }

    fn write_bit(&mut self, state: bool) {
        self.push_bit(u8::from(state));
    }

    #[inline]
    fn push_bit(&mut self, bit: u8) {
        let shift = 7u32.saturating_sub(self.bits_used);
        self.buffer |= (bit & 1) << shift;
        self.bits_used = self.bits_used.saturating_add(1);
        if self.bits_used == 8 {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.bits_used == 0 {
            return;
        }
        self.bytes.push(self.buffer);
        self.buffer = 0;
        self.bits_used = 0;
    }

    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Default VP9 compressed-header probabilities on keyframe context reset (VP9 spec / Vibeden).
static DEFAULT_PROBS: Vp9EntropyProbs = Vp9EntropyProbs {
    y_mode_prob: [
        65, 32, 18, 144, 162, 194, 41, 51, 98, 132, 68, 18, 165, 217, 196, 45, 40, 78, 173, 80, 19,
        176, 240, 193, 64, 35, 46, 221, 135, 38, 194, 248, 121, 96, 85, 29,
    ],
    partition_prob: [
        199, 122, 141, 0, 147, 63, 159, 0, 148, 133, 118, 0, 121, 104, 114, 0, 174, 73, 87, 0, 92,
        41, 83, 0, 82, 99, 50, 0, 53, 39, 39, 0, 177, 58, 59, 0, 68, 26, 63, 0, 52, 79, 25, 0, 17,
        14, 12, 0, 222, 34, 30, 0, 72, 16, 44, 0, 58, 32, 12, 0, 10, 7, 6, 0,
    ],
    coef_probs: [
        195, 29, 183, 84, 49, 136, 8, 42, 71, 0, 0, 0, 0, 0, 0, 0, 0, 0, 31, 107, 169, 35, 99, 159,
        17, 82, 140, 8, 66, 114, 2, 44, 76, 1, 19, 32, 40, 132, 201, 29, 114, 187, 13, 91, 157, 7,
        75, 127, 3, 58, 95, 1, 28, 47, 69, 142, 221, 42, 122, 201, 15, 91, 159, 6, 67, 121, 1, 42,
        77, 1, 17, 31, 102, 148, 228, 67, 117, 204, 17, 82, 154, 6, 59, 114, 2, 39, 75, 1, 15, 29,
        156, 57, 233, 119, 57, 212, 58, 48, 163, 29, 40, 124, 12, 30, 81, 3, 12, 31, 191, 107, 226,
        124, 117, 204, 25, 99, 155, 0, 0, 0, 0, 0, 0, 0, 0, 0, 29, 148, 210, 37, 126, 194, 8, 93,
        157, 2, 68, 118, 1, 39, 69, 1, 17, 33, 41, 151, 213, 27, 123, 193, 3, 82, 144, 1, 58, 105,
        1, 32, 60, 1, 13, 26, 59, 159, 220, 23, 126, 198, 4, 88, 151, 1, 66, 114, 1, 38, 71, 1, 18,
        34, 114, 136, 232, 51, 114, 207, 11, 83, 155, 3, 56, 105, 1, 33, 65, 1, 17, 34, 149, 65,
        234, 121, 57, 215, 61, 49, 166, 28, 36, 114, 12, 25, 76, 3, 16, 42, 214, 49, 220, 132, 63,
        188, 42, 65, 137, 0, 0, 0, 0, 0, 0, 0, 0, 0, 85, 137, 221, 104, 131, 216, 49, 111, 192, 21,
        87, 155, 2, 49, 87, 1, 16, 28, 89, 163, 230, 90, 137, 220, 29, 100, 183, 10, 70, 135, 2,
        42, 81, 1, 17, 33, 108, 167, 237, 55, 133, 222, 15, 97, 179, 4, 72, 135, 1, 45, 85, 1, 19,
        38, 124, 146, 240, 66, 124, 224, 17, 88, 175, 4, 58, 122, 1, 36, 75, 1, 18, 37, 141, 79,
        241, 126, 70, 227, 66, 58, 182, 30, 44, 136, 12, 34, 96, 2, 20, 47, 229, 99, 249, 143, 111,
        235, 46, 109, 192, 0, 0, 0, 0, 0, 0, 0, 0, 0, 82, 158, 236, 94, 146, 224, 25, 117, 191, 9,
        87, 149, 3, 56, 99, 1, 33, 57, 83, 167, 237, 68, 145, 222, 10, 103, 177, 2, 72, 131, 1, 41,
        79, 1, 20, 39, 99, 167, 239, 47, 141, 224, 10, 104, 178, 2, 73, 133, 1, 44, 85, 1, 22, 47,
        127, 145, 243, 71, 129, 228, 17, 93, 177, 3, 61, 124, 1, 41, 84, 1, 21, 52, 157, 78, 244,
        140, 72, 231, 69, 58, 184, 31, 44, 137, 14, 38, 105, 8, 23, 61, 125, 34, 187, 52, 41, 133,
        6, 31, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 37, 109, 153, 51, 102, 147, 23, 87, 128, 8, 67, 101,
        1, 41, 63, 1, 19, 29, 31, 154, 185, 17, 127, 175, 6, 96, 145, 2, 73, 114, 1, 51, 82, 1, 28,
        45, 23, 163, 200, 10, 131, 185, 2, 93, 148, 1, 67, 111, 1, 41, 69, 1, 14, 24, 29, 176, 217,
        12, 145, 201, 3, 101, 156, 1, 69, 111, 1, 39, 63, 1, 14, 23, 57, 192, 233, 25, 154, 215, 6,
        109, 167, 3, 78, 118, 1, 48, 69, 1, 21, 29, 202, 105, 245, 108, 106, 216, 18, 90, 144, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 33, 172, 219, 64, 149, 206, 14, 117, 177, 5, 90, 141, 2, 61, 95, 1,
        37, 57, 33, 179, 220, 11, 140, 198, 1, 89, 148, 1, 60, 104, 1, 33, 57, 1, 12, 21, 30, 181,
        221, 8, 141, 198, 1, 87, 145, 1, 58, 100, 1, 31, 55, 1, 12, 20, 32, 186, 224, 7, 142, 198,
        1, 86, 143, 1, 58, 100, 1, 31, 55, 1, 12, 22, 57, 192, 227, 20, 143, 204, 3, 96, 154, 1,
        68, 112, 1, 42, 69, 1, 19, 32, 212, 35, 215, 113, 47, 169, 29, 48, 105, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 74, 129, 203, 106, 120, 203, 49, 107, 178, 19, 84, 144, 4, 50, 84, 1, 15, 25, 71,
        172, 217, 44, 141, 209, 15, 102, 173, 6, 76, 133, 2, 51, 89, 1, 24, 42, 64, 185, 231, 31,
        148, 216, 8, 103, 175, 3, 74, 131, 1, 46, 81, 1, 18, 30, 65, 196, 235, 25, 157, 221, 5,
        105, 174, 1, 67, 120, 1, 38, 69, 1, 15, 30, 65, 204, 238, 30, 156, 224, 7, 107, 177, 2, 70,
        124, 1, 42, 73, 1, 18, 34, 225, 86, 251, 144, 104, 235, 42, 99, 181, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 85, 175, 239, 112, 165, 229, 29, 136, 200, 12, 103, 162, 6, 77, 123, 2, 53, 84, 75,
        183, 239, 30, 155, 221, 3, 106, 171, 1, 74, 128, 1, 44, 76, 1, 17, 28, 73, 185, 240, 27,
        159, 222, 2, 107, 172, 1, 75, 127, 1, 42, 73, 1, 17, 29, 62, 190, 238, 21, 159, 222, 2,
        107, 172, 1, 72, 122, 1, 40, 71, 1, 18, 32, 61, 199, 240, 27, 161, 226, 4, 113, 180, 1, 76,
        129, 1, 46, 80, 1, 23, 41, 7, 27, 153, 5, 30, 95, 1, 16, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 50,
        75, 127, 57, 75, 124, 27, 67, 108, 10, 54, 86, 1, 33, 52, 1, 12, 18, 43, 125, 151, 26, 108,
        148, 7, 83, 122, 2, 59, 89, 1, 38, 60, 1, 17, 27, 23, 144, 163, 13, 112, 154, 2, 75, 117,
        1, 50, 81, 1, 31, 51, 1, 14, 23, 18, 162, 185, 6, 123, 171, 1, 78, 125, 1, 51, 86, 1, 31,
        54, 1, 14, 23, 15, 199, 227, 3, 150, 204, 1, 91, 146, 1, 55, 95, 1, 30, 53, 1, 11, 20, 19,
        55, 240, 19, 59, 196, 3, 52, 105, 0, 0, 0, 0, 0, 0, 0, 0, 0, 41, 166, 207, 104, 153, 199,
        31, 123, 181, 14, 101, 152, 5, 72, 106, 1, 36, 52, 35, 176, 211, 12, 131, 190, 2, 88, 144,
        1, 60, 101, 1, 36, 60, 1, 16, 28, 28, 183, 213, 8, 134, 191, 1, 86, 142, 1, 56, 96, 1, 30,
        53, 1, 12, 20, 20, 190, 215, 4, 135, 192, 1, 84, 139, 1, 53, 91, 1, 28, 49, 1, 11, 20, 13,
        196, 216, 2, 137, 192, 1, 86, 143, 1, 57, 99, 1, 32, 56, 1, 13, 24, 211, 29, 217, 96, 47,
        156, 22, 43, 87, 0, 0, 0, 0, 0, 0, 0, 0, 0, 78, 120, 193, 111, 116, 186, 46, 102, 164, 15,
        80, 128, 2, 49, 76, 1, 18, 28, 71, 161, 203, 42, 132, 192, 10, 98, 150, 3, 69, 109, 1, 44,
        70, 1, 18, 29, 57, 186, 211, 30, 140, 196, 4, 93, 146, 1, 62, 102, 1, 38, 65, 1, 16, 27,
        47, 199, 217, 14, 145, 196, 1, 88, 142, 1, 57, 98, 1, 36, 62, 1, 15, 26, 26, 219, 229, 5,
        155, 207, 1, 94, 151, 1, 60, 104, 1, 36, 62, 1, 16, 28, 233, 29, 248, 146, 47, 220, 43, 52,
        140, 0, 0, 0, 0, 0, 0, 0, 0, 0, 100, 163, 232, 179, 161, 222, 63, 142, 204, 37, 113, 174,
        26, 89, 137, 18, 68, 97, 85, 181, 230, 32, 146, 209, 7, 100, 164, 3, 71, 121, 1, 45, 77, 1,
        18, 30, 65, 187, 230, 20, 148, 207, 2, 97, 159, 1, 68, 116, 1, 40, 70, 1, 14, 29, 40, 194,
        227, 8, 147, 204, 1, 94, 155, 1, 65, 112, 1, 39, 66, 1, 14, 26, 16, 208, 228, 3, 151, 207,
        1, 98, 160, 1, 67, 117, 1, 41, 74, 1, 17, 31, 17, 38, 140, 7, 34, 80, 1, 17, 29, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 37, 75, 128, 41, 76, 128, 26, 66, 116, 12, 52, 94, 2, 32, 55, 1, 10, 16,
        50, 127, 154, 37, 109, 152, 16, 82, 121, 5, 59, 85, 1, 35, 54, 1, 13, 20, 40, 142, 167, 17,
        110, 157, 2, 71, 112, 1, 44, 72, 1, 27, 45, 1, 11, 17, 30, 175, 188, 9, 124, 169, 1, 74,
        116, 1, 48, 78, 1, 30, 49, 1, 11, 18, 10, 222, 223, 2, 150, 194, 1, 83, 128, 1, 48, 79, 1,
        27, 45, 1, 11, 17, 36, 41, 235, 29, 36, 193, 10, 27, 111, 0, 0, 0, 0, 0, 0, 0, 0, 0, 85,
        165, 222, 177, 162, 215, 110, 135, 195, 57, 113, 168, 23, 83, 120, 10, 49, 61, 85, 190,
        223, 36, 139, 200, 5, 90, 146, 1, 60, 103, 1, 38, 65, 1, 18, 30, 72, 202, 223, 23, 141,
        199, 2, 86, 140, 1, 56, 97, 1, 36, 61, 1, 16, 27, 55, 218, 225, 13, 145, 200, 1, 86, 141,
        1, 57, 99, 1, 35, 61, 1, 13, 22, 15, 235, 212, 1, 132, 184, 1, 84, 139, 1, 57, 97, 1, 34,
        56, 1, 14, 23, 181, 21, 201, 61, 37, 123, 10, 38, 71, 0, 0, 0, 0, 0, 0, 0, 0, 0, 47, 106,
        172, 95, 104, 173, 42, 93, 159, 18, 77, 131, 4, 50, 81, 1, 17, 23, 62, 147, 199, 44, 130,
        189, 28, 102, 154, 18, 75, 115, 2, 44, 65, 1, 12, 19, 55, 153, 210, 24, 130, 194, 3, 93,
        146, 1, 61, 97, 1, 31, 50, 1, 10, 16, 49, 186, 223, 17, 148, 204, 1, 96, 142, 1, 53, 83, 1,
        26, 44, 1, 11, 17, 13, 217, 212, 2, 136, 180, 1, 78, 124, 1, 50, 83, 1, 29, 49, 1, 14, 23,
        197, 13, 247, 82, 17, 222, 25, 17, 162, 0, 0, 0, 0, 0, 0, 0, 0, 0, 126, 186, 247, 234, 191,
        243, 176, 177, 234, 104, 158, 220, 66, 128, 186, 55, 90, 137, 111, 197, 242, 46, 158, 219,
        9, 104, 171, 2, 65, 125, 1, 44, 80, 1, 17, 91, 104, 208, 245, 39, 168, 224, 3, 109, 162, 1,
        79, 124, 1, 50, 102, 1, 43, 102, 84, 220, 246, 31, 177, 231, 2, 115, 180, 1, 79, 134, 1,
        55, 77, 1, 60, 79, 43, 243, 240, 8, 180, 217, 1, 115, 166, 1, 84, 121, 1, 51, 67, 1, 16, 6,
    ],
    switchable_interp_prob: [235, 162, 36, 255, 34, 3, 149, 144],
    inter_mode_prob: [
        2, 173, 34, 0, 7, 145, 85, 0, 7, 166, 63, 0, 7, 94, 66, 0, 8, 64, 46, 0, 17, 81, 31, 0, 25,
        29, 30, 0,
    ],
    intra_inter_prob: [9, 102, 187, 225],
    comp_inter_prob: [9, 102, 187, 225, 0],
    single_ref_prob: [33, 16, 77, 74, 142, 142, 172, 170, 238, 247],
    comp_ref_prob: [50, 126, 123, 221, 226],
    tx_32x32_prob: [3, 136, 37, 5, 52, 13],
    tx_16x16_prob: [20, 152, 15, 101],
    tx_8x8_prob: [100, 66],
    skip_probs: [192, 128, 64],
    joints: [32, 64, 96],
    sign: [128, 128],
    classes: [
        224, 144, 192, 168, 192, 176, 192, 198, 198, 245, 216, 128, 176, 160, 176, 176, 192, 198,
        198, 208,
    ],
    class_0: [216, 208],
    prob_bits: [
        136, 140, 148, 160, 176, 192, 224, 234, 234, 240, 136, 140, 148, 160, 176, 192, 224, 234,
        234, 240,
    ],
    class_0_fr: [128, 128, 64, 96, 112, 64, 128, 128, 64, 96, 112, 64],
    fr: [64, 96, 64, 64, 96, 64],
    class_0_hp: [160, 160],
    high_precision: [128, 128],
};
