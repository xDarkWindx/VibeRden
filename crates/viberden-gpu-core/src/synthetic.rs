//! Synthetic Phase 0 GPU command protocol, fragmentation-invariant [`FrontDecoder`], and
//! `.vrtrace` v1 clear+quad trace generator (`docs/architecture.md` §8.1).

use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use crate::pipeline::{
    GpuOp, GpuOpKind, GpuVAddrRange, MAX_TARGET_DIMENSION, PipelineError as E,
    QUAD_VERTEX_STRIDE_BYTES, QuadVertex,
};
use crate::vrtrace::{EngineState, RegWrite};

/// Engine class identifier for the Phase 0 synthetic clear+quad engine.
pub const SYNTHETIC_ENGINE_CLASS: u32 = 0x594E_0001;
/// Opcode: bind RGBA8 render target (`payload_words = 4`: `gpu_va_lo`, `gpu_va_hi`, `width`, `height`).
pub const SYNTHETIC_OP_SET_TARGET: u16 = 0x0001;
/// Opcode: clear bound color target (`payload_words = 4`: 4 × `f32::to_bits()`, all finite).
pub const SYNTHETIC_OP_CLEAR_COLOR: u16 = 0x0002;
/// Opcode: draw triangle-list colored quad (`payload_words = 3`: `vb_lo`, `vb_hi`, `vertex_count`).
pub const SYNTHETIC_OP_DRAW_QUAD: u16 = 0x0003;
/// Maximum vertex count accepted by [`SYNTHETIC_OP_DRAW_QUAD`].
pub const MAX_SYNTHETIC_QUAD_VERTICES: u32 = 64;

/// Engine register offset holding the low 32 bits of the bound target GPU virtual address.
pub const REG_TARGET_GPU_VA_LO: u16 = 0;
/// Engine register offset holding the high 32 bits of the bound target GPU virtual address.
pub const REG_TARGET_GPU_VA_HI: u16 = 1;
/// Engine register offset holding the bound target width in pixels.
pub const REG_TARGET_WIDTH: u16 = 2;
/// Engine register offset holding the bound target height in pixels.
pub const REG_TARGET_HEIGHT: u16 = 3;

const fn split_u64(v: u64) -> (u32, u32) {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    (
        u32::from_le_bytes([b0, b1, b2, b3]),
        u32::from_le_bytes([b4, b5, b6, b7]),
    )
}

const fn join_u64(lo: u32, hi: u32) -> u64 {
    let [l0, l1, l2, l3] = lo.to_le_bytes();
    let [h0, h1, h2, h3] = hi.to_le_bytes();
    u64::from_le_bytes([l0, l1, l2, l3, h0, h1, h2, h3])
}

const fn pack_header(opcode: u16, payload_words: u16) -> u32 {
    let [p0, p1] = payload_words.to_le_bytes();
    let [o0, o1] = opcode.to_le_bytes();
    u32::from_le_bytes([p0, p1, o0, o1])
}

const fn unpack_header(word: u32) -> (u16, u16) {
    let [p0, p1, o0, o1] = word.to_le_bytes();
    (u16::from_le_bytes([o0, o1]), u16::from_le_bytes([p0, p1]))
}

/// Active RGBA8 render target bound on a synthetic channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoundTarget {
    pub gpu_va: GpuVAddr,
    pub width: u32,
    pub height: u32,
}

impl BoundTarget {
    /// Creates a validated [`BoundTarget`], rejecting out-of-range dimensions or `u64` address wrap.
    pub fn new(gpu_va: GpuVAddr, width: u32, height: u32) -> Result<Self, E> {
        let t = Self {
            gpu_va,
            width,
            height,
        };
        let _ = t.vaddr_range()?;
        Ok(t)
    }

    /// Returns the validated RGBA8 byte length (`width * height * 4`).
    pub fn byte_len(self) -> Result<ByteLen, E> {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 || w > MAX_TARGET_DIMENSION || h > MAX_TARGET_DIMENSION {
            return Err(E::InvalidTargetDimensions(w, h));
        }
        let pixels = u64::from(w).saturating_mul(u64::from(h));
        Ok(ByteLen::new(pixels.saturating_mul(4)))
    }

    /// Returns the validated GPU virtual address range `[gpu_va, gpu_va + byte_len)`.
    pub fn vaddr_range(self) -> Result<GpuVAddrRange, E> {
        GpuVAddrRange::new(self.gpu_va, self.byte_len()?)
    }
}

fn decode_target(lo: u32, hi: u32, width: u32, height: u32) -> Result<BoundTarget, E> {
    BoundTarget::new(GpuVAddr::new(join_u64(lo, hi)), width, height)
}

/// Encodes a [`SYNTHETIC_OP_SET_TARGET`] command as 5 `u32` words.
#[must_use]
pub const fn encode_set_target_words(gpu_va: GpuVAddr, width: u32, height: u32) -> [u32; 5] {
    let h = pack_header(SYNTHETIC_OP_SET_TARGET, 4);
    let (lo, hi) = split_u64(gpu_va.get());
    [h, lo, hi, width, height]
}

/// Encodes a [`SYNTHETIC_OP_CLEAR_COLOR`] command as 5 `u32` words.
#[must_use]
pub const fn encode_clear_color_words(color_rgba: [f32; 4]) -> [u32; 5] {
    let hdr = pack_header(SYNTHETIC_OP_CLEAR_COLOR, 4);
    let [r, g, b, a] = color_rgba;
    [hdr, r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()]
}

/// Encodes a [`SYNTHETIC_OP_DRAW_QUAD`] command as 4 `u32` words.
#[must_use]
pub const fn encode_draw_quad_words(vertex_gpu_va: GpuVAddr, vertex_count: u32) -> [u32; 4] {
    let h = pack_header(SYNTHETIC_OP_DRAW_QUAD, 3);
    let (lo, hi) = split_u64(vertex_gpu_va.get());
    [h, lo, hi, vertex_count]
}

/// Encodes [`QuadVertex`] entries as packed 24-byte little-endian IEEE-754 floats.
#[must_use]
pub fn encode_quad_vertices_le(vertices: &[QuadVertex]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vertices.len().saturating_mul(24));
    for v in vertices {
        for f in v.pos_ndc.iter().chain(&v.color_rgba) {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SyntheticOp {
    SetTarget,
    ClearColor,
    DrawQuad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingCmd(SyntheticOp, usize, [u32; 4], usize);

fn parse_header(word: u32) -> Result<PendingCmd, E> {
    let (opcode, payload_words) = unpack_header(word);
    let (op, expected) = match opcode {
        SYNTHETIC_OP_SET_TARGET => (SyntheticOp::SetTarget, 4_u16),
        SYNTHETIC_OP_CLEAR_COLOR => (SyntheticOp::ClearColor, 4_u16),
        SYNTHETIC_OP_DRAW_QUAD => (SyntheticOp::DrawQuad, 3_u16),
        _ => return Err(E::InvalidCommandWord("unknown synthetic opcode")),
    };
    if payload_words != expected {
        return Err(E::InvalidCommandWord("unexpected payload word count"));
    }
    Ok(PendingCmd(op, usize::from(expected), [0; 4], 0))
}

fn emit_op(
    ctx: (ChannelHandle, WorkSeq),
    read: Option<GpuVAddrRange>,
    t: BoundTarget,
    kind: GpuOpKind,
) -> Result<Option<GpuOp>, E> {
    let r = t.vaddr_range()?;
    Ok(Some(GpuOp {
        work_seq: ctx.1,
        channel: ctx.0,
        reads: read.into_iter().collect(),
        bound_attachments: vec![r],
        actually_written_attachments: vec![r],
        guest_memory_writes: vec![r],
        kind,
    }))
}

/// Fragmentation-invariant synthetic `Front` command decoder (§8.1).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FrontDecoder {
    bound_target: Option<BoundTarget>,
    pending: Option<PendingCmd>,
}

impl FrontDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Restores a [`FrontDecoder`] from a `.vrtrace` [`EngineState`] snapshot.
    pub fn from_engine_state(state: &EngineState) -> Result<Self, E> {
        use E::IncompatibleEngineState as Bad;
        if state.engine_class != SYNTHETIC_ENGINE_CLASS
            || state.qmd_addr.is_some()
            || !state.macro_ram.is_empty()
            || !state.macro_positions.is_empty()
        {
            return Err(Bad("non-synthetic engine state"));
        }
        let mut regs = [None; 4];
        for reg in &state.regs {
            let slot = regs
                .get_mut(usize::from(reg.offset))
                .ok_or(Bad("unknown register offset"))?;
            if slot.replace(reg.value).is_some() {
                return Err(Bad("duplicate register offset"));
            }
        }
        let bound_target = match regs {
            [None, None, None, None] => None,
            [Some(lo), Some(hi), Some(w), Some(h)] => Some(decode_target(lo, hi, w, h)?),
            _ => return Err(Bad("partial target register set")),
        };
        Ok(Self {
            bound_target,
            pending: None,
        })
    }

    /// Exports the bound target as the 4 canonical `REG_TARGET_*` writes (or empty if unbound).
    #[must_use]
    pub fn export_regs(&self) -> Vec<RegWrite> {
        let Some(t) = self.bound_target else {
            return Vec::new();
        };
        let (lo, hi) = split_u64(t.gpu_va.get());
        let rw = |offset, value| RegWrite { offset, value };
        vec![
            rw(REG_TARGET_GPU_VA_LO, lo),
            rw(REG_TARGET_GPU_VA_HI, hi),
            rw(REG_TARGET_WIDTH, t.width),
            rw(REG_TARGET_HEIGHT, t.height),
        ]
    }

    #[must_use]
    pub const fn bound_target(&self) -> Option<BoundTarget> {
        self.bound_target
    }

    /// Consumes arbitrarily chunked 32-bit command words and emits completed [`GpuOp`]s.
    pub fn push_words(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        words: &[u32],
    ) -> Result<Vec<GpuOp>, E> {
        let mut ops = Vec::new();
        for &word in words {
            if let Some(mut cmd) = self.pending.take() {
                if let Some(slot) = cmd.2.get_mut(cmd.3) {
                    *slot = word;
                }
                cmd.3 = cmd.3.saturating_add(1);
                if cmd.3 == cmd.1 {
                    if let Some(op) = self.exec(channel, work_seq, cmd)? {
                        ops.push(op);
                    }
                } else {
                    self.pending = Some(cmd);
                }
            } else {
                self.pending = Some(parse_header(word)?);
            }
        }
        Ok(ops)
    }

    /// Rejects submits ending with a partial command still buffered.
    pub fn finish_submit(&self) -> Result<(), E> {
        self.pending
            .is_none()
            .then_some(())
            .ok_or(E::InvalidCommandWord("truncated synthetic command"))
    }

    fn exec(&mut self, ch: ChannelHandle, ws: WorkSeq, c: PendingCmd) -> Result<Option<GpuOp>, E> {
        match c.0 {
            SyntheticOp::SetTarget => {
                let [lo, hi, w, h] = c.2;
                self.bound_target = Some(decode_target(lo, hi, w, h)?);
                Ok(None)
            }
            SyntheticOp::ClearColor => {
                let t = self.bound_target.ok_or(E::MissingBoundTarget)?;
                let color_rgba = c.2.map(f32::from_bits);
                if !color_rgba.iter().all(|v| v.is_finite()) {
                    return Err(E::InvalidCommandWord("non-finite clear color"));
                }
                let kind = GpuOpKind::ClearColor {
                    target: t.gpu_va,
                    width: t.width,
                    height: t.height,
                    color_rgba,
                };
                emit_op((ch, ws), None, t, kind)
            }
            SyntheticOp::DrawQuad => {
                let t = self.bound_target.ok_or(E::MissingBoundTarget)?;
                let [vb_lo, vb_hi, n, _] = c.2;
                if !(3..=MAX_SYNTHETIC_QUAD_VERTICES).contains(&n) || !n.is_multiple_of(3) {
                    return Err(E::InvalidCommandWord("invalid vertex_count"));
                }
                let vertex_gpu_va = GpuVAddr::new(join_u64(vb_lo, vb_hi));
                let vb_bytes = u64::from(n).saturating_mul(u64::from(QUAD_VERTEX_STRIDE_BYTES));
                let vb = GpuVAddrRange::new(vertex_gpu_va, ByteLen::new(vb_bytes))?;
                let kind = GpuOpKind::DrawQuad {
                    target: t.gpu_va,
                    width: t.width,
                    height: t.height,
                    vertex_gpu_va,
                    vertex_count: n,
                };
                emit_op((ch, ws), Some(vb), t, kind)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

    use super::{
        BoundTarget, FrontDecoder, MAX_SYNTHETIC_QUAD_VERTICES, REG_TARGET_GPU_VA_HI,
        REG_TARGET_GPU_VA_LO, REG_TARGET_HEIGHT, REG_TARGET_WIDTH, SYNTHETIC_ENGINE_CLASS,
        SYNTHETIC_OP_CLEAR_COLOR, SYNTHETIC_OP_DRAW_QUAD, SYNTHETIC_OP_SET_TARGET,
        encode_clear_color_words, encode_draw_quad_words, encode_quad_vertices_le,
        encode_set_target_words,
    };
    use crate::pipeline::{
        GpuOp, GpuOpKind, GpuVAddrRange, MAX_TARGET_DIMENSION, PipelineError, QuadVertex,
    };
    use crate::vrtrace::{EngineState, MacroPosition, RegWrite};

    fn assert_send_sync<T: Send + Sync>() {}

    fn chan(index: u32) -> ChannelHandle {
        ChannelHandle::from_raw_parts(index, 1).unwrap()
    }

    fn base_engine_state(regs: Vec<RegWrite>) -> EngineState {
        EngineState {
            channel: chan(0),
            subchannel: 0,
            engine_class: SYNTHETIC_ENGINE_CLASS,
            qmd_addr: None,
            regs,
            macro_ram: Vec::new(),
            macro_positions: Vec::new(),
        }
    }

    #[test]
    fn constants_bound_target_and_vertex_encoding_validate_edges() {
        assert_send_sync::<BoundTarget>();
        assert_send_sync::<FrontDecoder>();
        assert_eq!(SYNTHETIC_ENGINE_CLASS, 0x594E_0001);
        assert_eq!(SYNTHETIC_OP_SET_TARGET, 0x0001);
        assert_eq!(SYNTHETIC_OP_CLEAR_COLOR, 0x0002);
        assert_eq!(SYNTHETIC_OP_DRAW_QUAD, 0x0003);
        assert_eq!(MAX_SYNTHETIC_QUAD_VERTICES, 64);

        let bt = BoundTarget::new(GpuVAddr::new(0x0000_0023_0020_0000), 16, 8).unwrap();
        assert_eq!(bt.byte_len(), Ok(ByteLen::new(512)));
        assert_eq!(
            bt.vaddr_range(),
            Ok(
                GpuVAddrRange::new(GpuVAddr::new(0x0000_0023_0020_0000), ByteLen::new(512))
                    .unwrap()
            )
        );

        let max_bt = BoundTarget::new(
            GpuVAddr::new(0x1000),
            MAX_TARGET_DIMENSION,
            MAX_TARGET_DIMENSION,
        )
        .unwrap();
        assert_eq!(max_bt.byte_len(), Ok(ByteLen::new(67_108_864)));

        let edge_ok = BoundTarget::new(GpuVAddr::new(u64::MAX - 16), 2, 2).unwrap();
        assert_eq!(
            edge_ok.vaddr_range().unwrap().end_exclusive(),
            GpuVAddr::new(u64::MAX)
        );
        assert_eq!(
            BoundTarget::new(GpuVAddr::new(u64::MAX - 15), 2, 2),
            Err(PipelineError::InvalidRange(
                GpuVAddr::new(u64::MAX - 15),
                ByteLen::new(16)
            ))
        );

        for (w, h) in [
            (0, 4),
            (4, 0),
            (MAX_TARGET_DIMENSION + 1, 1),
            (1, MAX_TARGET_DIMENSION + 1),
        ] {
            assert_eq!(
                BoundTarget::new(GpuVAddr::new(0x1000), w, h),
                Err(PipelineError::InvalidTargetDimensions(w, h))
            );
            let manual = BoundTarget {
                gpu_va: GpuVAddr::new(0x1000),
                width: w,
                height: h,
            };
            assert_eq!(
                manual.byte_len(),
                Err(PipelineError::InvalidTargetDimensions(w, h))
            );
        }

        let verts = [
            QuadVertex {
                pos_ndc: [-0.5, 0.25],
                color_rgba: [0.125, 0.5, 0.75, 1.0],
            },
            QuadVertex {
                pos_ndc: [0.75, -0.125],
                color_rgba: [1.0, 0.25, 0.0, 0.5],
            },
        ];
        let bytes = encode_quad_vertices_le(&verts);
        assert_eq!(bytes.len(), 48);
        let (chunks, rem) = bytes.as_chunks::<4>();
        assert_eq!(rem, &[]);
        let decoded_floats: Vec<f32> = chunks.iter().copied().map(f32::from_le_bytes).collect();
        assert_eq!(
            decoded_floats,
            vec![
                -0.5, 0.25, 0.125, 0.5, 0.75, 1.0, 0.75, -0.125, 1.0, 0.25, 0.0, 0.5
            ]
        );
    }

    #[test]
    fn front_decoder_is_fragmentation_invariant_across_chunk_sizes() {
        let target_va = GpuVAddr::new(0x0000_0023_0020_1000);
        let vb_va = GpuVAddr::new(0x0000_0015_0010_2000);
        let mut stream = Vec::new();
        stream.extend_from_slice(&encode_set_target_words(target_va, 64, 32));
        stream.extend_from_slice(&encode_clear_color_words([0.25, 0.5, 0.75, 1.0]));
        stream.extend_from_slice(&encode_draw_quad_words(vb_va, 6));
        stream.extend_from_slice(&encode_clear_color_words([0.5, 0.25, 0.125, 1.0]));
        stream.extend_from_slice(&encode_draw_quad_words(vb_va, 63));

        let mut baseline = FrontDecoder::new();
        assert_eq!(baseline, FrontDecoder::default());
        assert_eq!(baseline.bound_target(), None);
        assert_eq!(baseline.export_regs(), Vec::new());
        let expected_ops = baseline
            .push_words(chan(0), WorkSeq::new(7), &stream)
            .unwrap();
        assert_eq!(baseline.finish_submit(), Ok(()));
        assert_eq!(expected_ops.len(), 4);

        let target_range = GpuVAddrRange::new(target_va, ByteLen::new(64 * 32 * 4)).unwrap();
        let vb_range = GpuVAddrRange::new(vb_va, ByteLen::new(6 * 24)).unwrap();
        assert_eq!(
            expected_ops[0],
            GpuOp {
                work_seq: WorkSeq::new(7),
                channel: chan(0),
                reads: Vec::new(),
                bound_attachments: vec![target_range],
                actually_written_attachments: vec![target_range],
                guest_memory_writes: vec![target_range],
                kind: GpuOpKind::ClearColor {
                    target: target_va,
                    width: 64,
                    height: 32,
                    color_rgba: [0.25, 0.5, 0.75, 1.0],
                },
            }
        );
        assert_eq!(
            expected_ops[1],
            GpuOp {
                work_seq: WorkSeq::new(7),
                channel: chan(0),
                reads: vec![vb_range],
                bound_attachments: vec![target_range],
                actually_written_attachments: vec![target_range],
                guest_memory_writes: vec![target_range],
                kind: GpuOpKind::DrawQuad {
                    target: target_va,
                    width: 64,
                    height: 32,
                    vertex_gpu_va: vb_va,
                    vertex_count: 6,
                },
            }
        );

        for chunk_len in [1_usize, 2, 3, 5] {
            let mut dec = FrontDecoder::new();
            let mut collected = Vec::new();
            for chunk in stream.chunks(chunk_len) {
                collected.extend(dec.push_words(chan(0), WorkSeq::new(7), chunk).unwrap());
            }
            assert_eq!(dec.finish_submit(), Ok(()));
            assert_eq!(collected, expected_ops);
            assert_eq!(dec.bound_target(), baseline.bound_target());
            assert_eq!(dec.export_regs(), baseline.export_regs());
        }
    }

    #[test]
    fn front_decoder_rejects_bad_headers_truncation_and_missing_target() {
        let mut dec = FrontDecoder::new();
        assert_eq!(
            dec.push_words(chan(0), WorkSeq::new(1), &[(0xABCD_u32 << 16) | 4]),
            Err(PipelineError::InvalidCommandWord(
                "unknown synthetic opcode"
            ))
        );
        for bad_hdr in [
            (u32::from(SYNTHETIC_OP_SET_TARGET) << 16) | 3,
            (u32::from(SYNTHETIC_OP_SET_TARGET) << 16) | 0x0104,
            (u32::from(SYNTHETIC_OP_CLEAR_COLOR) << 16) | 5,
            (u32::from(SYNTHETIC_OP_DRAW_QUAD) << 16) | 4,
        ] {
            assert_eq!(
                dec.push_words(chan(0), WorkSeq::new(1), &[bad_hdr]),
                Err(PipelineError::InvalidCommandWord(
                    "unexpected payload word count"
                ))
            );
        }

        assert_eq!(
            dec.push_words(
                chan(0),
                WorkSeq::new(1),
                &encode_clear_color_words([0.0, 0.0, 0.0, 1.0])
            ),
            Err(PipelineError::MissingBoundTarget)
        );
        assert_eq!(
            dec.push_words(
                chan(0),
                WorkSeq::new(1),
                &encode_draw_quad_words(GpuVAddr::new(0x1000), 3)
            ),
            Err(PipelineError::MissingBoundTarget)
        );

        let set_words = encode_set_target_words(GpuVAddr::new(0x20_0000), 16, 16);
        assert_eq!(
            dec.push_words(chan(0), WorkSeq::new(1), &set_words[..3])
                .unwrap(),
            Vec::new()
        );
        assert_eq!(
            dec.finish_submit(),
            Err(PipelineError::InvalidCommandWord(
                "truncated synthetic command"
            ))
        );
        assert_eq!(
            dec.push_words(chan(0), WorkSeq::new(1), &set_words[3..])
                .unwrap(),
            Vec::new()
        );
        assert_eq!(dec.finish_submit(), Ok(()));
    }

    #[test]
    fn front_decoder_rejects_non_finite_colors_bad_targets_and_invalid_draws() {
        let mut dec = FrontDecoder::new();
        let set_words = encode_set_target_words(GpuVAddr::new(0x20_0000), 16, 16);
        assert_eq!(
            dec.push_words(chan(0), WorkSeq::new(1), &set_words)
                .unwrap(),
            Vec::new()
        );

        for bad_color in [
            [f32::NAN, 0.0, 0.0, 1.0],
            [0.0, f32::INFINITY, 0.0, 1.0],
            [0.0, 0.0, f32::NEG_INFINITY, 1.0],
            [0.0, 0.0, 0.0, f32::NAN],
        ] {
            assert_eq!(
                dec.push_words(
                    chan(0),
                    WorkSeq::new(2),
                    &encode_clear_color_words(bad_color)
                ),
                Err(PipelineError::InvalidCommandWord("non-finite clear color"))
            );
        }

        assert_eq!(
            dec.push_words(
                chan(0),
                WorkSeq::new(2),
                &encode_set_target_words(GpuVAddr::new(0x20_0000), 0, 16)
            ),
            Err(PipelineError::InvalidTargetDimensions(0, 16))
        );
        assert_eq!(
            dec.push_words(
                chan(0),
                WorkSeq::new(2),
                &encode_set_target_words(GpuVAddr::new(u64::MAX - 3), 2, 2)
            ),
            Err(PipelineError::InvalidRange(
                GpuVAddr::new(u64::MAX - 3),
                ByteLen::new(16)
            ))
        );

        for bad_count in [0_u32, 1, 2, 4, 5, 64, 66] {
            assert_eq!(
                dec.push_words(
                    chan(0),
                    WorkSeq::new(2),
                    &encode_draw_quad_words(GpuVAddr::new(0x10_0000), bad_count)
                ),
                Err(PipelineError::InvalidCommandWord("invalid vertex_count"))
            );
        }
        assert_eq!(
            dec.push_words(
                chan(0),
                WorkSeq::new(2),
                &encode_draw_quad_words(GpuVAddr::new(u64::MAX - 71), 3)
            ),
            Err(PipelineError::InvalidRange(
                GpuVAddr::new(u64::MAX - 71),
                ByteLen::new(72)
            ))
        );
        let edge_ops = dec
            .push_words(
                chan(0),
                WorkSeq::new(2),
                &encode_draw_quad_words(GpuVAddr::new(u64::MAX - 72), 3),
            )
            .unwrap();
        assert_eq!(edge_ops.len(), 1);
    }

    #[test]
    fn front_decoder_engine_state_round_trips_unbound_and_bound_targets() {
        let unbound = FrontDecoder::from_engine_state(&base_engine_state(Vec::new())).unwrap();
        assert_eq!(unbound.bound_target(), None);
        assert_eq!(unbound.export_regs(), Vec::new());

        let target_va = GpuVAddr::new(0x0000_00AB_1234_5678);
        let mut dec = FrontDecoder::new();
        dec.push_words(
            chan(0),
            WorkSeq::new(1),
            &encode_set_target_words(target_va, 320, 240),
        )
        .unwrap();
        let exported = dec.export_regs();
        assert_eq!(exported.len(), 4);
        assert_eq!(exported[0].offset, REG_TARGET_GPU_VA_LO);
        assert_eq!(exported[1].offset, REG_TARGET_GPU_VA_HI);
        assert_eq!(exported[2].offset, REG_TARGET_WIDTH);
        assert_eq!(exported[3].offset, REG_TARGET_HEIGHT);

        let mut reversed = exported.clone();
        reversed.reverse();
        let restored = FrontDecoder::from_engine_state(&base_engine_state(reversed)).unwrap();
        assert_eq!(
            restored.bound_target(),
            Some(BoundTarget {
                gpu_va: target_va,
                width: 320,
                height: 240,
            })
        );
        assert_eq!(restored.export_regs(), exported);
    }

    #[test]
    fn front_decoder_engine_state_rejects_incompatible_and_partial_states() {
        let mut bad_class = base_engine_state(Vec::new());
        bad_class.engine_class = 0x1234;
        assert_eq!(
            FrontDecoder::from_engine_state(&bad_class),
            Err(PipelineError::IncompatibleEngineState(
                "non-synthetic engine state"
            ))
        );
        let mut bad_qmd = base_engine_state(Vec::new());
        bad_qmd.qmd_addr = Some(GpuVAddr::new(0x1000));
        assert_eq!(
            FrontDecoder::from_engine_state(&bad_qmd),
            Err(PipelineError::IncompatibleEngineState(
                "non-synthetic engine state"
            ))
        );
        let mut bad_macro_ram = base_engine_state(Vec::new());
        bad_macro_ram.macro_ram.push(1);
        assert_eq!(
            FrontDecoder::from_engine_state(&bad_macro_ram),
            Err(PipelineError::IncompatibleEngineState(
                "non-synthetic engine state"
            ))
        );
        let mut bad_macro_pos = base_engine_state(Vec::new());
        bad_macro_pos.macro_positions.push(MacroPosition {
            index: 0,
            start_word: 0,
        });
        assert_eq!(
            FrontDecoder::from_engine_state(&bad_macro_pos),
            Err(PipelineError::IncompatibleEngineState(
                "non-synthetic engine state"
            ))
        );

        assert_eq!(
            FrontDecoder::from_engine_state(&base_engine_state(vec![RegWrite {
                offset: 4,
                value: 0,
            }])),
            Err(PipelineError::IncompatibleEngineState(
                "unknown register offset"
            ))
        );
        assert_eq!(
            FrontDecoder::from_engine_state(&base_engine_state(vec![
                RegWrite {
                    offset: REG_TARGET_WIDTH,
                    value: 16,
                },
                RegWrite {
                    offset: REG_TARGET_WIDTH,
                    value: 16,
                },
            ])),
            Err(PipelineError::IncompatibleEngineState(
                "duplicate register offset"
            ))
        );

        let full = vec![
            RegWrite {
                offset: REG_TARGET_GPU_VA_LO,
                value: 0x20_0000,
            },
            RegWrite {
                offset: REG_TARGET_GPU_VA_HI,
                value: 0,
            },
            RegWrite {
                offset: REG_TARGET_WIDTH,
                value: 320,
            },
            RegWrite {
                offset: REG_TARGET_HEIGHT,
                value: 240,
            },
        ];
        for drop_idx in 0..4 {
            let mut partial = full.clone();
            partial.remove(drop_idx);
            assert_eq!(
                FrontDecoder::from_engine_state(&base_engine_state(partial)),
                Err(PipelineError::IncompatibleEngineState(
                    "partial target register set"
                ))
            );
        }
        let mut bad_dims = full;
        bad_dims[2].value = MAX_TARGET_DIMENSION + 1;
        assert_eq!(
            FrontDecoder::from_engine_state(&base_engine_state(bad_dims)),
            Err(PipelineError::InvalidTargetDimensions(
                MAX_TARGET_DIMENSION + 1,
                240
            ))
        );
    }
}
