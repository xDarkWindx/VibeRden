//! Pure Maxwell Inline-to-Memory (`0xA140`) and DMA (`0xB0B5`) register-state decoders.

use viberden_hw_spec::maxwell::{
    DmaBlockSize, DmaMemoryLayout, DmaRemapControl, DmaRemapSwizzle, DmaSemaphoreType,
    DmaTransferType, LaunchDma, MaxwellEngineClass, MaxwellSpecError, dma_reg, i2m_reg,
};
use viberden_types::{ByteLen, GpuVAddr};

use crate::pipeline::GpuVAddrRange;

use super::{MaxwellFrontError, combine_gpu_va_40, make_gpu_range};

/// Tegra X1 / Maxwell block-linear GOB width in bytes (`64 B`).
const GOB_WIDTH_BYTES: u64 = 64;
/// Tegra X1 / Maxwell block-linear GOB height in rows (`8` lines).
const GOB_HEIGHT_LINES: u64 = 8;
/// Tegra X1 / Maxwell block-linear GOB size in bytes (`64 * 8 = 512 B`).
const GOB_BYTES: u64 = 512;
/// Maximum hardware log2 block height/depth in Tegra block-linear surfaces (`32` GOBs/slices).
const MAX_BLOCK_LOG2: u8 = 5;

/// Computes the exact Tegra X1 / Maxwell block-linear surface footprint in bytes (`GOB = 64x8 = 512 B`).
///
/// Fails closed if any dimension is zero, `block_height_log2 > 5`, `block_depth_log2 > 5`, or
/// the byte footprint overflows `u64`.
pub fn block_linear_footprint_bytes(
    width_bytes: u32,
    height: u32,
    depth: u32,
    block_height_log2: u8,
    block_depth_log2: u8,
) -> Result<ByteLen, MaxwellFrontError> {
    if width_bytes == 0 || height == 0 || depth == 0 {
        return Err(MaxwellFrontError::InvalidDmaConfig(
            "block-linear dimension must be non-zero",
        ));
    }
    if block_height_log2 > MAX_BLOCK_LOG2 || block_depth_log2 > MAX_BLOCK_LOG2 {
        return Err(MaxwellFrontError::InvalidDmaConfig(
            "block-linear log2 exceeds 5",
        ));
    }
    let gobs_x = u64::from(width_bytes).div_ceil(GOB_WIDTH_BYTES);
    let block_height_gobs = 1_u64.wrapping_shl(u32::from(block_height_log2));
    let block_lines = GOB_HEIGHT_LINES.wrapping_mul(block_height_gobs);
    let blocks_y = u64::from(height).div_ceil(block_lines);
    let block_slices = 1_u64.wrapping_shl(u32::from(block_depth_log2));
    let blocks_z = u64::from(depth).div_ceil(block_slices);
    let block_bytes = GOB_BYTES
        .wrapping_mul(block_height_gobs)
        .wrapping_mul(block_slices);

    let total = gobs_x
        .checked_mul(blocks_y)
        .and_then(|v| v.checked_mul(blocks_z))
        .and_then(|v| v.checked_mul(block_bytes))
        .ok_or(MaxwellFrontError::InvalidDmaConfig(
            "block-linear footprint overflow",
        ))?;
    Ok(ByteLen::new(total))
}

/// Bytes from the start of a block-linear surface of one slice to the end of the last GOB that holds
/// a row of it.
///
/// The footprint ends in whole blocks, and the last block has room for rows that the surface
/// lacks. The hardware writes nothing there, and a game may keep something else in that memory.
/// Fails like [`block_linear_footprint_bytes`].
pub fn block_linear_rows_extent_bytes(
    width_bytes: u32,
    height: u32,
    block_height_log2: u8,
) -> Result<ByteLen, MaxwellFrontError> {
    let footprint = block_linear_footprint_bytes(width_bytes, height, 1, block_height_log2, 0)?;
    let block_gobs = 1_u64.wrapping_shl(u32::from(block_height_log2));
    let rows_in_last_block = u64::from(height)
        .saturating_sub(1)
        .checked_rem(GOB_HEIGHT_LINES.wrapping_mul(block_gobs))
        .unwrap_or(0)
        .saturating_add(1);
    // A block holds its GOBs column by column, so the surface ends with the last column of the last
    // block, and only the empty GOBs of that column come after the last row.
    let empty_gobs = block_gobs.saturating_sub(rows_in_last_block.div_ceil(GOB_HEIGHT_LINES));
    Ok(ByteLen::new(
        footprint
            .get()
            .saturating_sub(empty_gobs.saturating_mul(GOB_BYTES)),
    ))
}

/// Where the bytes of a block-linear surface are.
///
/// A block holds its slices one after the other, so a lone slice of a volume is a run in each
/// block, with the other slices in between. Its runs together are laid out like a surface whose
/// blocks are one slice deep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockLinearRuns {
    run_bytes: u64,
    stride: u64,
    count: u64,
}

impl BlockLinearRuns {
    /// Runs of a surface of `depth` slices. Fails like [`block_linear_footprint_bytes`].
    pub fn new(
        width_bytes: u32,
        height: u32,
        depth: u32,
        block_height_log2: u8,
        block_depth_log2: u8,
    ) -> Result<Self, MaxwellFrontError> {
        let footprint = block_linear_footprint_bytes(
            width_bytes,
            height,
            depth,
            block_height_log2,
            block_depth_log2,
        )?
        .get();
        if depth > 1 || block_depth_log2 == 0 {
            return Ok(Self {
                run_bytes: footprint,
                stride: footprint,
                count: 1,
            });
        }
        let run_bytes = GOB_BYTES.wrapping_shl(u32::from(block_height_log2));
        let stride = run_bytes.wrapping_shl(u32::from(block_depth_log2));
        Ok(Self {
            run_bytes,
            stride,
            count: footprint.checked_div(stride).unwrap_or(1),
        })
    }

    /// Bytes of the surface, without the ones in between.
    #[must_use]
    pub const fn total(self) -> ByteLen {
        ByteLen::new(self.run_bytes.saturating_mul(self.count))
    }

    /// Bytes from the start of the surface to its end.
    #[must_use]
    pub const fn extent(self) -> ByteLen {
        let before_last = self.stride.saturating_mul(self.count.saturating_sub(1));
        ByteLen::new(before_last.saturating_add(self.run_bytes))
    }

    #[must_use]
    pub const fn count(self) -> u64 {
        self.count
    }

    #[must_use]
    pub const fn is_contiguous(self) -> bool {
        self.count == 1
    }

    /// Offset from the start of the surface and length of each run.
    pub fn iter(self) -> impl Iterator<Item = (u64, u64)> {
        (0..self.count).map(move |i| (i.saturating_mul(self.stride), self.run_bytes))
    }

    /// Takes the ranges of the surface out of `ranges`, the `(start, length)` parts that back
    /// [`Self::extent`] in order.
    #[must_use]
    pub fn carve(self, ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (run_start, run_len) in self.iter() {
            let run_end = run_start.saturating_add(run_len);
            let mut part_start = 0u64;
            for &(base, len) in ranges {
                let part_end = part_start.saturating_add(len);
                let from = run_start.max(part_start);
                let to = run_end.min(part_end);
                if from < to {
                    let start = base.saturating_add(from.saturating_sub(part_start));
                    let len = to.saturating_sub(from);
                    match out.last_mut() {
                        Some((last, last_len)) if last.saturating_add(*last_len) == start => {
                            *last_len = last_len.saturating_add(len);
                        }
                        _ => out.push((start, len)),
                    }
                }
                part_start = part_end;
            }
        }
        out
    }
}

/// Computes `(src_bpp, dst_bpp)` in bytes per element for a [`DmaRemapControl`], failing closed
/// if any component size or count is zero.
pub fn remap_bytes_per_element(remap: DmaRemapControl) -> Result<(u64, u64), MaxwellFrontError> {
    if remap.component_size_bytes == 0
        || remap.src_component_count == 0
        || remap.dst_component_count == 0
    {
        return Err(MaxwellFrontError::InvalidDmaConfig(
            "DMA remap component size or count is zero",
        ));
    }
    let comp_size = u64::from(remap.component_size_bytes);
    let src_bpp = comp_size.wrapping_mul(u64::from(remap.src_component_count));
    let dst_bpp = comp_size.wrapping_mul(u64::from(remap.dst_component_count));
    Ok((src_bpp, dst_bpp))
}

/// Destination layout for a completed inline-to-memory (`0xA140`) upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum I2mLayout {
    /// Pitch-linear destination upload.
    Linear {
        /// Destination row pitch in bytes.
        pitch: u32,
        /// Bytes per line.
        line_length: u32,
        /// Number of lines.
        line_count: u32,
    },
    /// Tegra block-linear tiled destination upload.
    BlockLinear {
        /// Decoded `DST_BLOCK_SIZE` parameters.
        block_size: DmaBlockSize,
        /// Surface width in bytes.
        width: u32,
        /// Surface height in rows.
        height: u32,
        /// Surface depth in slices.
        depth: u32,
        /// Target layer/slice index.
        layer: u32,
        /// Destination X offset in bytes.
        x: u32,
        /// Destination Y offset in rows.
        y: u32,
        /// Bytes per line (`LINE_LENGTH_IN`).
        line_length: u32,
        /// Number of lines (`LINE_COUNT`).
        line_count: u32,
    },
}

/// Completed inline-to-memory (`0xA140`) upload emitted when all payload bytes arrive.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct I2mUploadOp {
    /// Destination 40-bit GPU virtual address.
    pub dst_va: GpuVAddr,
    /// Destination surface layout parameters.
    pub layout: I2mLayout,
    /// Exact payload bytes (`line_length_in * line_count`, trailing padding trimmed).
    pub bytes: Box<[u8]>,
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct ActiveI2mUpload {
    dst_va: GpuVAddr,
    layout: I2mLayout,
    write_range: GpuVAddrRange,
    expected_bytes: usize,
    buffer: Vec<u8>,
}

/// Pure register state and fragmentation-invariant inline upload accumulator for I2M (`0xA140`)
/// and Maxwell 3D (`0xB197`) inline uploads.
#[derive(Debug, Default, Clone, viberden_state::SaveState)]
pub struct MaxwellI2mState {
    line_length_in: u32,
    line_count: u32,
    dst_addr_high: u32,
    dst_addr_low: u32,
    dst_pitch: u32,
    dst_block_size: u32,
    dst_width: u32,
    dst_height: u32,
    dst_depth: u32,
    dst_layer: u32,
    dst_x: u32,
    dst_y: u32,
    active: Option<ActiveI2mUpload>,
}

impl MaxwellI2mState {
    /// Returns `Some((written_bytes, expected_bytes))` if an inline upload is still in flight.
    #[must_use]
    pub fn active_progress(&self) -> Option<(usize, usize)> {
        self.active
            .as_ref()
            .map(|upload| (upload.buffer.len(), upload.expected_bytes))
    }

    /// Returns the destination GPU VA of the next 4-byte word when a 1-line linear inline upload
    /// is active (used by SL-5 owed-word tracking for `LOAD_INLINE_DATA`).
    #[must_use]
    pub fn next_linear_word_va(&self) -> Option<GpuVAddr> {
        let upload = self.active.as_ref()?;
        if !matches!(upload.layout, I2mLayout::Linear { line_count: 1, .. }) {
            return None;
        }
        let off = u64::try_from(upload.buffer.len()).ok()?;
        let expected = u64::try_from(upload.expected_bytes).ok()?;
        if off.checked_add(4)? > expected {
            return None;
        }
        Some(GpuVAddr::new(upload.dst_va.get().checked_add(off)?))
    }

    /// Processes a single I2M register write, emitting a completed [`I2mUploadOp`] and its
    /// validated destination [`GpuVAddrRange`] when the final payload word completes the upload.
    pub fn call_method(
        &mut self,
        method: u16,
        arg: u32,
        max_upload_bytes: usize,
    ) -> Result<Option<(I2mUploadOp, GpuVAddrRange)>, MaxwellFrontError> {
        match method {
            i2m_reg::LINE_LENGTH_IN => self.line_length_in = arg,
            i2m_reg::LINE_COUNT => self.line_count = arg,
            i2m_reg::DST_ADDR_HIGH => self.dst_addr_high = arg,
            i2m_reg::DST_ADDR_LOW => self.dst_addr_low = arg,
            i2m_reg::DST_PITCH => self.dst_pitch = arg,
            i2m_reg::DST_BLOCK_SIZE => self.dst_block_size = arg,
            i2m_reg::DST_WIDTH => self.dst_width = arg,
            i2m_reg::DST_HEIGHT => self.dst_height = arg,
            i2m_reg::DST_DEPTH => self.dst_depth = arg,
            i2m_reg::DST_LAYER => self.dst_layer = arg,
            i2m_reg::DST_X => self.dst_x = arg,
            i2m_reg::DST_Y => self.dst_y = arg,
            i2m_reg::LAUNCH_EXEC => self.launch_exec(arg, max_upload_bytes)?,
            i2m_reg::LOAD_INLINE_DATA => return self.push_inline_word(arg),
            _ => {
                return Err(MaxwellFrontError::UnsupportedMethod {
                    class: MaxwellEngineClass::KeplerInlineToMemory,
                    method,
                });
            }
        }
        Ok(None)
    }

    fn launch_exec(&mut self, arg: u32, max_upload_bytes: usize) -> Result<(), MaxwellFrontError> {
        // Hardware Upload::State::ProcessExec resets write_offset/active state and treats a
        // zero-sized launch (line_length_in == 0 || line_count == 0) as a valid no-op/reset
        // (e.g. NVN queue initialization zeroing upload registers 0x0060..=0x006C).
        self.active = None;
        if self.line_length_in == 0 || self.line_count == 0 {
            return Ok(());
        }
        let expected_u64 = u64::from(self.line_length_in)
            .checked_mul(u64::from(self.line_count))
            .ok_or(MaxwellFrontError::InvalidDmaConfig(
                "I2M payload size overflow",
            ))?;
        let expected_bytes =
            usize::try_from(expected_u64).map_err(|_| MaxwellFrontError::LimitExceeded {
                field: "max_i2m_upload_bytes",
                actual: usize::MAX,
                limit: max_upload_bytes,
            })?;
        if expected_bytes > max_upload_bytes {
            return Err(MaxwellFrontError::LimitExceeded {
                field: "max_i2m_upload_bytes",
                actual: expected_bytes,
                limit: max_upload_bytes,
            });
        }

        let dst_va = combine_gpu_va_40(self.dst_addr_high, self.dst_addr_low, "i2m_dst")?;
        let (layout, write_range) = self.decode_layout_and_range(dst_va, (arg & 1) != 0)?;

        let rounded_bytes =
            expected_bytes
                .checked_next_multiple_of(4)
                .ok_or(MaxwellFrontError::LimitExceeded {
                    field: "max_i2m_upload_bytes",
                    actual: usize::MAX,
                    limit: max_upload_bytes,
                })?;
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(rounded_bytes)
            .map_err(|_| MaxwellFrontError::InvalidDmaConfig("I2M upload allocation failed"))?;

        self.active = Some(ActiveI2mUpload {
            dst_va,
            layout,
            write_range,
            expected_bytes,
            buffer,
        });
        Ok(())
    }

    fn decode_layout_and_range(
        &self,
        dst_va: GpuVAddr,
        is_linear: bool,
    ) -> Result<(I2mLayout, GpuVAddrRange), MaxwellFrontError> {
        if is_linear {
            let span = if self.line_count == 1 {
                u64::from(self.line_length_in)
            } else {
                if self.dst_pitch < self.line_length_in {
                    return Err(MaxwellFrontError::InvalidDmaConfig(
                        "I2M dst_pitch < line_length_in",
                    ));
                }
                u64::from(self.line_count.wrapping_sub(1))
                    .checked_mul(u64::from(self.dst_pitch))
                    .and_then(|v| v.checked_add(u64::from(self.line_length_in)))
                    .ok_or(MaxwellFrontError::InvalidDmaConfig(
                        "I2M linear span overflow",
                    ))?
            };
            let range = make_gpu_range("i2m_linear_dst", dst_va, ByteLen::new(span))?;
            Ok((
                I2mLayout::Linear {
                    pitch: self.dst_pitch,
                    line_length: self.line_length_in,
                    line_count: self.line_count,
                },
                range,
            ))
        } else {
            validate_block_linear_bounds(BlockLinearBounds {
                width: self.dst_width,
                height: self.dst_height,
                depth: self.dst_depth,
                layer: self.dst_layer,
                origin_x: self.dst_x,
                origin_y: self.dst_y,
                line_length: self.line_length_in,
                line_count: self.line_count,
            })?;
            let block_size = DmaBlockSize::decode(self.dst_block_size);
            let footprint = block_linear_footprint_bytes(
                self.dst_width,
                self.dst_height,
                self.dst_depth,
                block_size.height_log2,
                block_size.depth_log2,
            )?;
            let range = make_gpu_range("i2m_block_linear_dst", dst_va, footprint)?;
            Ok((
                I2mLayout::BlockLinear {
                    block_size,
                    width: self.dst_width,
                    height: self.dst_height,
                    depth: self.dst_depth,
                    layer: self.dst_layer,
                    x: self.dst_x,
                    y: self.dst_y,
                    line_length: self.line_length_in,
                    line_count: self.line_count,
                },
                range,
            ))
        }
    }

    fn push_inline_word(
        &mut self,
        word: u32,
    ) -> Result<Option<(I2mUploadOp, GpuVAddrRange)>, MaxwellFrontError> {
        let Some(active) = self.active.as_mut() else {
            return Err(MaxwellFrontError::InvalidDmaConfig(
                "unexpected I2M data without active exec",
            ));
        };
        active.buffer.extend_from_slice(&word.to_le_bytes());
        if active.buffer.len() < active.expected_bytes {
            return Ok(None);
        }
        let Some(mut completed) = self.active.take() else {
            return Err(MaxwellFrontError::InvalidDmaConfig(
                "unexpected I2M data without active exec",
            ));
        };
        completed.buffer.truncate(completed.expected_bytes);
        Ok(Some((
            I2mUploadOp {
                dst_va: completed.dst_va,
                layout: completed.layout,
                bytes: completed.buffer.into_boxed_slice(),
            },
            completed.write_range,
        )))
    }
}

/// Maxwell DMA (`0xB0B5`) interrupt mode (`LAUNCH_DMA` bits `[5..7)`, `maxwell_dma.h:154-158`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum DmaInterruptType {
    /// No interrupt (`0`).
    None = 0,
    /// Blocking interrupt (`1`).
    Blocking = 1,
    /// Non-blocking interrupt (`2`).
    NonBlocking = 2,
}

impl DmaInterruptType {
    /// Decodes a 2-bit `LAUNCH_DMA.interrupt_type` value, failing closed on reserved code `3`.
    pub fn try_from_u8(raw: u8) -> Result<Self, MaxwellFrontError> {
        match raw {
            0 => Ok(Self::None),
            1 => Ok(Self::Blocking),
            2 => Ok(Self::NonBlocking),
            other => Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "dma_interrupt_type",
                    raw: u32::from(other),
                },
            )),
        }
    }
}

/// Transfer layout pair for a [`DmaCopyOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum DmaCopyKind {
    /// Pitch-linear source to pitch-linear destination.
    LinearToLinear,
    /// Pitch-linear source to Tegra block-linear destination.
    PitchToBlockLinear,
    /// Tegra block-linear source to pitch-linear destination.
    BlockLinearToPitch,
    /// Tegra block-linear source to Tegra block-linear destination.
    BlockLinearToBlockLinear,
}

/// Complete value-boundary layout geometry for a Maxwell DMA (`0xB0B5`) source or destination operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum DmaOperandLayout {
    /// Single-line 1D linear transfer (`!multi_line`).
    Linear1D,
    /// Multi-line 2D pitch-linear surface (`multi_line && Pitch`).
    Pitch2D {
        /// Signed row stride in bytes (`PITCH_IN` / `PITCH_OUT`; negative walks backward).
        pitch: i32,
    },
    /// Multi-line Tegra block-linear tiled surface (`multi_line && BlockLinear`).
    BlockLinear {
        /// Decoded `SRC_BLOCK_SIZE` / `DST_BLOCK_SIZE`.
        block_size: DmaBlockSize,
        /// Surface width in elements (or bytes when remap is disabled).
        width: u32,
        /// Surface height in rows.
        height: u32,
        /// Surface depth in slices.
        depth: u32,
        /// Target layer/slice index (`SRC_LAYER` / `DST_LAYER`).
        layer: u32,
        /// X origin offset in elements/bytes (`origin_raw & 0xFFFF`).
        origin_x: u16,
        /// Y origin offset in rows (`(origin_raw >> 16) & 0xFFFF`).
        origin_y: u16,
    },
}

/// Complete component remap configuration and fill constants captured by value for a DMA copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct DmaRemapPayload {
    /// Decoded `REMAP_COMPONENTS` control.
    pub control: DmaRemapControl,
    /// `REMAP_CONST_A` fill value.
    pub const_a: u32,
    /// `REMAP_CONST_B` fill value.
    pub const_b: u32,
}

/// Decoded Maxwell DMA (`0xB0B5`) memory copy operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct DmaCopyOp {
    /// Transfer layout classification.
    pub kind: DmaCopyKind,
    /// Source 40-bit GPU virtual address of row 0 (upper row when `pitch < 0`).
    pub src_va: GpuVAddr,
    /// Destination 40-bit GPU virtual address of row 0 (upper row when `pitch < 0`).
    pub dst_va: GpuVAddr,
    /// Exact source byte footprint covered in `reads`.
    pub src_byte_len: ByteLen,
    /// Exact destination byte footprint covered in `guest_memory_writes`.
    pub dst_byte_len: ByteLen,
    /// Elements per line (or bytes when remap is disabled), captured from `LINE_LENGTH_IN`.
    pub line_length_in: u32,
    /// Number of lines (`1` when `!multi_line`, otherwise `LINE_COUNT`).
    pub line_count: u32,
    /// Complete source operand layout geometry.
    pub src_layout: DmaOperandLayout,
    /// Complete destination operand layout geometry.
    pub dst_layout: DmaOperandLayout,
    /// Optional component remap control and fill constants when `remap_enable` is set.
    pub remap: Option<DmaRemapPayload>,
    /// Multi-line transfer mode flag.
    pub multi_line: bool,
    /// Preserved `LAUNCH_DMA.flush_enable` bit (`bit 2`) for the `Back`.
    ///
    /// `exact` coherence already guarantees visibility; this field preserves the guest bit.
    pub flush_enable: bool,
    /// `true` when emitted by Ampere DMA (`0xC7B5`), enabling the Turing/Ampere intra-GOB bit 5<->6 swap.
    pub turing_gob_swap: bool,
}

/// Decoded Maxwell DMA (`0xB0B5`) constant-fill clear operation (`remap_enable` without `SRC_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct DmaClearOp {
    /// Destination 40-bit GPU virtual address of row 0 (upper row when `pitch < 0`).
    pub dst_va: GpuVAddr,
    /// Complete destination operand layout geometry (`Linear1D` when `!multi_line`).
    pub dst_layout: DmaOperandLayout,
    /// Exact destination byte footprint covered in `guest_memory_writes`.
    pub byte_len: ByteLen,
    /// Elements per line, captured from `LINE_LENGTH_IN`.
    pub line_length_in: u32,
    /// Number of lines (`1` when `!multi_line`, otherwise `LINE_COUNT`).
    pub line_count: u32,
    /// `REMAP_CONST_A` fill value.
    pub const_a: u32,
    /// `REMAP_CONST_B` fill value.
    pub const_b: u32,
    /// Decoded `REMAP_COMPONENTS` control.
    pub remap: DmaRemapControl,
    /// Multi-line transfer mode flag.
    pub multi_line: bool,
    /// Preserved `LAUNCH_DMA.flush_enable` bit (`bit 2`) for the `Back`.
    ///
    /// `exact` coherence already guarantees visibility; this field preserves the guest bit.
    pub flush_enable: bool,
    /// `true` when emitted by Ampere DMA (`0xC7B5`), enabling the Turing/Ampere intra-GOB bit 5<->6 swap.
    pub turing_gob_swap: bool,
}

/// Decoded Maxwell DMA (`0xB0B5`) 4-byte or 16-byte semaphore/query release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct DmaQueryReport {
    /// Target 40-bit GPU virtual address.
    pub addr: GpuVAddr,
    /// 32-bit release payload word.
    pub payload: u32,
    /// Exact bytes written (`4` for `ReleaseOneWord`, `16` for `ReleaseFourWord`).
    pub byte_len: ByteLen,
    /// Preserved `LAUNCH_DMA.flush_enable` bit (`bit 2`) for the `Back`.
    ///
    /// `exact` coherence already guarantees visibility; this field preserves the guest bit.
    pub flush_enable: bool,
}

/// Transfer payload produced by a single `LAUNCH_DMA` (`0x00C0`) write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DmaTransferOutcome {
    Copy(DmaCopyOp, GpuVAddrRange, GpuVAddrRange),
    Clear(DmaClearOp, GpuVAddrRange),
}

/// Combined transfer + semaphore release + interrupt/flush state emitted by a `LAUNCH_DMA` write.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DmaLaunchOutcome {
    pub transfer: Option<DmaTransferOutcome>,
    pub query: Option<(DmaQueryReport, GpuVAddrRange)>,
    pub interrupt: Option<DmaInterruptType>,
    /// Preserved `LAUNCH_DMA.flush_enable` bit (`bit 2`) for the `Back`.
    ///
    /// `exact` coherence already guarantees visibility; this field preserves the guest bit.
    pub flush_enable: bool,
}

/// Pure register state for Maxwell DMA (`0xB0B5`).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct MaxwellDmaState {
    semaphore_addr_high: u32,
    semaphore_addr_low: u32,
    semaphore_payload: u32,
    offset_in_high: u32,
    offset_in_low: u32,
    offset_out_high: u32,
    offset_out_low: u32,
    pitch_in: i32,
    pitch_out: i32,
    line_length_in: u32,
    line_count: u32,
    remap_const_a: u32,
    remap_const_b: u32,
    remap_components: u32,
    dst_block_size: u32,
    dst_width: u32,
    dst_height: u32,
    dst_depth: u32,
    dst_layer: u32,
    dst_origin: u32,
    src_block_size: u32,
    src_width: u32,
    src_height: u32,
    src_depth: u32,
    src_layer: u32,
    src_origin: u32,
}

impl MaxwellDmaState {
    /// Processes a single Maxwell DMA (`0xB0B5`) register write.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by unit tests and kept as Maxwell 0xB0B5 wrapper"
        )
    )]
    pub(crate) fn call_method(
        &mut self,
        method: u16,
        arg: u32,
    ) -> Result<DmaLaunchOutcome, MaxwellFrontError> {
        self.call_method_with_class(MaxwellEngineClass::MaxwellDma, method, arg)
    }

    /// Processes a single Maxwell (`0xB0B5`) or Ampere (`0xC7B5`) DMA register write.
    pub(crate) fn call_method_with_class(
        &mut self,
        class: MaxwellEngineClass,
        method: u16,
        arg: u32,
    ) -> Result<DmaLaunchOutcome, MaxwellFrontError> {
        let turing_gob_swap = class == MaxwellEngineClass::AmpereDma;
        match method {
            dma_reg::NOP => {}
            dma_reg::SEMAPHORE_ADDR_HIGH => self.semaphore_addr_high = arg,
            dma_reg::SEMAPHORE_ADDR_LOW => self.semaphore_addr_low = arg,
            dma_reg::SEMAPHORE_PAYLOAD => self.semaphore_payload = arg,
            dma_reg::LAUNCH_DMA => return self.launch_dma(arg, turing_gob_swap),
            dma_reg::OFFSET_IN_HIGH => self.offset_in_high = arg,
            dma_reg::OFFSET_IN_LOW => self.offset_in_low = arg,
            dma_reg::OFFSET_OUT_HIGH => self.offset_out_high = arg,
            dma_reg::OFFSET_OUT_LOW => self.offset_out_low = arg,
            dma_reg::PITCH_IN => self.pitch_in = i32::from_le_bytes(arg.to_le_bytes()),
            dma_reg::PITCH_OUT => self.pitch_out = i32::from_le_bytes(arg.to_le_bytes()),
            dma_reg::LINE_LENGTH_IN => self.line_length_in = arg,
            dma_reg::LINE_COUNT => self.line_count = arg,
            dma_reg::REMAP_CONST_A => self.remap_const_a = arg,
            dma_reg::REMAP_CONST_B => self.remap_const_b = arg,
            dma_reg::REMAP_COMPONENTS => self.remap_components = arg,
            dma_reg::DST_BLOCK_SIZE => self.dst_block_size = arg,
            dma_reg::DST_WIDTH => self.dst_width = arg,
            dma_reg::DST_HEIGHT => self.dst_height = arg,
            dma_reg::DST_DEPTH => self.dst_depth = arg,
            dma_reg::DST_LAYER => self.dst_layer = arg,
            dma_reg::DST_ORIGIN => self.dst_origin = arg,
            dma_reg::SRC_BLOCK_SIZE => self.src_block_size = arg,
            dma_reg::SRC_WIDTH => self.src_width = arg,
            dma_reg::SRC_HEIGHT => self.src_height = arg,
            dma_reg::SRC_DEPTH => self.src_depth = arg,
            dma_reg::SRC_LAYER => self.src_layer = arg,
            dma_reg::SRC_ORIGIN => self.src_origin = arg,
            _ => {
                return Err(MaxwellFrontError::UnsupportedMethod { class, method });
            }
        }
        Ok(DmaLaunchOutcome::default())
    }

    fn launch_dma(
        &self,
        raw: u32,
        turing_gob_swap: bool,
    ) -> Result<DmaLaunchOutcome, MaxwellFrontError> {
        let launch = LaunchDma::decode(raw)?;
        if launch.src_type_physical || launch.dst_type_physical {
            return Err(MaxwellFrontError::InvalidDmaConfig(
                "physical DMA addresses are not supported",
            ));
        }
        if launch.semaphore_reduction_enable {
            return Err(MaxwellFrontError::InvalidDmaConfig(
                "DMA semaphore reduction is not supported",
            ));
        }
        let interrupt = match DmaInterruptType::try_from_u8(launch.interrupt_type)? {
            DmaInterruptType::None => None,
            kind @ (DmaInterruptType::Blocking | DmaInterruptType::NonBlocking) => Some(kind),
        };

        let transfer = if launch.transfer_type == DmaTransferType::None {
            None
        } else {
            self.decode_transfer(launch, turing_gob_swap)?
        };

        let query = match launch.semaphore_type {
            DmaSemaphoreType::None => None,
            DmaSemaphoreType::ReleaseOneWord => {
                Some(self.decode_query(ByteLen::new(4), launch.flush_enable)?)
            }
            DmaSemaphoreType::ReleaseFourWord => {
                Some(self.decode_query(ByteLen::new(16), launch.flush_enable)?)
            }
        };

        Ok(DmaLaunchOutcome {
            transfer,
            query,
            interrupt,
            flush_enable: launch.flush_enable,
        })
    }

    fn decode_transfer(
        &self,
        launch: LaunchDma,
        turing_gob_swap: bool,
    ) -> Result<Option<DmaTransferOutcome>, MaxwellFrontError> {
        // Hardware MaxwellDMA treats zero-length transfers as a no-op while still running
        // any attached semaphore release in `launch_dma`.
        if self.line_length_in == 0 || (launch.multi_line_enable && self.line_count == 0) {
            return Ok(None);
        }
        let remap = if launch.remap_enable {
            Some(DmaRemapControl::decode(self.remap_components)?)
        } else {
            None
        };
        let (src_bpp, dst_bpp) = match remap {
            Some(ctrl) => remap_bytes_per_element(ctrl)?,
            None => (1, 1),
        };

        if let Some(ctrl) = remap
            && is_constant_clear(ctrl)
        {
            return self
                .decode_clear(launch, ctrl, dst_bpp, turing_gob_swap)
                .map(Some);
        }
        self.decode_copy(launch, remap, src_bpp, dst_bpp, turing_gob_swap)
            .map(Some)
    }

    fn decode_clear(
        &self,
        launch: LaunchDma,
        remap: DmaRemapControl,
        dst_bpp: u64,
        turing_gob_swap: bool,
    ) -> Result<DmaTransferOutcome, MaxwellFrontError> {
        let dst_va = combine_gpu_va_40(self.offset_out_high, self.offset_out_low, "dma_clear_dst")?;
        let (dst_layout, byte_len, write_range) =
            self.decode_dst_operand(launch, dst_bpp, dst_va, "dma_clear_dst")?;
        let line_count = if launch.multi_line_enable {
            self.line_count
        } else {
            1
        };
        Ok(DmaTransferOutcome::Clear(
            DmaClearOp {
                dst_va,
                dst_layout,
                byte_len,
                line_length_in: self.line_length_in,
                line_count,
                const_a: self.remap_const_a,
                const_b: self.remap_const_b,
                remap,
                multi_line: launch.multi_line_enable,
                flush_enable: launch.flush_enable,
                turing_gob_swap,
            },
            write_range,
        ))
    }

    fn decode_copy(
        &self,
        launch: LaunchDma,
        remap: Option<DmaRemapControl>,
        src_bpp: u64,
        dst_bpp: u64,
        turing_gob_swap: bool,
    ) -> Result<DmaTransferOutcome, MaxwellFrontError> {
        let src_va = combine_gpu_va_40(self.offset_in_high, self.offset_in_low, "dma_copy_src")?;
        let dst_va = combine_gpu_va_40(self.offset_out_high, self.offset_out_low, "dma_copy_dst")?;
        let (src_layout, src_byte_len, read_range) =
            self.decode_src_operand(launch, src_bpp, src_va, "dma_copy_src")?;
        let (dst_layout, dst_byte_len, write_range) =
            self.decode_dst_operand(launch, dst_bpp, dst_va, "dma_copy_dst")?;
        let kind = if launch.multi_line_enable {
            match (launch.src_layout, launch.dst_layout) {
                (DmaMemoryLayout::Pitch, DmaMemoryLayout::Pitch) => DmaCopyKind::LinearToLinear,
                (DmaMemoryLayout::Pitch, DmaMemoryLayout::BlockLinear) => {
                    DmaCopyKind::PitchToBlockLinear
                }
                (DmaMemoryLayout::BlockLinear, DmaMemoryLayout::Pitch) => {
                    DmaCopyKind::BlockLinearToPitch
                }
                (DmaMemoryLayout::BlockLinear, DmaMemoryLayout::BlockLinear) => {
                    DmaCopyKind::BlockLinearToBlockLinear
                }
            }
        } else {
            DmaCopyKind::LinearToLinear
        };
        let line_count = if launch.multi_line_enable {
            self.line_count
        } else {
            1
        };
        Ok(DmaTransferOutcome::Copy(
            DmaCopyOp {
                kind,
                src_va,
                dst_va,
                src_byte_len,
                dst_byte_len,
                line_length_in: self.line_length_in,
                line_count,
                src_layout,
                dst_layout,
                remap: remap.map(|control| DmaRemapPayload {
                    control,
                    const_a: self.remap_const_a,
                    const_b: self.remap_const_b,
                }),
                multi_line: launch.multi_line_enable,
                flush_enable: launch.flush_enable,
                turing_gob_swap,
            },
            read_range,
            write_range,
        ))
    }

    fn decode_src_operand(
        &self,
        launch: LaunchDma,
        bpp: u64,
        va: GpuVAddr,
        context: &'static str,
    ) -> Result<(DmaOperandLayout, ByteLen, GpuVAddrRange), MaxwellFrontError> {
        self.decode_operand(
            launch.multi_line_enable,
            bpp,
            va,
            context,
            DmaOperandRegs {
                layout: launch.src_layout,
                pitch: self.pitch_in,
                block_size_raw: self.src_block_size,
                width: self.src_width,
                height: self.src_height,
                depth: self.src_depth,
                layer: self.src_layer,
                origin_raw: self.src_origin,
            },
        )
    }

    fn decode_dst_operand(
        &self,
        launch: LaunchDma,
        bpp: u64,
        va: GpuVAddr,
        context: &'static str,
    ) -> Result<(DmaOperandLayout, ByteLen, GpuVAddrRange), MaxwellFrontError> {
        self.decode_operand(
            launch.multi_line_enable,
            bpp,
            va,
            context,
            DmaOperandRegs {
                layout: launch.dst_layout,
                pitch: self.pitch_out,
                block_size_raw: self.dst_block_size,
                width: self.dst_width,
                height: self.dst_height,
                depth: self.dst_depth,
                layer: self.dst_layer,
                origin_raw: self.dst_origin,
            },
        )
    }

    fn decode_operand(
        &self,
        multi_line: bool,
        bpp: u64,
        va: GpuVAddr,
        context: &'static str,
        regs: DmaOperandRegs,
    ) -> Result<(DmaOperandLayout, ByteLen, GpuVAddrRange), MaxwellFrontError> {
        if !multi_line {
            let bytes = u64::from(self.line_length_in)
                .checked_mul(bpp)
                .ok_or(MaxwellFrontError::InvalidDmaConfig("DMA size overflow"))?;
            let byte_len = ByteLen::new(bytes);
            let range = make_gpu_range(context, va, byte_len)?;
            return Ok((DmaOperandLayout::Linear1D, byte_len, range));
        }
        match regs.layout {
            DmaMemoryLayout::Pitch => {
                let line_bytes = u64::from(self.line_length_in)
                    .checked_mul(bpp)
                    .ok_or(MaxwellFrontError::InvalidDmaConfig("DMA line overflow"))?;
                let (span, range) = linear_multiline_span_and_range(
                    context,
                    va,
                    line_bytes,
                    self.line_count,
                    regs.pitch,
                )?;
                Ok((DmaOperandLayout::Pitch2D { pitch: regs.pitch }, span, range))
            }
            DmaMemoryLayout::BlockLinear => {
                let [lo0, lo1, hi0, hi1] = regs.origin_raw.to_le_bytes();
                let origin_x = u16::from_le_bytes([lo0, lo1]);
                let origin_y = u16::from_le_bytes([hi0, hi1]);
                validate_block_linear_bounds(BlockLinearBounds {
                    width: regs.width,
                    height: regs.height,
                    depth: regs.depth,
                    layer: regs.layer,
                    origin_x: u32::from(origin_x),
                    origin_y: u32::from(origin_y),
                    line_length: self.line_length_in,
                    line_count: self.line_count,
                })?;
                let block_size = DmaBlockSize::decode(regs.block_size_raw);
                let width_bytes = scaled_block_width_bytes(regs.width, bpp)?;
                let footprint = block_linear_footprint_bytes(
                    width_bytes,
                    regs.height,
                    regs.depth,
                    block_size.height_log2,
                    block_size.depth_log2,
                )?;
                let range = make_gpu_range(context, va, footprint)?;
                Ok((
                    DmaOperandLayout::BlockLinear {
                        block_size,
                        width: regs.width,
                        height: regs.height,
                        depth: regs.depth,
                        layer: regs.layer,
                        origin_x,
                        origin_y,
                    },
                    footprint,
                    range,
                ))
            }
        }
    }

    fn decode_query(
        &self,
        byte_len: ByteLen,
        flush_enable: bool,
    ) -> Result<(DmaQueryReport, GpuVAddrRange), MaxwellFrontError> {
        let addr = combine_gpu_va_40(
            self.semaphore_addr_high,
            self.semaphore_addr_low,
            "dma_semaphore",
        )?;
        let range = make_gpu_range("dma_semaphore", addr, byte_len)?;
        Ok((
            DmaQueryReport {
                addr,
                payload: self.semaphore_payload,
                byte_len,
                flush_enable,
            },
            range,
        ))
    }
}

#[derive(Clone, Copy)]
struct DmaOperandRegs {
    layout: DmaMemoryLayout,
    pitch: i32,
    block_size_raw: u32,
    width: u32,
    height: u32,
    depth: u32,
    layer: u32,
    origin_raw: u32,
}

#[derive(Clone, Copy)]
struct BlockLinearBounds {
    width: u32,
    height: u32,
    depth: u32,
    layer: u32,
    origin_x: u32,
    origin_y: u32,
    line_length: u32,
    line_count: u32,
}

/// Validates block-linear surface sub-rectangle and layer bounds.
///
/// Hardware contract (`clb0b5.h`, `Vibeden/src/video_core/engines/maxwell_dma.cpp`):
/// - For 3D surfaces and 2D texture arrays, guests program `depth = num_layers` and select a slice
///   with `layer < depth`.
/// - When the base GPU VA (`OFFSET_IN` / `OFFSET_OUT` / `DST_ADDR`) is already offset to the
///   target slice, guests program `depth = 1` and `layer = 0`.
fn validate_block_linear_bounds(bounds: BlockLinearBounds) -> Result<(), MaxwellFrontError> {
    if bounds.layer >= bounds.depth {
        return Err(MaxwellFrontError::InvalidDmaConfig(
            "block-linear layer >= depth",
        ));
    }
    let x_end = u64::from(bounds.origin_x)
        .checked_add(u64::from(bounds.line_length))
        .ok_or(MaxwellFrontError::InvalidDmaConfig(
            "block-linear x bounds overflow",
        ))?;
    if x_end > u64::from(bounds.width) {
        return Err(MaxwellFrontError::InvalidDmaConfig(
            "block-linear origin_x + line_length exceeds width",
        ));
    }
    let y_end = u64::from(bounds.origin_y)
        .checked_add(u64::from(bounds.line_count))
        .ok_or(MaxwellFrontError::InvalidDmaConfig(
            "block-linear y bounds overflow",
        ))?;
    if y_end > u64::from(bounds.height) {
        return Err(MaxwellFrontError::InvalidDmaConfig(
            "block-linear origin_y + line_count exceeds height",
        ));
    }
    Ok(())
}

fn is_constant_clear(remap: DmaRemapControl) -> bool {
    remap
        .dst_components
        .iter()
        .take(usize::from(remap.dst_component_count))
        .all(|swz| {
            matches!(
                swz,
                DmaRemapSwizzle::ConstA | DmaRemapSwizzle::ConstB | DmaRemapSwizzle::NoWrite
            )
        })
}

fn linear_multiline_span_and_range(
    context: &'static str,
    va: GpuVAddr,
    line_bytes: u64,
    line_count: u32,
    pitch: i32,
) -> Result<(ByteLen, GpuVAddrRange), MaxwellFrontError> {
    if line_count == 1 {
        let len = ByteLen::new(line_bytes);
        let range = make_gpu_range(context, va, len)?;
        return Ok((len, range));
    }
    let abs_pitch = u64::from(pitch.unsigned_abs());
    if abs_pitch < line_bytes {
        return Err(MaxwellFrontError::InvalidDmaConfig("under-sized DMA pitch"));
    }
    let row_distance = u64::from(line_count.wrapping_sub(1))
        .checked_mul(abs_pitch)
        .ok_or(MaxwellFrontError::InvalidDmaConfig(
            "DMA linear span overflow",
        ))?;
    let span = row_distance
        .checked_add(line_bytes)
        .ok_or(MaxwellFrontError::InvalidDmaConfig(
            "DMA linear span overflow",
        ))?;
    let len = ByteLen::new(span);
    let range_start = if pitch.is_negative() {
        va.get()
            .checked_sub(row_distance)
            .ok_or(MaxwellFrontError::InvalidAddressRange {
                context,
                gpu_va: va,
                len,
            })?
    } else {
        va.get()
    };
    let range = make_gpu_range(context, GpuVAddr::new(range_start), len)?;
    Ok((len, range))
}

fn scaled_block_width_bytes(width_elements: u32, bpp: u64) -> Result<u32, MaxwellFrontError> {
    let scaled =
        u64::from(width_elements)
            .checked_mul(bpp)
            .ok_or(MaxwellFrontError::InvalidDmaConfig(
                "DMA block-linear width overflow",
            ))?;
    u32::try_from(scaled)
        .map_err(|_| MaxwellFrontError::InvalidDmaConfig("DMA block-linear width exceeds u32"))
}

#[cfg(test)]
mod tests {
    use crate::maxwell::{
        BlockLinearRuns, BlockLinearSubrect, BlockLinearSurfaceDesc, swizzle_subrect_with_gob_swap,
    };
    use viberden_hw_spec::maxwell::{
        DmaBlockSize, DmaRemapControl, DmaRemapSwizzle, MaxwellEngineClass, dma_reg, i2m_reg,
    };
    use viberden_types::{ByteLen, GpuVAddr};

    use super::{
        DmaCopyKind, DmaOperandLayout, DmaRemapPayload, DmaTransferOutcome, I2mLayout,
        MaxwellDmaState, MaxwellI2mState, block_linear_footprint_bytes,
        block_linear_rows_extent_bytes, remap_bytes_per_element,
    };
    use crate::maxwell::MaxwellFrontError;

    fn pack_origin(x: u16, y: u16) -> u32 {
        u32::from(x) | (u32::from(y) << 16)
    }

    fn pack_remap(swz: [u32; 4], comp_size_bytes: u32, src_comps: u32, dst_comps: u32) -> u32 {
        swz[0]
            | (swz[1] << 4)
            | (swz[2] << 8)
            | (swz[3] << 12)
            | (comp_size_bytes.saturating_sub(1) << 16)
            | (src_comps.saturating_sub(1) << 20)
            | (dst_comps.saturating_sub(1) << 24)
    }

    #[test]
    fn rows_end_with_the_last_gob_of_the_last_column_that_holds_one() {
        let rows = |width_bytes, height, log2| {
            block_linear_rows_extent_bytes(width_bytes, height, log2).map(ByteLen::get)
        };
        // 240x135 of 4 bytes, blocks of 16 GOBs: 15 columns, two blocks, 7 rows in the last one.
        assert_eq!(rows(960, 135, 4), Ok(0x3_C000 - 15 * 512));
        // A block that is full of rows has nothing after them.
        assert_eq!(rows(960, 256, 4), Ok(0x3_C000));
        assert_eq!(rows(960, 249, 4), Ok(0x3_C000));
        assert_eq!(rows(960, 248, 4), Ok(0x3_C000 - 512));
        // Blocks of one GOB never have room left, whatever the height.
        assert_eq!(rows(64, 9, 0), Ok(2 * 512));
        assert_eq!(rows(64, 1, 5), Ok(512));
        assert_eq!(rows(64, 8, 5), Ok(512));
        assert_eq!(rows(64, 9, 5), Ok(2 * 512));
        assert!(rows(0, 8, 0).is_err());
        assert!(rows(64, 0, 0).is_err());
        assert!(rows(64, 8, 6).is_err());
    }

    #[test]
    fn block_linear_footprint_edges_and_rejections() {
        // 1 GOB: 64 B x 8 lines x 1 slice = 512 B.
        assert_eq!(
            block_linear_footprint_bytes(64, 8, 1, 0, 0),
            Ok(ByteLen::new(512))
        );
        // Non-multiples round up to GOB/block boundaries: 2 x 2 x 1 x 512 = 2048 B.
        assert_eq!(
            block_linear_footprint_bytes(65, 9, 1, 0, 0),
            Ok(ByteLen::new(2048))
        );
        // Max valid log2 (5, 5): block_lines = 256, block_slices = 32, block_bytes = 524_288.
        assert_eq!(
            block_linear_footprint_bytes(1, 1, 1, 5, 5),
            Ok(ByteLen::new(524_288))
        );
        assert_eq!(
            block_linear_footprint_bytes(128, 257, 33, 5, 5),
            Ok(ByteLen::new(2 * 2 * 2 * 524_288))
        );

        // Zero dimensions and log2 > 5 fail closed.
        assert!(matches!(
            block_linear_footprint_bytes(0, 8, 1, 0, 0),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert!(matches!(
            block_linear_footprint_bytes(64, 0, 1, 0, 0),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert!(matches!(
            block_linear_footprint_bytes(64, 8, 0, 0, 0),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert!(matches!(
            block_linear_footprint_bytes(64, 8, 1, 6, 0),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert!(matches!(
            block_linear_footprint_bytes(64, 8, 1, 0, 6),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        // u64 overflow fails closed.
        assert!(matches!(
            block_linear_footprint_bytes(u32::MAX, u32::MAX, u32::MAX, 5, 5),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
    }

    #[test]
    fn a_lone_slice_of_a_volume_leaves_the_other_slices_out() {
        // 3 GOBs wide, 2 blocks of 2 GOBs high, blocks of 4 slices: 6 runs of 1 KiB, 4 KiB apart.
        let runs = BlockLinearRuns::new(192, 32, 1, 1, 2).expect("runs");
        let found: Vec<_> = runs.iter().collect();
        let expected: Vec<_> = (0..6).map(|i| (i * 4096, 1024)).collect();
        assert_eq!(found, expected);
        assert_eq!(runs.total(), ByteLen::new(6 * 1024));
        assert_eq!(runs.extent(), ByteLen::new(5 * 4096 + 1024));
        assert!(!runs.is_contiguous());

        // The runs together are the surface with blocks one slice deep.
        let (width, height) = (192u32, 32u32);
        let linear: Vec<u8> = (0..width * height).map(|i| (i % 251) as u8).collect();
        let swizzle = |block_depth_log2: u8, len: ByteLen| {
            let mut out = vec![0u8; usize::try_from(len.get()).expect("len")];
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: width,
                    height,
                    depth: 1,
                    block_height_log2: 1,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: width,
                num_lines: height,
                pitch_linear: width,
                reverse_linear_rows: false,
            };
            swizzle_subrect_with_gob_swap(&mut out, &linear, rect, false).expect("swizzle");
            out
        };
        let whole_blocks = block_linear_footprint_bytes(192, 32, 1, 1, 2).expect("footprint");
        let spread = swizzle(2, whole_blocks);
        let joined: Vec<u8> = found
            .iter()
            .flat_map(|&(at, len)| {
                let at = usize::try_from(at).expect("run start");
                spread[at..]
                    .iter()
                    .take(usize::try_from(len).expect("run length"))
            })
            .copied()
            .collect();
        assert_eq!(joined, swizzle(0, runs.total()));
    }

    #[test]
    fn a_surface_with_no_other_slices_is_one_run() {
        for (depth, block_depth_log2) in [(1, 0), (4, 2), (3, 0)] {
            let runs = BlockLinearRuns::new(192, 32, depth, 1, block_depth_log2).expect("runs");
            let footprint = block_linear_footprint_bytes(192, 32, depth, 1, block_depth_log2);
            assert!(runs.is_contiguous());
            assert_eq!(Ok(runs.extent()), footprint);
            assert_eq!(Ok(runs.total()), footprint);
        }
        assert!(BlockLinearRuns::new(192, 32, 0, 1, 0).is_err());
        assert!(BlockLinearRuns::new(192, 32, 1, 1, 6).is_err());
    }

    #[test]
    fn slice_runs_are_carved_from_physical_ranges_in_order() {
        // 2 runs of 512 bytes, 2048 bytes apart.
        let runs = BlockLinearRuns::new(128, 8, 1, 0, 2).expect("runs");
        assert_eq!(
            runs.carve(&[(0x1000, 0xA00)]),
            [(0x1000, 0x200), (0x1800, 0x200)]
        );
        // The first run crosses from one range to another; the second is in a later one.
        assert_eq!(
            runs.carve(&[(0x9000, 0x100), (0x5000, 0x300), (0x7000, 0x600)]),
            [(0x9000, 0x100), (0x5000, 0x100), (0x7400, 0x200)]
        );
        // Neighbours in memory become one range.
        assert_eq!(
            runs.carve(&[(0x5000, 0x200), (0x3000, 0x600), (0x5200, 0x200)]),
            [(0x5000, 0x400)]
        );
    }

    #[test]
    fn remap_bytes_per_element_validation() {
        let valid = DmaRemapControl {
            dst_components: [DmaRemapSwizzle::SrcX; 4],
            component_size_bytes: 2,
            src_component_count: 3,
            dst_component_count: 4,
        };
        assert_eq!(remap_bytes_per_element(valid), Ok((6, 8)));

        for bad in [
            DmaRemapControl {
                component_size_bytes: 0,
                ..valid
            },
            DmaRemapControl {
                src_component_count: 0,
                ..valid
            },
            DmaRemapControl {
                dst_component_count: 0,
                ..valid
            },
        ] {
            assert!(matches!(
                remap_bytes_per_element(bad),
                Err(MaxwellFrontError::InvalidDmaConfig(_))
            ));
        }
    }

    #[test]
    fn i2m_linear_multiline_block_linear_and_error_cases() {
        let mut i2m = MaxwellI2mState::default();
        assert_eq!(i2m.active_progress(), None);

        // Data without active launch fails closed.
        assert!(matches!(
            i2m.call_method(i2m_reg::LOAD_INLINE_DATA, 0x1234_5678, 1024),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));

        // Linear multi-line: line_length=16, line_count=3, pitch=64 => expected=48, span=144.
        // Also test exact boundary expected_bytes == max_upload_bytes (48) and high=0xFF.
        for (reg, val) in [
            (i2m_reg::LINE_LENGTH_IN, 16),
            (i2m_reg::LINE_COUNT, 3),
            (i2m_reg::DST_ADDR_HIGH, 0xFF),
            (i2m_reg::DST_ADDR_LOW, 0x0000_2000),
            (i2m_reg::DST_PITCH, 64),
            (i2m_reg::LAUNCH_EXEC, 1),
        ] {
            assert_eq!(i2m.call_method(reg, val, 48), Ok(None));
        }
        assert_eq!(i2m.active_progress(), Some((0, 48)));
        // Launching again while partially active resets the previous upload cleanly
        // (hardware Upload::State::ProcessExec resets write_offset = 0).
        assert_eq!(
            i2m.call_method(i2m_reg::LOAD_INLINE_DATA, 0xDEAD_BEEF, 1024),
            Ok(None)
        );
        assert_eq!(i2m.active_progress(), Some((4, 48)));
        assert_eq!(i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024), Ok(None));
        assert_eq!(i2m.active_progress(), Some((0, 48)));

        let mut completed = None;
        for w in 0_u32..12 {
            completed = i2m
                .call_method(i2m_reg::LOAD_INLINE_DATA, w, 1024)
                .ok()
                .flatten();
        }
        assert_eq!(i2m.active_progress(), None);
        assert!(completed.is_some());
        if let Some((op, range)) = completed {
            assert_eq!(op.dst_va, GpuVAddr::new(0x00FF_0000_2000));
            assert_eq!(
                op.layout,
                I2mLayout::Linear {
                    pitch: 64,
                    line_length: 16,
                    line_count: 3,
                }
            );
            assert_eq!(op.bytes.len(), 48);
            assert_eq!(range.len(), ByteLen::new(144));
        }

        // Exact boundary dst_pitch == line_length_in succeeds for multi-line; dst_pitch < fails.
        assert_eq!(i2m.call_method(i2m_reg::DST_PITCH, 16, 1024), Ok(None));
        assert_eq!(i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024), Ok(None));
        for w in 0_u32..12 {
            let _ = i2m.call_method(i2m_reg::LOAD_INLINE_DATA, w, 1024);
        }

        // Block-linear I2M launch (arg bit 0 = 0) produces I2mLayout::BlockLinear.
        for (reg, val) in [
            (i2m_reg::LINE_LENGTH_IN, 4),
            (i2m_reg::LINE_COUNT, 1),
            (i2m_reg::DST_BLOCK_SIZE, 0),
            (i2m_reg::DST_WIDTH, 64),
            (i2m_reg::DST_HEIGHT, 8),
            (i2m_reg::DST_DEPTH, 1),
            (i2m_reg::LAUNCH_EXEC, 0),
        ] {
            assert_eq!(i2m.call_method(reg, val, 1024), Ok(None));
        }
        let bl_done = i2m.call_method(i2m_reg::LOAD_INLINE_DATA, 0x1234_5678, 1024);
        assert!(matches!(
            bl_done,
            Ok(Some((op, range)))
                if matches!(op.layout, I2mLayout::BlockLinear { .. })
                    && range.len() == ByteLen::new(512)
        ));

        // dst_pitch < line_length_in fails closed for multi-line.
        let _ = i2m.call_method(i2m_reg::LINE_LENGTH_IN, 16, 1024);
        let _ = i2m.call_method(i2m_reg::LINE_COUNT, 3, 1024);
        let _ = i2m.call_method(i2m_reg::DST_PITCH, 12, 1024);
        assert!(matches!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));

        // Exceeding max_upload_bytes fails closed.
        let _ = i2m.call_method(i2m_reg::DST_PITCH, 64, 1024);
        assert!(matches!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 32),
            Err(MaxwellFrontError::LimitExceeded {
                field: "max_i2m_upload_bytes",
                actual: 48,
                limit: 32,
            })
        ));

        // Zero line_length / line_count is a valid hardware no-op/reset (clears active upload),
        // while unsupported method still fails closed.
        let _ = i2m.call_method(i2m_reg::LINE_LENGTH_IN, 4, 1024);
        let _ = i2m.call_method(i2m_reg::LINE_COUNT, 1, 1024);
        assert_eq!(i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024), Ok(None));
        assert_eq!(i2m.active_progress(), Some((0, 4)));
        let _ = i2m.call_method(i2m_reg::LINE_LENGTH_IN, 0, 1024);
        assert_eq!(i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024), Ok(None));
        assert_eq!(i2m.active_progress(), None);

        let _ = i2m.call_method(i2m_reg::LINE_LENGTH_IN, 4, 1024);
        let _ = i2m.call_method(i2m_reg::LINE_COUNT, 1, 1024);
        assert_eq!(i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024), Ok(None));
        assert_eq!(i2m.active_progress(), Some((0, 4)));
        let _ = i2m.call_method(i2m_reg::LINE_COUNT, 0, 1024);
        assert_eq!(i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024), Ok(None));
        assert_eq!(i2m.active_progress(), None);

        assert_eq!(
            i2m.call_method(0x007F, 0, 1024),
            Err(MaxwellFrontError::UnsupportedMethod {
                class: MaxwellEngineClass::KeplerInlineToMemory,
                method: 0x007F,
            })
        );
    }

    #[test]
    fn dma_zero_length_transfer_is_noop_and_preserves_semaphore_release() {
        let mut dma = MaxwellDmaState::default();
        assert!(dma.call_method(dma_reg::SEMAPHORE_ADDR_HIGH, 0x00).is_ok());
        assert!(dma.call_method(dma_reg::SEMAPHORE_ADDR_LOW, 0x1000).is_ok());
        assert!(
            dma.call_method(dma_reg::SEMAPHORE_PAYLOAD, 0xCAFE_BABE)
                .is_ok()
        );
        assert!(dma.call_method(dma_reg::OFFSET_IN_LOW, 0x2000).is_ok());
        assert!(dma.call_method(dma_reg::OFFSET_OUT_LOW, 0x3000).is_ok());

        // 1D transfer with line_length_in == 0 and ReleaseOneWord semaphore (bits [4:3] = 1).
        assert!(dma.call_method(dma_reg::LINE_LENGTH_IN, 0).is_ok());
        let launch_1d = 2 | (1 << 3); // transfer_type=NonPipelined(2), semaphore=ReleaseOneWord(1)
        let out_1d = dma.call_method(dma_reg::LAUNCH_DMA, launch_1d).unwrap();
        assert_eq!(out_1d.transfer, None);
        assert!(matches!(
            out_1d.query,
            Some((report, _)) if report.payload == 0xCAFE_BABE && report.byte_len == ByteLen::new(4)
        ));

        // Multi-line transfer with line_length_in > 0 but line_count == 0 and ReleaseFourWord.
        assert!(dma.call_method(dma_reg::LINE_LENGTH_IN, 16).is_ok());
        assert!(dma.call_method(dma_reg::LINE_COUNT, 0).is_ok());
        let launch_2d = 2 | (2 << 3) | (1 << 9); // transfer_type=2, semaphore=ReleaseFourWord(2), multi_line=1
        let out_2d = dma.call_method(dma_reg::LAUNCH_DMA, launch_2d).unwrap();
        assert_eq!(out_2d.transfer, None);
        assert!(matches!(
            out_2d.query,
            Some((report, _)) if report.payload == 0xCAFE_BABE && report.byte_len == ByteLen::new(16)
        ));
    }

    #[test]
    fn dma_clear_bytes_not_words_and_multiline_pitch() {
        let mut dma = MaxwellDmaState::default();
        // CONST_A clear, component_size=4, dst_component_count=1, line_length_in=16 => 64 B.
        let remap_const_a = pack_remap([4, 6, 6, 6], 4, 1, 1);
        for (reg, val) in [
            (dma_reg::OFFSET_OUT_HIGH, 0),
            (dma_reg::OFFSET_OUT_LOW, 0x4000),
            (dma_reg::LINE_LENGTH_IN, 16),
            (dma_reg::REMAP_CONST_A, 0xDEAD_BEEF),
            (dma_reg::REMAP_CONST_B, 0xCAFE_BABE),
            (dma_reg::REMAP_COMPONENTS, remap_const_a),
        ] {
            let _ = dma.call_method(reg, val);
        }
        // transfer=Pipelined(1), dst=Pitch(bit 8), remap=1(bit 10), multi_line=0.
        let launch_1d = 1 | (1 << 8) | (1 << 10);
        let out_1d = dma.call_method(dma_reg::LAUNCH_DMA, launch_1d);
        assert!(matches!(
            out_1d,
            Ok(outcome) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Clear(clear, range))
                    if clear.byte_len == ByteLen::new(64)
                        && clear.dst_layout == DmaOperandLayout::Linear1D
                        && clear.line_length_in == 16
                        && clear.line_count == 1
                        && clear.const_a == 0xDEAD_BEEF
                        && clear.const_b == 0xCAFE_BABE
                        && !clear.multi_line
                        && range.len() == ByteLen::new(64)
            )
        ));

        // multi_line=1 linear: line_count=3, pitch_out=128 => (3-1)*128 + 64 = 320 B.
        let _ = dma.call_method(dma_reg::LINE_COUNT, 3);
        let _ = dma.call_method(dma_reg::PITCH_OUT, 128);
        let launch_2d = launch_1d | (1 << 9);
        let out_2d = dma.call_method(dma_reg::LAUNCH_DMA, launch_2d);
        assert!(matches!(
            out_2d,
            Ok(outcome) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Clear(clear, range))
                    if clear.byte_len == ByteLen::new(320)
                        && clear.dst_layout == DmaOperandLayout::Pitch2D { pitch: 128 }
                        && clear.line_length_in == 16
                        && clear.line_count == 3
                        && clear.multi_line
                        && range.len() == ByteLen::new(320)
            )
        ));

        // Undersized pitch_out (|pitch| < 64) fails closed; valid negative pitch_out (-128)
        // shifts the write range start backward by (line_count - 1) * |pitch_out| = 256 B.
        let _ = dma.call_method(dma_reg::PITCH_OUT, 60);
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_2d),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        let _ = dma.call_method(
            dma_reg::PITCH_OUT,
            u32::from_le_bytes((-60_i32).to_le_bytes()),
        );
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_2d),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        let _ = dma.call_method(
            dma_reg::PITCH_OUT,
            u32::from_le_bytes((-128_i32).to_le_bytes()),
        );
        let out_neg = dma.call_method(dma_reg::LAUNCH_DMA, launch_2d);
        assert!(matches!(
            out_neg,
            Ok(outcome) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Clear(clear, range))
                    if clear.dst_va == GpuVAddr::new(0x4000)
                        && clear.byte_len == ByteLen::new(320)
                        && clear.dst_layout == DmaOperandLayout::Pitch2D { pitch: -128 }
                        && range.gpu_va() == GpuVAddr::new(0x3F00)
                        && range.len() == ByteLen::new(320)
            )
        ));
    }

    #[test]
    fn dma_block_linear_clear_geometry_and_bounds() {
        let mut dma = MaxwellDmaState::default();
        let remap_const_a = pack_remap([4, 6, 6, 6], 4, 1, 1);
        for (reg, val) in [
            (dma_reg::OFFSET_OUT_HIGH, 0),
            (dma_reg::OFFSET_OUT_LOW, 0x4000),
            (dma_reg::LINE_LENGTH_IN, 16),
            (dma_reg::LINE_COUNT, 3),
            (dma_reg::REMAP_CONST_A, 0xDEAD_BEEF),
            (dma_reg::REMAP_CONST_B, 0xCAFE_BABE),
            (dma_reg::REMAP_COMPONENTS, remap_const_a),
            (dma_reg::DST_BLOCK_SIZE, 0),
            (dma_reg::DST_WIDTH, 16),
            (dma_reg::DST_HEIGHT, 8),
            (dma_reg::DST_DEPTH, 2),
            (dma_reg::DST_LAYER, 1),
            (dma_reg::DST_ORIGIN, pack_origin(0, 5)),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }
        let launch_bl = 1 | (1 << 9) | (1 << 10);
        let out_bl = dma.call_method(dma_reg::LAUNCH_DMA, launch_bl);
        assert!(matches!(
            out_bl,
            Ok(outcome) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Clear(clear, range))
                    if clear.byte_len == ByteLen::new(1024)
                        && clear.dst_layout
                            == DmaOperandLayout::BlockLinear {
                                block_size: DmaBlockSize::decode(0),
                                width: 16,
                                height: 8,
                                depth: 2,
                                layer: 1,
                                origin_x: 0,
                                origin_y: 5,
                            }
                        && clear.line_length_in == 16
                        && clear.line_count == 3
                        && range.len() == ByteLen::new(1024)
            )
        ));

        // Block-linear clear bounds rejections: layer >= depth, origin_x/y out of bounds.
        for (bad_reg, bad_val, restore_val) in [
            (dma_reg::DST_LAYER, 2, 1),
            (dma_reg::DST_ORIGIN, pack_origin(1, 5), pack_origin(0, 5)),
            (dma_reg::DST_ORIGIN, pack_origin(0, 6), pack_origin(0, 5)),
        ] {
            assert!(dma.call_method(bad_reg, bad_val).is_ok());
            assert!(matches!(
                dma.call_method(dma_reg::LAUNCH_DMA, launch_bl),
                Err(MaxwellFrontError::InvalidDmaConfig(_))
            ));
            assert!(dma.call_method(bad_reg, restore_val).is_ok());
        }
    }

    #[test]
    fn dma_copy_remap_separate_src_dst_bpp_and_rejections() {
        let mut dma = MaxwellDmaState::default();
        // component_size=2, src_count=3 => src_bpp=6; dst_count=4 => dst_bpp=8.
        let remap = pack_remap([0, 1, 2, 4], 2, 3, 4);
        for (reg, val) in [
            (dma_reg::OFFSET_IN_HIGH, 0),
            (dma_reg::OFFSET_IN_LOW, 0x1_0000),
            (dma_reg::OFFSET_OUT_HIGH, 0),
            (dma_reg::OFFSET_OUT_LOW, 0x2_0000),
            (dma_reg::LINE_LENGTH_IN, 10),
            (dma_reg::LINE_COUNT, 2),
            (dma_reg::PITCH_IN, 64),
            (dma_reg::PITCH_OUT, 128),
            (dma_reg::REMAP_COMPONENTS, remap),
            (dma_reg::SRC_BLOCK_SIZE, 1 << 4),
            (dma_reg::SRC_WIDTH, 10),
            (dma_reg::SRC_HEIGHT, 16),
            (dma_reg::SRC_DEPTH, 1),
            (dma_reg::SRC_LAYER, 0),
            (dma_reg::SRC_ORIGIN, 0),
            (dma_reg::DST_BLOCK_SIZE, 0),
            (dma_reg::DST_WIDTH, 10),
            (dma_reg::DST_HEIGHT, 8),
            (dma_reg::DST_DEPTH, 1),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }

        // Linear multi-line: src = 1*64 + 60 = 124 B, dst = 1*128 + 80 = 208 B.
        let launch_lin = 1 | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10);
        let lin = dma.call_method(dma_reg::LAUNCH_DMA, launch_lin);
        assert!(matches!(
            lin,
            Ok(outcome) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Copy(copy, rd, wr))
                    if copy.kind == DmaCopyKind::LinearToLinear
                        && copy.src_byte_len == ByteLen::new(124)
                        && copy.dst_byte_len == ByteLen::new(208)
                        && rd.len() == ByteLen::new(124)
                        && wr.len() == ByteLen::new(208)
            )
        ));

        // Block-linear multi-line: src height_log2=1 (16 lines = 1024 B), dst 2 GOBs = 1024 B.
        let launch_bl = 1 | (1 << 9) | (1 << 10);
        let bl = dma.call_method(dma_reg::LAUNCH_DMA, launch_bl);
        assert!(matches!(
            bl,
            Ok(outcome) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Copy(copy, rd, wr))
                    if copy.kind == DmaCopyKind::BlockLinearToBlockLinear
                        && copy.src_byte_len == ByteLen::new(1024)
                        && copy.dst_byte_len == ByteLen::new(1024)
                        && rd.len() == ByteLen::new(1024)
                        && wr.len() == ByteLen::new(1024)
            )
        ));

        // Undersized negative pitch_in (|-59| < 60) fails closed; valid negative pitch_in (-64)
        // succeeds and shifts the read range start backward by 64 B.
        let _ = dma.call_method(
            dma_reg::PITCH_IN,
            u32::from_le_bytes((-59_i32).to_le_bytes()),
        );
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_lin),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        let _ = dma.call_method(
            dma_reg::PITCH_IN,
            u32::from_le_bytes((-64_i32).to_le_bytes()),
        );
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_lin),
            Ok(outcome) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Copy(copy, rd, wr))
                    if copy.src_va == GpuVAddr::new(0x1_0000)
                        && copy.src_layout == DmaOperandLayout::Pitch2D { pitch: -64 }
                        && copy.src_byte_len == ByteLen::new(124)
                        && rd.gpu_va() == GpuVAddr::new(0xFFC0)
                        && rd.len() == ByteLen::new(124)
                        && wr.gpu_va() == GpuVAddr::new(0x2_0000)
                        && wr.len() == ByteLen::new(208)
            )
        ));
        let _ = dma.call_method(dma_reg::PITCH_IN, 64);

        // Physical src/dst and semaphore reduction fail closed.
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, 1 << 12),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, 1 << 13),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, 1 << 19),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));

        // Upper address bits [8..32) != 0 fail closed.
        let _ = dma.call_method(dma_reg::OFFSET_IN_HIGH, 0x100);
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, 1),
            Err(MaxwellFrontError::InvalidAddressRange { .. })
        ));
        let _ = dma.call_method(dma_reg::OFFSET_IN_HIGH, 0);

        // Unsupported DMA method fails closed.
        assert_eq!(
            dma.call_method(0x01FF, 0),
            Err(MaxwellFrontError::UnsupportedMethod {
                class: MaxwellEngineClass::MaxwellDma,
                method: 0x01FF,
            })
        );
    }

    #[test]
    fn dma_pitch2d_distinct_geometry_and_mixed_remap_constants() {
        let mut dma = MaxwellDmaState::default();
        for (reg, val) in [
            (dma_reg::OFFSET_IN_HIGH, 0),
            (dma_reg::OFFSET_IN_LOW, 0x1_0000),
            (dma_reg::OFFSET_OUT_HIGH, 0),
            (dma_reg::OFFSET_OUT_LOW, 0x2_0000),
            (dma_reg::LINE_COUNT, 2),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }
        // transfer=Pipelined(1), src=Pitch(bit 7), dst=Pitch(bit 8), multi_line=1(bit 9).
        let launch_pitch_2d = 1 | (1 << 7) | (1 << 8) | (1 << 9);

        // Case A: (line_length_in=4, pitch_in=12, pitch_out=12) => span = 12 + 4 = 16 B.
        for (reg, val) in [
            (dma_reg::LINE_LENGTH_IN, 4),
            (dma_reg::PITCH_IN, 12),
            (dma_reg::PITCH_OUT, 12),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }
        let out_a = dma.call_method(dma_reg::LAUNCH_DMA, launch_pitch_2d);
        let Ok(out_a) = out_a else {
            assert!(out_a.is_ok());
            return;
        };

        // Case B: (line_length_in=8, pitch_in=8, pitch_out=8) => span = 8 + 8 = 16 B (same footprint!).
        for (reg, val) in [
            (dma_reg::LINE_LENGTH_IN, 8),
            (dma_reg::PITCH_IN, 8),
            (dma_reg::PITCH_OUT, 8),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }
        let out_b = dma.call_method(dma_reg::LAUNCH_DMA, launch_pitch_2d);
        let Ok(out_b) = out_b else {
            assert!(out_b.is_ok());
            return;
        };

        assert_ne!(out_a.transfer, out_b.transfer);
        assert!(matches!(
            out_a.transfer,
            Some(DmaTransferOutcome::Copy(copy, _, _))
                if copy.src_byte_len == ByteLen::new(16)
                    && copy.dst_byte_len == ByteLen::new(16)
                    && copy.line_length_in == 4
                    && copy.line_count == 2
                    && copy.src_layout == DmaOperandLayout::Pitch2D { pitch: 12 }
                    && copy.dst_layout == DmaOperandLayout::Pitch2D { pitch: 12 }
                    && copy.remap.is_none()
        ));
        assert!(matches!(
            out_b.transfer,
            Some(DmaTransferOutcome::Copy(copy, _, _))
                if copy.src_byte_len == ByteLen::new(16)
                    && copy.dst_byte_len == ByteLen::new(16)
                    && copy.line_length_in == 8
                    && copy.line_count == 2
                    && copy.src_layout == DmaOperandLayout::Pitch2D { pitch: 8 }
                    && copy.dst_layout == DmaOperandLayout::Pitch2D { pitch: 8 }
                    && copy.remap.is_none()
        ));

        // Mixed remap (SRC_X + CONST_A + CONST_B) preserves const_a and const_b in DmaRemapPayload.
        let mixed_remap_raw = pack_remap([0, 4, 5, 6], 4, 1, 3);
        let expected_ctrl = DmaRemapControl::decode(mixed_remap_raw);
        assert!(expected_ctrl.is_ok());
        for (reg, val) in [
            (dma_reg::REMAP_CONST_A, 0xAAAA_1111),
            (dma_reg::REMAP_CONST_B, 0xBBBB_2222),
            (dma_reg::REMAP_COMPONENTS, mixed_remap_raw),
            (dma_reg::LINE_LENGTH_IN, 4),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }
        // 1D copy with remap enabled (bit 10).
        let launch_1d_remap = 1 | (1 << 7) | (1 << 8) | (1 << 10);
        let out_remap = dma.call_method(dma_reg::LAUNCH_DMA, launch_1d_remap);
        assert!(matches!(
            (out_remap, expected_ctrl),
            (
                Ok(outcome),
                Ok(ctrl),
            ) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Copy(copy, _, _))
                    if copy.line_length_in == 4
                        && copy.line_count == 1
                        && copy.src_layout == DmaOperandLayout::Linear1D
                        && copy.dst_layout == DmaOperandLayout::Linear1D
                        && copy.remap
                            == Some(DmaRemapPayload {
                                control: ctrl,
                                const_a: 0xAAAA_1111,
                                const_b: 0xBBBB_2222,
                            })
            )
        ));
    }

    #[test]
    fn dma_block_linear_copy_geometry_and_bounds_validation() {
        let mut dma = MaxwellDmaState::default();
        for (reg, val) in [
            (dma_reg::OFFSET_IN_HIGH, 0),
            (dma_reg::OFFSET_IN_LOW, 0x1_0000),
            (dma_reg::OFFSET_OUT_HIGH, 0),
            (dma_reg::OFFSET_OUT_LOW, 0x2_0000),
            (dma_reg::LINE_LENGTH_IN, 16),
            (dma_reg::LINE_COUNT, 4),
            (dma_reg::SRC_BLOCK_SIZE, 1 << 4),
            (dma_reg::SRC_WIDTH, 32),
            (dma_reg::SRC_HEIGHT, 16),
            (dma_reg::SRC_DEPTH, 3),
            (dma_reg::SRC_LAYER, 2),
            (dma_reg::SRC_ORIGIN, pack_origin(16, 12)),
            (dma_reg::DST_BLOCK_SIZE, 0),
            (dma_reg::DST_WIDTH, 20),
            (dma_reg::DST_HEIGHT, 8),
            (dma_reg::DST_DEPTH, 2),
            (dma_reg::DST_LAYER, 1),
            (dma_reg::DST_ORIGIN, pack_origin(4, 4)),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }
        // Exact boundary: src 16+16==32, 12+4==16, layer 2<3; dst 4+16==20, 4+4==8, layer 1<2.
        let launch_bl = 1 | (1 << 9);
        let ok = dma.call_method(dma_reg::LAUNCH_DMA, launch_bl);
        assert!(matches!(
            ok,
            Ok(outcome) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Copy(copy, _, _))
                    if copy.kind == DmaCopyKind::BlockLinearToBlockLinear
                        && copy.line_length_in == 16
                        && copy.line_count == 4
                        && copy.src_layout
                            == DmaOperandLayout::BlockLinear {
                                block_size: DmaBlockSize::decode(1 << 4),
                                width: 32,
                                height: 16,
                                depth: 3,
                                layer: 2,
                                origin_x: 16,
                                origin_y: 12,
                            }
                        && copy.dst_layout
                            == DmaOperandLayout::BlockLinear {
                                block_size: DmaBlockSize::decode(0),
                                width: 20,
                                height: 8,
                                depth: 2,
                                layer: 1,
                                origin_x: 4,
                                origin_y: 4,
                            }
            )
        ));

        // Reject src and dst layer >= depth, origin_x + line_length > width, origin_y + line_count > height.
        for (bad_reg, bad_val, restore_val) in [
            (dma_reg::SRC_LAYER, 3, 2),
            (
                dma_reg::SRC_ORIGIN,
                pack_origin(17, 12),
                pack_origin(16, 12),
            ),
            (
                dma_reg::SRC_ORIGIN,
                pack_origin(16, 13),
                pack_origin(16, 12),
            ),
            (dma_reg::DST_LAYER, 2, 1),
            (dma_reg::DST_ORIGIN, pack_origin(5, 4), pack_origin(4, 4)),
            (dma_reg::DST_ORIGIN, pack_origin(4, 5), pack_origin(4, 4)),
        ] {
            assert!(dma.call_method(bad_reg, bad_val).is_ok());
            assert!(matches!(
                dma.call_method(dma_reg::LAUNCH_DMA, launch_bl),
                Err(MaxwellFrontError::InvalidDmaConfig(_))
            ));
            assert!(dma.call_method(bad_reg, restore_val).is_ok());
        }
    }

    #[test]
    fn i2m_block_linear_distinct_line_geometry_and_bounds() {
        let mut i2m = MaxwellI2mState::default();
        for (reg, val) in [
            (i2m_reg::DST_ADDR_HIGH, 0),
            (i2m_reg::DST_ADDR_LOW, 0x0002_0000),
            (i2m_reg::DST_BLOCK_SIZE, 0),
            (i2m_reg::DST_WIDTH, 64),
            (i2m_reg::DST_HEIGHT, 8),
            (i2m_reg::DST_DEPTH, 1),
            (i2m_reg::DST_LAYER, 0),
            (i2m_reg::DST_X, 0),
            (i2m_reg::DST_Y, 0),
        ] {
            assert_eq!(i2m.call_method(reg, val, 1024), Ok(None));
        }

        // Upload 4x2 (8 bytes) into 64x8x1.
        assert_eq!(i2m.call_method(i2m_reg::LINE_LENGTH_IN, 4, 1024), Ok(None));
        assert_eq!(i2m.call_method(i2m_reg::LINE_COUNT, 2, 1024), Ok(None));
        assert_eq!(i2m.call_method(i2m_reg::LAUNCH_EXEC, 0, 1024), Ok(None));
        assert_eq!(
            i2m.call_method(i2m_reg::LOAD_INLINE_DATA, 0x1111_1111, 1024),
            Ok(None)
        );
        let op_4x2 = i2m.call_method(i2m_reg::LOAD_INLINE_DATA, 0x2222_2222, 1024);

        // Upload 8x1 (same 8 bytes) into 64x8x1.
        assert_eq!(i2m.call_method(i2m_reg::LINE_LENGTH_IN, 8, 1024), Ok(None));
        assert_eq!(i2m.call_method(i2m_reg::LINE_COUNT, 1, 1024), Ok(None));
        assert_eq!(i2m.call_method(i2m_reg::LAUNCH_EXEC, 0, 1024), Ok(None));
        assert_eq!(
            i2m.call_method(i2m_reg::LOAD_INLINE_DATA, 0x1111_1111, 1024),
            Ok(None)
        );
        let op_8x1 = i2m.call_method(i2m_reg::LOAD_INLINE_DATA, 0x2222_2222, 1024);

        let (Ok(Some((op_a, _))), Ok(Some((op_b, _)))) = (op_4x2, op_8x1) else {
            assert_eq!(i2m.active_progress(), Some((1, 0)));
            return;
        };
        assert_ne!(op_a, op_b);
        assert_eq!(
            op_a.layout,
            I2mLayout::BlockLinear {
                block_size: DmaBlockSize::decode(0),
                width: 64,
                height: 8,
                depth: 1,
                layer: 0,
                x: 0,
                y: 0,
                line_length: 4,
                line_count: 2,
            }
        );
        assert_eq!(
            op_b.layout,
            I2mLayout::BlockLinear {
                block_size: DmaBlockSize::decode(0),
                width: 64,
                height: 8,
                depth: 1,
                layer: 0,
                x: 0,
                y: 0,
                line_length: 8,
                line_count: 1,
            }
        );

        // Exact bounds succeed: x=56 + line_length=8 == 64, y=7 + line_count=1 == 8, layer=0 < 1.
        assert_eq!(i2m.call_method(i2m_reg::DST_X, 56, 1024), Ok(None));
        assert_eq!(i2m.call_method(i2m_reg::DST_Y, 7, 1024), Ok(None));
        assert_eq!(i2m.call_method(i2m_reg::LAUNCH_EXEC, 0, 1024), Ok(None));
        assert_eq!(
            i2m.call_method(i2m_reg::LOAD_INLINE_DATA, 0, 1024),
            Ok(None)
        );
        assert!(matches!(
            i2m.call_method(i2m_reg::LOAD_INLINE_DATA, 0, 1024),
            Ok(Some(_))
        ));

        // Out-of-bounds rejections: layer >= depth, x + line_length > width, y + line_count > height.
        assert_eq!(i2m.call_method(i2m_reg::DST_LAYER, 1, 1024), Ok(None));
        assert!(matches!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 0, 1024),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert_eq!(i2m.call_method(i2m_reg::DST_LAYER, 0, 1024), Ok(None));

        assert_eq!(i2m.call_method(i2m_reg::DST_X, 57, 1024), Ok(None));
        assert!(matches!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 0, 1024),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert_eq!(i2m.call_method(i2m_reg::DST_X, 56, 1024), Ok(None));

        assert_eq!(i2m.call_method(i2m_reg::DST_Y, 8, 1024), Ok(None));
        assert!(matches!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 0, 1024),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert_eq!(i2m.active_progress(), None);
    }

    #[test]
    fn i2m_fallible_allocation_rejects_huge_payload_without_panic() {
        let mut i2m = MaxwellI2mState::default();
        for (reg, val) in [
            (i2m_reg::DST_ADDR_HIGH, 0),
            (i2m_reg::DST_ADDR_LOW, 0x0001_0000),
            (i2m_reg::LINE_LENGTH_IN, u32::MAX),
            (i2m_reg::LINE_COUNT, u32::MAX),
            (i2m_reg::DST_PITCH, u32::MAX),
            (i2m_reg::DST_BLOCK_SIZE, 0),
            (i2m_reg::DST_WIDTH, u32::MAX),
            (i2m_reg::DST_HEIGHT, u32::MAX),
            (i2m_reg::DST_DEPTH, 1),
            (i2m_reg::DST_LAYER, 0),
            (i2m_reg::DST_X, 0),
            (i2m_reg::DST_Y, 0),
        ] {
            assert_eq!(i2m.call_method(reg, val, usize::MAX), Ok(None));
        }

        // Block-linear huge upload fails with typed error, no panic, active_progress == None.
        assert!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 0, usize::MAX)
                .is_err()
        );
        assert_eq!(i2m.active_progress(), None);

        // Linear huge upload fails with typed error, no panic, active_progress == None.
        assert!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, usize::MAX)
                .is_err()
        );
        assert_eq!(i2m.active_progress(), None);
    }

    #[test]
    fn dma_interrupt_type_and_clear_flush_enable() {
        use super::DmaInterruptType;
        use viberden_hw_spec::maxwell::MaxwellSpecError;

        assert_eq!(DmaInterruptType::try_from_u8(0), Ok(DmaInterruptType::None));
        assert_eq!(
            DmaInterruptType::try_from_u8(1),
            Ok(DmaInterruptType::Blocking)
        );
        assert_eq!(
            DmaInterruptType::try_from_u8(2),
            Ok(DmaInterruptType::NonBlocking)
        );
        assert_eq!(
            DmaInterruptType::try_from_u8(3),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "dma_interrupt_type",
                    raw: 3,
                }
            ))
        );

        let mut dma = MaxwellDmaState::default();
        for (reg, val) in [
            (dma_reg::OFFSET_OUT_HIGH, 0),
            (dma_reg::OFFSET_OUT_LOW, 0x0001_0000),
            (dma_reg::LINE_LENGTH_IN, 4),
            (dma_reg::REMAP_CONST_A, 0xDEAD_BEEF),
            (dma_reg::REMAP_COMPONENTS, pack_remap([4, 4, 4, 4], 4, 1, 1)),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }
        let clear_no_flush = dma.call_method(dma_reg::LAUNCH_DMA, 1 | (1 << 10));
        assert!(matches!(
            clear_no_flush,
            Ok(outcome)
                if !outcome.flush_enable
                    && matches!(
                        outcome.transfer,
                        Some(DmaTransferOutcome::Clear(clear, _)) if !clear.flush_enable
                    )
        ));
        let clear_with_flush = dma.call_method(dma_reg::LAUNCH_DMA, 1 | (1 << 2) | (1 << 10));
        assert!(matches!(
            clear_with_flush,
            Ok(outcome)
                if outcome.flush_enable
                    && matches!(
                        outcome.transfer,
                        Some(DmaTransferOutcome::Clear(clear, _)) if clear.flush_enable
                    )
        ));
    }

    #[test]
    fn dma_query_report_preserves_flush_enable() {
        let mut dma = MaxwellDmaState::default();
        for (reg, val) in [
            (dma_reg::SEMAPHORE_ADDR_HIGH, 0),
            (dma_reg::SEMAPHORE_ADDR_LOW, 0x0001_0000),
            (dma_reg::SEMAPHORE_PAYLOAD, 42),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }

        for (launch_word, expected_len, expected_flush) in [
            (0x08_u32, 4_u64, false),
            (0x0C_u32, 4_u64, true),
            (0x10_u32, 16_u64, false),
            (0x14_u32, 16_u64, true),
        ] {
            let outcome = dma.call_method(dma_reg::LAUNCH_DMA, launch_word);
            assert!(matches!(
                outcome,
                Ok(out)
                    if out.transfer.is_none()
                        && out.interrupt.is_none()
                        && out.flush_enable == expected_flush
                        && matches!(
                            out.query,
                            Some((report, _))
                                if report == super::DmaQueryReport {
                                    addr: GpuVAddr::new(0x0001_0000),
                                    payload: 42,
                                    byte_len: ByteLen::new(expected_len),
                                    flush_enable: expected_flush,
                                }
                        )
            ));
        }
    }

    #[test]
    fn dma_negative_pitch_ranges_across_copy_kinds() {
        let mut dma = MaxwellDmaState::default();
        for (reg, val) in [
            (dma_reg::OFFSET_IN_HIGH, 0),
            (dma_reg::OFFSET_IN_LOW, 0x0001_0000),
            (dma_reg::OFFSET_OUT_HIGH, 0),
            (dma_reg::OFFSET_OUT_LOW, 0x0002_0000),
            (dma_reg::LINE_LENGTH_IN, 16),
            (dma_reg::LINE_COUNT, 3),
            (
                dma_reg::PITCH_IN,
                u32::from_le_bytes((-16_i32).to_le_bytes()),
            ),
            (
                dma_reg::PITCH_OUT,
                u32::from_le_bytes((-24_i32).to_le_bytes()),
            ),
            (dma_reg::SRC_BLOCK_SIZE, 1 << 8), // block_depth_log2 = 1
            (dma_reg::SRC_WIDTH, 64),
            (dma_reg::SRC_HEIGHT, 8),
            (dma_reg::SRC_DEPTH, 4),
            (dma_reg::SRC_LAYER, 3),
            (dma_reg::SRC_ORIGIN, 0),
            (dma_reg::DST_BLOCK_SIZE, 1 << 8), // block_depth_log2 = 1
            (dma_reg::DST_WIDTH, 64),
            (dma_reg::DST_HEIGHT, 8),
            (dma_reg::DST_DEPTH, 4),
            (dma_reg::DST_LAYER, 2),
            (dma_reg::DST_ORIGIN, 0),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }

        // PitchToPitch with exact boundary |pitch_in| == line_length (16) and pitch_out = -24:
        // src range = [0x10000 - 32, 0x10000 + 16) len 48; dst range = [0x20000 - 48, 0x20000 + 16) len 64.
        let launch_p2p = 1 | (1 << 7) | (1 << 8) | (1 << 9);
        let p2p = dma.call_method(dma_reg::LAUNCH_DMA, launch_p2p);
        assert!(matches!(
            p2p,
            Ok(out) if matches!(
                out.transfer,
                Some(DmaTransferOutcome::Copy(copy, rd, wr))
                    if copy.kind == DmaCopyKind::LinearToLinear
                        && copy.src_va == GpuVAddr::new(0x0001_0000)
                        && copy.dst_va == GpuVAddr::new(0x0002_0000)
                        && copy.src_layout == DmaOperandLayout::Pitch2D { pitch: -16 }
                        && copy.dst_layout == DmaOperandLayout::Pitch2D { pitch: -24 }
                        && rd.gpu_va() == GpuVAddr::new(0x0001_0000 - 32)
                        && rd.len() == ByteLen::new(48)
                        && wr.gpu_va() == GpuVAddr::new(0x0002_0000 - 48)
                        && wr.len() == ByteLen::new(64)
            )
        ));

        // PitchToBlockLinear (pitch_in = -16, dst volume block_depth=1, depth=4, layer=2).
        let launch_p2bl = 1 | (1 << 7) | (1 << 9);
        let p2bl = dma.call_method(dma_reg::LAUNCH_DMA, launch_p2bl);
        assert!(matches!(
            p2bl,
            Ok(out) if matches!(
                out.transfer,
                Some(DmaTransferOutcome::Copy(copy, rd, wr))
                    if copy.kind == DmaCopyKind::PitchToBlockLinear
                        && copy.src_layout == DmaOperandLayout::Pitch2D { pitch: -16 }
                        && rd.gpu_va() == GpuVAddr::new(0x0001_0000 - 32)
                        && rd.len() == ByteLen::new(48)
                        && wr.gpu_va() == GpuVAddr::new(0x0002_0000)
                        && wr.len() == ByteLen::new(2048)
                        && matches!(
                            copy.dst_layout,
                            DmaOperandLayout::BlockLinear {
                                block_size,
                                depth: 4,
                                layer: 2,
                                ..
                            } if block_size.depth_log2 == 1
                        )
            )
        ));

        // BlockLinearToPitch (src volume block_depth=1, depth=4, layer=3, pitch_out = -24).
        let launch_bl2p = 1 | (1 << 8) | (1 << 9);
        let bl2p = dma.call_method(dma_reg::LAUNCH_DMA, launch_bl2p);
        assert!(matches!(
            bl2p,
            Ok(out) if matches!(
                out.transfer,
                Some(DmaTransferOutcome::Copy(copy, rd, wr))
                    if copy.kind == DmaCopyKind::BlockLinearToPitch
                        && copy.dst_layout == DmaOperandLayout::Pitch2D { pitch: -24 }
                        && rd.gpu_va() == GpuVAddr::new(0x0001_0000)
                        && rd.len() == ByteLen::new(2048)
                        && wr.gpu_va() == GpuVAddr::new(0x0002_0000 - 48)
                        && wr.len() == ByteLen::new(64)
                        && matches!(
                            copy.src_layout,
                            DmaOperandLayout::BlockLinear {
                                block_size,
                                depth: 4,
                                layer: 3,
                                ..
                            } if block_size.depth_log2 == 1
                        )
            )
        ));
    }

    #[test]
    fn dma_negative_pitch_underflow_and_single_line_edges() {
        let mut dma = MaxwellDmaState::default();
        for (reg, val) in [
            (dma_reg::OFFSET_IN_HIGH, 0),
            (dma_reg::OFFSET_IN_LOW, 0x0001_0000),
            (dma_reg::OFFSET_OUT_HIGH, 0),
            (dma_reg::OFFSET_OUT_LOW, 0x0002_0000),
            (dma_reg::LINE_LENGTH_IN, 16),
            (dma_reg::LINE_COUNT, 3),
            (
                dma_reg::PITCH_IN,
                u32::from_le_bytes((-16_i32).to_le_bytes()),
            ),
            (
                dma_reg::PITCH_OUT,
                u32::from_le_bytes((-24_i32).to_le_bytes()),
            ),
        ] {
            assert!(dma.call_method(reg, val).is_ok());
        }
        let launch_p2p = 1 | (1 << 7) | (1 << 8) | (1 << 9);

        // Exact underflow boundary: src_va == row_distance (32) succeeds with range.gpu_va == 0;
        // src_va == 31 fails closed with InvalidAddressRange.
        assert!(dma.call_method(dma_reg::OFFSET_IN_LOW, 32).is_ok());
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_p2p),
            Ok(out) if matches!(
                out.transfer,
                Some(DmaTransferOutcome::Copy(_, rd, _))
                    if rd.gpu_va() == GpuVAddr::new(0) && rd.len() == ByteLen::new(48)
            )
        ));
        assert!(dma.call_method(dma_reg::OFFSET_IN_LOW, 31).is_ok());
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_p2p),
            Err(MaxwellFrontError::InvalidAddressRange {
                context: "dma_copy_src",
                ..
            })
        ));
        assert!(dma.call_method(dma_reg::OFFSET_IN_LOW, 0x0001_0000).is_ok());

        // Destination underflow: dst_va == 47 < row_distance (48) fails closed.
        assert!(dma.call_method(dma_reg::OFFSET_OUT_LOW, 47).is_ok());
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_p2p),
            Err(MaxwellFrontError::InvalidAddressRange {
                context: "dma_copy_dst",
                ..
            })
        ));
        assert!(
            dma.call_method(dma_reg::OFFSET_OUT_LOW, 0x0002_0000)
                .is_ok()
        );

        // i32::MIN pitch (-2^31) with line_count=2: underflows below 0x8000_0000, succeeds at 0x8000_0000.
        assert!(dma.call_method(dma_reg::LINE_COUNT, 2).is_ok());
        assert!(
            dma.call_method(
                dma_reg::PITCH_IN,
                u32::from_le_bytes(i32::MIN.to_le_bytes())
            )
            .is_ok()
        );
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_p2p),
            Err(MaxwellFrontError::InvalidAddressRange {
                context: "dma_copy_src",
                ..
            })
        ));
        assert!(dma.call_method(dma_reg::OFFSET_IN_LOW, 0x8000_0000).is_ok());
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_p2p),
            Ok(out) if matches!(
                out.transfer,
                Some(DmaTransferOutcome::Copy(_, rd, _))
                    if rd.gpu_va() == GpuVAddr::new(0)
                        && rd.len() == ByteLen::new(0x8000_0010)
            )
        ));

        // 40-bit VA ceiling boundary with negative pitch: va = (1<<40)-16 succeeds (end == 1<<40);
        // va = (1<<40)-8 overflows 40-bit VA space on row 0 and fails closed.
        assert!(dma.call_method(dma_reg::LINE_COUNT, 3).is_ok());
        assert!(
            dma.call_method(
                dma_reg::PITCH_IN,
                u32::from_le_bytes((-16_i32).to_le_bytes())
            )
            .is_ok()
        );
        assert!(dma.call_method(dma_reg::OFFSET_IN_HIGH, 0xFF).is_ok());
        assert!(dma.call_method(dma_reg::OFFSET_IN_LOW, 0xFFFF_FFF0).is_ok());
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_p2p),
            Ok(out) if matches!(
                out.transfer,
                Some(DmaTransferOutcome::Copy(_, rd, _))
                    if rd.gpu_va() == GpuVAddr::new((1_u64 << 40) - 48)
                        && rd.len() == ByteLen::new(48)
            )
        ));
        assert!(dma.call_method(dma_reg::OFFSET_IN_LOW, 0xFFFF_FFF8).is_ok());
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_p2p),
            Err(MaxwellFrontError::InvalidAddressRange {
                context: "dma_copy_src",
                ..
            })
        ));
        assert!(dma.call_method(dma_reg::OFFSET_IN_HIGH, 0).is_ok());

        // line_count == 1 ignores negative pitch magnitude (< line_length_in) and uses [va, va + 16).
        assert!(dma.call_method(dma_reg::LINE_COUNT, 1).is_ok());
        assert!(dma.call_method(dma_reg::OFFSET_IN_LOW, 0x10).is_ok());
        assert!(
            dma.call_method(
                dma_reg::PITCH_IN,
                u32::from_le_bytes((-4_i32).to_le_bytes())
            )
            .is_ok()
        );
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_p2p),
            Ok(out) if matches!(
                out.transfer,
                Some(DmaTransferOutcome::Copy(_, rd, _))
                    if rd.gpu_va() == GpuVAddr::new(0x10) && rd.len() == ByteLen::new(16)
            )
        ));
    }
}
