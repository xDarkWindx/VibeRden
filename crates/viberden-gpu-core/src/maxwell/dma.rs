//! Pure Maxwell Inline-to-Memory (`0xA140`) and DMA (`0xB0B5`) register-state decoders.

use viberden_hw_spec::maxwell::{
    DmaBlockSize, DmaMemoryLayout, DmaRemapControl, DmaRemapSwizzle, DmaSemaphoreType,
    DmaTransferType, LaunchDma, MaxwellEngineClass, dma_reg, i2m_reg,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    },
}

/// Completed inline-to-memory (`0xA140`) upload emitted when all payload bytes arrive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct I2mUploadOp {
    /// Destination 40-bit GPU virtual address.
    pub dst_va: GpuVAddr,
    /// Destination surface layout parameters.
    pub layout: I2mLayout,
    /// Exact payload bytes (`line_length_in * line_count`, trailing padding trimmed).
    pub bytes: Box<[u8]>,
}

#[derive(Debug)]
struct ActiveI2mUpload {
    dst_va: GpuVAddr,
    layout: I2mLayout,
    write_range: GpuVAddrRange,
    expected_bytes: usize,
    buffer: Vec<u8>,
}

/// Pure register state and fragmentation-invariant inline upload accumulator for I2M (`0xA140`).
#[derive(Debug, Default)]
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
        if self.active.is_some() {
            return Err(MaxwellFrontError::InvalidDmaConfig(
                "I2M launch while upload active",
            ));
        }
        if self.line_length_in == 0 || self.line_count == 0 {
            return Err(MaxwellFrontError::InvalidDmaConfig(
                "I2M line_length_in and line_count must be non-zero",
            ));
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
        let is_linear = (arg & 1) != 0;
        let (layout, write_range) = if is_linear {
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
            (
                I2mLayout::Linear {
                    pitch: self.dst_pitch,
                    line_length: self.line_length_in,
                    line_count: self.line_count,
                },
                range,
            )
        } else {
            let block_size = DmaBlockSize::decode(self.dst_block_size);
            let footprint = block_linear_footprint_bytes(
                self.dst_width,
                self.dst_height,
                self.dst_depth,
                block_size.height_log2,
                block_size.depth_log2,
            )?;
            let range = make_gpu_range("i2m_block_linear_dst", dst_va, footprint)?;
            (
                I2mLayout::BlockLinear {
                    block_size,
                    width: self.dst_width,
                    height: self.dst_height,
                    depth: self.dst_depth,
                    layer: self.dst_layer,
                    x: self.dst_x,
                    y: self.dst_y,
                },
                range,
            )
        };

        self.active = Some(ActiveI2mUpload {
            dst_va,
            layout,
            write_range,
            expected_bytes,
            buffer: Vec::with_capacity(expected_bytes),
        });
        Ok(())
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

/// Transfer layout pair for a [`DmaCopyOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

/// Decoded Maxwell DMA (`0xB0B5`) memory copy operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DmaCopyOp {
    /// Transfer layout classification.
    pub kind: DmaCopyKind,
    /// Source 40-bit GPU virtual address.
    pub src_va: GpuVAddr,
    /// Destination 40-bit GPU virtual address.
    pub dst_va: GpuVAddr,
    /// Exact source byte footprint covered in `reads`.
    pub src_byte_len: ByteLen,
    /// Exact destination byte footprint covered in `guest_memory_writes`.
    pub dst_byte_len: ByteLen,
    /// Optional component remap control when `remap_enable` is set.
    pub remap: Option<DmaRemapControl>,
    /// Multi-line transfer mode flag.
    pub multi_line: bool,
}

/// Decoded Maxwell DMA (`0xB0B5`) constant-fill clear operation (`remap_enable` without `SRC_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DmaClearOp {
    /// Destination 40-bit GPU virtual address.
    pub dst_va: GpuVAddr,
    /// Destination surface layout.
    pub layout: DmaMemoryLayout,
    /// Exact destination byte footprint covered in `guest_memory_writes`.
    pub byte_len: ByteLen,
    /// `REMAP_CONST_A` fill value.
    pub const_a: u32,
    /// `REMAP_CONST_B` fill value.
    pub const_b: u32,
    /// Decoded `REMAP_COMPONENTS` control.
    pub remap: DmaRemapControl,
    /// Multi-line transfer mode flag.
    pub multi_line: bool,
}

/// Decoded Maxwell DMA (`0xB0B5`) 4-byte or 16-byte semaphore/query release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DmaQueryReport {
    /// Target 40-bit GPU virtual address.
    pub addr: GpuVAddr,
    /// 32-bit release payload word.
    pub payload: u32,
    /// Exact bytes written (`4` for `ReleaseOneWord`, `16` for `ReleaseFourWord`).
    pub byte_len: ByteLen,
}

/// Transfer payload produced by a single `LAUNCH_DMA` (`0x00C0`) write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DmaTransferOutcome {
    Copy(DmaCopyOp, GpuVAddrRange, GpuVAddrRange),
    Clear(DmaClearOp, GpuVAddrRange),
}

/// Combined transfer + semaphore release emitted by a `LAUNCH_DMA` write.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DmaLaunchOutcome {
    pub transfer: Option<DmaTransferOutcome>,
    pub query: Option<(DmaQueryReport, GpuVAddrRange)>,
}

/// Pure register state for Maxwell DMA (`0xB0B5`).
#[derive(Debug, Default)]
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
    pub(crate) fn call_method(
        &mut self,
        method: u16,
        arg: u32,
    ) -> Result<DmaLaunchOutcome, MaxwellFrontError> {
        match method {
            dma_reg::NOP => {}
            dma_reg::SEMAPHORE_ADDR_HIGH => self.semaphore_addr_high = arg,
            dma_reg::SEMAPHORE_ADDR_LOW => self.semaphore_addr_low = arg,
            dma_reg::SEMAPHORE_PAYLOAD => self.semaphore_payload = arg,
            dma_reg::LAUNCH_DMA => return self.launch_dma(arg),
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
                return Err(MaxwellFrontError::UnsupportedMethod {
                    class: MaxwellEngineClass::MaxwellDma,
                    method,
                });
            }
        }
        Ok(DmaLaunchOutcome::default())
    }

    fn launch_dma(&self, raw: u32) -> Result<DmaLaunchOutcome, MaxwellFrontError> {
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

        let transfer = if launch.transfer_type == DmaTransferType::None {
            None
        } else {
            Some(self.decode_transfer(launch)?)
        };

        let query = match launch.semaphore_type {
            DmaSemaphoreType::None => None,
            DmaSemaphoreType::ReleaseOneWord => Some(self.decode_query(ByteLen::new(4))?),
            DmaSemaphoreType::ReleaseFourWord => Some(self.decode_query(ByteLen::new(16))?),
        };

        Ok(DmaLaunchOutcome { transfer, query })
    }

    fn decode_transfer(&self, launch: LaunchDma) -> Result<DmaTransferOutcome, MaxwellFrontError> {
        if self.line_length_in == 0 {
            return Err(MaxwellFrontError::InvalidDmaConfig(
                "DMA line_length_in must be non-zero",
            ));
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
            return self.decode_clear(launch, ctrl, dst_bpp);
        }
        self.decode_copy(launch, remap, src_bpp, dst_bpp)
    }

    fn decode_clear(
        &self,
        launch: LaunchDma,
        remap: DmaRemapControl,
        dst_bpp: u64,
    ) -> Result<DmaTransferOutcome, MaxwellFrontError> {
        let dst_va = combine_gpu_va_40(self.offset_out_high, self.offset_out_low, "dma_clear_dst")?;
        let byte_len = self.dst_footprint(launch, dst_bpp)?;
        let write_range = make_gpu_range("dma_clear_dst", dst_va, byte_len)?;
        Ok(DmaTransferOutcome::Clear(
            DmaClearOp {
                dst_va,
                layout: launch.dst_layout,
                byte_len,
                const_a: self.remap_const_a,
                const_b: self.remap_const_b,
                remap,
                multi_line: launch.multi_line_enable,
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
    ) -> Result<DmaTransferOutcome, MaxwellFrontError> {
        let src_va = combine_gpu_va_40(self.offset_in_high, self.offset_in_low, "dma_copy_src")?;
        let dst_va = combine_gpu_va_40(self.offset_out_high, self.offset_out_low, "dma_copy_dst")?;
        let src_byte_len = self.src_footprint(launch, src_bpp)?;
        let dst_byte_len = self.dst_footprint(launch, dst_bpp)?;
        let read_range = make_gpu_range("dma_copy_src", src_va, src_byte_len)?;
        let write_range = make_gpu_range("dma_copy_dst", dst_va, dst_byte_len)?;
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
        Ok(DmaTransferOutcome::Copy(
            DmaCopyOp {
                kind,
                src_va,
                dst_va,
                src_byte_len,
                dst_byte_len,
                remap,
                multi_line: launch.multi_line_enable,
            },
            read_range,
            write_range,
        ))
    }

    fn src_footprint(&self, launch: LaunchDma, bpp: u64) -> Result<ByteLen, MaxwellFrontError> {
        self.operand_footprint(
            launch.multi_line_enable,
            launch.src_layout,
            bpp,
            self.pitch_in,
            self.src_block_size,
            self.src_width,
            self.src_height,
            self.src_depth,
        )
    }

    fn dst_footprint(&self, launch: LaunchDma, bpp: u64) -> Result<ByteLen, MaxwellFrontError> {
        self.operand_footprint(
            launch.multi_line_enable,
            launch.dst_layout,
            bpp,
            self.pitch_out,
            self.dst_block_size,
            self.dst_width,
            self.dst_height,
            self.dst_depth,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared src/dst footprint helper avoids duplicating multi-line and block-linear math"
    )]
    fn operand_footprint(
        &self,
        multi_line: bool,
        layout: DmaMemoryLayout,
        bpp: u64,
        pitch: i32,
        block_size_raw: u32,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<ByteLen, MaxwellFrontError> {
        if !multi_line {
            let bytes = u64::from(self.line_length_in)
                .checked_mul(bpp)
                .ok_or(MaxwellFrontError::InvalidDmaConfig("DMA size overflow"))?;
            return Ok(ByteLen::new(bytes));
        }
        if self.line_count == 0 {
            return Err(MaxwellFrontError::InvalidDmaConfig(
                "DMA line_count must be non-zero in multi-line mode",
            ));
        }
        match layout {
            DmaMemoryLayout::Pitch => {
                let line_bytes = u64::from(self.line_length_in)
                    .checked_mul(bpp)
                    .ok_or(MaxwellFrontError::InvalidDmaConfig("DMA line overflow"))?;
                linear_multiline_span(line_bytes, self.line_count, pitch)
            }
            DmaMemoryLayout::BlockLinear => {
                let bs = DmaBlockSize::decode(block_size_raw);
                let width_bytes = scaled_block_width_bytes(width, bpp)?;
                block_linear_footprint_bytes(
                    width_bytes,
                    height,
                    depth,
                    bs.height_log2,
                    bs.depth_log2,
                )
            }
        }
    }

    fn decode_query(
        &self,
        byte_len: ByteLen,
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
            },
            range,
        ))
    }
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

fn linear_multiline_span(
    line_bytes: u64,
    line_count: u32,
    signed_pitch: i32,
) -> Result<ByteLen, MaxwellFrontError> {
    if line_count == 1 {
        return Ok(ByteLen::new(line_bytes));
    }
    let pitch_u64 = u64::try_from(signed_pitch)
        .map_err(|_| MaxwellFrontError::InvalidDmaConfig("negative or under-sized DMA pitch"))?;
    if pitch_u64 < line_bytes {
        return Err(MaxwellFrontError::InvalidDmaConfig(
            "negative or under-sized DMA pitch",
        ));
    }
    let span = u64::from(line_count.wrapping_sub(1))
        .checked_mul(pitch_u64)
        .and_then(|v| v.checked_add(line_bytes))
        .ok_or(MaxwellFrontError::InvalidDmaConfig(
            "DMA linear span overflow",
        ))?;
    Ok(ByteLen::new(span))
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
    use viberden_hw_spec::maxwell::{
        DmaMemoryLayout, DmaRemapControl, DmaRemapSwizzle, MaxwellEngineClass, dma_reg, i2m_reg,
    };
    use viberden_types::{ByteLen, GpuVAddr};

    use super::{
        DmaCopyKind, DmaTransferOutcome, I2mLayout, MaxwellDmaState, MaxwellI2mState,
        block_linear_footprint_bytes, remap_bytes_per_element,
    };
    use crate::maxwell::MaxwellFrontError;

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
        // Launching again while active fails closed.
        assert!(matches!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));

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

        // Zero line_length / line_count and unsupported method fail closed.
        let _ = i2m.call_method(i2m_reg::LINE_LENGTH_IN, 0, 1024);
        assert!(matches!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        let _ = i2m.call_method(i2m_reg::LINE_LENGTH_IN, 4, 1024);
        let _ = i2m.call_method(i2m_reg::LINE_COUNT, 0, 1024);
        assert!(matches!(
            i2m.call_method(i2m_reg::LAUNCH_EXEC, 1, 1024),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert_eq!(
            i2m.call_method(0x007F, 0, 1024),
            Err(MaxwellFrontError::UnsupportedMethod {
                class: MaxwellEngineClass::KeplerInlineToMemory,
                method: 0x007F,
            })
        );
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
                        && clear.layout == DmaMemoryLayout::Pitch
                        && clear.multi_line
                        && range.len() == ByteLen::new(320)
            )
        ));

        // Undersized pitch_out (< 64) and negative pitch_out fail closed.
        let _ = dma.call_method(dma_reg::PITCH_OUT, 60);
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_2d),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        let _ = dma.call_method(
            dma_reg::PITCH_OUT,
            u32::from_le_bytes((-128_i32).to_le_bytes()),
        );
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_2d),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));

        // Block-linear multi-line clear uses block_linear_footprint_bytes.
        for (reg, val) in [
            (dma_reg::DST_BLOCK_SIZE, 0),
            (dma_reg::DST_WIDTH, 16),
            (dma_reg::DST_HEIGHT, 8),
            (dma_reg::DST_DEPTH, 1),
        ] {
            let _ = dma.call_method(reg, val);
        }
        let launch_bl = 1 | (1 << 9) | (1 << 10);
        let out_bl = dma.call_method(dma_reg::LAUNCH_DMA, launch_bl);
        assert!(matches!(
            out_bl,
            Ok(outcome) if matches!(
                outcome.transfer,
                Some(DmaTransferOutcome::Clear(clear, range))
                    if clear.byte_len == ByteLen::new(512)
                        && clear.layout == DmaMemoryLayout::BlockLinear
                        && range.len() == ByteLen::new(512)
            )
        ));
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

        // Negative pitch_in fails closed.
        let _ = dma.call_method(
            dma_reg::PITCH_IN,
            u32::from_le_bytes((-64_i32).to_le_bytes()),
        );
        assert!(matches!(
            dma.call_method(dma_reg::LAUNCH_DMA, launch_lin),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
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
}
