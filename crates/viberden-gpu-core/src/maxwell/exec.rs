//! Pure Layer 1 Maxwell software reference executor (`#![forbid(unsafe_code)]`).
//!
//! Executes decoded Maxwell pushbuffer command streams synchronously and deterministically against
//! a [`GpuMemoryBus`]:
//! - GPFIFO fetch + [`Puller`] decode
//! - Host1x syncpoint increments and 4-byte / 16-byte semaphore/query releases
//! - Inline-to-Memory (`0xA140` / `0xB197` inline) linear and Tegra block-linear uploads
//! - Maxwell DMA (`0xB0B5`) 1D linear, 2D pitched (including inverted-pitch helper), and Tegra X1
//!   block-linear (GOB `64x8`, `block_height`/`block_depth`, 2D & 3D volume slices per
//!   `Vibeden@e6822ae5`) copies, component remap, constant-fill clears, and query writebacks
//! - Fermi 2D (`0x902D`) surface blits (pitch <-> block-linear, scaling, flipped rects, nearest
//!   and bilinear filtering, and standard Tegra `RenderTargetFormat` conversions)
//! - Fail-closed rejection (`GpuExecError::UnsupportedOp`) for unsupported 3D draw/clear/compute
//!   operations.

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use viberden_hw_spec::maxwell::{
    DmaRemapSwizzle, MaxwellEngineClass, SubmissionMode, ampere_compute_reg, turing_gob_offset,
};
use viberden_memory_model::WritePos;
use viberden_state::{SaveState, StateError, StateReader, StateWriter};
use viberden_types::{ByteLen, ChannelHandle, ContentEpoch, GpuVAddr, PageIndex, WorkSeq};

use super::{
    AcquireWaiters, BackDrawBase, BackDrawDelta, BackDrawKind, BackOp, BackOpSink, DmaClearOp,
    DmaCopyOp, DmaOperandLayout, DmaRemapPayload, DrawStateGens, EngineMethodDispatch,
    FailClosed3dSink, Fermi2dEngine,
    Fermi2dFilter, Fermi2dSurface, Fermi2dSurfaceLayout, I2mLayout, I2mUploadOp, InlineCbufBatch,
    KeplerComputeSink, MAX_GPU_VA_40_EXCLUSIVE, Maxwell2dBlitOp, Maxwell3dCounter,
    Maxwell3dDrawSink, Maxwell3dEngine, Maxwell3dReport, Maxwell3dReportValue,
    Maxwell3dReportWrite, Maxwell3dZPassCounterOp, MaxwellComputeEngine, MaxwellFrontError,
    MaxwellI2mState, MaxwellOp, MaxwellOpKind, MmeEmittedMethod, MmeLimits, NativeQmdScheduler,
    NativeRootTables, Puller, PullerLimits, SemaphoreAcquireOp, SemaphoreAction, SyncpointAction,
    TURING_MME_MACRO_COUNT, TuringMmeInterpreter, TuringMmeProgramSnapshot, TuringMmeSharedContext,
    back_op::Front3dOp,
    block_linear_footprint_bytes,
    engine_2d::sample_coord_fixed_2x,
    engine_3d::{DEFAULT_MAX_INLINE_UPLOAD_BYTES, OnSampleGrid, Undrawn},
    engine_compute::{
        AMPERE_COMPUTE_REG_COUNT, ComputeNativeRegOverlay, ComputeOverlayScratch,
        MAX_COMPUTE_MACRO_PARAMS, QMD_BYTE_SIZE, QMD_WORDS, SharedFrontComputeState,
    },
    exec_3d::{
        build_draw_arrays_snapshot_into, build_draw_indexed_snapshot_into,
        update_draw_arrays_snapshot_in_place, update_draw_indexed_snapshot_in_place,
    },
    list_indirect::{
        ComputeListFront, ComputeListPatches, ListEntryKind, ListEntryProbe, ListSlotTable,
        SLOT_WORDS, TaggedWrite, UPLOAD_DATA, classify_entry, placeholder, placeholder_slot,
        placeholder_word,
    },
    maxwell_compute_reg,
    puller::{PullerStreamEvent, StreamControl, StreamWordsError},
    render_condition::RENDER_REPORT_BYTES,
    render_target_format_bpp,
};

/// Exact 32.32 fixed-point `1.0` step (`1 << 32`).
#[cfg(test)]
const FIXED_32_32_ONE: i64 = 1_i64 << 32;

/// Tegra X1 / Maxwell block-linear GOB width in bytes (`64 B`).
const GOB_SIZE_X: usize = 64;
/// Tegra X1 / Maxwell block-linear GOB height in rows (`8` lines).
const GOB_SIZE_Y: usize = 8;
/// Tegra X1 / Maxwell block-linear GOB size shift (`log2(512) = 9`).
const GOB_SIZE_SHIFT: u32 = 9;
/// Maximum hardware log2 block height/depth (`5` => `32` GOBs/slices).
const MAX_BLOCK_LOG2: u8 = 5;

/// Default maximum pushbuffer words fetched for a single GPFIFO entry (21-bit Tegra hardware limit, `8 MiB`).
pub const DEFAULT_MAX_GPFIFO_ENTRY_WORDS: usize = 2_097_151;
/// Default maximum working buffer size in bytes for a single surface/transfer: a 16384x16384
/// surface of 4 bytes per pixel. A smaller cap refuses real targets, such as the 12288x12288 D16
/// shadow atlas (288 MiB) of Ocarina (0400486024DEC000).
pub const DEFAULT_MAX_SURFACE_BYTES: usize = 16_384 * 16_384 * 4;

/// Error returned by [`MaxwellChannelExecutor`] on malformed guest input, unmapped GPU VA,
/// unsupported operation, or exceeded resource ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuExecError {
    /// Underlying pure Maxwell front-end decoder error.
    Front(MaxwellFrontError),
    /// Unmapped, out-of-bounds, or overflowing GPU virtual address access.
    UnmappedGpuVa {
        /// Base GPU virtual address.
        gpu_va: GpuVAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Unsupported GPU operation (e.g. Maxwell 3D draw/clear, Maxwell Compute, semaphore acquire).
    UnsupportedOp {
        /// Static label describing the unsupported operation.
        op: &'static str,
    },
    /// Invalid surface layout, pixel format, or transfer dimensions.
    InvalidSurface(&'static str),
    /// Rejected Ampere QMD v3.0 descriptor during PCAS scheduling.
    InvalidQmd {
        /// GPU VA of the QMD descriptor.
        va: GpuVAddr,
        /// Raw PCAS signal argument word.
        action: u32,
        /// QMD word 4 (`dependent_qmd_count` / queue bit).
        w4: u32,
        /// QMD word 18 (version byte in bits `0..8`).
        w18: u32,
    },
    /// The pages of a write of the GPU could not be registered as its own.
    WriteNotRegistered {
        /// The rule that it broke.
        why: &'static str,
        /// First physical byte in question.
        paddr: u64,
        /// Who writes, as the backend knows it.
        writer: u64,
        /// Position of the write in the stream.
        position: u64,
        /// The writer that was there already, `0` without one.
        other: u64,
    },
    /// Execution resource ceiling exceeded.
    LimitExceeded {
        /// Static name of the exceeded limit.
        field: &'static str,
        /// Observed size/count.
        actual: usize,
        /// Configured ceiling.
        limit: usize,
    },
}

impl From<MaxwellFrontError> for GpuExecError {
    fn from(err: MaxwellFrontError) -> Self {
        Self::Front(err)
    }
}

impl fmt::Display for GpuExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Front(err) => write!(f, "Maxwell front-end error: {err}"),
            Self::UnmappedGpuVa { gpu_va, len } => write!(
                f,
                "unmapped GPU VA range: va=0x{:x}, len={}",
                gpu_va.get(),
                len.get()
            ),
            Self::UnsupportedOp { op } => write!(f, "unsupported Maxwell GPU operation: {op}"),
            Self::InvalidSurface(msg) => write!(f, "invalid Maxwell surface configuration: {msg}"),
            // 16 digits each: the log counts errors that differ only there as one kind.
            Self::WriteNotRegistered {
                why,
                paddr,
                writer,
                position,
                other,
            } => write!(
                f,
                "write of the GPU not registered: {why}, at 0x{paddr:016x} by 0x{writer:016x} position 0x{position:016x} over 0x{other:016x}"
            ),
            Self::InvalidQmd {
                va,
                action,
                w4,
                w18,
            } => write!(
                f,
                "unsupported QMD version or queue: va=0x{:x} arg=0x{action:x} w4=0x{w4:08x} w18=0x{w18:08x}",
                va.get()
            ),
            Self::LimitExceeded {
                field,
                actual,
                limit,
            } => write!(f, "GPU exec limit {field} exceeded: {actual} > {limit}"),
        }
    }
}

impl std::error::Error for GpuExecError {}

/// Configurable resource ceilings preventing malformed guest dimensions from exhausting host
/// memory in the software reference executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuExecLimits {
    /// Front-end puller resource limits.
    pub puller: PullerLimits,
    /// Maxwell 3D MME interpreter resource limits.
    pub mme: MmeLimits,
    /// Maximum pushbuffer 32-bit words fetched for one GPFIFO entry.
    pub max_gpfifo_entry_words: usize,
    /// Maximum working buffer size in bytes for one DMA/I2M/2D surface or transfer.
    pub max_surface_bytes: usize,
}

impl Default for GpuExecLimits {
    fn default() -> Self {
        Self {
            puller: PullerLimits::default(),
            mme: MmeLimits::default(),
            max_gpfifo_entry_words: DEFAULT_MAX_GPFIFO_ENTRY_WORDS,
            max_surface_bytes: DEFAULT_MAX_SURFACE_BYTES,
        }
    }
}

impl GpuExecLimits {
    /// Validates that all execution limits are non-zero.
    pub fn validate(self) -> Result<(), GpuExecError> {
        self.puller.validate()?;
        self.mme.validate().map_err(MaxwellFrontError::from)?;
        if self.max_gpfifo_entry_words == 0 {
            return Err(GpuExecError::InvalidSurface(
                "max_gpfifo_entry_words must be > 0",
            ));
        }
        if self.max_surface_bytes == 0 {
            return Err(GpuExecError::InvalidSurface(
                "max_surface_bytes must be > 0",
            ));
        }
        Ok(())
    }
}

// Vibeden e6822ae5 MemoryManager::{Read,Write}BlockImpl: both reserved and
// unmapped spans advance the cursor. Never retry an already committed prefix.
fn dma_segments(
    bus: &mut dyn GpuMemoryBus,
    stats: &mut SubmitStats,
    va: GpuVAddr,
    len: usize,
    mut transfer: impl FnMut(
        &mut dyn GpuMemoryBus,
        GpuVAddr,
        std::ops::Range<usize>,
        bool,
    ) -> Result<(), GpuExecError>,
) -> Result<(), GpuExecError> {
    let invalid = GpuExecError::InvalidSurface("invalid DMA segment");
    if va.get().checked_add(len as u64).is_none() {
        return Err(invalid);
    }
    let mut offset = 0usize;
    while offset < len {
        let cur = GpuVAddr::new(va.get().saturating_add(offset as u64));
        let remaining = len.saturating_sub(offset);
        let Some((size, backed)) = bus.dma_segment(cur, remaining) else {
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va: cur,
                len: ByteLen::new(remaining as u64),
            });
        };
        if size == 0 || size > remaining {
            return Err(invalid);
        }
        let end = offset.saturating_add(size);
        transfer(bus, cur, offset..end, backed)?;
        if !backed {
            stats.dma_hole_bytes = stats.dma_hole_bytes.saturating_add(size as u64);
        }
        offset = end;
    }
    Ok(())
}

fn dma_read(
    bus: &mut dyn GpuMemoryBus,
    stats: &mut SubmitStats,
    va: GpuVAddr,
    dst: &mut [u8],
) -> Result<(), GpuExecError> {
    dma_segments(bus, stats, va, dst.len(), |bus, cur, range, backed| {
        let chunk = dst
            .get_mut(range)
            .ok_or(GpuExecError::InvalidSurface("DMA read extent"))?;
        if backed {
            bus.read_gpu(cur, chunk)
        } else {
            chunk.fill(0);
            Ok(())
        }
    })
}

fn dma_write(
    bus: &mut dyn GpuMemoryBus,
    stats: &mut SubmitStats,
    va: GpuVAddr,
    src: &[u8],
) -> Result<(), GpuExecError> {
    dma_segments(bus, stats, va, src.len(), |bus, cur, range, backed| {
        if backed {
            bus.write_gpu(
                cur,
                src.get(range)
                    .ok_or(GpuExecError::InvalidSurface("DMA write extent"))?,
            )
        } else {
            Ok(())
        }
    })
}

/// Result of a non-blocking render-condition report read attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonblockingReportRead {
    /// `reports` was filled with the exact up-to-date report bytes without stalling.
    Ready,
    /// One or more report slots depend on a pending GPU `ZPass` report on physical address `pa`
    /// (8-byte aligned, within a single 4 KiB page) with no non-report GPU write overlapping.
    /// `reports` holds nothing of use: what memory has now may be older than the condition.
    PendingZPass { pa: u64 },
    /// Caller must fall back to synchronous [`GpuMemoryReader::read_reports`].
    MustBlock,
}

/// Read-only GPU virtual memory interface used by pure decoding stages (e.g. `GPUFront` and
/// MME64 FIFO DMA reads). By separating reads from [`GpuMemoryBus`], the type system enforces
/// that front-end decoding cannot write guest memory or increment Host1x syncpoints.
pub trait GpuMemoryReader {
    /// Reads `dst.len()` bytes starting at `gpu_va`.
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError>;

    /// Reads the reports of a render condition: a value of 8 bytes and, for a pair of them, a time
    /// stamp, which may be left out of `reports`, and another value.
    fn read_reports(&mut self, gpu_va: GpuVAddr, reports: &mut [u8]) -> Result<(), GpuExecError> {
        self.read_gpu(gpu_va, reports)
    }

    /// Attempts to read render-condition reports without stalling on pending GPU `ZPass` queries.
    fn try_read_reports_nonblocking(
        &mut self,
        _gpu_va: GpuVAddr,
        _reports: &mut [u8],
    ) -> Result<NonblockingReportRead, GpuExecError> {
        Ok(NonblockingReportRead::MustBlock)
    }

    /// Whether the conditions of `RENDER_ENABLE_MODE` are decided further down the stream, instead
    /// of by reading their reports here.
    fn defers_render_conditions(&self) -> bool {
        false
    }

    /// What was decided about the last condition that was sent down the stream.
    fn render_condition(&mut self) -> Result<bool, GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "render_condition_read",
        })
    }

    /// SL-5: flushes prior ops and reads raw 3-word indirect slot payloads back to CPU.
    fn read_list_slots(
        &mut self,
        _slots: &[u32],
        _out_words: &mut [u32],
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "list_indirect_read_slots",
        })
    }
}

/// A read that another thread does before the command that asked for it ends.
pub trait DetachedRead: Send {
    /// Fills `dst` like [`GpuMemoryReader::read_gpu`]. `false` when only the bus can tell what these
    /// bytes are: the mapping changed, or a later command wrote there already.
    fn read(&self, dst: &mut [u8]) -> bool;
}

/// An image that the GPU writes: `(image_id, phys_ranges, bump_epochs_if_unchanged)`.
pub type ImageProducerMark<'a> = (u64, &'a [(u64, u64)], bool);

/// An image producer whose owned byte ranges are trimmed: `(image_id, cut_phys_ranges)`.
pub type ImageProducerTrim<'a> = (u64, &'a [(u64, u64)]);

/// Outcome for one page processed by [`GpuMemoryBus::diff_hot_physical_pages_batch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotPageDiffOutcome {
    /// Not yet checked.
    Pending,
    /// Could not read non-landingly (overlaps GPU producer, in-flight write, undo, or OOB).
    Skipped,
    /// Guest RAM bytes matched `shadow` (unchanged).
    Unchanged,
    /// `shadow` was updated in place; the modified subrange starts at `rel_off` inside the page,
    /// and its bytes live at `out_data[data_off..data_off + data_len]`.
    Changed {
        rel_off: usize,
        data_off: u32,
        data_len: u32,
    },
}

/// Input/output entry for [`GpuMemoryBus::diff_hot_physical_pages_batch`].
#[derive(Debug)]
pub struct HotPageDiffItem<'a> {
    pub phys_addr: u64,
    pub shadow: &'a mut [u8],
    pub outcome: HotPageDiffOutcome,
}

/// Synchronous GPU virtual memory and Host1x syncpoint bus used by [`MaxwellChannelExecutor`].
pub trait GpuMemoryBus: GpuMemoryReader {
    /// Writes `src` bytes starting at `gpu_va`.
    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError>;

    /// Writes multiple `(gpu_va, src)` buffers in order. Implementations may batch coherence-gate
    /// locking and write-epoch updates across non-overlapping runs while preserving exact write
    /// semantics.
    fn write_gpu_batch(&mut self, writes: &[(GpuVAddr, &[u8])]) -> Result<(), GpuExecError> {
        for &(gpu_va, src) in writes {
            self.write_gpu(gpu_va, src)?;
        }
        Ok(())
    }

    /// Writes an inline constant-buffer batch (`CONST_BUFFER_DATA`) and optionally reports the
    /// exact modified physical ranges `(phys_start, slice)` into `out_written_phys`.
    ///
    /// Returns `Ok(true)` only when every dirty write in `writes` was committed without advancing
    /// Writes a batch of inline constant-buffer updates without advancing
    /// [`Self::non_inline_write_epoch`], returning `Ok(Some(count))` when every changed run was
    /// committed through the tracked inline path and written to `out_written_phys[..count]`.
    /// Returns `Ok(None)` when a fallback path ran (in which case [`Self::non_inline_write_epoch`]
    /// advanced).
    fn write_inline_cbuf_batch<'a>(
        &mut self,
        writes: &[(GpuVAddr, &'a [u8])],
        _out_written_phys: &mut [(u64, &'a [u8])],
    ) -> Result<Option<usize>, GpuExecError> {
        self.write_gpu_batch(writes)?;
        Ok(None)
    }

    /// Reads like [`Self::read_gpu`], but GPU pages that are not mapped read as zero instead of
    /// failing, as the GPU memory manager does for unmapped VA (Vibeden `ReadBlockImpl`).
    ///
    /// Used where the guest binds a window larger than the memory it backs (a constant buffer
    /// bound at its full size) and only the mapped part is ever addressed. Returns how many bytes
    /// were zero-filled; any error other than an unmapped page still fails.
    fn read_gpu_zero_unmapped(
        &mut self,
        gpu_va: GpuVAddr,
        dst: &mut [u8],
    ) -> Result<u64, GpuExecError> {
        const GPU_PAGE: u64 = 0x1000;
        match self.read_gpu(gpu_va, dst) {
            Err(GpuExecError::UnmappedGpuVa { .. }) => {}
            other => return other.map(|()| 0),
        }
        let mut zeroed = 0u64;
        let mut va = gpu_va.get();
        let mut rest = dst;
        while !rest.is_empty() {
            let to_page_end = GPU_PAGE.wrapping_sub(va % GPU_PAGE);
            let chunk = usize::try_from(to_page_end)
                .unwrap_or(usize::MAX)
                .min(rest.len());
            let (head, tail) = rest.split_at_mut(chunk);
            match self.read_gpu(GpuVAddr::new(va), head) {
                Ok(()) => {}
                Err(GpuExecError::UnmappedGpuVa { .. }) => {
                    head.fill(0);
                    zeroed = zeroed.saturating_add(head.len() as u64);
                }
                Err(err) => return Err(err),
            }
            va = va.wrapping_add(head.len() as u64);
            rest = tail;
        }
        Ok(zeroed)
    }
    /// Returns the first DMA segment (length, backed). Strict buses never infer holes
    /// from read/write failures, which may indicate protection or coherence errors.
    fn dma_segment(&self, _va: GpuVAddr, len: usize) -> Option<(usize, bool)> {
        Some((len, true))
    }
    /// Increments Host1x syncpoint `id` by 1.
    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError>;
    /// Returns the counter of the GPU, which reports carry (`GPU_TICKS_PER_SYSTEM_TICK`).
    fn gpu_ticks(&self) -> u64;

    /// Resolves `[gpu_va, gpu_va + len)` into ordered non-empty backing-memory intervals
    /// `(start, len)` in a canonical address domain where aliased GPU VAs (e.g. duplicate
    /// `MapBufferEx` mappings of the same `nvmap` handle or mirrored guest pages) overlap.
    fn resolve_backing_ranges(
        &self,
        gpu_va: GpuVAddr,
        len: u64,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        if len == 0 || gpu_va.get().checked_add(len).is_none() {
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(len),
            });
        }
        out.push((gpu_va.get(), len));
        Ok(())
    }

    /// Returns the host-memory global monotonic write-epoch when backed by a coherent
    /// [`HostMemory`](viberden_host_mem::HostMemory) session (`Lote 3B`).
    fn global_write_epoch(&self) -> Option<u64> {
        None
    }

    /// Returns the monotonic write-epoch bumped on every guest physical write except tracked
    /// inline constant-buffer batches committed via [`Self::write_inline_cbuf_batch`].
    fn non_inline_write_epoch(&self) -> Option<u64> {
        self.global_write_epoch()
    }

    /// Moves for a write before [`Self::physical_region_write_epoch`] does, while
    /// [`Self::global_write_epoch`] moves after it.
    fn begun_write_epoch(&self) -> Option<u64> {
        self.global_write_epoch()
    }

    /// How many of the writes of [`Self::begun_write_epoch`] all epochs tell of. Whoever read this
    /// before the epochs, and finds that no more writes began once the number of a region is read,
    /// knows that the epochs tell of every write that the region counts.
    fn settled_write_epoch(&self) -> Option<u64> {
        self.begun_write_epoch()
    }

    /// Batched snapshot of host-memory and GMMU coherence epochs read in a single vtable call.
    fn bus_epoch_snapshot(&self, with_effective: bool) -> BusEpochSnapshot {
        let (gmmu_eff, host_eff) = if with_effective {
            if let Some((g, h)) = self.mapping_invalidation_epoch() {
                (Some(g), Some(h))
            } else {
                (self.gmmu_mapping_generation(), self.host_mapping_epoch())
            }
        } else {
            (None, None)
        };
        BusEpochSnapshot {
            gmmu_raw: self.gmmu_mapping_generation(),
            host_raw: self.host_mapping_epoch(),
            gmmu_eff,
            host_eff,
            settled: self.settled_write_epoch(),
            global: self.global_write_epoch(),
            non_inline: self.non_inline_write_epoch(),
            armed: self.armed_invalidation_epoch(),
        }
    }

    /// Returns `Some(true)` if every `(region_idx, expected_epoch)` pair matches the live
    /// armed-invalidation epoch, `Some(false)` if any differs/is OOB, or `None` if unsupported.
    fn all_physical_region_armed_epochs_match(&self, pairs: &[(usize, u64)]) -> Option<bool> {
        for &(region_idx, expected) in pairs {
            if self.physical_region_armed_invalidation_epoch(region_idx)? != expected {
                return Some(false);
            }
        }
        Some(true)
    }

    /// Batched check over 64 KiB `(subregion_idx, expected_epoch)` armed-invalidation pairs.
    fn all_physical_subregion_armed_epochs_match(&self, pairs: &[(usize, u32)]) -> Option<bool> {
        for &(sub_idx, expected) in pairs {
            if self.physical_subregion_armed_invalidation_epoch(sub_idx)? != expected {
                return Some(false);
            }
        }
        Some(true)
    }

    /// The same for [`Self::physical_region_armed_invalidation_epoch`] and
    /// [`Self::armed_invalidation_epoch`].
    fn begun_armed_invalidation_epoch(&self) -> Option<u64> {
        self.armed_invalidation_epoch()
    }

    /// Records the active `BackOp` tag for diagnostic landing attribution (no-op by default).
    fn note_exec_op_tag(&mut self, _tag: &'static str) {}

    /// Lock-free hint returning `true` when any known-range image write is in flight ahead of
    /// `ImageStage` (`DataStage` split bus only; `false` by default).
    fn has_in_flight_image_writes(&self) -> bool {
        false
    }

    /// Lock-free check returning `true` when any known-range in-flight image write overlaps
    /// `phys_ranges` (`DataStage` split bus only; `false` by default).
    fn overlaps_in_flight_image_write(&self, _phys_ranges: &[(u64, u64)]) -> bool {
        false
    }

    /// Fast O(1) lookup returning the physical start address when `[gpu_va, gpu_va + len)` is
    /// covered by a single readable contiguous physical span, or `None` otherwise.
    fn resolve_single_span_phys(&self, _gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
        None
    }

    /// Fast lookup for partially-mapped ranges `[gpu_va, gpu_va + len)` whose mapped portion is
    /// either empty (`Some((0, 0))`, meaning 100% unmapped zero-read) or a single readable
    /// contiguous physical prefix `[gpu_va, gpu_va + mapped_len)` followed by an entirely unmapped
    /// tail (`Some((phys_start, mapped_len))`). Returns `None` when unsupported or when multiple
    /// disconnected mapped spans exist.
    fn resolve_single_span_phys_mapped_prefix(
        &self,
        _gpu_va: GpuVAddr,
        _len: ByteLen,
    ) -> Option<(u64, usize)> {
        None
    }

    /// Zero-copy comparison of `[phys, phys + expected.len())` directly against host physical
    /// backing when the caller has validated mapping stability and no unlanded GPU producer
    /// overlaps the range. Returns `None` when unsupported, overlapping a dirty GPU producer, or
    /// out of bounds (caller falls back to `read_gpu`).
    fn bytes_equal_physical(&self, _phys: u64, _expected: &[u8]) -> Option<bool> {
        None
    }

    /// Compares physical guest memory `[phys, phys + expected.len())` against `expected` when no
    /// dirty GPU producer overlaps it. Returns `Some(false)` without touching `dst` when equal,
    /// `Some(true)` with `dst` populated when changed, or `None` when unsupported/dirty/OOB.
    fn read_physical_if_changed(
        &self,
        _phys: u64,
        _expected: &[u8],
        _dst: &mut [u8],
    ) -> Option<bool> {
        None
    }

    /// Batch-diffs hot physical pages directly against their shadow copies without landing any
    /// GPU producer. `phys_min..phys_max` is a conservative physical envelope covering every item
    /// in `items`, allowing bus layers to check in-flight image writes, dirty surfaces, and dirty
    /// SSBOs once per batch instead of once per 4 KiB page.
    ///
    /// Returns `true` when the bus resolved every `HotPageDiffOutcome::Pending` item; `false`
    /// instructs the caller to fall back to per-page `read_physical_if_changed`.
    fn diff_hot_physical_pages_batch(
        &self,
        _phys_min: u64,
        _phys_max: u64,
        _items: &mut [HotPageDiffItem<'_>],
        _out_data: &mut Vec<u8>,
    ) -> bool {
        false
    }

    /// Checks whether every `(phys_addr, expected_32b)` descriptor word matches guest RAM in a
    /// single vtable call. Returns `None` if physical comparison is unsupported or any address
    /// owes unlanded GPU writes (caller falls back to `read_gpu`).
    fn all_physical_desc_words_equal(&self, words: &[(u64, [u8; 32])]) -> Option<bool> {
        for (pa, expected) in words {
            if !self.bytes_equal_physical(*pa, expected)? {
                return Some(false);
            }
        }
        Some(true)
    }

    /// Direct physical read of `[phys, phys + dst.len())` bypassing GMMU lookup when the caller
    /// has validated mapping stability and no unlanded GPU producer overlaps the range. Returns
    /// `false` when unsupported, overlapping a dirty GPU producer, or out of bounds.
    fn read_physical_bytes(&self, _phys: u64, _dst: &mut [u8]) -> bool {
        false
    }

    /// Whether the GPU still owes bytes of this physical range to guest memory.
    fn owes_physical_range(&self, _phys: u64, _len: u64) -> bool {
        true
    }

    /// Batch-verifies front-looked-up constant windows for one draw on `GPUBack`, collapsing
    /// per-window virtual dispatch and repeated `owes_physical_range` / `consumed_seq` loads into
    /// one call. Returns `true` when `out[..found.len().min(out.len())]` was populated.
    fn verify_constants_ahead_batch(
        &self,
        _found: &[Option<Arc<super::FoundConstants>>],
        _out: &mut [super::ConstantsAheadCheck],
    ) -> bool {
        false
    }

    /// Like [`Self::read_physical_bytes`], for who has just marked the range as its own
    /// ([`Self::mark_gpu_image_producer_ranges`]) and starts from what guest memory has: from the
    /// mark on, the guest cannot write there.
    fn read_marked_physical_bytes(&self, _phys: u64, _dst: &mut [u8]) -> bool {
        false
    }

    /// Returns the monotonic epoch bumped only when a `PageProtectionState::Armed` guest page is
    /// written, unwatched, or claimed by a GPU producer.
    fn armed_invalidation_epoch(&self) -> Option<u64> {
        None
    }

    /// Returns the per-2 MiB physical region (`phys_page >> 9`) armed-invalidation counter,
    /// bumped only when an RO-armed page in that exact region is invalidated.
    fn physical_region_armed_invalidation_epoch(&self, _region_idx: usize) -> Option<u64> {
        None
    }

    /// Returns the monotonic armed-invalidation epoch for 64 KiB physical sub-region
    /// `subregion_idx` (`page >> 4`), or `None` when unsupported.
    fn physical_subregion_armed_invalidation_epoch(&self, _subregion_idx: usize) -> Option<u32> {
        None
    }

    /// Arms all physical guest pages backing `[gpu_va, gpu_va + len)` as read-only (`Armed`) and
    /// snapshots their `(PageIndex, ContentEpoch)` pairs (`Lote 3B`).
    ///
    /// Returns `Ok(None)` when the bus does not support RO page arming.
    fn arm_ro_gpu_range(
        &mut self,
        _gpu_va: GpuVAddr,
        _len: ByteLen,
    ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
        Ok(None)
    }

    /// Batches `arm_ro_gpu_range` across multiple `(gpu_va, len)` spans in a single
    /// coherence-gate acquisition and fastmem protection sync when supported by the bus.
    fn arm_ro_gpu_ranges_batch(
        &mut self,
        ranges: &[(GpuVAddr, ByteLen)],
    ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
        let mut out = Vec::new();
        for &(va, len) in ranges {
            if len.is_zero() {
                continue;
            }
            let Some(st) = self.arm_ro_gpu_range(va, len)? else {
                return Ok(None);
            };
            out.extend_from_slice(&st);
        }
        Ok(Some(out))
    }

    /// Ends what the leftovers of old images owe of this memory, which a shader uses as a buffer, if
    /// the policy `image_to_buffer` allows it. Returns whether there were any: their pages then are
    /// as they were before the images were drawn.
    fn forget_leftovers(&mut self, _gpu_va: GpuVAddr, _len: ByteLen) -> Result<bool, GpuExecError> {
        Ok(false)
    }

    /// Like [`Self::forget_leftovers`], operating directly on pre-resolved physical byte ranges
    /// `(phys_start, len)`. Returns `Ok(None)` when the bus does not implement physical-range
    /// forgetting so callers can fall back to [`Self::forget_leftovers`].
    fn forget_leftovers_phys(
        &mut self,
        _phys_ranges: &[(u64, u64)],
    ) -> Result<Option<bool>, GpuExecError> {
        Ok(None)
    }

    /// Validates whether every `(PageIndex, ContentEpoch)` in `stamps` still matches the current
    /// host-memory ledger epoch (`Lote 3B`).
    fn validate_gpu_page_epochs(&self, _stamps: &[(PageIndex, ContentEpoch)]) -> bool {
        false
    }

    /// Returns the monotonic GMMU mapping generation counter for the active address space,
    /// or `None` when not backed by an address space with mapping generation tracking.
    fn gmmu_mapping_generation(&self) -> Option<u64> {
        None
    }

    /// Returns the monotonic host virtual-to-physical mapping epoch for the active session,
    /// or `None` when not backed by a coherent host-memory translator (`Lote 3C-2`).
    fn host_mapping_epoch(&self) -> Option<u64> {
        None
    }

    /// Returns `(gmmu_invalidation_gen, host_invalidation_epoch)` which ONLY advance when an
    /// existing valid VA->PA mapping is unmapped, overwritten, or loses read permission (never on
    /// pure maps into previously unmapped VA space).
    fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
        None
    }

    /// Appends GPU VA ranges `(va_start, va_end)` and physical ranges `(pa_start, pa_end)`
    /// unmapped/overwritten since `(prev_gmmu_inval, prev_host_inval)`. Returns `true` when every
    /// invalidation fit in the bounded journal, or `false` if the caller must fall back to a full
    /// scan.
    fn invalidated_ranges_since(
        &self,
        _prev_gmmu_inval: u64,
        _prev_host_inval: u64,
        _out_gpu_vas: &mut Vec<(u64, u64)>,
        _out_phys: &mut Vec<(u64, u64)>,
    ) -> bool {
        false
    }

    /// Returns a 64-bit digest mixing the touched 2 MiB physical region indices and their
    /// per-region write-epochs for `[gpu_va, gpu_va + len)`, or `None` when not backed by a
    /// coherent host-memory session (`#378 [D3]`).
    fn region_write_epoch_for_gpu_range(&self, _gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
        None
    }

    /// Returns a 64-bit write-epoch digest covering only the currently-mapped sub-ranges of
    /// `[gpu_va, gpu_va + len)` (ignoring unmapped GPU VA holes). Callers MUST pair this with a
    /// full `gmmu_mapping_generation` + `host_mapping_epoch` check so newly-mapped holes invalidate.
    fn region_write_epoch_for_gpu_range_mapped(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
    ) -> Option<u64> {
        self.region_write_epoch_for_gpu_range(gpu_va, len)
    }

    /// Returns the monotonic write-epoch counter for 2 MiB physical region `region_idx`
    /// (`page_index >> 9`), or `None` when not backed by a coherent host-memory session.
    fn physical_region_write_epoch(&self, _region_idx: usize) -> Option<u64> {
        None
    }

    /// Returns the monotonic non-inline write-epoch counter for 2 MiB physical region `region_idx`
    /// (`page_index >> 9`), bumped only by non-inline writes (or inline writes marked non-inline).
    fn physical_region_non_inline_write_epoch(&self, _region_idx: usize) -> Option<u64> {
        None
    }

    /// Captures the 2 MiB wide non-inline write epoch and up to 16 per-4 KiB-page fine bucket
    /// epochs covering `[phys, phys + len)` when all pages lie in one 2 MiB region.
    fn capture_non_inline_page_epochs(
        &self,
        _phys: u64,
        _len: u64,
        _out_fines: &mut [u32; 16],
    ) -> (u32, u8) {
        (0, 0)
    }

    /// Returns `true` iff the 2 MiB wide non-inline write epoch and all `fines` bucket epochs for
    /// pages starting at `phys >> 12` still match live non-inline epochs.
    fn non_inline_page_epochs_match(&self, _phys: u64, _wide: u32, _fines: &[u32]) -> bool {
        false
    }

    /// Validates whether `stamps` still matches both the exact physical `PageIndex` set currently
    /// backing `[gpu_va, gpu_va + len)` and every page's host-memory ledger epoch (`#378 [D1/D2]`).
    fn validate_gpu_page_epochs_for_range(
        &self,
        _gpu_va: GpuVAddr,
        _len: ByteLen,
        stamps: &[(PageIndex, ContentEpoch)],
    ) -> bool {
        self.validate_gpu_page_epochs(stamps)
    }

    /// Validates whether the exact physical `PageIndex` sequence currently backing
    /// `[gpu_va, gpu_va + len)` still matches `stamps`, ignoring content epochs.
    ///
    /// Allows caches (e.g. `SsboContentCache`, `GeomBufferCache`) to survive unrelated global
    /// `gmmu_mapping_generation` or `host_mapping_epoch` bumps without evicting or re-uploading
    /// unchanged ranges (including GPU-dirty resident buffers).
    fn validate_gpu_page_mapping(
        &self,
        _gpu_va: GpuVAddr,
        _len: ByteLen,
        _stamps: &[(PageIndex, ContentEpoch)],
    ) -> bool {
        false
    }

    /// Populates `out_dirty_pages` with any physical pages in `stamps` whose epoch or producer
    /// state changed. Returns `false` when unsupported (caller must fall back to full refresh).
    fn find_dirty_gpu_pages(
        &self,
        _stamps: &[(PageIndex, ContentEpoch)],
        _out_dirty_pages: &mut Vec<PageIndex>,
    ) -> bool {
        false
    }

    /// Lock-free filter over `(page, saved_epoch)` pairs: appends `page` to `out_still_clean` iff
    /// `PageStampMirror` proves `GPU_DIRTY_BIT == 0`, `CLOSED_BIT == 1` (`Armed`), and
    /// `content_epoch == saved_epoch`. Returns `false` when unsupported.
    fn filter_still_armed_at_epochs(
        &self,
        _checks: &[(PageIndex, ContentEpoch)],
        _out_still_clean: &mut Vec<PageIndex>,
    ) -> bool {
        false
    }

    /// Scans all `(page, expected_epoch)` sub-slices of `stamps` within `regions` (preferably
    /// under a single coherence lock). Returns `false` when unsupported.
    fn find_dirty_gpu_pages_in_regions(
        &self,
        stamps: &[(PageIndex, ContentEpoch)],
        regions: &[usize],
        out_dirty_pages: &mut Vec<PageIndex>,
    ) -> bool {
        regions.iter().all(|&region| {
            let first_page = (region as u64) << viberden_types::REGION_WRITE_EPOCH_PAGE_SHIFT;
            let end_page =
                (region as u64).saturating_add(1) << viberden_types::REGION_WRITE_EPOCH_PAGE_SHIFT;
            let lo = stamps.partition_point(|&(p, _)| p.get() < first_page);
            let hi = stamps.partition_point(|&(p, _)| p.get() < end_page);
            match stamps.get(lo..hi) {
                Some(tracked) if !tracked.is_empty() => {
                    self.find_dirty_gpu_pages(tracked, out_dirty_pages)
                }
                _ => true,
            }
        })
    }

    /// Scans all `(page, expected_epoch)` sub-slices of `stamps` within 64 KiB `subregions`.
    fn find_dirty_gpu_pages_in_subregions(
        &self,
        stamps: &[(PageIndex, ContentEpoch)],
        subregions: &[usize],
        out_dirty_pages: &mut Vec<PageIndex>,
    ) -> bool {
        subregions.iter().all(|&sub| {
            let first_page = (sub as u64) << viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT;
            let end_page = (sub as u64).saturating_add(1)
                << viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT;
            let lo = stamps.partition_point(|&(p, _)| p.get() < first_page);
            let hi = stamps.partition_point(|&(p, _)| p.get() < end_page);
            match stamps.get(lo..hi) {
                Some(tracked) if !tracked.is_empty() => {
                    self.find_dirty_gpu_pages(tracked, out_dirty_pages)
                }
                _ => true,
            }
        })
    }

    /// Updates changed `(PageIndex, ContentEpoch)` entries in `stamps` in place and appends their
    /// indices to `out_dirty_indices`. Returns `false` when unsupported.
    fn refresh_dirty_gpu_page_epochs(
        &self,
        _stamps: &mut [(PageIndex, ContentEpoch)],
        _out_dirty_indices: &mut Vec<usize>,
    ) -> bool {
        false
    }

    /// Resolves `[gpu_va, gpu_va + len)` into ordered non-empty physical `(paddr, len)` intervals.
    fn resolve_gpu_physical_ranges(
        &self,
        _gpu_va: GpuVAddr,
        _len: ByteLen,
        _out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        Ok(())
    }

    /// Marks `phys_ranges` in host memory as produced by `image_id` at `work_seq`.
    fn mark_gpu_image_producer_ranges(
        &mut self,
        _image_id: u64,
        _phys_ranges: &[(u64, u64)],
        _work_seq: WorkSeq,
    ) -> Result<(), GpuExecError> {
        Ok(())
    }

    /// Like [`Self::mark_gpu_image_producer_ranges`], optionally returning `(pre_armed, post_armed)`
    /// captured inside the coherence gate lock on single-host backends so the caller can recognize
    /// its own armed invalidation bump.
    fn mark_gpu_image_producer_ranges_with_armed_epochs(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
    ) -> Result<Option<(u64, u64)>, GpuExecError> {
        self.mark_gpu_image_producer_ranges(image_id, phys_ranges, work_seq)?;
        Ok(None)
    }

    /// Like [`Self::mark_gpu_image_producer_ranges_with_armed_epochs`], also preserving
    /// `stamped_beside_producer` on eligible partial boundary pages so the caller's own
    /// resident SSBO window can advance `armed_invalidation_epoch` on non-4 KiB-aligned writes.
    /// Returns `Some((pre_armed, post_armed, all_partial_preserved))`.
    fn mark_gpu_image_producer_ranges_with_armed_epochs_and_beside(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
        out_restamped: &mut Vec<(PageIndex, ContentEpoch, ContentEpoch)>,
        out_reg_transitions: &mut Vec<(usize, u64, u64)>,
        out_subreg_transitions: &mut Vec<(usize, u32, u32)>,
    ) -> Result<Option<(u64, u64, bool)>, GpuExecError> {
        out_restamped.clear();
        out_reg_transitions.clear();
        out_subreg_transitions.clear();
        let all_aligned = phys_ranges
            .iter()
            .all(|&(pa, len)| len > 0 && pa.is_multiple_of(0x1000) && len.is_multiple_of(0x1000));
        Ok(self
            .mark_gpu_image_producer_ranges_with_armed_epochs(image_id, phys_ranges, work_seq)?
            .map(|(pre, post)| (pre, post, all_aligned)))
    }

    /// Advances `work_seq` on an already-marked GPU producer without bumping global/region write
    /// epochs when no page protection transitions occur (re-arms normally if concurrently landed).
    ///
    /// For bytes that are marked already. New ones need [`Self::mark_gpu_image_producer_ranges`],
    /// even on a page of the same producer: whoever read them has to look again.
    fn advance_gpu_image_producer_work_seq(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
    ) -> Result<(), GpuExecError> {
        self.mark_gpu_image_producer_ranges(image_id, phys_ranges, work_seq)
    }

    /// Marks the entire 4 KiB `page_paddr` for a report write when no watcher, sibling stamp, or
    /// other producer shares the page; otherwise marks only `exact_range`. Returns `true` when
    /// the whole page was registered.
    fn mark_report_page_or_exact(
        &mut self,
        image_id: u64,
        _page_paddr: u64,
        exact_range: (u64, u64),
        work_seq: WorkSeq,
    ) -> Result<bool, GpuExecError> {
        self.mark_gpu_image_producer_ranges(image_id, &[exact_range], work_seq)?;
        Ok(false)
    }

    /// Marks multiple GPU image producers in one batch; each item is
    /// `(image_id, phys_ranges, bump_epochs_if_unchanged)`.
    fn mark_gpu_image_producers_batch(
        &mut self,
        items: &[ImageProducerMark<'_>],
        work_seq: WorkSeq,
    ) -> Result<(), GpuExecError> {
        for &(image_id, phys_ranges, bump_if_unchanged) in items {
            if bump_if_unchanged {
                self.mark_gpu_image_producer_ranges(image_id, phys_ranges, work_seq)?;
            } else {
                self.advance_gpu_image_producer_work_seq(image_id, phys_ranges, work_seq)?;
            }
        }
        Ok(())
    }

    /// Retires an unlanded GPU producer `image_id` whose backing pages were completely
    /// overwritten and discarded on the GPU, preventing zombie producer accumulation.
    fn discard_gpu_image_producer(&mut self, _image_id: u64) -> Result<(), GpuExecError> {
        Ok(())
    }

    /// Retires multiple unlanded GPU producers in one batch.
    fn discard_gpu_image_producers_batch(&mut self, image_ids: &[u64]) -> Result<(), GpuExecError> {
        for &image_id in image_ids {
            self.discard_gpu_image_producer(image_id)?;
        }
        Ok(())
    }

    /// Trims overwritten physical byte ranges from multiple unlanded GPU image producers.
    fn trim_gpu_image_producers_batch(
        &mut self,
        _trims: &[ImageProducerTrim<'_>],
    ) -> Result<(), GpuExecError> {
        Ok(())
    }

    /// Atomically marks new GPU image producers, trims partially overwritten producers, and
    /// discards fully overwritten producers under one coherence gate lock.
    fn mark_and_trim_gpu_image_producers_batch(
        &mut self,
        marks: &[ImageProducerMark<'_>],
        trims: &[ImageProducerTrim<'_>],
        discards: &[u64],
        work_seq: WorkSeq,
    ) -> Result<(), GpuExecError> {
        if !marks.is_empty() {
            self.mark_gpu_image_producers_batch(marks, work_seq)?;
        }
        if !trims.is_empty() {
            self.trim_gpu_image_producers_batch(trims)?;
        }
        if !discards.is_empty() {
            self.discard_gpu_image_producers_batch(discards)?;
        }
        Ok(())
    }

    /// Commits landed producer bytes for `image_id` back to host memory when `still_current` holds.
    fn land_gpu_image_producer_ranges(
        &mut self,
        _image_id: u64,
        _writes: &[(u64, &[u8])],
        _still_current: bool,
    ) -> Result<bool, GpuExecError> {
        Ok(true)
    }

    /// How many reads through this bus replayed bytes from the `UndoJournal`, or were refused a
    /// page watch because of it (`docs/architecture.md` §5.4 Rule 3). It only grows.
    ///
    /// A result built from undo-replayed bytes is valid only for the current command and must not
    /// be cached. A cache takes the count before its own reads and compares after them, so a
    /// replayed read of something else in the same command does not cost it its entry.
    fn undo_reverts(&self) -> u64 {
        0
    }

    /// The read of `len` bytes at `gpu_va`, for another thread. What the GPU has there is in memory
    /// when this returns. `None` when the bus has to read them itself.
    fn detached_read(
        &mut self,
        _gpu_va: GpuVAddr,
        _len: usize,
    ) -> Result<Option<Box<dyn DetachedRead>>, GpuExecError> {
        Ok(None)
    }

    /// Current command sequence number on split `ImageStage` buses (`0` on non-split buses).
    fn current_op_seq(&self) -> u64 {
        0
    }

    /// Like [`Self::arm_ro_gpu_range`], but tolerates up to `max_volatile` `Volatile` pages,
    /// future `DataStage` SSBO producer pages, and future `UndoJournal` entries
    /// (`op_seq > current_op_seq`).
    fn arm_ro_gpu_range_partial(
        &mut self,
        _gpu_va: GpuVAddr,
        _len: ByteLen,
        _max_volatile: usize,
    ) -> Result<Option<PartialRoWatch>, GpuExecError> {
        Ok(None)
    }

    /// Lock-free exact comparison of raw `page_stamp_mirror` words for future-producer watches.
    fn validate_raw_physical_page_stamps(&self, _raw_stamps: &[(PageIndex, u64)]) -> bool {
        false
    }

    /// Like [`Self::bytes_equal_physical`], but replays `UndoJournal` entries on split
    /// `ImageStage` buses when comparing `<= 4096` bytes.
    fn bytes_equal_physical_at_op(&self, phys: u64, expected: &[u8]) -> Option<bool> {
        self.bytes_equal_physical(phys, expected)
    }
}

/// Result of [`GpuMemoryBus::arm_ro_gpu_range_partial`].
#[derive(Debug, Clone, Default)]
pub struct PartialRoWatch {
    /// Quiet/disjoint pages armed RO with their `(PageIndex, ContentEpoch)` stamps.
    pub armed_stamps: Vec<(PageIndex, ContentEpoch)>,
    /// `Volatile` pages skipped so the caller can byte-compare them.
    pub unarmed_volatile: Vec<PageIndex>,
    /// Raw `page_stamp_mirror` words (with `PAGE_STAMP_GPU_DIRTY_BIT` intact) for future-`op_seq`
    /// SSBO producer pages verified by `DirtySsboIndex`.
    pub future_producer_stamps: Vec<(PageIndex, u64)>,
    /// Earliest command `op_seq > current_op_seq` where a future SSBO or `UndoJournal` write lands.
    pub valid_until_op_seq: Option<u64>,
}

/// Batched coherence epochs snapshot from [`GpuMemoryBus::bus_epoch_snapshot`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BusEpochSnapshot {
    pub gmmu_raw: Option<u64>,
    pub host_raw: Option<u64>,
    pub gmmu_eff: Option<u64>,
    pub host_eff: Option<u64>,
    pub settled: Option<u64>,
    pub global: Option<u64>,
    pub non_inline: Option<u64>,
    pub armed: Option<u64>,
}

/// Pure Layer 1 execution sink for Fermi 2D (`0x902D`) blit operations.
pub trait Fermi2dBlitSink {
    /// Returns `true` if this sink can execute `op` with exact Maxwell semantics.
    ///
    /// When `false`, [`MaxwellChannelExecutor`] falls back to the exact Layer 1 CPU blitter
    /// (for both pitch-linear and `BlockLinear` surfaces) and increments
    /// [`SubmitStats::blits_2d_cpu_fallback`].
    fn can_execute_2d_blit(&self, _op: &Maxwell2dBlitOp) -> bool {
        true
    }

    /// Called immediately before the Layer 1 CPU 2D blit fallback reads/writes guest memory,
    /// allowing resident GPU sinks to land/invalidate overlapping surfaces.
    fn prepare_cpu_fallback_2d_blit(
        &mut self,
        _op: &Maxwell2dBlitOp,
        _bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        Ok(())
    }

    /// Executes or records a single validated Fermi 2D blit operation.
    fn blit_2d(
        &mut self,
        op: &Maxwell2dBlitOp,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError>;

    /// Called when this operation failed. Returning `true` means the failure was recorded and only
    /// this operation is lost; the default `false` rejects the rest of the submission.
    fn skip_failed(&mut self, _err: &GpuExecError) -> bool {
        false
    }
}

/// Default fail-closed Fermi 2D blit sink rejecting all `0x902D` blits with
/// [`GpuExecError::UnsupportedOp`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FailClosedFermi2dSink;

impl Fermi2dBlitSink for FailClosedFermi2dSink {
    fn blit_2d(
        &mut self,
        _op: &Maxwell2dBlitOp,
        _bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp { op: "fermi2d_blit" })
    }
}

/// Counts a finished 3D operation. A failed one ends the submission unless the sink takes the loss.
trait AsDynBus: GpuMemoryBus {
    fn as_dyn_bus(&mut self) -> &mut dyn GpuMemoryBus;
}

impl<T: GpuMemoryBus> AsDynBus for T {
    #[inline(always)]
    fn as_dyn_bus(&mut self) -> &mut dyn GpuMemoryBus {
        self
    }
}

impl AsDynBus for dyn GpuMemoryBus + '_ {
    #[inline(always)]
    fn as_dyn_bus(&mut self) -> &mut dyn GpuMemoryBus {
        self
    }
}

fn count_or_skip<S3: Maxwell3dDrawSink + ?Sized>(
    done: Result<(), GpuExecError>,
    sink: &mut S3,
    counter: &mut u64,
) -> Result<(), GpuExecError> {
    match done {
        Ok(()) => *counter = counter.saturating_add(1),
        Err(err) if !sink.skip_failed(&err) => return Err(err),
        Err(_) => {}
    }
    Ok(())
}

struct ChannelSinks<'a> {
    sink_3d: &'a mut dyn Maxwell3dDrawSink,
    compute_sink: Option<&'a mut dyn KeplerComputeSink>,
    sink_2d: Option<&'a mut dyn Fermi2dBlitSink>,
}

/// Deterministic execution statistics returned by [`MaxwellChannelExecutor::submit_gpfifo`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubmitStats {
    /// GPFIFO entries validated and processed.
    pub gpfifo_entries: u64,
    /// GPFIFO entries carrying the hardware `sync` barrier bit (bit 63).
    pub gpfifo_sync_entries: u64,
    /// Pushbuffer 32-bit words fetched and decoded.
    pub pushbuffer_words: u64,
    /// Host1x syncpoint increments executed.
    pub syncpoint_increments: u64,
    /// 4-byte or 16-byte semaphore/query releases written.
    pub semaphore_releases: u64,
    /// Puller and 3D semaphore acquires evaluated.
    pub semaphore_acquires: u64,
    /// Memory reads performed by Maxwell 3D macros (`ConditionalRender` / MME64 DMA).
    pub macro_reads: u64,
    /// Conditions of `RENDER_ENABLE_MODE` decided by the back, the time that took, and the draws
    /// and clears they held back.
    pub render_conditions: u64,
    pub render_condition_ns: u64,
    pub draws_culled: u64,
    /// Inline-to-memory uploads executed.
    pub i2m_uploads: u64,
    /// Maxwell DMA copy operations executed.
    pub dma_copies: u64,
    /// DMA bytes in GMMU holes (zero reads, discarded writes).
    pub dma_hole_bytes: u64,
    /// Maxwell DMA constant-fill clear operations executed.
    pub dma_clears: u64,
    /// Fermi 2D surface blits executed.
    pub blits_2d: u64,
    /// Fermi 2D blits routed to the exact Layer 1 CPU fallback after a connected
    /// [`Fermi2dBlitSink::can_execute_2d_blit`] returned `false`.
    pub blits_2d_cpu_fallback: u64,
    /// Inline Maxwell 3D constant buffer word updates written to GPU memory.
    pub cbuf_updates: u64,
    /// Maxwell 3D `CLEAR_SURFACE` operations dispatched to the 3D sink.
    pub clears_3d: u64,
    /// Maxwell 3D draw operations dispatched to the 3D sink.
    pub draws_3d: u64,
    /// Draws that required a full base snapshot (`draw_state_gen` or `ampere_mode` changed).
    pub draw_bases: u64,
    /// Draws that reused the cached base snapshot via delta update.
    pub draw_deltas: u64,
    /// `DrawDelta` operations rejected on `GPUBack` because no matching base snapshot was installed.
    pub draw_delta_missing_base_errors: u64,
    /// Nested `LOAD_MME_*` uploads emitted from inside an Ampere compute macro while running in
    /// queued `GPUFront ∥ GPUBack` mode.
    pub queued_compute_macro_mme_upload_errors: u64,
    /// Kepler/Maxwell Compute (`0xB1C0`) dispatches executed via a [`KeplerComputeSink`].
    pub compute_dispatches: u64,
    /// Times the channel stopped at a semaphore acquire whose value was not there yet.
    pub acquire_suspensions: u64,
    /// Acquires passed because their value was there once, although a later release replaced it
    /// before the parked channel looked again.
    pub acquires_met_late: u64,
    /// Reports of counters that are not implemented. The guest reads zero.
    pub uncounted_reports: u64,
    /// Which counters those were, one bit for each number in `REPORT_SEMAPHORE_QUERY`.
    pub uncounted_report_kinds: u32,
    /// Draws that were left out because their kind is not implemented.
    pub undrawn: Undrawn,
    /// Wall time spent fetching/decoding GPFIFO pushbuffer entries (ns).
    pub fetch_ns: u64,
    /// Wall time spent in `Maxwell3dEngine::call_method_with_bus` (including MME macros) (ns).
    pub m3d_front_ns: u64,
    /// Wall time spent in `execute_3d_op` (ns).
    pub m3d_op_ns: u64,
    /// Wall time spent flushing batched inline `CONST_BUFFER_DATA` writes to guest memory (ns).
    pub cbuf_flush_ns: u64,
    /// Wall time spent in DMA copies/clears, puller I2M uploads, and semaphore releases (ns).
    pub dma_i2m_ns: u64,
    /// Wall time spent in Fermi 2D ops (ns).
    pub m2d_ns: u64,
    /// Wall time spent in Compute engine ops (ns).
    pub mcomp_ns: u64,
    /// Wall time spent in `GPUBack` report and `ZPass` counter ops (ns).
    pub back_rep_ns: u64,
    /// Wall time spent in `GPUBack` indirect-list snapshot/land/release/patch ops (ns).
    pub back_list_ns: u64,
    /// Wall time spent in `GPUBack` semaphore, syncpoint, barrier, and CPU-memory-sync ops (ns).
    pub back_sem_ns: u64,
    /// Wall time spent building `DrawBase` snapshots and applying `DrawDelta` state before calling the 3D sink (ns).
    pub back_dapp_ns: u64,
}

impl SubmitStats {
    /// Whether a channel that was resumed stopped at the acquire it was parked on.
    #[must_use]
    pub const fn stayed_parked(&self) -> bool {
        self.semaphore_acquires == 1 && self.acquire_suspensions == 1
    }

    /// Accumulates all counters and timing buckets from `other` into `self` with saturating
    /// addition.
    pub fn merge_from(&mut self, other: &Self) {
        self.gpfifo_entries = self.gpfifo_entries.saturating_add(other.gpfifo_entries);
        self.gpfifo_sync_entries = self
            .gpfifo_sync_entries
            .saturating_add(other.gpfifo_sync_entries);
        self.pushbuffer_words = self.pushbuffer_words.saturating_add(other.pushbuffer_words);
        self.syncpoint_increments = self
            .syncpoint_increments
            .saturating_add(other.syncpoint_increments);
        self.semaphore_releases = self
            .semaphore_releases
            .saturating_add(other.semaphore_releases);
        self.semaphore_acquires = self
            .semaphore_acquires
            .saturating_add(other.semaphore_acquires);
        self.macro_reads = self.macro_reads.saturating_add(other.macro_reads);
        self.render_conditions = self
            .render_conditions
            .saturating_add(other.render_conditions);
        self.render_condition_ns = self
            .render_condition_ns
            .saturating_add(other.render_condition_ns);
        self.draws_culled = self.draws_culled.saturating_add(other.draws_culled);
        self.i2m_uploads = self.i2m_uploads.saturating_add(other.i2m_uploads);
        self.dma_copies = self.dma_copies.saturating_add(other.dma_copies);
        self.dma_hole_bytes = self.dma_hole_bytes.saturating_add(other.dma_hole_bytes);
        self.dma_clears = self.dma_clears.saturating_add(other.dma_clears);
        self.blits_2d = self.blits_2d.saturating_add(other.blits_2d);
        self.blits_2d_cpu_fallback = self
            .blits_2d_cpu_fallback
            .saturating_add(other.blits_2d_cpu_fallback);
        self.cbuf_updates = self.cbuf_updates.saturating_add(other.cbuf_updates);
        self.clears_3d = self.clears_3d.saturating_add(other.clears_3d);
        self.draws_3d = self.draws_3d.saturating_add(other.draws_3d);
        self.draw_bases = self.draw_bases.saturating_add(other.draw_bases);
        self.draw_deltas = self.draw_deltas.saturating_add(other.draw_deltas);
        self.draw_delta_missing_base_errors = self
            .draw_delta_missing_base_errors
            .saturating_add(other.draw_delta_missing_base_errors);
        self.queued_compute_macro_mme_upload_errors = self
            .queued_compute_macro_mme_upload_errors
            .saturating_add(other.queued_compute_macro_mme_upload_errors);
        self.compute_dispatches = self
            .compute_dispatches
            .saturating_add(other.compute_dispatches);
        self.acquire_suspensions = self
            .acquire_suspensions
            .saturating_add(other.acquire_suspensions);
        self.acquires_met_late = self
            .acquires_met_late
            .saturating_add(other.acquires_met_late);
        self.uncounted_reports = self
            .uncounted_reports
            .saturating_add(other.uncounted_reports);
        self.uncounted_report_kinds |= other.uncounted_report_kinds;
        self.undrawn.merge_from(other.undrawn);
        self.fetch_ns = self.fetch_ns.saturating_add(other.fetch_ns);
        self.m3d_front_ns = self.m3d_front_ns.saturating_add(other.m3d_front_ns);
        self.m3d_op_ns = self.m3d_op_ns.saturating_add(other.m3d_op_ns);
        self.cbuf_flush_ns = self.cbuf_flush_ns.saturating_add(other.cbuf_flush_ns);
        self.dma_i2m_ns = self.dma_i2m_ns.saturating_add(other.dma_i2m_ns);
        self.m2d_ns = self.m2d_ns.saturating_add(other.m2d_ns);
        self.mcomp_ns = self.mcomp_ns.saturating_add(other.mcomp_ns);
        self.back_rep_ns = self.back_rep_ns.saturating_add(other.back_rep_ns);
        self.back_list_ns = self.back_list_ns.saturating_add(other.back_list_ns);
        self.back_sem_ns = self.back_sem_ns.saturating_add(other.back_sem_ns);
        self.back_dapp_ns = self.back_dapp_ns.saturating_add(other.back_dapp_ns);
    }

    /// Records a report of an unimplemented counter kind (`0..32`).
    pub const fn count_uncounted_report(&mut self, kind: u8) {
        self.uncounted_reports = self.uncounted_reports.saturating_add(1);
        // The number has 5 bits.
        self.uncounted_report_kinds |= 1_u32.wrapping_shl(kind as u32);
    }

    #[inline]
    const fn back_exec_ns(&self) -> u64 {
        self.m3d_op_ns
            .saturating_add(self.m2d_ns)
            .saturating_add(self.mcomp_ns)
            .saturating_add(self.cbuf_flush_ns)
            .saturating_add(self.dma_i2m_ns)
    }
}

const MAX_PENDING_CBUF_RUNS: usize = 64;
const MAX_PENDING_CBUF_BYTES: usize = 65_536;

/// Batched inline `CONST_BUFFER_DATA` writes accumulated on `GPUFront` across non-memory register
/// updates and macros before emitting a [`BackOp::InlineCbufBatch`] at draw/memory-read boundaries.
#[derive(Debug)]
struct PendingCbufWrite {
    batch: Box<InlineCbufBatch>,
    min_va: u64,
    max_va: u64,
}

impl Default for PendingCbufWrite {
    fn default() -> Self {
        Self {
            batch: Box::default(),
            min_va: u64::MAX,
            max_va: 0,
        }
    }
}

impl PendingCbufWrite {
    fn clear(&mut self) {
        self.batch.clear();
        self.min_va = u64::MAX;
        self.max_va = 0;
    }

    fn is_empty(&self) -> bool {
        self.batch.is_empty()
    }

    #[inline]
    fn may_overlap(&self, start_va: u64, byte_len: u64) -> bool {
        if byte_len == 0 || self.batch.runs.is_empty() {
            return false;
        }
        let end_va = start_va.saturating_add(byte_len);
        start_va < self.max_va
            && self.min_va < end_va
            && self.overlaps_prefix(self.batch.runs.len(), start_va, end_va)
    }

    fn overlaps_prefix(&self, count: usize, start_va: u64, end_va: u64) -> bool {
        let Some(slice) = self.batch.runs.get(..count) else {
            return true;
        };
        for &(va, _, len) in slice {
            let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
            let run_end = va.saturating_add(len_u64);
            if start_va < run_end && va < end_va {
                return true;
            }
        }
        false
    }

    fn flush<S: BackOpSink>(&mut self, sink: &mut S) -> Result<(), GpuExecError> {
        self.min_va = u64::MAX;
        self.max_va = 0;
        if self.batch.runs.is_empty() {
            self.batch.bytes.clear();
            return Ok(());
        }
        let mut next = sink.take_recycled_cbuf_batch().unwrap_or_default();
        next.clear();
        let filled = std::mem::replace(&mut self.batch, next);
        let _ = sink.push_op(BackOp::InlineCbufBatch(filled))?;
        Ok(())
    }

    fn push<S: BackOpSink>(
        &mut self,
        base_addr: GpuVAddr,
        size: u32,
        offset: u32,
        word: u32,
        sink: &mut S,
    ) -> Result<(), GpuExecError> {
        if base_addr.get() == 0 {
            self.flush(sink)?;
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va: base_addr,
                len: ByteLen::new(4),
            });
        }
        let end_offset = offset
            .checked_add(4)
            .ok_or(GpuExecError::InvalidSurface("const buffer offset overflow"))?;
        if end_offset > size {
            self.flush(sink)?;
            return Err(GpuExecError::InvalidSurface(
                "const buffer update exceeds configured size",
            ));
        }
        let write_va =
            base_addr
                .get()
                .checked_add(u64::from(offset))
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: base_addr,
                    len: ByteLen::new(4),
                })?;
        self.push_words(GpuVAddr::new(write_va), &[word], sink)
    }

    fn push_words<S: BackOpSink>(
        &mut self,
        write_va: GpuVAddr,
        words: &[u32],
        sink: &mut S,
    ) -> Result<(), GpuExecError> {
        if words.is_empty() {
            return Ok(());
        }
        let byte_len = words.len().saturating_mul(4);
        let byte_len_u64 = u64::try_from(byte_len).unwrap_or(u64::MAX);
        let start_va = write_va.get();
        let Some(end_va) = start_va.checked_add(byte_len_u64) else {
            self.flush(sink)?;
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va: write_va,
                len: ByteLen::new(byte_len_u64),
            });
        };

        // Fast path: extend contiguous tail run if it fits and does not overlap earlier runs.
        if let Some(&(last_va, _, last_len)) = self.batch.runs.last() {
            let last_len_u64 = u64::try_from(last_len).unwrap_or(u64::MAX);
            if last_va.checked_add(last_len_u64) == Some(start_va)
                && self.batch.bytes.len().saturating_add(byte_len) <= MAX_PENDING_CBUF_BYTES
                && (start_va >= self.max_va
                    || !self.overlaps_prefix(
                        self.batch.runs.len().saturating_sub(1),
                        start_va,
                        end_va,
                    ))
            {
                extend_u32_le_bytes(&mut self.batch.bytes, words);
                if let Some(last) = self.batch.runs.last_mut() {
                    last.2 = last.2.saturating_add(byte_len);
                }
                self.max_va = self.max_va.max(end_va);
                return Ok(());
            }
        }

        // Fast overwrite-in-place: if `[start_va, end_va)` lies wholly within an existing pending
        // run (runs in a batch are pairwise disjoint), update its bytes directly without flushing.
        if !self.batch.runs.is_empty() && start_va < self.max_va && self.min_va < end_va {
            let mut hit: Option<usize> = None;
            for &(va, off, len) in &self.batch.runs {
                let run_end = va.saturating_add(u64::try_from(len).unwrap_or(u64::MAX));
                if start_va < run_end && va < end_va {
                    if start_va >= va
                        && end_va <= run_end
                        && let Ok(rel) = usize::try_from(start_va.saturating_sub(va))
                    {
                        hit = Some(off.saturating_add(rel));
                    } else {
                        hit = None;
                    }
                    break;
                }
            }
            if let Some(dst_off) = hit
                && let Some(dst) = self.batch.bytes.get_mut(dst_off..dst_off.saturating_add(byte_len))
            {
                for (chunk, &w) in dst.chunks_exact_mut(4).zip(words.iter()) {
                    chunk.copy_from_slice(&w.to_le_bytes());
                }
                return Ok(());
            }
        }

        // Flush when batch is full or the new run overlaps any pending run.
        if self.batch.runs.len() >= MAX_PENDING_CBUF_RUNS
            || self.batch.bytes.len().saturating_add(byte_len) > MAX_PENDING_CBUF_BYTES
            || (!self.batch.runs.is_empty()
                && start_va < self.max_va
                && self.min_va < end_va
                && self.overlaps_prefix(self.batch.runs.len(), start_va, end_va))
        {
            self.flush(sink)?;
        }

        let off = self.batch.bytes.len();
        extend_u32_le_bytes(&mut self.batch.bytes, words);
        self.batch.runs.push((start_va, off, byte_len));
        self.min_va = self.min_va.min(start_va);
        self.max_va = self.max_va.max(end_va);
        if self.batch.bytes.len() >= MAX_PENDING_CBUF_BYTES
            || self.batch.runs.len() >= MAX_PENDING_CBUF_RUNS
        {
            self.flush(sink)?;
        }
        Ok(())
    }
}

/// Appends little-endian bytes of `words` in 32-byte chunks so LLVM emits wide vector stores
/// without per-word `Vec::extend_from_slice` length/capacity checks.
#[inline]
fn extend_u32_le_bytes(dst: &mut Vec<u8>, words: &[u32]) {
    dst.reserve(words.len().saturating_mul(4));
    let mut chunks = words.chunks_exact(8);
    for c in &mut chunks {
        let mut buf = [0u8; 32];
        buf[0..4].copy_from_slice(&c[0].to_le_bytes());
        buf[4..8].copy_from_slice(&c[1].to_le_bytes());
        buf[8..12].copy_from_slice(&c[2].to_le_bytes());
        buf[12..16].copy_from_slice(&c[3].to_le_bytes());
        buf[16..20].copy_from_slice(&c[4].to_le_bytes());
        buf[20..24].copy_from_slice(&c[5].to_le_bytes());
        buf[24..28].copy_from_slice(&c[6].to_le_bytes());
        buf[28..32].copy_from_slice(&c[7].to_le_bytes());
        dst.extend_from_slice(&buf);
    }
    for &w in chunks.remainder() {
        dst.extend_from_slice(&w.to_le_bytes());
    }
}

fn flush_cbuf_batch_to_bus<B: GpuMemoryBus + ?Sized, S3: Maxwell3dDrawSink + ?Sized>(
    batch: &InlineCbufBatch,
    bus: &mut B,
    sink_3d: &mut S3,
) -> Result<(), GpuExecError> {
    // Most batches have a few runs, and clearing room for all of them costs more than those.
    match batch.runs.len() {
        0 => Ok(()),
        1..=4 => write_cbuf_runs::<4, _, _>(batch, bus, sink_3d),
        5..=16 => write_cbuf_runs::<16, _, _>(batch, bus, sink_3d),
        17..=64 => write_cbuf_runs::<64, _, _>(batch, bus, sink_3d),
        _ => write_cbuf_runs::<MAX_PENDING_CBUF_RUNS, _, _>(batch, bus, sink_3d),
    }
}

/// Writes the first `MAX` runs of a batch.
fn write_cbuf_runs<const MAX: usize, B: GpuMemoryBus + ?Sized, S3: Maxwell3dDrawSink + ?Sized>(
    batch: &InlineCbufBatch,
    bus: &mut B,
    sink_3d: &mut S3,
) -> Result<(), GpuExecError> {
    let mut writes = [(GpuVAddr::new(0), &[][..]); MAX];
    let mut n = 0_usize;
    for &(va, off, len) in &batch.runs {
        if let Some(slice) = batch.bytes.get(off..off.saturating_add(len))
            && let Some(slot) = writes.get_mut(n)
        {
            *slot = (GpuVAddr::new(va), slice);
            n = n.saturating_add(1);
        }
    }
    let slice = writes.get(..n).unwrap_or(&[]);
    let mut dirty_phys = [(0_u64, &[][..]); MAX];
    if let Some(written) = bus.write_inline_cbuf_batch(slice, &mut dirty_phys)?
        && written > 0
        && let Some(dirty_slice) = dirty_phys.get(..written)
    {
        sink_3d.notify_inline_cbuf_writes(dirty_slice);
    }
    Ok(())
}

/// Read-only bus wrapper passed into Maxwell 3D macro execution on `GPUFront` that flushes
/// `PendingCbufWrite` into `sink` lazily only when a macro actually reads GPU memory (e.g.
/// `ConditionalRender` or MME64 DMA `op 7`).
struct LazyFlushMacroBus<'a, S: BackOpSink> {
    sink: &'a mut S,
    pending: &'a mut PendingCbufWrite,
    flush_err: Option<GpuExecError>,
    macro_reads: u64,
}

impl<'a, S: BackOpSink> LazyFlushMacroBus<'a, S> {
    fn new(sink: &'a mut S, pending: &'a mut PendingCbufWrite) -> Self {
        Self {
            sink,
            pending,
            flush_err: None,
            macro_reads: 0,
        }
    }

    fn ensure_flushed(&mut self) -> Result<(), GpuExecError> {
        if let Err(err) = self.pending.flush(self.sink) {
            self.flush_err = Some(err);
            return Err(GpuExecError::InvalidSurface("pending cbuf flush failed"));
        }
        Ok(())
    }
}

impl<S: BackOpSink> GpuMemoryReader for LazyFlushMacroBus<'_, S> {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        self.ensure_flushed()?;
        self.macro_reads = self.macro_reads.saturating_add(1);
        self.sink.read_macro(gpu_va, dst)
    }

    fn defers_render_conditions(&self) -> bool {
        self.sink.defers_render_conditions()
    }

    fn render_condition(&mut self) -> Result<bool, GpuExecError> {
        self.sink.render_condition()
    }

    fn read_list_slots(
        &mut self,
        slots: &[u32],
        out_words: &mut [u32],
    ) -> Result<(), GpuExecError> {
        self.ensure_flushed()?;
        self.sink.read_list_slots(slots, out_words)
    }
}

#[derive(Debug, Default)]
struct ParkedWork {
    /// Decoded operations left in the entry being executed, the acquire first.
    ops: VecDeque<MaxwellOp>,
    /// Entries not fetched yet, with the end of each submit.
    queue: VecDeque<QueuedWork>,
    /// Semaphore word that left the acquire unmet when it was last checked.
    word: u32,
    /// The last command that was in the queue when the channel came to the acquire, if the word was
    /// read before that one ran.
    unseen_seq: Option<u64>,
    /// The channel was parked on the first of `ops` before.
    is_retry: bool,
}

/// Semaphore acquire that holds a channel, so a stall can say what it waits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParkedAcquire {
    /// GPU address of the semaphore.
    pub addr: GpuVAddr,
    /// Awaited value.
    pub payload: u32,
    /// How the word is compared with the awaited value.
    pub op: SemaphoreAcquireOp,
    /// Word found at the last check.
    pub word: u32,
}

/// What was in the queue at the last look has run when a channel is saved, so that the word only has
/// to be read once more, whatever the number of that command was.
impl SaveState for ParkedWork {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.ops.save(w)?;
        self.queue.save(w)?;
        self.word.save(w)?;
        self.unseen_seq.is_some().save(w)?;
        self.is_retry.save(w)
    }

    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Ok(Self {
            ops: SaveState::load(r)?,
            queue: SaveState::load(r)?,
            word: SaveState::load(r)?,
            unseen_seq: bool::load(r)?.then_some(0),
            is_retry: SaveState::load(r)?,
        })
    }
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
enum QueuedWork {
    Entry(WorkSeq, u64),
    SubmitEnd,
}

/// Tegra X1 / Maxwell block-linear surface geometry (`GOB = 64x8 = 512 B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockLinearSurfaceDesc {
    /// Surface width in bytes (must be non-zero).
    pub width_bytes: u32,
    /// Surface height in rows (must be non-zero).
    pub height: u32,
    /// Surface depth in slices (must be non-zero).
    pub depth: u32,
    /// Log2 block height in GOBs (`0..=5`).
    pub block_height_log2: u8,
    /// Log2 block depth in slices (`0..=5`).
    pub block_depth_log2: u8,
}

/// Subrectangle transfer descriptor for [`swizzle_subrect`] and [`unswizzle_subrect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockLinearSubrect {
    /// Block-linear surface geometry.
    pub surface: BlockLinearSurfaceDesc,
    /// X origin in bytes within the block-linear surface.
    pub origin_x_bytes: u32,
    /// Y origin in rows within the block-linear surface.
    pub origin_y: u32,
    /// Z origin (starting slice/layer) within the block-linear surface.
    pub origin_z: u32,
    /// Subrectangle width in bytes.
    pub extent_x_bytes: u32,
    /// Total rows to transfer (may span multiple 3D slices when `depth > 1`).
    pub num_lines: u32,
    /// Linear buffer row pitch in bytes (`>= extent_x_bytes`).
    pub pitch_linear: u32,
    /// When `true`, rows in the linear buffer are ordered bottom-to-top (negative pitch).
    pub reverse_linear_rows: bool,
}

/// Signed 2D blit rectangle `[x0, x1) x [y0, y1)` allowing flipped/negative directions
/// (`x1 < x0` or `y1 < y0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SignedBlitRect {
    /// Start X coordinate.
    pub x0: i32,
    /// Start Y coordinate.
    pub y0: i32,
    /// End X coordinate.
    pub x1: i32,
    /// End Y coordinate.
    pub y1: i32,
}

/// Computes the exact Tegra X1 block-linear byte offset of `(x_byte, y, z)` inside `surface`
/// (`GOB = 64x8 = 512 B`, `SWIZZLE_X_BITS = 0b100101111`, `SWIZZLE_Y_BITS = 0b011010000`).
pub fn block_linear_byte_offset(
    surface: BlockLinearSurfaceDesc,
    x_byte: u32,
    y: u32,
    z: u32,
) -> Result<usize, GpuExecError> {
    if surface.block_height_log2 > MAX_BLOCK_LOG2 || surface.block_depth_log2 > MAX_BLOCK_LOG2 {
        return Err(GpuExecError::InvalidSurface(
            "block-linear log2 exceeds hardware maximum 5",
        ));
    }
    if x_byte >= surface.width_bytes || y >= surface.height || z >= surface.depth {
        return Err(GpuExecError::InvalidSurface(
            "block-linear coordinate out of bounds",
        ));
    }

    let height_shift = u32::from(surface.block_height_log2);
    let depth_shift = u32::from(surface.block_depth_log2);
    let x_shift = GOB_SIZE_SHIFT
        .wrapping_add(height_shift)
        .wrapping_add(depth_shift);

    let gobs_x = u64::from(surface.width_bytes).div_ceil(GOB_SIZE_X as u64);
    let gob_row_bytes = gobs_x
        .checked_shl(x_shift)
        .ok_or(GpuExecError::InvalidSurface("block_size shift overflow"))?;
    let block_lines = (GOB_SIZE_Y as u64).wrapping_shl(height_shift);
    let blocks_y = u64::from(surface.height).div_ceil(block_lines);
    let slice_bytes = blocks_y
        .checked_mul(gob_row_bytes)
        .ok_or(GpuExecError::InvalidSurface("slice_size overflow"))?;

    let height_mask = 1_u64.wrapping_shl(height_shift).wrapping_sub(1);
    let depth_mask = 1_u64.wrapping_shl(depth_shift).wrapping_sub(1);

    let z64 = u64::from(z);
    let z_offset = z64
        .wrapping_shr(depth_shift)
        .checked_mul(slice_bytes)
        .and_then(|v| {
            v.checked_add(
                (z64 & depth_mask).wrapping_shl(GOB_SIZE_SHIFT.wrapping_add(height_shift)),
            )
        })
        .ok_or(GpuExecError::InvalidSurface("offset_z overflow"))?;

    let y64 = u64::from(y);
    let gob_y = y64 >> 3;
    let y_offset = gob_y
        .wrapping_shr(height_shift)
        .checked_mul(gob_row_bytes)
        .and_then(|v| v.checked_add((gob_y & height_mask).wrapping_shl(GOB_SIZE_SHIFT)))
        .ok_or(GpuExecError::InvalidSurface("offset_y overflow"))?;

    let x64 = u64::from(x_byte);
    let x_offset = (x64 >> 6)
        .checked_shl(x_shift)
        .ok_or(GpuExecError::InvalidSurface("offset_x overflow"))?;

    // Intra-GOB 64x8 swizzle (disjoint bitfields, so addition equals bitwise OR):
    // SWIZZLE_X_BITS = 0b1_0010_1111, SWIZZLE_Y_BITS = 0b0_1101_0000.
    let x_in_gob = x64 & 0x3F;
    let y_in_gob = y64 & 0x07;
    let intra_gob = (x_in_gob & 0x0F)
        .wrapping_add((x_in_gob & 0x10) << 1)
        .wrapping_add((x_in_gob & 0x20) << 3)
        .wrapping_add((y_in_gob & 0x01) << 4)
        .wrapping_add((y_in_gob & 0x06) << 5);

    let total = z_offset
        .checked_add(y_offset)
        .and_then(|v| v.checked_add(x_offset))
        .and_then(|v| v.checked_add(intra_gob))
        .ok_or(GpuExecError::InvalidSurface("block-linear offset overflow"))?;

    usize::try_from(total).map_err(|_| GpuExecError::InvalidSurface("offset exceeds usize"))
}

/// Computes the Switch 2 / Turing / Ampere block-linear byte offset of `(x_byte, y, z)` inside
/// `surface`, applying the intra-GOB sector bit swap (bit 5 <-> bit 6) via [`turing_gob_offset`].
pub fn block_linear_byte_offset_turing(
    surface: BlockLinearSurfaceDesc,
    x_byte: u32,
    y: u32,
    z: u32,
) -> Result<usize, GpuExecError> {
    block_linear_byte_offset(surface, x_byte, y, z).map(turing_gob_offset)
}

/// Computes the block-linear byte offset of `(x_byte, y, z)` inside `surface`, optionally applying
/// the Turing/Ampere intra-GOB bit 5 <-> bit 6 swap when `turing_gob_swap` is `true`.
pub fn block_linear_byte_offset_with_gob_swap(
    surface: BlockLinearSurfaceDesc,
    x_byte: u32,
    y: u32,
    z: u32,
    turing_gob_swap: bool,
) -> Result<usize, GpuExecError> {
    let offset = block_linear_byte_offset(surface, x_byte, y, z)?;
    Ok(if turing_gob_swap {
        turing_gob_offset(offset)
    } else {
        offset
    })
}

/// Copies a linear subrectangle into a Tegra X1 block-linear surface (`Vibeden@e6822ae5`
/// semantics, supporting 3D volume slice origins and reversed linear row order).
pub fn swizzle_subrect(
    dst_tiled: &mut [u8],
    src_linear: &[u8],
    rect: BlockLinearSubrect,
) -> Result<(), GpuExecError> {
    transfer_block_linear_subrect::<true, false>(dst_tiled, src_linear, rect)
}

/// Copies a Tegra X1 block-linear subrectangle into a linear buffer (`Vibeden@e6822ae5`
/// semantics, supporting 3D volume slice origins and reversed linear row order).
pub fn unswizzle_subrect(
    dst_linear: &mut [u8],
    src_tiled: &[u8],
    rect: BlockLinearSubrect,
) -> Result<(), GpuExecError> {
    transfer_block_linear_subrect::<false, false>(dst_linear, src_tiled, rect)
}

/// Copies a linear subrectangle into a Switch 2 / Turing / Ampere block-linear surface (applying
/// the intra-GOB bit 5 <-> bit 6 swap).
pub fn swizzle_subrect_turing(
    dst_tiled: &mut [u8],
    src_linear: &[u8],
    rect: BlockLinearSubrect,
) -> Result<(), GpuExecError> {
    transfer_block_linear_subrect::<true, true>(dst_tiled, src_linear, rect)
}

/// Copies a Switch 2 / Turing / Ampere block-linear subrectangle into a linear buffer (applying
/// the intra-GOB bit 5 <-> bit 6 swap).
pub fn unswizzle_subrect_turing(
    dst_linear: &mut [u8],
    src_tiled: &[u8],
    rect: BlockLinearSubrect,
) -> Result<(), GpuExecError> {
    transfer_block_linear_subrect::<false, true>(dst_linear, src_tiled, rect)
}

/// Copies a linear subrectangle into a block-linear surface, optionally applying the Turing/Ampere
/// intra-GOB bit 5 <-> bit 6 swap when `turing_gob_swap` is `true`.
pub fn swizzle_subrect_with_gob_swap(
    dst_tiled: &mut [u8],
    src_linear: &[u8],
    rect: BlockLinearSubrect,
    turing_gob_swap: bool,
) -> Result<(), GpuExecError> {
    if turing_gob_swap {
        transfer_block_linear_subrect::<true, true>(dst_tiled, src_linear, rect)
    } else {
        transfer_block_linear_subrect::<true, false>(dst_tiled, src_linear, rect)
    }
}

/// Copies a block-linear subrectangle into a linear buffer, optionally applying the Turing/Ampere
/// intra-GOB bit 5 <-> bit 6 swap when `turing_gob_swap` is `true`.
pub fn unswizzle_subrect_with_gob_swap(
    dst_linear: &mut [u8],
    src_tiled: &[u8],
    rect: BlockLinearSubrect,
    turing_gob_swap: bool,
) -> Result<(), GpuExecError> {
    if turing_gob_swap {
        transfer_block_linear_subrect::<false, true>(dst_linear, src_tiled, rect)
    } else {
        transfer_block_linear_subrect::<false, false>(dst_linear, src_tiled, rect)
    }
}

#[derive(Debug, Clone, Copy)]
struct BlockLinearLayout {
    height_shift: u32,
    depth_shift: u32,
    x_shift: u32,
    gob_x_stride: usize,
    gob_row_bytes: usize,
    slice_bytes: usize,
    height_mask: usize,
    depth_mask: usize,
}

impl BlockLinearLayout {
    fn new(surface: BlockLinearSurfaceDesc) -> Result<Self, GpuExecError> {
        if surface.block_height_log2 > MAX_BLOCK_LOG2 || surface.block_depth_log2 > MAX_BLOCK_LOG2 {
            return Err(GpuExecError::InvalidSurface(
                "block-linear log2 exceeds hardware maximum 5",
            ));
        }

        let height_shift = u32::from(surface.block_height_log2);
        let depth_shift = u32::from(surface.block_depth_log2);
        let x_shift = GOB_SIZE_SHIFT
            .wrapping_add(height_shift)
            .wrapping_add(depth_shift);
        let gob_x_stride = 1_usize
            .checked_shl(x_shift)
            .ok_or(GpuExecError::InvalidSurface("block_size shift overflow"))?;

        let gobs_x = usize::try_from(u64::from(surface.width_bytes).div_ceil(GOB_SIZE_X as u64))
            .map_err(|_| GpuExecError::InvalidSurface("gobs_x exceeds usize"))?;
        let gob_row_bytes = gobs_x
            .checked_shl(x_shift)
            .ok_or(GpuExecError::InvalidSurface("block_size shift overflow"))?;
        let block_lines = (GOB_SIZE_Y as u64).wrapping_shl(height_shift);
        let blocks_y = usize::try_from(u64::from(surface.height).div_ceil(block_lines))
            .map_err(|_| GpuExecError::InvalidSurface("blocks_y exceeds usize"))?;
        let slice_bytes = blocks_y
            .checked_mul(gob_row_bytes)
            .ok_or(GpuExecError::InvalidSurface("slice_size overflow"))?;

        let height_mask = 1_usize.wrapping_shl(height_shift).wrapping_sub(1);
        let depth_mask = 1_usize.wrapping_shl(depth_shift).wrapping_sub(1);

        Ok(Self {
            height_shift,
            depth_shift,
            x_shift,
            gob_x_stride,
            gob_row_bytes,
            slice_bytes,
            height_mask,
            depth_mask,
        })
    }

    fn z_offset(self, z: u32) -> Result<usize, GpuExecError> {
        let z_usize =
            usize::try_from(z).map_err(|_| GpuExecError::InvalidSurface("z exceeds usize"))?;
        z_usize
            .wrapping_shr(self.depth_shift)
            .checked_mul(self.slice_bytes)
            .and_then(|v| {
                v.checked_add(
                    (z_usize & self.depth_mask)
                        .wrapping_shl(GOB_SIZE_SHIFT.wrapping_add(self.height_shift)),
                )
            })
            .ok_or(GpuExecError::InvalidSurface("offset_z overflow"))
    }

    fn y_base_offset(self, y: u32) -> Result<usize, GpuExecError> {
        let y_usize =
            usize::try_from(y).map_err(|_| GpuExecError::InvalidSurface("y exceeds usize"))?;
        let gob_y = y_usize >> 3;
        let y_offset = gob_y
            .wrapping_shr(self.height_shift)
            .checked_mul(self.gob_row_bytes)
            .and_then(|v| v.checked_add((gob_y & self.height_mask).wrapping_shl(GOB_SIZE_SHIFT)))
            .ok_or(GpuExecError::InvalidSurface("offset_y overflow"))?;
        let intra_gob_y = ((y_usize & 0x01) << 4) | ((y_usize & 0x06) << 5);
        y_offset
            .checked_add(intra_gob_y)
            .ok_or(GpuExecError::InvalidSurface("offset_y overflow"))
    }
}

#[inline]
fn copy_atom<const TO_TILED: bool>(
    dst: &mut [u8],
    src: &[u8],
    lin_pos: usize,
    tiled_off: usize,
    len: usize,
) -> Result<(), GpuExecError> {
    let lin_end = lin_pos
        .checked_add(len)
        .ok_or(GpuExecError::InvalidSurface("linear offset overflow"))?;
    let tiled_end = tiled_off
        .checked_add(len)
        .ok_or(GpuExecError::InvalidSurface("tiled offset overflow"))?;
    if TO_TILED {
        let src_slice = src
            .get(lin_pos..lin_end)
            .ok_or(GpuExecError::InvalidSurface("linear source out of bounds"))?;
        let dst_slice = dst
            .get_mut(tiled_off..tiled_end)
            .ok_or(GpuExecError::InvalidSurface("tiled dest out of bounds"))?;
        dst_slice.copy_from_slice(src_slice);
    } else {
        let src_slice = src
            .get(tiled_off..tiled_end)
            .ok_or(GpuExecError::InvalidSurface("tiled source out of bounds"))?;
        let dst_slice = dst
            .get_mut(lin_pos..lin_end)
            .ok_or(GpuExecError::InvalidSurface("linear dest out of bounds"))?;
        dst_slice.copy_from_slice(src_slice);
    }
    Ok(())
}

#[inline]
const fn maybe_turing_gob<const TURING_GOB_SWAP: bool>(offset: usize) -> usize {
    if TURING_GOB_SWAP {
        turing_gob_offset(offset)
    } else {
        offset
    }
}

#[inline]
fn copy_unaligned_atom<const TO_TILED: bool, const TURING_GOB_SWAP: bool>(
    dst: &mut [u8],
    src: &[u8],
    lin_pos: usize,
    x: usize,
    remaining: usize,
    base_zy: usize,
    x_shift: u32,
) -> Result<usize, GpuExecError> {
    let run = 16_usize.wrapping_sub(x & 15).min(remaining);
    let x_gob = (x >> 6)
        .checked_shl(x_shift)
        .ok_or(GpuExecError::InvalidSurface("offset_x overflow"))?;
    let x_off = x_gob
        .wrapping_add(x & 0x0F)
        .wrapping_add((x & 0x10) << 1)
        .wrapping_add((x & 0x20) << 3);
    let tiled_off = maybe_turing_gob::<TURING_GOB_SWAP>(
        base_zy
            .checked_add(x_off)
            .ok_or(GpuExecError::InvalidSurface("tiled offset overflow"))?,
    );
    copy_atom::<TO_TILED>(dst, src, lin_pos, tiled_off, run)?;
    Ok(run)
}

fn copy_scanline<const TO_TILED: bool, const TURING_GOB_SWAP: bool>(
    dst: &mut [u8],
    src: &[u8],
    origin_x_bytes: usize,
    extent_x_bytes: usize,
    base_zy: usize,
    x_shift: u32,
    gob_x_stride: usize,
) -> Result<(), GpuExecError> {
    let mut x = origin_x_bytes;
    let mut lin_pos = 0_usize;
    let mut remaining = extent_x_bytes;

    // Unaligned head: step by 16-byte GOB atoms until 64-byte GOB-aligned or < 64 B left.
    while (x & 0x3F) != 0 && remaining >= 64 {
        let run = copy_unaligned_atom::<TO_TILED, TURING_GOB_SWAP>(
            dst, src, lin_pos, x, remaining, base_zy, x_shift,
        )?;
        lin_pos = lin_pos.wrapping_add(run);
        x = x.wrapping_add(run);
        remaining = remaining.wrapping_sub(run);
    }

    // 64-byte GOB-aligned fast path: copy 4 contiguous 16-byte GOB atoms per step.
    if x.is_multiple_of(64) && remaining >= 64 {
        let x_gob = (x >> 6)
            .checked_shl(x_shift)
            .ok_or(GpuExecError::InvalidSurface("offset_x overflow"))?;
        let mut gob_base = base_zy
            .checked_add(x_gob)
            .ok_or(GpuExecError::InvalidSurface("gob_base overflow"))?;
        while remaining >= 64 {
            copy_atom::<TO_TILED>(
                dst,
                src,
                lin_pos,
                maybe_turing_gob::<TURING_GOB_SWAP>(gob_base),
                16,
            )?;
            let off1 = maybe_turing_gob::<TURING_GOB_SWAP>(
                gob_base
                    .checked_add(32)
                    .ok_or(GpuExecError::InvalidSurface("tiled offset overflow"))?,
            );
            copy_atom::<TO_TILED>(dst, src, lin_pos.wrapping_add(16), off1, 16)?;
            let off2 = maybe_turing_gob::<TURING_GOB_SWAP>(
                gob_base
                    .checked_add(256)
                    .ok_or(GpuExecError::InvalidSurface("tiled offset overflow"))?,
            );
            copy_atom::<TO_TILED>(dst, src, lin_pos.wrapping_add(32), off2, 16)?;
            let off3 = maybe_turing_gob::<TURING_GOB_SWAP>(
                gob_base
                    .checked_add(288)
                    .ok_or(GpuExecError::InvalidSurface("tiled offset overflow"))?,
            );
            copy_atom::<TO_TILED>(dst, src, lin_pos.wrapping_add(48), off3, 16)?;

            lin_pos = lin_pos.wrapping_add(64);
            x = x.wrapping_add(64);
            remaining = remaining.wrapping_sub(64);
            if remaining >= 64 {
                gob_base = gob_base
                    .checked_add(gob_x_stride)
                    .ok_or(GpuExecError::InvalidSurface("gob_base overflow"))?;
            }
        }
    }

    // Tail: finish remaining < 64 bytes with the 16-byte atom loop.
    while remaining > 0 {
        let run = copy_unaligned_atom::<TO_TILED, TURING_GOB_SWAP>(
            dst, src, lin_pos, x, remaining, base_zy, x_shift,
        )?;
        lin_pos = lin_pos.wrapping_add(run);
        x = x.wrapping_add(run);
        remaining = remaining.wrapping_sub(run);
    }

    Ok(())
}

fn transfer_block_linear_subrect<const TO_TILED: bool, const TURING_GOB_SWAP: bool>(
    dst: &mut [u8],
    src: &[u8],
    rect: BlockLinearSubrect,
) -> Result<(), GpuExecError> {
    if rect.extent_x_bytes == 0 || rect.num_lines == 0 {
        return Ok(());
    }
    let surf = rect.surface;
    if rect.origin_z >= surf.depth {
        return Err(GpuExecError::InvalidSurface(
            "block-linear origin_z out of bounds",
        ));
    }
    if rect.origin_y >= surf.height {
        return Err(GpuExecError::InvalidSurface(
            "block-linear origin_y out of bounds",
        ));
    }
    let end_x = rect
        .origin_x_bytes
        .checked_add(rect.extent_x_bytes)
        .ok_or(GpuExecError::InvalidSurface("block-linear X overflow"))?;
    if end_x > surf.width_bytes {
        return Err(GpuExecError::InvalidSurface(
            "block-linear subrect exceeds surface width",
        ));
    }
    if rect.pitch_linear < rect.extent_x_bytes {
        return Err(GpuExecError::InvalidSurface(
            "linear pitch smaller than extent_x_bytes",
        ));
    }

    let layout = BlockLinearLayout::new(surf)?;
    let mut unprocessed_lines = rect.num_lines;
    let max_lines_per_slice = surf.height.saturating_sub(rect.origin_y);
    let extent_y = rect.num_lines.min(max_lines_per_slice);
    let pitch = usize::try_from(rect.pitch_linear)
        .map_err(|_| GpuExecError::InvalidSurface("pitch exceeds usize"))?;
    let origin_x = usize::try_from(rect.origin_x_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("origin_x_bytes exceeds usize"))?;
    let extent_x = usize::try_from(rect.extent_x_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("extent_x_bytes exceeds usize"))?;

    for z in rect.origin_z..surf.depth {
        let lines_in_y = unprocessed_lines.min(extent_y);
        let z_offset = layout.z_offset(z)?;
        for line in 0..lines_in_y {
            let y = rect
                .origin_y
                .checked_add(line)
                .ok_or(GpuExecError::InvalidSurface("block-linear Y overflow"))?;
            let linear_row_u32 = if rect.reverse_linear_rows {
                unprocessed_lines
                    .checked_sub(line)
                    .and_then(|v| v.checked_sub(1))
                    .ok_or(GpuExecError::InvalidSurface("reverse row underflow"))?
            } else {
                z.checked_sub(rect.origin_z)
                    .and_then(|dz| dz.checked_mul(surf.height))
                    .and_then(|base| base.checked_add(line))
                    .ok_or(GpuExecError::InvalidSurface("linear row overflow"))?
            };
            let linear_row_idx = usize::try_from(linear_row_u32)
                .map_err(|_| GpuExecError::InvalidSurface("linear row exceeds usize"))?;
            let linear_row_off = linear_row_idx
                .checked_mul(pitch)
                .ok_or(GpuExecError::InvalidSurface("linear row offset overflow"))?;
            let linear_row_end = linear_row_off
                .checked_add(extent_x)
                .ok_or(GpuExecError::InvalidSurface("linear offset overflow"))?;

            let base_zy = z_offset
                .checked_add(layout.y_base_offset(y)?)
                .ok_or(GpuExecError::InvalidSurface("base_zy overflow"))?;

            if TO_TILED {
                let linear_row = src
                    .get(linear_row_off..linear_row_end)
                    .ok_or(GpuExecError::InvalidSurface("linear source out of bounds"))?;
                copy_scanline::<true, TURING_GOB_SWAP>(
                    dst,
                    linear_row,
                    origin_x,
                    extent_x,
                    base_zy,
                    layout.x_shift,
                    layout.gob_x_stride,
                )?;
            } else {
                let linear_row = dst
                    .get_mut(linear_row_off..linear_row_end)
                    .ok_or(GpuExecError::InvalidSurface("linear dest out of bounds"))?;
                copy_scanline::<false, TURING_GOB_SWAP>(
                    linear_row,
                    src,
                    origin_x,
                    extent_x,
                    base_zy,
                    layout.x_shift,
                    layout.gob_x_stride,
                )?;
            }
        }
        unprocessed_lines = unprocessed_lines.saturating_sub(lines_in_y);
        if unprocessed_lines == 0 {
            return Ok(());
        }
    }

    Err(GpuExecError::InvalidSurface(
        "block-linear subrect exceeds surface depth",
    ))
}

/// Descriptor for a 2D pitched-to-pitched DMA copy with signed row strides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SignedPitchedCopy {
    /// Source base GPU virtual address (first row).
    pub src_va: GpuVAddr,
    /// Destination base GPU virtual address (first row).
    pub dst_va: GpuVAddr,
    /// Signed source row stride in bytes (negative walks upward).
    pub pitch_in: i32,
    /// Signed destination row stride in bytes (negative walks upward).
    pub pitch_out: i32,
    /// Bytes copied per row.
    pub line_length_bytes: u32,
    /// Total rows copied.
    pub line_count: u32,
}

/// Executes a 2D pitched-to-pitched DMA copy supporting signed (positive or inverted/negative)
/// `pitch_in` and `pitch_out` strides (`Vibeden@e6822ae5`).
///
/// Pre-validates pitch magnitude, `max_surface_bytes`, signed address arithmetic, and 40-bit
/// Maxwell GPU VA bounds (`end <= 1 << 40`) across all four copy endpoints (`src_va`, `last_src`,
/// `dst_va`, `last_dst`) before performing any bus I/O. Bus-level mapping/fault checks still occur
/// per row during `read_gpu`/`write_gpu` (this pre-validation covers arithmetic and 40-bit VA
/// bounds, not bus-mapping atomicity across intermediate lines).
pub fn execute_pitched_copy_signed(
    bus: &mut dyn GpuMemoryBus,
    copy: SignedPitchedCopy,
    max_surface_bytes: usize,
) -> Result<(), GpuExecError> {
    if copy.line_length_bytes == 0 || copy.line_count == 0 {
        return Ok(());
    }
    if copy.line_count > 1
        && (copy.pitch_in.unsigned_abs() < copy.line_length_bytes
            || copy.pitch_out.unsigned_abs() < copy.line_length_bytes)
    {
        return Err(GpuExecError::InvalidSurface(
            "signed pitched copy pitch magnitude smaller than line_length_bytes",
        ));
    }
    let line_len = usize::try_from(copy.line_length_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("line_length exceeds usize"))?;
    if line_len > max_surface_bytes {
        return Err(GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: line_len,
            limit: max_surface_bytes,
        });
    }
    let last_line = copy.line_count.wrapping_sub(1);
    let last_src = offset_signed_va(copy.src_va, copy.pitch_in, last_line)?;
    let last_dst = offset_signed_va(copy.dst_va, copy.pitch_out, last_line)?;
    let line_len_u64 = u64::from(copy.line_length_bytes);
    for va in [copy.src_va, last_src, copy.dst_va, last_dst] {
        if va
            .get()
            .checked_add(line_len_u64)
            .is_none_or(|end| end > MAX_GPU_VA_40_EXCLUSIVE)
        {
            return Err(GpuExecError::UnmappedGpuVa {
                gpu_va: va,
                len: ByteLen::new(line_len_u64),
            });
        }
    }
    let mut row_buf = vec![0u8; line_len];
    for line in 0..copy.line_count {
        let src_row_va = offset_signed_va(copy.src_va, copy.pitch_in, line)?;
        let dst_row_va = offset_signed_va(copy.dst_va, copy.pitch_out, line)?;
        bus.read_gpu(src_row_va, &mut row_buf)?;
        bus.write_gpu(dst_row_va, &row_buf)?;
    }
    Ok(())
}

fn offset_signed_va(base: GpuVAddr, pitch: i32, line: u32) -> Result<GpuVAddr, GpuExecError> {
    let delta = i64::from(pitch)
        .checked_mul(i64::from(line))
        .ok_or(GpuExecError::InvalidSurface("signed pitch offset overflow"))?;
    let raw = if delta >= 0 {
        let mag = u64::try_from(delta)
            .map_err(|_| GpuExecError::InvalidSurface("signed pitch conversion failed"))?;
        base.get()
            .checked_add(mag)
            .ok_or(GpuExecError::UnmappedGpuVa {
                gpu_va: base,
                len: ByteLen::new(mag),
            })?
    } else {
        let mag = delta.unsigned_abs();
        base.get()
            .checked_sub(mag)
            .ok_or(GpuExecError::UnmappedGpuVa {
                gpu_va: base,
                len: ByteLen::new(mag),
            })?
    };
    Ok(GpuVAddr::new(raw))
}

#[derive(Debug)]
struct CachedDrawSnap {
    gens: DrawStateGens,
    cbuf_exec_id: u64,
    cbuf_stage_gens: [u64; super::NUM_BIND_GROUP_STAGES],
    program_region: GpuVAddr,
    snap: Box<super::Maxwell3dDrawSnapshot>,
}

static NEXT_CHANNEL_EXEC_ID: AtomicU64 = AtomicU64::new(1);

/// Fixed 256-set × 4-way (1,024-slot) split tag/payload cache for pending inline/I2M QMD overlays.
///
/// Each set's 4 `(aligned_va, op_seq)` tags occupy exactly one 64-byte cache line (`16 KiB` total),
/// eliminating `HashMap` hashing and 139 KiB linear eviction scans on every packed linear I2M upload.
#[derive(Debug)]
struct FrontQmdOverlays {
    tags: Box<[[(u64, u64); Self::WAYS]]>,
    words: Box<[[[u32; QMD_WORDS]; Self::WAYS]]>,
}

impl FrontQmdOverlays {
    const SETS: usize = 256;
    const WAYS: usize = 4;

    fn new() -> Self {
        Self {
            tags: vec![[(0_u64, 0_u64); Self::WAYS]; Self::SETS].into_boxed_slice(),
            words: vec![[[0_u32; QMD_WORDS]; Self::WAYS]; Self::SETS].into_boxed_slice(),
        }
    }

    #[inline]
    const fn set_idx(aligned_va: u64) -> usize {
        (((aligned_va >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize
    }

    #[inline]
    fn get(&self, aligned_va: u64) -> Option<([u32; QMD_WORDS], u64)> {
        let set = Self::set_idx(aligned_va);
        let set_tags = self.tags.get(set)?;
        for (way, &(va, seq)) in set_tags.iter().enumerate() {
            if seq != 0 && va == aligned_va {
                let words = self.words.get(set)?.get(way).copied()?;
                return Some((words, seq));
            }
        }
        None
    }

    fn store(
        &mut self,
        aligned_va: u64,
        words: [u32; QMD_WORDS],
        op_seq: u64,
        data_consumed: u64,
    ) {
        if op_seq == 0 {
            return;
        }
        let set = Self::set_idx(aligned_va);
        let (Some(set_tags), Some(set_words)) = (self.tags.get_mut(set), self.words.get_mut(set))
        else {
            return;
        };
        let mut victim = 0_usize;
        let mut oldest_seq = u64::MAX;
        let mut free_way: Option<usize> = None;
        for (way, &(va, seq)) in set_tags.iter().enumerate() {
            if seq != 0 && va == aligned_va {
                if let Some(tag) = set_tags.get_mut(way) {
                    tag.1 = op_seq;
                }
                if let Some(slot) = set_words.get_mut(way) {
                    *slot = words;
                }
                return;
            }
            if free_way.is_none() && (seq == 0 || seq <= data_consumed) {
                free_way = Some(way);
            }
            if seq < oldest_seq {
                oldest_seq = seq;
                victim = way;
            }
        }
        let dst_way = free_way.unwrap_or(victim);
        if let Some(tag) = set_tags.get_mut(dst_way) {
            *tag = (aligned_va, op_seq);
        }
        if let Some(slot) = set_words.get_mut(dst_way) {
            *slot = words;
        }
    }
}

/// Front-end shadow of [`NativeQmdScheduler`] and inline/I2M QMD overlays shared across all
/// channels in the same TSG on `GPUFront` so cross-channel PCAS dependency signals stay in sync
/// without draining `GPUBack`.
#[derive(Debug)]
#[derive(viberden_state::SaveState)]
pub struct FrontQmdSchedulerState {
    /// Shadow scheduler state mirrored on `GPUFront`.
    pub sched: NativeQmdScheduler,
    /// `true` while `sched` matches `GPUBack`'s `NativeQmdScheduler` at the front cursor.
    pub current: bool,
    /// Lazily allocated 1,024-slot split tag/payload cache of pending inline/I2M QMD overlays.
    #[state(skip, reason = "all of it is in memory at a cut")]
    overlays: Option<Box<FrontQmdOverlays>>,
}

impl Default for FrontQmdSchedulerState {
    fn default() -> Self {
        Self {
            sched: NativeQmdScheduler::default(),
            current: true,
            overlays: None,
        }
    }
}

impl FrontQmdSchedulerState {
    fn store_overlay(
        &mut self,
        aligned_va: u64,
        words: [u32; QMD_WORDS],
        op_seq: u64,
        data_consumed: u64,
    ) {
        self.overlays
            .get_or_insert_with(|| Box::new(FrontQmdOverlays::new()))
            .store(aligned_va, words, op_seq, data_consumed);
    }

    #[inline]
    fn queued_overlay(
        overlays: Option<&FrontQmdOverlays>,
        aligned_va: u64,
        data_consumed: u64,
        sink: &mut dyn BackOpSink,
    ) -> Option<[u32; QMD_WORDS]> {
        let (words, seq) = overlays?.get(aligned_va)?;
        (seq > data_consumed
            && !sink.has_write_after_seq(GpuVAddr::new(aligned_va), QMD_BYTE_SIZE as u64, seq))
        .then_some(words)
    }
}

/// Pure Layer 1 front-end executor for a single Maxwell/Ampere GPU channel (`GPUFront`).
///
/// Owns GPFIFO fetching, [`Puller`], [`Maxwell3dEngine`], `PendingCbufWrite` batching, and
/// semaphore-acquire parking. Reads guest GPU memory exclusively through [`BackOpSink`] and never
/// writes guest RAM, lands surfaces, or increments Host1x syncpoints directly.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "facts of the channel that have nothing to do with each other"
)]
#[derive(viberden_state::SaveState)]
#[state(in_place)]
pub struct MaxwellFrontExecutor {
    #[state(skip, reason = "belongs to the session")]
    exec_id: u64,
    #[state(skip, reason = "belongs to the session")]
    channel: ChannelHandle,
    #[state(skip, reason = "a setting of the session")]
    limits: GpuExecLimits,
    puller: Puller,
    maxwell_3d: Maxwell3dEngine,
    turing_shared: Arc<Mutex<TuringMmeSharedContext>>,
    #[state(skip, reason = "counts in this session")]
    turing_version: Arc<AtomicU64>,
    #[state(skip, reason = "made from the program")]
    compute_turing_snapshot_cache: Option<(u64, Arc<TuringMmeProgramSnapshot>)>,
    compute_in_macro: bool,
    front_compute_regs: Box<[u32]>,
    front_compute_turing_mme: TuringMmeInterpreter,
    #[state(skip, reason = "room for work")]
    front_compute_overlay: ComputeOverlayScratch,
    front_compute_pending_macro: Option<u16>,
    front_compute_macro_params: Vec<u32>,
    #[state(skip, reason = "room for work")]
    front_compute_macro_emitted: Vec<MmeEmittedMethod>,
    front_compute_i2m: MaxwellI2mState,
    back_qmd_sched: Option<Arc<Mutex<NativeQmdScheduler>>>,
    #[state(skip, reason = "belongs to the session")]
    back_compute_state: Option<Arc<SharedFrontComputeState>>,
    front_qmd: Arc<Mutex<FrontQmdSchedulerState>>,
    /// `false` once front compute state (`front_compute_regs` / `front_compute_turing_mme` Data
    /// RAM) diverges from `GPUBack` (e.g. a non-blocking macro snapshot error or malformed macro
    /// stream), refusing further carried compute calls so dry-runs never read stale front state.
    front_compute_state_valid: bool,
    native_ampere_seen: bool,
    #[state(skip, reason = "counts in this session")]
    last_sync_seq: u64,
    #[state(skip, reason = "only a report")]
    last_op_tag: &'static str,
    /// Set while the channel waits for a semaphore that the CPU or another channel has not
    /// released yet; the hardware puller stalls there, so later work queues behind it.
    parked: Option<ParkedWork>,
    #[state(skip, reason = "belongs to the session")]
    waiters: AcquireWaiters,
    #[state(skip, reason = "room for work")]
    ops_3d_scratch: Vec<Front3dOp>,
    #[state(skip, reason = "room for work")]
    decoded_scratch: Vec<MaxwellOp>,
    #[state(skip, reason = "room for work")]
    single_op_scratch: Vec<MaxwellOp>,
    #[state(skip, reason = "room for work")]
    raw_bytes_scratch: Vec<u8>,
    #[state(skip, reason = "room for work")]
    words_scratch: Vec<u32>,
    #[state(skip, reason = "room for work")]
    work_queue_scratch: VecDeque<QueuedWork>,
    #[state(skip, reason = "room for work")]
    work_ops_scratch: VecDeque<MaxwellOp>,
    #[state(skip, reason = "room for work")]
    pending_cbuf_scratch: PendingCbufWrite,
    /// Gates per-op `Instant::now()` profiling timers (`false` when `--stats perf` is off).
    #[state(skip, reason = "a setting of the session")]
    timing_enabled: bool,
    /// SL-5 shared indirect list slot table (`None` disables SL-5 carrying).
    #[state(skip, reason = "belongs to the session")]
    list_slots: Option<Arc<ListSlotTable>>,
    #[state(skip, reason = "settled before")]
    list_compute_front: ComputeListFront,
    #[state(skip, reason = "room for work")]
    list_emits_scratch: Vec<TaggedWrite>,
    #[state(skip, reason = "room for work")]
    list_releases_scratch: Vec<u16>,
    #[state(skip, reason = "settled before")]
    pending_compute_owed_lands: Vec<(GpuVAddr, u16, u8)>,
    #[state(skip, reason = "settled before")]
    pending_compute_owed_releases: Vec<u16>,
}

impl Drop for MaxwellFrontExecutor {
    fn drop(&mut self) {
        // The waits outlive the channel, and its handle may be used again.
        self.waiters.forget(self.channel);
    }
}

impl MaxwellFrontExecutor {
    /// Creates a clean [`MaxwellFrontExecutor`] with its own MME64 shared context.
    pub fn new(channel: ChannelHandle, limits: GpuExecLimits) -> Result<Self, GpuExecError> {
        let turing_ctx = TuringMmeSharedContext::new_shared();
        Self::with_shared_turing_context(channel, limits, turing_ctx)
    }

    /// Creates a clean [`MaxwellFrontExecutor`] attached to a TSG-shared MME64 program store.
    pub fn with_shared_turing_context(
        channel: ChannelHandle,
        limits: GpuExecLimits,
        turing_ctx: Arc<Mutex<TuringMmeSharedContext>>,
    ) -> Result<Self, GpuExecError> {
        limits.validate()?;
        let puller = Puller::new(limits.puller)?;
        let exec_id = NEXT_CHANNEL_EXEC_ID.fetch_add(1, Ordering::Relaxed);
        let mut maxwell_3d = Maxwell3dEngine::new(limits.mme)?;
        maxwell_3d.set_exec_id(exec_id);
        maxwell_3d.set_shared_turing_context(Arc::clone(&turing_ctx));
        let turing_version = turing_ctx
            .lock()
            .map_or_else(|_| Arc::new(AtomicU64::new(0)), |ctx| ctx.version_counter());
        Ok(Self {
            exec_id,
            channel,
            limits,
            puller,
            maxwell_3d,
            turing_shared: turing_ctx,
            turing_version,
            compute_turing_snapshot_cache: None,
            compute_in_macro: false,
            front_compute_regs: vec![0_u32; AMPERE_COMPUTE_REG_COUNT].into_boxed_slice(),
            front_compute_turing_mme: TuringMmeInterpreter::default(),
            front_compute_overlay: ComputeOverlayScratch::default(),
            front_compute_pending_macro: None,
            front_compute_macro_params: Vec::new(),
            front_compute_macro_emitted: Vec::new(),
            front_compute_i2m: MaxwellI2mState::default(),
            back_qmd_sched: None,
            back_compute_state: None,
            front_qmd: Arc::new(Mutex::new(FrontQmdSchedulerState::default())),
            front_compute_state_valid: true,
            native_ampere_seen: false,
            last_sync_seq: 0,
            last_op_tag: "init",
            parked: None,
            waiters: AcquireWaiters::default(),
            ops_3d_scratch: Vec::new(),
            decoded_scratch: Vec::new(),
            single_op_scratch: Vec::new(),
            raw_bytes_scratch: Vec::new(),
            words_scratch: Vec::new(),
            work_queue_scratch: VecDeque::new(),
            work_ops_scratch: VecDeque::new(),
            pending_cbuf_scratch: PendingCbufWrite::default(),
            timing_enabled: true,
            list_slots: None,
            list_compute_front: ComputeListFront::default(),
            list_emits_scratch: Vec::new(),
            list_releases_scratch: Vec::new(),
            pending_compute_owed_lands: Vec::new(),
            pending_compute_owed_releases: Vec::new(),
        })
    }

    /// Attaches the shared SL-5 indirect list slot table to both Compute and 3D front trackers.
    pub fn set_list_slots(&mut self, table: Arc<ListSlotTable>) {
        self.maxwell_3d.set_list_slots(Arc::clone(&table));
        self.list_slots = Some(table);
    }

    /// Attaches the waits shared by the channels of the session, seen from this channel's address
    /// space.
    pub fn set_acquire_waiters(&mut self, waiters: AcquireWaiters) {
        self.waiters = waiters;
    }

    /// Attaches the TSG-shared front-end QMD shadow state so sibling channels in the same TSG
    /// mirror PCAS dependency signals together on `GPUFront`.
    pub fn set_front_qmd_scheduler(&mut self, front_qmd: Arc<Mutex<FrontQmdSchedulerState>>) {
        self.front_qmd = front_qmd;
    }

    #[inline]
    fn is_front_qmd_current(&self) -> bool {
        self.front_qmd.lock().is_ok_and(|g| g.current)
    }

    #[inline]
    fn mark_front_qmd_stale(&self) {
        if let Ok(mut g) = self.front_qmd.lock() {
            g.current = false;
        }
    }

    /// Attaches the shared back-end `NativeQmdScheduler` so `GPUFront` can resync its shadow
    /// QMD dependency table whenever `GPUBack` drains.
    pub fn set_back_qmd_scheduler(&mut self, sched: Arc<Mutex<NativeQmdScheduler>>) {
        let back_empty = sched.lock().is_ok_and(|g| g.signal_count() == 0);
        if let Ok(mut front) = self.front_qmd.lock() {
            let front_empty = front.sched.signal_count() == 0;
            if !back_empty || !front_empty {
                front.current = false;
            }
        }
        self.back_qmd_sched = Some(sched);
    }

    /// Attaches the per-channel `SharedFrontComputeState` so `GPUFront` can resync compute
    /// registers and MME64 Data RAM from `GPUBack` after a divergence invalidation.
    pub fn set_back_compute_state(&mut self, state: Arc<SharedFrontComputeState>) {
        self.back_compute_state = Some(state);
    }

    fn invalidate_front_compute_state(&mut self, sink: &mut dyn BackOpSink) {
        if self.front_compute_state_valid {
            self.front_compute_state_valid = false;
            sink.note_qmd_diag(5);
        }
        if let Some(back) = &self.back_compute_state {
            back.request_resync();
        }
    }

    /// Decides an acquire by the word that is there now, or by a release that met it since the
    /// channel first waited for it and that a later one has overwritten.
    ///
    /// Returns the word that leaves it unmet, or `None` if it passes.
    fn unmet_acquire(
        &self,
        sink: &mut dyn BackOpSink,
        addr: GpuVAddr,
        payload: u32,
        op: SemaphoreAcquireOp,
        stats: &mut SubmitStats,
    ) -> Result<Option<u32>, GpuExecError> {
        let met_late = std::cell::Cell::new(false);
        let watch = || {
            if !met_late.get() {
                met_late.set(self.waiters.wait(self.channel, addr, payload, op));
            }
        };
        let check = sink.check_acquire(addr, payload, op, &watch);
        if !matches!(check, Ok(check) if !check.met) {
            self.waiters.forget(self.channel);
            return check.map(|_| None);
        }
        // A release may have met it while the word was being read.
        watch();
        stats.acquires_met_late = stats
            .acquires_met_late
            .saturating_add(u64::from(met_late.get()));
        Ok(check
            .ok()
            .map(|check| check.word)
            .filter(|_| !met_late.get()))
    }

    /// Enables or disables per-op `Instant::now()` timing collection on this front executor.
    pub fn set_timing_enabled(&mut self, enabled: bool) {
        self.timing_enabled = enabled;
    }

    /// Returns the static site tag of the most recent front-end GPU operation attempted.
    #[must_use]
    pub const fn last_op_tag(&self) -> &'static str {
        self.last_op_tag
    }

    /// Returns the most recent `BackOp` sequence recorded at a GPFIFO `sync` (bit 63) entry.
    #[must_use]
    pub const fn last_sync_seq(&self) -> u64 {
        self.last_sync_seq
    }

    /// Returns whether this channel is parked on an unmet semaphore acquire.
    #[must_use]
    pub const fn is_parked(&self) -> bool {
        self.parked.is_some()
    }

    /// Whether a release met the acquire that this channel is parked on, so that it can go on.
    #[must_use]
    pub fn is_released(&self) -> bool {
        self.parked.is_some() && self.waiters.is_met(self.channel)
    }

    /// The command after which the word of the acquire that this channel is parked on has to be read
    /// again: draws, clears and shaders in the queue may write it, and nothing tells when they do.
    #[must_use]
    pub fn unseen_seq(&self) -> Option<u64> {
        self.parked.as_ref()?.unseen_seq
    }

    /// Parks the channel on the first of the `work`, up to the command `queued`. The word was
    /// `found` when the back had `consumed` that much of the queue. What comes after this look is
    /// only seen when a release meets the acquire, or with the next request of the guest.
    fn park(
        &mut self,
        mut work: ParkedWork,
        (found, consumed): (u32, u64),
        queued: u64,
        stats: &mut SubmitStats,
    ) {
        let last = if std::mem::take(&mut work.is_retry) {
            work.unseen_seq
        } else {
            Some(queued)
        };
        work.unseen_seq = last.filter(|&seq| consumed < seq);
        work.word = found;
        stats.acquire_suspensions = stats.acquire_suspensions.saturating_add(1);
        self.parked = Some(work);
    }

    /// Returns the acquire this channel is parked on.
    #[must_use]
    pub fn parked_acquire(&self) -> Option<ParkedAcquire> {
        let parked = self.parked.as_ref()?;
        match parked.ops.front()?.kind {
            MaxwellOpKind::Semaphore(SemaphoreAction::Acquire { addr, payload, op }) => {
                Some(ParkedAcquire {
                    addr,
                    payload,
                    op,
                    word: parked.word,
                })
            }
            _ => None,
        }
    }

    /// Returns a cloned handle to the TSG-shared MME64 program store context.
    #[must_use]
    pub fn shared_turing_context(&self) -> Arc<Mutex<TuringMmeSharedContext>> {
        Arc::clone(&self.turing_shared)
    }

    /// Returns a shared reference to the owned [`Puller`].
    #[must_use]
    pub const fn puller(&self) -> &Puller {
        &self.puller
    }

    /// Returns a shared reference to the owned [`Maxwell3dEngine`].
    #[must_use]
    pub const fn maxwell_3d(&self) -> &Maxwell3dEngine {
        &self.maxwell_3d
    }

    /// Resets front-end channel state while attaching `turing_ctx`.
    pub fn reset_with_turing_context(
        &mut self,
        turing_ctx: Arc<Mutex<TuringMmeSharedContext>>,
    ) -> Result<(), GpuExecError> {
        self.puller.reset();
        self.maxwell_3d = Maxwell3dEngine::new(self.limits.mme)?;
        self.maxwell_3d.set_exec_id(self.exec_id);
        self.maxwell_3d
            .set_shared_turing_context(Arc::clone(&turing_ctx));
        let turing_version = turing_ctx
            .lock()
            .map_or_else(|_| Arc::new(AtomicU64::new(0)), |ctx| ctx.version_counter());
        self.turing_shared = turing_ctx;
        self.turing_version = turing_version;
        self.compute_turing_snapshot_cache = None;
        self.compute_in_macro = false;
        self.native_ampere_seen = false;
        self.last_sync_seq = 0;
        self.parked = None;
        self.waiters.forget(self.channel);
        self.pending_cbuf_scratch.clear();
        Ok(())
    }

    /// Fetches, decodes, and emits [`BackOp`]s for `entries` into `sink` in exact stream order.
    pub fn submit_gpfifo(
        &mut self,
        work_seq: WorkSeq,
        entries: &[u64],
        sink: &mut impl BackOpSink,
    ) -> Result<SubmitStats, GpuExecError> {
        let mut stats = SubmitStats::default();
        let queued = entries
            .iter()
            .map(|&raw| QueuedWork::Entry(work_seq, raw))
            .chain([QueuedWork::SubmitEnd]);
        if let Some(parked) = &mut self.parked {
            // The puller has not reached this submit: it runs after the parked work.
            parked.queue.extend(queued);
            return Ok(stats);
        }
        let mut queue = std::mem::take(&mut self.work_queue_scratch);
        queue.clear();
        queue.extend(queued);
        let mut ops = std::mem::take(&mut self.work_ops_scratch);
        ops.clear();
        let work = ParkedWork {
            ops,
            queue,
            ..ParkedWork::default()
        };
        self.run(work, sink, &mut stats)?;
        Ok(stats)
    }

    /// Retries parked work against `sink`. Returns front-end stats and the number of whole submits
    /// that completed; the channel stays parked if it meets another unmet acquire.
    pub fn resume(
        &mut self,
        sink: &mut impl BackOpSink,
    ) -> Result<(SubmitStats, usize), GpuExecError> {
        let mut stats = SubmitStats::default();
        let Some(mut parked) = self.parked.take() else {
            return Ok((stats, 0));
        };
        parked.is_retry = true;
        let completed = self.run(parked, sink, &mut stats)?;
        Ok((stats, completed))
    }

    fn capture_compute_mme_snapshot(
        &mut self,
    ) -> Result<Arc<TuringMmeProgramSnapshot>, GpuExecError> {
        let cur_ver = self.turing_version.load(Ordering::Acquire);
        if let Some((cached_ver, ref cached_snap)) = self.compute_turing_snapshot_cache
            && cached_ver == cur_ver
        {
            return Ok(Arc::clone(cached_snap));
        }
        let mut ctx = self.turing_shared.lock().map_err(|_| {
            GpuExecError::InvalidSurface("Turing MME64 shared context lock poisoned")
        })?;
        let (ver, snap) = ctx.compute_snapshot();
        drop(ctx);
        self.compute_turing_snapshot_cache = Some((ver, Arc::clone(&snap)));
        Ok(snap)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single front-end interpreter loop over parked work"
    )]
    fn run<S: BackOpSink>(
        &mut self,
        mut work: ParkedWork,
        sink: &mut S,
        stats: &mut SubmitStats,
    ) -> Result<usize, GpuExecError> {
        let mut completed = 0_usize;
        let mut ops_3d = std::mem::take(&mut self.ops_3d_scratch);
        ops_3d.clear();
        let mut decoded = std::mem::take(&mut self.decoded_scratch);
        decoded.clear();
        let mut single_op = std::mem::take(&mut self.single_op_scratch);
        single_op.clear();
        let mut words_scratch = std::mem::take(&mut self.words_scratch);
        words_scratch.clear();
        let mut puller = std::mem::replace(&mut self.puller, Puller::placeholder());
        let mut pending_cbuf = std::mem::take(&mut self.pending_cbuf_scratch);
        pending_cbuf.clear();
        let res = (|| -> Result<usize, GpuExecError> {
            loop {
                if !work.ops.is_empty() {
                    let t_batch = self.timing_enabled.then(std::time::Instant::now);
                    let pre_sub = sink.sync_back_ns();
                    while let Some(op) = work.ops.pop_front() {
                        if let MaxwellOpKind::Semaphore(SemaphoreAction::Acquire {
                            addr,
                            payload,
                            op: compare,
                        }) = &op.kind
                        {
                            pending_cbuf.flush(sink)?;
                            stats.semaphore_acquires = stats.semaphore_acquires.saturating_add(1);
                            self.last_op_tag = "puller_semaphore_acquire";
                            let consumed = sink.back_consumed_seq();
                            if let Some(word) =
                                self.unmet_acquire(sink, *addr, *payload, *compare, stats)?
                            {
                                if let Some(tb) = t_batch {
                                    let post_sub = sink.sync_back_ns();
                                    let batch_ns =
                                        u64::try_from(tb.elapsed().as_nanos()).unwrap_or(u64::MAX);
                                    stats.m3d_front_ns = stats.m3d_front_ns.saturating_add(
                                        batch_ns.saturating_sub(post_sub.saturating_sub(pre_sub)),
                                    );
                                }
                                work.ops.push_front(op);
                                self.park(work, (word, consumed), sink.current_seq(), stats);
                                return Ok(completed);
                            }
                            work.is_retry = false;
                            continue;
                        }
                        let native_ampere = puller.is_native_ampere_mode();
                        if native_ampere {
                            self.native_ampere_seen = true;
                        }
                        self.emit_op(
                            op,
                            native_ampere || self.native_ampere_seen,
                            &mut ops_3d,
                            &mut pending_cbuf,
                            sink,
                            stats,
                        )?;
                    }
                    if let Some(tb) = t_batch {
                        let post_sub = sink.sync_back_ns();
                        let batch_ns = u64::try_from(tb.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        stats.m3d_front_ns = stats.m3d_front_ns.saturating_add(
                            batch_ns.saturating_sub(post_sub.saturating_sub(pre_sub)),
                        );
                    }
                }
                match work.queue.pop_front() {
                    None => {
                        pending_cbuf.flush(sink)?;
                        work.ops.clear();
                        work.queue.clear();
                        self.work_ops_scratch = work.ops;
                        self.work_queue_scratch = work.queue;
                        return Ok(completed);
                    }
                    Some(QueuedWork::SubmitEnd) => {
                        pending_cbuf.flush(sink)?;
                        puller.finish_submit()?;
                        completed = completed.saturating_add(1);
                    }
                    Some(QueuedWork::Entry(work_seq, raw_entry)) => {
                        let t_fe = self.timing_enabled.then(std::time::Instant::now);
                        words_scratch.clear();
                        self.fetch_entry_words(
                            &mut puller,
                            raw_entry,
                            &mut pending_cbuf,
                            sink,
                            stats,
                            &mut words_scratch,
                        )?;
                        if let Some(tfe) = t_fe {
                            stats.fetch_ns = stats.fetch_ns.saturating_add(
                                u64::try_from(tfe.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                        if !words_scratch.is_empty() {
                            let t_batch = self.timing_enabled.then(std::time::Instant::now);
                            let pre_sub = sink.sync_back_ns();
                            decoded.clear();
                            let channel = self.channel;
                            let mut unmet = (0, 0);
                            let timed = self.timing_enabled;
                            let mut f3d_single_ns = 0_u64;
                            let mut f3d_macro_ns = 0_u64;
                            let mut f3d_cbuf_ns = 0_u64;
                            let mut f3d_reg_ns = 0_u64;
                            let mut f3d_drain_ns = 0_u64;
                            let mut f_comp_ns = 0_u64;
                            let mut f_oth_ns = 0_u64;
                            let mut f_single_ops = 0_u64;
                            let mut f_burst_ops = 0_u64;
                            let mut f_comp_ops = 0_u64;
                            let mut f_oth_ops = 0_u64;
                            let mut f_gen_burst_ns = 0_u64;
                            let mut f_gen_burst_ops = 0_u64;
                            let stream_res = puller.stream_words(
                                channel,
                                work_seq,
                                &words_scratch,
                                &mut decoded,
                                &mut single_op,
                                |event| -> Result<StreamControl, GpuExecError> {
                                    match event {
                                        PullerStreamEvent::Engine3dSingle {
                                            pos,
                                            channel,
                                            class,
                                            method,
                                            argument,
                                            is_last_call,
                                        } => {
                                            let t0 = timed.then(std::time::Instant::now);
                                            if timed {
                                                f_single_ops = f_single_ops.saturating_add(1);
                                            }
                                            if class == MaxwellEngineClass::Ampere3d {
                                                self.native_ampere_seen = true;
                                            }
                                            if let Some(plain_res) = self
                                                .maxwell_3d
                                                .try_write_plain_single(class, method, argument)
                                            {
                                                self.last_op_tag = "engine_3d_method";
                                                plain_res.map_err(GpuExecError::from)?;
                                                if let Some(t) = t0 {
                                                    f3d_single_ns = f3d_single_ns.saturating_add(
                                                        u64::try_from(t.elapsed().as_nanos())
                                                            .unwrap_or(u64::MAX),
                                                    );
                                                }
                                                return Ok(StreamControl::Continue);
                                            }
                                            self.last_op_tag = "engine_3d_method";
                                            ops_3d.clear();
                                            let call_res = {
                                                let mut lazy_bus =
                                                    LazyFlushMacroBus::new(sink, &mut pending_cbuf);
                                                let r = self.maxwell_3d.call_single_3d_fast(
                                                    pos,
                                                    channel,
                                                    class,
                                                    method,
                                                    argument,
                                                    is_last_call,
                                                    Some(&mut lazy_bus),
                                                    &mut ops_3d,
                                                );
                                                stats.macro_reads = stats
                                                    .macro_reads
                                                    .saturating_add(lazy_bus.macro_reads);
                                                if let Some(err) = lazy_bus.flush_err {
                                                    Err(err)
                                                } else {
                                                    r.map_err(GpuExecError::from)
                                                }
                                            };
                                            call_res?;
                                            if let Some(t) = t0 {
                                                f3d_single_ns = f3d_single_ns.saturating_add(
                                                    u64::try_from(t.elapsed().as_nanos())
                                                        .unwrap_or(u64::MAX),
                                                );
                                            }
                                            if !ops_3d.is_empty() {
                                                let td = timed.then(std::time::Instant::now);
                                                let gob_swap = self.native_ampere_seen
                                                    || self.maxwell_3d.is_ampere_mode();
                                                self.drain_3d_ops(
                                                    &mut ops_3d,
                                                    &mut pending_cbuf,
                                                    gob_swap,
                                                    sink,
                                                    stats,
                                                )?;
                                                if let Some(t) = td {
                                                    f3d_drain_ns = f3d_drain_ns.saturating_add(
                                                        u64::try_from(t.elapsed().as_nanos())
                                                            .unwrap_or(u64::MAX),
                                                    );
                                                }
                                            }
                                            Ok(StreamControl::Continue)
                                        }
                                        PullerStreamEvent::Engine3dBurst {
                                            first_pos,
                                            channel,
                                            class,
                                            mode,
                                            method,
                                            incremented_once,
                                            ends_packet,
                                            words,
                                        } => {
                                            let t0 = timed.then(std::time::Instant::now);
                                            if timed {
                                                f_burst_ops = f_burst_ops.saturating_add(1);
                                            }
                                            if class == MaxwellEngineClass::Ampere3d {
                                                self.native_ampere_seen = true;
                                            }
                                            // Dispatch directly by method category so MME macro
                                            // bursts and plain register bursts skip unrelated
                                            // fast-path predicates.
                                            if method >= crate::maxwell3d_reg::MACRO_REGISTERS_START
                                            {
                                                self.last_op_tag = "engine_3d_method";
                                                ops_3d.clear();
                                                let last_ord = first_pos.op_ordinal.saturating_add(
                                                    u32::try_from(words.len().saturating_sub(1))
                                                        .unwrap_or(u32::MAX),
                                                );
                                                let last_pos =
                                                    WritePos::new(first_pos.work_seq, last_ord);
                                                let handled = {
                                                    let mut lazy_bus = LazyFlushMacroBus::new(
                                                        sink,
                                                        &mut pending_cbuf,
                                                    );
                                                    let r = self.maxwell_3d.call_macro_burst_fast(
                                                        last_pos,
                                                        channel,
                                                        class,
                                                        mode,
                                                        method,
                                                        incremented_once,
                                                        ends_packet,
                                                        words,
                                                        Some(&mut lazy_bus),
                                                        &mut ops_3d,
                                                    );
                                                    stats.macro_reads = stats
                                                        .macro_reads
                                                        .saturating_add(lazy_bus.macro_reads);
                                                    if let Some(err) = lazy_bus.flush_err {
                                                        Err(err)
                                                    } else {
                                                        r.map_err(GpuExecError::from)
                                                    }
                                                }?;
                                                if handled {
                                                    if let Some(t) = t0 {
                                                        f3d_macro_ns = f3d_macro_ns.saturating_add(
                                                            u64::try_from(t.elapsed().as_nanos())
                                                                .unwrap_or(u64::MAX),
                                                        );
                                                    }
                                                    if !ops_3d.is_empty() {
                                                        let td =
                                                            timed.then(std::time::Instant::now);
                                                        let gob_swap = self.native_ampere_seen
                                                            || self.maxwell_3d.is_ampere_mode();
                                                        self.drain_3d_ops(
                                                            &mut ops_3d,
                                                            &mut pending_cbuf,
                                                            gob_swap,
                                                            sink,
                                                            stats,
                                                        )?;
                                                        if let Some(t) = td {
                                                            f3d_drain_ns =
                                                                f3d_drain_ns.saturating_add(
                                                                    u64::try_from(
                                                                        t.elapsed().as_nanos(),
                                                                    )
                                                                    .unwrap_or(u64::MAX),
                                                                );
                                                        }
                                                    }
                                                    return Ok(StreamControl::Continue);
                                                }
                                            } else if (crate::maxwell3d_reg::CONST_BUFFER_SIZE
                                                ..=crate::maxwell3d_reg::CONST_BUFFER_DATA_LAST)
                                                .contains(&method)
                                                && (method
                                                    >= crate::maxwell3d_reg::CONST_BUFFER_DATA_FIRST
                                                    || (mode == SubmissionMode::IncreasingOnce
                                                        && !incremented_once
                                                        && method
                                                            == crate::maxwell3d_reg::CONST_BUFFER_OFFSET
                                                        && words.len() >= 2)
                                                    || (matches!(
                                                        mode,
                                                        SubmissionMode::Increasing
                                                            | SubmissionMode::IncreasingOld
                                                    ) && usize::from(method)
                                                        .saturating_add(words.len())
                                                        > usize::from(
                                                            crate::maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
                                                        )))
                                            {
                                                if let Some((write_va, data_start)) =
                                                    self.maxwell_3d.try_apply_const_buffer_burst(
                                                        class,
                                                        mode,
                                                        method,
                                                        incremented_once,
                                                        words,
                                                    )
                                                    && let Some(data_words) = words.get(data_start..)
                                                {
                                                    self.last_op_tag = "3d_cbuf_update";
                                                    pending_cbuf.push_words(
                                                        write_va, data_words, sink,
                                                    )?;
                                                    stats.cbuf_updates =
                                                        stats.cbuf_updates.saturating_add(
                                                            u64::try_from(data_words.len())
                                                                .unwrap_or(0),
                                                        );
                                                    if let Some(t) = t0 {
                                                        f3d_cbuf_ns = f3d_cbuf_ns.saturating_add(
                                                            u64::try_from(t.elapsed().as_nanos())
                                                                .unwrap_or(u64::MAX),
                                                        );
                                                    }
                                                    return Ok(StreamControl::Continue);
                                                }
                                            } else if method
                                                == crate::maxwell3d_reg::SET_ROOT_TABLE_DATA
                                                || (method
                                                    == crate::maxwell3d_reg::SET_ROOT_TABLE_SELECTOR
                                                    && mode == SubmissionMode::IncreasingOnce
                                                    && !incremented_once
                                                    && words.len() >= 2)
                                            {
                                                if self.maxwell_3d.try_apply_root_table_burst(
                                                    class,
                                                    mode,
                                                    method,
                                                    incremented_once,
                                                    words,
                                                ) {
                                                    self.last_op_tag = "engine_3d_method";
                                                    if let Some(t) = t0 {
                                                        f3d_reg_ns = f3d_reg_ns.saturating_add(
                                                            u64::try_from(t.elapsed().as_nanos())
                                                                .unwrap_or(u64::MAX),
                                                        );
                                                    }
                                                    return Ok(StreamControl::Continue);
                                                }
                                            } else if self.maxwell_3d.try_apply_plain_reg_burst(
                                                class,
                                                mode,
                                                method,
                                                incremented_once,
                                                words,
                                            ) {
                                                self.last_op_tag = "engine_3d_method";
                                                if let Some(t) = t0 {
                                                    f3d_reg_ns = f3d_reg_ns.saturating_add(
                                                        u64::try_from(t.elapsed().as_nanos())
                                                            .unwrap_or(u64::MAX),
                                                    );
                                                }
                                                return Ok(StreamControl::Continue);
                                            }
                                            // General 3D burst loop (plain words bypass `LazyFlushMacroBus`
                                            // and `ops_3d` completely).
                                            self.last_op_tag = "engine_3d_method";
                                            let mut cur_method = method;
                                            let mut inc_once = incremented_once;
                                            let last_idx = words.len().saturating_sub(1);
                                            for (i, &w) in words.iter().enumerate() {
                                                if let Some(plain_res) = self
                                                    .maxwell_3d
                                                    .try_write_plain_single(class, cur_method, w)
                                                {
                                                    plain_res.map_err(GpuExecError::from)?;
                                                } else {
                                                    let pos = WritePos::new(
                                                        first_pos.work_seq,
                                                        first_pos.op_ordinal.saturating_add(
                                                            u32::try_from(i).unwrap_or(u32::MAX),
                                                        ),
                                                    );
                                                    let is_last = ends_packet && i == last_idx;
                                                    ops_3d.clear();
                                                    {
                                                        let mut lazy_bus = LazyFlushMacroBus::new(
                                                            sink,
                                                            &mut pending_cbuf,
                                                        );
                                                        let r = self.maxwell_3d.call_single_3d_fast(
                                                            pos,
                                                            channel,
                                                            class,
                                                            cur_method,
                                                            w,
                                                            is_last,
                                                            Some(&mut lazy_bus),
                                                            &mut ops_3d,
                                                        );
                                                        stats.macro_reads = stats
                                                            .macro_reads
                                                            .saturating_add(lazy_bus.macro_reads);
                                                        if let Some(err) = lazy_bus.flush_err {
                                                            return Err(err);
                                                        }
                                                        r?;
                                                    }
                                                    if !ops_3d.is_empty() {
                                                        let gob_swap = self.native_ampere_seen
                                                            || self.maxwell_3d.is_ampere_mode();
                                                        self.drain_3d_ops(
                                                            &mut ops_3d,
                                                            &mut pending_cbuf,
                                                            gob_swap,
                                                            sink,
                                                            stats,
                                                        )?;
                                                    }
                                                }
                                                match mode {
                                                    SubmissionMode::Increasing
                                                    | SubmissionMode::IncreasingOld => {
                                                        cur_method = cur_method.wrapping_add(1);
                                                    }
                                                    SubmissionMode::IncreasingOnce => {
                                                        if !inc_once {
                                                            cur_method = cur_method.wrapping_add(1);
                                                            inc_once = true;
                                                        }
                                                    }
                                                    SubmissionMode::NonIncreasing
                                                    | SubmissionMode::NonIncreasingOld
                                                    | SubmissionMode::Inline => {}
                                                }
                                            }
                                            if let Some(t) = t0 {
                                                let ns = u64::try_from(t.elapsed().as_nanos())
                                                    .unwrap_or(u64::MAX);
                                                f3d_reg_ns = f3d_reg_ns.saturating_add(ns);
                                                f_gen_burst_ns = f_gen_burst_ns.saturating_add(ns);
                                                f_gen_burst_ops = f_gen_burst_ops.saturating_add(1);
                                            }
                                            Ok(StreamControl::Continue)
                                        }
                                        PullerStreamEvent::ComputeSingle {
                                            subchannel,
                                            class,
                                            method,
                                            argument,
                                            is_last_call,
                                            native_ampere_mode,
                                        } => {
                                            let t0 = timed.then(std::time::Instant::now);
                                            if native_ampere_mode {
                                                self.native_ampere_seen = true;
                                            }
                                            pending_cbuf.flush(sink)?;
                                            let gob_swap =
                                                native_ampere_mode || self.native_ampere_seen;
                                            self.emit_compute_dispatch(
                                                EngineMethodDispatch {
                                                    subchannel,
                                                    class,
                                                    method,
                                                    argument,
                                                    is_last_call,
                                                },
                                                gob_swap,
                                                sink,
                                            )?;
                                            if let Some(t) = t0 {
                                                f_comp_ops = f_comp_ops.saturating_add(1);
                                                f_comp_ns = f_comp_ns.saturating_add(
                                                    u64::try_from(t.elapsed().as_nanos())
                                                        .unwrap_or(u64::MAX),
                                                );
                                            }
                                            Ok(StreamControl::Continue)
                                        }
                                        PullerStreamEvent::ComputeBurst {
                                            subchannel,
                                            class,
                                            mode,
                                            method,
                                            incremented_once,
                                            ends_packet,
                                            native_ampere_mode,
                                            words,
                                        } => {
                                            let t0 = timed.then(std::time::Instant::now);
                                            if native_ampere_mode {
                                                self.native_ampere_seen = true;
                                            }
                                            pending_cbuf.flush(sink)?;
                                            let gob_swap =
                                                native_ampere_mode || self.native_ampere_seen;
                                            self.emit_compute_burst(
                                                subchannel,
                                                class,
                                                mode,
                                                method,
                                                incremented_once,
                                                ends_packet,
                                                words,
                                                gob_swap,
                                                sink,
                                            )?;
                                            if let Some(t) = t0 {
                                                f_comp_ops = f_comp_ops.saturating_add(
                                                    u64::try_from(words.len()).unwrap_or(0),
                                                );
                                                f_comp_ns = f_comp_ns.saturating_add(
                                                    u64::try_from(t.elapsed().as_nanos())
                                                        .unwrap_or(u64::MAX),
                                                );
                                            }
                                            Ok(StreamControl::Continue)
                                        }
                                        PullerStreamEvent::Op {
                                            op,
                                            native_ampere_mode,
                                        } => {
                                            let t0 = timed.then(std::time::Instant::now);
                                            let is_comp = matches!(
                                                op.kind,
                                                MaxwellOpKind::EngineMethod(d)
                                                    if matches!(
                                                        d.class,
                                                        MaxwellEngineClass::MaxwellCompute
                                                            | MaxwellEngineClass::AmpereCompute
                                                    )
                                            );
                                            if native_ampere_mode {
                                                self.native_ampere_seen = true;
                                            }
                                            if let MaxwellOpKind::Semaphore(
                                                SemaphoreAction::Acquire {
                                                    addr,
                                                    payload,
                                                    op: compare,
                                                },
                                            ) = &op.kind
                                            {
                                                pending_cbuf.flush(sink)?;
                                                stats.semaphore_acquires =
                                                    stats.semaphore_acquires.saturating_add(1);
                                                self.last_op_tag = "puller_semaphore_acquire";
                                                let consumed = sink.back_consumed_seq();
                                                if let Some(word) = self.unmet_acquire(
                                                    sink, *addr, *payload, *compare, stats,
                                                )? {
                                                    unmet = (word, consumed);
                                                    return Ok(StreamControl::ParkSemaphore(op));
                                                }
                                                if let Some(t) = t0 {
                                                    f_oth_ops = f_oth_ops.saturating_add(1);
                                                    f_oth_ns = f_oth_ns.saturating_add(
                                                        u64::try_from(t.elapsed().as_nanos())
                                                            .unwrap_or(u64::MAX),
                                                    );
                                                }
                                                return Ok(StreamControl::Continue);
                                            }
                                            self.emit_op(
                                                op,
                                                native_ampere_mode || self.native_ampere_seen,
                                                &mut ops_3d,
                                                &mut pending_cbuf,
                                                sink,
                                                stats,
                                            )?;
                                            if let Some(t) = t0 {
                                                let ns = u64::try_from(t.elapsed().as_nanos())
                                                    .unwrap_or(u64::MAX);
                                                if is_comp {
                                                    f_comp_ops = f_comp_ops.saturating_add(1);
                                                    f_comp_ns = f_comp_ns.saturating_add(ns);
                                                } else {
                                                    f_oth_ops = f_oth_ops.saturating_add(1);
                                                    f_oth_ns = f_oth_ns.saturating_add(ns);
                                                }
                                            }
                                            Ok(StreamControl::Continue)
                                        }
                                    }
                                },
                            );
                            if timed {
                                super::pipeline_queue::add_front_3f_diag(0, f3d_single_ns);
                                super::pipeline_queue::add_front_3f_diag(1, f3d_macro_ns);
                                super::pipeline_queue::add_front_3f_diag(2, f3d_cbuf_ns);
                                super::pipeline_queue::add_front_3f_diag(3, f3d_reg_ns);
                                super::pipeline_queue::add_front_3f_diag(4, f3d_drain_ns);
                                super::pipeline_queue::add_front_3f_diag(5, f_comp_ns);
                                super::pipeline_queue::add_front_3f_diag(6, f_oth_ns);
                                super::pipeline_queue::add_front_3f_diag(9, f_single_ops);
                                super::pipeline_queue::add_front_3f_diag(10, f_burst_ops);
                                super::pipeline_queue::add_front_3f_diag(11, f_comp_ops);
                                super::pipeline_queue::add_front_3f_diag(12, f_oth_ops);
                                super::pipeline_queue::add_front_3f_diag(23, f_gen_burst_ns);
                                super::pipeline_queue::add_front_3f_diag(24, f_gen_burst_ops);
                            }
                            match stream_res {
                                Ok(Some(unmet_op)) => {
                                    if let Some(tb) = t_batch {
                                        let post_sub = sink.sync_back_ns();
                                        let batch_ns = u64::try_from(tb.elapsed().as_nanos())
                                            .unwrap_or(u64::MAX);
                                        stats.m3d_front_ns = stats.m3d_front_ns.saturating_add(
                                            batch_ns
                                                .saturating_sub(post_sub.saturating_sub(pre_sub)),
                                        );
                                    }
                                    work.ops.push_back(unmet_op);
                                    work.ops.extend(decoded.drain(..));
                                    self.park(work, unmet, sink.current_seq(), stats);
                                    return Ok(completed);
                                }
                                Ok(None) => {}
                                Err(StreamWordsError::Front(err)) => {
                                    return Err(GpuExecError::from(err));
                                }
                                Err(StreamWordsError::Callback(err)) => {
                                    return Err(err);
                                }
                            }
                            if let Some(tb) = t_batch {
                                let post_sub = sink.sync_back_ns();
                                let batch_ns =
                                    u64::try_from(tb.elapsed().as_nanos()).unwrap_or(u64::MAX);
                                stats.m3d_front_ns = stats.m3d_front_ns.saturating_add(
                                    batch_ns.saturating_sub(post_sub.saturating_sub(pre_sub)),
                                );
                            }
                        }
                    }
                }
            }
        })();
        stats.undrawn.merge_from(self.maxwell_3d.take_undrawn());
        self.puller = puller;
        ops_3d.clear();
        self.ops_3d_scratch = ops_3d;
        decoded.clear();
        self.decoded_scratch = decoded;
        single_op.clear();
        self.single_op_scratch = single_op;
        words_scratch.clear();
        self.words_scratch = words_scratch;
        pending_cbuf.clear();
        self.pending_cbuf_scratch = pending_cbuf;
        res
    }

    fn drain_3d_ops<S: BackOpSink>(
        &mut self,
        ops_3d: &mut Vec<Front3dOp>,
        pending_cbuf: &mut PendingCbufWrite,
        turing_gob_swap: bool,
        sink: &mut S,
        stats: &mut SubmitStats,
    ) -> Result<(), GpuExecError> {
        for op_3d in ops_3d.drain(..) {
            if let Front3dOp::ConstBufferUpdate {
                base_addr,
                size,
                offset,
                word,
            } = op_3d
            {
                self.last_op_tag = "3d_cbuf_update";
                pending_cbuf.push(base_addr, size, offset, word, sink)?;
                stats.cbuf_updates = stats.cbuf_updates.saturating_add(1);
                continue;
            }
            let skip_cbuf_flush = match &op_3d {
                Front3dOp::ZPassCounter { .. } | Front3dOp::Barrier { .. } => true,
                Front3dOp::SemaphoreReport {
                    operation: 0 | 2,
                    addr,
                    ..
                } if addr.get() == 0 => true,
                Front3dOp::RenderCondition { addr, .. } => {
                    !pending_cbuf.may_overlap(addr.get(), 24)
                }
                _ => false,
            };
            if !skip_cbuf_flush && !pending_cbuf.is_empty() {
                pending_cbuf.flush(sink)?;
            }
            match op_3d {
                Front3dOp::ConstBufferUpdate { .. } => {}
                Front3dOp::InlineUpload(upload) => {
                    self.last_op_tag = "3d_inline_upload";
                    let _ = sink.push_op(BackOp::I2mUpload {
                        upload,
                        turing_gob_swap,
                    })?;
                }
                Front3dOp::Syncpoint { id } => {
                    self.last_op_tag = "3d_syncpoint";
                    let _ = sink.push_op(BackOp::SyncpointIncrement { id: u32::from(id) })?;
                }
                Front3dOp::ZPassCounter { channel, op } => {
                    self.last_op_tag = "3d_zpass_counter";
                    let _ = sink.push_op(BackOp::ZPassCounter { channel, op })?;
                }
                Front3dOp::SemaphoreReport {
                    channel,
                    report,
                    addr,
                    payload,
                    byte_len,
                    operation,
                } => {
                    self.last_op_tag = "3d_semaphore_report";
                    match operation {
                        // Tegra/Ampere 3D null-address semaphore reports act as pipeline flush
                        // barriers without writing guest memory (`Vibeden` `query_cache.h:481`).
                        0 | 2 if addr.get() == 0 => {}
                        0 | 2 => {
                            let op = match report {
                                Maxwell3dReport::Payload => BackOp::SemaphoreReportRelease {
                                    addr,
                                    payload,
                                    byte_len,
                                },
                                Maxwell3dReport::Counter(counter) => BackOp::CounterReport {
                                    channel,
                                    counter,
                                    addr,
                                    byte_len,
                                },
                            };
                            let _ = sink.push_op(op)?;
                        }
                        1 => {
                            let _ =
                                sink.push_op(BackOp::SemaphoreReportAcquire { addr, payload })?;
                        }
                        _ => {
                            return Err(GpuExecError::UnsupportedOp {
                                op: "maxwell3d_semaphore_non_release",
                            });
                        }
                    }
                }
                Front3dOp::Barrier { method } => {
                    self.last_op_tag = "3d_barrier";
                    let _ = sink.push_op(BackOp::Barrier3d { method })?;
                }
                Front3dOp::RenderCondition { addr, test } => {
                    self.last_op_tag = "3d_render_condition";
                    let _ = sink.push_op(BackOp::RenderCondition { addr, test })?;
                }
                Front3dOp::ClearSurface {
                    clear: snap,
                    conditional,
                } => {
                    self.last_op_tag = "3d_clear";
                    // A depth/stencil clear without a bound depth buffer has nothing to write.
                    let clears_color = snap.clear_r || snap.clear_g || snap.clear_b || snap.clear_a;
                    if clears_color || snap.clear_z || snap.clear_s {
                        let _ = sink.push_op(BackOp::ClearSurface {
                            clear: snap,
                            conditional,
                        })?;
                    }
                }
                Front3dOp::DrawBase(mut base) => {
                    self.last_op_tag = match base.kind {
                        BackDrawKind::Arrays { .. } => "3d_draw_arrays",
                        BackDrawKind::Indexed { .. } => "3d_draw_indexed",
                    };
                    if base.ahead.is_none() {
                        base.ahead = sink.take_recycled_constants_ahead();
                    }
                    let _ = sink.push_op(BackOp::DrawBase(base))?;
                    if !self.maxwell_3d.has_recycled_draw_base() {
                        for _ in 0..16 {
                            let Some(recycled) = sink.take_recycled_draw_base() else {
                                break;
                            };
                            self.maxwell_3d.push_precleared_draw_base(recycled);
                        }
                    }
                }
                Front3dOp::DrawDelta(mut delta) => {
                    self.last_op_tag = match delta.kind {
                        BackDrawKind::Arrays { .. } => "3d_draw_arrays",
                        BackDrawKind::Indexed { .. } => "3d_draw_indexed",
                    };
                    if delta.ahead.is_none() {
                        delta.ahead = sink.take_recycled_constants_ahead();
                    }
                    let _ = sink.push_op(BackOp::DrawDelta(delta))?;
                    if !self.maxwell_3d.has_recycled_draw_delta() {
                        for _ in 0..16 {
                            let Some(recycled) = sink.take_recycled_draw_delta() else {
                                break;
                            };
                            self.maxwell_3d.push_precleared_draw_delta(recycled);
                        }
                    }
                }
                Front3dOp::ReleaseListSlot { slot } => {
                    let _ = sink.push_op(BackOp::ReleaseListSlot { slot })?;
                }
            }
        }
        Ok(())
    }

    /// Attempts SL-5 GPU-written indirect carrying for a mid-method macro argument GPFIFO entry.
    /// Returns `Ok(true)` when the entry was carried with placeholders placed in `out_words`.
    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates puller shape, entry VA, pending cbuf flush, back sink, and placeholder output"
    )]
    fn try_carry_list_entry<S: BackOpSink>(
        &mut self,
        kind: ListEntryKind,
        macro_method: u16,
        entry_addr: GpuVAddr,
        word_count: usize,
        pending_cbuf: &mut PendingCbufWrite,
        sink: &mut S,
        out_words: &mut Vec<u32>,
    ) -> Result<bool, GpuExecError> {
        let Some(table) = self.list_slots.clone() else {
            return Ok(false);
        };
        match kind {
            ListEntryKind::ComputeCall => {
                if !self.front_compute_state_valid
                    || self.front_compute_pending_macro.is_some()
                    || !self.front_compute_macro_params.is_empty()
                {
                    return Ok(false);
                }
                let Some(slot) = table.acquire() else {
                    return Ok(false);
                };
                let snap = self.capture_compute_mme_snapshot()?;
                let offset = usize::from(
                    macro_method.wrapping_sub(maxwell_compute_reg::MACRO_REGISTERS_START),
                );
                let macro_index = offset.wrapping_shr(1) % TURING_MME_MACRO_COUNT;
                let count_u8 = u8::try_from(word_count).unwrap_or(0);
                self.list_releases_scratch.clear();
                let accepted = self.list_compute_front.prepare_call(
                    &snap,
                    macro_index,
                    slot,
                    count_u8,
                    self.front_compute_turing_mme.data_ram(),
                    &self.front_compute_regs,
                    &table,
                    &mut self.list_releases_scratch,
                );
                for rel_slot in self.list_releases_scratch.drain(..) {
                    let _ = sink.push_op(BackOp::ReleaseListSlot { slot: rel_slot })?;
                }
                if !accepted {
                    table.abort_acquire(slot);
                    return Ok(false);
                }
                pending_cbuf.flush(sink)?;
                let _ = sink.push_op(BackOp::SnapshotListWords {
                    slot: u16::try_from(slot).unwrap_or(0),
                    count: count_u8,
                    draw_words: None,
                    gpu_va: entry_addr,
                })?;
                out_words.clear();
                for k in 0..word_count {
                    out_words.push(placeholder(slot, u32::try_from(k).unwrap_or(0)));
                }
                table.carried_compute.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            }
            ListEntryKind::DrawCall => {
                if !self.maxwell_3d.can_prepare_list_draw() {
                    return Ok(false);
                }
                let Some(slot) = table.acquire() else {
                    return Ok(false);
                };
                self.list_releases_scratch.clear();
                let draw_words = self
                    .maxwell_3d
                    .prepare_list_draw(macro_method, slot, &mut self.list_releases_scratch)
                    .map_err(GpuExecError::from)?;
                for rel_slot in self.list_releases_scratch.drain(..) {
                    let _ = sink.push_op(BackOp::ReleaseListSlot { slot: rel_slot })?;
                }
                let Some(draw_words) = draw_words else {
                    table.abort_acquire(slot);
                    return Ok(false);
                };
                pending_cbuf.flush(sink)?;
                let _ = sink.push_op(BackOp::SnapshotListWords {
                    slot: u16::try_from(slot).unwrap_or(0),
                    count: 2,
                    draw_words: Some(draw_words),
                    gpu_va: entry_addr,
                })?;
                out_words.clear();
                out_words.push(placeholder(slot, 0));
                out_words.push(placeholder(slot, 1));
                table.carried_draw.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            }
            ListEntryKind::IndexedDrawCall => {
                if !self.maxwell_3d.can_prepare_list_indexed_draw(macro_method) {
                    return Ok(false);
                }
                let Some(slot) = table.acquire() else {
                    return Ok(false);
                };
                self.list_releases_scratch.clear();
                let accepted = self
                    .maxwell_3d
                    .prepare_list_indexed_draw(macro_method, slot, &mut self.list_releases_scratch)
                    .map_err(GpuExecError::from)?;
                for rel_slot in self.list_releases_scratch.drain(..) {
                    let _ = sink.push_op(BackOp::ReleaseListSlot { slot: rel_slot })?;
                }
                if !accepted {
                    table.abort_acquire(slot);
                    return Ok(false);
                }
                pending_cbuf.flush(sink)?;
                let _ = sink.push_op(BackOp::SnapshotListWords {
                    slot: u16::try_from(slot).unwrap_or(0),
                    count: 5,
                    draw_words: None,
                    gpu_va: entry_addr,
                })?;
                out_words.clear();
                for k in 0..5_u32 {
                    out_words.push(placeholder(slot, k));
                }
                table.carried_draw.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            }
        }
    }

    /// Fetches one GPFIFO entry's raw 32-bit pushbuffer words into `out_words`.
    fn fetch_entry_words<S: BackOpSink>(
        &mut self,
        puller: &mut Puller,
        raw_entry: u64,
        pending_cbuf: &mut PendingCbufWrite,
        sink: &mut S,
        stats: &mut SubmitStats,
        out_words: &mut Vec<u32>,
    ) -> Result<(), GpuExecError> {
        let entry = puller.validate_gpfifo_entry(raw_entry)?;
        stats.gpfifo_entries = stats.gpfifo_entries.saturating_add(1);
        if entry.sync {
            stats.gpfifo_sync_entries = stats.gpfifo_sync_entries.saturating_add(1);
            pending_cbuf.flush(sink)?;
            self.last_sync_seq = sink.current_seq();
        }

        let word_count_u64 = entry.word_count.get();
        let word_count =
            usize::try_from(word_count_u64).map_err(|_| GpuExecError::LimitExceeded {
                field: "max_gpfifo_entry_words",
                actual: usize::MAX,
                limit: self.limits.max_gpfifo_entry_words,
            })?;
        if word_count > self.limits.max_gpfifo_entry_words {
            return Err(GpuExecError::LimitExceeded {
                field: "max_gpfifo_entry_words",
                actual: word_count,
                limit: self.limits.max_gpfifo_entry_words,
            });
        }
        if word_count == 0 {
            return Ok(());
        }

        let byte_len = word_count
            .checked_mul(4)
            .ok_or(GpuExecError::InvalidSurface("GPFIFO byte length overflow"))?;
        if !pending_cbuf.is_empty()
            && pending_cbuf.may_overlap(
                entry.addr.get(),
                u64::try_from(byte_len).unwrap_or(u64::MAX),
            )
        {
            pending_cbuf.flush(sink)?;
        }
        if self.list_slots.is_some()
            && let Some((class, method, rem, inc_once)) = puller.pending_method_shape()
            && let Some(kind) = classify_entry(class, method, rem, inc_once, word_count)
        {
            match sink.probe_list_entry(
                entry.addr,
                u64::try_from(byte_len).unwrap_or(u64::MAX),
                self.last_sync_seq,
            ) {
                ListEntryProbe::CarryCandidate => {
                    if self.try_carry_list_entry(
                        kind,
                        method,
                        entry.addr,
                        word_count,
                        pending_cbuf,
                        sink,
                        out_words,
                    )? {
                        stats.pushbuffer_words =
                            stats.pushbuffer_words.saturating_add(word_count_u64);
                        return Ok(());
                    }
                }
                ListEntryProbe::Clean => {
                    if self.raw_bytes_scratch.len() < byte_len {
                        self.raw_bytes_scratch.resize(byte_len, 0u8);
                    }
                    let dst = self.raw_bytes_scratch.get_mut(..byte_len).unwrap_or(&mut []);
                    if sink.try_read_qmd_nonblocking(entry.addr, dst) {
                        let (word_chunks, _) = dst.as_chunks::<4>();
                        out_words.reserve(word_count);
                        out_words.extend(word_chunks.iter().map(|&c| u32::from_le_bytes(c)));
                        stats.pushbuffer_words =
                            stats.pushbuffer_words.saturating_add(word_count_u64);
                        return Ok(());
                    }
                }
                ListEntryProbe::Fallback => {}
            }
        }
        if self.raw_bytes_scratch.len() < byte_len {
            self.raw_bytes_scratch.resize(byte_len, 0u8);
        }
        let dst = self.raw_bytes_scratch.get_mut(..byte_len).unwrap_or(&mut []);
        self.last_op_tag = "gpfifo_fetch";
        sink.read_pushbuffer_entry(
            entry.addr,
            dst,
            self.last_sync_seq,
            !puller.in_method(),
        )?;

        let (word_chunks, _) = dst.as_chunks::<4>();
        out_words.reserve(word_count);
        out_words.extend(word_chunks.iter().map(|&c| u32::from_le_bytes(c)));
        stats.pushbuffer_words = stats.pushbuffer_words.saturating_add(word_count_u64);
        Ok(())
    }

    #[expect(clippy::too_many_lines, reason = "one arm per front-end operation")]
    fn emit_op<S: BackOpSink>(
        &mut self,
        op: MaxwellOp,
        native_ampere_mode: bool,
        ops_3d: &mut Vec<Front3dOp>,
        pending_cbuf: &mut PendingCbufWrite,
        sink: &mut S,
        stats: &mut SubmitStats,
    ) -> Result<(), GpuExecError> {
        let is_3d_or_noop = matches!(
            op.kind,
            MaxwellOpKind::BindSubchannel { .. }
                | MaxwellOpKind::WaitForIdle
                | MaxwellOpKind::WriteCacheFlush
                | MaxwellOpKind::DmaInterrupt { .. }
                | MaxwellOpKind::DmaFlush
        ) || matches!(
            op.kind,
            MaxwellOpKind::EngineMethod(dispatch)
                if matches!(
                    dispatch.class,
                    MaxwellEngineClass::Maxwell3d | MaxwellEngineClass::Ampere3d
                )
        );
        if !is_3d_or_noop {
            pending_cbuf.flush(sink)?;
        }
        match op.kind {
            MaxwellOpKind::BindSubchannel { .. }
            | MaxwellOpKind::WaitForIdle
            | MaxwellOpKind::WriteCacheFlush
            | MaxwellOpKind::DmaInterrupt { .. }
            | MaxwellOpKind::DmaFlush => Ok(()),

            MaxwellOpKind::Syncpoint(action) => match action {
                SyncpointAction::Increment { id, .. } => {
                    let _ = sink.push_op(BackOp::SyncpointIncrement { id })?;
                    Ok(())
                }
                SyncpointAction::Acquire { .. } => Err(GpuExecError::UnsupportedOp {
                    op: "syncpoint_acquire",
                }),
            },

            MaxwellOpKind::Semaphore(action) => match action {
                SemaphoreAction::Release {
                    addr,
                    payload,
                    byte_len,
                } => {
                    self.last_op_tag = "puller_semaphore_release";
                    let len_u8 = u8::try_from(byte_len.get()).unwrap_or(0);
                    let _ = sink.push_op(BackOp::SemaphoreRelease {
                        addr,
                        payload,
                        byte_len: len_u8,
                    })?;
                    Ok(())
                }
                SemaphoreAction::Acquire { addr, payload, op } => {
                    self.last_op_tag = "puller_semaphore_acquire";
                    stats.semaphore_acquires = stats.semaphore_acquires.saturating_add(1);
                    if sink.check_acquire(addr, payload, op, &|| {})?.met {
                        Ok(())
                    } else {
                        Err(GpuExecError::UnsupportedOp {
                            op: "semaphore_acquire_unmet",
                        })
                    }
                }
            },

            MaxwellOpKind::I2mUpload(upload) => {
                self.last_op_tag = "puller_i2m_upload";
                let _ = sink.push_op(BackOp::I2mUpload {
                    upload,
                    turing_gob_swap: native_ampere_mode,
                })?;
                Ok(())
            }

            MaxwellOpKind::DmaCopy(copy) => {
                self.last_op_tag = "dma_copy";
                let turing_gob_swap = copy.turing_gob_swap || native_ampere_mode;
                let _ = sink.push_op(BackOp::DmaCopy {
                    copy,
                    turing_gob_swap,
                })?;
                Ok(())
            }

            MaxwellOpKind::DmaClear(clear) => {
                self.last_op_tag = "dma_clear";
                let turing_gob_swap = clear.turing_gob_swap || native_ampere_mode;
                let _ = sink.push_op(BackOp::DmaClear {
                    clear,
                    turing_gob_swap,
                })?;
                Ok(())
            }

            MaxwellOpKind::DmaQueryReport(report) => {
                self.last_op_tag = "dma_query_report";
                let _ = sink.push_op(BackOp::DmaQueryReport(report))?;
                Ok(())
            }

            MaxwellOpKind::EngineMethod(dispatch) => match dispatch.class {
                MaxwellEngineClass::Fermi2d => {
                    let _ = sink.push_op(BackOp::Fermi2dMethod {
                        pos: op.pos,
                        channel: op.channel,
                        dispatch,
                        turing_gob_swap: native_ampere_mode,
                    })?;
                    Ok(())
                }
                MaxwellEngineClass::Maxwell3d | MaxwellEngineClass::Ampere3d => {
                    if dispatch.class == MaxwellEngineClass::Ampere3d {
                        self.native_ampere_seen = true;
                    }
                    self.last_op_tag = "engine_3d_method";
                    ops_3d.clear();
                    {
                        let mut lazy_bus = LazyFlushMacroBus::new(sink, pending_cbuf);
                        let r = self.maxwell_3d.call_method_with_bus_fast(
                            op.pos,
                            op.channel,
                            dispatch,
                            Some(&mut lazy_bus),
                            ops_3d,
                        );
                        stats.macro_reads = stats.macro_reads.saturating_add(lazy_bus.macro_reads);
                        if let Some(err) = lazy_bus.flush_err {
                            return Err(err);
                        }
                        r?;
                    }
                    if !ops_3d.is_empty() {
                        let gob_swap = native_ampere_mode || self.maxwell_3d.is_ampere_mode();
                        self.drain_3d_ops(ops_3d, pending_cbuf, gob_swap, sink, stats)?;
                    }
                    Ok(())
                }
                MaxwellEngineClass::MaxwellCompute | MaxwellEngineClass::AmpereCompute => {
                    self.emit_compute_dispatch(dispatch, native_ampere_mode, sink)
                }
                MaxwellEngineClass::Nv01Timer | MaxwellEngineClass::AmpereChannelGpfifo => Ok(()),
                _ => Err(GpuExecError::UnsupportedOp {
                    op: "unknown_engine_method",
                }),
            },
        }
    }

    /// Processes a contiguous compute method burst without per-word `Puller::process_word` or
    /// `MaxwellOp` overhead, fast-pathing macro parameter prefixes and plain register/upload runs.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched compute burst mirrors PullerStreamEvent::ComputeBurst fields directly"
    )]
    fn emit_compute_burst<S: BackOpSink>(
        &mut self,
        subchannel: u8,
        class: MaxwellEngineClass,
        mode: SubmissionMode,
        method: u16,
        incremented_once: bool,
        ends_packet: bool,
        words: &[u32],
        native_ampere_mode: bool,
        sink: &mut S,
    ) -> Result<(), GpuExecError> {
        if words.is_empty() {
            return Ok(());
        }
        self.last_op_tag = "compute_method";

        // Fast path A: Ampere Compute macro parameter burst (all prefix words have
        // `is_last_call == false` and go into one `ComputeMethods` batch + slice append).
        if class == MaxwellEngineClass::AmpereCompute
            && method >= maxwell_compute_reg::MACRO_REGISTERS_START
        {
            let matched_active = match (self.front_compute_pending_macro, mode) {
                (None, SubmissionMode::IncreasingOnce)
                    if !incremented_once && (method & 1) == 0 =>
                {
                    Some(method)
                }
                (None, _) if words.len() == 1 && (method & 1) == 0 => Some(method),
                (
                    Some(active),
                    SubmissionMode::NonIncreasing
                    | SubmissionMode::NonIncreasingOld
                    | SubmissionMode::IncreasingOnce,
                ) if (mode != SubmissionMode::IncreasingOnce || incremented_once)
                    && (method == active || method == active.wrapping_add(1)) =>
                {
                    Some(active)
                }
                _ => None,
            };
            if let Some(active) = matched_active
                && self
                    .front_compute_macro_params
                    .len()
                    .saturating_add(words.len())
                    <= MAX_COMPUTE_MACRO_PARAMS
            {
                let prefix_len = if ends_packet {
                    words.len().saturating_sub(1)
                } else {
                    words.len()
                };
                if prefix_len > 0
                    && let Some(prefix) = words.get(..prefix_len)
                {
                    self.front_compute_pending_macro = Some(active);
                    self.compute_in_macro = true;
                    self.front_compute_macro_params.extend_from_slice(prefix);
                    let _ = sink.push_compute_plain_burst(
                        subchannel,
                        class,
                        mode,
                        method,
                        incremented_once,
                        prefix,
                        false,
                        native_ampere_mode,
                        false,
                    )?;
                }
                if ends_packet && let Some(&last_arg) = words.get(prefix_len) {
                    let last_method = if mode == SubmissionMode::IncreasingOnce
                        && !incremented_once
                        && prefix_len > 0
                    {
                        method.wrapping_add(1)
                    } else {
                        method
                    };
                    self.emit_compute_dispatch(
                        EngineMethodDispatch {
                            subchannel,
                            class,
                            method: last_method,
                            argument: last_arg,
                            is_last_call: true,
                        },
                        native_ampere_mode,
                        sink,
                    )?;
                }
                return Ok(());
            }
        }

        // Fast path B: Ampere Compute plain non-macro bursts (I2M `LOAD_INLINE_DATA` or
        // contiguous `Increasing` register writes such as `LOAD_INLINE_QMD_DATA_FIRST..LAST`).
        if class == MaxwellEngineClass::AmpereCompute
            && method < maxwell_compute_reg::MACRO_REGISTERS_START
            && !self.compute_in_macro
            && !self.list_compute_front.busy()
            && self.pending_compute_owed_lands.is_empty()
        {
            let is_non_inc = matches!(
                mode,
                SubmissionMode::NonIncreasing | SubmissionMode::NonIncreasingOld
            ) || (mode == SubmissionMode::IncreasingOnce && incremented_once);
            if is_non_inc && method == viberden_hw_spec::maxwell::i2m_reg::LOAD_INLINE_DATA {
                if (!self.is_front_qmd_current() || !self.front_compute_state_valid)
                    && sink.data_consumed_seq() >= sink.current_seq()
                {
                    self.try_retake_front_qmd_scheduler();
                }
                let op_seq = sink.push_compute_plain_burst(
                    subchannel,
                    class,
                    mode,
                    method,
                    incremented_once,
                    words,
                    false,
                    native_ampere_mode,
                    true,
                )?;
                let mut all_ok = true;
                for &w in words {
                    if !self.apply_front_ampere_method(method, w, false, op_seq, sink) {
                        all_ok = false;
                    }
                }
                if all_ok {
                    sink.note_qmd_diag(0);
                }
                sink.finish_compute_release_tracking(op_seq, all_ok);
                return Ok(());
            }
            if matches!(mode, SubmissionMode::Increasing | SubmissionMode::IncreasingOld)
                && let Ok(step) = u16::try_from(words.len().saturating_sub(1))
                && let Some(end_method) = method.checked_add(step)
                && end_method < maxwell_compute_reg::MACRO_REGISTERS_START
                && usize::from(end_method) < self.front_compute_regs.len()
            {
                let has_mme_upload =
                    method <= ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM
                        && end_method >= ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER;
                let has_i2m = method <= viberden_hw_spec::maxwell::i2m_reg::LOAD_INLINE_DATA
                    && end_method >= viberden_hw_spec::maxwell::i2m_reg::LINE_LENGTH_IN;
                if !has_mme_upload && !has_i2m {
                    // Check whether only the final word (or none) may write memory (covers
                    // 64-word `LOAD_INLINE_QMD_DATA_FIRST..=LAST` bursts in one shot).
                    let last_writes = MaxwellComputeEngine::method_may_write_memory(
                        EngineMethodDispatch {
                            subchannel,
                            class,
                            method: end_method,
                            argument: 0,
                            is_last_call: ends_packet,
                        },
                    );
                    let plain_len = if last_writes {
                        words.len().saturating_sub(1)
                    } else {
                        words.len()
                    };
                    let plain_ok = (0..plain_len).all(|i| {
                        let m = method.wrapping_add(u16::try_from(i).unwrap_or(0));
                        !MaxwellComputeEngine::method_may_write_memory(EngineMethodDispatch {
                            subchannel,
                            class,
                            method: m,
                            argument: 0,
                            is_last_call: false,
                        })
                    });
                    if plain_ok && plain_len > 0 {
                        if (!self.is_front_qmd_current() || !self.front_compute_state_valid)
                            && sink.data_consumed_seq() >= sink.current_seq()
                        {
                            self.try_retake_front_qmd_scheduler();
                        }
                        if let Some(plain_words) = words.get(..plain_len) {
                            let _ = sink.push_compute_plain_burst(
                                subchannel,
                                class,
                                mode,
                                method,
                                incremented_once,
                                plain_words,
                                false,
                                native_ampere_mode,
                                false,
                            )?;
                            let start = usize::from(method);
                            if let Some(dst) = self
                                .front_compute_regs
                                .get_mut(start..start.saturating_add(plain_len))
                            {
                                dst.copy_from_slice(plain_words);
                            }
                        }
                        if last_writes && let Some(&last_arg) = words.get(plain_len) {
                            self.emit_compute_dispatch(
                                EngineMethodDispatch {
                                    subchannel,
                                    class,
                                    method: end_method,
                                    argument: last_arg,
                                    is_last_call: ends_packet,
                                },
                                native_ampere_mode,
                                sink,
                            )?;
                        }
                        return Ok(());
                    }
                }
            }
        }

        // General compute burst loop (still bypasses `Puller::process_word` and `MaxwellOp`).
        let mut cur_method = method;
        let mut inc_once = incremented_once;
        let last_idx = words.len().saturating_sub(1);
        for (i, &w) in words.iter().enumerate() {
            let is_last = ends_packet && i == last_idx;
            self.emit_compute_dispatch(
                EngineMethodDispatch {
                    subchannel,
                    class,
                    method: cur_method,
                    argument: w,
                    is_last_call: is_last,
                },
                native_ampere_mode,
                sink,
            )?;
            match mode {
                SubmissionMode::Increasing | SubmissionMode::IncreasingOld => {
                    cur_method = cur_method.wrapping_add(1);
                }
                SubmissionMode::IncreasingOnce => {
                    if !inc_once {
                        cur_method = cur_method.wrapping_add(1);
                        inc_once = true;
                    }
                }
                SubmissionMode::NonIncreasing
                | SubmissionMode::NonIncreasingOld
                | SubmissionMode::Inline => {}
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass Ampere/Maxwell compute front mirroring and carried-macro handling"
    )]
    fn emit_compute_dispatch<S: BackOpSink>(
        &mut self,
        dispatch: EngineMethodDispatch,
        native_ampere_mode: bool,
        sink: &mut S,
    ) -> Result<(), GpuExecError> {
        self.last_op_tag = "compute_method";
        let mut mme_snapshot = None;
        let mut front_snap = None;
        let mut front_applied_mme_upload = false;
        let mut macro_ready: Option<u16> = None;
        let mut macro_malformed = false;
        if dispatch.class == MaxwellEngineClass::AmpereCompute {
            if dispatch.method >= maxwell_compute_reg::MACRO_REGISTERS_START {
                self.compute_in_macro = !dispatch.is_last_call;
                let active_method = match self.front_compute_pending_macro {
                    None => {
                        if (dispatch.method & 1) == 0 {
                            self.front_compute_pending_macro = Some(dispatch.method);
                            Some(dispatch.method)
                        } else {
                            macro_malformed = true;
                            None
                        }
                    }
                    Some(active) => {
                        if dispatch.method == active || dispatch.method == active.wrapping_add(1) {
                            Some(active)
                        } else {
                            self.front_compute_pending_macro = None;
                            self.front_compute_macro_params.clear();
                            macro_malformed = true;
                            None
                        }
                    }
                };
                if let Some(active) = active_method {
                    if self.front_compute_macro_params.len() < MAX_COMPUTE_MACRO_PARAMS {
                        self.front_compute_macro_params.push(dispatch.argument);
                        if dispatch.is_last_call {
                            self.front_compute_pending_macro = None;
                            macro_ready = Some(active);
                        }
                    } else {
                        self.front_compute_pending_macro = None;
                        self.front_compute_macro_params.clear();
                        macro_malformed = true;
                    }
                } else if dispatch.is_last_call {
                    self.front_compute_pending_macro = None;
                    self.front_compute_macro_params.clear();
                }
                if dispatch.is_last_call {
                    let snap = self.capture_compute_mme_snapshot()?;
                    front_snap = Some(Arc::clone(&snap));
                    mme_snapshot = Some(snap);
                    if (!self.is_front_qmd_current() || !self.front_compute_state_valid)
                        && sink.data_consumed_seq() >= sink.current_seq()
                    {
                        self.try_retake_front_qmd_scheduler();
                    }
                }
            } else {
                if self.compute_in_macro {
                    self.compute_in_macro = false;
                    self.front_compute_pending_macro = None;
                    self.front_compute_macro_params.clear();
                }
                if matches!(
                    dispatch.method,
                    ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER
                        | ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM
                        | ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER
                        | ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM
                ) {
                    let mut ctx = self.turing_shared.lock().map_err(|_| {
                        GpuExecError::InvalidSurface("Turing MME64 shared context lock poisoned")
                    })?;
                    ctx.write_compute_upload_method(dispatch.method, dispatch.argument)
                        .map_err(MaxwellFrontError::from)?;
                    front_applied_mme_upload = true;
                }
                if (!self.is_front_qmd_current() || !self.front_compute_state_valid)
                    && sink.data_consumed_seq() >= sink.current_seq()
                {
                    self.try_retake_front_qmd_scheduler();
                }
            }
        }
        let mut carried_compute_emits: Option<Vec<TaggedWrite>> = None;
        let mut carried_releases: Vec<u16> = Vec::new();
        let mut dispatch = dispatch;
        if dispatch.class == MaxwellEngineClass::AmpereCompute
            && self.list_compute_front.busy()
            && !macro_malformed
            && let (Some(macro_method), Some(snap), Some(table)) =
                (macro_ready, front_snap.as_ref(), self.list_slots.clone())
        {
            let offset =
                usize::from(macro_method.wrapping_sub(maxwell_compute_reg::MACRO_REGISTERS_START));
            let macro_index = offset.wrapping_shr(1) % TURING_MME_MACRO_COUNT;
            let mut emits_buf = std::mem::take(&mut self.list_emits_scratch);
            emits_buf.clear();
            let run_res = self.list_compute_front.run_macro(
                snap,
                macro_index,
                &self.front_compute_macro_params,
                self.front_compute_turing_mme.data_ram_mut(),
                &self.front_compute_regs,
                &table,
                &mut emits_buf,
                &mut carried_releases,
            );
            match run_res {
                Ok(true) => {
                    self.front_compute_macro_params.clear();
                    carried_compute_emits = Some(emits_buf);
                }
                Ok(false) => {
                    emits_buf.clear();
                    self.list_emits_scratch = emits_buf;
                }
                Err(slots) => {
                    emits_buf.clear();
                    self.list_emits_scratch = emits_buf;
                    // The last parameter goes with the call at hand.
                    self.settle_list_dispatches(&slots, &table, 1, sink)?;
                    if let Some(&last_param) = self.front_compute_macro_params.last() {
                        dispatch.argument = last_param;
                    }
                }
            }
        }
        if let Some(mut emits_buf) = carried_compute_emits {
            let dram_stores = self.list_compute_front.last_dram_stores();
            let _ = sink.push_op(BackOp::PatchComputeListState(Box::new(
                ComputeListPatches {
                    dram: dram_stores,
                    regs: Vec::new(),
                    clear_pending_macro: true,
                    macro_params_prefix: Vec::new(),
                },
            )))?;
            let mut all_ok = true;
            let mut last_op_seq = sink.current_seq();
            for &tw in &emits_buf {
                if tw.address >= maxwell_compute_reg::MACRO_REGISTERS_START {
                    self.mark_front_qmd_stale();
                    sink.note_qmd_diag(4);
                    all_ok = false;
                    break;
                }
                if tw.address != UPLOAD_DATA
                    && !self.pending_compute_owed_lands.is_empty()
                    && self.front_compute_i2m.active_progress().is_none()
                {
                    let _ = self.flush_pending_compute_owed_lands(sink)?;
                }
                if tw.tagged
                    && tw.address == UPLOAD_DATA
                    && let Some(dst_va) = self.front_compute_i2m.next_linear_word_va()
                {
                    self.pending_compute_owed_lands.push((
                        dst_va,
                        u16::try_from(placeholder_slot(tw.value)).unwrap_or(0),
                        u8::try_from(placeholder_word(tw.value)).unwrap_or(0),
                    ));
                }
                last_op_seq = sink.push_op(BackOp::ComputeMethod {
                    dispatch: super::puller::EngineMethodDispatch {
                        method: tw.address,
                        argument: tw.value,
                        is_last_call: true,
                        ..dispatch
                    },
                    mme_snapshot: None,
                    front_applied_mme_upload: false,
                    turing_gob_swap: native_ampere_mode,
                })?;
                if !self.apply_front_ampere_method(tw.address, tw.value, true, last_op_seq, sink) {
                    all_ok = false;
                }
                if !self.pending_compute_owed_lands.is_empty()
                    && self.front_compute_i2m.active_progress().is_none()
                    && let Some(seq) = self.flush_pending_compute_owed_lands(sink)?
                {
                    last_op_seq = seq;
                }
            }
            emits_buf.clear();
            self.list_emits_scratch = emits_buf;
            if !self.pending_compute_owed_lands.is_empty()
                && self.front_compute_i2m.active_progress().is_none()
                && let Some(seq) = self.flush_pending_compute_owed_lands(sink)?
            {
                last_op_seq = seq;
            }
            for rel_slot in carried_releases.drain(..) {
                self.push_or_defer_compute_release(rel_slot, sink)?;
            }
            if all_ok {
                sink.note_qmd_diag(0);
            }
            sink.finish_compute_release_tracking(last_op_seq, all_ok);
            return Ok(());
        }
        let op_seq = sink.push_op(BackOp::ComputeMethod {
            dispatch,
            mme_snapshot,
            front_applied_mme_upload,
            turing_gob_swap: native_ampere_mode,
        })?;
        let may_write = MaxwellComputeEngine::method_may_write_memory(dispatch);
        if dispatch.class == MaxwellEngineClass::AmpereCompute {
            if dispatch.method >= maxwell_compute_reg::MACRO_REGISTERS_START {
                if may_write {
                    let noted = if !macro_malformed
                        && let (Some(macro_method), Some(snap)) = (macro_ready, front_snap.as_ref())
                    {
                        self.execute_front_ampere_macro(macro_method, snap, op_seq, sink)
                    } else {
                        self.mark_front_qmd_stale();
                        self.invalidate_front_compute_state(sink);
                        sink.note_qmd_diag(1);
                        false
                    };
                    if !self.pending_compute_owed_lands.is_empty()
                        && self.front_compute_i2m.active_progress().is_none()
                    {
                        let _ = self.flush_pending_compute_owed_lands(sink)?;
                    }
                    for rel_slot in carried_releases.drain(..) {
                        self.push_or_defer_compute_release(rel_slot, sink)?;
                    }
                    sink.finish_compute_release_tracking(op_seq, noted);
                }
            } else {
                let ok = self.apply_front_ampere_method(
                    dispatch.method,
                    dispatch.argument,
                    false,
                    op_seq,
                    sink,
                );
                if !self.pending_compute_owed_lands.is_empty()
                    && (self.front_compute_i2m.active_progress().is_none() || !ok)
                {
                    let _ = self.flush_pending_compute_owed_lands(sink)?;
                }
                if self.list_compute_front.busy()
                    && let Some(table) = self.list_slots.clone()
                {
                    self.list_releases_scratch.clear();
                    self.list_compute_front.prune_all(
                        self.front_compute_turing_mme.data_ram(),
                        &self.front_compute_regs,
                        &table,
                        &mut self.list_releases_scratch,
                    );
                    let releases = std::mem::take(&mut self.list_releases_scratch);
                    for rel_slot in releases {
                        self.push_or_defer_compute_release(rel_slot, sink)?;
                    }
                }
                if may_write {
                    if ok {
                        sink.note_qmd_diag(0);
                    }
                    sink.finish_compute_release_tracking(op_seq, ok);
                }
            }
        } else if may_write {
            sink.note_qmd_diag(4);
            sink.finish_compute_release_tracking(op_seq, false);
        }
        Ok(())
    }

    /// Only before the next operation is pushed: with it, the state of `GPUBack` may have it, too.
    fn try_retake_front_qmd_scheduler(&mut self) {
        if let Ok(mut front) = self.front_qmd.lock()
            && !front.current
            && let Some(back) = &self.back_qmd_sched
            && let Ok(guard) = back.lock()
        {
            front.sched = guard.clone();
            front.current = true;
        }
        if !self.front_compute_state_valid
            && let Some(back) = &self.back_compute_state
            && let Some(snap) = back.take_snapshot()
        {
            if self.front_compute_regs.len() == snap.native_regs.len() {
                self.front_compute_regs.copy_from_slice(&snap.native_regs);
            }
            let dram = self.front_compute_turing_mme.data_ram_mut();
            if dram.len() == snap.data_ram.len() {
                dram.copy_from_slice(&snap.data_ram);
            }
            self.front_compute_i2m = snap.upload;
            self.front_compute_state_valid = true;
        }
    }

    fn store_front_qmd_overlay(
        &mut self,
        aligned_va: u64,
        words: [u32; super::engine_compute::QMD_WORDS],
        op_seq: u64,
        data_consumed: u64,
    ) {
        if let Ok(mut front_qmd) = self.front_qmd.lock() {
            front_qmd.store_overlay(aligned_va, words, op_seq, data_consumed);
        }
    }

    /// The description of a dispatch that an upload in the queue leaves at `aligned_va`. Once
    /// `GPUBack` ran the upload, memory has it, and the guest may write another one there.
    #[cfg(test)]
    pub(super) fn queued_front_qmd(
        overlays: &[(u64, [u32; QMD_WORDS], u64)],
        aligned_va: u64,
        sink: &mut dyn BackOpSink,
    ) -> Option<[u32; QMD_WORDS]> {
        let &(_, words, seq) = overlays.iter().find(|&&(va, _, _)| va == aligned_va)?;
        (seq > sink.data_consumed_seq()
            && !sink.has_write_after_seq(GpuVAddr::new(aligned_va), QMD_BYTE_SIZE as u64, seq))
        .then_some(words)
    }

    fn patch_front_qmd_overlay_bytes(
        &mut self,
        dst_va: u64,
        bytes: &[u8],
        op_seq: u64,
        sink: &mut dyn BackOpSink,
    ) {
        use super::engine_compute::{QMD_BYTE_SIZE, QMD_WORDS};
        const GRANULE: u64 = QMD_BYTE_SIZE as u64;
        const GRANULE_MASK: u64 = !(GRANULE - 1);
        let Ok(mut front_qmd) = self.front_qmd.lock() else {
            return;
        };
        let data_consumed = sink.data_consumed_seq();
        let mut off = 0_usize;
        while off < bytes.len() {
            let cur_va = dst_va.saturating_add(u64::try_from(off).unwrap_or(0));
            let gran_va = cur_va & GRANULE_MASK;
            let in_gran = usize::try_from(cur_va.saturating_sub(gran_va)).unwrap_or(0);
            let chunk =
                (bytes.len().saturating_sub(off)).min(QMD_BYTE_SIZE.saturating_sub(in_gran));
            let Some(src_slice) = bytes.get(off..off.saturating_add(chunk)) else {
                break;
            };
            if in_gran == 0 && chunk == QMD_BYTE_SIZE {
                let mut words = [0_u32; QMD_WORDS];
                let (chunks, _) = src_slice.as_chunks::<4>();
                for (slot, &c4) in words.iter_mut().zip(chunks) {
                    *slot = u32::from_le_bytes(c4);
                }
                front_qmd.store_overlay(gran_va, words, op_seq, data_consumed);
            } else {
                let queued = FrontQmdSchedulerState::queued_overlay(
                    front_qmd.overlays.as_deref(),
                    gran_va,
                    data_consumed,
                    sink,
                );
                let base_words = queued.or_else(|| {
                    let mut raw = [0_u8; QMD_BYTE_SIZE];
                    if !sink.try_read_qmd_nonblocking(GpuVAddr::new(gran_va), &mut raw) {
                        return None;
                    }
                    let mut words = [0_u32; QMD_WORDS];
                    let (chunks, _) = raw.as_chunks::<4>();
                    for (slot, &c4) in words.iter_mut().zip(chunks) {
                        *slot = u32::from_le_bytes(c4);
                    }
                    Some(words)
                });
                if let Some(mut words) = base_words {
                    let mut raw = [0_u8; QMD_BYTE_SIZE];
                    for (dst4, word) in raw.as_chunks_mut::<4>().0.iter_mut().zip(&words) {
                        *dst4 = word.to_le_bytes();
                    }
                    if let Some(dst_patch) = raw.get_mut(in_gran..in_gran.saturating_add(chunk)) {
                        dst_patch.copy_from_slice(src_slice);
                    }
                    let (chunks, _) = raw.as_chunks::<4>();
                    for (slot, &c4) in words.iter_mut().zip(chunks) {
                        *slot = u32::from_le_bytes(c4);
                    }
                    front_qmd.store_overlay(gran_va, words, op_seq, data_consumed);
                }
            }
            off = off.saturating_add(chunk);
        }
    }

    fn execute_front_ampere_macro(
        &mut self,
        macro_method: u16,
        snap: &TuringMmeProgramSnapshot,
        op_seq: u64,
        sink: &mut dyn BackOpSink,
    ) -> bool {
        struct FrontNonBlockingReader<'a> {
            sink: &'a mut dyn BackOpSink,
        }
        impl GpuMemoryReader for FrontNonBlockingReader<'_> {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                if self.sink.try_read_qmd_nonblocking(gpu_va, dst) {
                    Ok(())
                } else {
                    Err(GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(u64::try_from(dst.len()).unwrap_or(u64::MAX)),
                    })
                }
            }
        }

        let mut params = std::mem::take(&mut self.front_compute_macro_params);
        let offset =
            usize::from(macro_method.wrapping_sub(maxwell_compute_reg::MACRO_REGISTERS_START));
        let macro_index = offset.wrapping_shr(1) % TURING_MME_MACRO_COUNT;
        let mut emitted = std::mem::take(&mut self.front_compute_macro_emitted);
        emitted.clear();
        let exec_ok = {
            let mut overlay = ComputeNativeRegOverlay::new(
                &self.front_compute_regs,
                &mut self.front_compute_overlay,
            );
            let mut reader = FrontNonBlockingReader { sink };
            self.front_compute_turing_mme
                .execute_snapshot(
                    snap,
                    macro_index,
                    &params,
                    &mut overlay,
                    Some(&mut reader),
                    &mut emitted,
                )
                .is_ok()
        };
        params.clear();
        self.front_compute_macro_params = params;
        if !exec_ok {
            emitted.clear();
            self.front_compute_macro_emitted = emitted;
            self.mark_front_qmd_stale();
            self.invalidate_front_compute_state(sink);
            sink.note_qmd_diag(1);
            return false;
        }

        let mut all_ok = true;
        for &item in &emitted {
            if item.method >= maxwell_compute_reg::MACRO_REGISTERS_START {
                self.mark_front_qmd_stale();
                self.invalidate_front_compute_state(sink);
                sink.note_qmd_diag(4);
                all_ok = false;
                break;
            }
            // Keep mirroring remaining emits into `front_compute_regs` / `front_compute_i2m`
            // even after a QMD tracking miss so subsequent carried macros never see stale state.
            if !self.apply_front_ampere_method(item.method, item.arg, true, op_seq, sink) {
                all_ok = false;
            }
        }
        emitted.clear();
        self.front_compute_macro_emitted = emitted;
        if all_ok {
            sink.note_qmd_diag(0);
        }
        all_ok
    }

    #[inline]
    fn read_front_compute_reg(&self, method: u16) -> u32 {
        self.front_compute_regs
            .get(usize::from(method))
            .copied()
            .unwrap_or(0)
    }

    fn flush_pending_compute_owed_lands(
        &mut self,
        sink: &mut dyn BackOpSink,
    ) -> Result<Option<u64>, GpuExecError> {
        if self.pending_compute_owed_lands.is_empty()
            && self.pending_compute_owed_releases.is_empty()
        {
            return Ok(None);
        }
        let mut last_seq = None;
        let mut pending: Option<(GpuVAddr, u16, u8, u8)> = None;
        for (dst_va, slot, word) in self.pending_compute_owed_lands.drain(..) {
            if let Some((cur_va, cur_slot, cur_first, cur_count)) = pending {
                let next_word = cur_first.saturating_add(cur_count);
                let next_va = cur_va
                    .get()
                    .saturating_add(u64::from(cur_count).saturating_mul(4));
                if slot == cur_slot && word == next_word && dst_va.get() == next_va && next_word < 3
                {
                    pending = Some((cur_va, cur_slot, cur_first, cur_count.saturating_add(1)));
                    continue;
                }
                last_seq = Some(sink.push_op(BackOp::LandListWords {
                    dst_va: cur_va,
                    slot: cur_slot,
                    first_word: cur_first,
                    count: cur_count,
                })?);
            }
            pending = Some((dst_va, slot, word, 1));
        }
        if let Some((cur_va, cur_slot, cur_first, cur_count)) = pending {
            last_seq = Some(sink.push_op(BackOp::LandListWords {
                dst_va: cur_va,
                slot: cur_slot,
                first_word: cur_first,
                count: cur_count,
            })?);
        }
        for slot in self.pending_compute_owed_releases.drain(..) {
            let _ = sink.push_op(BackOp::ReleaseListSlot { slot })?;
        }
        Ok(last_seq)
    }

    /// Replaces what stands in for the words of `slots`, here and in the back. The last
    /// `not_sent` parameters of the macro have not gone to the back yet.
    fn settle_list_dispatches(
        &mut self,
        slots: &[u32],
        table: &ListSlotTable,
        not_sent: usize,
        sink: &mut dyn BackOpSink,
    ) -> Result<(), GpuExecError> {
        let mut raw = vec![0_u32; slots.len().saturating_mul(SLOT_WORDS as usize)];
        if !slots.is_empty() {
            sink.read_list_slots(slots, &mut raw)?;
        }
        let mut releases = Vec::new();
        let mut patches = self.list_compute_front.apply_concretized(
            slots,
            &raw,
            self.front_compute_turing_mme.data_ram_mut(),
            &mut self.front_compute_regs,
            &mut self.front_compute_macro_params,
            table,
            &mut releases,
        );
        let sent = (self.front_compute_macro_params.len()).saturating_sub(not_sent);
        if let Some(before) = self.front_compute_macro_params.get(..sent) {
            patches.macro_params_prefix.extend_from_slice(before);
        }
        if !patches.dram.is_empty()
            || !patches.regs.is_empty()
            || !patches.macro_params_prefix.is_empty()
        {
            let _ = sink.push_op(BackOp::PatchComputeListState(Box::new(patches)))?;
        }
        for slot in releases {
            self.push_or_defer_compute_release(slot, sink)?;
        }
        Ok(())
    }

    /// Replaces everything that stands in for a value that only the back knows, so that the channel
    /// can go into a save state ([`SaveState`]).
    pub fn settle<S: BackOpSink>(&mut self, sink: &mut S) -> Result<(), GpuExecError> {
        if self.list_compute_front.busy()
            && let Some(table) = self.list_slots.clone()
        {
            let slots = self.list_compute_front.collect_concretize_slots();
            self.settle_list_dispatches(&slots, &table, 0, sink)?;
        }
        let _ = self.flush_pending_compute_owed_lands(sink)?;
        let (mut pending, mut ops) = (PendingCbufWrite::default(), Vec::new());
        let mut bus = LazyFlushMacroBus::new(sink, &mut pending);
        self.maxwell_3d.settle(&mut bus, &mut ops)?;
        for op in ops {
            if let Front3dOp::ReleaseListSlot { slot } = op {
                let _ = sink.push_op(BackOp::ReleaseListSlot { slot })?;
            }
        }
        Ok(())
    }

    /// Takes over a channel from a save state. This one was just opened. Returns the last `WorkSeq`
    /// of the commands that it still has to run: those of this session come after it.
    pub fn restore_state(
        &mut self,
        r: &mut StateReader<'_>,
    ) -> Result<Option<WorkSeq>, StateError> {
        self.restore(r)?;
        if !self.front_compute_state_valid
            && let Some(back) = &self.back_compute_state
        {
            back.request_resync();
        }
        // A channel that waited goes on when a release meets its acquire, as before.
        if let Some(on) = self.parked_acquire() {
            let _ = self.waiters.wait(self.channel, on.addr, on.payload, on.op);
        }
        let Some(parked) = &self.parked else {
            return Ok(None);
        };
        let decoded = parked.ops.back().map(|op| op.pos);
        if let Some(last) = decoded {
            self.puller.go_on_after(last);
        }
        let queued = parked.queue.iter().filter_map(|work| match work {
            QueuedWork::Entry(work_seq, _) => Some(*work_seq),
            QueuedWork::SubmitEnd => None,
        });
        Ok(queued.chain(decoded.map(|pos| pos.work_seq)).max())
    }

    fn push_or_defer_compute_release(
        &mut self,
        rel_slot: u16,
        sink: &mut dyn BackOpSink,
    ) -> Result<(), GpuExecError> {
        if self
            .pending_compute_owed_lands
            .iter()
            .any(|&(_, slot, _)| slot == rel_slot)
        {
            self.pending_compute_owed_releases.push(rel_slot);
            Ok(())
        } else {
            let _ = sink.push_op(BackOp::ReleaseListSlot { slot: rel_slot })?;
            Ok(())
        }
    }

    /// Mirrors one non-macro Ampere Compute (`0xC7C0`) method on `GPUFront` (register file, I2M
    /// overlay, inline QMD, and QMD v3.0 semaphore release tracking). Returns `true` when every
    /// memory/semaphore write of this method is accounted for in `sink`.
    fn apply_front_ampere_method(
        &mut self,
        method: u16,
        argument: u32,
        from_macro: bool,
        op_seq: u64,
        sink: &mut dyn BackOpSink,
    ) -> bool {
        if let Some(slot) = self.front_compute_regs.get_mut(usize::from(method)) {
            *slot = argument;
        }
        if (viberden_hw_spec::maxwell::i2m_reg::LINE_LENGTH_IN
            ..=viberden_hw_spec::maxwell::i2m_reg::LOAD_INLINE_DATA)
            .contains(&method)
        {
            return match self.front_compute_i2m.call_method(
                method,
                argument,
                DEFAULT_MAX_INLINE_UPLOAD_BYTES,
            ) {
                Ok(None) => true,
                Ok(Some((upload, range))) => {
                    let is_packed_linear =
                        matches!(upload.layout, I2mLayout::Linear { line_count: 1, .. })
                            || matches!(
                                upload.layout,
                                I2mLayout::Linear {
                                    pitch,
                                    line_length,
                                    ..
                                } if pitch == line_length
                            );
                    if is_packed_linear && upload.bytes.len() <= 4096 {
                        self.patch_front_qmd_overlay_bytes(
                            upload.dst_va.get(),
                            &upload.bytes,
                            op_seq,
                            sink,
                        );
                    }
                    sink.record_front_write_range(range.gpu_va(), range.len().get(), op_seq);
                    true
                }
                Err(_) => {
                    self.mark_front_qmd_stale();
                    sink.note_qmd_diag(4);
                    false
                }
            };
        }

        match method {
            ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER
            | ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM
            | ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER
            | ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM => {
                if from_macro {
                    self.mark_front_qmd_stale();
                    sink.note_qmd_diag(4);
                    false
                } else {
                    true
                }
            }
            maxwell_compute_reg::LOAD_INLINE_QMD_DATA_LAST => {
                let hi = self.read_front_compute_reg(maxwell_compute_reg::INLINE_QMD_ADDRESS_HIGH);
                let lo = self.read_front_compute_reg(maxwell_compute_reg::INLINE_QMD_ADDRESS_LOW);
                let inline_addr = u64::from(hi)
                    .wrapping_shl(32)
                    .wrapping_add(u64::from(lo))
                    .wrapping_shl(8);
                let mut words = [0_u32; QMD_WORDS];
                let first = usize::from(maxwell_compute_reg::LOAD_INLINE_QMD_DATA_FIRST);
                for (i, slot) in words.iter_mut().enumerate() {
                    *slot = self
                        .front_compute_regs
                        .get(first.wrapping_add(i))
                        .copied()
                        .unwrap_or(0);
                }
                self.store_front_qmd_overlay(inline_addr, words, op_seq, sink.data_consumed_seq());
                sink.record_front_write_range(
                    GpuVAddr::new(inline_addr),
                    QMD_BYTE_SIZE as u64,
                    op_seq,
                );
                let ctrl = self.read_front_compute_reg(maxwell_compute_reg::INLINE_QMD_CONTROL);
                let w4 = words[4];
                let immediate = (ctrl & (1_u32 << 24)) != 0 || (w4 & (1_u32 << 12)) == 0;
                if !immediate {
                    return true;
                }
                let sig_addr =
                    u64::from(u32::try_from((inline_addr >> 8) & 0xFFFF_FFFF).unwrap_or(0))
                        .wrapping_shl(8);
                self.signal_front_qmd(sig_addr, 3_u32, op_seq, sink)
            }
            maxwell_compute_reg::SEND_SIGNALING_PCAS_B => {
                if (argument & maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE) == 0 {
                    return true;
                }
                let qmd_va = u64::from(
                    self.read_front_compute_reg(maxwell_compute_reg::LAUNCH_DESC_ADDRESS),
                )
                .wrapping_shl(8);
                self.signal_front_qmd(qmd_va, argument, op_seq, sink)
            }
            maxwell_compute_reg::SEND_SIGNALING_PCAS2_B => {
                if matches!(argument & 15, 0 | 1) {
                    return true;
                }
                let qmd_va = u64::from(
                    self.read_front_compute_reg(maxwell_compute_reg::LAUNCH_DESC_ADDRESS),
                )
                .wrapping_shl(8);
                self.signal_front_qmd(qmd_va, argument, op_seq, sink)
            }
            _ => true,
        }
    }

    fn signal_front_qmd(
        &mut self,
        signal_va: u64,
        signal_arg: u32,
        op_seq: u64,
        sink: &mut dyn BackOpSink,
    ) -> bool {
        const MAX_CAPTURED_RELEASES: usize = 64;
        let Ok(mut front_qmd) = self.front_qmd.lock() else {
            sink.note_qmd_diag(3);
            return false;
        };
        if !front_qmd.current {
            sink.note_qmd_diag(3);
            return false;
        }

        let mut captured = [(0_u64, 0_u32, false); MAX_CAPTURED_RELEASES];
        let mut captured_len = 0_usize;
        let mut read_failed = false;
        let mut overflowed = false;

        let sig_res = {
            let FrontQmdSchedulerState {
                sched, overlays, ..
            } = &mut *front_qmd;
            let overlays_ref = overlays.as_deref();
            let mut ctx = (
                &mut *sink,
                &mut captured,
                &mut captured_len,
                &mut read_failed,
                &mut overflowed,
            );
            sched.signal(
                &mut ctx,
                signal_va,
                signal_arg,
                |(sink_ref, _, _, rf, _), addr, dst_words| {
                    let data_consumed = sink_ref.data_consumed_seq();
                    if let Some(words) = FrontQmdSchedulerState::queued_overlay(
                        overlays_ref,
                        addr,
                        data_consumed,
                        &mut **sink_ref,
                    ) {
                        *dst_words = words;
                        return true;
                    }
                    let mut raw = [0_u8; QMD_BYTE_SIZE];
                    if !sink_ref.try_read_qmd_nonblocking(GpuVAddr::new(addr), &mut raw) {
                        **rf = true;
                        return false;
                    }
                    let (chunks, _) = raw.as_chunks::<4>();
                    for (slot, &c4) in dst_words.iter_mut().zip(chunks) {
                        *slot = u32::from_le_bytes(c4);
                    }
                    true
                },
                |(_, cap, cap_len, _, ovf), dest_addr, payload, is_add| {
                    if let Some(slot) = cap.get_mut(**cap_len) {
                        *slot = (dest_addr, payload, is_add);
                        **cap_len = cap_len.saturating_add(1);
                        true
                    } else {
                        **ovf = true;
                        false
                    }
                },
                |_, _, _| true,
            )
        };

        if let Err(err) = sig_res {
            front_qmd.current = false;
            drop(front_qmd);
            if read_failed {
                sink.note_qmd_diag(2);
            } else {
                sink.note_qmd_diag(6);
                sink.note_qmd_sched_err(err);
            }
            return false;
        }
        if overflowed {
            front_qmd.current = false;
            drop(front_qmd);
            sink.note_qmd_diag(6);
            sink.note_qmd_sched_err("captured_releases_overflow");
            return false;
        }
        drop(front_qmd);

        for &(dest, payload, is_add) in captured.get(..captured_len).unwrap_or(&[]) {
            sink.note_dispatch_release(GpuVAddr::new(dest), payload, is_add, op_seq);
        }
        true
    }
}

/// Process-wide monotonic identifier for GPU-deferred conditional rendering predicates.
static NEXT_GPU_COND_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Current render-condition state tracked by [`MaxwellBackExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackRenderCondition {
    Known(bool),
    /// Deferred to GPU-side `VK_EXT_conditional_rendering` predicate `cond_seq`.
    GpuDeferred {
        cond_seq: u64,
        addr: GpuVAddr,
        test: super::RenderTest,
    },
}

/// Only a decided condition goes into a save state ([`MaxwellBackExecutor::decide_render_condition`]).
impl SaveState for BackRenderCondition {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        match self {
            Self::Known(paints) => paints.save(w),
            Self::GpuDeferred { .. } => Err(StateError::Unsupported(
                "a render condition that is still open".to_owned(),
            )),
        }
    }

    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        bool::load(r).map(Self::Known)
    }
}

/// Pure Layer 1 back-end executor for a single Maxwell/Ampere GPU channel (`GPUBack`).
///
/// Consumes [`BackOp`]s emitted by [`MaxwellFrontExecutor`] in exact stream order against a
/// write-capable [`GpuMemoryBus`] and Vulkan/reference sinks, owning [`Fermi2dEngine`],
/// [`MaxwellComputeEngine`], and the per-channel cached base [`Maxwell3dDrawSnapshot`].
#[derive(Debug)]
#[derive(viberden_state::SaveState)]
#[state(in_place)]
pub struct MaxwellBackExecutor {
    #[state(skip, reason = "a setting of the session")]
    limits: GpuExecLimits,
    fermi_2d: Fermi2dEngine,
    maxwell_compute: MaxwellComputeEngine,
    #[state(skip, reason = "sent again with the next draw")]
    cached_draw_snap: Option<CachedDrawSnap>,
    /// Counter the draws of this channel add to, while the guest has it on.
    zpass_counter: Option<ChannelHandle>,
    /// What the last [`BackOp::RenderCondition`] said (or GPU-deferred predicate).
    render_condition: BackRenderCondition,
    #[state(skip, reason = "belongs to the session")]
    waiters: AcquireWaiters,
    #[state(skip, reason = "only a report")]
    last_op_tag: &'static str,
    #[state(skip, reason = "a setting of the session")]
    timing_enabled: bool,
    #[state(skip, reason = "a setting of the session")]
    queued_mode: bool,
    #[state(skip, reason = "belongs to the session")]
    list_slots: Option<Arc<ListSlotTable>>,
    #[state(skip, reason = "belongs to the session")]
    back_compute_state: Option<Arc<SharedFrontComputeState>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled draw-base containers keep inner state/Vec/ahead allocations across channels"
    )]
    #[state(skip, reason = "room for work")]
    free_draw_bases: Vec<Box<BackDrawBase>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled delta containers keep allocated Vec capacities across channels"
    )]
    #[state(skip, reason = "room for work")]
    free_draw_deltas: Vec<Box<BackDrawDelta>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled inline cbuf batches keep allocated Vec capacities across draws"
    )]
    #[state(skip, reason = "room for work")]
    free_cbuf_batches: Vec<Box<InlineCbufBatch>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled ConstantsAhead boxes keep found Vec capacities intact across DrawBases"
    )]
    #[state(skip, reason = "room for work")]
    free_constants_ahead: Vec<Box<super::ConstantsAhead>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled ComputeMethodRun boxes keep writes Vec capacities warm across bursts"
    )]
    #[state(skip, reason = "room for work")]
    free_compute_runs: Vec<Box<super::ComputeMethodRun>>,
}

impl MaxwellBackExecutor {
    /// Creates a clean [`MaxwellBackExecutor`] attached to TSG-shared contexts.
    pub fn with_shared_contexts(
        limits: GpuExecLimits,
        turing_ctx: Arc<Mutex<TuringMmeSharedContext>>,
        qmd_sched: Arc<Mutex<NativeQmdScheduler>>,
        queued_mode: bool,
    ) -> Result<Self, GpuExecError> {
        limits.validate()?;
        let mut maxwell_compute = MaxwellComputeEngine::new();
        maxwell_compute.set_shared_turing_context(turing_ctx);
        maxwell_compute.set_shared_qmd_scheduler(qmd_sched);
        Ok(Self {
            limits,
            fermi_2d: Fermi2dEngine::new(),
            maxwell_compute,
            cached_draw_snap: None,
            zpass_counter: None,
            render_condition: BackRenderCondition::Known(true),
            waiters: AcquireWaiters::default(),
            last_op_tag: "init",
            timing_enabled: true,
            queued_mode,
            list_slots: None,
            back_compute_state: None,
            free_draw_bases: Vec::new(),
            free_draw_deltas: Vec::new(),
            free_cbuf_batches: Vec::new(),
            free_constants_ahead: Vec::new(),
            free_compute_runs: Vec::new(),
        })
    }

    /// Attaches the per-channel `SharedFrontComputeState` used to resync `GPUFront` after an
    /// invalidation.
    pub fn set_back_compute_state(&mut self, state: Arc<SharedFrontComputeState>) {
        self.back_compute_state = Some(state);
    }

    fn publish_compute_state_if_needed(&self) {
        if let Some(shared) = &self.back_compute_state
            && shared.needs_resync()
        {
            shared.publish(self.maxwell_compute.front_compute_snapshot());
        }
    }

    /// What the last [`BackOp::RenderCondition`] said when already resolved on CPU.
    #[must_use]
    pub const fn render_condition(&self) -> bool {
        match self.render_condition {
            BackRenderCondition::Known(paints) => paints,
            BackRenderCondition::GpuDeferred { .. } => true,
        }
    }

    /// Returns the deferred GPU conditional rendering sequence if the current render condition is
    /// pending evaluation on the GPU.
    #[must_use]
    pub const fn deferred_render_condition_seq(&self) -> Option<u64> {
        match self.render_condition {
            BackRenderCondition::Known(_) => None,
            BackRenderCondition::GpuDeferred { cond_seq, .. } => Some(cond_seq),
        }
    }

    /// Takes note of what the GPU decided about the last [`BackOp::RenderCondition`].
    pub fn decide_render_condition(&mut self, paints: bool) {
        self.render_condition = BackRenderCondition::Known(paints);
    }

    /// Resolves the last [`BackOp::RenderCondition`] to a concrete CPU boolean, settling any
    /// GPU-deferred predicate synchronously via `bus.read_reports` if needed.
    pub fn resolve_render_condition(
        &mut self,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        match self.render_condition {
            BackRenderCondition::Known(paints) => Ok(paints),
            BackRenderCondition::GpuDeferred { addr, test, .. } => {
                let mut reports = [0_u8; RENDER_REPORT_BYTES];
                if let Some(read) = reports.get_mut(..test.byte_len()) {
                    bus.read_reports(addr, read)?;
                }
                let paints = test.paints(&reports);
                self.render_condition = BackRenderCondition::Known(paints);
                Ok(paints)
            }
        }
    }

    /// Attaches the waits that the releases of this channel may meet.
    pub fn set_acquire_waiters(&mut self, waiters: AcquireWaiters) {
        self.maxwell_compute.set_acquire_waiters(waiters.clone());
        self.waiters = waiters;
    }

    /// Writes a semaphore release and meets the acquires that wait for its value.
    fn release_semaphore(
        &self,
        bus: &mut dyn GpuMemoryBus,
        addr: GpuVAddr,
        payload: u32,
        byte_len: ByteLen,
    ) -> Result<(), GpuExecError> {
        release_semaphore_on_bus(bus, addr, payload, byte_len, &self.waiters)
    }

    /// Writes a report of the 3D engine and meets the acquires that wait for its value.
    fn write_report(
        &self,
        report: &Maxwell3dReportWrite,
        sink_3d: &mut dyn Maxwell3dDrawSink,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        sink_3d.write_report(report, bus)?;
        if let Maxwell3dReportValue::Known(value) = report.value {
            self.waiters.landed(report.addr, value);
        }
        Ok(())
    }

    /// Enables or disables per-op `Instant::now()` timing collection on this back executor.
    pub fn set_timing_enabled(&mut self, enabled: bool) {
        self.timing_enabled = enabled;
    }

    /// Attaches the shared SL-5 indirect list slot table to `GPUBack` and its compute engine.
    pub fn set_list_slots(&mut self, table: Arc<ListSlotTable>) {
        self.maxwell_compute.set_list_slots(Arc::clone(&table));
        self.list_slots = Some(table);
    }

    /// Controls whether nested MME uploads inside compute macros fail explicitly (`true` for
    /// queued `GPUFront ∥ GPUBack` mode, `false` for synchronous `exact` mode).
    pub fn set_queued_mode(&mut self, queued: bool) {
        self.queued_mode = queued;
    }

    /// Returns the static site tag of the most recent back-end GPU operation attempted.
    #[must_use]
    pub const fn last_op_tag(&self) -> &'static str {
        self.last_op_tag
    }

    /// Returns a shared reference to the owned [`Fermi2dEngine`].
    #[must_use]
    pub const fn fermi_2d(&self) -> &Fermi2dEngine {
        &self.fermi_2d
    }

    /// Returns a shared reference to the owned [`MaxwellComputeEngine`].
    #[must_use]
    pub const fn maxwell_compute(&self) -> &MaxwellComputeEngine {
        &self.maxwell_compute
    }

    /// Returns a cloned handle to the shared QMD v3.0 PCAS scheduler.
    #[must_use]
    pub fn shared_qmd_scheduler(&self) -> Arc<Mutex<NativeQmdScheduler>> {
        self.maxwell_compute.shared_qmd_scheduler()
    }

    /// Pops a cleared recycled [`BackDrawBase`] allocation for return to `GPUFront`.
    pub fn take_recycled_draw_base(&mut self) -> Option<Box<BackDrawBase>> {
        self.free_draw_bases.pop()
    }

    /// Pops a cleared recycled [`BackDrawDelta`] allocation for return to `GPUFront`.
    pub fn take_recycled_draw_delta(&mut self) -> Option<Box<BackDrawDelta>> {
        self.free_draw_deltas.pop()
    }

    /// Pops an empty recycled [`InlineCbufBatch`] allocation for return to `GPUFront`.
    pub fn take_recycled_cbuf_batch(&mut self) -> Option<Box<InlineCbufBatch>> {
        self.free_cbuf_batches.pop()
    }

    /// Pops a cleared recycled [`ConstantsAhead`] allocation for return to `GPUFront`.
    pub fn take_recycled_constants_ahead(&mut self) -> Option<Box<super::ConstantsAhead>> {
        self.free_constants_ahead.pop()
    }

    /// Moves all recycled draw-state, draw-delta, inline-cbuf-batch, and constants-ahead boxes
    /// into caller-owned shared pools in bulk without per-item channel sends.
    #[expect(
        clippy::vec_box,
        reason = "recycled boxes keep inner Vec/Box capacities intact across threads"
    )]
    pub fn drain_recycled_into(
        &mut self,
        draw_bases: &mut Vec<Box<BackDrawBase>>,
        draw_deltas: &mut Vec<Box<BackDrawDelta>>,
        cbuf_batches: &mut Vec<Box<InlineCbufBatch>>,
        constants_ahead: &mut Vec<Box<super::ConstantsAhead>>,
        compute_runs: &mut Vec<Box<super::ComputeMethodRun>>,
    ) {
        if !self.free_draw_bases.is_empty() {
            draw_bases.append(&mut self.free_draw_bases);
        }
        if !self.free_draw_deltas.is_empty() {
            draw_deltas.append(&mut self.free_draw_deltas);
        }
        if !self.free_cbuf_batches.is_empty() {
            cbuf_batches.append(&mut self.free_cbuf_batches);
        }
        if !self.free_constants_ahead.is_empty() {
            constants_ahead.append(&mut self.free_constants_ahead);
        }
        if !self.free_compute_runs.is_empty() {
            compute_runs.append(&mut self.free_compute_runs);
        }
    }

    /// Resets back-end channel state while attaching fresh TSG-shared contexts.
    pub fn reset_with_contexts(
        &mut self,
        turing_ctx: Arc<Mutex<TuringMmeSharedContext>>,
        qmd_sched: Arc<Mutex<NativeQmdScheduler>>,
    ) {
        self.fermi_2d = Fermi2dEngine::new();
        self.maxwell_compute = MaxwellComputeEngine::new();
        self.maxwell_compute.set_shared_turing_context(turing_ctx);
        self.maxwell_compute.set_shared_qmd_scheduler(qmd_sched);
        self.cached_draw_snap = None;
        self.zpass_counter = None;
        self.render_condition = BackRenderCondition::Known(true);
    }

    fn recycle_draw_base_box(&mut self, mut base: Box<BackDrawBase>) {
        if self.free_draw_bases.len() < 256 {
            base.clear_for_recycle();
            self.free_draw_bases.push(base);
        }
    }

    fn recycle_draw_delta_box(&mut self, mut delta: Box<BackDrawDelta>) {
        if self.free_draw_deltas.len() < 512 {
            delta.clear_for_recycle();
            self.free_draw_deltas.push(delta);
        }
    }

    fn recycle_cbuf_batch_box(&mut self, mut batch: Box<InlineCbufBatch>) {
        if self.free_cbuf_batches.len() < 512 {
            batch.clear();
            self.free_cbuf_batches.push(batch);
        }
    }

    #[allow(dead_code)]
    fn recycle_constants_ahead_box(&mut self, mut ahead: Box<super::ConstantsAhead>) {
        if self.free_constants_ahead.len() < 512 {
            ahead.found.clear();
            ahead.needs = None;
            self.free_constants_ahead.push(ahead);
        }
    }

    fn recycle_compute_run_box(&mut self, mut run: Box<super::ComputeMethodRun>) {
        if self.free_compute_runs.len() < 256 {
            run.clear_for_recycle();
            self.free_compute_runs.push(run);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the method"
    )]
    fn execute_compute_method(
        &mut self,
        dispatch: super::puller::EngineMethodDispatch,
        mme_snapshot: Option<Arc<TuringMmeProgramSnapshot>>,
        front_applied_mme_upload: bool,
        turing_gob_swap: bool,
        defer_publish: bool,
        bus: &mut dyn GpuMemoryBus,
        sink_3d: &mut dyn Maxwell3dDrawSink,
        compute_sink: Option<&mut dyn KeplerComputeSink>,
        stats: &mut SubmitStats,
    ) -> Result<(), GpuExecError> {
        if !defer_publish {
            self.last_op_tag = "compute_method";
            bus.note_exec_op_tag("compute");
        }
        if let Some(upload) = self
            .maxwell_compute
            .call_upload_method(dispatch, DEFAULT_MAX_INLINE_UPLOAD_BYTES)?
        {
            if let Some(upload) = upload {
                let t_cp = self.timing_enabled.then(std::time::Instant::now);
                execute_i2m_upload_on_bus(
                    &upload,
                    bus,
                    self.limits.max_surface_bytes,
                    turing_gob_swap,
                )?;
                if self.timing_enabled {
                    notify_i2m_upload_phys(&upload, bus, sink_3d);
                }
                stats.i2m_uploads = stats.i2m_uploads.saturating_add(1);
                if let Some(t) = t_cp {
                    stats.mcomp_ns = stats
                        .mcomp_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
            }
            return Ok(());
        }
        if let Some(csink) = compute_sink {
            let t_cp = (self.timing_enabled && MaxwellComputeEngine::method_may_dispatch(dispatch))
                .then(std::time::Instant::now);
            let call_res = self.maxwell_compute.call_method_with_sink_and_snapshot(
                dispatch,
                mme_snapshot,
                front_applied_mme_upload,
                self.queued_mode,
                bus,
                csink,
            );
            match call_res {
                Ok(launched) => {
                    if launched {
                        stats.compute_dispatches = stats.compute_dispatches.saturating_add(1);
                        if let Some(t) = t_cp {
                            stats.mcomp_ns = stats.mcomp_ns.saturating_add(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                    }
                    if !defer_publish {
                        self.publish_compute_state_if_needed();
                    }
                    Ok(())
                }
                Err(err) => {
                    if matches!(
                        err,
                        GpuExecError::UnsupportedOp {
                            op: "queued_compute_macro_mme_upload"
                        }
                    ) {
                        stats.queued_compute_macro_mme_upload_errors = stats
                            .queued_compute_macro_mme_upload_errors
                            .saturating_add(1);
                    }
                    self.publish_compute_state_if_needed();
                    Err(err)
                }
            }
        } else {
            let res = self
                .maxwell_compute
                .call_method_with_front_upload(dispatch, front_applied_mme_upload);
            if !defer_publish {
                self.publish_compute_state_if_needed();
            }
            res
        }
    }

    /// Executes a single [`BackOp`] against statically-typed `bus` and sinks, devirtualizing and
    /// inlining the hot 3D/cbuf/render-condition paths while outlining colder ops.
    #[inline]
    pub fn execute_op_typed<B, S3, SC, S2>(
        &mut self,
        op: BackOp,
        bus: &mut B,
        sink_3d: &mut S3,
        compute_sink: Option<&mut SC>,
        sink_2d: Option<&mut S2>,
        stats: &mut SubmitStats,
    ) -> Result<(), GpuExecError>
    where
        B: GpuMemoryBus,
        S3: Maxwell3dDrawSink,
        SC: KeplerComputeSink,
        S2: Fermi2dBlitSink,
    {
        match self.execute_hot_op(op, bus, sink_3d, stats)? {
            None => Ok(()),
            Some(cold_op) => self.execute_op_cold(
                cold_op,
                bus,
                sink_3d,
                compute_sink.map(|s| s as &mut dyn KeplerComputeSink),
                sink_2d.map(|s| s as &mut dyn Fermi2dBlitSink),
                stats,
            ),
        }
    }

    /// Executes a single [`BackOp`] against `bus` and the connected engine sinks.
    pub fn execute_op(
        &mut self,
        op: BackOp,
        bus: &mut dyn GpuMemoryBus,
        sink_3d: &mut dyn Maxwell3dDrawSink,
        compute_sink: Option<&mut dyn KeplerComputeSink>,
        sink_2d: Option<&mut dyn Fermi2dBlitSink>,
        stats: &mut SubmitStats,
    ) -> Result<(), GpuExecError> {
        match self.execute_hot_op(op, bus, sink_3d, stats)? {
            None => Ok(()),
            Some(cold_op) => {
                self.execute_op_cold(cold_op, bus, sink_3d, compute_sink, sink_2d, stats)
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "hot-path BackOp dispatch kept together for monomorphization and L1i locality"
    )]
    #[inline]
    fn execute_hot_op<B: AsDynBus + ?Sized, S3: Maxwell3dDrawSink + ?Sized>(
        &mut self,
        op: BackOp,
        bus: &mut B,
        sink_3d: &mut S3,
        stats: &mut SubmitStats,
    ) -> Result<Option<BackOp>, GpuExecError> {
        match op {
            BackOp::InlineCbufBatch(batch) => {
                self.last_op_tag = "3d_cbuf_update";
                bus.note_exec_op_tag("cbuf");
                let t = self.timing_enabled.then(std::time::Instant::now);
                let res = flush_cbuf_batch_to_bus(&batch, bus, sink_3d);
                if let Some(t0) = t {
                    stats.cbuf_flush_ns = stats
                        .cbuf_flush_ns
                        .saturating_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                self.recycle_cbuf_batch_box(batch);
                res?;
                Ok(None)
            }

            BackOp::DrawBase(mut base) => {
                self.last_op_tag = match base.kind {
                    BackDrawKind::Arrays { .. } => "3d_draw_arrays",
                    BackDrawKind::Indexed { .. } => "3d_draw_indexed",
                };
                bus.note_exec_op_tag("draw");
                let t_3o = self.timing_enabled.then(std::time::Instant::now);
                let t_dapp = t_3o;
                stats.draw_bases = stats.draw_bases.saturating_add(1);
                let build_res = if let Some(cached) = &mut self.cached_draw_snap {
                    let cbufs_swapped = cached.gens.const_buffers_gen != base.gens.const_buffers_gen
                        || base.gens.const_buffers_gen == 0;
                    match base.kind {
                        BackDrawKind::Arrays {
                            first_vertex,
                            vertex_count,
                        } => update_draw_arrays_snapshot_in_place(
                            &mut cached.snap,
                            cached.gens,
                            base.gens,
                            first_vertex,
                            vertex_count,
                            &mut base.state,
                        ),
                        BackDrawKind::Indexed {
                            first_index,
                            index_count,
                            index_format_bytes,
                            index_buffer,
                        } => update_draw_indexed_snapshot_in_place(
                            &mut cached.snap,
                            cached.gens,
                            base.gens,
                            first_index,
                            index_count,
                            index_format_bytes,
                            index_buffer,
                            &mut base.state,
                        ),
                    }
                    .map(|()| {
                        if cbufs_swapped {
                            // `base.state.const_buffers` now holds `cached`'s previous table.
                            std::mem::swap(&mut cached.cbuf_exec_id, &mut base.cached_exec_id);
                            std::mem::swap(
                                &mut cached.cbuf_stage_gens,
                                &mut base.cached_cbuf_stage_gens,
                            );
                            base.cached_cbuf_gen = 0;
                        }
                        cached.program_region = base.state.program_region;
                        cached.gens = base.gens;
                    })
                } else {
                    let program_region = base.state.program_region;
                    match base.kind {
                        BackDrawKind::Arrays {
                            first_vertex,
                            vertex_count,
                        } => build_draw_arrays_snapshot_into(
                            first_vertex,
                            vertex_count,
                            &mut base.state,
                        ),
                        BackDrawKind::Indexed {
                            first_index,
                            index_count,
                            index_format_bytes,
                            index_buffer,
                        } => build_draw_indexed_snapshot_into(
                            first_index,
                            index_count,
                            index_format_bytes,
                            index_buffer,
                            &mut base.state,
                        ),
                    }
                    .map(|snap| {
                        let cbuf_exec_id = base.cached_exec_id;
                        let cbuf_stage_gens = base.cached_cbuf_stage_gens;
                        base.cached_exec_id = 0;
                        base.cached_cbuf_gen = 0;
                        base.cached_cbuf_stage_gens = [0; super::NUM_BIND_GROUP_STAGES];
                        self.cached_draw_snap = Some(CachedDrawSnap {
                            gens: base.gens,
                            cbuf_exec_id,
                            cbuf_stage_gens,
                            program_region,
                            snap: Box::new(snap),
                        });
                    })
                };
                let res = match build_res {
                    Ok(()) => {
                        // Base is already installed BEFORE calling `sink_3d.draw_with_state_epoch`
                        // so a failing draw followed by a DrawDelta still binds to the new base.
                        if let Some(t) = t_dapp {
                            stats.back_dapp_ns = stats.back_dapp_ns.saturating_add(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                        let draw_cond_seq = if !base.conditional {
                            0
                        } else {
                            match self.render_condition {
                                BackRenderCondition::Known(false) => {
                                    self.recycle_draw_base_box(base);
                                    stats.draws_culled = stats.draws_culled.saturating_add(1);
                                    return Ok(None);
                                }
                                BackRenderCondition::Known(true) => 0,
                                BackRenderCondition::GpuDeferred { cond_seq, .. } => cond_seq,
                            }
                        };
                        let done = if let Some(ref cached) = self.cached_draw_snap {
                            sink_3d.offer_constants(&mut base.ahead);
                            let state_epoch = base.state_epoch;
                            sink_3d
                                .select_zpass_counter(self.zpass_counter)
                                .and_then(|()| {
                                    sink_3d.draw_with_state_epoch_and_cond(
                                        &cached.snap,
                                        state_epoch,
                                        draw_cond_seq,
                                        bus.as_dyn_bus(),
                                    )
                                })
                        } else {
                            Ok(())
                        };
                        self.recycle_draw_base_box(base);
                        count_or_skip(done, sink_3d, &mut stats.draws_3d)
                    }
                    Err(err) => {
                        self.cached_draw_snap = None;
                        self.recycle_draw_base_box(base);
                        if let Some(t) = t_dapp {
                            stats.back_dapp_ns = stats.back_dapp_ns.saturating_add(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                        count_or_skip(Err(err), sink_3d, &mut stats.draws_3d)
                    }
                };
                if let Some(t) = t_3o {
                    stats.m3d_op_ns = stats
                        .m3d_op_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res?;
                Ok(None)
            }

            BackOp::DrawDelta(mut delta) => {
                self.last_op_tag = match delta.kind {
                    BackDrawKind::Arrays { .. } => "3d_draw_arrays",
                    BackDrawKind::Indexed { .. } => "3d_draw_indexed",
                };
                bus.note_exec_op_tag("draw");
                let t_3o = self.timing_enabled.then(std::time::Instant::now);
                let t_dapp = t_3o;
                let Some(ref mut cached) = self.cached_draw_snap else {
                    self.recycle_draw_delta_box(delta);
                    stats.draw_delta_missing_base_errors =
                        stats.draw_delta_missing_base_errors.saturating_add(1);
                    return Err(GpuExecError::InvalidSurface(
                        "maxwell3d_draw_delta_without_base",
                    ));
                };
                if cached.gens.draw_state_gen != delta.gens.draw_state_gen
                    || cached.gens.ampere_mode != delta.gens.ampere_mode
                {
                    self.recycle_draw_delta_box(delta);
                    stats.draw_delta_missing_base_errors =
                        stats.draw_delta_missing_base_errors.saturating_add(1);
                    return Err(GpuExecError::InvalidSurface(
                        "maxwell3d_draw_delta_without_base",
                    ));
                }
                let resolved_shaders = if delta.shaders_changed {
                    let vertex_a_enabled = if delta.gens.ampere_mode {
                        delta.ampere_shader_addresses[0].is_some()
                    } else {
                        delta.shader_offsets[0].is_some()
                    };
                    if vertex_a_enabled {
                        self.recycle_draw_delta_box(delta);
                        if let Some(t) = t_dapp {
                            stats.back_dapp_ns = stats.back_dapp_ns.saturating_add(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                        let res = count_or_skip(
                            Err(GpuExecError::UnsupportedOp {
                                op: "maxwell3d_vertex_a_shader_stage",
                            }),
                            sink_3d,
                            &mut stats.draws_3d,
                        );
                        if let Some(t) = t_3o {
                            stats.m3d_op_ns = stats.m3d_op_ns.saturating_add(
                                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                        res?;
                        return Ok(None);
                    }
                    if delta.gens.ampere_mode {
                        Some((
                            super::exec_3d::resolve_ampere_shader_program(
                                delta.ampere_shader_addresses[1],
                            ),
                            super::exec_3d::resolve_ampere_shader_program(
                                delta.ampere_shader_addresses[2],
                            ),
                            super::exec_3d::resolve_ampere_shader_program(
                                delta.ampere_shader_addresses[3],
                            ),
                            super::exec_3d::resolve_ampere_shader_program(
                                delta.ampere_shader_addresses[4],
                            ),
                            super::exec_3d::resolve_ampere_shader_program(
                                delta.ampere_shader_addresses[5],
                            ),
                            delta.mesh,
                        ))
                    } else {
                        let resolved = super::exec_3d::resolve_optional_stage_programs(
                            cached.program_region,
                            &delta.shader_offsets,
                        )
                        .and_then(|[tcs, tes, gs]| {
                            let vs = super::exec_3d::resolve_shader_program(
                                cached.program_region,
                                delta.shader_offsets[1],
                            )?;
                            let fs = super::exec_3d::resolve_shader_program(
                                cached.program_region,
                                delta.shader_offsets[5],
                            )?;
                            Ok((vs, tcs, tes, gs, fs, None))
                        });
                        match resolved {
                            Ok(tuple) => Some(tuple),
                            Err(err) => {
                                self.recycle_draw_delta_box(delta);
                                if let Some(t) = t_dapp {
                                    stats.back_dapp_ns = stats.back_dapp_ns.saturating_add(
                                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                    );
                                }
                                let res = count_or_skip(Err(err), sink_3d, &mut stats.draws_3d);
                                if let Some(t) = t_3o {
                                    stats.m3d_op_ns = stats.m3d_op_ns.saturating_add(
                                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                    );
                                }
                                res?;
                                return Ok(None);
                            }
                        }
                    }
                } else {
                    None
                };
                let snap = &mut cached.snap;
                if let Some((vs, tcs, tes, gs, fs, mesh)) = resolved_shaders {
                    snap.vertex_program = vs;
                    snap.tcs_program = tcs;
                    snap.tes_program = tes;
                    snap.gs_program = gs;
                    snap.fragment_program = fs;
                    snap.mesh = mesh;
                    cached.gens.shader_programs_gen = delta.gens.shader_programs_gen;
                }
                if delta.vertex_attribs_changed {
                    std::mem::swap(&mut snap.vertex_attribs, &mut delta.vertex_attribs);
                    cached.gens.vertex_layout_gen = delta.gens.vertex_layout_gen;
                }
                if delta.primitive_restart_changed {
                    snap.primitive_restart = delta.primitive_restart;
                    cached.gens.primitive_restart_gen = delta.gens.primitive_restart_gen;
                }
                snap.topology = delta.topology;
                match delta.kind {
                    BackDrawKind::Arrays {
                        first_vertex,
                        vertex_count,
                    } => {
                        snap.vertex_first = first_vertex;
                        snap.vertex_count = vertex_count;
                        snap.index_buffer = None;
                    }
                    BackDrawKind::Indexed {
                        first_index,
                        index_count,
                        index_format_bytes,
                        index_buffer,
                    } => {
                        let limit =
                            GpuVAddr::new(index_buffer.end_exclusive().get().wrapping_sub(1));
                        snap.vertex_first = 0;
                        snap.vertex_count = 0;
                        snap.index_buffer = Some(super::Maxwell3dIndexBufferSnapshot {
                            gpu_va: index_buffer.gpu_va(),
                            limit,
                            format_bytes: index_format_bytes,
                            first: first_index,
                            count: index_count,
                            range: index_buffer,
                        });
                    }
                }
                snap.base_vertex = delta.base_vertex;
                snap.base_instance = delta.base_instance;
                snap.draw_instance_offset = delta.draw_instance_offset;
                snap.instance_count = delta.instance_count;
                if delta.vertex_streams_changed {
                    std::mem::swap(&mut snap.vertex_streams, &mut delta.vertex_streams);
                    cached.gens.vertex_stream_range_gen = delta.gens.vertex_stream_range_gen;
                }
                if delta.blend_changed {
                    snap.color_mask_common = delta.color_mask_common;
                    snap.blend_states = delta.blend_states;
                    snap.blend_state = delta.blend_states[0];
                    snap.blend_color_bits = delta.blend_color_bits;
                    cached.gens.blend_state_gen = delta.gens.blend_state_gen;
                }
                if delta.cull_bias_changed {
                    snap.cull_test_enable = delta.cull_test_enable;
                    snap.front_face = delta.front_face;
                    snap.cull_face = delta.cull_face;
                    snap.polygon_offset = delta.polygon_offset;
                    cached.gens.cull_bias_gen = delta.gens.cull_bias_gen;
                }
                if delta.viewport_scissor_changed {
                    let (across, down) = snap.msaa_mode.scale_xy();
                    let across = f32::from(u8::try_from(across).unwrap_or(1));
                    let down = f32::from(u8::try_from(down).unwrap_or(1));
                    let raw_vp = super::Maxwell3dViewport {
                        x: delta.viewport_x,
                        width: delta.viewport_width,
                        y: delta.viewport_y,
                        height: delta.viewport_height,
                        depth_near_bits: delta.viewport_depth_near_bits,
                        depth_far_bits: delta.viewport_depth_far_bits,
                        clip_control: snap.viewport.clip.clip_control,
                    };
                    snap.viewport = super::Maxwell3dViewportSnapshot {
                        scale: [
                            f32::from_bits(delta.viewport_scale_bits[0]) * across,
                            f32::from_bits(delta.viewport_scale_bits[1]) * down,
                            f32::from_bits(delta.viewport_scale_bits[2]),
                        ],
                        translate: [
                            f32::from_bits(delta.viewport_translate_bits[0]) * across,
                            f32::from_bits(delta.viewport_translate_bits[1]) * down,
                            f32::from_bits(delta.viewport_translate_bits[2]),
                        ],
                        clip: raw_vp.on_sample_grid(snap.msaa_mode),
                    };
                    snap.scissor = delta.scissor.on_sample_grid(snap.msaa_mode);
                    cached.gens.viewport_scissor_gen = delta.gens.viewport_scissor_gen;
                }
                if delta.depth_stencil_changed {
                    snap.depth_state = if snap.zeta.is_some() {
                        delta.depth_state
                    } else {
                        super::Maxwell3dDepthState {
                            test_enable: false,
                            write_enable: false,
                            bounds_test_enable: false,
                            ..delta.depth_state
                        }
                    };
                    snap.stencil_enable = delta.stencil_state.enable && snap.zeta.is_some();
                    snap.stencil_state = delta.stencil_state;
                    cached.gens.depth_stencil_gen = delta.gens.depth_stencil_gen;
                }
                if !delta.const_buffer_updates.is_empty() {
                    for &(stage_u8, slot_u8, binding) in &delta.const_buffer_updates {
                        let stage_idx = usize::from(stage_u8);
                        if let Some(stage_slots) = snap.const_buffers.get_mut(stage_idx)
                            && let Some(slot_ref) = stage_slots.get_mut(usize::from(slot_u8))
                        {
                            *slot_ref = binding;
                        }
                        if let Some(g) = cached.cbuf_stage_gens.get_mut(stage_idx) {
                            *g = 0;
                        }
                    }
                    cached.gens.const_buffers_gen = delta.gens.const_buffers_gen;
                }
                if delta.gens.ampere_mode && !delta.root_table_updates.is_empty() {
                    let rt = snap
                        .native_root_tables
                        .get_or_insert_with(|| Box::new(NativeRootTables::new()));
                    for upd in &delta.root_table_updates {
                        rt.set_bank(
                            NativeRootTables::FIRST_BANK.wrapping_add(u32::from(upd.bank_idx)),
                            upd.words,
                            upd.generation,
                        );
                    }
                }
                stats.draw_deltas = stats.draw_deltas.saturating_add(1);
                if let Some(t) = t_dapp {
                    stats.back_dapp_ns = stats
                        .back_dapp_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                let draw_cond_seq = if !delta.conditional {
                    0
                } else {
                    match self.render_condition {
                        BackRenderCondition::Known(false) => {
                            self.recycle_draw_delta_box(delta);
                            stats.draws_culled = stats.draws_culled.saturating_add(1);
                            return Ok(None);
                        }
                        BackRenderCondition::Known(true) => 0,
                        BackRenderCondition::GpuDeferred { cond_seq, .. } => cond_seq,
                    }
                };
                let state_epoch = delta.state_epoch;
                sink_3d.offer_constants(&mut delta.ahead);
                let done = sink_3d
                    .select_zpass_counter(self.zpass_counter)
                    .and_then(|()| {
                        sink_3d.draw_with_state_epoch_and_cond(
                            snap,
                            state_epoch,
                            draw_cond_seq,
                            bus.as_dyn_bus(),
                        )
                    });
                self.recycle_draw_delta_box(delta);
                let res = count_or_skip(done, sink_3d, &mut stats.draws_3d);
                if let Some(t) = t_3o {
                    stats.m3d_op_ns = stats
                        .m3d_op_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res?;
                Ok(None)
            }

            BackOp::RenderCondition { addr, test } => {
                self.last_op_tag = "3d_render_condition";
                bus.note_exec_op_tag("rc");
                let t_rc = self.timing_enabled.then(std::time::Instant::now);
                let mut reports = [0_u8; RENDER_REPORT_BYTES];
                if sink_3d.supports_gpu_render_condition() {
                    let nb = match reports.get_mut(..test.byte_len()) {
                        Some(read) => bus.try_read_reports_nonblocking(addr, read)?,
                        None => NonblockingReportRead::MustBlock,
                    };
                    match nb {
                        NonblockingReportRead::Ready => {
                            self.render_condition =
                                BackRenderCondition::Known(test.paints(&reports));
                        }
                        NonblockingReportRead::PendingZPass { pa } => {
                            let cond_seq = NEXT_GPU_COND_SEQ
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                .max(1);
                            sink_3d.set_gpu_render_condition(cond_seq, addr, pa, test)?;
                            self.render_condition = BackRenderCondition::GpuDeferred {
                                cond_seq,
                                addr,
                                test,
                            };
                        }
                        NonblockingReportRead::MustBlock => {
                            if let Some(read) = reports.get_mut(..test.byte_len()) {
                                bus.read_reports(addr, read)?;
                            }
                            self.render_condition =
                                BackRenderCondition::Known(test.paints(&reports));
                        }
                    }
                } else {
                    if let Some(read) = reports.get_mut(..test.byte_len()) {
                        bus.read_reports(addr, read)?;
                    }
                    self.render_condition = BackRenderCondition::Known(test.paints(&reports));
                }
                stats.render_conditions = stats.render_conditions.saturating_add(1);
                if let Some(t) = t_rc {
                    stats.render_condition_ns = stats
                        .render_condition_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                Ok(None)
            }

            BackOp::Barrier3d { method } => {
                self.last_op_tag = "3d_barrier";
                bus.note_exec_op_tag("");
                let t_3o = self.timing_enabled.then(std::time::Instant::now);
                let res = sink_3d.barrier(method);
                if let Some(t) = t_3o {
                    let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    stats.m3d_op_ns = stats.m3d_op_ns.saturating_add(ns);
                    stats.back_sem_ns = stats.back_sem_ns.saturating_add(ns);
                }
                res?;
                Ok(None)
            }

            BackOp::ZPassCounter { channel, op } => {
                self.last_op_tag = "3d_zpass_counter";
                bus.note_exec_op_tag("");
                let t_rep = self.timing_enabled.then(std::time::Instant::now);
                let res = match op {
                    Maxwell3dZPassCounterOp::Enable(enabled) => {
                        self.zpass_counter = enabled.then_some(channel);
                        Ok(())
                    }
                    Maxwell3dZPassCounterOp::Clear => sink_3d.clear_zpass_counter(channel),
                };
                if let Some(t) = t_rep {
                    stats.back_rep_ns = stats
                        .back_rep_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res?;
                Ok(None)
            }

            BackOp::CpuMemorySync => {
                bus.note_exec_op_tag("");
                let t_sem = self.timing_enabled.then(std::time::Instant::now);
                sink_3d.on_cpu_memory_sync();
                if let Some(t) = t_sem {
                    stats.back_sem_ns = stats
                        .back_sem_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                Ok(None)
            }

            cold_op => Ok(Some(cold_op)),
        }
    }

    #[inline(never)]
    #[expect(clippy::too_many_lines, reason = "one arm per colder BackOp variant")]
    fn execute_op_cold(
        &mut self,
        op: BackOp,
        bus: &mut dyn GpuMemoryBus,
        sink_3d: &mut dyn Maxwell3dDrawSink,
        compute_sink: Option<&mut dyn KeplerComputeSink>,
        sink_2d: Option<&mut dyn Fermi2dBlitSink>,
        stats: &mut SubmitStats,
    ) -> Result<(), GpuExecError> {
        match op {
            BackOp::InlineCbufBatch(_)
            | BackOp::DrawBase(_)
            | BackOp::DrawDelta(_)
            | BackOp::RenderCondition { .. }
            | BackOp::Barrier3d { .. }
            | BackOp::ZPassCounter { .. }
            | BackOp::CpuMemorySync => Ok(()),

            BackOp::ClearSurface { clear, conditional } => {
                self.last_op_tag = "3d_clear";
                bus.note_exec_op_tag("clear");
                if conditional && !self.resolve_render_condition(bus)? {
                    stats.draws_culled = stats.draws_culled.saturating_add(1);
                    return Ok(());
                }
                let t_3o = self.timing_enabled.then(std::time::Instant::now);
                let done = sink_3d.clear(&clear, bus);
                let res = count_or_skip(done, sink_3d, &mut stats.clears_3d);
                if let Some(t) = t_3o {
                    stats.m3d_op_ns = stats
                        .m3d_op_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res
            }

            BackOp::SyncpointIncrement { id } => {
                self.last_op_tag = "3d_syncpoint";
                bus.note_exec_op_tag("");
                let t_sem = self.timing_enabled.then(std::time::Instant::now);
                bus.increment_syncpoint(id)?;
                if let Some(t) = t_sem {
                    stats.back_sem_ns = stats
                        .back_sem_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                stats.syncpoint_increments = stats.syncpoint_increments.saturating_add(1);
                Ok(())
            }

            BackOp::SemaphoreRelease {
                addr,
                payload,
                byte_len,
            } => {
                self.last_op_tag = "puller_semaphore_release";
                bus.note_exec_op_tag("sem_rel");
                let t = self.timing_enabled.then(std::time::Instant::now);
                let res =
                    self.release_semaphore(bus, addr, payload, ByteLen::new(u64::from(byte_len)));
                if let Some(t0) = t {
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    stats.dma_i2m_ns = stats.dma_i2m_ns.saturating_add(ns);
                    stats.back_sem_ns = stats.back_sem_ns.saturating_add(ns);
                }
                res?;
                stats.semaphore_releases = stats.semaphore_releases.saturating_add(1);
                Ok(())
            }

            BackOp::SemaphoreReportRelease {
                addr,
                payload,
                byte_len,
            } => {
                self.last_op_tag = "3d_semaphore_report";
                bus.note_exec_op_tag("sem_rel");
                let t_3o = self.timing_enabled.then(std::time::Instant::now);
                let report = Maxwell3dReportWrite {
                    value: Maxwell3dReportValue::Known(payload),
                    addr,
                    byte_len,
                };
                let res = self.write_report(&report, sink_3d, bus);
                if let Some(t) = t_3o {
                    let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    stats.m3d_op_ns = stats.m3d_op_ns.saturating_add(ns);
                    stats.back_rep_ns = stats.back_rep_ns.saturating_add(ns);
                }
                res?;
                stats.semaphore_releases = stats.semaphore_releases.saturating_add(1);
                Ok(())
            }

            BackOp::CounterReport {
                channel,
                counter,
                addr,
                byte_len,
            } => {
                self.last_op_tag = "3d_counter_report";
                bus.note_exec_op_tag("report");
                let t_3o = self.timing_enabled.then(std::time::Instant::now);
                let value = match counter {
                    Maxwell3dCounter::ZPassPixelCount => Maxwell3dReportValue::ZPass(channel),
                    // Nothing increments this counter. The guest still gets a report with its
                    // timestamp, so it does not wait forever for one.
                    Maxwell3dCounter::Other(kind) => {
                        stats.count_uncounted_report(kind);
                        Maxwell3dReportValue::Known(0)
                    }
                };
                let report = Maxwell3dReportWrite {
                    value,
                    addr,
                    byte_len,
                };
                let done = self.write_report(&report, sink_3d, bus);
                let res = count_or_skip(done, sink_3d, &mut stats.semaphore_releases);
                if let Some(t) = t_3o {
                    let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    stats.m3d_op_ns = stats.m3d_op_ns.saturating_add(ns);
                    stats.back_rep_ns = stats.back_rep_ns.saturating_add(ns);
                }
                res
            }

            BackOp::SemaphoreReportAcquire { addr, payload } => {
                self.last_op_tag = "3d_semaphore_report";
                bus.note_exec_op_tag("sem_acq");
                let t_3o = self.timing_enabled.then(std::time::Instant::now);
                stats.semaphore_acquires = stats.semaphore_acquires.saturating_add(1);
                let res = evaluate_semaphore_acquire(bus, addr, payload, SemaphoreAcquireOp::Equal)
                    .and_then(|met| {
                        if met {
                            sink_3d.on_cpu_memory_sync();
                            Ok(())
                        } else {
                            Err(GpuExecError::UnsupportedOp {
                                op: "maxwell3d_semaphore_acquire_unmet",
                            })
                        }
                    });
                if let Some(t) = t_3o {
                    let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    stats.m3d_op_ns = stats.m3d_op_ns.saturating_add(ns);
                    stats.back_sem_ns = stats.back_sem_ns.saturating_add(ns);
                }
                res
            }

            BackOp::I2mUpload {
                upload,
                turing_gob_swap,
            } => {
                self.last_op_tag = "puller_i2m_upload";
                bus.note_exec_op_tag("dma");
                let t = self.timing_enabled.then(std::time::Instant::now);
                let res = execute_i2m_upload_on_bus(
                    &upload,
                    bus,
                    self.limits.max_surface_bytes,
                    turing_gob_swap,
                );
                if let Some(t0) = t {
                    stats.dma_i2m_ns = stats
                        .dma_i2m_ns
                        .saturating_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res?;
                if self.timing_enabled {
                    notify_i2m_upload_phys(&upload, bus, sink_3d);
                }
                stats.i2m_uploads = stats.i2m_uploads.saturating_add(1);
                Ok(())
            }

            BackOp::DmaCopy {
                copy,
                turing_gob_swap,
            } => {
                self.last_op_tag = "dma_copy";
                bus.note_exec_op_tag("dma");
                let t = self.timing_enabled.then(std::time::Instant::now);
                let res = self.execute_dma_copy(&copy, turing_gob_swap, bus, stats);
                if let Some(t0) = t {
                    stats.dma_i2m_ns = stats
                        .dma_i2m_ns
                        .saturating_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res?;
                stats.dma_copies = stats.dma_copies.saturating_add(1);
                Ok(())
            }

            BackOp::DmaClear {
                clear,
                turing_gob_swap,
            } => {
                self.last_op_tag = "dma_clear";
                bus.note_exec_op_tag("dma");
                let t = self.timing_enabled.then(std::time::Instant::now);
                let res = self.execute_dma_clear(&clear, turing_gob_swap, bus, stats);
                if let Some(t0) = t {
                    stats.dma_i2m_ns = stats
                        .dma_i2m_ns
                        .saturating_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res?;
                stats.dma_clears = stats.dma_clears.saturating_add(1);
                Ok(())
            }

            BackOp::DmaQueryReport(report) => {
                self.last_op_tag = "dma_query_report";
                bus.note_exec_op_tag("report");
                let t = self.timing_enabled.then(std::time::Instant::now);
                let res = self.release_semaphore(bus, report.addr, report.payload, report.byte_len);
                if let Some(t0) = t {
                    stats.dma_i2m_ns = stats
                        .dma_i2m_ns
                        .saturating_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res?;
                stats.semaphore_releases = stats.semaphore_releases.saturating_add(1);
                Ok(())
            }

            BackOp::Fermi2dMethod {
                pos,
                channel,
                dispatch,
                turing_gob_swap,
            } => {
                bus.note_exec_op_tag("2d");
                if let Some(blit) = self.fermi_2d.call_method(pos, channel, dispatch)? {
                    let t_2d = self.timing_enabled.then(std::time::Instant::now);
                    if let Some(sink_2d) = sink_2d {
                        if sink_2d.can_execute_2d_blit(&blit) {
                            if let Err(err) = sink_2d.blit_2d(&blit, bus) {
                                if let Some(t) = t_2d {
                                    stats.m2d_ns = stats.m2d_ns.saturating_add(
                                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                    );
                                }
                                return if sink_2d.skip_failed(&err) {
                                    Ok(())
                                } else {
                                    Err(err)
                                };
                            }
                        } else {
                            sink_2d.prepare_cpu_fallback_2d_blit(&blit, bus)?;
                            self.execute_blit2d(&blit, turing_gob_swap, bus)?;
                            stats.blits_2d_cpu_fallback =
                                stats.blits_2d_cpu_fallback.saturating_add(1);
                        }
                    } else {
                        self.execute_blit2d(&blit, turing_gob_swap, bus)?;
                    }
                    stats.blits_2d = stats.blits_2d.saturating_add(1);
                    if let Some(t) = t_2d {
                        stats.m2d_ns = stats.m2d_ns.saturating_add(
                            u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        );
                    }
                }
                Ok(())
            }

            BackOp::ComputeMethod {
                dispatch,
                mme_snapshot,
                front_applied_mme_upload,
                turing_gob_swap,
            } => {
                bus.note_exec_op_tag("");
                self.execute_compute_method(
                    dispatch,
                    mme_snapshot,
                    front_applied_mme_upload,
                    turing_gob_swap,
                    false,
                    bus,
                    sink_3d,
                    compute_sink,
                    stats,
                )
            }

            BackOp::ComputeMethods(run) => {
                self.last_op_tag = "compute_method";
                bus.note_exec_op_tag("compute");
                let mut compute_sink = compute_sink;
                let mut run_res = Ok(());
                for dispatch in run.dispatches() {
                    if let Err(err) = self.execute_compute_method(
                        dispatch,
                        None,
                        false,
                        run.turing_gob_swap(),
                        true,
                        bus,
                        sink_3d,
                        match &mut compute_sink {
                            Some(sink) => Some(&mut **sink),
                            None => None,
                        },
                        stats,
                    ) {
                        run_res = Err(err);
                        break;
                    }
                }
                self.recycle_compute_run_box(run);
                run_res?;
                self.publish_compute_state_if_needed();
                Ok(())
            }

            BackOp::SnapshotListWords {
                slot,
                count,
                draw_words,
                gpu_va,
            } => {
                self.last_op_tag = "list_snapshot";
                bus.note_exec_op_tag("list");
                let t_list = self.timing_enabled.then(std::time::Instant::now);
                if let Some(ref table) = self.list_slots {
                    table.set_draw_words(u32::from(slot), draw_words);
                }
                let res =
                    sink_3d.snapshot_list_words(u32::from(slot), gpu_va, count, draw_words, bus);
                if let Some(t) = t_list {
                    stats.back_list_ns = stats
                        .back_list_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res
            }

            BackOp::ReleaseListSlot { slot } => {
                self.last_op_tag = "list_release";
                bus.note_exec_op_tag("");
                let t_list = self.timing_enabled.then(std::time::Instant::now);
                if let Some(ref table) = self.list_slots {
                    table.back_drop(u32::from(slot));
                }
                if let Some(t) = t_list {
                    stats.back_list_ns = stats
                        .back_list_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                Ok(())
            }

            BackOp::LandListWords {
                dst_va,
                slot,
                first_word,
                count,
            } => {
                self.last_op_tag = "list_land_words";
                bus.note_exec_op_tag("list");
                let t_list = self.timing_enabled.then(std::time::Instant::now);
                let res = sink_3d.land_list_words(dst_va, u32::from(slot), first_word, count, bus);
                if let Some(t) = t_list {
                    stats.back_list_ns = stats
                        .back_list_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                res
            }

            BackOp::PatchComputeListState(patches) => {
                self.last_op_tag = "list_patch_compute";
                bus.note_exec_op_tag("");
                let t_list = self.timing_enabled.then(std::time::Instant::now);
                self.maxwell_compute.patch_list_state(&patches);
                self.publish_compute_state_if_needed();
                if let Some(t) = t_list {
                    stats.back_list_ns = stats
                        .back_list_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
                Ok(())
            }
        }
    }
}

struct DirectBackOpSink<'a, 'b> {
    back: &'a mut MaxwellBackExecutor,
    bus: &'a mut dyn GpuMemoryBus,
    sinks: &'a mut ChannelSinks<'b>,
    stats: &'a mut SubmitStats,
    seq: u64,
    last_failed_in_back: bool,
}

impl BackOpSink for DirectBackOpSink<'_, '_> {
    fn push_op(&mut self, op: BackOp) -> Result<u64, GpuExecError> {
        self.seq = self.seq.saturating_add(1);
        let compute_sink: Option<&mut dyn KeplerComputeSink> = match self.sinks.compute_sink {
            Some(ref mut s) => Some(&mut **s),
            None => None,
        };
        let sink_2d: Option<&mut dyn Fermi2dBlitSink> = match self.sinks.sink_2d {
            Some(ref mut s) => Some(&mut **s),
            None => None,
        };
        let res = self.back.execute_op(
            op,
            self.bus,
            self.sinks.sink_3d,
            compute_sink,
            sink_2d,
            self.stats,
        );
        if res.is_err() {
            self.last_failed_in_back = true;
        }
        res.map(|()| self.seq)
    }

    #[inline]
    fn current_seq(&self) -> u64 {
        self.seq
    }

    #[inline]
    fn take_recycled_draw_base(&mut self) -> Option<Box<BackDrawBase>> {
        self.back.take_recycled_draw_base()
    }

    #[inline]
    fn take_recycled_draw_delta(&mut self) -> Option<Box<BackDrawDelta>> {
        self.back.take_recycled_draw_delta()
    }

    #[inline]
    fn take_recycled_cbuf_batch(&mut self) -> Option<Box<InlineCbufBatch>> {
        self.back.take_recycled_cbuf_batch()
    }

    #[inline]
    fn take_recycled_constants_ahead(&mut self) -> Option<Box<super::ConstantsAhead>> {
        self.back.take_recycled_constants_ahead()
    }

    #[inline]
    fn read_pushbuffer(
        &mut self,
        gpu_va: GpuVAddr,
        dst: &mut [u8],
        _wait_seq: u64,
    ) -> Result<(), GpuExecError> {
        self.bus.read_gpu(gpu_va, dst)
    }

    #[inline]
    fn read_macro(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        self.bus.read_gpu(gpu_va, dst)
    }

    #[inline]
    fn read_acquire_u32(
        &mut self,
        gpu_va: GpuVAddr,
        watch: &dyn Fn(),
    ) -> Result<u32, GpuExecError> {
        watch();
        let mut raw = [0_u8; 4];
        self.bus.read_gpu(gpu_va, &mut raw)?;
        Ok(u32::from_le_bytes(raw))
    }

    #[inline]
    fn sync_back_ns(&self) -> u64 {
        self.stats.back_exec_ns()
    }
}

/// Pure Layer 1 synchronous software reference executor for a single Maxwell GPU channel.
///
/// Composes [`MaxwellFrontExecutor`] and [`MaxwellBackExecutor`] synchronously over
/// `DirectBackOpSink` with zero intermediate queuing (`exact` oracle).
#[derive(Debug)]
pub struct MaxwellChannelExecutor {
    front: MaxwellFrontExecutor,
    back: MaxwellBackExecutor,
    last_op_tag: &'static str,
}

impl MaxwellChannelExecutor {
    /// Creates a clean [`MaxwellChannelExecutor`] with validated resource ceilings.
    pub fn new(channel: ChannelHandle, limits: GpuExecLimits) -> Result<Self, GpuExecError> {
        let turing_ctx = TuringMmeSharedContext::new_shared();
        let qmd_sched = Arc::new(Mutex::new(NativeQmdScheduler::default()));
        Self::with_shared_turing_context(channel, limits, turing_ctx, qmd_sched)
    }

    /// Creates a clean [`MaxwellChannelExecutor`] attached to a TSG-shared MME64 context and
    /// QMD v3.0 scheduler so multiple channels in the same TSG share MME64 program RAM, start
    /// addresses, and PCAS dependency states.
    pub fn with_shared_turing_context(
        channel: ChannelHandle,
        limits: GpuExecLimits,
        turing_ctx: Arc<Mutex<TuringMmeSharedContext>>,
        qmd_sched: Arc<Mutex<NativeQmdScheduler>>,
    ) -> Result<Self, GpuExecError> {
        let front = MaxwellFrontExecutor::with_shared_turing_context(
            channel,
            limits,
            Arc::clone(&turing_ctx),
        )?;
        let back = MaxwellBackExecutor::with_shared_contexts(limits, turing_ctx, qmd_sched, false)?;
        Ok(Self {
            front,
            back,
            last_op_tag: "init",
        })
    }

    /// Attaches the waits shared by the channels of the session, seen from this channel's address
    /// space.
    pub fn set_acquire_waiters(&mut self, waiters: AcquireWaiters) {
        self.back.set_acquire_waiters(waiters.clone());
        self.front.set_acquire_waiters(waiters);
    }

    /// Enables or disables per-op `Instant::now()` timing collection on this executor.
    pub fn set_timing_enabled(&mut self, enabled: bool) {
        self.front.set_timing_enabled(enabled);
        self.back.set_timing_enabled(enabled);
    }

    /// Returns the static site tag of the most recent GPU operation attempted on this channel.
    #[must_use]
    pub const fn last_op_tag(&self) -> &'static str {
        self.last_op_tag
    }

    /// Creates a clean [`MaxwellChannelExecutor`] using [`GpuExecLimits::default()`].
    pub fn with_defaults(channel: ChannelHandle) -> Result<Self, GpuExecError> {
        Self::new(channel, GpuExecLimits::default())
    }

    /// Returns a cloned handle to the TSG-shared MME64 program store context.
    #[must_use]
    pub fn shared_turing_context(&self) -> Arc<Mutex<TuringMmeSharedContext>> {
        self.front.shared_turing_context()
    }

    /// Returns a cloned handle to the shared QMD v3.0 PCAS scheduler.
    #[must_use]
    pub fn shared_qmd_scheduler(&self) -> Arc<Mutex<NativeQmdScheduler>> {
        self.back.shared_qmd_scheduler()
    }

    /// Resets all channel front-end and engine register state while preserving `channel` and
    /// `limits`.
    pub fn reset(&mut self) -> Result<(), GpuExecError> {
        let turing_ctx = TuringMmeSharedContext::new_shared();
        let qmd_sched = Arc::new(Mutex::new(NativeQmdScheduler::default()));
        self.front
            .reset_with_turing_context(Arc::clone(&turing_ctx))?;
        self.back.reset_with_contexts(turing_ctx, qmd_sched);
        self.last_op_tag = "init";
        Ok(())
    }

    /// Returns a shared reference to the owned [`Puller`].
    #[must_use]
    pub const fn puller(&self) -> &Puller {
        self.front.puller()
    }

    /// Returns a shared reference to the owned [`Fermi2dEngine`].
    #[must_use]
    pub const fn fermi_2d(&self) -> &Fermi2dEngine {
        self.back.fermi_2d()
    }

    /// Returns a shared reference to the owned [`Maxwell3dEngine`].
    #[must_use]
    pub const fn maxwell_3d(&self) -> &Maxwell3dEngine {
        self.front.maxwell_3d()
    }

    /// Returns a shared reference to the owned [`MaxwellComputeEngine`].
    #[must_use]
    pub const fn maxwell_compute(&self) -> &MaxwellComputeEngine {
        self.back.maxwell_compute()
    }

    /// Fetches, decodes, and executes all `entries` (64-bit GPFIFO words) deterministically in
    /// exact stream order against `bus`, failing closed on Maxwell 3D clears and draws via
    /// [`FailClosed3dSink`].
    pub fn submit_gpfifo(
        &mut self,
        work_seq: WorkSeq,
        entries: &[u64],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<SubmitStats, GpuExecError> {
        let mut fail_closed = FailClosed3dSink;
        self.submit_gpfifo_with_3d_sink(work_seq, entries, bus, &mut fail_closed)
    }

    /// Fetches, decodes, and executes all `entries` (64-bit GPFIFO words) deterministically in
    /// exact stream order against `bus`, dispatching Maxwell 3D clears and draws to `sink`.
    pub fn submit_gpfifo_with_3d_sink(
        &mut self,
        work_seq: WorkSeq,
        entries: &[u64],
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn Maxwell3dDrawSink,
    ) -> Result<SubmitStats, GpuExecError> {
        let mut sinks = ChannelSinks {
            sink_3d: sink,
            compute_sink: None,
            sink_2d: None,
        };
        self.submit_gpfifo_inner(work_seq, entries, bus, &mut sinks)
    }

    /// Fetches, decodes, and executes all `entries` (64-bit GPFIFO words) deterministically in
    /// exact stream order against `bus`, dispatching Maxwell 3D operations to `sink_3d` and
    /// Kepler/Maxwell Compute (`0xB1C0`) launches to `compute_sink`.
    pub fn submit_gpfifo_with_sinks(
        &mut self,
        work_seq: WorkSeq,
        entries: &[u64],
        bus: &mut dyn GpuMemoryBus,
        sink_3d: &mut dyn Maxwell3dDrawSink,
        compute_sink: &mut dyn KeplerComputeSink,
    ) -> Result<SubmitStats, GpuExecError> {
        let mut sinks = ChannelSinks {
            sink_3d,
            compute_sink: Some(compute_sink),
            sink_2d: None,
        };
        self.submit_gpfifo_inner(work_seq, entries, bus, &mut sinks)
    }

    /// Fetches, decodes, and executes all `entries` (64-bit GPFIFO words) deterministically in
    /// exact stream order against `bus`, dispatching Maxwell 3D operations to `sink_3d`,
    /// Kepler/Maxwell Compute (`0xB1C0`) launches to `compute_sink`, and Fermi 2D (`0x902D`)
    /// blits to `sink_2d`.
    pub fn submit_gpfifo_with_all_sinks(
        &mut self,
        work_seq: WorkSeq,
        entries: &[u64],
        bus: &mut dyn GpuMemoryBus,
        sink_3d: &mut dyn Maxwell3dDrawSink,
        compute_sink: &mut dyn KeplerComputeSink,
        sink_2d: &mut dyn Fermi2dBlitSink,
    ) -> Result<SubmitStats, GpuExecError> {
        let mut sinks = ChannelSinks {
            sink_3d,
            compute_sink: Some(compute_sink),
            sink_2d: Some(sink_2d),
        };
        self.submit_gpfifo_inner(work_seq, entries, bus, &mut sinks)
    }

    /// [`Self::resume_with_all_sinks`] with Maxwell 3D work failing closed and no compute or 2D
    /// sink, as [`Self::submit_gpfifo`].
    pub fn resume(
        &mut self,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(SubmitStats, usize), GpuExecError> {
        let mut fail_closed = FailClosed3dSink;
        let mut sinks = ChannelSinks {
            sink_3d: &mut fail_closed,
            compute_sink: None,
            sink_2d: None,
        };
        self.resume_inner(bus, &mut sinks)
    }

    /// [`Self::resume_with_all_sinks`] with no compute or 2D sink, as
    /// [`Self::submit_gpfifo_with_3d_sink`].
    pub fn resume_with_3d_sink(
        &mut self,
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn Maxwell3dDrawSink,
    ) -> Result<(SubmitStats, usize), GpuExecError> {
        let mut sinks = ChannelSinks {
            sink_3d: sink,
            compute_sink: None,
            sink_2d: None,
        };
        self.resume_inner(bus, &mut sinks)
    }

    /// Whether the channel is stopped at an unmet semaphore acquire.
    #[must_use]
    pub const fn is_parked(&self) -> bool {
        self.front.is_parked()
    }

    /// Returns the acquire this channel is parked on.
    #[must_use]
    pub fn parked_acquire(&self) -> Option<ParkedAcquire> {
        self.front.parked_acquire()
    }

    /// Retries the work a parked channel holds. Returns the statistics of what ran and the
    /// number of whole submits that completed; the channel stays parked when it meets another
    /// unmet acquire.
    pub fn resume_with_all_sinks(
        &mut self,
        bus: &mut dyn GpuMemoryBus,
        sink_3d: &mut dyn Maxwell3dDrawSink,
        compute_sink: &mut dyn KeplerComputeSink,
        sink_2d: &mut dyn Fermi2dBlitSink,
    ) -> Result<(SubmitStats, usize), GpuExecError> {
        let mut sinks = ChannelSinks {
            sink_3d,
            compute_sink: Some(compute_sink),
            sink_2d: Some(sink_2d),
        };
        self.resume_inner(bus, &mut sinks)
    }

    fn submit_gpfifo_inner(
        &mut self,
        work_seq: WorkSeq,
        entries: &[u64],
        bus: &mut dyn GpuMemoryBus,
        sinks: &mut ChannelSinks<'_>,
    ) -> Result<SubmitStats, GpuExecError> {
        let mut back_stats = SubmitStats::default();
        let mut direct = DirectBackOpSink {
            back: &mut self.back,
            bus,
            sinks,
            stats: &mut back_stats,
            seq: 0,
            last_failed_in_back: false,
        };
        let res = self.front.submit_gpfifo(work_seq, entries, &mut direct);
        let failed_in_back = direct.last_failed_in_back;
        let back_ran = direct.seq > 0;
        self.last_op_tag = if failed_in_back {
            self.back.last_op_tag()
        } else if res.is_err() || !back_ran {
            self.front.last_op_tag()
        } else {
            self.back.last_op_tag()
        };
        let mut stats = res?;
        stats.merge_from(&back_stats);
        Ok(stats)
    }

    fn resume_inner(
        &mut self,
        bus: &mut dyn GpuMemoryBus,
        sinks: &mut ChannelSinks<'_>,
    ) -> Result<(SubmitStats, usize), GpuExecError> {
        let mut back_stats = SubmitStats::default();
        let mut direct = DirectBackOpSink {
            back: &mut self.back,
            bus,
            sinks,
            stats: &mut back_stats,
            seq: 0,
            last_failed_in_back: false,
        };
        let res = self.front.resume(&mut direct);
        let failed_in_back = direct.last_failed_in_back;
        let back_ran = direct.seq > 0;
        self.last_op_tag = if failed_in_back {
            self.back.last_op_tag()
        } else if res.is_err() || !back_ran {
            self.front.last_op_tag()
        } else {
            self.back.last_op_tag()
        };
        let (mut stats, completed) = res?;
        stats.merge_from(&back_stats);
        Ok((stats, completed))
    }
}

pub(super) fn execute_i2m_upload_on_bus(
    upload: &I2mUploadOp,
    bus: &mut dyn GpuMemoryBus,
    max_surface_bytes: usize,
    turing_gob_swap: bool,
) -> Result<(), GpuExecError> {
    match upload.layout {
        I2mLayout::Linear {
            pitch,
            line_length,
            line_count,
        } => {
            let line_len = usize::try_from(line_length)
                .map_err(|_| GpuExecError::InvalidSurface("I2M line_length exceeds usize"))?;
            for line in 0..line_count {
                let src_off = usize::try_from(line)
                    .ok()
                    .and_then(|l| l.checked_mul(line_len))
                    .ok_or(GpuExecError::InvalidSurface("I2M source offset overflow"))?;
                let src_end = src_off
                    .checked_add(line_len)
                    .ok_or(GpuExecError::InvalidSurface("I2M source end overflow"))?;
                let row =
                    upload
                        .bytes
                        .get(src_off..src_end)
                        .ok_or(GpuExecError::InvalidSurface(
                            "I2M payload shorter than layout",
                        ))?;
                let dst_off = u64::from(line)
                    .checked_mul(u64::from(pitch))
                    .ok_or(GpuExecError::InvalidSurface("I2M pitch offset overflow"))?;
                let dst_va = upload.dst_va.get().checked_add(dst_off).ok_or(
                    GpuExecError::UnmappedGpuVa {
                        gpu_va: upload.dst_va,
                        len: ByteLen::new(dst_off),
                    },
                )?;
                bus.write_gpu(GpuVAddr::new(dst_va), row)?;
            }
            Ok(())
        }
        I2mLayout::BlockLinear {
            block_size,
            width,
            height,
            depth,
            layer,
            x,
            y,
            line_length,
            line_count,
        } => {
            let footprint = block_linear_footprint_bytes(
                width,
                height,
                depth,
                block_size.height_log2,
                block_size.depth_log2,
            )?;
            let surf_len =
                usize::try_from(footprint.get()).map_err(|_| GpuExecError::LimitExceeded {
                    field: "max_surface_bytes",
                    actual: usize::MAX,
                    limit: max_surface_bytes,
                })?;
            if surf_len > max_surface_bytes {
                return Err(GpuExecError::LimitExceeded {
                    field: "max_surface_bytes",
                    actual: surf_len,
                    limit: max_surface_bytes,
                });
            }
            let mut tiled = vec![0u8; surf_len];
            bus.read_gpu(upload.dst_va, &mut tiled)?;
            swizzle_subrect_with_gob_swap(
                &mut tiled,
                &upload.bytes,
                BlockLinearSubrect {
                    surface: BlockLinearSurfaceDesc {
                        width_bytes: width,
                        height,
                        depth,
                        block_height_log2: block_size.height_log2,
                        block_depth_log2: block_size.depth_log2,
                    },
                    origin_x_bytes: x,
                    origin_y: y,
                    origin_z: layer,
                    extent_x_bytes: line_length,
                    num_lines: line_count,
                    pitch_linear: line_length,
                    reverse_linear_rows: false,
                },
                turing_gob_swap,
            )?;
            bus.write_gpu(upload.dst_va, &tiled)
        }
    }
}

fn notify_i2m_upload_phys(
    upload: &I2mUploadOp,
    bus: &dyn GpuMemoryBus,
    sink_3d: &mut dyn Maxwell3dDrawSink,
) {
    let mut phys = Vec::new();
    match upload.layout {
        I2mLayout::Linear {
            pitch,
            line_length,
            line_count,
        } => {
            if line_length == 0 || line_count == 0 {
                return;
            }
            if pitch == line_length {
                let total = u64::from(line_length).saturating_mul(u64::from(line_count));
                if total > 0
                    && bus
                        .resolve_gpu_physical_ranges(upload.dst_va, ByteLen::new(total), &mut phys)
                        .is_ok()
                    && !phys.is_empty()
                {
                    sink_3d.notify_i2m_writes(&phys);
                }
            } else {
                let mut line_phys = Vec::new();
                for line in 0..line_count {
                    let Some(dst_off) = u64::from(line).checked_mul(u64::from(pitch)) else {
                        break;
                    };
                    let Some(dst_va) = upload.dst_va.get().checked_add(dst_off) else {
                        break;
                    };
                    line_phys.clear();
                    if bus
                        .resolve_gpu_physical_ranges(
                            GpuVAddr::new(dst_va),
                            ByteLen::new(u64::from(line_length)),
                            &mut line_phys,
                        )
                        .is_ok()
                    {
                        phys.extend_from_slice(&line_phys);
                    }
                }
                if !phys.is_empty() {
                    sink_3d.notify_i2m_writes(&phys);
                }
            }
        }
        I2mLayout::BlockLinear {
            block_size,
            width,
            height,
            depth,
            ..
        } => {
            if let Ok(footprint) = block_linear_footprint_bytes(
                width,
                height,
                depth,
                block_size.height_log2,
                block_size.depth_log2,
            ) && footprint.get() > 0
                && bus
                    .resolve_gpu_physical_ranges(upload.dst_va, footprint, &mut phys)
                    .is_ok()
                && !phys.is_empty()
            {
                sink_3d.notify_i2m_writes(&phys);
            }
        }
    }
}

/// Writes a semaphore release to `bus` and wakes any acquires waiting for its value.
pub fn release_semaphore_on_bus(
    bus: &mut dyn GpuMemoryBus,
    addr: GpuVAddr,
    payload: u32,
    byte_len: ByteLen,
    waiters: &AcquireWaiters,
) -> Result<(), GpuExecError> {
    write_semaphore_release(bus, addr, payload, byte_len)?;
    waiters.landed(addr, payload);
    Ok(())
}

fn check_dma_surface_cap(bytes: u64, max_surface_bytes: usize) -> Result<usize, GpuExecError> {
    let len = usize::try_from(bytes).map_err(|_| GpuExecError::LimitExceeded {
        field: "max_surface_bytes",
        actual: usize::MAX,
        limit: max_surface_bytes,
    })?;
    if len > max_surface_bytes {
        return Err(GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: len,
            limit: max_surface_bytes,
        });
    }
    Ok(len)
}

#[expect(
    clippy::too_many_arguments,
    reason = "DMA operand read helper carries layout geometry and row dimensions"
)]
fn read_dma_operand_on_bus(
    bus: &mut dyn GpuMemoryBus,
    stats: &mut SubmitStats,
    max_surface_bytes: usize,
    va: GpuVAddr,
    layout: DmaOperandLayout,
    elem_bpp: u32,
    row_bytes: u32,
    line_count: u32,
    turing_gob_swap: bool,
    dst_tight: &mut [u8],
) -> Result<(), GpuExecError> {
    match layout {
        DmaOperandLayout::Linear1D => dma_read(bus, stats, va, dst_tight),
        DmaOperandLayout::Pitch2D { pitch } => {
            let row_len = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("row_bytes exceeds usize"))?;
            for line in 0..line_count {
                let row_va = offset_signed_va(va, pitch, line)?;
                let dst_off = usize::try_from(line)
                    .ok()
                    .and_then(|l| l.checked_mul(row_len))
                    .ok_or(GpuExecError::InvalidSurface("DMA tight offset overflow"))?;
                let dst_end = dst_off
                    .checked_add(row_len)
                    .ok_or(GpuExecError::InvalidSurface("DMA tight end overflow"))?;
                let slice = dst_tight
                    .get_mut(dst_off..dst_end)
                    .ok_or(GpuExecError::InvalidSurface("DMA tight buffer too small"))?;
                dma_read(bus, stats, row_va, slice)?;
            }
            Ok(())
        }
        DmaOperandLayout::BlockLinear {
            block_size,
            width,
            height,
            depth,
            layer,
            origin_x,
            origin_y,
        } => {
            let width_bytes = width
                .checked_mul(elem_bpp)
                .ok_or(GpuExecError::InvalidSurface("BL width_bytes overflow"))?;
            let origin_x_bytes = u32::from(origin_x)
                .checked_mul(elem_bpp)
                .ok_or(GpuExecError::InvalidSurface("BL origin_x_bytes overflow"))?;
            let footprint = block_linear_footprint_bytes(
                width_bytes,
                height,
                depth,
                block_size.height_log2,
                block_size.depth_log2,
            )?;
            let surf_len = check_dma_surface_cap(footprint.get(), max_surface_bytes)?;
            let mut tiled = vec![0u8; surf_len];
            dma_read(bus, stats, va, &mut tiled)?;
            unswizzle_subrect_with_gob_swap(
                dst_tight,
                &tiled,
                BlockLinearSubrect {
                    surface: BlockLinearSurfaceDesc {
                        width_bytes,
                        height,
                        depth,
                        block_height_log2: block_size.height_log2,
                        block_depth_log2: block_size.depth_log2,
                    },
                    origin_x_bytes,
                    origin_y: u32::from(origin_y),
                    origin_z: layer,
                    extent_x_bytes: row_bytes,
                    num_lines: line_count,
                    pitch_linear: row_bytes,
                    reverse_linear_rows: false,
                },
                turing_gob_swap,
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "DMA operand write helper carries layout geometry and row dimensions"
)]
fn write_dma_operand_on_bus(
    bus: &mut dyn GpuMemoryBus,
    stats: &mut SubmitStats,
    max_surface_bytes: usize,
    va: GpuVAddr,
    layout: DmaOperandLayout,
    elem_bpp: u32,
    row_bytes: u32,
    line_count: u32,
    turing_gob_swap: bool,
    src_tight: &[u8],
) -> Result<(), GpuExecError> {
    match layout {
        DmaOperandLayout::Linear1D => dma_write(bus, stats, va, src_tight),
        DmaOperandLayout::Pitch2D { pitch } => {
            let row_len = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("row_bytes exceeds usize"))?;
            for line in 0..line_count {
                let row_va = offset_signed_va(va, pitch, line)?;
                let src_off = usize::try_from(line)
                    .ok()
                    .and_then(|l| l.checked_mul(row_len))
                    .ok_or(GpuExecError::InvalidSurface("DMA tight offset overflow"))?;
                let src_end = src_off
                    .checked_add(row_len)
                    .ok_or(GpuExecError::InvalidSurface("DMA tight end overflow"))?;
                let slice = src_tight
                    .get(src_off..src_end)
                    .ok_or(GpuExecError::InvalidSurface("DMA tight buffer too small"))?;
                dma_write(bus, stats, row_va, slice)?;
            }
            Ok(())
        }
        DmaOperandLayout::BlockLinear {
            block_size,
            width,
            height,
            depth,
            layer,
            origin_x,
            origin_y,
        } => {
            let width_bytes = width
                .checked_mul(elem_bpp)
                .ok_or(GpuExecError::InvalidSurface("BL width_bytes overflow"))?;
            let origin_x_bytes = u32::from(origin_x)
                .checked_mul(elem_bpp)
                .ok_or(GpuExecError::InvalidSurface("BL origin_x_bytes overflow"))?;
            let footprint = block_linear_footprint_bytes(
                width_bytes,
                height,
                depth,
                block_size.height_log2,
                block_size.depth_log2,
            )?;
            let surf_len = check_dma_surface_cap(footprint.get(), max_surface_bytes)?;
            let mut tiled = vec![0u8; surf_len];
            dma_read(bus, stats, va, &mut tiled)?;
            swizzle_subrect_with_gob_swap(
                &mut tiled,
                src_tight,
                BlockLinearSubrect {
                    surface: BlockLinearSurfaceDesc {
                        width_bytes,
                        height,
                        depth,
                        block_height_log2: block_size.height_log2,
                        block_depth_log2: block_size.depth_log2,
                    },
                    origin_x_bytes,
                    origin_y: u32::from(origin_y),
                    origin_z: layer,
                    extent_x_bytes: row_bytes,
                    num_lines: line_count,
                    pitch_linear: row_bytes,
                    reverse_linear_rows: false,
                },
                turing_gob_swap,
            )?;
            dma_write(bus, stats, va, &tiled)
        }
    }
}

/// Executes a Maxwell DMA copy operation directly against `bus`.
pub fn execute_dma_copy_on_bus(
    copy: &DmaCopyOp,
    turing_gob_swap: bool,
    max_surface_bytes: usize,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let mut stats = SubmitStats::default();
    execute_dma_copy_inner(copy, turing_gob_swap, max_surface_bytes, bus, &mut stats)
}

fn execute_dma_copy_inner(
    copy: &DmaCopyOp,
    turing_gob_swap: bool,
    max_surface_bytes: usize,
    bus: &mut dyn GpuMemoryBus,
    stats: &mut SubmitStats,
) -> Result<(), GpuExecError> {
    let (src_bpp, dst_bpp) = match copy.remap {
        Some(remap) => {
            let comp = u32::from(remap.control.component_size_bytes);
            (
                comp.wrapping_mul(u32::from(remap.control.src_component_count)),
                comp.wrapping_mul(u32::from(remap.control.dst_component_count)),
            )
        }
        None => (1u32, 1u32),
    };

    let src_row_bytes = copy
        .line_length_in
        .checked_mul(src_bpp)
        .ok_or(GpuExecError::InvalidSurface("DMA src row bytes overflow"))?;
    let dst_row_bytes = copy
        .line_length_in
        .checked_mul(dst_bpp)
        .ok_or(GpuExecError::InvalidSurface("DMA dst row bytes overflow"))?;

    let src_total = u64::from(src_row_bytes)
        .checked_mul(u64::from(copy.line_count))
        .ok_or(GpuExecError::InvalidSurface("DMA src linear size overflow"))?;
    let dst_total = u64::from(dst_row_bytes)
        .checked_mul(u64::from(copy.line_count))
        .ok_or(GpuExecError::InvalidSurface("DMA dst linear size overflow"))?;

    let src_lin_len = check_dma_surface_cap(src_total, max_surface_bytes)?;
    let dst_lin_len = check_dma_surface_cap(dst_total, max_surface_bytes)?;

    let mut src_linear = vec![0u8; src_lin_len];
    read_dma_operand_on_bus(
        bus,
        stats,
        max_surface_bytes,
        copy.src_va,
        copy.src_layout,
        src_bpp,
        src_row_bytes,
        copy.line_count,
        turing_gob_swap,
        &mut src_linear,
    )?;

    let dst_linear = if let Some(remap) = copy.remap {
        let needs_dst_read = remap
            .control
            .dst_components
            .iter()
            .take(usize::from(remap.control.dst_component_count))
            .any(|&sw| sw == DmaRemapSwizzle::NoWrite);
        let mut out = vec![0u8; dst_lin_len];
        if needs_dst_read {
            read_dma_operand_on_bus(
                bus,
                stats,
                max_surface_bytes,
                copy.dst_va,
                copy.dst_layout,
                dst_bpp,
                dst_row_bytes,
                copy.line_count,
                turing_gob_swap,
                &mut out,
            )?;
        }
        apply_dma_remap(
            &src_linear,
            &mut out,
            copy.line_length_in,
            copy.line_count,
            remap,
        )?;
        out
    } else {
        src_linear
    };

    write_dma_operand_on_bus(
        bus,
        stats,
        max_surface_bytes,
        copy.dst_va,
        copy.dst_layout,
        dst_bpp,
        dst_row_bytes,
        copy.line_count,
        turing_gob_swap,
        &dst_linear,
    )
}

/// Executes a Maxwell DMA constant-fill clear operation directly against `bus`.
pub fn execute_dma_clear_on_bus(
    clear: &DmaClearOp,
    turing_gob_swap: bool,
    max_surface_bytes: usize,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let mut stats = SubmitStats::default();
    execute_dma_clear_inner(clear, turing_gob_swap, max_surface_bytes, bus, &mut stats)
}

fn execute_dma_clear_inner(
    clear: &DmaClearOp,
    turing_gob_swap: bool,
    max_surface_bytes: usize,
    bus: &mut dyn GpuMemoryBus,
    stats: &mut SubmitStats,
) -> Result<(), GpuExecError> {
    let comp = u32::from(clear.remap.component_size_bytes);
    let dst_bpp = comp.wrapping_mul(u32::from(clear.remap.dst_component_count));
    let dst_row_bytes = clear
        .line_length_in
        .checked_mul(dst_bpp)
        .ok_or(GpuExecError::InvalidSurface("DMA clear row bytes overflow"))?;
    let dst_total = u64::from(dst_row_bytes)
        .checked_mul(u64::from(clear.line_count))
        .ok_or(GpuExecError::InvalidSurface(
            "DMA clear total size overflow",
        ))?;
    let dst_lin_len = check_dma_surface_cap(dst_total, max_surface_bytes)?;

    let needs_dst_read = clear
        .remap
        .dst_components
        .iter()
        .take(usize::from(clear.remap.dst_component_count))
        .any(|&sw| sw == DmaRemapSwizzle::NoWrite);
    let mut dst_linear = vec![0u8; dst_lin_len];
    if needs_dst_read {
        read_dma_operand_on_bus(
            bus,
            stats,
            max_surface_bytes,
            clear.dst_va,
            clear.dst_layout,
            dst_bpp,
            dst_row_bytes,
            clear.line_count,
            turing_gob_swap,
            &mut dst_linear,
        )?;
    }

    let payload = DmaRemapPayload {
        control: clear.remap,
        const_a: clear.const_a,
        const_b: clear.const_b,
    };
    apply_dma_clear(
        &mut dst_linear,
        clear.line_length_in,
        clear.line_count,
        payload,
    )?;

    write_dma_operand_on_bus(
        bus,
        stats,
        max_surface_bytes,
        clear.dst_va,
        clear.dst_layout,
        dst_bpp,
        dst_row_bytes,
        clear.line_count,
        turing_gob_swap,
        &dst_linear,
    )
}

impl MaxwellBackExecutor {
    fn execute_dma_copy(
        &self,
        copy: &DmaCopyOp,
        turing_gob_swap: bool,
        bus: &mut dyn GpuMemoryBus,
        stats: &mut SubmitStats,
    ) -> Result<(), GpuExecError> {
        execute_dma_copy_inner(
            copy,
            turing_gob_swap,
            self.limits.max_surface_bytes,
            bus,
            stats,
        )
    }

    fn execute_dma_clear(
        &self,
        clear: &DmaClearOp,
        turing_gob_swap: bool,
        bus: &mut dyn GpuMemoryBus,
        stats: &mut SubmitStats,
    ) -> Result<(), GpuExecError> {
        execute_dma_clear_inner(
            clear,
            turing_gob_swap,
            self.limits.max_surface_bytes,
            bus,
            stats,
        )
    }

    fn execute_blit2d(
        &self,
        blit: &Maxwell2dBlitOp,
        turing_gob_swap: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        execute_blit2d_on_bus(blit, turing_gob_swap, self.limits.max_surface_bytes, bus)
    }
}

/// Executes a [`Maxwell2dBlitOp`] directly against `bus` using CPU pitch/block-linear conversion.
pub fn execute_blit2d_on_bus(
    blit: &Maxwell2dBlitOp,
    turing_gob_swap: bool,
    max_surface_bytes: usize,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let src_bpp = render_target_format_bpp(blit.src.format).ok_or(GpuExecError::InvalidSurface(
        "unsupported Fermi 2D src format",
    ))?;
    let dst_bpp = render_target_format_bpp(blit.dst.format).ok_or(GpuExecError::InvalidSurface(
        "unsupported Fermi 2D dst format",
    ))?;
    let src_pixels =
        read_fermi2d_surface_linear(bus, blit.src, src_bpp, max_surface_bytes, turing_gob_swap)?;
    let mut dst_pixels =
        read_fermi2d_surface_linear(bus, blit.dst, dst_bpp, max_surface_bytes, turing_gob_swap)?;

    blit_linear_buffers_fixed(&src_pixels, &mut dst_pixels, blit, src_bpp, dst_bpp)?;

    write_fermi2d_surface_linear(
        bus,
        blit.dst,
        dst_bpp,
        &dst_pixels,
        max_surface_bytes,
        turing_gob_swap,
    )
}

fn blit_linear_buffers_fixed(
    src_pixels: &[u8],
    dst_pixels: &mut [u8],
    blit: &Maxwell2dBlitOp,
    src_bpp_u32: u32,
    dst_bpp_u32: u32,
) -> Result<(), GpuExecError> {
    let out_cols = blit
        .dst_rect
        .x1
        .checked_sub(blit.dst_rect.x0)
        .ok_or(GpuExecError::InvalidSurface("2D blit dst_rect.x1 < x0"))?;
    let out_rows = blit
        .dst_rect
        .y1
        .checked_sub(blit.dst_rect.y0)
        .ok_or(GpuExecError::InvalidSurface("2D blit dst_rect.y1 < y0"))?;

    let src_bpp = usize::try_from(src_bpp_u32)
        .map_err(|_| GpuExecError::InvalidSurface("src_bpp exceeds usize"))?;
    let dst_bpp = usize::try_from(dst_bpp_u32)
        .map_err(|_| GpuExecError::InvalidSurface("dst_bpp exceeds usize"))?;
    let src_stride = usize::try_from(blit.src.width)
        .ok()
        .and_then(|w| w.checked_mul(src_bpp))
        .ok_or(GpuExecError::InvalidSurface("src stride overflow"))?;
    let dst_stride = usize::try_from(blit.dst.width)
        .ok()
        .and_then(|w| w.checked_mul(dst_bpp))
        .ok_or(GpuExecError::InvalidSurface("dst stride overflow"))?;

    let max_x = blit
        .src
        .width
        .checked_sub(1)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or(GpuExecError::InvalidSurface("src.width out of range"))?;
    let max_y = blit
        .src
        .height
        .checked_sub(1)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or(GpuExecError::InvalidSurface("src.height out of range"))?;
    let clamp_bounds = (0_i32, max_x, 0_i32, max_y);

    let same_format_point =
        blit.src.format == blit.dst.format && blit.filter == Fermi2dFilter::Point;

    for row_idx in 0..out_rows {
        let row_y = blit.dst_rect.y0.wrapping_add(row_idx);
        if let Some(clip) = blit.clip_rect
            && (row_y < clip.y0 || row_y >= clip.y1)
        {
            continue;
        }
        let dest_y = usize::try_from(row_y)
            .map_err(|_| GpuExecError::InvalidSurface("dst_y exceeds usize"))?;
        let vert_2x = sample_coord_fixed_2x(blit.src_y0, blit.dv_dy, row_idx, blit.origin);

        for col_idx in 0..out_cols {
            let col_x = blit.dst_rect.x0.wrapping_add(col_idx);
            if let Some(clip) = blit.clip_rect
                && (col_x < clip.x0 || col_x >= clip.x1)
            {
                continue;
            }
            let dest_x = usize::try_from(col_x)
                .map_err(|_| GpuExecError::InvalidSurface("dst_x exceeds usize"))?;
            let dst_off = dest_y
                .checked_mul(dst_stride)
                .and_then(|r| r.checked_add(dest_x.checked_mul(dst_bpp)?))
                .ok_or(GpuExecError::InvalidSurface("dst pixel offset overflow"))?;
            let dst_px = dst_pixels
                .get_mut(dst_off..dst_off.wrapping_add(dst_bpp))
                .ok_or(GpuExecError::InvalidSurface("dst pixel out of bounds"))?;
            let horiz_2x = sample_coord_fixed_2x(blit.src_x0, blit.du_dx, col_idx, blit.origin);

            if same_format_point {
                let sx = usize::try_from(horiz_2x.wrapping_shr(33))
                    .map_err(|_| GpuExecError::InvalidSurface("src_x out of bounds"))?;
                let sy = usize::try_from(vert_2x.wrapping_shr(33))
                    .map_err(|_| GpuExecError::InvalidSurface("src_y out of bounds"))?;
                let src_off = sy
                    .checked_mul(src_stride)
                    .and_then(|r| r.checked_add(sx.checked_mul(src_bpp)?))
                    .ok_or(GpuExecError::InvalidSurface("src pixel offset overflow"))?;
                let src_px = src_pixels
                    .get(src_off..src_off.wrapping_add(src_bpp))
                    .ok_or(GpuExecError::InvalidSurface("src pixel out of bounds"))?;
                dst_px.copy_from_slice(src_px);
            } else {
                let rgba = match blit.filter {
                    Fermi2dFilter::Point => {
                        let sx = usize::try_from(horiz_2x.wrapping_shr(33))
                            .map_err(|_| GpuExecError::InvalidSurface("src_x out of bounds"))?;
                        let sy = usize::try_from(vert_2x.wrapping_shr(33))
                            .map_err(|_| GpuExecError::InvalidSurface("src_y out of bounds"))?;
                        sample_pixel_rgba(src_pixels, src_stride, src_bpp, blit.src.format, sx, sy)?
                    }
                    Fermi2dFilter::Bilinear => {
                        let sample_u = fixed_2x_to_f64(horiz_2x)?;
                        let sample_v = fixed_2x_to_f64(vert_2x)?;
                        sample_filtered_rgba(
                            src_pixels,
                            src_stride,
                            src_bpp,
                            blit.src.format,
                            Fermi2dFilter::Bilinear,
                            sample_u,
                            sample_v,
                            clamp_bounds,
                        )?
                    }
                };
                encode_pixel_rgba(blit.dst.format, rgba, dst_px)?;
            }
        }
    }
    Ok(())
}

fn fixed_2x_to_f64(coord_2x: i128) -> Result<f64, GpuExecError> {
    let int_part = i32::try_from(coord_2x.wrapping_shr(33))
        .map_err(|_| GpuExecError::InvalidSurface("fixed_2x integer coordinate overflow"))?;
    let frac_32 = u32::try_from(coord_2x.wrapping_shr(1) & 0xFFFF_FFFF)
        .map_err(|_| GpuExecError::InvalidSurface("fixed_2x fractional coordinate overflow"))?;
    Ok(f64::from(int_part) + f64::from(frac_32) / 4_294_967_296.0)
}

/// Executes a Fermi 2D (`0x902D`) surface blit between pitch-linear and/or Tegra block-linear
/// surfaces, supporting scaling, flipped/negative rects, nearest & bilinear filtering, and
/// standard Tegra `RenderTargetFormat` conversions.
pub fn execute_blit2d_rect(
    bus: &mut dyn GpuMemoryBus,
    src: Fermi2dSurface,
    dst: Fermi2dSurface,
    src_rect: SignedBlitRect,
    dst_rect: SignedBlitRect,
    filter: Fermi2dFilter,
    max_surface_bytes: usize,
) -> Result<(), GpuExecError> {
    let src_bpp = render_target_format_bpp(src.format).ok_or(GpuExecError::InvalidSurface(
        "unsupported Fermi 2D src format",
    ))?;
    let dst_bpp = render_target_format_bpp(dst.format).ok_or(GpuExecError::InvalidSurface(
        "unsupported Fermi 2D dst format",
    ))?;

    validate_blit_rect(src_rect, src.width, src.height)?;
    validate_blit_rect(dst_rect, dst.width, dst.height)?;

    let src_pixels = read_fermi2d_surface_linear(bus, src, src_bpp, max_surface_bytes, false)?;
    let mut dst_pixels = read_fermi2d_surface_linear(bus, dst, dst_bpp, max_surface_bytes, false)?;

    blit_linear_buffers(
        &src_pixels,
        &mut dst_pixels,
        BlitBufferArgs {
            src,
            dst,
            src_bpp,
            dst_bpp,
            src_rect,
            dst_rect,
            filter,
        },
    )?;

    write_fermi2d_surface_linear(bus, dst, dst_bpp, &dst_pixels, max_surface_bytes, false)
}

#[derive(Clone, Copy)]
struct BlitBufferArgs {
    src: Fermi2dSurface,
    dst: Fermi2dSurface,
    src_bpp: u32,
    dst_bpp: u32,
    src_rect: SignedBlitRect,
    dst_rect: SignedBlitRect,
    filter: Fermi2dFilter,
}

fn blit_linear_buffers(
    src_pixels: &[u8],
    dst_pixels: &mut [u8],
    args: BlitBufferArgs,
) -> Result<(), GpuExecError> {
    let delta_x = i64::from(args.dst_rect.x1).wrapping_sub(i64::from(args.dst_rect.x0));
    let delta_y = i64::from(args.dst_rect.y1).wrapping_sub(i64::from(args.dst_rect.y0));
    let out_cols = delta_x.unsigned_abs();
    let out_rows = delta_y.unsigned_abs();
    let reverse_x = delta_x.is_negative();
    let reverse_y = delta_y.is_negative();
    let step_x: i64 = if reverse_x { -1 } else { 1 };
    let step_y: i64 = if reverse_y { -1 } else { 1 };

    let src_span_x = f64::from(args.src_rect.x1) - f64::from(args.src_rect.x0);
    let src_span_y = f64::from(args.src_rect.y1) - f64::from(args.src_rect.y0);
    let cols_f = f64::from(
        u32::try_from(out_cols).map_err(|_| GpuExecError::InvalidSurface("dst width overflow"))?,
    );
    let rows_f = f64::from(
        u32::try_from(out_rows).map_err(|_| GpuExecError::InvalidSurface("dst height overflow"))?,
    );

    let raw_copy_fast = args.src.format == args.dst.format && args.filter == Fermi2dFilter::Point;
    let src_bpp = usize::try_from(args.src_bpp)
        .map_err(|_| GpuExecError::InvalidSurface("src_bpp exceeds usize"))?;
    let dst_bpp = usize::try_from(args.dst_bpp)
        .map_err(|_| GpuExecError::InvalidSurface("dst_bpp exceeds usize"))?;
    let src_stride = usize::try_from(args.src.width)
        .ok()
        .and_then(|w| w.checked_mul(src_bpp))
        .ok_or(GpuExecError::InvalidSurface("src stride overflow"))?;
    let dst_stride = usize::try_from(args.dst.width)
        .ok()
        .and_then(|w| w.checked_mul(dst_bpp))
        .ok_or(GpuExecError::InvalidSurface("dst stride overflow"))?;

    let clamp_bounds = (
        args.src_rect.x0.min(args.src_rect.x1),
        args.src_rect.x0.max(args.src_rect.x1).saturating_sub(1),
        args.src_rect.y0.min(args.src_rect.y1),
        args.src_rect.y0.max(args.src_rect.y1).saturating_sub(1),
    );

    for row_idx in 0..out_rows {
        let row_signed = i64::from(args.dst_rect.y0)
            .wrapping_add(i64::try_from(row_idx).unwrap_or(0).wrapping_mul(step_y))
            .wrapping_sub(i64::from(reverse_y));
        let dest_y = usize::try_from(row_signed)
            .map_err(|_| GpuExecError::InvalidSurface("dst_y out of bounds"))?;
        let norm_v = (f64::from(u32::try_from(row_idx).unwrap_or(0)) + 0.5) / rows_f;
        let sample_v = f64::from(args.src_rect.y0) + norm_v * src_span_y;

        for col_idx in 0..out_cols {
            let col_signed = i64::from(args.dst_rect.x0)
                .wrapping_add(i64::try_from(col_idx).unwrap_or(0).wrapping_mul(step_x))
                .wrapping_sub(i64::from(reverse_x));
            let dest_x = usize::try_from(col_signed)
                .map_err(|_| GpuExecError::InvalidSurface("dst_x out of bounds"))?;
            let norm_u = (f64::from(u32::try_from(col_idx).unwrap_or(0)) + 0.5) / cols_f;
            let sample_u = f64::from(args.src_rect.x0) + norm_u * src_span_x;

            let dst_off = dest_y
                .checked_mul(dst_stride)
                .and_then(|r| r.checked_add(dest_x.checked_mul(dst_bpp)?))
                .ok_or(GpuExecError::InvalidSurface("dst pixel offset overflow"))?;
            let dst_px = dst_pixels
                .get_mut(dst_off..dst_off.wrapping_add(dst_bpp))
                .ok_or(GpuExecError::InvalidSurface("dst pixel out of bounds"))?;

            if raw_copy_fast {
                let sx = clamp_coord(sample_u.floor(), clamp_bounds.0, clamp_bounds.1)?;
                let sy = clamp_coord(sample_v.floor(), clamp_bounds.2, clamp_bounds.3)?;
                let src_off = sy
                    .checked_mul(src_stride)
                    .and_then(|r| r.checked_add(sx.checked_mul(src_bpp)?))
                    .ok_or(GpuExecError::InvalidSurface("src pixel offset overflow"))?;
                let src_px = src_pixels
                    .get(src_off..src_off.wrapping_add(src_bpp))
                    .ok_or(GpuExecError::InvalidSurface("src pixel out of bounds"))?;
                dst_px.copy_from_slice(src_px);
            } else {
                let rgba = sample_filtered_rgba(
                    src_pixels,
                    src_stride,
                    src_bpp,
                    args.src.format,
                    args.filter,
                    sample_u,
                    sample_v,
                    clamp_bounds,
                )?;
                encode_pixel_rgba(args.dst.format, rgba, dst_px)?;
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal pixel sampler taking source buffer, stride, format, filter, and clamp bounds"
)]
fn sample_filtered_rgba(
    src_pixels: &[u8],
    src_stride: usize,
    src_bpp: usize,
    format: u32,
    filter: Fermi2dFilter,
    sample_u: f64,
    sample_v: f64,
    bounds: (i32, i32, i32, i32),
) -> Result<[f64; 4], GpuExecError> {
    let (min_x, max_x, min_y, max_y) = bounds;
    match filter {
        Fermi2dFilter::Point => {
            let sx = clamp_coord(sample_u.floor(), min_x, max_x)?;
            let sy = clamp_coord(sample_v.floor(), min_y, max_y)?;
            sample_pixel_rgba(src_pixels, src_stride, src_bpp, format, sx, sy)
        }
        Fermi2dFilter::Bilinear => {
            let coord_u = sample_u - 0.5;
            let coord_v = sample_v - 0.5;
            let x0_f = coord_u.floor();
            let y0_f = coord_v.floor();
            let weight_x = (coord_u - x0_f).clamp(0.0, 1.0);
            let weight_y = (coord_v - y0_f).clamp(0.0, 1.0);
            let x0 = clamp_coord(x0_f, min_x, max_x)?;
            let x1 = clamp_coord(x0_f + 1.0, min_x, max_x)?;
            let y0 = clamp_coord(y0_f, min_y, max_y)?;
            let y1 = clamp_coord(y0_f + 1.0, min_y, max_y)?;

            let c00 = sample_pixel_rgba(src_pixels, src_stride, src_bpp, format, x0, y0)?;
            let c10 = sample_pixel_rgba(src_pixels, src_stride, src_bpp, format, x1, y0)?;
            let c01 = sample_pixel_rgba(src_pixels, src_stride, src_bpp, format, x0, y1)?;
            let c11 = sample_pixel_rgba(src_pixels, src_stride, src_bpp, format, x1, y1)?;
            Ok(bilerp_rgba(c00, c10, c01, c11, weight_x, weight_y))
        }
    }
}

fn validate_blit_rect(rect: SignedBlitRect, width: u32, height: u32) -> Result<(), GpuExecError> {
    if rect.x0 == rect.x1 || rect.y0 == rect.y1 {
        return Err(GpuExecError::InvalidSurface("2D blit rect is empty"));
    }
    let w_i = i64::from(width);
    let h_i = i64::from(height);
    let min_x = i64::from(rect.x0.min(rect.x1));
    let max_x = i64::from(rect.x0.max(rect.x1));
    let min_y = i64::from(rect.y0.min(rect.y1));
    let max_y = i64::from(rect.y0.max(rect.y1));
    if min_x < 0 || min_y < 0 || max_x > w_i || max_y > h_i {
        return Err(GpuExecError::InvalidSurface(
            "2D blit rect exceeds surface bounds",
        ));
    }
    Ok(())
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped finite coordinate within validated [min_c, max_c] i32 range"
)]
fn clamp_coord(val: f64, min_c: i32, max_c: i32) -> Result<usize, GpuExecError> {
    let clamped = val.clamp(f64::from(min_c), f64::from(max_c)) as i64;
    usize::try_from(clamped).map_err(|_| GpuExecError::InvalidSurface("coord negative"))
}

fn lerp_channel(v00: f64, v10: f64, v01: f64, v11: f64, tx: f64, ty: f64) -> f64 {
    let top = v00 + (v10 - v00) * tx;
    let bot = v01 + (v11 - v01) * tx;
    top + (bot - top) * ty
}

fn bilerp_rgba(
    [r00, g00, b00, a00]: [f64; 4],
    [r10, g10, b10, a10]: [f64; 4],
    [r01, g01, b01, a01]: [f64; 4],
    [r11, g11, b11, a11]: [f64; 4],
    tx: f64,
    ty: f64,
) -> [f64; 4] {
    [
        lerp_channel(r00, r10, r01, r11, tx, ty),
        lerp_channel(g00, g10, g01, g11, tx, ty),
        lerp_channel(b00, b10, b01, b11, tx, ty),
        lerp_channel(a00, a10, a01, a11, tx, ty),
    ]
}

fn read_fermi2d_surface_linear(
    bus: &mut dyn GpuMemoryBus,
    surface: Fermi2dSurface,
    bpp: u32,
    max_surface_bytes: usize,
    turing_gob_swap: bool,
) -> Result<Vec<u8>, GpuExecError> {
    if surface.layer >= surface.depth {
        return Err(GpuExecError::InvalidSurface(
            "invalid Fermi 2D surface layer",
        ));
    }
    let row_bytes = surface
        .width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("Fermi 2D row_bytes overflow"))?;
    let tight_bytes = u64::from(row_bytes)
        .checked_mul(u64::from(surface.height))
        .ok_or(GpuExecError::InvalidSurface("Fermi 2D tight size overflow"))?;
    let tight_len = check_cap(tight_bytes, max_surface_bytes)?;
    let mut linear = vec![0u8; tight_len];

    match surface.layout {
        Fermi2dSurfaceLayout::Linear { pitch } => {
            if pitch < row_bytes {
                return Err(GpuExecError::InvalidSurface("Fermi 2D pitch < row_bytes"));
            }
            let row_len = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("row_bytes exceeds usize"))?;
            for y in 0..surface.height {
                let va = surface
                    .address
                    .get()
                    .checked_add(u64::from(y).wrapping_mul(u64::from(pitch)))
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: surface.address,
                        len: ByteLen::new(u64::from(row_bytes)),
                    })?;
                let off = usize::try_from(y)
                    .ok()
                    .and_then(|yy| yy.checked_mul(row_len))
                    .ok_or(GpuExecError::InvalidSurface("Fermi 2D row offset overflow"))?;
                let end = off
                    .checked_add(row_len)
                    .ok_or(GpuExecError::InvalidSurface("Fermi 2D row end overflow"))?;
                let dst_row = linear
                    .get_mut(off..end)
                    .ok_or(GpuExecError::InvalidSurface("Fermi 2D linear row OOB"))?;
                bus.read_gpu(GpuVAddr::new(va), dst_row)?;
            }
            Ok(linear)
        }
        Fermi2dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                surface.height,
                surface.depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let tiled_len = check_cap(footprint.get(), max_surface_bytes)?;
            let mut tiled = vec![0u8; tiled_len];
            bus.read_gpu(surface.address, &mut tiled)?;
            unswizzle_subrect_with_gob_swap(
                &mut linear,
                &tiled,
                BlockLinearSubrect {
                    surface: BlockLinearSurfaceDesc {
                        width_bytes: row_bytes,
                        height: surface.height,
                        depth: surface.depth,
                        block_height_log2,
                        block_depth_log2,
                    },
                    origin_x_bytes: 0,
                    origin_y: 0,
                    origin_z: surface.layer,
                    extent_x_bytes: row_bytes,
                    num_lines: surface.height,
                    pitch_linear: row_bytes,
                    reverse_linear_rows: false,
                },
                turing_gob_swap,
            )?;
            Ok(linear)
        }
    }
}

fn write_fermi2d_surface_linear(
    bus: &mut dyn GpuMemoryBus,
    surface: Fermi2dSurface,
    bpp: u32,
    linear: &[u8],
    max_surface_bytes: usize,
    turing_gob_swap: bool,
) -> Result<(), GpuExecError> {
    let row_bytes = surface
        .width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("Fermi 2D row_bytes overflow"))?;
    match surface.layout {
        Fermi2dSurfaceLayout::Linear { pitch } => {
            if pitch < row_bytes {
                return Err(GpuExecError::InvalidSurface("Fermi 2D pitch < row_bytes"));
            }
            let row_len = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("row_bytes exceeds usize"))?;
            for y in 0..surface.height {
                let va = surface
                    .address
                    .get()
                    .checked_add(u64::from(y).wrapping_mul(u64::from(pitch)))
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: surface.address,
                        len: ByteLen::new(u64::from(row_bytes)),
                    })?;
                let off = usize::try_from(y)
                    .ok()
                    .and_then(|yy| yy.checked_mul(row_len))
                    .ok_or(GpuExecError::InvalidSurface("Fermi 2D row offset overflow"))?;
                let end = off
                    .checked_add(row_len)
                    .ok_or(GpuExecError::InvalidSurface("Fermi 2D row end overflow"))?;
                let src_row = linear
                    .get(off..end)
                    .ok_or(GpuExecError::InvalidSurface("Fermi 2D linear row OOB"))?;
                bus.write_gpu(GpuVAddr::new(va), src_row)?;
            }
            Ok(())
        }
        Fermi2dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                surface.height,
                surface.depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let tiled_len = check_cap(footprint.get(), max_surface_bytes)?;
            let mut tiled = vec![0u8; tiled_len];
            bus.read_gpu(surface.address, &mut tiled)?;
            swizzle_subrect_with_gob_swap(
                &mut tiled,
                linear,
                BlockLinearSubrect {
                    surface: BlockLinearSurfaceDesc {
                        width_bytes: row_bytes,
                        height: surface.height,
                        depth: surface.depth,
                        block_height_log2,
                        block_depth_log2,
                    },
                    origin_x_bytes: 0,
                    origin_y: 0,
                    origin_z: surface.layer,
                    extent_x_bytes: row_bytes,
                    num_lines: surface.height,
                    pitch_linear: row_bytes,
                    reverse_linear_rows: false,
                },
                turing_gob_swap,
            )?;
            bus.write_gpu(surface.address, &tiled)
        }
    }
}

fn check_cap(bytes: u64, max_surface_bytes: usize) -> Result<usize, GpuExecError> {
    let len = usize::try_from(bytes).map_err(|_| GpuExecError::LimitExceeded {
        field: "max_surface_bytes",
        actual: usize::MAX,
        limit: max_surface_bytes,
    })?;
    if len > max_surface_bytes {
        return Err(GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: len,
            limit: max_surface_bytes,
        });
    }
    Ok(len)
}

#[inline]
pub(super) const fn evaluate_acquire_word(word: u32, payload: u32, op: SemaphoreAcquireOp) -> bool {
    match op {
        SemaphoreAcquireOp::Equal => word == payload,
        // Signed 32-bit wrap-safe `word >= payload` matching Tegra Host1x/Puller hardware.
        SemaphoreAcquireOp::Gequal => word.wrapping_sub(payload) < 0x8000_0000,
        SemaphoreAcquireOp::Mask => (word & payload) != 0,
    }
}

fn evaluate_semaphore_acquire(
    bus: &mut dyn GpuMemoryBus,
    addr: GpuVAddr,
    payload: u32,
    op: SemaphoreAcquireOp,
) -> Result<bool, GpuExecError> {
    let mut raw = [0u8; 4];
    bus.read_gpu(addr, &mut raw)?;
    let word = u32::from_le_bytes(raw);
    Ok(evaluate_acquire_word(word, payload, op))
}

/// Names a counter that is not implemented by its number in `REPORT_SEMAPHORE_QUERY`.
#[must_use]
pub const fn unimplemented_counter_label(kind: u8) -> &'static str {
    match kind {
        1 => "maxwell3d_report_vertices_generated",
        3 => "maxwell3d_report_primitives_generated",
        4 => "maxwell3d_report_alpha_beta_clocks",
        5 => "maxwell3d_report_vertex_shader_invocations",
        6 | 30 => "maxwell3d_report_streaming_primitives_not_written",
        7 => "maxwell3d_report_geometry_shader_invocations",
        9 => "maxwell3d_report_geometry_shader_primitives",
        10 | 12 | 14 | 16 => "maxwell3d_report_zcull_stats",
        11 => "maxwell3d_report_streaming_primitives_succeeded",
        13 => "maxwell3d_report_streaming_primitives_needed",
        15 | 17 => "maxwell3d_report_clipper",
        18 => "maxwell3d_report_vtg_primitives_out",
        19 => "maxwell3d_report_pixel_shader_invocations",
        26 => "maxwell3d_report_streaming_byte_count",
        27 | 29 | 31 => "maxwell3d_report_tessellation",
        _ => "maxwell3d_report_unknown_counter",
    }
}

fn write_semaphore_release(
    bus: &mut dyn GpuMemoryBus,
    addr: GpuVAddr,
    payload: u32,
    byte_len: ByteLen,
) -> Result<(), GpuExecError> {
    match byte_len.get() {
        4 => bus.write_gpu(addr, &payload.to_le_bytes()),
        16 => {
            let mut report = [0u8; 16];
            report[0..4].copy_from_slice(&payload.to_le_bytes());
            // Bytes [4..8) are zero; bytes [8..16) hold the 64-bit counter of the GPU.
            report[8..16].copy_from_slice(&bus.gpu_ticks().to_le_bytes());
            bus.write_gpu(addr, &report)
        }
        _ => Err(GpuExecError::InvalidSurface(
            "semaphore release byte_len must be 4 or 16",
        )),
    }
}

fn apply_dma_remap(
    src_linear: &[u8],
    dst_linear: &mut [u8],
    line_length_in: u32,
    line_count: u32,
    remap: DmaRemapPayload,
) -> Result<(), GpuExecError> {
    let comp_size = usize::from(remap.control.component_size_bytes);
    let src_comps = usize::from(remap.control.src_component_count);
    let dst_comps = usize::from(remap.control.dst_component_count);
    let src_bpp = comp_size.wrapping_mul(src_comps);
    let dst_bpp = comp_size.wrapping_mul(dst_comps);
    let total_elems = usize::try_from(line_length_in)
        .ok()
        .and_then(|l| l.checked_mul(usize::try_from(line_count).ok()?))
        .ok_or(GpuExecError::InvalidSurface(
            "DMA remap element count overflow",
        ))?;

    let fill_a = remap.const_a.to_le_bytes();
    let fill_b = remap.const_b.to_le_bytes();

    for elem in 0..total_elems {
        let s_base = elem.wrapping_mul(src_bpp);
        let d_base = elem.wrapping_mul(dst_bpp);
        for c in 0..dst_comps {
            let swizzle =
                *remap
                    .control
                    .dst_components
                    .get(c)
                    .ok_or(GpuExecError::InvalidSurface(
                        "DMA remap dst component index",
                    ))?;
            let d_off = d_base.wrapping_add(c.wrapping_mul(comp_size));
            let d_slice = dst_linear
                .get_mut(d_off..d_off.wrapping_add(comp_size))
                .ok_or(GpuExecError::InvalidSurface("DMA remap dst OOB"))?;
            match swizzle {
                DmaRemapSwizzle::SrcX
                | DmaRemapSwizzle::SrcY
                | DmaRemapSwizzle::SrcZ
                | DmaRemapSwizzle::SrcW => {
                    let src_idx = usize::from(swizzle as u8);
                    if src_idx >= src_comps {
                        return Err(GpuExecError::InvalidSurface(
                            "DMA remap source component index out of range",
                        ));
                    }
                    let s_off = s_base.wrapping_add(src_idx.wrapping_mul(comp_size));
                    let s_slice = src_linear
                        .get(s_off..s_off.wrapping_add(comp_size))
                        .ok_or(GpuExecError::InvalidSurface("DMA remap src OOB"))?;
                    d_slice.copy_from_slice(s_slice);
                }
                DmaRemapSwizzle::ConstA => {
                    let src_const = fill_a
                        .get(..comp_size)
                        .ok_or(GpuExecError::InvalidSurface("DMA remap comp_size > 4"))?;
                    d_slice.copy_from_slice(src_const);
                }
                DmaRemapSwizzle::ConstB => {
                    let src_const = fill_b
                        .get(..comp_size)
                        .ok_or(GpuExecError::InvalidSurface("DMA remap comp_size > 4"))?;
                    d_slice.copy_from_slice(src_const);
                }
                DmaRemapSwizzle::NoWrite => {}
            }
        }
    }
    Ok(())
}

fn apply_dma_clear(
    dst_linear: &mut [u8],
    line_length_in: u32,
    line_count: u32,
    remap: DmaRemapPayload,
) -> Result<(), GpuExecError> {
    let comp_size = usize::from(remap.control.component_size_bytes);
    let dst_comps = usize::from(remap.control.dst_component_count);
    let dst_bpp = comp_size.wrapping_mul(dst_comps);
    let total_elems = usize::try_from(line_length_in)
        .ok()
        .and_then(|l| l.checked_mul(usize::try_from(line_count).ok()?))
        .ok_or(GpuExecError::InvalidSurface(
            "DMA clear element count overflow",
        ))?;

    let fill_a = remap.const_a.to_le_bytes();
    let fill_b = remap.const_b.to_le_bytes();

    for elem in 0..total_elems {
        let d_base = elem.wrapping_mul(dst_bpp);
        for c in 0..dst_comps {
            let swizzle =
                *remap
                    .control
                    .dst_components
                    .get(c)
                    .ok_or(GpuExecError::InvalidSurface(
                        "DMA clear dst component index",
                    ))?;
            let d_off = d_base.wrapping_add(c.wrapping_mul(comp_size));
            let d_slice = dst_linear
                .get_mut(d_off..d_off.wrapping_add(comp_size))
                .ok_or(GpuExecError::InvalidSurface("DMA clear dst OOB"))?;
            match swizzle {
                DmaRemapSwizzle::ConstA => {
                    let src_const = fill_a
                        .get(..comp_size)
                        .ok_or(GpuExecError::InvalidSurface("DMA clear comp_size > 4"))?;
                    d_slice.copy_from_slice(src_const);
                }
                DmaRemapSwizzle::ConstB => {
                    let src_const = fill_b
                        .get(..comp_size)
                        .ok_or(GpuExecError::InvalidSurface("DMA clear comp_size > 4"))?;
                    d_slice.copy_from_slice(src_const);
                }
                DmaRemapSwizzle::NoWrite => {}
                DmaRemapSwizzle::SrcX
                | DmaRemapSwizzle::SrcY
                | DmaRemapSwizzle::SrcZ
                | DmaRemapSwizzle::SrcW => {
                    return Err(GpuExecError::InvalidSurface(
                        "DMA clear cannot reference source components",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn sample_pixel_rgba(
    pixels: &[u8],
    stride: usize,
    bpp: usize,
    format: u32,
    x: usize,
    y: usize,
) -> Result<[f64; 4], GpuExecError> {
    let off = y
        .checked_mul(stride)
        .and_then(|r| r.checked_add(x.checked_mul(bpp)?))
        .ok_or(GpuExecError::InvalidSurface("sample offset overflow"))?;
    let end = off
        .checked_add(bpp)
        .ok_or(GpuExecError::InvalidSurface("sample end overflow"))?;
    let px = pixels
        .get(off..end)
        .ok_or(GpuExecError::InvalidSurface("sample pixel out of bounds"))?;
    decode_pixel_rgba(format, px)
}

fn read_u16_le_slice(px: &[u8], off: usize) -> Result<u16, GpuExecError> {
    let arr: [u8; 2] = px
        .get(off..off.wrapping_add(2))
        .and_then(|s| s.try_into().ok())
        .ok_or(GpuExecError::InvalidSurface("u16 pixel slice OOB"))?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le_slice(px: &[u8], off: usize) -> Result<u32, GpuExecError> {
    let arr: [u8; 4] = px
        .get(off..off.wrapping_add(4))
        .and_then(|s| s.try_into().ok())
        .ok_or(GpuExecError::InvalidSurface("u32 pixel slice OOB"))?;
    Ok(u32::from_le_bytes(arr))
}

fn decode_f16_to_f64(bits: u16) -> f64 {
    let sign = u32::from(bits & 0x8000).wrapping_shl(16);
    let exp = u32::from(bits.wrapping_shr(10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros().wrapping_sub(21);
            let new_frac = frac.wrapping_shl(shift) & 0x03FF;
            let new_exp = 113_u32.wrapping_sub(shift);
            sign | new_exp.wrapping_shl(23) | new_frac.wrapping_shl(13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | frac.wrapping_shl(13)
    } else {
        sign | exp.wrapping_add(112).wrapping_shl(23) | frac.wrapping_shl(13)
    };
    f64::from(f32::from_bits(f32_bits))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "IEEE-754 binary32 to binary16 narrowing with explicit range and rounding handling"
)]
fn encode_f64_to_f16(v: f64) -> u16 {
    let bits = (v as f32).to_bits();
    let sign = ((bits.wrapping_shr(16)) & 0x8000) as u16;
    let exp = (bits.wrapping_shr(23) & 0xFF).cast_signed();
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        let payload = if frac != 0 {
            ((frac.wrapping_shr(13)) as u16).max(1)
        } else {
            0
        };
        return sign | 0x7C00 | payload;
    }
    let unbiased = exp.wrapping_sub(127);
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let round_bias = 0x0FFF_u32.wrapping_add((frac.wrapping_shr(13)) & 1);
        let rounded = frac.wrapping_add(round_bias);
        let h_exp = (unbiased.wrapping_add(15) as u32).wrapping_add(rounded.wrapping_shr(23));
        if h_exp >= 31 {
            return sign | 0x7C00;
        }
        let h_frac = (rounded.wrapping_shr(13)) & 0x03FF;
        return sign | ((h_exp.wrapping_shl(10) | h_frac) as u16);
    }
    if unbiased >= -25 {
        let mant = 0x0080_0000_u32 | frac;
        let shift = (-1_i32).wrapping_sub(unbiased) as u32;
        let half = 1_u32.wrapping_shl(shift.wrapping_sub(1));
        let mask = 1_u32.wrapping_shl(shift).wrapping_sub(1);
        let rem = mant & mask;
        let mut q = mant.wrapping_shr(shift);
        if rem > half || (rem == half && (q & 1) != 0) {
            q = q.wrapping_add(1);
        }
        return sign | (q as u16);
    }
    sign
}

fn decode_ufloat_to_f64(raw: u32, mant_bits: u32) -> f64 {
    let mant_mask = 1_u32.wrapping_shl(mant_bits).wrapping_sub(1);
    let exp = raw.wrapping_shr(mant_bits) & 0x1F;
    let frac = raw & mant_mask;
    let shift_to_23 = 23_u32.wrapping_sub(mant_bits);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            0
        } else {
            let lead = frac
                .leading_zeros()
                .wrapping_sub(31_u32.wrapping_sub(mant_bits));
            let new_frac = frac.wrapping_shl(lead) & mant_mask;
            let new_exp = 113_u32.wrapping_sub(lead);
            new_exp.wrapping_shl(23) | new_frac.wrapping_shl(shift_to_23)
        }
    } else if exp == 31 {
        0x7F80_0000 | frac.wrapping_shl(shift_to_23)
    } else {
        exp.wrapping_add(112).wrapping_shl(23) | frac.wrapping_shl(shift_to_23)
    };
    f64::from(f32::from_bits(f32_bits))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "unsigned small-float (11/10-bit) quantization with explicit NaN, negative, and overflow clamping"
)]
fn encode_f64_to_ufloat(v: f64, mant_bits: u32) -> u32 {
    let vf = v as f32;
    let mant_mask = 1_u32.wrapping_shl(mant_bits).wrapping_sub(1);
    if vf.is_nan() {
        return 0x1F_u32.wrapping_shl(mant_bits) | 1_u32.wrapping_shl(mant_bits.wrapping_sub(1));
    }
    if vf <= 0.0 {
        return 0;
    }
    if vf.is_infinite() {
        return 0x1F_u32.wrapping_shl(mant_bits);
    }
    let max_finite = 30_u32.wrapping_shl(mant_bits) | mant_mask;
    let bits = vf.to_bits();
    let exp = (bits.wrapping_shr(23) & 0xFF).cast_signed();
    let frac = bits & 0x007F_FFFF;
    let unbiased = exp.wrapping_sub(127);
    if unbiased > 15 {
        return max_finite;
    }
    let shift_from_23 = 23_u32.wrapping_sub(mant_bits);
    if unbiased >= -14 {
        let half = 1_u32.wrapping_shl(shift_from_23.wrapping_sub(1));
        let round_bias = half
            .wrapping_sub(1)
            .wrapping_add(frac.wrapping_shr(shift_from_23) & 1);
        let rounded = frac.wrapping_add(round_bias);
        let u_exp = (unbiased.wrapping_add(15) as u32).wrapping_add(rounded.wrapping_shr(23));
        if u_exp >= 31 {
            return max_finite;
        }
        let u_frac = rounded.wrapping_shr(shift_from_23) & mant_mask;
        return u_exp.wrapping_shl(mant_bits) | u_frac;
    }
    let min_subnorm_exp = (-14_i32)
        .wrapping_sub(mant_bits.cast_signed())
        .wrapping_sub(1);
    if unbiased >= min_subnorm_exp {
        let mant = 0x0080_0000_u32 | frac;
        let shift = (-14_i32)
            .wrapping_sub(unbiased)
            .wrapping_add(shift_from_23.cast_signed()) as u32;
        if shift < 32 {
            let half = 1_u32.wrapping_shl(shift.wrapping_sub(1));
            let mask = 1_u32.wrapping_shl(shift).wrapping_sub(1);
            let rem = mant & mask;
            let mut q = mant.wrapping_shr(shift);
            if rem > half || (rem == half && (q & 1) != 0) {
                q = q.wrapping_add(1);
            }
            return q;
        }
    }
    0
}

fn decode_snorm_i8(v: i8) -> f64 {
    (f64::from(v) / 127.0).clamp(-1.0, 1.0)
}

fn decode_snorm_i16(v: i16) -> f64 {
    (f64::from(v) / 32767.0).clamp(-1.0, 1.0)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped finite [-1.0, 1.0] signed-normalized integer quantization"
)]
fn quantize_snorm_i8(v: f64) -> u8 {
    ((v.clamp(-1.0, 1.0) * 127.0).round() as i8).cast_unsigned()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped finite [-1.0, 1.0] signed-normalized integer quantization"
)]
fn quantize_snorm_i16(v: f64) -> [u8; 2] {
    ((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped signed integer channel quantization with exact lossless round-trip in f64"
)]
fn quantize_sint_i8(v: f64) -> u8 {
    ((v * 128.0).round().clamp(-128.0, 127.0) as i8).cast_unsigned()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped signed integer channel quantization with exact lossless round-trip in f64"
)]
fn quantize_sint_i16(v: f64) -> [u8; 2] {
    ((v * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped signed integer channel quantization with exact lossless round-trip in f64"
)]
fn quantize_sint_i32(v: f64) -> [u8; 4] {
    ((v * 2_147_483_648.0)
        .round()
        .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32)
        .to_le_bytes()
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped unsigned 32-bit channel quantization with exact lossless round-trip in f64"
)]
fn quantize_unorm_u32(v: f64) -> [u8; 4] {
    ((v.clamp(0.0, 1.0) * 4_294_967_295.0)
        .round()
        .clamp(0.0, 4_294_967_295.0) as u32)
        .to_le_bytes()
}

#[expect(clippy::too_many_lines, reason = "one arm per render target format")]
fn decode_pixel_rgba(format: u32, px: &[u8]) -> Result<[f64; 4], GpuExecError> {
    match format {
        // A8R8G8B8_UNORM (0xCF), A8R8G8B8_SRGB (0xD0): LE bytes [B, G, R, A].
        0xCF | 0xD0 => {
            let [b, g, r, a]: [u8; 4] = px
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("BGRA8 pixel len"))?;
            Ok([
                f64::from(r) / 255.0,
                f64::from(g) / 255.0,
                f64::from(b) / 255.0,
                f64::from(a) / 255.0,
            ])
        }
        // X8R8G8B8_UNORM (0xE6), X8R8G8B8_SRGB (0xE7): LE bytes [B, G, R, X], alpha = 1.0.
        0xE6 | 0xE7 => {
            let [b, g, r, _]: [u8; 4] = px
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("BGRX8 pixel len"))?;
            Ok([
                f64::from(r) / 255.0,
                f64::from(g) / 255.0,
                f64::from(b) / 255.0,
                1.0,
            ])
        }
        // A8B8G8R8_UNORM (0xD5), A8B8G8R8_SRGB (0xD6), A8B8G8R8_UINT (0xD9): LE bytes [R, G, B, A].
        0xD5 | 0xD6 | 0xD9 => {
            let [r, g, b, a]: [u8; 4] = px
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("RGBA8 pixel len"))?;
            Ok([
                f64::from(r) / 255.0,
                f64::from(g) / 255.0,
                f64::from(b) / 255.0,
                f64::from(a) / 255.0,
            ])
        }
        // A8B8G8R8_SNORM (0xD7)
        0xD7 => {
            let [r, g, b, a]: [u8; 4] = px
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("RGBA8_SNORM pixel len"))?;
            Ok([
                decode_snorm_i8(r.cast_signed()),
                decode_snorm_i8(g.cast_signed()),
                decode_snorm_i8(b.cast_signed()),
                decode_snorm_i8(a.cast_signed()),
            ])
        }
        // A8B8G8R8_SINT (0xD8)
        0xD8 => {
            let [r, g, b, a]: [u8; 4] = px
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("RGBA8_SINT pixel len"))?;
            Ok([
                f64::from(r.cast_signed()) / 128.0,
                f64::from(g.cast_signed()) / 128.0,
                f64::from(b.cast_signed()) / 128.0,
                f64::from(a.cast_signed()) / 128.0,
            ])
        }
        // A2B10G10R10_UNORM (0xD1), A2B10G10R10_UINT (0xD2)
        0xD1 | 0xD2 => {
            let packed = read_u32_le_slice(px, 0)?;
            let r = packed & 0x3FF;
            let g = packed.wrapping_shr(10) & 0x3FF;
            let b = packed.wrapping_shr(20) & 0x3FF;
            let a = packed.wrapping_shr(30) & 0x3;
            Ok([
                f64::from(r) / 1023.0,
                f64::from(g) / 1023.0,
                f64::from(b) / 1023.0,
                f64::from(a) / 3.0,
            ])
        }
        // A2R10G10B10_UNORM (0xDF)
        0xDF => {
            let packed = read_u32_le_slice(px, 0)?;
            let b = packed & 0x3FF;
            let g = packed.wrapping_shr(10) & 0x3FF;
            let r = packed.wrapping_shr(20) & 0x3FF;
            let a = packed.wrapping_shr(30) & 0x3;
            Ok([
                f64::from(r) / 1023.0,
                f64::from(g) / 1023.0,
                f64::from(b) / 1023.0,
                f64::from(a) / 3.0,
            ])
        }
        // B10G11R11_FLOAT (0xE0)
        0xE0 => {
            let packed = read_u32_le_slice(px, 0)?;
            let r = decode_ufloat_to_f64(packed & 0x7FF, 6);
            let g = decode_ufloat_to_f64(packed.wrapping_shr(11) & 0x7FF, 6);
            let b = decode_ufloat_to_f64(packed.wrapping_shr(22) & 0x3FF, 5);
            Ok([r, g, b, 1.0])
        }
        // X8B8G8R8_UNORM (0xF9), X8B8G8R8_SRGB (0xFA): LE bytes [R, G, B, X], alpha = 1.0.
        0xF9 | 0xFA => {
            let [r, g, b, _]: [u8; 4] = px
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("RGBX8 pixel len"))?;
            Ok([
                f64::from(r) / 255.0,
                f64::from(g) / 255.0,
                f64::from(b) / 255.0,
                1.0,
            ])
        }
        // R5G6B5_UNORM (0xE8)
        0xE8 => {
            let v = read_u16_le_slice(px, 0)?;
            let r = (v >> 11) & 0x1F;
            let g = (v >> 5) & 0x3F;
            let b = v & 0x1F;
            Ok([
                f64::from(r) / 31.0,
                f64::from(g) / 63.0,
                f64::from(b) / 31.0,
                1.0,
            ])
        }
        // A1R5G5B5_UNORM (0xE9), X1R5G5B5_UNORM (0xF8)
        0xE9 | 0xF8 => {
            let packed = read_u16_le_slice(px, 0)?;
            let alpha = if format == 0xF8 {
                1.0
            } else {
                f64::from((packed >> 15) & 1)
            };
            let red = (packed >> 10) & 0x1F;
            let green = (packed >> 5) & 0x1F;
            let blue = packed & 0x1F;
            Ok([
                f64::from(red) / 31.0,
                f64::from(green) / 31.0,
                f64::from(blue) / 31.0,
                alpha,
            ])
        }
        // R8_UNORM (0xF3), R8_UINT (0xF6)
        0xF3 | 0xF6 => {
            let r = *px
                .first()
                .ok_or(GpuExecError::InvalidSurface("R8 pixel len"))?;
            Ok([f64::from(r) / 255.0, 0.0, 0.0, 1.0])
        }
        // R8_SNORM (0xF4)
        0xF4 => {
            let r = *px
                .first()
                .ok_or(GpuExecError::InvalidSurface("R8_SNORM pixel len"))?;
            Ok([decode_snorm_i8(r.cast_signed()), 0.0, 0.0, 1.0])
        }
        // R8_SINT (0xF5)
        0xF5 => {
            let r = *px
                .first()
                .ok_or(GpuExecError::InvalidSurface("R8_SINT pixel len"))?;
            Ok([f64::from(r.cast_signed()) / 128.0, 0.0, 0.0, 1.0])
        }
        // R8G8_UNORM (0xEA), R8G8_UINT (0xED)
        0xEA | 0xED => {
            let [r, g]: [u8; 2] = px
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("RG8 pixel len"))?;
            Ok([f64::from(r) / 255.0, f64::from(g) / 255.0, 0.0, 1.0])
        }
        // R8G8_SNORM (0xEB)
        0xEB => {
            let [r, g]: [u8; 2] = px
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("RG8_SNORM pixel len"))?;
            Ok([
                decode_snorm_i8(r.cast_signed()),
                decode_snorm_i8(g.cast_signed()),
                0.0,
                1.0,
            ])
        }
        // R8G8_SINT (0xEC)
        0xEC => {
            let [r, g]: [u8; 2] = px
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("RG8_SINT pixel len"))?;
            Ok([
                f64::from(r.cast_signed()) / 128.0,
                f64::from(g.cast_signed()) / 128.0,
                0.0,
                1.0,
            ])
        }
        // R16_UNORM (0xEE), R16_UINT (0xF1)
        0xEE | 0xF1 => {
            let r = read_u16_le_slice(px, 0)?;
            Ok([f64::from(r) / 65535.0, 0.0, 0.0, 1.0])
        }
        // R16_SNORM (0xEF)
        0xEF => {
            let r = read_u16_le_slice(px, 0)?.cast_signed();
            Ok([decode_snorm_i16(r), 0.0, 0.0, 1.0])
        }
        // R16_SINT (0xF0)
        0xF0 => {
            let r = read_u16_le_slice(px, 0)?.cast_signed();
            Ok([f64::from(r) / 32768.0, 0.0, 0.0, 1.0])
        }
        // R16_FLOAT (0xF2)
        0xF2 => {
            let r = decode_f16_to_f64(read_u16_le_slice(px, 0)?);
            Ok([r, 0.0, 0.0, 1.0])
        }
        // R16G16_UNORM (0xDA), R16G16_UINT (0xDD)
        0xDA | 0xDD => {
            let r = read_u16_le_slice(px, 0)?;
            let g = read_u16_le_slice(px, 2)?;
            Ok([f64::from(r) / 65535.0, f64::from(g) / 65535.0, 0.0, 1.0])
        }
        // R16G16_SNORM (0xDB)
        0xDB => {
            let r = read_u16_le_slice(px, 0)?.cast_signed();
            let g = read_u16_le_slice(px, 2)?.cast_signed();
            Ok([decode_snorm_i16(r), decode_snorm_i16(g), 0.0, 1.0])
        }
        // R16G16_SINT (0xDC)
        0xDC => {
            let r = read_u16_le_slice(px, 0)?.cast_signed();
            let g = read_u16_le_slice(px, 2)?.cast_signed();
            Ok([f64::from(r) / 32768.0, f64::from(g) / 32768.0, 0.0, 1.0])
        }
        // R16G16_FLOAT (0xDE)
        0xDE => {
            let r = decode_f16_to_f64(read_u16_le_slice(px, 0)?);
            let g = decode_f16_to_f64(read_u16_le_slice(px, 2)?);
            Ok([r, g, 0.0, 1.0])
        }
        // R16G16B16A16_UNORM (0xC6), R16G16B16A16_UINT (0xC9)
        0xC6 | 0xC9 => {
            let r = read_u16_le_slice(px, 0)?;
            let g = read_u16_le_slice(px, 2)?;
            let b = read_u16_le_slice(px, 4)?;
            let a = read_u16_le_slice(px, 6)?;
            Ok([
                f64::from(r) / 65535.0,
                f64::from(g) / 65535.0,
                f64::from(b) / 65535.0,
                f64::from(a) / 65535.0,
            ])
        }
        // R16G16B16A16_SNORM (0xC7)
        0xC7 => {
            let r = read_u16_le_slice(px, 0)?.cast_signed();
            let g = read_u16_le_slice(px, 2)?.cast_signed();
            let b = read_u16_le_slice(px, 4)?.cast_signed();
            let a = read_u16_le_slice(px, 6)?.cast_signed();
            Ok([
                decode_snorm_i16(r),
                decode_snorm_i16(g),
                decode_snorm_i16(b),
                decode_snorm_i16(a),
            ])
        }
        // R16G16B16A16_SINT (0xC8)
        0xC8 => {
            let r = read_u16_le_slice(px, 0)?.cast_signed();
            let g = read_u16_le_slice(px, 2)?.cast_signed();
            let b = read_u16_le_slice(px, 4)?.cast_signed();
            let a = read_u16_le_slice(px, 6)?.cast_signed();
            Ok([
                f64::from(r) / 32768.0,
                f64::from(g) / 32768.0,
                f64::from(b) / 32768.0,
                f64::from(a) / 32768.0,
            ])
        }
        // R16G16B16A16_FLOAT (0xCA), R16G16B16X16_FLOAT (0xCE)
        0xCA | 0xCE => {
            let r = decode_f16_to_f64(read_u16_le_slice(px, 0)?);
            let g = decode_f16_to_f64(read_u16_le_slice(px, 2)?);
            let b = decode_f16_to_f64(read_u16_le_slice(px, 4)?);
            let a = if format == 0xCE {
                1.0
            } else {
                decode_f16_to_f64(read_u16_le_slice(px, 6)?)
            };
            Ok([r, g, b, a])
        }
        // R32_FLOAT (0xE5)
        0xE5 => {
            let r = f32::from_bits(read_u32_le_slice(px, 0)?);
            Ok([f64::from(r), 0.0, 0.0, 1.0])
        }
        // R32_SINT (0xE3)
        0xE3 => {
            let r = read_u32_le_slice(px, 0)?.cast_signed();
            Ok([f64::from(r) / 2_147_483_648.0, 0.0, 0.0, 1.0])
        }
        // R32_UINT (0xE4)
        0xE4 => {
            let r = read_u32_le_slice(px, 0)?;
            Ok([f64::from(r) / 4_294_967_295.0, 0.0, 0.0, 1.0])
        }
        // R32G32_FLOAT (0xCB)
        0xCB => {
            let r = f32::from_bits(read_u32_le_slice(px, 0)?);
            let g = f32::from_bits(read_u32_le_slice(px, 4)?);
            Ok([f64::from(r), f64::from(g), 0.0, 1.0])
        }
        // R32G32_SINT (0xCC)
        0xCC => {
            let r = read_u32_le_slice(px, 0)?.cast_signed();
            let g = read_u32_le_slice(px, 4)?.cast_signed();
            Ok([
                f64::from(r) / 2_147_483_648.0,
                f64::from(g) / 2_147_483_648.0,
                0.0,
                1.0,
            ])
        }
        // R32G32_UINT (0xCD)
        0xCD => {
            let r = read_u32_le_slice(px, 0)?;
            let g = read_u32_le_slice(px, 4)?;
            Ok([
                f64::from(r) / 4_294_967_295.0,
                f64::from(g) / 4_294_967_295.0,
                0.0,
                1.0,
            ])
        }
        // R32G32B32A32_FLOAT (0xC0), R32G32B32X32_FLOAT (0xC3)
        0xC0 | 0xC3 => {
            let r = f32::from_bits(read_u32_le_slice(px, 0)?);
            let g = f32::from_bits(read_u32_le_slice(px, 4)?);
            let b = f32::from_bits(read_u32_le_slice(px, 8)?);
            let a = if format == 0xC3 {
                1.0
            } else {
                f64::from(f32::from_bits(read_u32_le_slice(px, 12)?))
            };
            Ok([f64::from(r), f64::from(g), f64::from(b), a])
        }
        // R32G32B32A32_SINT (0xC1), R32G32B32X32_SINT (0xC4)
        0xC1 | 0xC4 => {
            let r = read_u32_le_slice(px, 0)?.cast_signed();
            let g = read_u32_le_slice(px, 4)?.cast_signed();
            let b = read_u32_le_slice(px, 8)?.cast_signed();
            let a = if format == 0xC4 {
                1.0
            } else {
                f64::from(read_u32_le_slice(px, 12)?.cast_signed()) / 2_147_483_648.0
            };
            Ok([
                f64::from(r) / 2_147_483_648.0,
                f64::from(g) / 2_147_483_648.0,
                f64::from(b) / 2_147_483_648.0,
                a,
            ])
        }
        // R32G32B32A32_UINT (0xC2), R32G32B32X32_UINT (0xC5)
        0xC2 | 0xC5 => {
            let r = read_u32_le_slice(px, 0)?;
            let g = read_u32_le_slice(px, 4)?;
            let b = read_u32_le_slice(px, 8)?;
            let a = if format == 0xC5 {
                1.0
            } else {
                f64::from(read_u32_le_slice(px, 12)?) / 4_294_967_295.0
            };
            Ok([
                f64::from(r) / 4_294_967_295.0,
                f64::from(g) / 4_294_967_295.0,
                f64::from(b) / 4_294_967_295.0,
                a,
            ])
        }
        _ => Err(GpuExecError::UnsupportedOp {
            op: "fermi2d_format_conversion",
        }),
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped finite [0.0, max] rounded float-to-integer channel quantization"
)]
fn quantize_unorm_u8(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped finite [0.0, 65535.0] rounded float-to-integer channel quantization"
)]
fn quantize_unorm_u16(v: f64) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u16
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped finite [0.0, max] rounded float-to-integer channel quantization"
)]
fn quantize_bits(v: f64, max_val: f64) -> u16 {
    (v.clamp(0.0, 1.0) * max_val).round() as u16
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "single flat match encoding all supported Maxwell RenderTargetFormat codes with explicit f64-to-f32 narrowing"
)]
#[expect(clippy::too_many_lines, reason = "one arm per render target format")]
fn encode_pixel_rgba(format: u32, rgba: [f64; 4], out: &mut [u8]) -> Result<(), GpuExecError> {
    let [r, g, b, a] = rgba;
    match format {
        0xCF | 0xD0 => {
            let bytes = [
                quantize_unorm_u8(b),
                quantize_unorm_u8(g),
                quantize_unorm_u8(r),
                quantize_unorm_u8(a),
            ];
            out.copy_from_slice(&bytes);
            Ok(())
        }
        0xE6 | 0xE7 => {
            let bytes = [
                quantize_unorm_u8(b),
                quantize_unorm_u8(g),
                quantize_unorm_u8(r),
                0xFF,
            ];
            out.copy_from_slice(&bytes);
            Ok(())
        }
        0xD5 | 0xD6 | 0xD9 => {
            let bytes = [
                quantize_unorm_u8(r),
                quantize_unorm_u8(g),
                quantize_unorm_u8(b),
                quantize_unorm_u8(a),
            ];
            out.copy_from_slice(&bytes);
            Ok(())
        }
        0xD7 => {
            let bytes = [
                quantize_snorm_i8(r),
                quantize_snorm_i8(g),
                quantize_snorm_i8(b),
                quantize_snorm_i8(a),
            ];
            out.copy_from_slice(&bytes);
            Ok(())
        }
        0xD8 => {
            let bytes = [
                quantize_sint_i8(r),
                quantize_sint_i8(g),
                quantize_sint_i8(b),
                quantize_sint_i8(a),
            ];
            out.copy_from_slice(&bytes);
            Ok(())
        }
        0xD1 | 0xD2 => {
            let rv = u32::from(quantize_bits(r, 1023.0));
            let gv = u32::from(quantize_bits(g, 1023.0));
            let bv = u32::from(quantize_bits(b, 1023.0));
            let av = u32::from(quantize_bits(a, 3.0));
            let packed = rv | gv.wrapping_shl(10) | bv.wrapping_shl(20) | av.wrapping_shl(30);
            out.copy_from_slice(&packed.to_le_bytes());
            Ok(())
        }
        0xDF => {
            let bv = u32::from(quantize_bits(b, 1023.0));
            let gv = u32::from(quantize_bits(g, 1023.0));
            let rv = u32::from(quantize_bits(r, 1023.0));
            let av = u32::from(quantize_bits(a, 3.0));
            let packed = bv | gv.wrapping_shl(10) | rv.wrapping_shl(20) | av.wrapping_shl(30);
            out.copy_from_slice(&packed.to_le_bytes());
            Ok(())
        }
        0xE0 => {
            let rv = encode_f64_to_ufloat(r, 6);
            let gv = encode_f64_to_ufloat(g, 6);
            let bv = encode_f64_to_ufloat(b, 5);
            let packed = rv | gv.wrapping_shl(11) | bv.wrapping_shl(22);
            out.copy_from_slice(&packed.to_le_bytes());
            Ok(())
        }
        0xF9 | 0xFA => {
            let bytes = [
                quantize_unorm_u8(r),
                quantize_unorm_u8(g),
                quantize_unorm_u8(b),
                0xFF,
            ];
            out.copy_from_slice(&bytes);
            Ok(())
        }
        0xE8 => {
            let rv = quantize_bits(r, 31.0);
            let gv = quantize_bits(g, 63.0);
            let bv = quantize_bits(b, 31.0);
            let packed = (rv << 11).wrapping_add(gv << 5).wrapping_add(bv);
            out.copy_from_slice(&packed.to_le_bytes());
            Ok(())
        }
        0xE9 | 0xF8 => {
            let av = u16::from(format == 0xF8 || a >= 0.5);
            let rv = quantize_bits(r, 31.0);
            let gv = quantize_bits(g, 31.0);
            let bv = quantize_bits(b, 31.0);
            let packed = (av << 15)
                .wrapping_add(rv << 10)
                .wrapping_add(gv << 5)
                .wrapping_add(bv);
            out.copy_from_slice(&packed.to_le_bytes());
            Ok(())
        }
        0xF3 | 0xF6 => {
            out.copy_from_slice(&[quantize_unorm_u8(r)]);
            Ok(())
        }
        0xF4 => {
            out.copy_from_slice(&[quantize_snorm_i8(r)]);
            Ok(())
        }
        0xF5 => {
            out.copy_from_slice(&[quantize_sint_i8(r)]);
            Ok(())
        }
        0xEA | 0xED => {
            out.copy_from_slice(&[quantize_unorm_u8(r), quantize_unorm_u8(g)]);
            Ok(())
        }
        0xEB => {
            out.copy_from_slice(&[quantize_snorm_i8(r), quantize_snorm_i8(g)]);
            Ok(())
        }
        0xEC => {
            out.copy_from_slice(&[quantize_sint_i8(r), quantize_sint_i8(g)]);
            Ok(())
        }
        0xEE | 0xF1 => {
            out.copy_from_slice(&quantize_unorm_u16(r).to_le_bytes());
            Ok(())
        }
        0xEF => {
            out.copy_from_slice(&quantize_snorm_i16(r));
            Ok(())
        }
        0xF0 => {
            out.copy_from_slice(&quantize_sint_i16(r));
            Ok(())
        }
        0xF2 => {
            out.copy_from_slice(&encode_f64_to_f16(r).to_le_bytes());
            Ok(())
        }
        0xDA | 0xDD => {
            let mut buf = [0u8; 4];
            buf[0..2].copy_from_slice(&quantize_unorm_u16(r).to_le_bytes());
            buf[2..4].copy_from_slice(&quantize_unorm_u16(g).to_le_bytes());
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xDB => {
            let mut buf = [0u8; 4];
            buf[0..2].copy_from_slice(&quantize_snorm_i16(r));
            buf[2..4].copy_from_slice(&quantize_snorm_i16(g));
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xDC => {
            let mut buf = [0u8; 4];
            buf[0..2].copy_from_slice(&quantize_sint_i16(r));
            buf[2..4].copy_from_slice(&quantize_sint_i16(g));
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xDE => {
            let mut buf = [0u8; 4];
            buf[0..2].copy_from_slice(&encode_f64_to_f16(r).to_le_bytes());
            buf[2..4].copy_from_slice(&encode_f64_to_f16(g).to_le_bytes());
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xC6 | 0xC9 => {
            let mut buf = [0u8; 8];
            buf[0..2].copy_from_slice(&quantize_unorm_u16(r).to_le_bytes());
            buf[2..4].copy_from_slice(&quantize_unorm_u16(g).to_le_bytes());
            buf[4..6].copy_from_slice(&quantize_unorm_u16(b).to_le_bytes());
            buf[6..8].copy_from_slice(&quantize_unorm_u16(a).to_le_bytes());
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xC7 => {
            let mut buf = [0u8; 8];
            buf[0..2].copy_from_slice(&quantize_snorm_i16(r));
            buf[2..4].copy_from_slice(&quantize_snorm_i16(g));
            buf[4..6].copy_from_slice(&quantize_snorm_i16(b));
            buf[6..8].copy_from_slice(&quantize_snorm_i16(a));
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xC8 => {
            let mut buf = [0u8; 8];
            buf[0..2].copy_from_slice(&quantize_sint_i16(r));
            buf[2..4].copy_from_slice(&quantize_sint_i16(g));
            buf[4..6].copy_from_slice(&quantize_sint_i16(b));
            buf[6..8].copy_from_slice(&quantize_sint_i16(a));
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xCA | 0xCE => {
            let mut buf = [0u8; 8];
            buf[0..2].copy_from_slice(&encode_f64_to_f16(r).to_le_bytes());
            buf[2..4].copy_from_slice(&encode_f64_to_f16(g).to_le_bytes());
            buf[4..6].copy_from_slice(&encode_f64_to_f16(b).to_le_bytes());
            let av = if format == 0xCE { 1.0 } else { a };
            buf[6..8].copy_from_slice(&encode_f64_to_f16(av).to_le_bytes());
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xE5 => {
            out.copy_from_slice(&(r as f32).to_bits().to_le_bytes());
            Ok(())
        }
        0xE3 => {
            out.copy_from_slice(&quantize_sint_i32(r));
            Ok(())
        }
        0xE4 => {
            out.copy_from_slice(&quantize_unorm_u32(r));
            Ok(())
        }
        0xCB => {
            let mut buf = [0u8; 8];
            buf[0..4].copy_from_slice(&(r as f32).to_bits().to_le_bytes());
            buf[4..8].copy_from_slice(&(g as f32).to_bits().to_le_bytes());
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xCC => {
            let mut buf = [0u8; 8];
            buf[0..4].copy_from_slice(&quantize_sint_i32(r));
            buf[4..8].copy_from_slice(&quantize_sint_i32(g));
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xCD => {
            let mut buf = [0u8; 8];
            buf[0..4].copy_from_slice(&quantize_unorm_u32(r));
            buf[4..8].copy_from_slice(&quantize_unorm_u32(g));
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xC0 | 0xC3 => {
            let mut buf = [0u8; 16];
            buf[0..4].copy_from_slice(&(r as f32).to_bits().to_le_bytes());
            buf[4..8].copy_from_slice(&(g as f32).to_bits().to_le_bytes());
            buf[8..12].copy_from_slice(&(b as f32).to_bits().to_le_bytes());
            let av = if format == 0xC3 { 1.0_f32 } else { a as f32 };
            buf[12..16].copy_from_slice(&av.to_bits().to_le_bytes());
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xC1 | 0xC4 => {
            let mut buf = [0u8; 16];
            buf[0..4].copy_from_slice(&quantize_sint_i32(r));
            buf[4..8].copy_from_slice(&quantize_sint_i32(g));
            buf[8..12].copy_from_slice(&quantize_sint_i32(b));
            let av = if format == 0xC4 {
                i32::MAX.to_le_bytes()
            } else {
                quantize_sint_i32(a)
            };
            buf[12..16].copy_from_slice(&av);
            out.copy_from_slice(&buf);
            Ok(())
        }
        0xC2 | 0xC5 => {
            let mut buf = [0u8; 16];
            buf[0..4].copy_from_slice(&quantize_unorm_u32(r));
            buf[4..8].copy_from_slice(&quantize_unorm_u32(g));
            buf[8..12].copy_from_slice(&quantize_unorm_u32(b));
            let av = if format == 0xC5 {
                u32::MAX.to_le_bytes()
            } else {
                quantize_unorm_u32(a)
            };
            buf[12..16].copy_from_slice(&av);
            out.copy_from_slice(&buf);
            Ok(())
        }
        _ => Err(GpuExecError::UnsupportedOp {
            op: "fermi2d_format_conversion",
        }),
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "unit tests assert invariants directly on small synthetic fixtures"
)]
mod tests {
    use std::collections::BTreeMap;

    use viberden_hw_spec::maxwell::{
        GpfifoEntry, MaxwellEngineClass, MethodHeader, SubmissionMode, dma_reg, i2m_reg,
        puller_method,
    };
    use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WordCount, WorkSeq};

    use super::{
        BlockLinearSubrect, BlockLinearSurfaceDesc, FIXED_32_32_ONE, GpuExecError, GpuExecLimits,
        GpuMemoryBus, GpuMemoryReader, MaxwellChannelExecutor, SignedBlitRect, SignedPitchedCopy,
        SubmitStats, block_linear_byte_offset, execute_blit2d_rect, execute_pitched_copy_signed,
        swizzle_subrect, unswizzle_subrect,
    };
    use crate::maxwell::{
        Fermi2dFilter, Fermi2dSurface, Fermi2dSurfaceLayout, InlineCbufBatch,
        block_linear_footprint_bytes, fermi2d_reg, maxwell3d_reg,
    };

    struct MockGpuBus {
        regions: Vec<(u64, Vec<u8>)>,
        syncpoints: BTreeMap<u32, u32>,
        gpu_ticks: u64,
        read_addrs: Vec<u64>,
    }

    impl MockGpuBus {
        fn new(gpu_ticks: u64) -> Self {
            Self {
                regions: Vec::new(),
                syncpoints: BTreeMap::new(),
                gpu_ticks,
                read_addrs: Vec::new(),
            }
        }

        fn map_region(&mut self, base: u64, size: usize) {
            self.regions.push((base, vec![0u8; size]));
        }

        fn write_words(&mut self, base: u64, words: &[u32]) {
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            self.write_gpu(GpuVAddr::new(base), &bytes).unwrap();
        }

        fn read_vec(&mut self, base: u64, len: usize) -> Vec<u8> {
            let mut out = vec![0u8; len];
            self.read_gpu(GpuVAddr::new(base), &mut out).unwrap();
            out
        }
    }

    #[test]
    fn a_constant_batch_of_any_size_is_written_whole() {
        use super::{MAX_PENDING_CBUF_RUNS, flush_cbuf_batch_to_bus};
        let mut sink = crate::maxwell::FailClosed3dSink;
        for count in 0..=MAX_PENDING_CBUF_RUNS {
            let mut bus = MockGpuBus::new(0);
            bus.map_region(0x1000, 0x1000);
            let mut batch = InlineCbufBatch::default();
            for run in 0..count {
                batch.runs.push((0x1000 + run as u64 * 8, run * 4, 4));
                batch.bytes.extend_from_slice(&[run as u8 + 1; 4]);
            }
            flush_cbuf_batch_to_bus(&batch, &mut bus, &mut sink).unwrap();
            let written = bus.read_vec(0x1000, MAX_PENDING_CBUF_RUNS * 8);
            for (run, bytes) in written.chunks(8).enumerate() {
                let value = if run < count { run as u8 + 1 } else { 0 };
                assert_eq!(bytes, [value, value, value, value, 0, 0, 0, 0]);
            }
        }
    }

    #[test]
    fn dma_holes_preserve_mapped_neighbors_and_count_only_missing_bytes() {
        use super::{dma_read, dma_write};
        let mut bus = MockGpuBus::new(0);
        bus.map_region(0x1000, 0x1000);
        bus.map_region(0x3000, 0x1000);
        let mut stats = SubmitStats::default();
        let va = GpuVAddr::new(0x1ffe);
        let mut buf = vec![17; 0x1004];
        dma_write(&mut bus, &mut stats, va, &buf).unwrap();
        assert_eq!(bus.read_vec(0x1ffe, 2), [17; 2]);
        assert_eq!(bus.read_vec(0x3000, 2), [17; 2]);
        dma_read(&mut bus, &mut stats, va, &mut buf).unwrap();
        assert_eq!(&buf[..2], &[17; 2]);
        assert_eq!(&buf[2..0x1002], &[0; 4096]);
        assert_eq!(&buf[0x1002..], &[17; 2]);
        assert_eq!(stats.dma_hole_bytes, 8192);
        assert!(bus.read_gpu(GpuVAddr::new(0x2000), &mut buf[..1]).is_err());
    }

    impl GpuMemoryReader for MockGpuBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let addr = gpu_va.get();
            self.read_addrs.push(addr);
            let end = addr
                .checked_add(dst.len() as u64)
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(dst.len() as u64),
                })?;
            for (base, buf) in &self.regions {
                let reg_end = *base + buf.len() as u64;
                if addr >= *base && end <= reg_end {
                    let off = (addr - *base) as usize;
                    dst.copy_from_slice(&buf[off..off + dst.len()]);
                    return Ok(());
                }
            }
            Err(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(dst.len() as u64),
            })
        }
    }

    impl GpuMemoryBus for MockGpuBus {
        fn dma_segment(&self, va: GpuVAddr, len: usize) -> Option<(usize, bool)> {
            let mut n = len;
            for (base, bytes) in &self.regions {
                if *base > va.get() {
                    n = n.min((*base - va.get()) as usize);
                } else if va.get() - base < bytes.len() as u64 {
                    return Some((len.min(bytes.len() - (va.get() - base) as usize), true));
                }
            }
            Some((n, false))
        }

        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            let addr = gpu_va.get();
            let end = addr
                .checked_add(src.len() as u64)
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(src.len() as u64),
                })?;
            for (base, buf) in &mut self.regions {
                let reg_end = *base + buf.len() as u64;
                if addr >= *base && end <= reg_end {
                    let off = (addr - *base) as usize;
                    buf[off..off + src.len()].copy_from_slice(src);
                    return Ok(());
                }
            }
            Err(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(src.len() as u64),
            })
        }

        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            let entry = self.syncpoints.entry(id).or_insert(0);
            *entry = entry.wrapping_add(1);
            Ok(())
        }

        fn gpu_ticks(&self) -> u64 {
            self.gpu_ticks
        }
    }

    fn hdr(mode: SubmissionMode, subch: u8, method: u16, arg: u16) -> u32 {
        MethodHeader {
            mode,
            subchannel: subch,
            method,
            arg_or_count: arg,
        }
        .encode()
        .unwrap()
    }

    fn test_channel() -> ChannelHandle {
        ChannelHandle::from_raw_parts(0, 1).unwrap()
    }

    fn push_one(words: &mut Vec<u32>, subch: u8, method: u16, val: u32) {
        words.push(hdr(SubmissionMode::Increasing, subch, method, 1));
        words.push(val);
    }

    fn make_gpfifo_entry(addr: u64, word_count: usize) -> u64 {
        GpfifoEntry {
            addr: GpuVAddr::new(addr),
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::new(word_count as u64),
            sync: false,
        }
        .encode()
        .unwrap()
    }

    #[test]
    fn gpfifo_i2m_upload_linear_and_block_linear_plus_syncpoint_and_semaphore() {
        let mut bus = MockGpuBus::new(0x0123_4567_89AB_CDEF);
        let pb_va = 0x10_0000u64;
        let lin_va = 0x20_0000u64;
        let bl_va = 0x30_0000u64;
        let sem4_va = 0x40_0000u64;
        let sem16_va = 0x40_1000u64;
        bus.map_region(pb_va, 0x4000);
        bus.map_region(lin_va, 0x1000);
        bus.map_region(bl_va, 0x4000);
        bus.map_region(sem4_va, 0x2000);

        let mut words = Vec::new();
        // Bind subch 3 = I2M (0xA140).
        push_one(
            &mut words,
            3,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::KeplerInlineToMemory as u32,
        );
        // Linear I2M upload: 2 lines x 8 bytes, pitch = 16 bytes.
        push_one(&mut words, 3, i2m_reg::LINE_LENGTH_IN, 8);
        push_one(&mut words, 3, i2m_reg::LINE_COUNT, 2);
        push_one(&mut words, 3, i2m_reg::DST_ADDR_HIGH, 0);
        push_one(&mut words, 3, i2m_reg::DST_ADDR_LOW, lin_va as u32);
        push_one(&mut words, 3, i2m_reg::DST_PITCH, 16);
        push_one(&mut words, 3, i2m_reg::LAUNCH_EXEC, 1); // bit 0 = linear
        words.push(hdr(
            SubmissionMode::NonIncreasing,
            3,
            i2m_reg::LOAD_INLINE_DATA,
            4,
        ));
        words.extend_from_slice(&[0x0403_0201, 0x0807_0605, 0x1413_1211, 0x1817_1615]);

        // Block-linear I2M upload: 64 bytes wide x 8 rows, bh=0, bd=0, 1 line of 4 bytes at (4, 1).
        push_one(&mut words, 3, i2m_reg::LINE_LENGTH_IN, 4);
        push_one(&mut words, 3, i2m_reg::LINE_COUNT, 1);
        push_one(&mut words, 3, i2m_reg::DST_ADDR_HIGH, 0);
        push_one(&mut words, 3, i2m_reg::DST_ADDR_LOW, bl_va as u32);
        push_one(&mut words, 3, i2m_reg::DST_BLOCK_SIZE, 0);
        push_one(&mut words, 3, i2m_reg::DST_WIDTH, 64);
        push_one(&mut words, 3, i2m_reg::DST_HEIGHT, 8);
        push_one(&mut words, 3, i2m_reg::DST_DEPTH, 1);
        push_one(&mut words, 3, i2m_reg::DST_LAYER, 0);
        push_one(&mut words, 3, i2m_reg::DST_X, 4);
        push_one(&mut words, 3, i2m_reg::DST_Y, 1);
        push_one(&mut words, 3, i2m_reg::LAUNCH_EXEC, 0); // block-linear
        push_one(&mut words, 3, i2m_reg::LOAD_INLINE_DATA, 0xDEAD_BEEF);

        // 4-byte semaphore release (op=2 release, size=1 four-byte short).
        push_one(&mut words, 0, puller_method::SEMAPHORE_ADDRESS_HIGH, 0);
        push_one(
            &mut words,
            0,
            puller_method::SEMAPHORE_ADDRESS_LOW,
            sem4_va as u32,
        );
        push_one(
            &mut words,
            0,
            puller_method::SEMAPHORE_SEQUENCE,
            0xCAFE_1234,
        );
        push_one(
            &mut words,
            0,
            puller_method::SEMAPHORE_TRIGGER,
            2 | (1 << 24),
        );

        // 16-byte semaphore release (op=2 release, size=0 sixteen-byte long).
        push_one(
            &mut words,
            0,
            puller_method::SEMAPHORE_ADDRESS_LOW,
            sem16_va as u32,
        );
        push_one(
            &mut words,
            0,
            puller_method::SEMAPHORE_SEQUENCE,
            0xBEEF_5678,
        );
        push_one(&mut words, 0, puller_method::SEMAPHORE_TRIGGER, 2);

        // Syncpoint increment id=7 (bit 0 = 1 increment, bits [8..32) = id).
        push_one(&mut words, 0, puller_method::SYNCPOINT_PAYLOAD, 0);
        push_one(&mut words, 0, puller_method::SYNCPOINT_ACTION, 1 | (7 << 8));

        bus.write_words(pb_va, &words);
        let entry = make_gpfifo_entry(pb_va, words.len());

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let stats = exec
            .submit_gpfifo(WorkSeq::new(1), &[entry], &mut bus)
            .unwrap();

        assert_eq!(stats.gpfifo_entries, 1);
        assert_eq!(stats.pushbuffer_words, words.len() as u64);
        assert_eq!(stats.i2m_uploads, 2);
        assert_eq!(stats.semaphore_releases, 2);
        assert_eq!(stats.syncpoint_increments, 1);
        assert_eq!(bus.syncpoints.get(&7), Some(&1));

        // Verify linear I2M rows at pitch=16.
        let lin_mem = bus.read_vec(lin_va, 32);
        assert_eq!(&lin_mem[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&lin_mem[8..16], &[0; 8]);
        assert_eq!(
            &lin_mem[16..24],
            &[0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18]
        );

        // Verify block-linear I2M pixel at (x=4, y=1, z=0) inside 64x8 GOB.
        let bl_mem = bus.read_vec(bl_va, 512);
        let off = block_linear_byte_offset(
            BlockLinearSurfaceDesc {
                width_bytes: 64,
                height: 8,
                depth: 1,
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            4,
            1,
            0,
        )
        .unwrap();
        assert_eq!(&bl_mem[off..off + 4], &0xDEAD_BEEFu32.to_le_bytes());

        // Verify 4B and 16B semaphore releases.
        assert_eq!(bus.read_vec(sem4_va, 4), 0xCAFE_1234u32.to_le_bytes());
        let s16 = bus.read_vec(sem16_va, 16);
        assert_eq!(&s16[0..4], &0xBEEF_5678u32.to_le_bytes());
        assert_eq!(&s16[4..8], &0u32.to_le_bytes());
        assert_eq!(&s16[8..16], &0x0123_4567_89AB_CDEFu64.to_le_bytes());
    }

    #[test]
    fn dma_copy_linear_pitched_block_linear_3d_remap_clear_and_query() {
        let mut bus = MockGpuBus::new(0x9988_7766_5544_3322);
        let pb_va = 0x10_0000u64;
        let src_va = 0x20_0000u64;
        let bl_va = 0x30_0000u64;
        let dst_va = 0x40_0000u64;
        let clr_va = 0x50_0000u64;
        let qry_va = 0x60_0000u64;
        bus.map_region(pb_va, 0x4000);
        bus.map_region(src_va, 0x4000);
        bus.map_region(bl_va, 0x1_0000);
        bus.map_region(dst_va, 0x4000);
        bus.map_region(clr_va, 0x1000);
        bus.map_region(qry_va, 0x1000);

        // Seed 4 rows x 8 bytes (2 RGBA pixels/row) at src_va with pitch 16.
        for row in 0u32..4 {
            let mut line = [0u8; 8];
            for (col, slot) in line.iter_mut().enumerate() {
                *slot = (row * 16 + col as u32) as u8;
            }
            bus.write_gpu(GpuVAddr::new(src_va + u64::from(row) * 16), &line)
                .unwrap();
        }
        // Pre-seed clr_va with 0xAA to verify NoWrite preserves existing channel bytes.
        bus.write_gpu(GpuVAddr::new(clr_va), &[0xAA; 16]).unwrap();

        let mut words = Vec::new();
        push_one(
            &mut words,
            4,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::MaxwellDma as u32,
        );

        // 1. Pitch -> BlockLinear (3D volume depth=4, target layer=2, bh=0, bd=1).
        push_one(&mut words, 4, dma_reg::OFFSET_IN_HIGH, 0);
        push_one(&mut words, 4, dma_reg::OFFSET_IN_LOW, src_va as u32);
        push_one(&mut words, 4, dma_reg::OFFSET_OUT_HIGH, 0);
        push_one(&mut words, 4, dma_reg::OFFSET_OUT_LOW, bl_va as u32);
        push_one(&mut words, 4, dma_reg::PITCH_IN, 16);
        push_one(&mut words, 4, dma_reg::LINE_LENGTH_IN, 8);
        push_one(&mut words, 4, dma_reg::LINE_COUNT, 4);
        push_one(&mut words, 4, dma_reg::DST_BLOCK_SIZE, 1 << 8); // bd=1
        push_one(&mut words, 4, dma_reg::DST_WIDTH, 64);
        push_one(&mut words, 4, dma_reg::DST_HEIGHT, 8);
        push_one(&mut words, 4, dma_reg::DST_DEPTH, 4);
        push_one(&mut words, 4, dma_reg::DST_LAYER, 2);
        push_one(&mut words, 4, dma_reg::DST_ORIGIN, (2 << 16) | 8); // origin_x=8, origin_y=2
        // LAUNCH_DMA: transfer=NonPipelined(2), multi_line=1 (bit 9), src_pitch=1 (bit 7), dst_bl=0 (bit 8).
        push_one(&mut words, 4, dma_reg::LAUNCH_DMA, 2 | (1 << 7) | (1 << 9));

        // 2. BlockLinear -> Pitch with component remap (swap X/Z + ConstA for W, 1B components, 4->4).
        // dst_x=SrcZ(2), dst_y=SrcY(1), dst_z=SrcX(0), dst_w=ConstA(4), comp_size=0(1B), src=3(4), dst=3(4).
        let remap_word = 2 | (1 << 4) | (4 << 12) | (3 << 20) | (3 << 24);
        push_one(&mut words, 4, dma_reg::OFFSET_IN_LOW, bl_va as u32);
        push_one(&mut words, 4, dma_reg::OFFSET_OUT_LOW, dst_va as u32);
        push_one(&mut words, 4, dma_reg::PITCH_OUT, 16);
        push_one(&mut words, 4, dma_reg::LINE_LENGTH_IN, 2); // 2 elements x 4B = 8B
        push_one(&mut words, 4, dma_reg::LINE_COUNT, 4);
        push_one(&mut words, 4, dma_reg::SRC_BLOCK_SIZE, 1 << 8);
        push_one(&mut words, 4, dma_reg::SRC_WIDTH, 16); // 16 elements x 4B = 64B
        push_one(&mut words, 4, dma_reg::SRC_HEIGHT, 8);
        push_one(&mut words, 4, dma_reg::SRC_DEPTH, 4);
        push_one(&mut words, 4, dma_reg::SRC_LAYER, 2);
        push_one(&mut words, 4, dma_reg::SRC_ORIGIN, (2 << 16) | 2); // x=2 elems (8B), y=2
        push_one(&mut words, 4, dma_reg::REMAP_CONST_A, 0xFF);
        push_one(&mut words, 4, dma_reg::REMAP_COMPONENTS, remap_word);
        // src_bl=0, dst_pitch=1 (bit 8), multi_line=1 (bit 9), remap_enable=1 (bit 10).
        push_one(
            &mut words,
            4,
            dma_reg::LAUNCH_DMA,
            2 | (1 << 8) | (1 << 9) | (1 << 10),
        );

        // 3. DMA constant-fill clear (ConstA, NoWrite, ConstB, ConstA) + 16-byte query report.
        // dst_x=ConstA(4), dst_y=NoWrite(6), dst_z=ConstB(5), dst_w=ConstA(4), 1B, 4 comps.
        let clear_remap = 4 | (6 << 4) | (5 << 8) | (4 << 12) | (3 << 20) | (3 << 24);
        push_one(&mut words, 4, dma_reg::OFFSET_OUT_LOW, clr_va as u32);
        push_one(&mut words, 4, dma_reg::LINE_LENGTH_IN, 4); // 4 elements x 4B = 16B
        push_one(&mut words, 4, dma_reg::LINE_COUNT, 1);
        push_one(&mut words, 4, dma_reg::REMAP_CONST_A, 0x11);
        push_one(&mut words, 4, dma_reg::REMAP_CONST_B, 0x22);
        push_one(&mut words, 4, dma_reg::REMAP_COMPONENTS, clear_remap);
        push_one(&mut words, 4, dma_reg::SEMAPHORE_ADDR_HIGH, 0);
        push_one(&mut words, 4, dma_reg::SEMAPHORE_ADDR_LOW, qry_va as u32);
        push_one(&mut words, 4, dma_reg::SEMAPHORE_PAYLOAD, 0x4242_0001);
        // transfer=2, sem=ReleaseFourWord(2 << 3), remap=1 (bit 10), multi_line=0.
        push_one(&mut words, 4, dma_reg::LAUNCH_DMA, 2 | (2 << 3) | (1 << 10));

        bus.write_words(pb_va, &words);
        let entry = make_gpfifo_entry(pb_va, words.len());
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let stats = exec
            .submit_gpfifo(WorkSeq::new(1), &[entry], &mut bus)
            .unwrap();

        assert_eq!(stats.dma_copies, 2);
        assert_eq!(stats.dma_clears, 1);
        assert_eq!(stats.semaphore_releases, 1);

        // Check remapped rows at dst_va (each 4B pixel [r,g,b,a] -> [b,g,r,0xFF]).
        for row in 0u32..4 {
            let got = bus.read_vec(dst_va + u64::from(row) * 16, 8);
            let b0 = (row * 16) as u8;
            assert_eq!(
                got,
                vec![b0 + 2, b0 + 1, b0, 0xFF, b0 + 6, b0 + 5, b0 + 4, 0xFF]
            );
        }

        // Check DMA clear preserved byte 1 (0xAA) via NoWrite and filled ConstA/ConstB.
        let cleared = bus.read_vec(clr_va, 16);
        assert_eq!(
            cleared,
            vec![
                0x11, 0xAA, 0x22, 0x11, 0x11, 0xAA, 0x22, 0x11, 0x11, 0xAA, 0x22, 0x11, 0x11, 0xAA,
                0x22, 0x11
            ]
        );

        // Check 16B DMA query report.
        let qry = bus.read_vec(qry_va, 16);
        assert_eq!(&qry[0..4], &0x4242_0001u32.to_le_bytes());
        assert_eq!(&qry[8..16], &0x9988_7766_5544_3322u64.to_le_bytes());
    }

    #[test]
    fn inverted_pitch_dma_copy_and_reverse_row_block_linear_roundtrip() {
        let mut bus = MockGpuBus::new(0);
        let src_base = 0x10_0000u64;
        let dst_base = 0x20_0000u64;
        bus.map_region(src_base, 0x1000);
        bus.map_region(dst_base, 0x1000);

        // 3 rows of 4 bytes at pitch 16: row 0 = [1..4], row 1 = [5..8], row 2 = [9..12].
        bus.write_gpu(GpuVAddr::new(src_base), &[1, 2, 3, 4])
            .unwrap();
        bus.write_gpu(GpuVAddr::new(src_base + 16), &[5, 6, 7, 8])
            .unwrap();
        bus.write_gpu(GpuVAddr::new(src_base + 32), &[9, 10, 11, 12])
            .unwrap();

        // Copy with negative pitch_out = -16 starting from dst_base + 32 (flips vertically).
        execute_pitched_copy_signed(
            &mut bus,
            SignedPitchedCopy {
                src_va: GpuVAddr::new(src_base),
                dst_va: GpuVAddr::new(dst_base + 32),
                pitch_in: 16,
                pitch_out: -16,
                line_length_bytes: 4,
                line_count: 3,
            },
            1024,
        )
        .unwrap();

        assert_eq!(bus.read_vec(dst_base, 4), vec![9, 10, 11, 12]);
        assert_eq!(bus.read_vec(dst_base + 16, 4), vec![5, 6, 7, 8]);
        assert_eq!(bus.read_vec(dst_base + 32, 4), vec![1, 2, 3, 4]);

        // Block-linear swizzle with reverse_linear_rows=true and origin_z=1 on depth=2 volume.
        let surf = BlockLinearSurfaceDesc {
            width_bytes: 64,
            height: 8,
            depth: 2,
            block_height_log2: 0,
            block_depth_log2: 1,
        };
        let footprint = block_linear_footprint_bytes(64, 8, 2, 0, 1).unwrap().get() as usize;
        let mut tiled = vec![0u8; footprint];
        let src_lin = vec![
            10, 11, 12, 13, // row 0 (written to y=2 when reversed)
            20, 21, 22, 23, // row 1 (written to y=1)
            30, 31, 32, 33, // row 2 (written to y=0)
        ];
        swizzle_subrect(
            &mut tiled,
            &src_lin,
            BlockLinearSubrect {
                surface: surf,
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 1,
                extent_x_bytes: 4,
                num_lines: 3,
                pitch_linear: 4,
                reverse_linear_rows: true,
            },
        )
        .unwrap();

        let mut unswizzled_normal = vec![0u8; 12];
        unswizzle_subrect(
            &mut unswizzled_normal,
            &tiled,
            BlockLinearSubrect {
                surface: surf,
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 1,
                extent_x_bytes: 4,
                num_lines: 3,
                pitch_linear: 4,
                reverse_linear_rows: false,
            },
        )
        .unwrap();
        assert_eq!(
            unswizzled_normal,
            vec![30, 31, 32, 33, 20, 21, 22, 23, 10, 11, 12, 13]
        );
    }

    #[test]
    fn fermi_2d_blit_via_gpfifo_pitch_to_block_linear_and_format_conversion() {
        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x10_0000u64;
        let src_va = 0x20_0000u64;
        let dst_va = 0x30_0000u64;
        bus.map_region(pb_va, 0x4000);
        bus.map_region(src_va, 0x4000);
        bus.map_region(dst_va, 0x4000);

        // Source: 2x2 A8B8G8R8_UNORM (0xD5, RGBA8) pitch=8.
        // (0,0)=Red [255,0,0,255], (1,0)=Green [0,255,0,255],
        // (0,1)=Blue [0,0,255,255], (1,1)=White [255,255,255,255].
        let src_pixels: [u8; 16] = [
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        bus.write_gpu(GpuVAddr::new(src_va), &src_pixels).unwrap();

        let mut words = Vec::new();
        push_one(
            &mut words,
            2,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::Fermi2d as u32,
        );
        // Destination: 4x4 A8R8G8B8_UNORM (0xCF, BGRA8) block-linear bh=0, bd=0.
        push_one(&mut words, 2, fermi2d_reg::DST_BASE, 0xCF);
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 1, 0); // block-linear
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 2, 0); // bh=0, bd=0
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 3, 1); // depth=1
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 4, 0); // layer=0
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 5, 0); // pitch unused
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 6, 4); // width=4
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 7, 4); // height=4
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 8, 0); // addr_hi
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 9, dst_va as u32);

        // Source: 2x2 A8B8G8R8_UNORM (0xD5) pitch-linear pitch=8.
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE, 0xD5);
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 1, 1); // linear
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 3, 1); // depth=1
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 4, 0); // layer=0
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 5, 8); // pitch=8
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 6, 2); // width=2
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 7, 2); // height=2
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 8, 0);
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 9, src_va as u32);

        // 2x upscale (2x2 -> 4x4) with Point filter: du_dx = 0.5, dv_dy = 0.5,
        // starting at -0.25.
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE,
            0,
        );
        push_one(&mut words, 2, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0);
        push_one(&mut words, 2, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0);
        push_one(&mut words, 2, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 4);
        push_one(&mut words, 2, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 4);
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_FRAC,
            0x8000_0000,
        );
        push_one(&mut words, 2, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 0);
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_FRAC,
            0x8000_0000,
        );
        push_one(&mut words, 2, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 0);
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_FRAC,
            0xC000_0000,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT,
            u32::MAX,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_FRAC,
            0xC000_0000,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT,
            u32::MAX,
        );

        bus.write_words(pb_va, &words);
        let entry = make_gpfifo_entry(pb_va, words.len());
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let stats = exec
            .submit_gpfifo(WorkSeq::new(1), &[entry], &mut bus)
            .unwrap();
        assert_eq!(stats.blits_2d, 1);

        // Unswizzle 4x4 BGRA8 destination and verify top-left 2x2 is Red in BGRA ([0,0,255,255]).
        let tiled = bus.read_vec(dst_va, 512);
        let mut linear = vec![0u8; 4 * 4 * 4];
        unswizzle_subrect(
            &mut linear,
            &tiled,
            BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: 16,
                    height: 4,
                    depth: 1,
                    block_height_log2: 0,
                    block_depth_log2: 0,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: 16,
                num_lines: 4,
                pitch_linear: 16,
                reverse_linear_rows: false,
            },
        )
        .unwrap();
        // (0,0) = Red in BGRA8: [B=0, G=0, R=255, A=255]
        assert_eq!(&linear[0..4], &[0, 0, 255, 255]);
        // (2,0) = Green in BGRA8: [B=0, G=255, R=0, A=255]
        assert_eq!(&linear[8..12], &[0, 255, 0, 255]);
        // (0,2) = Blue in BGRA8: [B=255, G=0, R=0, A=255]
        assert_eq!(&linear[32..36], &[255, 0, 0, 255]);
        // (3,3) = White in BGRA8: [255, 255, 255, 255]
        assert_eq!(&linear[60..64], &[255, 255, 255, 255]);
    }

    #[test]
    fn fermi_2d_blit_bilinear_flipped_rect_and_r5g6b5_format() {
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x10_0000u64;
        let dst_va = 0x20_0000u64;
        bus.map_region(src_va, 0x1000);
        bus.map_region(dst_va, 0x1000);

        // 2x1 RGBA8 source: [0,0,0,255] and [255,255,255,255].
        bus.write_gpu(GpuVAddr::new(src_va), &[0, 0, 0, 255, 255, 255, 255, 255])
            .unwrap();

        let src = Fermi2dSurface {
            address: GpuVAddr::new(src_va),
            format: 0xD5, // A8B8G8R8_UNORM
            width: 2,
            height: 1,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::Linear { pitch: 8 },
        };
        let dst = Fermi2dSurface {
            address: GpuVAddr::new(dst_va),
            format: 0xD5,
            width: 1,
            height: 1,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::Linear { pitch: 4 },
        };
        // Bilinear 2x1 -> 1x1 averages black & white to ~128.
        execute_blit2d_rect(
            &mut bus,
            src,
            dst,
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 1,
            },
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 1,
                y1: 1,
            },
            Fermi2dFilter::Bilinear,
            4096,
        )
        .unwrap();
        let avg = bus.read_vec(dst_va, 4);
        assert_eq!(avg, vec![128, 128, 128, 255]);

        // Flipped horizontal copy (src x0=2 -> x1=0) into R5G6B5 (0xE8) swaps black & white.
        let dst_565 = Fermi2dSurface {
            address: GpuVAddr::new(dst_va + 64),
            format: 0xE8, // R5G6B5
            width: 2,
            height: 1,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::Linear { pitch: 4 },
        };
        execute_blit2d_rect(
            &mut bus,
            src,
            dst_565,
            SignedBlitRect {
                x0: 2,
                y0: 0,
                x1: 0,
                y1: 1,
            },
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 1,
            },
            Fermi2dFilter::Point,
            4096,
        )
        .unwrap();
        let flipped = bus.read_vec(dst_va + 64, 4);
        assert_eq!(u16::from_le_bytes([flipped[0], flipped[1]]), 0xFFFF);
        assert_eq!(u16::from_le_bytes([flipped[2], flipped[3]]), 0x0000);
    }

    #[test]
    fn fail_closed_on_unmapped_va_unsupported_3d_compute_and_limits() {
        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x10_0000u64;
        bus.map_region(pb_va, 0x1000);

        let mut exec = MaxwellChannelExecutor::new(
            test_channel(),
            GpuExecLimits {
                max_gpfifo_entry_words: 24,
                max_surface_bytes: 256,
                ..GpuExecLimits::default()
            },
        )
        .unwrap();

        // 1. Unmapped GPFIFO address fails closed.
        let unmapped_entry = make_gpfifo_entry(0x99_0000, 2);
        let err = exec
            .submit_gpfifo(WorkSeq::new(1), &[unmapped_entry], &mut bus)
            .unwrap_err();
        assert!(matches!(err, GpuExecError::UnmappedGpuVa { .. }));

        // 2. Oversized GPFIFO entry exceeds max_gpfifo_entry_words.
        exec.reset().unwrap();
        let huge_entry = make_gpfifo_entry(pb_va, 32);
        let err = exec
            .submit_gpfifo(WorkSeq::new(2), &[huge_entry], &mut bus)
            .unwrap_err();
        assert!(matches!(
            err,
            GpuExecError::LimitExceeded {
                field: "max_gpfifo_entry_words",
                ..
            }
        ));

        // 3. Maxwell Compute method fails closed with UnsupportedOp.
        exec.reset().unwrap();
        let mut words = Vec::new();
        push_one(
            &mut words,
            1,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::MaxwellCompute as u32,
        );
        push_one(&mut words, 1, 0x00AF, 2);
        bus.write_words(pb_va, &words);
        let err = exec
            .submit_gpfifo(
                WorkSeq::new(3),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
            )
            .unwrap_err();
        assert_eq!(
            err,
            GpuExecError::UnsupportedOp {
                op: "maxwell_compute_launch"
            }
        );

        // 4. Maxwell 3D ClearSurface fails closed with UnsupportedOp.
        exec.reset().unwrap();
        let mut w3d = Vec::new();
        push_one(
            &mut w3d,
            0,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::Maxwell3d as u32,
        );
        // Configure RT[0] (linear 4x4 RGBA8) and trigger CLEAR_SURFACE.
        push_one(&mut w3d, 0, maxwell3d_reg::RT_BASE, 0);
        push_one(&mut w3d, 0, maxwell3d_reg::RT_BASE + 1, 0x10_0000);
        push_one(&mut w3d, 0, maxwell3d_reg::RT_BASE + 2, 16); // pitch
        push_one(&mut w3d, 0, maxwell3d_reg::RT_BASE + 3, 4); // height
        push_one(&mut w3d, 0, maxwell3d_reg::RT_BASE + 4, 0xD5); // RGBA8
        push_one(&mut w3d, 0, maxwell3d_reg::RT_BASE + 5, 1 << 4); // linear
        push_one(&mut w3d, 0, maxwell3d_reg::RT_BASE + 6, 1); // layers=1
        push_one(&mut w3d, 0, maxwell3d_reg::CLEAR_SURFACE, 0x3C); // RGBA mask
        bus.write_words(pb_va, &w3d);
        let err = exec
            .submit_gpfifo(
                WorkSeq::new(4),
                &[make_gpfifo_entry(pb_va, w3d.len())],
                &mut bus,
            )
            .unwrap_err();
        assert_eq!(
            err,
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_clear_surface"
            }
        );

        // 5. Invalid limits rejected at construction.
        assert!(matches!(
            MaxwellChannelExecutor::new(
                test_channel(),
                GpuExecLimits {
                    max_surface_bytes: 0,
                    ..GpuExecLimits::default()
                }
            ),
            Err(GpuExecError::InvalidSurface(_))
        ));
        assert!(matches!(
            MaxwellChannelExecutor::new(
                test_channel(),
                GpuExecLimits {
                    max_gpfifo_entry_words: 0,
                    ..GpuExecLimits::default()
                }
            ),
            Err(GpuExecError::InvalidSurface(_))
        ));

        // 6. Display formatting covers all GpuExecError variants.
        for err in [
            GpuExecError::UnmappedGpuVa {
                gpu_va: GpuVAddr::new(0x1000),
                len: ByteLen::new(16),
            },
            GpuExecError::UnsupportedOp { op: "test_op" },
            GpuExecError::InvalidSurface("bad_surf"),
            GpuExecError::LimitExceeded {
                field: "cap",
                actual: 10,
                limit: 5,
            },
        ] {
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn block_linear_offset_multi_gob_multi_slice_and_bounds() {
        // Multi-GOB X (>64 B), multi-GOB Y (>=16 rows, bh=1 -> 16 rows/block), multi-slice Z (depth=4, bd=1).
        let surf = BlockLinearSurfaceDesc {
            width_bytes: 128,
            height: 32,
            depth: 4,
            block_height_log2: 1,
            block_depth_log2: 1,
        };
        let mut seen = std::collections::BTreeSet::new();
        for z in [0u32, 1, 2, 3] {
            for y in [0u32, 1, 2, 7, 8, 15, 16, 31] {
                for x in [0u32, 1, 15, 16, 31, 32, 63, 64, 127] {
                    let off = block_linear_byte_offset(surf, x, y, z).unwrap();
                    assert!(seen.insert(off), "duplicate offset {off} at ({x},{y},{z})");
                }
            }
        }
        // Specific intra-GOB bit positions: x=16 -> bit 5 (32), x=32 -> bit 8 (256), y=1 -> bit 4 (16), y=2 -> bit 6 (64).
        let s1 = BlockLinearSurfaceDesc {
            width_bytes: 64,
            height: 8,
            depth: 1,
            block_height_log2: 0,
            block_depth_log2: 0,
        };
        assert_eq!(block_linear_byte_offset(s1, 0, 0, 0).unwrap(), 0);
        assert_eq!(block_linear_byte_offset(s1, 16, 0, 0).unwrap(), 32);
        assert_eq!(block_linear_byte_offset(s1, 32, 0, 0).unwrap(), 256);
        assert_eq!(block_linear_byte_offset(s1, 0, 1, 0).unwrap(), 16);
        assert_eq!(block_linear_byte_offset(s1, 0, 2, 0).unwrap(), 64);

        // Bounds and invalid parameter rejections.
        assert!(block_linear_byte_offset(s1, 64, 0, 0).is_err());
        assert!(block_linear_byte_offset(s1, 0, 8, 0).is_err());
        assert!(block_linear_byte_offset(s1, 0, 0, 1).is_err());
        assert!(
            block_linear_byte_offset(
                BlockLinearSurfaceDesc {
                    width_bytes: 0,
                    ..s1
                },
                0,
                0,
                0
            )
            .is_err()
        );
        assert!(
            block_linear_byte_offset(
                BlockLinearSurfaceDesc {
                    block_height_log2: 6,
                    ..s1
                },
                0,
                0,
                0
            )
            .is_err()
        );
    }

    #[test]
    fn fermi_2d_all_pixel_formats_roundtrip_and_2d_bilinear_and_raw_fast_path() {
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x10_0000u64;
        let mid_va = 0x20_0000u64;
        let dst_va = 0x30_0000u64;
        bus.map_region(src_va, 0x4000);
        bus.map_region(mid_va, 0x4000);
        bus.map_region(dst_va, 0x4000);

        // Seed 1x1 RGBA8 pixel: [R=255, G=0, B=0, A=255].
        bus.write_gpu(GpuVAddr::new(src_va), &[255, 0, 0, 255])
            .unwrap();
        let make_surf = |va: u64, fmt: u32, w: u32, h: u32| -> Fermi2dSurface {
            let bpp = crate::maxwell::render_target_format_bpp(fmt).unwrap();
            Fermi2dSurface {
                address: GpuVAddr::new(va),
                format: fmt,
                width: w,
                height: h,
                depth: 1,
                layer: 0,
                layout: Fermi2dSurfaceLayout::Linear { pitch: w * bpp },
            }
        };
        let r1 = SignedBlitRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        };

        // Round-trip RGBA8 (0xD5) -> fmt -> RGBA8 (0xD5) for every supported format.
        for fmt in [
            0xCF, 0xE6, 0xD5, 0xF9, 0xE8, 0xE9, 0xF8, 0xF3, 0xEA, 0xEE, 0xDA, 0xC6, 0xE5, 0xCB,
            0xC0, 0xC3,
        ] {
            execute_blit2d_rect(
                &mut bus,
                make_surf(src_va, 0xD5, 1, 1),
                make_surf(mid_va, fmt, 1, 1),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .unwrap();
            execute_blit2d_rect(
                &mut bus,
                make_surf(mid_va, fmt, 1, 1),
                make_surf(dst_va, 0xD5, 1, 1),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .unwrap();
            let px = bus.read_vec(dst_va, 4);
            assert_eq!(px[0], 255, "red channel lost for format 0x{fmt:02x}");
            assert_eq!(px[3], 255, "alpha channel lost for format 0x{fmt:02x}");
        }

        // Raw-copy fast path (same format + Point) with flipped Y destination rect.
        let src_2x2 = [
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
        ];
        bus.write_gpu(GpuVAddr::new(src_va), &src_2x2).unwrap();
        execute_blit2d_rect(
            &mut bus,
            make_surf(src_va, 0xD5, 2, 2),
            make_surf(dst_va, 0xD5, 2, 2),
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 2,
            },
            SignedBlitRect {
                x0: 0,
                y0: 2,
                x1: 2,
                y1: 0,
            },
            Fermi2dFilter::Point,
            4096,
        )
        .unwrap();
        let flipped_y = bus.read_vec(dst_va, 16);
        assert_eq!(&flipped_y[0..8], &src_2x2[8..16]);
        assert_eq!(&flipped_y[8..16], &src_2x2[0..8]);

        // 2x2 -> 1x1 bilinear average in both X and Y.
        bus.write_gpu(
            GpuVAddr::new(src_va),
            &[
                0, 0, 0, 255, 100, 0, 0, 255, 0, 200, 0, 255, 100, 200, 0, 255,
            ],
        )
        .unwrap();
        execute_blit2d_rect(
            &mut bus,
            make_surf(src_va, 0xD5, 2, 2),
            make_surf(dst_va, 0xD5, 1, 1),
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 2,
            },
            r1,
            Fermi2dFilter::Bilinear,
            4096,
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 4), vec![50, 100, 0, 255]);

        // Error cases: empty rect, OOB rect, unsupported format.
        assert!(
            execute_blit2d_rect(
                &mut bus,
                make_surf(src_va, 0xD5, 2, 2),
                make_surf(dst_va, 0xD5, 2, 2),
                SignedBlitRect {
                    x0: 1,
                    y0: 0,
                    x1: 1,
                    y1: 2,
                },
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .is_err()
        );
        assert!(
            execute_blit2d_rect(
                &mut bus,
                make_surf(src_va, 0xD5, 2, 2),
                make_surf(dst_va, 0xD5, 2, 2),
                SignedBlitRect {
                    x0: 0,
                    y0: 0,
                    x1: 3,
                    y1: 2,
                },
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .is_err()
        );
    }

    #[test]
    fn maxwell3d_inline_upload_syncpoint_semaphore_and_dma_linear1d_copy() {
        let mut bus = MockGpuBus::new(0x55AA_1122_3344_5566);
        let pb_va = 0x10_0000u64;
        let src_va = 0x20_0000u64;
        let dst_va = 0x30_0000u64;
        let sem_va = 0x40_0000u64;
        bus.map_region(pb_va, 0x4000);
        bus.map_region(src_va, 0x1000);
        bus.map_region(dst_va, 0x1000);
        bus.map_region(sem_va, 0x1000);

        bus.write_gpu(GpuVAddr::new(src_va), &[1, 2, 3, 4, 5, 6, 7, 8])
            .unwrap();

        let mut words = Vec::new();
        // Bind subch 0 = Maxwell3d, subch 4 = MaxwellDma.
        push_one(
            &mut words,
            0,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::Maxwell3d as u32,
        );
        push_one(
            &mut words,
            4,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::MaxwellDma as u32,
        );
        // Maxwell3d barrier + syncpoint id=12 + 4B semaphore release.
        push_one(&mut words, 0, maxwell3d_reg::WAIT_FOR_IDLE, 0);
        push_one(&mut words, 0, maxwell3d_reg::SYNC_INFO, 0x000C | (1 << 16));
        push_one(&mut words, 0, maxwell3d_reg::REPORT_SEMAPHORE_BASE, 0);
        push_one(
            &mut words,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_BASE + 1,
            sem_va as u32,
        );
        push_one(
            &mut words,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_BASE + 2,
            0x7788_99AA,
        );
        // operation=0 (Release), short_query=1 (bit 28) => 4-byte release.
        push_one(
            &mut words,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            1 << 28,
        );

        // DMA 1D linear copy (8 bytes).
        push_one(&mut words, 4, dma_reg::OFFSET_IN_HIGH, 0);
        push_one(&mut words, 4, dma_reg::OFFSET_IN_LOW, src_va as u32);
        push_one(&mut words, 4, dma_reg::OFFSET_OUT_HIGH, 0);
        push_one(&mut words, 4, dma_reg::OFFSET_OUT_LOW, dst_va as u32);
        push_one(&mut words, 4, dma_reg::LINE_LENGTH_IN, 8);
        push_one(&mut words, 4, dma_reg::LINE_COUNT, 1);
        push_one(&mut words, 4, dma_reg::LAUNCH_DMA, 2);

        bus.write_words(pb_va, &words);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let stats = exec
            .submit_gpfifo(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
            )
            .unwrap();

        assert_eq!(stats.syncpoint_increments, 1);
        assert_eq!(stats.semaphore_releases, 1);
        assert_eq!(stats.dma_copies, 1);
        assert_eq!(bus.syncpoints.get(&12), Some(&1));
        assert_eq!(bus.read_vec(sem_va, 4), 0x7788_99AAu32.to_le_bytes());
        assert_eq!(bus.read_vec(dst_va, 8), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(exec.puller().counters().gpfifo_entries_processed >= 1);
        assert_eq!(exec.fermi_2d().regs().read(fermi2d_reg::DST_BASE + 3), 1);
        assert_eq!(
            exec.maxwell_3d().regs().read(maxwell3d_reg::SYNC_INFO),
            0x000C | (1 << 16)
        );
    }

    #[test]
    fn mutant_killers_bounds_caps_reset_formats_and_remap_nowrite() {
        assert_eq!(super::DEFAULT_MAX_SURFACE_BYTES, 1024 * 1024 * 1024);

        // 1. block_linear_byte_offset exact log2=5 valid, log2=6 invalid, height/depth == 0 invalid.
        let max_bl = BlockLinearSurfaceDesc {
            width_bytes: 64,
            height: 8,
            depth: 1,
            block_height_log2: 5,
            block_depth_log2: 5,
        };
        assert_eq!(block_linear_byte_offset(max_bl, 0, 0, 0).unwrap(), 0);
        assert!(
            block_linear_byte_offset(
                BlockLinearSurfaceDesc {
                    block_depth_log2: 6,
                    ..max_bl
                },
                0,
                0,
                0
            )
            .is_err()
        );
        assert!(
            block_linear_byte_offset(
                BlockLinearSurfaceDesc {
                    height: 0,
                    ..max_bl
                },
                0,
                0,
                0
            )
            .is_err()
        );
        assert!(
            block_linear_byte_offset(BlockLinearSurfaceDesc { depth: 0, ..max_bl }, 0, 0, 0)
                .is_err()
        );

        // 2. swizzle_subrect empty extent_x/num_lines early Ok, pitch < extent Err, pitch > extent Ok.
        let s64 = BlockLinearSurfaceDesc {
            width_bytes: 64,
            height: 8,
            depth: 1,
            block_height_log2: 0,
            block_depth_log2: 0,
        };
        let mut tiled = vec![0u8; 512];
        swizzle_subrect(
            &mut tiled,
            &[],
            BlockLinearSubrect {
                surface: s64,
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: 0,
                num_lines: 1,
                pitch_linear: 0,
                reverse_linear_rows: false,
            },
        )
        .unwrap();
        swizzle_subrect(
            &mut tiled,
            &[],
            BlockLinearSubrect {
                surface: s64,
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: 4,
                num_lines: 0,
                pitch_linear: 0, // pitch < extent_x_bytes is ignored when num_lines == 0
                reverse_linear_rows: false,
            },
        )
        .unwrap();
        assert!(
            swizzle_subrect(
                &mut tiled,
                &[1, 2, 3, 4],
                BlockLinearSubrect {
                    surface: s64,
                    origin_x_bytes: 0,
                    origin_y: 0,
                    origin_z: 0,
                    extent_x_bytes: 4,
                    num_lines: 1,
                    pitch_linear: 2,
                    reverse_linear_rows: false,
                },
            )
            .is_err()
        );
        swizzle_subrect(
            &mut tiled,
            &[1, 2, 3, 4, 0, 0, 0, 0],
            BlockLinearSubrect {
                surface: s64,
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: 4,
                num_lines: 1,
                pitch_linear: 8,
                reverse_linear_rows: false,
            },
        )
        .unwrap();

        // 3. execute_pitched_copy_signed empty early returns and exact max_surface_bytes cap.
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x10_0000u64;
        let dst_va = 0x20_0000u64;
        let pb_va = 0x30_0000u64;
        bus.map_region(src_va, 0x1000);
        bus.map_region(dst_va, 0x1000);
        bus.map_region(pb_va, 0x1000);

        execute_pitched_copy_signed(
            &mut bus,
            SignedPitchedCopy {
                src_va: GpuVAddr::new(src_va),
                dst_va: GpuVAddr::new(dst_va),
                pitch_in: 4,
                pitch_out: 4,
                line_length_bytes: 0,
                line_count: 1,
            },
            4,
        )
        .unwrap();
        execute_pitched_copy_signed(
            &mut bus,
            SignedPitchedCopy {
                src_va: GpuVAddr::new(src_va),
                dst_va: GpuVAddr::new(dst_va),
                pitch_in: 4,
                pitch_out: 4,
                line_length_bytes: 1000, // exceeds max_surface_bytes, ignored when line_count == 0
                line_count: 0,
            },
            4,
        )
        .unwrap();
        execute_pitched_copy_signed(
            &mut bus,
            SignedPitchedCopy {
                src_va: GpuVAddr::new(src_va),
                dst_va: GpuVAddr::new(dst_va),
                pitch_in: 4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 1,
            },
            4,
        )
        .unwrap();
        assert!(matches!(
            execute_pitched_copy_signed(
                &mut bus,
                SignedPitchedCopy {
                    src_va: GpuVAddr::new(src_va),
                    dst_va: GpuVAddr::new(dst_va),
                    pitch_in: 8,
                    pitch_out: 8,
                    line_length_bytes: 5,
                    line_count: 1,
                },
                4,
            ),
            Err(GpuExecError::LimitExceeded { .. })
        ));

        // 4. MaxwellChannelExecutor::reset clears subchannel bindings; exact max_gpfifo_entry_words
        //    and max_surface_bytes boundaries succeed; +1 fails; 3D ReportOnly (op=2) succeeds &
        //    Acquire (op=1) fails closed; DMA copy & clear with all-NoWrite preserve dst bytes.
        let mut exec = MaxwellChannelExecutor::new(
            test_channel(),
            GpuExecLimits {
                max_gpfifo_entry_words: 16,
                max_surface_bytes: 8,
                ..GpuExecLimits::default()
            },
        )
        .unwrap();

        bus.write_gpu(GpuVAddr::new(dst_va), &[0x77; 8]).unwrap();
        // Bind subch 4 = DMA, copy 8 bytes (exact max_surface_bytes=8) with 1-comp NoWrite remap!
        let mut w_dma = Vec::new();
        push_one(
            &mut w_dma,
            4,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::MaxwellDma as u32,
        );
        push_one(&mut w_dma, 4, dma_reg::OFFSET_IN_HIGH, 0);
        push_one(&mut w_dma, 4, dma_reg::OFFSET_IN_LOW, src_va as u32);
        push_one(&mut w_dma, 4, dma_reg::OFFSET_OUT_HIGH, 0);
        push_one(&mut w_dma, 4, dma_reg::OFFSET_OUT_LOW, dst_va as u32);
        push_one(&mut w_dma, 4, dma_reg::LINE_LENGTH_IN, 8);
        push_one(&mut w_dma, 4, dma_reg::LINE_COUNT, 1);
        // dst_x=NoWrite(6), comp_size=0(1B), src_comps=0(1), dst_comps=0(1) -> all-NoWrite!
        push_one(&mut w_dma, 4, dma_reg::REMAP_COMPONENTS, 6);
        bus.write_words(pb_va, &w_dma);
        // Exact max_gpfifo_entry_words=16 boundary!
        assert_eq!(w_dma.len(), 16);
        exec.submit_gpfifo(WorkSeq::new(1), &[make_gpfifo_entry(pb_va, 16)], &mut bus)
            .unwrap();
        // Now launch DMA copy (remap_enable=1) and DMA clear (all-NoWrite) on dst_va.
        let mut w_launch = Vec::new();
        push_one(&mut w_launch, 4, dma_reg::LAUNCH_DMA, 2 | (1 << 10));
        bus.write_words(pb_va, &w_launch);
        exec.submit_gpfifo(
            WorkSeq::new(2),
            &[make_gpfifo_entry(pb_va, w_launch.len())],
            &mut bus,
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 8), vec![0x77; 8]);

        // Also test DMA copy with NoWrite + SrcX (src_comps=2, dst_comps=1, dst_x=NoWrite(6)) -> dst preserved.
        let mut w_copy_nw = Vec::new();
        push_one(&mut w_copy_nw, 4, dma_reg::LINE_LENGTH_IN, 4);
        // dst_x=NoWrite(6), dst_y=SrcX(0), comp_size=0(1B), src=0(1), dst=1(2) => 8 bytes dst.
        push_one(&mut w_copy_nw, 4, dma_reg::REMAP_COMPONENTS, 6 | (1 << 24));
        push_one(&mut w_copy_nw, 4, dma_reg::LAUNCH_DMA, 2 | (1 << 10));
        bus.write_gpu(GpuVAddr::new(src_va), &[0x11, 0x22, 0x33, 0x44])
            .unwrap();
        bus.write_words(pb_va, &w_copy_nw);
        exec.submit_gpfifo(
            WorkSeq::new(3),
            &[make_gpfifo_entry(pb_va, w_copy_nw.len())],
            &mut bus,
        )
        .unwrap();
        assert_eq!(
            bus.read_vec(dst_va, 8),
            vec![0x77, 0x11, 0x77, 0x22, 0x77, 0x33, 0x77, 0x44]
        );

        // DMA copy with remap and NO NoWrite must NOT read dst_va.
        bus.read_addrs.clear();
        let mut w_copy_full = Vec::new();
        push_one(&mut w_copy_full, 4, dma_reg::LINE_LENGTH_IN, 4);
        // dst_x=SrcX(0), dst_y=ConstA(4), comp_size=0(1B), src=0(1), dst=1(2) -> no NoWrite!
        push_one(
            &mut w_copy_full,
            4,
            dma_reg::REMAP_COMPONENTS,
            (4 << 4) | (1 << 24),
        );
        push_one(&mut w_copy_full, 4, dma_reg::REMAP_CONST_A, 0x99);
        push_one(&mut w_copy_full, 4, dma_reg::LAUNCH_DMA, 2 | (1 << 10));
        bus.write_words(pb_va, &w_copy_full);
        exec.submit_gpfifo(
            WorkSeq::new(3),
            &[make_gpfifo_entry(pb_va, w_copy_full.len())],
            &mut bus,
        )
        .unwrap();
        assert!(!bus.read_addrs.contains(&dst_va));
        assert_eq!(
            bus.read_vec(dst_va, 8),
            vec![0x11, 0x99, 0x22, 0x99, 0x33, 0x99, 0x44, 0x99]
        );

        // Exceed max_surface_bytes (9 > 8) fails closed with LimitExceeded.
        let mut w_over = Vec::new();
        push_one(&mut w_over, 4, dma_reg::LINE_LENGTH_IN, 9);
        push_one(&mut w_over, 4, dma_reg::LAUNCH_DMA, 2);
        bus.write_words(pb_va, &w_over);
        assert!(matches!(
            exec.submit_gpfifo(
                WorkSeq::new(4),
                &[make_gpfifo_entry(pb_va, w_over.len())],
                &mut bus,
            ),
            Err(GpuExecError::LimitExceeded { .. })
        ));

        // Reset clears bound subchannel 4!
        assert!(exec.puller().subchannel_class(4).unwrap().is_some());
        exec.reset().unwrap();
        assert!(exec.puller().subchannel_class(4).unwrap().is_none());

        // Maxwell3d SemaphoreReport: op=2 (ReportOnly) succeeds, op=1 (Acquire) fails closed.
        let mut w_sem = Vec::new();
        push_one(
            &mut w_sem,
            0,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::Maxwell3d as u32,
        );
        push_one(&mut w_sem, 0, maxwell3d_reg::REPORT_SEMAPHORE_BASE, 0);
        push_one(
            &mut w_sem,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_BASE + 1,
            dst_va as u32,
        );
        push_one(
            &mut w_sem,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_BASE + 2,
            0xABCD_0123,
        );
        push_one(
            &mut w_sem,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            2 | (1 << 28),
        );
        bus.write_words(pb_va, &w_sem);
        exec.submit_gpfifo(
            WorkSeq::new(5),
            &[make_gpfifo_entry(pb_va, w_sem.len())],
            &mut bus,
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 4), 0xABCD_0123u32.to_le_bytes());

        // Operation 1 (Acquire) succeeds when guest memory matches payload (0xABCD_0123).
        let mut w_acq_ok = Vec::new();
        push_one(
            &mut w_acq_ok,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            1 | (1 << 28),
        );
        bus.write_words(pb_va, &w_acq_ok);
        exec.submit_gpfifo(
            WorkSeq::new(6),
            &[make_gpfifo_entry(pb_va, w_acq_ok.len())],
            &mut bus,
        )
        .unwrap();

        // Operation 1 (Acquire) fails closed when guest memory does not match payload.
        let mut w_acq_unmet = Vec::new();
        push_one(
            &mut w_acq_unmet,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_BASE + 2,
            0xDEAD_BEEF,
        );
        push_one(
            &mut w_acq_unmet,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            1 | (1 << 28),
        );
        bus.write_words(pb_va, &w_acq_unmet);
        assert_eq!(
            exec.submit_gpfifo(
                WorkSeq::new(7),
                &[make_gpfifo_entry(pb_va, w_acq_unmet.len())],
                &mut bus,
            )
            .unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_semaphore_acquire_unmet"
            }
        );

        // Operation 3 (Trap) remains fail-closed as non-release.
        let mut w_trap = Vec::new();
        push_one(
            &mut w_trap,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            3 | (1 << 28),
        );
        bus.write_words(pb_va, &w_trap);
        assert_eq!(
            exec.submit_gpfifo(
                WorkSeq::new(8),
                &[make_gpfifo_entry(pb_va, w_trap.len())],
                &mut bus,
            )
            .unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_semaphore_non_release"
            }
        );
    }

    #[test]
    fn a_parked_channel_goes_on_after_the_counter_it_waits_for_moved_past_the_value() {
        const PB: u64 = 0x1000;
        const SEM: u64 = 0x2000;
        let mut bus = MockGpuBus::new(0);
        bus.map_region(PB, 0x1000);
        bus.map_region(SEM, 0x1000);
        let session = crate::maxwell::AcquireWaiters::default();
        let channel = |index| {
            let handle = ChannelHandle::from_raw_parts(index, 1).unwrap();
            let mut exec = MaxwellChannelExecutor::with_defaults(handle).unwrap();
            exec.set_acquire_waiters(session.in_space(7));
            exec
        };
        let mut run = |exec: &mut MaxwellChannelExecutor, triggers: &[(u32, u32)]| {
            let mut pb = Vec::new();
            push_one(&mut pb, 0, puller_method::SEMAPHORE_ADDRESS_HIGH, 0);
            push_one(&mut pb, 0, puller_method::SEMAPHORE_ADDRESS_LOW, 0x2000);
            for &(payload, trigger) in triggers {
                push_one(&mut pb, 0, puller_method::SEMAPHORE_SEQUENCE, payload);
                push_one(&mut pb, 0, puller_method::SEMAPHORE_TRIGGER, trigger);
            }
            bus.write_words(PB, &pb);
            let entry = [make_gpfifo_entry(PB, pb.len())];
            exec.submit_gpfifo(WorkSeq::new(1), &entry, &mut bus)
                .unwrap();
            exec.resume(&mut bus).unwrap().1
        };
        let (acquire, release) = (1, 2);

        // Both consumers wait for 0xC3 when the producer releases it and the next value at once.
        let mut consumers = vec![channel(1), channel(2)];
        for consumer in &mut consumers {
            run(consumer, &[(0xC3, acquire)]);
            assert!(consumer.is_parked());
        }
        let mut producer = channel(3);
        run(&mut producer, &[(0xC3, release), (0xC4, release)]);
        for consumer in &mut consumers {
            assert_eq!(
                run(consumer, &[]),
                2,
                "the parked submit and this empty one"
            );
        }

        // A value that was released before the channel waited for it does not count.
        run(&mut consumers[0], &[(0xC3, acquire)]);
        assert!(consumers[0].is_parked());
        // Another value meanwhile does not either.
        run(&mut producer, &[(0xC5, release)]);
        run(&mut consumers[0], &[]);
        assert!(consumers[0].is_parked());

        // A closed channel leaves nothing behind for the next one with its handle.
        run(&mut producer, &[(0xC3, release), (0xC4, release)]);
        consumers[0] = channel(4);
        let mut reopened = channel(1);
        run(&mut reopened, &[(0xC3, acquire)]);
        assert!(reopened.is_parked());
    }

    #[test]
    fn a_parked_channel_in_a_save_state_goes_on_in_another_session() {
        use viberden_state::{SaveState as _, StateReader, StateWriter};
        const SEM: u64 = 0x2000;
        let (acquire, release) = (1, 2);
        let channel = |session: &crate::maxwell::AcquireWaiters, index| {
            let handle = ChannelHandle::from_raw_parts(index, 1).unwrap();
            let mut exec = MaxwellChannelExecutor::with_defaults(handle).unwrap();
            exec.set_acquire_waiters(session.in_space(7));
            exec
        };
        let new_bus = || {
            let mut bus = MockGpuBus::new(0);
            bus.map_region(0x1000, 0x1000);
            bus.map_region(SEM, 0x1000);
            // The commands stay in memory until the channel gets to them.
            for (at, triggers) in [
                (0x1000, &[(0xC3, acquire), (0xD0, release)][..]),
                (0x1100, &[(0xD0, acquire), (0xD1, release)]),
                (0x1200, &[(0xC3, release), (0xC4, release)]),
            ] {
                let mut pb = Vec::new();
                push_one(&mut pb, 0, puller_method::SEMAPHORE_ADDRESS_HIGH, 0);
                push_one(&mut pb, 0, puller_method::SEMAPHORE_ADDRESS_LOW, 0x2000);
                for &(payload, trigger) in triggers {
                    push_one(&mut pb, 0, puller_method::SEMAPHORE_SEQUENCE, payload);
                    push_one(&mut pb, 0, puller_method::SEMAPHORE_TRIGGER, trigger);
                }
                assert_eq!(pb.len(), 12);
                bus.write_words(at, &pb);
            }
            bus
        };
        let submit_as = |exec: &mut MaxwellChannelExecutor, bus: &mut MockGpuBus, at, seq| {
            let entry = [make_gpfifo_entry(at, 12)];
            exec.submit_gpfifo(WorkSeq::new(seq), &entry, bus).unwrap();
        };
        let submit = |exec: &mut MaxwellChannelExecutor, bus: &mut MockGpuBus, at| {
            submit_as(exec, bus, at, 1);
        };
        let saved = |exec: &MaxwellChannelExecutor| {
            let mut w = StateWriter::new();
            exec.front.save(&mut w).unwrap();
            w.finish()
        };
        // The value is there for a moment only, after which the channel comes to the end.
        let go_on = |exec: &mut MaxwellChannelExecutor,
                     bus: &mut MockGpuBus,
                     session: &crate::maxwell::AcquireWaiters| {
            assert_eq!(exec.resume(bus).unwrap().1, 0);
            submit(&mut channel(session, 2), bus, 0x1200);
            assert_eq!(exec.resume(bus).unwrap().1, 2, "both submits");
            assert!(!exec.is_parked());
            assert_eq!(bus.read_vec(SEM, 4), 0xD1_u32.to_le_bytes());
        };

        let (session, mut bus) = (crate::maxwell::AcquireWaiters::default(), new_bus());
        let mut exec = channel(&session, 1);
        submit_as(&mut exec, &mut bus, 0x1000, 40);
        submit_as(&mut exec, &mut bus, 0x1100, 41);
        assert!(exec.is_parked());
        let file = saved(&exec);

        let (later, mut other_bus) = (crate::maxwell::AcquireWaiters::default(), new_bus());
        let mut loaded = channel(&later, 1);
        let mut r = StateReader::new(&file).unwrap();
        let last = loaded.front.restore_state(&mut r).unwrap();
        r.finish().unwrap();
        // This session counts on from there, or the channel refuses its first commands.
        assert_eq!(last, Some(WorkSeq::new(41)));
        assert_eq!(loaded.front.puller.position(), exec.front.puller.position());
        assert_eq!(loaded.front.parked_acquire(), exec.front.parked_acquire());
        assert!(saved(&loaded) == file);
        // The release may come before the channel is looked at again.
        submit(&mut channel(&later, 2), &mut other_bus, 0x1200);
        assert!(loaded.front.is_released());
        assert_eq!(loaded.resume(&mut other_bus).unwrap().1, 2, "both submits");
        assert_eq!(other_bus.read_vec(SEM, 4), 0xD1_u32.to_le_bytes());
        submit_as(&mut loaded, &mut other_bus, 0x1200, 42);
        assert_eq!(other_bus.read_vec(SEM, 4), 0xC4_u32.to_le_bytes());

        go_on(&mut exec, &mut bus, &session);
    }

    #[test]
    fn the_report_of_a_counter_that_nothing_counts_ends_a_wait_for_it() {
        const PB: u64 = 0x1000;
        const SEM: u64 = 0x2000;
        let mut bus = MockGpuBus::new(0);
        bus.map_region(PB, 0x1000);
        bus.map_region(SEM, 0x1000);
        let waiters = crate::maxwell::AcquireWaiters::default();
        let (waiting, reporting) = (
            ChannelHandle::from_raw_parts(1, 1).unwrap(),
            ChannelHandle::from_raw_parts(2, 1).unwrap(),
        );
        let acquire = crate::maxwell::SemaphoreAcquireOp::Equal;
        assert!(!waiters.wait(waiting, GpuVAddr::new(SEM), 0, acquire));

        let mut pb = Vec::new();
        push_one(
            &mut pb,
            0,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::Maxwell3d as u32,
        );
        let report = maxwell3d_reg::REPORT_SEMAPHORE_BASE;
        push_one(&mut pb, 0, report + 1, 0x2000);
        // Primitives a streaming stage needed, as a report of 16 bytes.
        push_one(
            &mut pb,
            0,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            2 | (13 << 23),
        );
        bus.write_words(PB, &pb);
        let mut exec = MaxwellChannelExecutor::with_defaults(reporting).unwrap();
        exec.set_acquire_waiters(waiters.clone());
        let entry = [make_gpfifo_entry(PB, pb.len())];
        let stats = exec
            .submit_gpfifo(WorkSeq::new(1), &entry, &mut bus)
            .unwrap();
        assert_eq!(stats.uncounted_report_kinds, 1 << 13);
        assert!(waiters.wait(waiting, GpuVAddr::new(SEM), 0, acquire));
    }

    /// Memory where another channel releases the awaited value and the next one right after the
    /// semaphore was read.
    struct OvertakingBus {
        ram: MockGpuBus,
        waiters: crate::maxwell::AcquireWaiters,
        semaphore: GpuVAddr,
        releases: Vec<u32>,
    }

    impl GpuMemoryReader for OvertakingBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.ram.read_gpu(gpu_va, dst)?;
            if gpu_va == self.semaphore {
                for value in std::mem::take(&mut self.releases) {
                    self.ram.write_gpu(gpu_va, &value.to_le_bytes())?;
                    self.waiters.landed(gpu_va, value);
                }
            }
            Ok(())
        }
    }

    impl GpuMemoryBus for OvertakingBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.ram.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.ram.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.ram.gpu_ticks()
        }
    }

    #[test]
    fn an_acquire_sees_the_value_that_came_and_went_while_it_read_the_word() {
        const PB: u64 = 0x1000;
        const SEM: u64 = 0x2000;
        let mut ram = MockGpuBus::new(0);
        ram.map_region(PB, 0x1000);
        ram.map_region(SEM, 0x1000);
        let mut pb = Vec::new();
        push_one(&mut pb, 0, puller_method::SEMAPHORE_ADDRESS_HIGH, 0);
        push_one(&mut pb, 0, puller_method::SEMAPHORE_ADDRESS_LOW, 0x2000);
        push_one(&mut pb, 0, puller_method::SEMAPHORE_SEQUENCE, 0xC3);
        push_one(&mut pb, 0, puller_method::SEMAPHORE_TRIGGER, 1);
        ram.write_words(PB, &pb);
        let waiters = crate::maxwell::AcquireWaiters::default();
        let mut bus = OvertakingBus {
            ram,
            waiters: waiters.clone(),
            semaphore: GpuVAddr::new(SEM),
            releases: vec![0xC3, 0xC4],
        };
        let handle = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let mut exec = MaxwellChannelExecutor::with_defaults(handle).unwrap();
        exec.set_acquire_waiters(waiters.clone());
        let entry = [make_gpfifo_entry(PB, pb.len())];
        let stats = exec
            .submit_gpfifo(WorkSeq::new(1), &entry, &mut bus)
            .unwrap();
        assert!(!exec.is_parked());
        assert_eq!(stats.acquires_met_late, 1);
        // The wait is over: the same acquire parks until the value comes again.
        exec.submit_gpfifo(WorkSeq::new(2), &entry, &mut bus)
            .unwrap();
        assert!(exec.is_parked());
    }

    #[test]
    fn puller_semaphore_acquire_equal_gequal_and_mask_against_guest_memory() {
        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x1000u64;
        let sem_va = 0x2000u64;
        bus.map_region(pb_va, 0x1000);
        bus.map_region(sem_va, 0x1000);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();

        let run_trigger = |exec: &mut MaxwellChannelExecutor,
                           bus: &mut MockGpuBus,
                           seq: u64,
                           payload: u32,
                           trigger_op: u32| {
            let mut pb = Vec::new();
            push_one(&mut pb, 0, puller_method::SEMAPHORE_ADDRESS_HIGH, 0);
            push_one(
                &mut pb,
                0,
                puller_method::SEMAPHORE_ADDRESS_LOW,
                u32::try_from(sem_va).unwrap(),
            );
            push_one(&mut pb, 0, puller_method::SEMAPHORE_SEQUENCE, payload);
            push_one(&mut pb, 0, puller_method::SEMAPHORE_TRIGGER, trigger_op);
            bus.write_words(pb_va, &pb);
            exec.submit_gpfifo(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(pb_va, pb.len())],
                bus,
            )
        };

        // An unmet acquire parks the channel (the puller stalls); writing the awaited value and
        // resuming completes the submit.
        let parks_until = |exec: &mut MaxwellChannelExecutor,
                           bus: &mut MockGpuBus,
                           seq: u64,
                           payload: u32,
                           trigger_op: u32,
                           satisfy: u32| {
            let stats = run_trigger(exec, bus, seq, payload, trigger_op).unwrap();
            assert_eq!(
                stats.acquire_suspensions, 1,
                "acquire {payload:#x} op {trigger_op}"
            );
            assert!(exec.is_parked());
            let found = u32::from_le_bytes(bus.read_vec(sem_va, 4).try_into().unwrap());
            let named = |exec: &MaxwellChannelExecutor| {
                let on = exec.parked_acquire().unwrap();
                (on.addr.get(), on.payload, on.word)
            };
            assert_eq!(named(exec), (sem_va, payload, found));
            assert_eq!(exec.resume(bus).unwrap().1, 0, "still unmet");
            assert_eq!(named(exec), (sem_va, payload, found));
            bus.write_words(sem_va, &[satisfy]);
            assert_eq!(exec.resume(bus).unwrap().1, 1);
            assert!(!exec.is_parked());
            assert_eq!(exec.parked_acquire(), None);
        };

        // Equal: 5 passes against 5; 6 waits for 6.
        bus.write_words(sem_va, &[5]);
        assert_eq!(
            run_trigger(&mut exec, &mut bus, 1, 5, 1)
                .unwrap()
                .acquire_suspensions,
            0
        );
        parks_until(&mut exec, &mut bus, 2, 6, 1, 6);

        // AcquireGequal (op=4): exact equality, greater, wrap-around (0 >= 0xFFFF_FFFF),
        // and boundary at 0x8000_0000 (0x7FFF_FFFF >= 0 is true, 0x8000_0000 >= 0 is false).
        bus.write_words(sem_va, &[5]);
        assert!(
            !run_trigger(&mut exec, &mut bus, 3, 5, 4)
                .map(|_| exec.is_parked())
                .unwrap()
        );
        assert!(
            !run_trigger(&mut exec, &mut bus, 4, 4, 4)
                .map(|_| exec.is_parked())
                .unwrap()
        );
        bus.write_words(sem_va, &[5]);
        parks_until(&mut exec, &mut bus, 5, 6, 4, 7);
        bus.write_words(sem_va, &[0]);
        assert!(
            !run_trigger(&mut exec, &mut bus, 6, 0xFFFF_FFFF, 4)
                .map(|_| exec.is_parked())
                .unwrap()
        );
        bus.write_words(sem_va, &[0x7FFF_FFFF]);
        assert!(
            !run_trigger(&mut exec, &mut bus, 7, 0, 4)
                .map(|_| exec.is_parked())
                .unwrap()
        );
        bus.write_words(sem_va, &[0x8000_0000]);
        parks_until(&mut exec, &mut bus, 8, 0, 4, 0);

        // AcquireMask (op=8): (word & payload) != 0 passes, == 0 waits.
        bus.write_words(sem_va, &[0x0000_0010]);
        assert!(
            !run_trigger(&mut exec, &mut bus, 9, 0x0000_0018, 8)
                .map(|_| exec.is_parked())
                .unwrap()
        );
        parks_until(&mut exec, &mut bus, 10, 0x0000_000F, 8, 1);
    }

    #[test]
    fn work_after_an_unmet_acquire_waits_in_order_and_runs_on_resume() {
        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x1000u64;
        let second_pb_va = 0x1800u64;
        let sem_va = 0x2000u64;
        let out_va = 0x3000u64;
        bus.map_region(pb_va, 0x1000);
        bus.map_region(sem_va, 0x1000);
        bus.map_region(out_va, 0x1000);
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let semaphore = |pb: &mut Vec<u32>, va: u64, payload: u32, trigger: u32| {
            push_one(pb, 0, puller_method::SEMAPHORE_ADDRESS_HIGH, 0);
            push_one(
                pb,
                0,
                puller_method::SEMAPHORE_ADDRESS_LOW,
                u32::try_from(va).unwrap(),
            );
            push_one(pb, 0, puller_method::SEMAPHORE_SEQUENCE, payload);
            push_one(pb, 0, puller_method::SEMAPHORE_TRIGGER, trigger);
        };
        // Submit 1: release 1, acquire Equal(1) on a flag the CPU has not set, release 2.
        let mut pb = Vec::new();
        semaphore(&mut pb, out_va, 1, 2);
        semaphore(&mut pb, sem_va, 1, 1);
        semaphore(&mut pb, out_va, 2, 2);
        bus.write_words(pb_va, &pb);
        // Submit 2: release 3.
        let mut pb2 = Vec::new();
        semaphore(&mut pb2, out_va, 3, 2);
        bus.write_words(second_pb_va, &pb2);

        exec.submit_gpfifo(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, pb.len())],
            &mut bus,
        )
        .unwrap();
        assert!(exec.is_parked());
        assert_eq!(
            bus.read_vec(out_va, 4),
            1_u32.to_le_bytes(),
            "work before the acquire ran"
        );
        let queued = exec
            .submit_gpfifo(
                WorkSeq::new(2),
                &[make_gpfifo_entry(second_pb_va, pb2.len())],
                &mut bus,
            )
            .unwrap();
        assert_eq!(
            queued.semaphore_releases, 0,
            "a later submit waits behind the acquire"
        );
        assert_eq!(bus.read_vec(out_va, 4), 1_u32.to_le_bytes());

        bus.write_words(sem_va, &[1]);
        let (stats, completed) = exec.resume(&mut bus).unwrap();
        assert_eq!(completed, 2);
        assert_eq!(stats.semaphore_releases, 2);
        assert_eq!(bus.read_vec(out_va, 4), 3_u32.to_le_bytes());
        assert!(!exec.is_parked());
        assert_eq!(exec.resume(&mut bus).unwrap(), (SubmitStats::default(), 0));
    }

    #[test]
    fn mutant_killers_fermi2d_formats_midtones_bilinear_flipped_and_caps() {
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x10_0000u64;
        let mid_va = 0x20_0000u64;
        let dst_va = 0x30_0000u64;
        bus.map_region(src_va, 0x4000);
        bus.map_region(mid_va, 0x4000);
        bus.map_region(dst_va, 0x4000);

        let make_surf = |va: u64, fmt: u32, w: u32, h: u32, pitch: u32| -> Fermi2dSurface {
            Fermi2dSurface {
                address: GpuVAddr::new(va),
                format: fmt,
                width: w,
                height: h,
                depth: 1,
                layer: 0,
                layout: Fermi2dSurfaceLayout::Linear { pitch },
            }
        };
        let r1 = SignedBlitRect {
            x0: 0,
            y0: 0,
            x1: 1,
            y1: 1,
        };

        // Distinct non-0/non-255 mid-tone pixel [R=132, G=84, B=204, A=0] & [R=132, G=84, B=204, A=172].
        let check_close = |got: u8, exp: u8, tol: u8, label: &str| {
            assert!(
                got.abs_diff(exp) <= tol,
                "{label}: got={got}, exp={exp}, tol={tol}"
            );
        };
        // Full 4-channel formats (preserve R, G, B, A).
        bus.write_gpu(GpuVAddr::new(src_va), &[132, 84, 204, 172])
            .unwrap();
        for (fmt, tol) in [(0xCF, 0), (0xD5, 0), (0xC6, 1), (0xC0, 1)] {
            let bpp = crate::maxwell::render_target_format_bpp(fmt).unwrap();
            execute_blit2d_rect(
                &mut bus,
                make_surf(src_va, 0xD5, 1, 1, 4),
                make_surf(mid_va, fmt, 1, 1, bpp),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .unwrap();
            execute_blit2d_rect(
                &mut bus,
                make_surf(mid_va, fmt, 1, 1, bpp),
                make_surf(dst_va, 0xD5, 1, 1, 4),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .unwrap();
            let px = bus.read_vec(dst_va, 4);
            check_close(px[0], 132, tol, "R");
            check_close(px[1], 84, tol, "G");
            check_close(px[2], 204, tol, "B");
            check_close(px[3], 172, tol, "A");
        }

        // X-alpha / RGB-only formats (force alpha=255 even when source alpha=0).
        bus.write_gpu(GpuVAddr::new(src_va), &[132, 84, 204, 0])
            .unwrap();
        for (fmt, tol) in [(0xE6, 0), (0xF9, 0), (0xE8, 9), (0xF8, 9), (0xC3, 1)] {
            let bpp = crate::maxwell::render_target_format_bpp(fmt).unwrap();
            execute_blit2d_rect(
                &mut bus,
                make_surf(src_va, 0xD5, 1, 1, 4),
                make_surf(mid_va, fmt, 1, 1, bpp),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .unwrap();
            execute_blit2d_rect(
                &mut bus,
                make_surf(mid_va, fmt, 1, 1, bpp),
                make_surf(dst_va, 0xD5, 1, 1, 4),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .unwrap();
            let px = bus.read_vec(dst_va, 4);
            check_close(px[0], 132, tol, "R");
            check_close(px[1], 84, tol, "G");
            check_close(px[2], 204, tol, "B");
            assert_eq!(px[3], 255, "X-format 0x{fmt:02x} must decode alpha=255");
        }

        // A1R5G5B5 (0xE9): preserves 0 alpha when A=0 and 255 alpha when A=255.
        execute_blit2d_rect(
            &mut bus,
            make_surf(src_va, 0xD5, 1, 1, 4),
            make_surf(mid_va, 0xE9, 1, 1, 2),
            r1,
            r1,
            Fermi2dFilter::Point,
            4096,
        )
        .unwrap();
        execute_blit2d_rect(
            &mut bus,
            make_surf(mid_va, 0xE9, 1, 1, 2),
            make_surf(dst_va, 0xD5, 1, 1, 4),
            r1,
            r1,
            Fermi2dFilter::Point,
            4096,
        )
        .unwrap();
        let a1_px = bus.read_vec(dst_va, 4);
        check_close(a1_px[0], 132, 9, "A1 R");
        check_close(a1_px[1], 84, 9, "A1 G");
        check_close(a1_px[2], 204, 9, "A1 B");
        assert_eq!(a1_px[3], 0);

        // R-only & RG-only formats with mid-tone R=132, G=84.
        for (fmt, has_g) in [
            (0xF3, false),
            (0xEE, false),
            (0xE5, false),
            (0xEA, true),
            (0xDA, true),
            (0xCB, true),
        ] {
            let bpp = crate::maxwell::render_target_format_bpp(fmt).unwrap();
            execute_blit2d_rect(
                &mut bus,
                make_surf(src_va, 0xD5, 1, 1, 4),
                make_surf(mid_va, fmt, 1, 1, bpp),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .unwrap();
            execute_blit2d_rect(
                &mut bus,
                make_surf(mid_va, fmt, 1, 1, bpp),
                make_surf(dst_va, 0xD5, 1, 1, 4),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .unwrap();
            let px = bus.read_vec(dst_va, 4);
            check_close(px[0], 132, 1, "R");
            check_close(px[1], if has_g { 84 } else { 0 }, 1, "G");
        }

        // 2x2 non-zero top/bot bilinear (kills lerp_channel `bot - top` -> `bot + top`) AND
        // 2x2 -> 2x2 bilinear identity (kills `coord_u - 0.5` / `coord_v - 0.5` -> `+ 0.5`),
        // plus non-zero src_rect.y0=1, flipped dst_rect X (x0=2->x1=0), and pitch > row_bytes!
        let quad = [
            40, 60, 80, 255, 80, 100, 120, 255, 120, 140, 160, 255, 200, 220, 240, 255,
        ];
        bus.write_gpu(GpuVAddr::new(src_va), &quad[0..8]).unwrap();
        bus.write_gpu(GpuVAddr::new(src_va + 16), &quad[8..16])
            .unwrap();
        // 2x2 -> 1x1 bilinear with pitch=16 (> row_bytes=8).
        execute_blit2d_rect(
            &mut bus,
            make_surf(src_va, 0xD5, 2, 2, 16),
            make_surf(dst_va, 0xD5, 1, 1, 8),
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 2,
            },
            r1,
            Fermi2dFilter::Bilinear,
            16, // exact cap for 2x2x4=16 bytes!
        )
        .unwrap();
        // Average of (40,80,120,200)=110, (60,100,140,220)=130, (80,120,160,240)=150.
        assert_eq!(bus.read_vec(dst_va, 4), vec![110, 130, 150, 255]);

        // Cap 15 < 16 fails with LimitExceeded.
        assert!(matches!(
            execute_blit2d_rect(
                &mut bus,
                make_surf(src_va, 0xD5, 2, 2, 16),
                make_surf(dst_va, 0xD5, 1, 1, 8),
                SignedBlitRect {
                    x0: 0,
                    y0: 0,
                    x1: 2,
                    y1: 2,
                },
                r1,
                Fermi2dFilter::Bilinear,
                15,
            ),
            Err(GpuExecError::LimitExceeded { .. })
        ));

        // 2x2 -> 2x2 bilinear preserves exact pixel centers.
        execute_blit2d_rect(
            &mut bus,
            make_surf(src_va, 0xD5, 2, 2, 16),
            make_surf(dst_va, 0xD5, 2, 2, 8),
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 2,
            },
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 2,
            },
            Fermi2dFilter::Bilinear,
            4096,
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 16), quad);

        // Non-zero src_rect.y0=1, flipped dst_rect X (x0=2, x1=0).
        execute_blit2d_rect(
            &mut bus,
            make_surf(src_va, 0xD5, 2, 2, 16),
            make_surf(dst_va, 0xD5, 2, 1, 8),
            SignedBlitRect {
                x0: 0,
                y0: 1,
                x1: 2,
                y1: 2,
            },
            SignedBlitRect {
                x0: 2,
                y0: 0,
                x1: 0,
                y1: 1,
            },
            Fermi2dFilter::Point,
            4096,
        )
        .unwrap();
        assert_eq!(
            bus.read_vec(dst_va, 8),
            vec![200, 220, 240, 255, 120, 140, 160, 255]
        );

        // Proper sub-rect blit (max_x < width, max_y < height) + 2-row non-zero src_rect.y0=1..3
        // on 2x3 surface + 3x3 -> 2x2 bilinear (fractional weight at x0_f=1, y0_f=1).
        let grid_3x3: [u8; 36] = [
            0, 0, 0, 255, 60, 0, 0, 255, 120, 0, 0, 255, // row 0
            0, 60, 0, 255, 60, 60, 0, 255, 120, 60, 0, 255, // row 1
            0, 120, 0, 255, 60, 120, 0, 255, 120, 120, 0, 255, // row 2
        ];
        bus.write_gpu(GpuVAddr::new(src_va), &grid_3x3).unwrap();
        // 3x3 -> 2x2 bilinear: bottom-right sample is at (u=1.75, v=1.75) -> R=105, G=105.
        execute_blit2d_rect(
            &mut bus,
            make_surf(src_va, 0xD5, 3, 3, 12),
            make_surf(dst_va, 0xD5, 2, 2, 8),
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 3,
                y1: 3,
            },
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 2,
            },
            Fermi2dFilter::Bilinear,
            4096,
        )
        .unwrap();
        let bi_2x2 = bus.read_vec(dst_va, 16);
        assert_eq!(&bi_2x2[12..16], &[105, 105, 0, 255]);

        // Proper sub-rect [0..2) x [1..3) from 3x3 into [0..2) x [0..2) of 3x3 (kills src_span_y `+`
        // and validate_blit_rect `max_x < width` / `max_y < height`).
        execute_blit2d_rect(
            &mut bus,
            make_surf(src_va, 0xD5, 3, 3, 12),
            make_surf(dst_va, 0xD5, 3, 3, 12),
            SignedBlitRect {
                x0: 0,
                y0: 1,
                x1: 2,
                y1: 3,
            },
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 2,
            },
            Fermi2dFilter::Point,
            4096,
        )
        .unwrap();
        let sub_out = bus.read_vec(dst_va, 24);
        assert_eq!(&sub_out[0..4], &[0, 60, 0, 255]); // src (0,1)
        assert_eq!(&sub_out[12..16], &[0, 120, 0, 255]); // src (0,2)

        // Validation rejections: negative rect coords, y1 > height, zero dims, layer>=depth, undersized pitch.
        for bad_rect in [
            SignedBlitRect {
                x0: -1,
                y0: 0,
                x1: 1,
                y1: 1,
            },
            SignedBlitRect {
                x0: 0,
                y0: -1,
                x1: 1,
                y1: 1,
            },
            SignedBlitRect {
                x0: 0,
                y0: 0,
                x1: 1,
                y1: 3,
            },
        ] {
            assert!(
                execute_blit2d_rect(
                    &mut bus,
                    make_surf(src_va, 0xD5, 2, 2, 8),
                    make_surf(dst_va, 0xD5, 2, 2, 8),
                    bad_rect,
                    r1,
                    Fermi2dFilter::Point,
                    4096,
                )
                .is_err()
            );
        }
        assert!(
            execute_blit2d_rect(
                &mut bus,
                make_surf(src_va, 0xD5, 2, 2, 4), // pitch < 8
                make_surf(dst_va, 0xD5, 2, 2, 8),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .is_err()
        );
        assert!(
            execute_blit2d_rect(
                &mut bus,
                make_surf(src_va, 0xD5, 2, 2, 8),
                make_surf(dst_va, 0xD5, 2, 2, 4), // dst pitch < 8
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .is_err()
        );
        let mut bad_surf = make_surf(src_va, 0xD5, 1, 1, 4);
        bad_surf.depth = 0;
        assert!(
            execute_blit2d_rect(
                &mut bus,
                bad_surf,
                make_surf(dst_va, 0xD5, 1, 1, 4),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .is_err()
        );
        bad_surf.depth = 1;
        bad_surf.layer = 1;
        assert!(
            execute_blit2d_rect(
                &mut bus,
                bad_surf,
                make_surf(dst_va, 0xD5, 1, 1, 4),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .is_err()
        );
        bad_surf.layer = 0;
        bad_surf.width = 0;
        assert!(
            execute_blit2d_rect(
                &mut bus,
                bad_surf,
                make_surf(dst_va, 0xD5, 1, 1, 4),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .is_err()
        );
        bad_surf.width = 1;
        bad_surf.height = 0;
        assert!(
            execute_blit2d_rect(
                &mut bus,
                bad_surf,
                make_surf(dst_va, 0xD5, 1, 1, 4),
                r1,
                r1,
                Fermi2dFilter::Point,
                4096,
            )
            .is_err()
        );
    }

    #[derive(Clone, Copy)]
    struct GpfifoFermi2dBlitSpec {
        src_va: u64,
        dst_va: u64,
        src_fmt: u32,
        dst_fmt: u32,
        src_pitch: u32,
        dst_pitch: u32,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        dst_x0: u32,
        dst_y0: u32,
        blit_w: u32,
        blit_h: u32,
        sample_mode: u32,
        du_dx: i64,
        dv_dy: i64,
        src_x0: i64,
        src_y0: i64,
    }

    fn run_gpfifo_fermi2d_linear(
        bus: &mut MockGpuBus,
        pb_va: u64,
        work_seq: u64,
        spec: GpfifoFermi2dBlitSpec,
    ) -> Result<SubmitStats, GpuExecError> {
        let mut words = Vec::new();
        push_one(
            &mut words,
            2,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::Fermi2d as u32,
        );
        push_one(&mut words, 2, fermi2d_reg::DST_BASE, spec.dst_fmt);
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 1, 1);
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 2, 0);
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 3, 1);
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 4, 0);
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 5, spec.dst_pitch);
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 6, spec.dst_w);
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 7, spec.dst_h);
        push_one(
            &mut words,
            2,
            fermi2d_reg::DST_BASE + 8,
            (spec.dst_va >> 32) as u32,
        );
        push_one(&mut words, 2, fermi2d_reg::DST_BASE + 9, spec.dst_va as u32);

        push_one(&mut words, 2, fermi2d_reg::SRC_BASE, spec.src_fmt);
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 1, 1);
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 2, 0);
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 3, 1);
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 4, 0);
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 5, spec.src_pitch);
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 6, spec.src_w);
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 7, spec.src_h);
        push_one(
            &mut words,
            2,
            fermi2d_reg::SRC_BASE + 8,
            (spec.src_va >> 32) as u32,
        );
        push_one(&mut words, 2, fermi2d_reg::SRC_BASE + 9, spec.src_va as u32);

        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE,
            spec.sample_mode,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0,
            spec.dst_x0,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0,
            spec.dst_y0,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH,
            spec.blit_w,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT,
            spec.blit_h,
        );
        let step_horiz = u64::from_ne_bytes(spec.du_dx.to_ne_bytes());
        let step_vert = u64::from_ne_bytes(spec.dv_dy.to_ne_bytes());
        let start_horiz = u64::from_ne_bytes(spec.src_x0.to_ne_bytes());
        let start_vert = u64::from_ne_bytes(spec.src_y0.to_ne_bytes());
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_FRAC,
            step_horiz as u32,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT,
            (step_horiz >> 32) as u32,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_FRAC,
            step_vert as u32,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT,
            (step_vert >> 32) as u32,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_FRAC,
            start_horiz as u32,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT,
            (start_horiz >> 32) as u32,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_FRAC,
            start_vert as u32,
        );
        push_one(
            &mut words,
            2,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT,
            (start_vert >> 32) as u32,
        );

        bus.write_words(pb_va, &words);
        let entry = make_gpfifo_entry(pb_va, words.len());
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        exec.submit_gpfifo(WorkSeq::new(work_seq), &[entry], bus)
    }

    /// Where drivers start a blit whose first pixel begins at texel boundary `edge`, for
    /// `Fermi2dOrigin::Center`.
    const fn center_start(edge: i64, step: i64) -> i64 {
        (edge << 32) + (step >> 1) - (FIXED_32_32_ONE >> 1)
    }

    #[test]
    fn fermi_2d_gpfifo_exact_32_32_point_scaling_both_steps_and_flipped() {
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x0010_0000_u64;
        let dst_va = 0x0020_0000_u64;
        let pb_va = 0x0030_0000_u64;
        bus.map_region(src_va, 4096);
        bus.map_region(dst_va, 4096);
        bus.map_region(pb_va, 4096);

        // Source row 0: R = [10, 20, 30], row 1: R = [40, 50, 60], format 0xD5, pitch 64.
        let mut src_row0 = vec![0u8; 64];
        src_row0[0..12].copy_from_slice(&[10, 0, 0, 255, 20, 0, 0, 255, 30, 0, 0, 255]);
        let mut src_row1 = vec![0u8; 64];
        src_row1[0..12].copy_from_slice(&[40, 0, 0, 255, 50, 0, 0, 255, 60, 0, 0, 255]);
        bus.write_gpu(GpuVAddr::new(src_va), &src_row0).unwrap();
        bus.write_gpu(GpuVAddr::new(src_va + 64), &src_row1)
            .unwrap();

        // Exact #99 [B1] reproducer: Point, 0xD5, pitch 64, 3->5 row, origin 0 (Center),
        // both DU_DX = 0x0_99999999 and 0x0_9999999A must yield R = [10, 10, 20, 30, 30].
        for (idx, du_dx) in [0x0_9999_9999_i64, 0x0_9999_999A_i64]
            .into_iter()
            .enumerate()
        {
            bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 64]).unwrap();
            let stats = run_gpfifo_fermi2d_linear(
                &mut bus,
                pb_va,
                idx as u64 + 1,
                GpfifoFermi2dBlitSpec {
                    src_va,
                    dst_va,
                    src_fmt: 0xD5,
                    dst_fmt: 0xD5,
                    src_pitch: 64,
                    dst_pitch: 64,
                    src_w: 3,
                    src_h: 1,
                    dst_w: 5,
                    dst_h: 1,
                    dst_x0: 0,
                    dst_y0: 0,
                    blit_w: 5,
                    blit_h: 1,
                    sample_mode: 0,
                    du_dx,
                    dv_dy: FIXED_32_32_ONE,
                    src_x0: center_start(0, du_dx),
                    src_y0: 0,
                },
            )
            .unwrap();
            assert_eq!(stats.blits_2d, 1);
            let out = bus.read_vec(dst_va, 20);
            let reds: Vec<u8> = (0..5).map(|i| out[i * 4]).collect();
            assert_eq!(reds, vec![10, 10, 20, 30, 30]);
        }

        // Flipped X & Y (du_dx = -1.0, dv_dy = -1.0) through GPFIFO decoder + executor.
        bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 128]).unwrap();
        let stats_flip = run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            3,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD5,
                dst_fmt: 0xD5,
                src_pitch: 64,
                dst_pitch: 64,
                src_w: 3,
                src_h: 2,
                dst_w: 3,
                dst_h: 2,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 3,
                blit_h: 2,
                sample_mode: 0,
                du_dx: -FIXED_32_32_ONE,
                dv_dy: -FIXED_32_32_ONE,
                src_x0: center_start(3, -FIXED_32_32_ONE),
                src_y0: center_start(2, -FIXED_32_32_ONE),
            },
        )
        .unwrap();
        assert_eq!(stats_flip.blits_2d, 1);
        let row0 = bus.read_vec(dst_va, 12);
        let row1 = bus.read_vec(dst_va + 64, 12);
        assert_eq!([row0[0], row0[4], row0[8]], [60, 50, 40]);
        assert_eq!([row1[0], row1[4], row1[8]], [30, 20, 10]);

        // Flipped + fractional scale (du_dx = -0x0_99999999, from x = 3.0) -> [30, 30, 20, 10, 10].
        bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 64]).unwrap();
        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            4,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD5,
                dst_fmt: 0xD5,
                src_pitch: 64,
                dst_pitch: 64,
                src_w: 3,
                src_h: 1,
                dst_w: 5,
                dst_h: 1,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 5,
                blit_h: 1,
                sample_mode: 0,
                du_dx: -0x0_9999_9999_i64,
                dv_dy: FIXED_32_32_ONE,
                src_x0: center_start(3, -0x0_9999_9999_i64),
                src_y0: 0,
            },
        )
        .unwrap();
        let out_rev = bus.read_vec(dst_va, 20);
        let reds_rev: Vec<u8> = (0..5).map(|i| out_rev[i * 4]).collect();
        assert_eq!(reds_rev, vec![30, 30, 20, 10, 10]);
    }

    #[test]
    fn fermi_2d_gpfifo_raw_copy_fast_guards_fractional_origins_and_bilinear() {
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x0010_0000_u64;
        let dst_va = 0x0020_0000_u64;
        let pb_va = 0x0030_0000_u64;
        bus.map_region(src_va, 4096);
        bus.map_region(dst_va, 4096);
        bus.map_region(pb_va, 4096);

        // 1. Exact 1:1 integer Point copy on 0xF2 (R16_FLOAT, non-convertible) at non-zero offset
        //    proves raw_copy_fast runs ONLY for exact integer 1:1 same-format Point blits.
        let r16_src: [u8; 16] = [
            0x01, 0x02, 0x03, 0x04, 0, 0, 0, 0, // row 0 (pitch 8)
            0x05, 0x06, 0xAA, 0xBB, 0, 0, 0, 0, // row 1 (pixel (1,1) = [0xAA, 0xBB])
        ];
        bus.write_gpu(GpuVAddr::new(src_va), &r16_src).unwrap();
        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            1,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xF2,
                dst_fmt: 0xF2,
                src_pitch: 8,
                dst_pitch: 8,
                src_w: 2,
                src_h: 2,
                dst_w: 2,
                dst_h: 2,
                dst_x0: 1,
                dst_y0: 1,
                blit_w: 1,
                blit_h: 1,
                sample_mode: 0,
                du_dx: FIXED_32_32_ONE,
                dv_dy: FIXED_32_32_ONE,
                src_x0: 1_i64 << 32,
                src_y0: 1_i64 << 32,
            },
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va + 8 + 2, 2), vec![0xAA, 0xBB]);

        // 2. 1:1 Point format conversion (0xD5 -> 0xCF) must NOT use raw_copy_fast (swaps R & B).
        let rgba_2x2: [u8; 16] = [
            10, 20, 30, 255, 100, 20, 30, 255, // row 0: px(0,0) R=10, px(1,0) R=100
            200, 20, 30, 255, 250, 20, 30, 255, // row 1: px(0,1) R=200, px(1,1) R=250
        ];
        bus.write_gpu(GpuVAddr::new(src_va), &rgba_2x2).unwrap();
        bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 16]).unwrap();
        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            2,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD5,
                dst_fmt: 0xCF,
                src_pitch: 8,
                dst_pitch: 8,
                src_w: 2,
                src_h: 2,
                dst_w: 2,
                dst_h: 2,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 1,
                blit_h: 1,
                sample_mode: 0,
                du_dx: FIXED_32_32_ONE,
                dv_dy: FIXED_32_32_ONE,
                src_x0: 0,
                src_y0: 0,
            },
        )
        .unwrap();
        // 0xCF is BGRA8: [B=30, G=20, R=10, A=255].
        assert_eq!(bus.read_vec(dst_va, 4), vec![30, 20, 10, 255]);

        // 3. Fractional src_x0 (0.625) with du_dx = 1.0, dv_dy = 1.0 must bypass raw_copy_fast:
        //    sample_x = 0.625 + 0.5 = 1.125 -> pixel (1, 0) with R=100.
        bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 16]).unwrap();
        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            3,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD5,
                dst_fmt: 0xD5,
                src_pitch: 8,
                dst_pitch: 8,
                src_w: 2,
                src_h: 2,
                dst_w: 2,
                dst_h: 2,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 1,
                blit_h: 1,
                sample_mode: 0,
                du_dx: FIXED_32_32_ONE,
                dv_dy: FIXED_32_32_ONE,
                src_x0: 0x0_A000_0000,
                src_y0: 0,
            },
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 4)[0], 100);

        // 4. Fractional src_y0 (0.625) with du_dx = 1.0, dv_dy = 1.0 must bypass raw_copy_fast:
        //    sample_y = 0.625 + 0.5 = 1.125 -> pixel (0, 1) with R=200.
        bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 16]).unwrap();
        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            4,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD5,
                dst_fmt: 0xD5,
                src_pitch: 8,
                dst_pitch: 8,
                src_w: 2,
                src_h: 2,
                dst_w: 2,
                dst_h: 2,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 1,
                blit_h: 1,
                sample_mode: 0,
                du_dx: FIXED_32_32_ONE,
                dv_dy: FIXED_32_32_ONE,
                src_x0: 0,
                src_y0: 0x0_A000_0000,
            },
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 4)[0], 200);

        // 5. Y-only flip (du_dx = 1.0, dv_dy = -1.0) must bypass raw_copy_fast and swap rows.
        bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 16]).unwrap();
        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            5,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD5,
                dst_fmt: 0xD5,
                src_pitch: 8,
                dst_pitch: 8,
                src_w: 2,
                src_h: 2,
                dst_w: 2,
                dst_h: 2,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 2,
                blit_h: 2,
                sample_mode: 0,
                du_dx: FIXED_32_32_ONE,
                dv_dy: -FIXED_32_32_ONE,
                src_x0: 0,
                src_y0: center_start(2, -FIXED_32_32_ONE),
            },
        )
        .unwrap();
        let y_flipped = bus.read_vec(dst_va, 16);
        assert_eq!(
            [y_flipped[0], y_flipped[4], y_flipped[8], y_flipped[12]],
            [200, 250, 10, 100]
        );

        // 6. Bilinear 2x2 -> 1x1 at fractional (src_x0 = 0.25, src_y0 = 0.25, step = 1.0, Center)
        //    samples at (0.75, 0.75) -> coord (0.25, 0.25) -> bilerp(10, 100, 200, 250; 0.25, 0.25) = 77.5 -> 78.
        bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 16]).unwrap();
        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            6,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD5,
                dst_fmt: 0xD5,
                src_pitch: 8,
                dst_pitch: 8,
                src_w: 2,
                src_h: 2,
                dst_w: 2,
                dst_h: 2,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 1,
                blit_h: 1,
                sample_mode: 1 << 4, // Bilinear + Center
                du_dx: FIXED_32_32_ONE,
                dv_dy: FIXED_32_32_ONE,
                src_x0: 0x0_4000_0000,
                src_y0: 0x0_4000_0000,
            },
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 4)[0], 78);

        // 7. Corner origin (sample_mode = 1) vs Center origin (sample_mode = 0) with 2x downscale:
        //    src row = [10, 20, 30, 40], du_dx = 2.0, src_x0 = 0.5, blit_w = 2:
        //    Corner -> 0.5, 2.5 => [10, 30]; Center -> 1.0, 3.0 => [20, 40].
        let row_4: [u8; 16] = [10, 0, 0, 255, 20, 0, 0, 255, 30, 0, 0, 255, 40, 0, 0, 255];
        bus.write_gpu(GpuVAddr::new(src_va), &row_4).unwrap();
        for (idx, (sample_mode, expected)) in [(1_u32, [10_u8, 30]), (0_u32, [20_u8, 40])]
            .into_iter()
            .enumerate()
        {
            bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 16]).unwrap();
            run_gpfifo_fermi2d_linear(
                &mut bus,
                pb_va,
                7 + idx as u64,
                GpfifoFermi2dBlitSpec {
                    src_va,
                    dst_va,
                    src_fmt: 0xD5,
                    dst_fmt: 0xD5,
                    src_pitch: 16,
                    dst_pitch: 16,
                    src_w: 4,
                    src_h: 1,
                    dst_w: 2,
                    dst_h: 1,
                    dst_x0: 0,
                    dst_y0: 0,
                    blit_w: 2,
                    blit_h: 1,
                    sample_mode,
                    du_dx: 2_i64 << 32,
                    dv_dy: FIXED_32_32_ONE,
                    src_x0: FIXED_32_32_ONE >> 1,
                    src_y0: 0,
                },
            )
            .unwrap();
            let out = bus.read_vec(dst_va, 8);
            assert_eq!([out[0], out[4]], expected);
        }
    }

    #[test]
    fn fermi_2d_gpfifo_same_format_point_0xd1_scaled_and_flipped() {
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x0010_0000_u64;
        let dst_va = 0x0020_0000_u64;
        let pb_va = 0x0030_0000_u64;
        bus.map_region(src_va, 4096);
        bus.map_region(dst_va, 4096);
        bus.map_region(pb_va, 4096);

        // Exact `#102 [B1]` reproducer: format 0xD1 (A2B10G10R10_UNORM, 4 Bpp), pitch 64 linear,
        // 3x1 -> 6x1, origin 0 (Center), DU_DX = 0x8000_0000 (0.5), DV_DY = 1.0, checking all 4
        // bytes of every texel (both scaled and flipped) without RGBA format conversion.
        let t0: [u8; 4] = [10, 0x01, 0x02, 0x03];
        let t1: [u8; 4] = [20, 0xAA, 0x55, 0x11];
        let t2: [u8; 4] = [30, 0xFE, 0xDC, 0xBA];
        let mut src_row = [0u8; 64];
        src_row[0..4].copy_from_slice(&t0);
        src_row[4..8].copy_from_slice(&t1);
        src_row[8..12].copy_from_slice(&t2);
        bus.write_gpu(GpuVAddr::new(src_va), &src_row).unwrap();
        bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 64]).unwrap();

        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            1,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD1,
                dst_fmt: 0xD1,
                src_pitch: 64,
                dst_pitch: 64,
                src_w: 3,
                src_h: 1,
                dst_w: 6,
                dst_h: 1,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 6,
                blit_h: 1,
                sample_mode: 0, // Point + Center
                du_dx: 0x0_8000_0000,
                dv_dy: FIXED_32_32_ONE,
                src_x0: center_start(0, 0x0_8000_0000),
                src_y0: 0,
            },
        )
        .unwrap();
        let scaled = bus.read_vec(dst_va, 24);
        assert_eq!(&scaled[0..4], &t0);
        assert_eq!(&scaled[4..8], &t0);
        assert_eq!(&scaled[8..12], &t1);
        assert_eq!(&scaled[12..16], &t1);
        assert_eq!(&scaled[16..20], &t2);
        assert_eq!(&scaled[20..24], &t2);

        // Scaled + X-flipped 0xD1 (3x1 -> 6x1, from x = 3.0, DU_DX = -0.5) must reverse all bytes.
        bus.write_gpu(GpuVAddr::new(dst_va), &[0u8; 64]).unwrap();
        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            2,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD1,
                dst_fmt: 0xD1,
                src_pitch: 64,
                dst_pitch: 64,
                src_w: 3,
                src_h: 1,
                dst_w: 6,
                dst_h: 1,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 6,
                blit_h: 1,
                sample_mode: 0,
                du_dx: -0x0_8000_0000,
                dv_dy: FIXED_32_32_ONE,
                src_x0: center_start(3, -0x0_8000_0000),
                src_y0: 0,
            },
        )
        .unwrap();
        let flipped = bus.read_vec(dst_va, 24);
        assert_eq!(&flipped[0..4], &t2);
        assert_eq!(&flipped[4..8], &t2);
        assert_eq!(&flipped[8..12], &t1);
        assert_eq!(&flipped[12..16], &t1);
        assert_eq!(&flipped[16..20], &t0);
        assert_eq!(&flipped[20..24], &t0);

        // Bilinear on 0xD1 (A2B10G10R10_UNORM) and cross-format 0xD1 -> 0xD5 now decode/encode.
        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            3,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD1,
                dst_fmt: 0xD1,
                src_pitch: 64,
                dst_pitch: 64,
                src_w: 3,
                src_h: 1,
                dst_w: 6,
                dst_h: 1,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 6,
                blit_h: 1,
                sample_mode: 1 << 4, // Bilinear
                du_dx: 0x0_8000_0000,
                dv_dy: FIXED_32_32_ONE,
                src_x0: center_start(0, 0x0_8000_0000),
                src_y0: 0,
            },
        )
        .unwrap();

        run_gpfifo_fermi2d_linear(
            &mut bus,
            pb_va,
            4,
            GpfifoFermi2dBlitSpec {
                src_va,
                dst_va,
                src_fmt: 0xD1,
                dst_fmt: 0xD5,
                src_pitch: 64,
                dst_pitch: 64,
                src_w: 3,
                src_h: 1,
                dst_w: 3,
                dst_h: 1,
                dst_x0: 0,
                dst_y0: 0,
                blit_w: 3,
                blit_h: 1,
                sample_mode: 0,
                du_dx: FIXED_32_32_ONE,
                dv_dy: FIXED_32_32_ONE,
                src_x0: 0,
                src_y0: 0,
            },
        )
        .unwrap();

        // All 54 MaxwellRtFormat variants decode and encode cleanly without `fermi2d_format_conversion`.
        for fmt in viberden_hw_spec::maxwell::ALL_MAXWELL_RT_FORMATS {
            let bpp = usize::try_from(fmt.bytes_per_pixel()).unwrap();
            let raw_in = vec![0x3C_u8; bpp];
            let rgba = super::decode_pixel_rgba(fmt.raw(), &raw_in).unwrap();
            let mut raw_out = vec![0_u8; bpp];
            super::encode_pixel_rgba(fmt.raw(), rgba, &mut raw_out).unwrap();
            let rgba2 = super::decode_pixel_rgba(fmt.raw(), &raw_out).unwrap();
            assert_eq!(rgba.len(), rgba2.len());
        }
        // Unknown format code still fails closed with `fermi2d_format_conversion`.
        assert_eq!(
            super::decode_pixel_rgba(0x99, &[0; 4]).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "fermi2d_format_conversion"
            }
        );
        assert_eq!(
            super::encode_pixel_rgba(0x99, [0.0; 4], &mut [0; 4]).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "fermi2d_format_conversion"
            }
        );
    }

    #[test]
    fn maxwell_compute_persists_setup_regs_and_fails_closed_on_launch_i2m_and_oob() {
        use crate::maxwell::maxwell_compute_reg;

        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x0010_0000_u64;
        bus.map_region(pb_va, 0x1000);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();

        // 1. Setup writes on subchannel 1 (0xB1C0) succeed and persist in read_reg.
        let mut setup = Vec::new();
        push_one(
            &mut setup,
            1,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::MaxwellCompute as u32,
        );
        push_one(&mut setup, 1, maxwell_compute_reg::TEX_HEADER_BASE, 0x01);
        push_one(
            &mut setup,
            1,
            maxwell_compute_reg::TEX_HEADER_BASE + 1,
            0x2000_0000,
        );
        push_one(&mut setup, 1, maxwell_compute_reg::TEX_SAMPLER_BASE, 0x02);
        push_one(
            &mut setup,
            1,
            maxwell_compute_reg::PROGRAM_REGION_BASE,
            0x03,
        );
        push_one(
            &mut setup,
            1,
            maxwell_compute_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT,
            2,
        );
        push_one(
            &mut setup,
            1,
            maxwell_compute_reg::LAUNCH_DESC_ADDRESS,
            0x42,
        );
        // Exact upper valid register index (0x0CF8 - 1 = 0x0CF7).
        push_one(&mut setup, 1, 0x0CF7, 0xDEAD_BEEF);
        bus.write_words(pb_va, &setup);

        exec.submit_gpfifo(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, setup.len())],
            &mut bus,
        )
        .unwrap();

        let comp = exec.maxwell_compute();
        assert_eq!(
            comp.read_reg(maxwell_compute_reg::TEX_HEADER_BASE),
            Some(0x01)
        );
        assert_eq!(
            comp.read_reg(maxwell_compute_reg::TEX_HEADER_BASE + 1),
            Some(0x2000_0000)
        );
        assert_eq!(
            comp.read_reg(maxwell_compute_reg::TEX_SAMPLER_BASE),
            Some(0x02)
        );
        assert_eq!(
            comp.read_reg(maxwell_compute_reg::PROGRAM_REGION_BASE),
            Some(0x03)
        );
        assert_eq!(
            comp.read_reg(maxwell_compute_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT),
            Some(2)
        );
        assert_eq!(
            comp.read_reg(maxwell_compute_reg::LAUNCH_DESC_ADDRESS),
            Some(0x42)
        );
        assert_eq!(comp.read_reg(0x0CF7), Some(0xDEAD_BEEF));
        assert_eq!(comp.read_reg(0x0CF8), None);
        assert_eq!(comp.read_reg(0x0CF9), None);

        // 2. reset() clears the compute register bank.
        exec.reset().unwrap();
        assert_eq!(
            exec.maxwell_compute()
                .read_reg(maxwell_compute_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT),
            Some(0)
        );

        // 3. LAUNCH (0x00AF) fails closed.
        let mut w_launch = Vec::new();
        push_one(
            &mut w_launch,
            1,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::MaxwellCompute as u32,
        );
        push_one(
            &mut w_launch,
            1,
            maxwell_compute_reg::LAUNCH,
            maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
        );
        bus.write_words(pb_va, &w_launch);
        let err_launch = exec
            .submit_gpfifo(
                WorkSeq::new(2),
                &[make_gpfifo_entry(pb_va, w_launch.len())],
                &mut bus,
            )
            .unwrap_err();
        assert_eq!(
            err_launch,
            GpuExecError::UnsupportedOp {
                op: "maxwell_compute_launch"
            }
        );

        // 4. The inline-to-memory block of the compute class uploads like the 3D and I2M ones.
        exec.reset().unwrap();
        let upload_va = pb_va + 0x800;
        let mut w_i2m = Vec::new();
        push_one(
            &mut w_i2m,
            1,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::MaxwellCompute as u32,
        );
        for (method, value) in [
            (i2m_reg::LINE_LENGTH_IN, 4),
            (i2m_reg::LINE_COUNT, 1),
            (
                i2m_reg::DST_ADDR_HIGH,
                u32::try_from(upload_va >> 32).unwrap(),
            ),
            (
                i2m_reg::DST_ADDR_LOW,
                u32::try_from(upload_va & 0xFFFF_FFFF).unwrap(),
            ),
            (i2m_reg::DST_PITCH, 4),
            (i2m_reg::LAUNCH_EXEC, 1),
            (i2m_reg::LOAD_INLINE_DATA, 0x1234_5678),
        ] {
            push_one(&mut w_i2m, 1, method, value);
        }
        bus.write_words(pb_va, &w_i2m);
        let stats = exec
            .submit_gpfifo(
                WorkSeq::new(3),
                &[make_gpfifo_entry(pb_va, w_i2m.len())],
                &mut bus,
            )
            .unwrap();
        assert_eq!(stats.i2m_uploads, 1);
        let mut uploaded = [0_u8; 4];
        bus.read_gpu(GpuVAddr::new(upload_va), &mut uploaded)
            .unwrap();
        assert_eq!(uploaded, 0x1234_5678_u32.to_le_bytes());

        // 6. Out-of-range method (0x0CF8) fails closed.
        exec.reset().unwrap();
        let mut w_oob = Vec::new();
        push_one(
            &mut w_oob,
            1,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::MaxwellCompute as u32,
        );
        push_one(&mut w_oob, 1, 0x0CF8, 1);
        bus.write_words(pb_va, &w_oob);
        let err_oob = exec
            .submit_gpfifo(
                WorkSeq::new(5),
                &[make_gpfifo_entry(pb_va, w_oob.len())],
                &mut bus,
            )
            .unwrap_err();
        assert_eq!(
            err_oob,
            GpuExecError::UnsupportedOp {
                op: "maxwell_compute_reg_oob"
            }
        );
    }

    #[test]
    fn gpu_memory_bus_default_resolve_backing_ranges_validates_bounds() {
        struct DummyBus;
        impl GpuMemoryReader for DummyBus {
            fn read_gpu(&mut self, _gpu_va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
        }
        impl GpuMemoryBus for DummyBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
        }
        let bus = DummyBus;
        let mut out = Vec::new();
        bus.resolve_backing_ranges(GpuVAddr::new(0x1000), 64, &mut out)
            .unwrap();
        assert_eq!(out, vec![(0x1000, 64)]);
        assert!(matches!(
            bus.resolve_backing_ranges(GpuVAddr::new(0x1000), 0, &mut out),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert!(matches!(
            bus.resolve_backing_ranges(GpuVAddr::new(u64::MAX), 1, &mut out),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
    }

    #[test]
    fn execute_pitched_copy_signed_validates_pitch_magnitude_and_underflow() {
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x10_0000u64;
        let dst_va = 0x20_0000u64;
        bus.map_region(src_va, 0x100);
        bus.map_region(dst_va, 0x100);
        bus.write_gpu(GpuVAddr::new(src_va), &[1, 2, 3, 4, 5, 6, 7, 8])
            .unwrap();

        // line_count == 1 permits pitch == 0 (< line_length_bytes).
        execute_pitched_copy_signed(
            &mut bus,
            SignedPitchedCopy {
                src_va: GpuVAddr::new(src_va),
                dst_va: GpuVAddr::new(dst_va),
                pitch_in: 0,
                pitch_out: 0,
                line_length_bytes: 4,
                line_count: 1,
            },
            64,
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 4), vec![1, 2, 3, 4]);

        // Exact boundary |pitch_in| == line_length_bytes (-4) and |pitch_out| == line_length_bytes (-4).
        execute_pitched_copy_signed(
            &mut bus,
            SignedPitchedCopy {
                src_va: GpuVAddr::new(src_va + 4),
                dst_va: GpuVAddr::new(dst_va),
                pitch_in: -4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
            64,
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 8), vec![5, 6, 7, 8, 1, 2, 3, 4]);

        execute_pitched_copy_signed(
            &mut bus,
            SignedPitchedCopy {
                src_va: GpuVAddr::new(src_va),
                dst_va: GpuVAddr::new(dst_va + 4),
                pitch_in: 4,
                pitch_out: -4,
                line_length_bytes: 4,
                line_count: 2,
            },
            64,
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 8), vec![5, 6, 7, 8, 1, 2, 3, 4]);

        // Undersized |pitch_in| or |pitch_out| (< line_length_bytes) when line_count > 1 fails closed.
        assert!(matches!(
            execute_pitched_copy_signed(
                &mut bus,
                SignedPitchedCopy {
                    src_va: GpuVAddr::new(src_va + 4),
                    dst_va: GpuVAddr::new(dst_va),
                    pitch_in: -3,
                    pitch_out: 4,
                    line_length_bytes: 4,
                    line_count: 2,
                },
                64,
            ),
            Err(GpuExecError::InvalidSurface(_))
        ));
        assert!(matches!(
            execute_pitched_copy_signed(
                &mut bus,
                SignedPitchedCopy {
                    src_va: GpuVAddr::new(src_va),
                    dst_va: GpuVAddr::new(dst_va + 4),
                    pitch_in: 4,
                    pitch_out: -3,
                    line_length_bytes: 4,
                    line_count: 2,
                },
                64,
            ),
            Err(GpuExecError::InvalidSurface(_))
        ));

        // Map low page 0..0x100 so line=0 would succeed if pre-validation were absent.
        bus.map_region(0, 0x100);
        bus.write_gpu(GpuVAddr::new(0), &[0x77; 16]).unwrap();
        bus.write_gpu(GpuVAddr::new(dst_va), &[0xEE; 16]).unwrap();

        // Exact boundary va == (line_count - 1) * |pitch| succeeds (kills last_line+1 mutants).
        execute_pitched_copy_signed(
            &mut bus,
            SignedPitchedCopy {
                src_va: GpuVAddr::new(4),
                dst_va: GpuVAddr::new(dst_va),
                pitch_in: -4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
            64,
        )
        .unwrap();
        assert_eq!(bus.read_vec(dst_va, 8), vec![0x77; 8]);
        bus.write_gpu(GpuVAddr::new(dst_va), &[0xEE; 16]).unwrap();

        // Negative pitch src_va underflow fails atomically before any write to dst.
        assert!(matches!(
            execute_pitched_copy_signed(
                &mut bus,
                SignedPitchedCopy {
                    src_va: GpuVAddr::new(2),
                    dst_va: GpuVAddr::new(dst_va),
                    pitch_in: -4,
                    pitch_out: 4,
                    line_length_bytes: 4,
                    line_count: 2,
                },
                64,
            ),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert_eq!(bus.read_vec(dst_va, 16), vec![0xEE; 16]);

        // Negative pitch dst_va underflow fails atomically before any write to low page.
        assert!(matches!(
            execute_pitched_copy_signed(
                &mut bus,
                SignedPitchedCopy {
                    src_va: GpuVAddr::new(src_va),
                    dst_va: GpuVAddr::new(2),
                    pitch_in: 4,
                    pitch_out: -4,
                    line_length_bytes: 4,
                    line_count: 2,
                },
                64,
            ),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert_eq!(bus.read_vec(0, 16), vec![0x77; 16]);
    }

    #[test]
    fn execute_pitched_copy_signed_prevalidates_row_end_overflow_before_io() {
        use super::MAX_GPU_VA_40_EXCLUSIVE;

        struct CountingBus {
            io_calls: usize,
        }
        impl GpuMemoryReader for CountingBus {
            fn read_gpu(&mut self, _gpu_va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.io_calls += 1;
                Ok(())
            }
        }
        impl GpuMemoryBus for CountingBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                self.io_calls += 1;
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
        }
        // Row-end u64 overflow on src_va, last_src, dst_va, or last_dst fails before any bus I/O.
        for bad in [
            SignedPitchedCopy {
                src_va: GpuVAddr::new(u64::MAX - 2),
                dst_va: GpuVAddr::new(0x1000),
                pitch_in: -4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
            SignedPitchedCopy {
                src_va: GpuVAddr::new(u64::MAX - 6),
                dst_va: GpuVAddr::new(0x1000),
                pitch_in: 4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
            SignedPitchedCopy {
                src_va: GpuVAddr::new(0x1000),
                dst_va: GpuVAddr::new(u64::MAX - 2),
                pitch_in: 4,
                pitch_out: -4,
                line_length_bytes: 4,
                line_count: 2,
            },
            SignedPitchedCopy {
                src_va: GpuVAddr::new(0x1000),
                dst_va: GpuVAddr::new(u64::MAX - 6),
                pitch_in: 4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
            // 40-bit Maxwell VA ceiling exceeded on each of the 4 endpoints (src_va, last_src,
            // dst_va, last_dst) must also fail closed before any bus I/O.
            SignedPitchedCopy {
                src_va: GpuVAddr::new(MAX_GPU_VA_40_EXCLUSIVE - 2),
                dst_va: GpuVAddr::new(0x1000),
                pitch_in: -4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
            SignedPitchedCopy {
                src_va: GpuVAddr::new(MAX_GPU_VA_40_EXCLUSIVE - 6),
                dst_va: GpuVAddr::new(0x1000),
                pitch_in: 4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
            SignedPitchedCopy {
                src_va: GpuVAddr::new(0x1000),
                dst_va: GpuVAddr::new(MAX_GPU_VA_40_EXCLUSIVE - 2),
                pitch_in: 4,
                pitch_out: -4,
                line_length_bytes: 4,
                line_count: 2,
            },
            SignedPitchedCopy {
                src_va: GpuVAddr::new(0x1000),
                dst_va: GpuVAddr::new(MAX_GPU_VA_40_EXCLUSIVE - 6),
                pitch_in: 4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
        ] {
            let mut cbus = CountingBus { io_calls: 0 };
            assert!(matches!(
                execute_pitched_copy_signed(&mut cbus, bad, 64),
                Err(GpuExecError::UnmappedGpuVa { .. })
            ));
            assert_eq!(cbus.io_calls, 0);
        }

        // Exact 40-bit VA ceiling (end == MAX_GPU_VA_40_EXCLUSIVE) succeeds across all 4 endpoints.
        for ok_copy in [
            SignedPitchedCopy {
                src_va: GpuVAddr::new(MAX_GPU_VA_40_EXCLUSIVE - 4),
                dst_va: GpuVAddr::new(0x1000),
                pitch_in: -4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
            SignedPitchedCopy {
                src_va: GpuVAddr::new(0x1000),
                dst_va: GpuVAddr::new(MAX_GPU_VA_40_EXCLUSIVE - 8),
                pitch_in: 4,
                pitch_out: 4,
                line_length_bytes: 4,
                line_count: 2,
            },
        ] {
            let mut cbus = CountingBus { io_calls: 0 };
            execute_pitched_copy_signed(&mut cbus, ok_copy, 64).unwrap();
            assert_eq!(cbus.io_calls, 4);
        }
    }

    #[test]
    fn dma_gpfifo_clear_with_negative_pitch_out_preserves_padding() {
        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x10_0000u64;
        let dst_va = 0x20_0000u64;
        bus.map_region(pb_va, 0x1000);
        bus.map_region(dst_va, 0x100);
        bus.write_gpu(GpuVAddr::new(dst_va), &[0xAA; 20]).unwrap();

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        // CONST_A (4) x 1 component of 4 bytes => 4 B/row, 3 rows, pitch_out = -8 from dst_va + 16.
        let remap_const_a = 4 | (6 << 4) | (6 << 8) | (6 << 12) | (3 << 16);
        let launch_clear_2d = 2 | (1 << 8) | (1 << 9) | (1 << 10);
        let mut w = Vec::new();
        push_one(
            &mut w,
            4,
            puller_method::SET_OBJECT,
            MaxwellEngineClass::MaxwellDma as u32,
        );
        for &(m, v) in &[
            (dma_reg::OFFSET_OUT_HIGH, 0),
            (dma_reg::OFFSET_OUT_LOW, (dst_va + 16) as u32),
            (
                dma_reg::PITCH_OUT,
                u32::from_le_bytes((-8_i32).to_le_bytes()),
            ),
            (dma_reg::LINE_LENGTH_IN, 1),
            (dma_reg::LINE_COUNT, 3),
            (dma_reg::REMAP_CONST_A, 0x1122_3344),
            (dma_reg::REMAP_COMPONENTS, remap_const_a),
            (dma_reg::LAUNCH_DMA, launch_clear_2d),
        ] {
            push_one(&mut w, 4, m, v);
        }
        bus.write_words(pb_va, &w);
        exec.submit_gpfifo(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, w.len())],
            &mut bus,
        )
        .unwrap();

        let fill = 0x1122_3344u32.to_le_bytes();
        let expected: Vec<u8> = [fill, [0xAA; 4], fill, [0xAA; 4], fill].concat();
        assert_eq!(bus.read_vec(dst_va, 20), expected);
    }

    #[test]
    fn dma_gpfifo_reversed_pitch_roundtrip_p2p_p2bl_bl2p() {
        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x10_0000u64;
        let linear_va = 0x20_0000u64;
        let flipped_va = 0x21_0000u64;
        let tiled_va = 0x22_0000u64;
        for va in [pb_va, linear_va, flipped_va, tiled_va] {
            bus.map_region(va, 0x1000);
        }

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let pad = 0xAAu8;
        let linear = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let flipped = [9u8, 10, 11, 12, pad, pad, 5, 6, 7, 8, pad, pad, 1, 2, 3, 4];
        let mut seq = 1u64;

        let submit_dma = |exec: &mut MaxwellChannelExecutor,
                          bus: &mut MockGpuBus,
                          seq: &mut u64,
                          regs: &[(u16, u32)]|
         -> Result<SubmitStats, GpuExecError> {
            let mut w = Vec::new();
            push_one(
                &mut w,
                4,
                puller_method::SET_OBJECT,
                MaxwellEngineClass::MaxwellDma as u32,
            );
            for &(m, v) in regs {
                push_one(&mut w, 4, m, v);
            }
            bus.write_words(pb_va, &w);
            let s = WorkSeq::new(*seq);
            *seq += 1;
            exec.submit_gpfifo(s, &[make_gpfifo_entry(pb_va, w.len())], bus)
        };

        // 1. PitchToPitch: positive src -> negative dst (pitch_out = -6), preserving padding bytes.
        bus.write_gpu(GpuVAddr::new(linear_va), &linear).unwrap();
        bus.write_gpu(GpuVAddr::new(flipped_va), &[pad; 16])
            .unwrap();
        let launch_p2p = 2 | (1 << 7) | (1 << 8) | (1 << 9);
        submit_dma(
            &mut exec,
            &mut bus,
            &mut seq,
            &[
                (dma_reg::OFFSET_IN_HIGH, 0),
                (dma_reg::OFFSET_IN_LOW, linear_va as u32),
                (dma_reg::OFFSET_OUT_HIGH, 0),
                (dma_reg::OFFSET_OUT_LOW, (flipped_va + 12) as u32),
                (dma_reg::PITCH_IN, 4),
                (
                    dma_reg::PITCH_OUT,
                    u32::from_le_bytes((-6_i32).to_le_bytes()),
                ),
                (dma_reg::LINE_LENGTH_IN, 4),
                (dma_reg::LINE_COUNT, 3),
                (dma_reg::LAUNCH_DMA, launch_p2p),
            ],
        )
        .unwrap();
        assert_eq!(bus.read_vec(flipped_va, 16), flipped);

        // 2. PitchToPitch: negative src (pitch_in = -6) -> positive dst (unflips back to linear).
        bus.write_gpu(GpuVAddr::new(linear_va), &[0; 12]).unwrap();
        submit_dma(
            &mut exec,
            &mut bus,
            &mut seq,
            &[
                (dma_reg::OFFSET_IN_LOW, (flipped_va + 12) as u32),
                (dma_reg::OFFSET_OUT_LOW, linear_va as u32),
                (
                    dma_reg::PITCH_IN,
                    u32::from_le_bytes((-6_i32).to_le_bytes()),
                ),
                (dma_reg::PITCH_OUT, 4),
                (dma_reg::LAUNCH_DMA, launch_p2p),
            ],
        )
        .unwrap();
        assert_eq!(bus.read_vec(linear_va, 12), linear);

        // 3. PitchToBlockLinear: negative pitch_in = -6 from flipped -> tiled surface.
        let launch_p2bl = 2 | (1 << 7) | (1 << 9);
        submit_dma(
            &mut exec,
            &mut bus,
            &mut seq,
            &[
                (dma_reg::OFFSET_IN_LOW, (flipped_va + 12) as u32),
                (dma_reg::OFFSET_OUT_LOW, tiled_va as u32),
                (
                    dma_reg::PITCH_IN,
                    u32::from_le_bytes((-6_i32).to_le_bytes()),
                ),
                (dma_reg::DST_BLOCK_SIZE, 0),
                (dma_reg::DST_WIDTH, 4),
                (dma_reg::DST_HEIGHT, 3),
                (dma_reg::DST_DEPTH, 1),
                (dma_reg::DST_LAYER, 0),
                (dma_reg::DST_ORIGIN, 0),
                (dma_reg::LAUNCH_DMA, launch_p2bl),
            ],
        )
        .unwrap();

        // Read back BlockLinearToPitch with positive pitch_out = 4 -> exact unflipped linear.
        bus.write_gpu(GpuVAddr::new(linear_va), &[0; 12]).unwrap();
        let launch_bl2p = 2 | (1 << 8) | (1 << 9);
        submit_dma(
            &mut exec,
            &mut bus,
            &mut seq,
            &[
                (dma_reg::OFFSET_IN_LOW, tiled_va as u32),
                (dma_reg::OFFSET_OUT_LOW, linear_va as u32),
                (dma_reg::PITCH_OUT, 4),
                (dma_reg::SRC_BLOCK_SIZE, 0),
                (dma_reg::SRC_WIDTH, 4),
                (dma_reg::SRC_HEIGHT, 3),
                (dma_reg::SRC_DEPTH, 1),
                (dma_reg::SRC_LAYER, 0),
                (dma_reg::SRC_ORIGIN, 0),
                (dma_reg::LAUNCH_DMA, launch_bl2p),
            ],
        )
        .unwrap();
        assert_eq!(bus.read_vec(linear_va, 12), linear);

        // 4. BlockLinearToPitch: negative pitch_out = -6 -> exact flipped buffer with padding intact.
        bus.write_gpu(GpuVAddr::new(flipped_va), &[pad; 16])
            .unwrap();
        submit_dma(
            &mut exec,
            &mut bus,
            &mut seq,
            &[
                (dma_reg::OFFSET_IN_LOW, tiled_va as u32),
                (dma_reg::OFFSET_OUT_LOW, (flipped_va + 12) as u32),
                (
                    dma_reg::PITCH_OUT,
                    u32::from_le_bytes((-6_i32).to_le_bytes()),
                ),
                (dma_reg::LAUNCH_DMA, launch_bl2p),
            ],
        )
        .unwrap();
        assert_eq!(bus.read_vec(flipped_va, 16), flipped);
    }

    #[test]
    fn dma_gpfifo_negative_pitch_fail_closed_underflow_and_undersized() {
        use super::MaxwellFrontError;

        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x10_0000u64;
        bus.map_region(pb_va, 0x1000);
        let launch_p2p = 2 | (1 << 7) | (1 << 8) | (1 << 9);

        let mut run_case = |regs: &[(u16, u32)]| -> Result<SubmitStats, GpuExecError> {
            let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
            let mut w = Vec::new();
            push_one(
                &mut w,
                4,
                puller_method::SET_OBJECT,
                MaxwellEngineClass::MaxwellDma as u32,
            );
            for &(m, v) in regs {
                push_one(&mut w, 4, m, v);
            }
            bus.write_words(pb_va, &w);
            exec.submit_gpfifo(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, w.len())],
                &mut bus,
            )
        };

        // src_va underflow: 11 < (3 - 1) * 6 = 12.
        assert!(matches!(
            run_case(&[
                (dma_reg::OFFSET_IN_LOW, 11),
                (dma_reg::OFFSET_OUT_LOW, 0x1000),
                (
                    dma_reg::PITCH_IN,
                    u32::from_le_bytes((-6_i32).to_le_bytes())
                ),
                (dma_reg::PITCH_OUT, 6),
                (dma_reg::LINE_LENGTH_IN, 4),
                (dma_reg::LINE_COUNT, 3),
                (dma_reg::LAUNCH_DMA, launch_p2p),
            ]),
            Err(GpuExecError::Front(
                MaxwellFrontError::InvalidAddressRange {
                    context: "dma_copy_src",
                    ..
                }
            ))
        ));

        // dst_va underflow: 11 < (3 - 1) * 6 = 12.
        assert!(matches!(
            run_case(&[
                (dma_reg::OFFSET_IN_LOW, 0x1000),
                (dma_reg::OFFSET_OUT_LOW, 11),
                (dma_reg::PITCH_IN, 6),
                (
                    dma_reg::PITCH_OUT,
                    u32::from_le_bytes((-6_i32).to_le_bytes())
                ),
                (dma_reg::LINE_LENGTH_IN, 4),
                (dma_reg::LINE_COUNT, 3),
                (dma_reg::LAUNCH_DMA, launch_p2p),
            ]),
            Err(GpuExecError::Front(
                MaxwellFrontError::InvalidAddressRange {
                    context: "dma_copy_dst",
                    ..
                }
            ))
        ));

        // Undersized |pitch_in| < row_bytes when line_count > 1.
        assert!(matches!(
            run_case(&[
                (dma_reg::OFFSET_IN_LOW, 0x1000),
                (dma_reg::OFFSET_OUT_LOW, 0x2000),
                (
                    dma_reg::PITCH_IN,
                    u32::from_le_bytes((-3_i32).to_le_bytes())
                ),
                (dma_reg::PITCH_OUT, 4),
                (dma_reg::LINE_LENGTH_IN, 4),
                (dma_reg::LINE_COUNT, 2),
                (dma_reg::LAUNCH_DMA, launch_p2p),
            ]),
            Err(GpuExecError::Front(MaxwellFrontError::InvalidDmaConfig(_)))
        ));

        // Undersized |pitch_out| < row_bytes when line_count > 1.
        assert!(matches!(
            run_case(&[
                (dma_reg::OFFSET_IN_LOW, 0x1000),
                (dma_reg::OFFSET_OUT_LOW, 0x2000),
                (dma_reg::PITCH_IN, 4),
                (
                    dma_reg::PITCH_OUT,
                    u32::from_le_bytes((-3_i32).to_le_bytes())
                ),
                (dma_reg::LINE_LENGTH_IN, 4),
                (dma_reg::LINE_COUNT, 2),
                (dma_reg::LAUNCH_DMA, launch_p2p),
            ]),
            Err(GpuExecError::Front(MaxwellFrontError::InvalidDmaConfig(_)))
        ));
    }

    #[test]
    fn dma_gpfifo_volume_slice_origins_roundtrip_and_oob_fail_closed() {
        use super::MaxwellFrontError;

        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x10_0000u64;
        let slice_src_va = 0x20_0000u64;
        let slice_dst_va = 0x21_0000u64;
        let vol_va = 0x22_0000u64;
        for va in [pb_va, slice_src_va, slice_dst_va, vol_va] {
            bus.map_region(va, 0x2000);
        }

        // Volume: 8 B x 8 rows x 4 slices, block_depth_log2 = 1 (Vibeden@e6822ae5 geometry).
        let mut slice3 = [0u8; 64];
        for (idx, b) in slice3.iter_mut().enumerate() {
            *b = 0x80u8.wrapping_add(idx as u8);
        }
        let slice1 = [0x5Cu8; 64];
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut seq = 1u64;

        let submit_dma = |exec: &mut MaxwellChannelExecutor,
                          bus: &mut MockGpuBus,
                          seq: &mut u64,
                          regs: &[(u16, u32)]|
         -> Result<SubmitStats, GpuExecError> {
            let mut w = Vec::new();
            push_one(
                &mut w,
                4,
                puller_method::SET_OBJECT,
                MaxwellEngineClass::MaxwellDma as u32,
            );
            for &(m, v) in regs {
                push_one(&mut w, 4, m, v);
            }
            bus.write_words(pb_va, &w);
            let s = WorkSeq::new(*seq);
            *seq += 1;
            exec.submit_gpfifo(s, &[make_gpfifo_entry(pb_va, w.len())], bus)
        };

        let launch_p2bl = 2 | (1 << 7) | (1 << 9);
        let launch_bl2p = 2 | (1 << 8) | (1 << 9);

        // Upload slice 3 and slice 1 via PitchToBlockLinear.
        bus.write_gpu(GpuVAddr::new(slice_src_va), &slice3).unwrap();
        submit_dma(
            &mut exec,
            &mut bus,
            &mut seq,
            &[
                (dma_reg::OFFSET_IN_LOW, slice_src_va as u32),
                (dma_reg::OFFSET_OUT_LOW, vol_va as u32),
                (dma_reg::PITCH_IN, 8),
                (dma_reg::LINE_LENGTH_IN, 8),
                (dma_reg::LINE_COUNT, 8),
                (dma_reg::DST_BLOCK_SIZE, 1 << 8),
                (dma_reg::DST_WIDTH, 8),
                (dma_reg::DST_HEIGHT, 8),
                (dma_reg::DST_DEPTH, 4),
                (dma_reg::DST_LAYER, 3),
                (dma_reg::DST_ORIGIN, 0),
                (dma_reg::LAUNCH_DMA, launch_p2bl),
            ],
        )
        .unwrap();

        bus.write_gpu(GpuVAddr::new(slice_src_va), &slice1).unwrap();
        submit_dma(
            &mut exec,
            &mut bus,
            &mut seq,
            &[(dma_reg::DST_LAYER, 1), (dma_reg::LAUNCH_DMA, launch_p2bl)],
        )
        .unwrap();

        // Read back all 4 slices via BlockLinearToPitch and verify exact contents.
        let expected_slices: [&[u8; 64]; 4] = [&[0u8; 64], &slice1, &[0u8; 64], &slice3];
        for (layer, expected) in expected_slices.iter().enumerate() {
            bus.write_gpu(GpuVAddr::new(slice_dst_va), &[0xFF; 64])
                .unwrap();
            submit_dma(
                &mut exec,
                &mut bus,
                &mut seq,
                &[
                    (dma_reg::OFFSET_IN_LOW, vol_va as u32),
                    (dma_reg::OFFSET_OUT_LOW, slice_dst_va as u32),
                    (dma_reg::PITCH_OUT, 8),
                    (dma_reg::SRC_BLOCK_SIZE, 1 << 8),
                    (dma_reg::SRC_WIDTH, 8),
                    (dma_reg::SRC_HEIGHT, 8),
                    (dma_reg::SRC_DEPTH, 4),
                    (dma_reg::SRC_LAYER, layer as u32),
                    (dma_reg::SRC_ORIGIN, 0),
                    (dma_reg::LAUNCH_DMA, launch_bl2p),
                ],
            )
            .unwrap();
            assert_eq!(bus.read_vec(slice_dst_va, 64), expected.as_slice());
        }

        // Combined volume slice (layer = 3) + reversed pitch_out (-8) round-trip.
        bus.write_gpu(GpuVAddr::new(slice_dst_va), &[0; 64])
            .unwrap();
        submit_dma(
            &mut exec,
            &mut bus,
            &mut seq,
            &[
                (dma_reg::OFFSET_OUT_LOW, (slice_dst_va + 56) as u32),
                (
                    dma_reg::PITCH_OUT,
                    u32::from_le_bytes((-8_i32).to_le_bytes()),
                ),
                (dma_reg::SRC_LAYER, 3),
                (dma_reg::LAUNCH_DMA, launch_bl2p),
            ],
        )
        .unwrap();
        let reversed = bus.read_vec(slice_dst_va, 64);
        for row in 0..8 {
            assert_eq!(
                &reversed[row * 8..(row + 1) * 8],
                &slice3[(7 - row) * 8..(8 - row) * 8]
            );
        }

        // Out-of-bounds origin_z >= depth fails closed for both src and dst.
        assert!(matches!(
            submit_dma(
                &mut exec,
                &mut bus,
                &mut seq,
                &[(dma_reg::SRC_LAYER, 4), (dma_reg::LAUNCH_DMA, launch_bl2p)],
            ),
            Err(GpuExecError::Front(MaxwellFrontError::InvalidDmaConfig(_)))
        ));
        exec.reset().unwrap();
        assert!(matches!(
            submit_dma(
                &mut exec,
                &mut bus,
                &mut seq,
                &[
                    (dma_reg::OFFSET_IN_LOW, slice_src_va as u32),
                    (dma_reg::OFFSET_OUT_LOW, vol_va as u32),
                    (dma_reg::PITCH_IN, 8),
                    (dma_reg::LINE_LENGTH_IN, 8),
                    (dma_reg::LINE_COUNT, 8),
                    (dma_reg::DST_BLOCK_SIZE, 1 << 8),
                    (dma_reg::DST_WIDTH, 8),
                    (dma_reg::DST_HEIGHT, 8),
                    (dma_reg::DST_DEPTH, 4),
                    (dma_reg::DST_LAYER, 4),
                    (dma_reg::LAUNCH_DMA, launch_p2bl),
                ],
            ),
            Err(GpuExecError::Front(MaxwellFrontError::InvalidDmaConfig(_)))
        ));
    }

    #[test]
    fn gpfifo_subchannel_b1c0_compute_launch_dispatches_to_compute_sink() {
        use crate::maxwell::{
            KeplerComputeDispatchSnapshot, KeplerComputeSink, QMD_WORDS, QmdVersion,
            maxwell_compute_reg,
        };

        struct CaptureComputeSink {
            dispatches: Vec<KeplerComputeDispatchSnapshot>,
        }
        impl KeplerComputeSink for CaptureComputeSink {
            fn dispatch(
                &mut self,
                snapshot: &KeplerComputeDispatchSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.dispatches.push(*snapshot);
                Ok(())
            }
        }

        let mut bus = MockGpuBus::new(0);
        let qmd_va = 0x2_0000_u64;
        let pb_va = 0x1_0000_u64;
        bus.map_region(pb_va, 0x1000);
        bus.map_region(qmd_va, 0x1000);
        let mut qmd = [0_u32; QMD_WORDS];
        qmd[8] = 0x400; // program_offset
        qmd[12] = 4; // grid_x
        qmd[13] = (2_u32 << 16) | 3; // grid_z=2, grid_y=3
        qmd[18] = (8_u32 << 16) | 0x06; // block_x=8, QMD v0.6
        qmd[19] = (1_u32 << 16) | 4; // block_z=1, block_y=4
        bus.write_words(qmd_va, &qmd);

        let mut words = Vec::new();
        push_one(
            &mut words,
            1,
            0x0000,
            MaxwellEngineClass::MaxwellCompute as u32,
        );
        push_one(&mut words, 1, maxwell_compute_reg::PROGRAM_REGION_BASE, 0);
        push_one(
            &mut words,
            1,
            maxwell_compute_reg::PROGRAM_REGION_LOW,
            0x4_0000,
        );
        push_one(
            &mut words,
            1,
            maxwell_compute_reg::LAUNCH_DESC_ADDRESS,
            u32::try_from(qmd_va >> 8).unwrap(),
        );
        push_one(
            &mut words,
            1,
            maxwell_compute_reg::SEND_SIGNALING_PCAS_B,
            maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
        );
        bus.write_words(pb_va, &words);

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink_3d = super::FailClosed3dSink;
        let mut compute_sink = CaptureComputeSink {
            dispatches: Vec::new(),
        };
        let stats = exec
            .submit_gpfifo_with_sinks(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
                &mut sink_3d,
                &mut compute_sink,
            )
            .unwrap();
        assert_eq!(stats.compute_dispatches, 1);
        assert_eq!(compute_sink.dispatches.len(), 1);
        assert_eq!(compute_sink.dispatches[0].qmd.version, QmdVersion::V0_6);
        assert_eq!(
            compute_sink.dispatches[0].program_address,
            GpuVAddr::new(0x4_0400)
        );
        assert_eq!(compute_sink.dispatches[0].qmd.cta_raster_dim, [4, 3, 2]);
        assert_eq!(compute_sink.dispatches[0].qmd.cta_thread_dim, [8, 4, 1]);
    }

    #[test]
    fn gpfifo_fermi2d_clip_rect_restricts_written_pixels() {
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x2_0000_u64;
        let dst_va = 0x3_0000_u64;
        let pb_va = 0x1_0000_u64;
        bus.map_region(pb_va, 0x1000);
        bus.map_region(src_va, 0x1000);
        bus.map_region(dst_va, 0x1000);

        // 4x4 RGBA8 source filled with 0xAABBCCDD; 4x4 dst initialized with 0x11223344.
        let src_words = [0xAABB_CCDD_u32; 16];
        let dst_words = [0x1122_3344_u32; 16];
        bus.write_words(src_va, &src_words);
        bus.write_words(dst_va, &dst_words);

        let mut words = Vec::new();
        push_one(&mut words, 3, 0x0000, MaxwellEngineClass::Fermi2d as u32);
        for (base, va) in [
            (fermi2d_reg::SRC_BASE, src_va),
            (fermi2d_reg::DST_BASE, dst_va),
        ] {
            push_one(&mut words, 3, base, 0xD5); // R8G8B8A8_UNORM
            push_one(&mut words, 3, base + 1, 1); // linear
            push_one(&mut words, 3, base + 3, 1); // depth
            push_one(&mut words, 3, base + 5, 16); // pitch = 4 * 4
            push_one(&mut words, 3, base + 6, 4); // width
            push_one(&mut words, 3, base + 7, 4); // height
            push_one(&mut words, 3, base + 8, 0);
            push_one(&mut words, 3, base + 9, va as u32);
        }
        // Clip to interior 2x2 rect [1, 3) x [1, 3).
        push_one(&mut words, 3, fermi2d_reg::OPERATION, 3);
        push_one(&mut words, 3, fermi2d_reg::CLIP_X0, 1);
        push_one(&mut words, 3, fermi2d_reg::CLIP_Y0, 1);
        push_one(&mut words, 3, fermi2d_reg::CLIP_WIDTH, 2);
        push_one(&mut words, 3, fermi2d_reg::CLIP_HEIGHT, 2);
        push_one(&mut words, 3, fermi2d_reg::CLIP_ENABLE, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 4);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 4);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0);
        bus.write_words(pb_va, &words);

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let stats = exec
            .submit_gpfifo(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
            )
            .unwrap();
        assert_eq!(stats.blits_2d, 1);

        for y in 0..4_u32 {
            for x in 0..4_u32 {
                let mut px = [0_u8; 4];
                let off = u64::from((y * 4 + x) * 4);
                bus.read_gpu(GpuVAddr::new(dst_va + off), &mut px).unwrap();
                let got = u32::from_le_bytes(px);
                let expected = if (1..3).contains(&x) && (1..3).contains(&y) {
                    0xAABB_CCDD
                } else {
                    0x1122_3344
                };
                assert_eq!(got, expected, "pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn gpfifo_with_all_sinks_routes_fermi2d_to_sink_and_fail_closed_sink_rejects() {
        use super::{FailClosedFermi2dSink, Fermi2dBlitSink};
        use crate::maxwell::{FailClosedComputeSink, Maxwell2dBlitOp};

        struct Capture2dSink {
            blits: Vec<Maxwell2dBlitOp>,
        }
        impl Fermi2dBlitSink for Capture2dSink {
            fn blit_2d(
                &mut self,
                op: &Maxwell2dBlitOp,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.blits.push(op.clone());
                Ok(())
            }
        }

        let mut bus = MockGpuBus::new(0);
        let src_va = 0x2_0000_u64;
        let dst_va = 0x3_0000_u64;
        let pb_va = 0x1_0000_u64;
        bus.map_region(pb_va, 0x1000);
        bus.map_region(src_va, 0x1000);
        bus.map_region(dst_va, 0x1000);

        let mut words = Vec::new();
        push_one(&mut words, 3, 0x0000, MaxwellEngineClass::Fermi2d as u32);
        for (base, va) in [
            (fermi2d_reg::SRC_BASE, src_va),
            (fermi2d_reg::DST_BASE, dst_va),
        ] {
            push_one(&mut words, 3, base, 0xD5);
            push_one(&mut words, 3, base + 1, 1);
            push_one(&mut words, 3, base + 3, 1);
            push_one(&mut words, 3, base + 5, 16);
            push_one(&mut words, 3, base + 6, 4);
            push_one(&mut words, 3, base + 7, 4);
            push_one(&mut words, 3, base + 8, 0);
            push_one(&mut words, 3, base + 9, va as u32);
        }
        push_one(&mut words, 3, fermi2d_reg::OPERATION, 3);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 4);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 4);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0);
        bus.write_words(pb_va, &words);

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink_3d = super::FailClosed3dSink;
        let mut sink_compute = FailClosedComputeSink;
        let mut sink_2d = Capture2dSink { blits: Vec::new() };
        let stats = exec
            .submit_gpfifo_with_all_sinks(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
                &mut sink_3d,
                &mut sink_compute,
                &mut sink_2d,
            )
            .unwrap();
        assert_eq!(stats.blits_2d, 1);
        assert_eq!(sink_2d.blits.len(), 1);
        assert_eq!(sink_2d.blits[0].src.address, GpuVAddr::new(src_va));
        assert_eq!(sink_2d.blits[0].dst.address, GpuVAddr::new(dst_va));

        // FailClosedFermi2dSink rejects with UnsupportedOp { op: "fermi2d_blit" }.
        let mut fail_2d = FailClosedFermi2dSink;
        let err = exec
            .submit_gpfifo_with_all_sinks(
                WorkSeq::new(2),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
                &mut sink_3d,
                &mut sink_compute,
                &mut fail_2d,
            )
            .unwrap_err();
        assert_eq!(err, GpuExecError::UnsupportedOp { op: "fermi2d_blit" });
    }

    #[test]
    fn fermi2d_sink_can_execute_false_falls_back_to_cpu_for_linear_and_fails_closed_for_bl() {
        use crate::maxwell::{FailClosedComputeSink, Maxwell2dBlitOp};

        struct RejectFallback2dSink;
        impl super::Fermi2dBlitSink for RejectFallback2dSink {
            fn can_execute_2d_blit(&self, _op: &Maxwell2dBlitOp) -> bool {
                false
            }
            fn blit_2d(
                &mut self,
                _op: &Maxwell2dBlitOp,
                _bus: &mut dyn super::GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Err(GpuExecError::UnsupportedOp {
                    op: "reject_fallback_2d_bl",
                })
            }
        }
        struct Accept2dSink;
        impl super::Fermi2dBlitSink for Accept2dSink {
            fn blit_2d(
                &mut self,
                _op: &Maxwell2dBlitOp,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }
        }
        let mut bus = MockGpuBus::new(0);
        let src_va = 0x2_0000_u64;
        let dst_va = 0x3_0000_u64;
        let pb_va = 0x1_0000_u64;
        bus.map_region(pb_va, 0x1000);
        bus.map_region(src_va, 0x1000);
        bus.map_region(dst_va, 0x1000);
        bus.write_gpu(GpuVAddr::new(src_va), &[0xAA, 0xBB, 0xCC, 0xDD])
            .unwrap();

        let mut words = Vec::new();
        push_one(&mut words, 3, 0x0000, MaxwellEngineClass::Fermi2d as u32);
        for (base, va) in [
            (fermi2d_reg::SRC_BASE, src_va),
            (fermi2d_reg::DST_BASE, dst_va),
        ] {
            push_one(&mut words, 3, base, 0xD5);
            push_one(&mut words, 3, base + 1, 1);
            push_one(&mut words, 3, base + 3, 1);
            push_one(&mut words, 3, base + 5, 16);
            push_one(&mut words, 3, base + 6, 4);
            push_one(&mut words, 3, base + 7, 4);
            push_one(&mut words, 3, base + 8, 0);
            push_one(&mut words, 3, base + 9, va as u32);
        }
        push_one(&mut words, 3, fermi2d_reg::OPERATION, 3);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 4);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 4);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0);
        bus.write_words(pb_va, &words);

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink_3d = super::FailClosed3dSink;
        let mut sink_compute = FailClosedComputeSink;
        let mut fb_sink = RejectFallback2dSink;
        let stats_fb = exec
            .submit_gpfifo_with_all_sinks(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
                &mut sink_3d,
                &mut sink_compute,
                &mut fb_sink,
            )
            .unwrap();
        assert_eq!(stats_fb.blits_2d, 1);
        assert_eq!(stats_fb.blits_2d_cpu_fallback, 1);
        let mut dst_px = [0_u8; 4];
        bus.read_gpu(GpuVAddr::new(dst_va), &mut dst_px).unwrap();
        assert_eq!(dst_px, [0xAA, 0xBB, 0xCC, 0xDD]);

        // BlockLinear destination also falls back cleanly to CPU `execute_blit2d` and increments
        // `blits_2d_cpu_fallback` (#315 [B1], #316 [B1]).
        bus.map_region(dst_va, 512);
        let mut bl_words = Vec::new();
        push_one(&mut bl_words, 3, fermi2d_reg::DST_BASE + 1, 0);
        push_one(
            &mut bl_words,
            3,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT,
            0,
        );
        bus.write_words(pb_va, &bl_words);
        let stats_bl = exec
            .submit_gpfifo_with_all_sinks(
                WorkSeq::new(2),
                &[make_gpfifo_entry(pb_va, bl_words.len())],
                &mut bus,
                &mut sink_3d,
                &mut sink_compute,
                &mut fb_sink,
            )
            .unwrap();
        assert_eq!(stats_bl.blits_2d, 1);
        assert_eq!(stats_bl.blits_2d_cpu_fallback, 1);
        let mut dst_bl_px = [0_u8; 4];
        bus.read_gpu(GpuVAddr::new(dst_va), &mut dst_bl_px).unwrap();
        assert_eq!(dst_bl_px, [0xAA, 0xBB, 0xCC, 0xDD]);

        // When a connected sink accepts the blit (`can_execute_2d_blit == true`), fallback count is 0.
        let mut ok_sink = Accept2dSink;
        let stats_ok = exec
            .submit_gpfifo_with_all_sinks(
                WorkSeq::new(3),
                &[make_gpfifo_entry(pb_va, bl_words.len())],
                &mut bus,
                &mut sink_3d,
                &mut sink_compute,
                &mut ok_sink,
            )
            .unwrap();
        assert_eq!(stats_ok.blits_2d, 1);
        assert_eq!(stats_ok.blits_2d_cpu_fallback, 0);
    }

    fn verify_subrect_against_oracle(
        rect: BlockLinearSubrect,
        tiled_len: usize,
        linear_len: usize,
    ) {
        let pre_tiled: Vec<u8> = (0..tiled_len)
            .map(|i| ((i * 73 + 91) & 0xFF) as u8)
            .collect();
        let src_linear: Vec<u8> = (0..linear_len)
            .map(|i| ((i * 131 + 17) & 0xFF) as u8)
            .collect();
        let pre_linear: Vec<u8> = (0..linear_len)
            .map(|i| ((i * 59 + 3) & 0xFF) as u8)
            .collect();

        let mut oracle_tiled = pre_tiled.clone();
        let mut oracle_linear = pre_linear.clone();

        let surf = rect.surface;
        let mut unprocessed = rect.num_lines;
        let max_lines = surf.height.saturating_sub(rect.origin_y);
        let extent_y = rect.num_lines.min(max_lines);
        for z in rect.origin_z..surf.depth {
            let lines_in_y = unprocessed.min(extent_y);
            for line in 0..lines_in_y {
                let y = rect.origin_y + line;
                let linear_row = if rect.reverse_linear_rows {
                    (unprocessed - line - 1) as usize
                } else {
                    ((z - rect.origin_z) * surf.height + line) as usize
                };
                let linear_row_off = linear_row * (rect.pitch_linear as usize);
                for col in 0..rect.extent_x_bytes {
                    let tiled_off =
                        block_linear_byte_offset(surf, rect.origin_x_bytes + col, y, z).unwrap();
                    let lin_off = linear_row_off + (col as usize);
                    oracle_tiled[tiled_off] = src_linear[lin_off];
                }
            }
            unprocessed -= lines_in_y;
            if unprocessed == 0 {
                break;
            }
        }
        assert_eq!(unprocessed, 0);

        let mut actual_tiled = pre_tiled;
        swizzle_subrect(&mut actual_tiled, &src_linear, rect).unwrap();
        assert_eq!(actual_tiled, oracle_tiled, "swizzle mismatch for {rect:?}");

        // Build expected unswizzle output from `oracle_tiled` into `oracle_linear`.
        let mut unprocessed_un = rect.num_lines;
        for z in rect.origin_z..surf.depth {
            let lines_in_y = unprocessed_un.min(extent_y);
            for line in 0..lines_in_y {
                let y = rect.origin_y + line;
                let linear_row = if rect.reverse_linear_rows {
                    (unprocessed_un - line - 1) as usize
                } else {
                    ((z - rect.origin_z) * surf.height + line) as usize
                };
                let linear_row_off = linear_row * (rect.pitch_linear as usize);
                for col in 0..rect.extent_x_bytes {
                    let tiled_off =
                        block_linear_byte_offset(surf, rect.origin_x_bytes + col, y, z).unwrap();
                    let lin_off = linear_row_off + (col as usize);
                    oracle_linear[lin_off] = oracle_tiled[tiled_off];
                }
            }
            unprocessed_un -= lines_in_y;
            if unprocessed_un == 0 {
                break;
            }
        }

        let mut actual_linear = pre_linear;
        unswizzle_subrect(&mut actual_linear, &oracle_tiled, rect).unwrap();
        assert_eq!(
            actual_linear, oracle_linear,
            "unswizzle mismatch for {rect:?}"
        );
    }

    #[test]
    fn fast_block_linear_subrect_matches_oracle_x_origins_and_widths() {
        let surf = BlockLinearSurfaceDesc {
            width_bytes: 384,
            height: 16,
            depth: 1,
            block_height_log2: 1,
            block_depth_log2: 0,
        };
        let tiled_len = block_linear_footprint_bytes(
            surf.width_bytes,
            surf.height,
            surf.depth,
            surf.block_height_log2,
            surf.block_depth_log2,
        )
        .unwrap()
        .get() as usize;

        for origin_x in [0_u32, 1, 7, 15, 16, 17, 31, 32, 48, 63] {
            for extent_x in [1_u32, 5, 15, 16, 17, 63, 64, 65, 130, 256] {
                for reverse in [false, true] {
                    let pitch = extent_x + 19;
                    let num_lines = 5;
                    let linear_len = (num_lines as usize) * (pitch as usize);
                    verify_subrect_against_oracle(
                        BlockLinearSubrect {
                            surface: surf,
                            origin_x_bytes: origin_x,
                            origin_y: 3,
                            origin_z: 0,
                            extent_x_bytes: extent_x,
                            num_lines,
                            pitch_linear: pitch,
                            reverse_linear_rows: reverse,
                        },
                        tiled_len,
                        linear_len,
                    );
                }
            }
        }
    }

    #[test]
    fn fast_block_linear_subrect_matches_oracle_3d_slices_and_block_log2() {
        for bh in 0_u8..=5 {
            for bd in 0_u8..=2 {
                let surf = BlockLinearSurfaceDesc {
                    width_bytes: 192,
                    height: 12,
                    depth: 4,
                    block_height_log2: bh,
                    block_depth_log2: bd,
                };
                let tiled_len =
                    block_linear_footprint_bytes(surf.width_bytes, surf.height, surf.depth, bh, bd)
                        .unwrap()
                        .get() as usize;

                for origin_y in 0_u32..=9 {
                    let origin_z = origin_y % 3;
                    let max_rows_in_rect = (surf.depth - origin_z) * (surf.height - origin_y);
                    let num_lines = 11_u32.min(max_rows_in_rect);
                    let extent_x = 97;
                    let pitch = extent_x + 13;
                    let per_slice = surf.height - origin_y;
                    let slices_touched = num_lines.div_ceil(per_slice);
                    let max_linear_rows = if origin_y % 2 == 1 {
                        num_lines
                    } else {
                        slices_touched * surf.height
                    };
                    let linear_len = (max_linear_rows as usize) * (pitch as usize);
                    verify_subrect_against_oracle(
                        BlockLinearSubrect {
                            surface: surf,
                            origin_x_bytes: (origin_y * 7) % 64,
                            origin_y,
                            origin_z,
                            extent_x_bytes: extent_x,
                            num_lines,
                            pitch_linear: pitch,
                            reverse_linear_rows: origin_y % 2 == 1,
                        },
                        tiled_len,
                        linear_len,
                    );
                }
            }
        }
    }

    #[test]
    fn fast_block_linear_subrect_rejects_short_buffers_and_invalid_log2() {
        let surf = BlockLinearSurfaceDesc {
            width_bytes: 128,
            height: 8,
            depth: 1,
            block_height_log2: 0,
            block_depth_log2: 0,
        };
        let rect = BlockLinearSubrect {
            surface: surf,
            origin_x_bytes: 0,
            origin_y: 0,
            origin_z: 0,
            extent_x_bytes: 128,
            num_lines: 8,
            pitch_linear: 128,
            reverse_linear_rows: false,
        };
        let full_tiled_len = block_linear_footprint_bytes(128, 8, 1, 0, 0).unwrap().get() as usize;
        let full_linear_len = 1024_usize;

        let mut short_tiled = vec![0_u8; full_tiled_len - 1];
        let full_linear = vec![0_u8; full_linear_len];
        assert!(matches!(
            swizzle_subrect(&mut short_tiled, &full_linear, rect),
            Err(GpuExecError::InvalidSurface(_))
        ));
        assert!(matches!(
            unswizzle_subrect(&mut vec![0_u8; full_linear_len], &short_tiled, rect),
            Err(GpuExecError::InvalidSurface(_))
        ));

        let mut full_tiled = vec![0_u8; full_tiled_len];
        let short_linear = vec![0_u8; full_linear_len - 1];
        assert!(matches!(
            swizzle_subrect(&mut full_tiled, &short_linear, rect),
            Err(GpuExecError::InvalidSurface(_))
        ));
        assert!(matches!(
            unswizzle_subrect(&mut vec![0_u8; full_linear_len - 1], &full_tiled, rect),
            Err(GpuExecError::InvalidSurface(_))
        ));

        let bad_bh = BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                block_height_log2: 6,
                ..surf
            },
            ..rect
        };
        assert!(matches!(
            swizzle_subrect(&mut full_tiled, &full_linear, bad_bh),
            Err(GpuExecError::InvalidSurface(_))
        ));
        let bad_depth = BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                block_depth_log2: 6,
                ..surf
            },
            ..rect
        };
        assert!(matches!(
            unswizzle_subrect(&mut vec![0_u8; full_linear_len], &full_tiled, bad_depth),
            Err(GpuExecError::InvalidSurface(_))
        ));
    }

    #[test]
    fn gpu_memory_bus_default_residency_and_epoch_methods() {
        use viberden_types::{ContentEpoch, PageIndex};

        struct MinimalBus {
            epoch_valid: bool,
        }
        impl GpuMemoryReader for MinimalBus {
            fn read_gpu(&mut self, _gpu_va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
        }
        impl GpuMemoryBus for MinimalBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn validate_gpu_page_epochs(&self, _stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                self.epoch_valid
            }
        }

        let stamps = [(PageIndex::new(1), ContentEpoch::new(2))];
        let mut bus_ok = MinimalBus { epoch_valid: true };
        assert!(bus_ok.validate_gpu_page_epochs_for_range(
            GpuVAddr::new(0x1000),
            ByteLen::new(4096),
            &stamps
        ));
        let bus_stale = MinimalBus { epoch_valid: false };
        assert!(!bus_stale.validate_gpu_page_epochs_for_range(
            GpuVAddr::new(0x1000),
            ByteLen::new(4096),
            &stamps
        ));

        let mut out = Vec::new();
        assert_eq!(
            bus_ok.resolve_gpu_physical_ranges(GpuVAddr::new(0x1000), ByteLen::new(4096), &mut out),
            Ok(())
        );
        assert_eq!(out, [] as [(u64, u64); 0]);
        assert_eq!(
            bus_ok.mark_gpu_image_producer_ranges(1, &[(0x1000, 4096)], WorkSeq::new(5)),
            Ok(())
        );
        assert_eq!(
            bus_ok.land_gpu_image_producer_ranges(1, &[(0x1000, &[0xAA_u8; 4])], true),
            Ok(true)
        );
    }

    #[test]
    fn turing_gob_swizzle_unswizzle_matches_oracle_and_ampere_dma_round_trip() {
        use super::{
            block_linear_byte_offset_turing, swizzle_subrect_turing, unswizzle_subrect_turing,
        };

        // 1. Verify fast Turing swizzle/unswizzle matches byte-by-byte oracle across unaligned head,
        //    64B-aligned middle, unaligned tail, and multiple 3D slices!
        let surface = BlockLinearSurfaceDesc {
            width_bytes: 192,
            height: 16,
            depth: 2,
            block_height_log2: 1,
            block_depth_log2: 1,
        };
        let footprint = usize::try_from(
            block_linear_footprint_bytes(
                surface.width_bytes,
                surface.height,
                surface.depth,
                surface.block_height_log2,
                surface.block_depth_log2,
            )
            .unwrap()
            .get(),
        )
        .unwrap();

        let rect = BlockLinearSubrect {
            surface,
            origin_x_bytes: 20, // unaligned head (20..64) + aligned middle (64..128) + tail (128..156)
            origin_y: 2,
            origin_z: 0,
            extent_x_bytes: 136,
            num_lines: 12,
            pitch_linear: 144,
            reverse_linear_rows: false,
        };

        let mut src_linear = vec![0_u8; (rect.num_lines as usize) * (rect.pitch_linear as usize)];
        for (i, b) in src_linear.iter_mut().enumerate() {
            *b = u8::try_from((i.wrapping_mul(37).wrapping_add(13)) & 0xFF).unwrap();
        }

        let mut tiled_turing = vec![0xA5_u8; footprint];
        swizzle_subrect_turing(&mut tiled_turing, &src_linear, rect).unwrap();

        // Compare against Maxwell swizzle: must differ because bit 5 <-> bit 6 swapped!
        let mut tiled_maxwell = vec![0xA5_u8; footprint];
        swizzle_subrect(&mut tiled_maxwell, &src_linear, rect).unwrap();
        assert_ne!(tiled_turing, tiled_maxwell);

        // Byte-by-byte oracle check against `block_linear_byte_offset_turing`.
        for line in 0..rect.num_lines {
            let y = rect.origin_y + line;
            for dx in 0..rect.extent_x_bytes {
                let x = rect.origin_x_bytes + dx;
                let expected =
                    src_linear[(line as usize) * (rect.pitch_linear as usize) + (dx as usize)];
                let off = block_linear_byte_offset_turing(surface, x, y, 0).unwrap();
                assert_eq!(tiled_turing[off], expected, "mismatch at ({x}, {y})");
            }
        }

        // Unswizzle round-trip must recover every byte identically!
        let mut dst_linear = vec![0_u8; src_linear.len()];
        unswizzle_subrect_turing(&mut dst_linear, &tiled_turing, rect).unwrap();
        for line in 0..rect.num_lines as usize {
            let row_start = line * (rect.pitch_linear as usize);
            let row_end = row_start + (rect.extent_x_bytes as usize);
            assert_eq!(
                dst_linear[row_start..row_end],
                src_linear[row_start..row_end]
            );
        }

        // 2. End-to-end 0xC7B5 Ampere DMA Pitch -> BlockLinear -> Pitch + NV01_TIMER + 0xC56F via MaxwellChannelExecutor.
        let mut bus = MockGpuBus::new(1_000_000);
        let pb_va = 0x0010_0000_u64;
        let lin_src_va = 0x0020_0000_u64;
        let tiled_va = 0x0030_0000_u64;
        let lin_dst_va = 0x0040_0000_u64;
        let w = 64_u32;
        let h = 8_u32;
        let bl_size =
            usize::try_from(block_linear_footprint_bytes(w, h, 1, 0, 0).unwrap().get()).unwrap();
        let payload: Vec<u8> = (0..(w * h) as usize)
            .map(|i| u8::try_from((i.wrapping_mul(17).wrapping_add(3)) & 0xFF).unwrap())
            .collect();
        bus.map_region(pb_va, 0x1000);
        bus.map_region(lin_src_va, payload.len());
        bus.write_gpu(GpuVAddr::new(lin_src_va), &payload).unwrap();
        bus.map_region(tiled_va, bl_size);
        bus.map_region(lin_dst_va, payload.len());

        let mut words = Vec::new();
        // Bind Ampere DMA (0xC7B5), NV01_TIMER (0x0004), and AMPERE_CHANNEL_GPFIFO_A (0xC56F).
        push_one(&mut words, 0, 0x0000, 0xC7B5);
        push_one(&mut words, 1, 0x0000, 0x0004);
        push_one(&mut words, 2, 0x0000, 0xC56F);
        // Harmless no-op writes on NV01_TIMER and 0xC56F.
        push_one(&mut words, 1, 0x0040, 0);
        push_one(&mut words, 2, 0x0040, 0);

        // Pitch -> BlockLinear via 0xC7B5 (Turing GOB swap).
        push_one(&mut words, 0, dma_reg::OFFSET_IN_HIGH, 0);
        push_one(
            &mut words,
            0,
            dma_reg::OFFSET_IN_LOW,
            u32::try_from(lin_src_va).unwrap(),
        );
        push_one(&mut words, 0, dma_reg::OFFSET_OUT_HIGH, 0);
        push_one(
            &mut words,
            0,
            dma_reg::OFFSET_OUT_LOW,
            u32::try_from(tiled_va).unwrap(),
        );
        push_one(&mut words, 0, dma_reg::PITCH_IN, w);
        push_one(&mut words, 0, dma_reg::LINE_LENGTH_IN, w);
        push_one(&mut words, 0, dma_reg::LINE_COUNT, h);
        push_one(&mut words, 0, dma_reg::DST_BLOCK_SIZE, 0);
        push_one(&mut words, 0, dma_reg::DST_WIDTH, w);
        push_one(&mut words, 0, dma_reg::DST_HEIGHT, h);
        push_one(&mut words, 0, dma_reg::DST_DEPTH, 1);
        push_one(&mut words, 0, dma_reg::DST_LAYER, 0);
        push_one(&mut words, 0, dma_reg::DST_ORIGIN, 0);
        // Pipelined | src=Pitch (bit 7) | dst=BlockLinear (bit 8=0) | multi_line (bit 9)
        push_one(&mut words, 0, dma_reg::LAUNCH_DMA, 1 | (1 << 7) | (1 << 9));

        // BlockLinear -> Pitch via 0xC7B5 (Turing GOB swap).
        push_one(
            &mut words,
            0,
            dma_reg::OFFSET_IN_LOW,
            u32::try_from(tiled_va).unwrap(),
        );
        push_one(
            &mut words,
            0,
            dma_reg::OFFSET_OUT_LOW,
            u32::try_from(lin_dst_va).unwrap(),
        );
        push_one(&mut words, 0, dma_reg::PITCH_OUT, w);
        push_one(&mut words, 0, dma_reg::SRC_BLOCK_SIZE, 0);
        push_one(&mut words, 0, dma_reg::SRC_WIDTH, w);
        push_one(&mut words, 0, dma_reg::SRC_HEIGHT, h);
        push_one(&mut words, 0, dma_reg::SRC_DEPTH, 1);
        push_one(&mut words, 0, dma_reg::SRC_LAYER, 0);
        push_one(&mut words, 0, dma_reg::SRC_ORIGIN, 0);
        // Pipelined | src=BlockLinear (bit 7=0) | dst=Pitch (bit 8) | multi_line (bit 9)
        push_one(&mut words, 0, dma_reg::LAUNCH_DMA, 1 | (1 << 8) | (1 << 9));
        let pb_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        bus.write_gpu(GpuVAddr::new(pb_va), &pb_bytes).unwrap();

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let stats = exec
            .submit_gpfifo(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
            )
            .unwrap();
        assert_eq!(stats.dma_copies, 2);
        assert!(exec.puller().is_native_ampere_mode());

        // Verify intermediate tiled memory uses Turing GOB layout (NOT Maxwell!).
        let mut tiled_actual = vec![0_u8; bl_size];
        bus.read_gpu(GpuVAddr::new(tiled_va), &mut tiled_actual)
            .unwrap();
        let mut expected_turing = vec![0_u8; bl_size];
        let full_rect = BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                width_bytes: w,
                height: h,
                depth: 1,
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            origin_x_bytes: 0,
            origin_y: 0,
            origin_z: 0,
            extent_x_bytes: w,
            num_lines: h,
            pitch_linear: w,
            reverse_linear_rows: false,
        };
        swizzle_subrect_turing(&mut expected_turing, &payload, full_rect).unwrap();
        assert_eq!(tiled_actual, expected_turing);

        // Verify Pitch -> Turing BL -> Pitch recovered exact bytes!
        let mut recovered = vec![0_u8; payload.len()];
        bus.read_gpu(GpuVAddr::new(lin_dst_va), &mut recovered)
            .unwrap();
        assert_eq!(recovered, payload);
    }

    #[test]
    fn fermi2d_cpu_fallback_calls_prepare_hook_before_reading_bus() {
        use crate::maxwell::{FailClosedComputeSink, Maxwell2dBlitOp};

        struct PrepareFallback2dSink {
            prepare_calls: u32,
            pixel_to_land: [u8; 4],
            fail_prepare: bool,
        }

        impl super::Fermi2dBlitSink for PrepareFallback2dSink {
            fn can_execute_2d_blit(&self, _op: &Maxwell2dBlitOp) -> bool {
                false
            }

            fn prepare_cpu_fallback_2d_blit(
                &mut self,
                op: &Maxwell2dBlitOp,
                bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.prepare_calls = self.prepare_calls.saturating_add(1);
                if self.fail_prepare {
                    return Err(GpuExecError::InvalidSurface("prepare_failed"));
                }
                // Simulate landing a resident GPU RT into guest RAM right before CPU fallback reads it.
                bus.write_gpu(op.src.address, &self.pixel_to_land)
            }

            fn blit_2d(
                &mut self,
                _op: &Maxwell2dBlitOp,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Err(GpuExecError::UnsupportedOp { op: "unexpected" })
            }
        }

        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x0001_0000_u64;
        let src_va = 0x0002_0000_u64;
        let dst_va = 0x0003_0000_u64;
        bus.map_region(pb_va, 0x1000);
        bus.map_region(src_va, 64);
        bus.map_region(dst_va, 64);

        let mut words = Vec::new();
        push_one(&mut words, 3, 0x0000, MaxwellEngineClass::Fermi2d as u32);
        for (base, va) in [
            (fermi2d_reg::SRC_BASE, src_va),
            (fermi2d_reg::DST_BASE, dst_va),
        ] {
            push_one(&mut words, 3, base, 0xD5);
            push_one(&mut words, 3, base + 1, 1);
            push_one(&mut words, 3, base + 3, 1);
            push_one(&mut words, 3, base + 5, 16);
            push_one(&mut words, 3, base + 6, 4);
            push_one(&mut words, 3, base + 7, 4);
            push_one(&mut words, 3, base + 8, 0);
            push_one(&mut words, 3, base + 9, u32::try_from(va).unwrap());
        }
        push_one(&mut words, 3, fermi2d_reg::OPERATION, 3);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 4);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 4);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0);
        bus.write_words(pb_va, &words);

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink_3d = super::FailClosed3dSink;
        let mut sink_compute = FailClosedComputeSink;
        let mut prep_sink = PrepareFallback2dSink {
            prepare_calls: 0,
            pixel_to_land: [0x11, 0x22, 0x33, 0x44],
            fail_prepare: false,
        };
        let stats = exec
            .submit_gpfifo_with_all_sinks(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
                &mut sink_3d,
                &mut sink_compute,
                &mut prep_sink,
            )
            .unwrap();
        assert_eq!(stats.blits_2d, 1);
        assert_eq!(stats.blits_2d_cpu_fallback, 1);
        assert_eq!(prep_sink.prepare_calls, 1);
        let mut dst_px = [0_u8; 4];
        bus.read_gpu(GpuVAddr::new(dst_va), &mut dst_px).unwrap();
        assert_eq!(dst_px, [0x11, 0x22, 0x33, 0x44]);

        // Error from `prepare_cpu_fallback_2d_blit` aborts before CPU fallback runs.
        let mut err_sink = PrepareFallback2dSink {
            prepare_calls: 0,
            pixel_to_land: [0x99, 0x88, 0x77, 0x66],
            fail_prepare: true,
        };
        let err = exec.submit_gpfifo_with_all_sinks(
            WorkSeq::new(2),
            &[make_gpfifo_entry(pb_va, words.len())],
            &mut bus,
            &mut sink_3d,
            &mut sink_compute,
            &mut err_sink,
        );
        assert_eq!(err, Err(GpuExecError::InvalidSurface("prepare_failed")));
        assert_eq!(err_sink.prepare_calls, 1);
    }

    #[test]
    fn fermi2d_blit_uses_turing_gob_swap_in_native_ampere_mode() {
        use super::swizzle_subrect_turing;

        let mut bus = MockGpuBus::new(0);
        let pb_va = 0x0001_0000_u64;
        let src_bl_va = 0x0002_0000_u64;
        let dst_bl_va = 0x0003_0000_u64;
        let dst_lin_va = 0x0004_0000_u64;
        let width = 16_u32;
        let height = 8_u32;
        let row_bytes = width * 4;
        let bl_size = usize::try_from(
            block_linear_footprint_bytes(row_bytes, height, 1, 0, 0)
                .unwrap()
                .get(),
        )
        .unwrap();
        bus.map_region(pb_va, 0x1000);
        bus.map_region(src_bl_va, bl_size);
        bus.map_region(dst_bl_va, bl_size);
        bus.map_region(dst_lin_va, bl_size);

        let linear_src: Vec<u8> = (0..usize::try_from(row_bytes * height).unwrap())
            .map(|i| u8::try_from((i.wrapping_mul(37).wrapping_add(13)) & 0xFF).unwrap())
            .collect();
        let full_rect = BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                width_bytes: row_bytes,
                height,
                depth: 1,
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            origin_x_bytes: 0,
            origin_y: 0,
            origin_z: 0,
            extent_x_bytes: row_bytes,
            num_lines: height,
            pitch_linear: row_bytes,
            reverse_linear_rows: false,
        };
        let mut src_turing = vec![0_u8; bl_size];
        swizzle_subrect_turing(&mut src_turing, &linear_src, full_rect).unwrap();
        let mut src_maxwell = vec![0_u8; bl_size];
        swizzle_subrect(&mut src_maxwell, &linear_src, full_rect).unwrap();
        assert_ne!(src_turing, src_maxwell);
        bus.write_gpu(GpuVAddr::new(src_bl_va), &src_turing)
            .unwrap();

        let mut words = Vec::new();
        // Bind Ampere 3D (0xC797) to activate native Ampere mode (Turing GOB swap), plus Fermi 2D.
        push_one(&mut words, 0, 0x0000, MaxwellEngineClass::Ampere3d as u32);
        push_one(&mut words, 3, 0x0000, MaxwellEngineClass::Fermi2d as u32);
        // 1) BlockLinear -> BlockLinear blit (both read and write must use Turing GOB swap).
        for (base, va) in [
            (fermi2d_reg::SRC_BASE, src_bl_va),
            (fermi2d_reg::DST_BASE, dst_bl_va),
        ] {
            push_one(&mut words, 3, base, 0xD5);
            push_one(&mut words, 3, base + 1, 0); // BlockLinear
            push_one(&mut words, 3, base + 2, 0); // block_height_log2 = 0, block_depth_log2 = 0
            push_one(&mut words, 3, base + 3, 1); // depth = 1
            push_one(&mut words, 3, base + 6, width);
            push_one(&mut words, 3, base + 7, height);
            push_one(&mut words, 3, base + 8, 0);
            push_one(&mut words, 3, base + 9, u32::try_from(va).unwrap());
        }
        push_one(&mut words, 3, fermi2d_reg::OPERATION, 3);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0);
        push_one(
            &mut words,
            3,
            fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH,
            width,
        );
        push_one(
            &mut words,
            3,
            fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT,
            height,
        );
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 0);
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0);

        // 2) BlockLinear (dst_bl_va) -> Linear (dst_lin_va) blit to verify Turing BL read decoding.
        push_one(
            &mut words,
            3,
            fermi2d_reg::SRC_BASE + 9,
            u32::try_from(dst_bl_va).unwrap(),
        );
        push_one(&mut words, 3, fermi2d_reg::DST_BASE + 1, 1); // Linear
        push_one(&mut words, 3, fermi2d_reg::DST_BASE + 5, row_bytes);
        push_one(
            &mut words,
            3,
            fermi2d_reg::DST_BASE + 9,
            u32::try_from(dst_lin_va).unwrap(),
        );
        push_one(&mut words, 3, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0);
        bus.write_words(pb_va, &words);

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let stats = exec
            .submit_gpfifo(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
            )
            .unwrap();
        assert!(exec.puller().is_native_ampere_mode());
        assert_eq!(stats.blits_2d, 2);

        let mut dst_bl_actual = vec![0_u8; bl_size];
        bus.read_gpu(GpuVAddr::new(dst_bl_va), &mut dst_bl_actual)
            .unwrap();
        assert_eq!(dst_bl_actual, src_turing);
        assert_ne!(dst_bl_actual, src_maxwell);

        let mut dst_lin_actual = vec![0_u8; linear_src.len()];
        bus.read_gpu(GpuVAddr::new(dst_lin_va), &mut dst_lin_actual)
            .unwrap();
        assert_eq!(dst_lin_actual, linear_src);
    }

    #[test]
    fn carried_compute_macro_keeps_emitting_after_front_qmd_miss() {
        use std::sync::{Arc, Mutex};

        use super::WritePos;
        use super::{
            BackOp, BackOpSink, MaxwellFrontExecutor, MaxwellOp, MaxwellOpKind, PendingCbufWrite,
            SubmitStats,
        };
        use crate::maxwell::EngineMethodDispatch;
        use crate::maxwell::list_indirect::{INLINE_QMD_GRID_FIRST, ListSlotTable, placeholder};
        use crate::maxwell::maxwell_compute_reg;
        use crate::maxwell::mme_turing::TuringMmeSharedContext;
        use viberden_hw_spec::maxwell::ampere_compute_reg;

        struct RecordingSink {
            seq: u64,
            ops: Vec<BackOp>,
            release_tracking: Vec<(u64, bool)>,
        }

        impl BackOpSink for RecordingSink {
            fn push_op(&mut self, op: BackOp) -> Result<u64, GpuExecError> {
                self.seq += 1;
                self.ops.push(op);
                Ok(self.seq)
            }
            fn current_seq(&self) -> u64 {
                self.seq
            }
            fn back_consumed_seq(&self) -> u64 {
                0
            }
            fn read_pushbuffer(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
                _wait_seq: u64,
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_macro(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_acquire_u32(
                &mut self,
                _gpu_va: GpuVAddr,
                _watch: &dyn Fn(),
            ) -> Result<u32, GpuExecError> {
                Ok(0)
            }
            fn finish_compute_release_tracking(&mut self, op_seq: u64, all_releases_noted: bool) {
                self.release_tracking.push((op_seq, all_releases_noted));
            }
        }

        // Encode a 3-instruction Turing MME64 macro at PC 0:
        //   0: imm=SEND_SIGNALING_PCAS_B (0x00AF) -> mthd, imm=1 -> emit (schedule bit set)
        //   1: imm=INLINE_QMD_GRID_FIRST (0x00D4) -> mthd, load0 -> emit (tagged param 0)
        //   2: end_next nop
        // Instruction layout (3 x u32): see `decode_turing_mme_inst`.
        let mut ctx = TuringMmeSharedContext::default();
        let encode_inst =
            |end_next: bool, imm0: u16, imm1: u16, out_mthd: u8, out_emit: u8| -> [u32; 3] {
                let mut bits = [0_u32; 3];
                let mut put = |low: u32, count: u32, val: u32| {
                    let mask = 1_u64.wrapping_shl(count).wrapping_sub(1);
                    let v = (u64::from(val) & mask).wrapping_shl(low % 32);
                    let word_idx = (low / 32) as usize;
                    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
                    bits[word_idx] |= u32::from_le_bytes([b0, b1, b2, b3]);
                    if word_idx < 2 {
                        bits[word_idx.wrapping_add(1)] |= u32::from_le_bytes([b4, b5, b6, b7]);
                    }
                };
                put(0, 1, u32::from(end_next));
                // dst/src_a/src_b = 24 (Zero) on both lanes.
                for lane in 0..2_u32 {
                    let base = lane.wrapping_mul(36);
                    put(15_u32.wrapping_add(base), 5, 24);
                    put(20_u32.wrapping_add(base), 5, 24);
                    put(25_u32.wrapping_add(base), 5, 24);
                }
                put(30, 16, u32::from(imm0));
                put(66, 16, u32::from(imm1));
                put(82, 3, u32::from(out_mthd));
                put(85, 4, u32::from(out_emit));
                [bits[2], bits[1], bits[0]]
            };
        // out_mthd=5 (imm0), out_emit=6 (imm1) for PCAS; out_mthd=5 (imm0), out_emit=3 (load0) for grid.
        let pcas_sched =
            u16::try_from(maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE).unwrap();
        let i0 = encode_inst(
            false,
            maxwell_compute_reg::SEND_SIGNALING_PCAS_B,
            pcas_sched,
            5,
            6,
        );
        let i1 = encode_inst(true, INLINE_QMD_GRID_FIRST, 0, 5, 3);
        let i2 = encode_inst(false, 0, 0, 0, 0);
        ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER, 0)
            .unwrap();
        ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM, 0)
            .unwrap();
        ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER, 0)
            .unwrap();
        for inst in [i0, i1, i2] {
            for word in inst {
                ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM, word)
                    .unwrap();
            }
        }

        let shared = Arc::new(Mutex::new(ctx));
        let mut front = MaxwellFrontExecutor::with_shared_turing_context(
            test_channel(),
            GpuExecLimits::default(),
            shared,
        )
        .unwrap();
        let table = Arc::new(ListSlotTable::new());
        front.set_list_slots(Arc::clone(&table));
        // Force front QMD mirroring to miss on SEND_SIGNALING_PCAS_B.
        front.mark_front_qmd_stale();

        let slot = table.acquire().expect("slot");
        let snap = front.capture_compute_mme_snapshot().unwrap();
        let mut releases = Vec::new();
        assert!(front.list_compute_front.prepare_call(
            &snap,
            0,
            slot,
            1,
            front.front_compute_turing_mme.data_ram(),
            &front.front_compute_regs,
            &table,
            &mut releases,
        ));

        let mut sink = RecordingSink {
            seq: 1,
            ops: Vec::new(),
            release_tracking: Vec::new(),
        };
        let mut ops_3d = Vec::new();
        let mut pending_cbuf = PendingCbufWrite::default();
        let mut stats = SubmitStats::default();
        let dispatch = EngineMethodDispatch {
            subchannel: 1,
            class: MaxwellEngineClass::AmpereCompute,
            method: maxwell_compute_reg::MACRO_REGISTERS_START,
            argument: placeholder(slot, 0),
            is_last_call: true,
        };
        front
            .emit_op(
                MaxwellOp {
                    pos: WritePos::new(WorkSeq::new(1), 0),
                    channel: test_channel(),
                    reads: Vec::new(),
                    guest_memory_writes: Vec::new(),
                    kind: MaxwellOpKind::EngineMethod(dispatch),
                },
                true,
                &mut ops_3d,
                &mut pending_cbuf,
                &mut sink,
                &mut stats,
            )
            .unwrap();

        let emitted_methods: Vec<u16> = sink
            .ops
            .iter()
            .filter_map(|op| match op {
                BackOp::ComputeMethod { dispatch, .. } => Some(dispatch.method),
                _ => None,
            })
            .collect();
        assert_eq!(
            emitted_methods,
            vec![
                maxwell_compute_reg::SEND_SIGNALING_PCAS_B,
                INLINE_QMD_GRID_FIRST,
            ],
            "second emit after front QMD miss must NOT be dropped"
        );
        assert_eq!(sink.release_tracking.last().map(|&(_, ok)| ok), Some(false));
    }

    #[test]
    fn compute_i2m_owed_lands_defer_across_non_4b_tail_and_across_macros() {
        use std::sync::{Arc, Mutex};

        use super::{
            BackOp, BackOpSink, MaxwellFrontExecutor, MaxwellOp, MaxwellOpKind, PendingCbufWrite,
            SubmitStats, WritePos,
        };
        use crate::maxwell::EngineMethodDispatch;
        use crate::maxwell::list_indirect::{
            ListSlotTable, UPLOAD_DATA, UPLOAD_EXEC, UPLOAD_LINE_COUNT, placeholder,
        };
        use crate::maxwell::maxwell_compute_reg;
        use crate::maxwell::mme_turing::TuringMmeSharedContext;
        use viberden_hw_spec::maxwell::{ampere_compute_reg, i2m_reg};

        struct RecordingSink {
            seq: u64,
            ops: Vec<BackOp>,
        }
        impl BackOpSink for RecordingSink {
            fn push_op(&mut self, op: BackOp) -> Result<u64, GpuExecError> {
                self.seq += 1;
                self.ops.push(op);
                Ok(self.seq)
            }
            fn current_seq(&self) -> u64 {
                self.seq
            }
            fn back_consumed_seq(&self) -> u64 {
                0
            }
            fn read_pushbuffer(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
                _wait_seq: u64,
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_macro(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_acquire_u32(
                &mut self,
                _gpu_va: GpuVAddr,
                _watch: &dyn Fn(),
            ) -> Result<u32, GpuExecError> {
                Ok(0)
            }
        }

        let encode_inst =
            |end_next: bool, imm0: u16, imm1: u16, out_mthd: u8, out_emit: u8| -> [u32; 3] {
                let mut bits = [0_u32; 3];
                let mut put = |low: u32, count: u32, val: u32| {
                    let mask = 1_u64.wrapping_shl(count).wrapping_sub(1);
                    let v = (u64::from(val) & mask).wrapping_shl(low % 32);
                    let word_idx = (low / 32) as usize;
                    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
                    bits[word_idx] |= u32::from_le_bytes([b0, b1, b2, b3]);
                    if word_idx < 2 {
                        bits[word_idx.wrapping_add(1)] |= u32::from_le_bytes([b4, b5, b6, b7]);
                    }
                };
                put(0, 1, u32::from(end_next));
                for lane in 0..2_u32 {
                    let base = lane.wrapping_mul(36);
                    put(15_u32.wrapping_add(base), 5, 24);
                    put(20_u32.wrapping_add(base), 5, 24);
                    put(25_u32.wrapping_add(base), 5, 24);
                }
                put(30, 16, u32::from(imm0));
                put(66, 16, u32::from(imm1));
                put(82, 3, u32::from(out_mthd));
                put(85, 4, u32::from(out_emit));
                [bits[2], bits[1], bits[0]]
            };

        // Macro 0 (PC 0): emits UPLOAD_DATA(load0), then a harmless non-upload method 0x0080=0.
        let i0 = encode_inst(false, UPLOAD_DATA, 0, 5, 3);
        let i1 = encode_inst(true, 0x0080, 0, 5, 6);
        let i2 = encode_inst(false, 0, 0, 0, 0);

        let mut ctx = TuringMmeSharedContext::default();
        ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER, 0)
            .unwrap();
        ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM, 0)
            .unwrap();
        ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER, 0)
            .unwrap();
        for inst in [i0, i1, i2] {
            for word in inst {
                ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM, word)
                    .unwrap();
            }
        }

        let shared = Arc::new(Mutex::new(ctx));
        let mut front = MaxwellFrontExecutor::with_shared_turing_context(
            test_channel(),
            GpuExecLimits::default(),
            shared,
        )
        .unwrap();
        let table = Arc::new(ListSlotTable::new());
        front.set_list_slots(Arc::clone(&table));

        let mut sink = RecordingSink {
            seq: 1,
            ops: Vec::new(),
        };
        let mut ops_3d = Vec::new();
        let mut pending_cbuf = PendingCbufWrite::default();
        let mut stats = SubmitStats::default();
        let mut send = |front: &mut MaxwellFrontExecutor,
                        sink: &mut RecordingSink,
                        method: u16,
                        argument: u32| {
            let dispatch = EngineMethodDispatch {
                subchannel: 1,
                class: MaxwellEngineClass::AmpereCompute,
                method,
                argument,
                is_last_call: true,
            };
            front
                .emit_op(
                    MaxwellOp {
                        pos: WritePos::new(WorkSeq::new(1), 0),
                        channel: test_channel(),
                        reads: Vec::new(),
                        guest_memory_writes: Vec::new(),
                        kind: MaxwellOpKind::EngineMethod(dispatch),
                    },
                    true,
                    &mut ops_3d,
                    &mut pending_cbuf,
                    sink,
                    &mut stats,
                )
                .unwrap();
        };

        // Start a 6-byte (non-4-byte-multiple!) 1-line linear I2M upload to VA 0x2000_0000:
        // word 0 writes 4 bytes (leaving 2 bytes remaining -> active_progress().is_some(), even
        // though next_linear_word_va() is None!).
        send(&mut front, &mut sink, i2m_reg::LINE_LENGTH_IN, 6);
        send(&mut front, &mut sink, UPLOAD_LINE_COUNT, 1);
        send(&mut front, &mut sink, i2m_reg::DST_ADDR_HIGH, 0);
        send(&mut front, &mut sink, i2m_reg::DST_ADDR_LOW, 0x2000_0000);
        send(&mut front, &mut sink, UPLOAD_EXEC, 1);

        let slot = table.acquire().expect("slot");
        let snap = front.capture_compute_mme_snapshot().unwrap();
        let mut releases = Vec::new();
        assert!(front.list_compute_front.prepare_call(
            &snap,
            0,
            slot,
            1,
            front.front_compute_turing_mme.data_ram(),
            &front.front_compute_regs,
            &table,
            &mut releases,
        ));

        sink.ops.clear();
        // Run carried macro 0: emits tagged word 0 + interleaved non-upload method 0x0080.
        // Because 2 bytes remain in the I2M upload, NEITHER LandListWord NOR ReleaseListSlot
        // may be emitted yet!
        send(
            &mut front,
            &mut sink,
            maxwell_compute_reg::MACRO_REGISTERS_START,
            placeholder(slot, 0),
        );
        assert!(
            !sink.ops.iter().any(|op| matches!(
                op,
                BackOp::LandListWords { .. } | BackOp::ReleaseListSlot { .. }
            )),
            "LandListWords and ReleaseListSlot must wait until I2M upload finishes across macro boundary"
        );

        // Now send the final untagged UPLOAD_DATA word finishing the 6-byte upload.
        send(&mut front, &mut sink, UPLOAD_DATA, 0x0000_ABCD);

        // Verify exact ordering: ComputeMethod(UPLOAD_DATA, tail) -> LandListWords -> ReleaseListSlot.
        let land_pos = sink
            .ops
            .iter()
            .position(|op| {
                matches!(
                    op,
                    BackOp::LandListWords {
                        dst_va,
                        slot: s,
                        first_word: 0,
                        count: 1,
                    } if dst_va.get() == 0x2000_0000 && u32::from(*s) == slot
                )
            })
            .expect("LandListWords must flush once I2M completes");
        let rel_pos = sink
            .ops
            .iter()
            .position(
                |op| matches!(op, BackOp::ReleaseListSlot { slot: s } if u32::from(*s) == slot),
            )
            .expect("ReleaseListSlot must flush after LandListWords");
        assert!(
            land_pos < rel_pos,
            "LandListWords must precede ReleaseListSlot"
        );
    }

    #[test]
    fn compute_owed_lands_coalesce_contiguous_words_only() {
        use crate::maxwell::back_op::{BackOp, BackOpSink};
        use crate::maxwell::exec::{GpuExecError, GpuExecLimits, MaxwellFrontExecutor};

        #[derive(Default)]
        struct RecordingSink {
            seq: u64,
            ops: Vec<BackOp>,
        }
        impl BackOpSink for RecordingSink {
            fn push_op(&mut self, op: BackOp) -> Result<u64, GpuExecError> {
                self.seq += 1;
                self.ops.push(op);
                Ok(self.seq)
            }
            fn current_seq(&self) -> u64 {
                self.seq
            }
            fn back_consumed_seq(&self) -> u64 {
                0
            }
            fn read_pushbuffer(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
                _wait_seq: u64,
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_macro(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_acquire_u32(
                &mut self,
                _gpu_va: GpuVAddr,
                _watch: &dyn Fn(),
            ) -> Result<u32, GpuExecError> {
                Ok(0)
            }
        }

        let mut front =
            MaxwellFrontExecutor::new(test_channel(), GpuExecLimits::default()).unwrap();
        let mut sink = RecordingSink::default();

        // 3 contiguous words on slot 7 -> single LandListWords(first=0, count=3).
        // Non-contiguous word index (slot 8 word 0 then word 2) -> 2 separate ops.
        // Non-contiguous VA (slot 9 word 0 at +0, word 1 at +8) -> 2 separate ops.
        front.pending_compute_owed_lands.extend([
            (GpuVAddr::new(0x1000), 7, 0),
            (GpuVAddr::new(0x1004), 7, 1),
            (GpuVAddr::new(0x1008), 7, 2),
            (GpuVAddr::new(0x2000), 8, 0),
            (GpuVAddr::new(0x2004), 8, 2),
            (GpuVAddr::new(0x3000), 9, 0),
            (GpuVAddr::new(0x3008), 9, 1),
        ]);
        front.flush_pending_compute_owed_lands(&mut sink).unwrap();

        let lands: Vec<(u64, u16, u8, u8)> = sink
            .ops
            .iter()
            .filter_map(|op| match op {
                BackOp::LandListWords {
                    dst_va,
                    slot,
                    first_word,
                    count,
                } => Some((dst_va.get(), *slot, *first_word, *count)),
                _ => None,
            })
            .collect();
        assert_eq!(
            lands,
            vec![
                (0x1000, 7, 0, 3),
                (0x2000, 8, 0, 1),
                (0x2004, 8, 2, 1),
                (0x3000, 9, 0, 1),
                (0x3008, 9, 1, 1),
            ]
        );
    }

    #[test]
    fn front_compute_state_invalidation_counts_and_resyncs_from_back() {
        use super::{
            BackOp, BackOpSink, ComputeListPatches, FailClosed3dSink, FailClosedFermi2dSink,
            MaxwellBackExecutor, MaxwellFrontExecutor, NativeQmdScheduler, SharedFrontComputeState,
            TuringMmeSharedContext,
        };
        use std::sync::{Arc, Mutex};

        #[derive(Default)]
        struct CountingDiagSink {
            notes: Vec<u8>,
        }
        impl BackOpSink for CountingDiagSink {
            fn push_op(&mut self, _op: BackOp) -> Result<u64, GpuExecError> {
                Ok(1)
            }
            fn current_seq(&self) -> u64 {
                1
            }
            fn back_consumed_seq(&self) -> u64 {
                1
            }
            fn read_pushbuffer(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
                _wait_seq: u64,
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_macro(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_acquire_u32(
                &mut self,
                _gpu_va: GpuVAddr,
                _watch: &dyn Fn(),
            ) -> Result<u32, GpuExecError> {
                Ok(0)
            }
            fn note_qmd_diag(&mut self, kind: u8) {
                self.notes.push(kind);
            }
        }

        let shared = Arc::new(SharedFrontComputeState::default());
        let turing_ctx = TuringMmeSharedContext::new_shared();
        let sched = Arc::new(Mutex::new(NativeQmdScheduler::default()));

        let mut front = MaxwellFrontExecutor::with_shared_turing_context(
            test_channel(),
            GpuExecLimits::default(),
            Arc::clone(&turing_ctx),
        )
        .unwrap();
        front.set_back_qmd_scheduler(Arc::clone(&sched));
        front.set_back_compute_state(Arc::clone(&shared));

        let mut back = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            turing_ctx,
            sched,
            true,
        )
        .unwrap();
        back.set_back_compute_state(Arc::clone(&shared));

        let mut sink = CountingDiagSink::default();
        assert!(front.front_compute_state_valid);

        // Two consecutive invalidations only increment the transition counter once.
        front.invalidate_front_compute_state(&mut sink);
        front.invalidate_front_compute_state(&mut sink);
        assert!(!front.front_compute_state_valid);
        assert!(shared.needs_resync());
        assert_eq!(sink.notes, vec![5]);

        // Dirty Front shadow state so we prove resync actually overwrites regs and Data RAM.
        if let Some(reg) = front.front_compute_regs.get_mut(0x20) {
            *reg = 0xDEAD_BEEF;
        }
        if let Some(word) = front.front_compute_turing_mme.data_ram_mut().get_mut(3) {
            *word = 0xBAD0_CAFE;
        }

        // Back executes a compute patch while `needs_resync` is active -> publishes snapshot.
        let mut bus = MockGpuBus::new(0x1000);
        let mut submitted = SubmitStats::default();
        back.execute_op(
            BackOp::PatchComputeListState(Box::new(ComputeListPatches {
                clear_pending_macro: true,
                macro_params_prefix: Vec::new(),
                regs: vec![(0x20, 0x1234_5678)],
                dram: vec![(3, 0x8765_4321)],
            })),
            &mut bus,
            &mut FailClosed3dSink,
            None,
            Some(&mut FailClosedFermi2dSink),
            &mut submitted,
        )
        .unwrap();

        front.try_retake_front_qmd_scheduler();
        assert!(front.front_compute_state_valid);
        assert!(!shared.needs_resync());
        assert_eq!(
            front.front_compute_regs.get(0x20).copied(),
            Some(0x1234_5678)
        );
        assert_eq!(
            front.front_compute_turing_mme.data_ram().get(3).copied(),
            Some(0x8765_4321)
        );
    }

    #[test]
    #[expect(
        clippy::similar_names,
        reason = "`state` and `stats` are the names of the interface"
    )]
    fn front_compute_resync_preserves_in_flight_single_word_macro_param() {
        use super::super::dma::MaxwellI2mState;
        use super::super::puller::EngineMethodDispatch;
        use super::super::{MaxwellOp, MaxwellOpKind};
        use super::{
            BackOp, BackOpSink, ComputeListPatches, FailClosed3dSink, FailClosedFermi2dSink,
            MaxwellBackExecutor, MaxwellFrontExecutor, NativeQmdScheduler, PendingCbufWrite,
            SharedFrontComputeState, TuringMmeSharedContext,
        };
        use crate::maxwell::{FailClosedComputeSink, maxwell_compute_reg};
        use std::sync::{Arc, Mutex};
        use viberden_hw_spec::maxwell::{MaxwellEngineClass, ampere_compute_reg, i2m_reg};

        #[derive(Default)]
        struct CaptureSink {
            notes: Vec<u8>,
            ops: Vec<BackOp>,
        }
        impl BackOpSink for CaptureSink {
            fn push_op(&mut self, op: BackOp) -> Result<u64, GpuExecError> {
                self.ops.push(op);
                Ok(1)
            }
            fn current_seq(&self) -> u64 {
                1
            }
            fn back_consumed_seq(&self) -> u64 {
                1
            }
            fn read_pushbuffer(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
                _wait_seq: u64,
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_macro(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
            ) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
            fn read_acquire_u32(
                &mut self,
                _gpu_va: GpuVAddr,
                _watch: &dyn Fn(),
            ) -> Result<u32, GpuExecError> {
                Ok(0)
            }
            fn note_qmd_diag(&mut self, kind: u8) {
                self.notes.push(kind);
            }
        }

        // Encode a 1-word Turing MME64 macro at PC 0:
        //   0: r1 = load0 + 0; emit (method=0x0020, data=load0)
        //   1: (end_next) dram[5] = r1
        //   2: nop
        let encode_inst = |end_next: bool,
                           op0: u8,
                           dst0: u8,
                           src_a0: u8,
                           src_b0: u8,
                           imm0: u16,
                           out_mthd0: u8,
                           out_emit0: u8|
         -> [u32; 3] {
            let mut bits = [0_u32; 3];
            let mut put = |low: u32, count: u32, val: u32| {
                let mask = 1_u64.wrapping_shl(count).wrapping_sub(1);
                let v = (u64::from(val) & mask).wrapping_shl(low % 32);
                let word_idx = (low / 32) as usize;
                let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
                if let Some(slot) = bits.get_mut(word_idx) {
                    *slot |= u32::from_le_bytes([b0, b1, b2, b3]);
                }
                if word_idx < 2
                    && let Some(slot) = bits.get_mut(word_idx.wrapping_add(1))
                {
                    *slot |= u32::from_le_bytes([b4, b5, b6, b7]);
                }
            };
            put(0, 1, u32::from(end_next));
            // Lane 0
            put(10, 5, u32::from(op0));
            put(15, 5, u32::from(dst0));
            put(20, 5, u32::from(src_a0));
            put(25, 5, u32::from(src_b0));
            put(30, 16, u32::from(imm0));
            // Lane 1 NOP (Zero regs)
            put(51, 5, 24);
            put(56, 5, 24);
            put(61, 5, 24);
            // Output 0
            put(82, 3, u32::from(out_mthd0));
            put(85, 4, u32::from(out_emit0));
            [
                bits.get(2).copied().unwrap_or(0),
                bits.get(1).copied().unwrap_or(0),
                bits.first().copied().unwrap_or(0),
            ]
        };
        let mut ctx = TuringMmeSharedContext::default();
        let i0 = encode_inst(false, 0, 1, 28, 24, 0x0020, 5, 3);
        let i1 = encode_inst(true, 31, 24, 25, 1, 5, 0, 0);
        let i2 = encode_inst(false, 0, 24, 24, 24, 0, 0, 0);
        ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER, 0)
            .unwrap();
        ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM, 0)
            .unwrap();
        ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER, 0)
            .unwrap();
        for inst in [i0, i1, i2] {
            for word in inst {
                ctx.write_compute_upload_method(ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM, word)
                    .unwrap();
            }
        }

        let shared = Arc::new(Mutex::new(ctx));
        let sched = Arc::new(Mutex::new(NativeQmdScheduler::default()));
        let state = Arc::new(SharedFrontComputeState::default());

        let mut front = MaxwellFrontExecutor::with_shared_turing_context(
            test_channel(),
            GpuExecLimits::default(),
            Arc::clone(&shared),
        )
        .unwrap();
        front.set_back_qmd_scheduler(Arc::clone(&sched));
        front.set_back_compute_state(Arc::clone(&state));

        let mut back = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            shared,
            sched,
            true,
        )
        .unwrap();
        back.set_back_compute_state(Arc::clone(&state));

        let mut sink = CaptureSink::default();
        front.invalidate_front_compute_state(&mut sink);
        assert!(!front.front_compute_state_valid);

        // Dirty Front's shadow state and start an in-flight I2M upload on Front so resync must
        // clear it from Back's clean upload state.
        let _ = front
            .front_compute_i2m
            .call_method(i2m_reg::LINE_LENGTH_IN, 4, 1024);
        let _ = front
            .front_compute_i2m
            .call_method(i2m_reg::LINE_COUNT, 1, 1024);
        let _ = front
            .front_compute_i2m
            .call_method(i2m_reg::LAUNCH_EXEC, 1, 1024);
        assert!(front.front_compute_i2m.active_progress().is_some());

        let mut bus = MockGpuBus::new(0x1000);
        let mut stats = SubmitStats::default();
        back.execute_op(
            BackOp::PatchComputeListState(Box::new(ComputeListPatches {
                clear_pending_macro: true,
                macro_params_prefix: Vec::new(),
                regs: vec![(0x21, 0x1122_3344)],
                dram: vec![(4, 0x5566_7788)],
            })),
            &mut bus,
            &mut FailClosed3dSink,
            None,
            Some(&mut FailClosedFermi2dSink),
            &mut stats,
        )
        .unwrap();

        // Dispatch a 1-word macro (`is_last_call = true`) through Front: hits
        // `try_retake_front_qmd_scheduler` right before `execute_front_ampere_macro`.
        let dispatch = EngineMethodDispatch {
            subchannel: 1,
            class: MaxwellEngineClass::AmpereCompute,
            method: maxwell_compute_reg::MACRO_REGISTERS_START,
            argument: 0xCAFE_1234,
            is_last_call: true,
        };
        let op = MaxwellOp {
            pos: viberden_memory_model::WritePos::ZERO,
            channel: test_channel(),
            reads: Vec::new(),
            guest_memory_writes: Vec::new(),
            kind: MaxwellOpKind::EngineMethod(dispatch),
        };
        let mut ops_3d = Vec::new();
        let mut pending_cbuf = PendingCbufWrite::default();
        front
            .emit_op(
                op,
                true,
                &mut ops_3d,
                &mut pending_cbuf,
                &mut sink,
                &mut stats,
            )
            .unwrap();
        let pushed_ops = std::mem::take(&mut sink.ops);
        assert_eq!(pushed_ops.len(), 1);
        for pushed in pushed_ops {
            back.execute_op(
                pushed,
                &mut bus,
                &mut FailClosed3dSink,
                Some(&mut FailClosedComputeSink),
                Some(&mut FailClosedFermi2dSink),
                &mut stats,
            )
            .unwrap();
        }

        // Front must recover validity, sync clean I2M state, preserve the 1-word macro param,
        // and match Back's compute registers and Data RAM.
        assert!(front.front_compute_state_valid);
        assert!(!state.needs_resync());
        assert_eq!(front.front_compute_i2m.active_progress(), None);
        assert_eq!(
            MaxwellI2mState::default().active_progress(),
            back.maxwell_compute
                .front_compute_snapshot()
                .upload
                .active_progress()
        );
        let back_snap = back.maxwell_compute.front_compute_snapshot();
        assert_eq!(
            front.front_compute_regs.get(0x20).copied(),
            Some(0xCAFE_1234)
        );
        assert_eq!(
            front.front_compute_regs.get(0x20).copied(),
            back_snap.native_regs.get(0x20).copied()
        );
        assert_eq!(
            front.front_compute_regs.get(0x21).copied(),
            Some(0x1122_3344)
        );
        assert_eq!(
            front.front_compute_turing_mme.data_ram().get(4).copied(),
            Some(0x5566_7788)
        );
        assert_eq!(
            front.front_compute_turing_mme.data_ram().get(5).copied(),
            Some(0xCAFE_1234)
        );
        assert_eq!(
            front.front_compute_turing_mme.data_ram().get(5).copied(),
            back_snap.data_ram.get(5).copied()
        );
    }

    #[test]
    fn mark_and_trim_default_batch_dispatches_only_non_empty_slices() {
        #[derive(Default)]
        struct RecordingBatchBus {
            marks: usize,
            trims: usize,
            discards: usize,
        }
        impl GpuMemoryReader for RecordingBatchBus {
            fn read_gpu(&mut self, _gpu_va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
        }
        impl GpuMemoryBus for RecordingBatchBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _syncpoint_id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn mark_gpu_image_producers_batch(
                &mut self,
                _items: &[super::ImageProducerMark<'_>],
                _work_seq: WorkSeq,
            ) -> Result<(), GpuExecError> {
                self.marks += 1;
                Ok(())
            }
            fn trim_gpu_image_producers_batch(
                &mut self,
                _trims: &[super::ImageProducerTrim<'_>],
            ) -> Result<(), GpuExecError> {
                self.trims += 1;
                Ok(())
            }
            fn discard_gpu_image_producers_batch(
                &mut self,
                _image_ids: &[u64],
            ) -> Result<(), GpuExecError> {
                self.discards += 1;
                Ok(())
            }
        }

        let mut bus = RecordingBatchBus::default();
        let ranges = [(0x1000_u64, 0x1000_u64)];
        bus.mark_and_trim_gpu_image_producers_batch(&[], &[], &[], WorkSeq::new(1))
            .unwrap();
        assert_eq!((bus.marks, bus.trims, bus.discards), (0, 0, 0));

        bus.mark_and_trim_gpu_image_producers_batch(
            &[(1, &ranges, true)],
            &[(2, &ranges)],
            &[3],
            WorkSeq::new(2),
        )
        .unwrap();
        assert_eq!((bus.marks, bus.trims, bus.discards), (1, 1, 1));
    }
}
