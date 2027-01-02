//! Pure Maxwell `Puller` / GPFIFO stream decoder (`9fca3e8f`, `8dcbeb8d`, `docs/architecture.md` §7.3).

use viberden_hw_spec::maxwell::{
    FenceAction, FenceOp, GpfifoEntry, MaxwellEngineClass, MethodHeader, SemaphoreReleaseSize,
    SemaphoreTriggerOp, SubDeviceMaskOp, SubmissionMode, puller_method,
};
use viberden_memory_model::WritePos;
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use crate::pipeline::GpuVAddrRange;

use super::{
    MAX_GPU_VA_40_EXCLUSIVE, MaxwellDmaState, MaxwellFrontError, MaxwellI2mState, MaxwellOp,
    MaxwellOpKind, PullerCounters, PullerLimits, combine_gpu_va_40,
    dma::{DmaLaunchOutcome, DmaTransferOutcome},
    make_gpu_range,
};

/// Maximum 13-bit method word offset (`0x1FFF`).
const MAX_METHOD_OFFSET: u16 = 0x1FFF;

/// Host1x syncpoint action emitted by `SYNCPOINT_ACTION` (`0x001D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum SyncpointAction {
    /// Increment syncpoint counter (`FenceOp::Increment`).
    Increment {
        /// 24-bit syncpoint identifier.
        id: u32,
        /// Payload from `SYNCPOINT_PAYLOAD` (`0x001C`).
        payload: u32,
    },
    /// Wait until syncpoint reaches threshold (`FenceOp::Acquire`).
    Acquire {
        /// 24-bit syncpoint identifier.
        id: u32,
        /// Threshold from `SYNCPOINT_PAYLOAD` (`0x001C`).
        threshold: u32,
    },
}

/// Comparison predicate for a host semaphore acquire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum SemaphoreAcquireOp {
    /// Wait until memory equals payload (`0x1` or legacy `SEMAPHORE_ACQUIRE`).
    Equal,
    /// Wait until memory is `>=` payload (`0x4`).
    Gequal,
    /// Wait until `(memory & payload) != 0` (`0x8`).
    Mask,
}

/// Host puller semaphore action emitted by `SEMAPHORE_TRIGGER`, `SEMAPHORE_ACQUIRE`, or
/// `SEMAPHORE_RELEASE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum SemaphoreAction {
    /// Semaphore acquire reading 4 bytes at `addr`.
    Acquire {
        /// Target 40-bit GPU virtual address.
        addr: GpuVAddr,
        /// Expected payload / comparison mask.
        payload: u32,
        /// Comparison predicate.
        op: SemaphoreAcquireOp,
    },
    /// Semaphore release writing 4 bytes (fence) or 16 bytes (payload + timestamp) at `addr`.
    Release {
        /// Target 40-bit GPU virtual address.
        addr: GpuVAddr,
        /// Release payload word.
        payload: u32,
        /// Exact bytes written (`4` or `16`), matching `guest_memory_writes`.
        byte_len: ByteLen,
    },
}

/// Forwarded method dispatch for downstream engines (`Maxwell3d`, `Fermi2d`, `MaxwellCompute`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct EngineMethodDispatch {
    /// Bound subchannel (`0..8`).
    pub subchannel: u8,
    /// Bound engine class.
    pub class: MaxwellEngineClass,
    /// Method word offset (`>= 0x0040`).
    pub method: u16,
    /// 32-bit method argument word.
    pub argument: u32,
    /// True on the final word of a multi-word packet or an `Inline` packet.
    pub is_last_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
struct PendingMethod {
    mode: SubmissionMode,
    subchannel: u8,
    method: u16,
    remaining_words: u16,
    incremented_once: bool,
}

/// Pure, fragmentation-invariant Maxwell host Puller and GPFIFO command decoder.
#[derive(Debug, viberden_state::SaveState)]
#[state(in_place)]
pub struct Puller {
    #[state(skip, reason = "a setting of the session")]
    limits: PullerLimits,
    #[state(skip, reason = "only a report")]
    counters: PullerCounters,
    subchannels: [Option<MaxwellEngineClass>; 8],
    pending: Option<PendingMethod>,
    #[state(skip, reason = "counts in this session")]
    active_work_seq: Option<WorkSeq>,
    #[state(skip, reason = "counts in this session")]
    next_ordinal: u32,
    semaphore_addr_high: u32,
    semaphore_addr_low: u32,
    semaphore_sequence: u32,
    syncpoint_payload: u32,
    i2m: MaxwellI2mState,
    dma: MaxwellDmaState,
    /// Current and stored sub-device masks; the Switch has one GPU, sub-device 0 (bit 0).
    subdevice_mask: u16,
    stored_subdevice_mask: u16,
    /// `true` once any Switch 2 / Ampere native class (`0xC797`, `0xC7C0`, `0xC7B5`, `0xC56F`)
    /// has been bound on this channel via `SET_OBJECT`.
    native_ampere_mode: bool,
    faulted: bool,
}

/// Power-on sub-device mask: every sub-device enabled.
const ALL_SUBDEVICES: u16 = 0x0FFF;

impl Puller {
    /// Creates a clean puller instance with validated resource limits.
    pub fn new(limits: PullerLimits) -> Result<Self, MaxwellFrontError> {
        limits.validate()?;
        Ok(Self {
            limits,
            counters: PullerCounters::default(),
            subchannels: [None; 8],
            pending: None,
            active_work_seq: None,
            next_ordinal: 0,
            semaphore_addr_high: 0,
            semaphore_addr_low: 0,
            semaphore_sequence: 0,
            syncpoint_payload: 0,
            i2m: MaxwellI2mState::default(),
            dma: MaxwellDmaState::default(),
            subdevice_mask: ALL_SUBDEVICES,
            stored_subdevice_mask: ALL_SUBDEVICES,
            native_ampere_mode: false,
            faulted: false,
        })
    }

    /// Returns `true` if a Switch 2 / Ampere native class (`0xC797`, `0xC7C0`, `0xC7B5`, `0xC56F`)
    /// has been bound on this channel.
    #[must_use]
    pub const fn is_native_ampere_mode(&self) -> bool {
        self.native_ampere_mode
    }

    /// Returns `true` when the puller is currently mid-method (expecting argument words for an
    /// active method header across GPFIFO entry boundaries, such as GPU-written indirect params).
    #[must_use]
    pub const fn in_method(&self) -> bool {
        self.pending.is_some()
    }

    /// Returns `(bound_class, method, remaining_words, incremented_once)` when the puller is
    /// mid-method on a bound subchannel, used by SL-5 indirect list classification.
    #[must_use]
    pub fn pending_method_shape(&self) -> Option<(MaxwellEngineClass, u16, u16, bool)> {
        let p = self.pending?;
        let class = self
            .subchannels
            .get(usize::from(p.subchannel))
            .copied()
            .flatten()?;
        Some((class, p.method, p.remaining_words, p.incremented_once))
    }

    pub(crate) fn placeholder() -> Self {
        Self {
            limits: PullerLimits::default(),
            counters: PullerCounters::default(),
            subchannels: [None; 8],
            pending: None,
            active_work_seq: None,
            next_ordinal: 0,
            semaphore_addr_high: 0,
            semaphore_addr_low: 0,
            semaphore_sequence: 0,
            syncpoint_payload: 0,
            i2m: MaxwellI2mState::default(),
            dma: MaxwellDmaState::default(),
            subdevice_mask: ALL_SUBDEVICES,
            stored_subdevice_mask: ALL_SUBDEVICES,
            native_ampere_mode: false,
            faulted: false,
        }
    }

    /// Returns `true` if a prior error faulted this channel and [`Self::reset`] has not yet been
    /// called.
    #[must_use]
    pub const fn is_faulted(&self) -> bool {
        self.faulted
    }

    /// Clears channel protocol state (subchannel bindings, pending packet, I2M/DMA register
    /// state, active `WorkSeq`/ordinal, and faulted flag) while preserving `limits` and
    /// `counters`.
    pub fn reset(&mut self) {
        self.subchannels = [None; 8];
        self.pending = None;
        self.active_work_seq = None;
        self.next_ordinal = 0;
        self.semaphore_addr_high = 0;
        self.semaphore_addr_low = 0;
        self.semaphore_sequence = 0;
        self.syncpoint_payload = 0;
        self.i2m = MaxwellI2mState::default();
        self.dma = MaxwellDmaState::default();
        self.subdevice_mask = ALL_SUBDEVICES;
        self.stored_subdevice_mask = ALL_SUBDEVICES;
        self.native_ampere_mode = false;
        self.faulted = false;
    }

    /// Goes on after `last`, which this channel came to in another session.
    pub(crate) const fn go_on_after(&mut self, last: WritePos) {
        self.active_work_seq = Some(last.work_seq);
        self.next_ordinal = last.op_ordinal.saturating_add(1);
    }

    /// Where the next operation of the active `WorkSeq` lies.
    #[cfg(test)]
    pub(crate) const fn position(&self) -> (Option<WorkSeq>, u32) {
        (self.active_work_seq, self.next_ordinal)
    }

    /// Returns a snapshot of deterministic puller counters.
    #[must_use]
    pub const fn counters(&self) -> PullerCounters {
        self.counters
    }

    /// Returns the active puller resource ceilings.
    #[must_use]
    pub const fn limits(&self) -> PullerLimits {
        self.limits
    }

    #[cfg(test)]
    fn set_next_ordinal_for_test(&mut self, next: u32) {
        self.next_ordinal = next;
    }

    /// Returns the currently bound engine class for `subchannel` (`0..8`).
    pub fn subchannel_class(
        &self,
        subchannel: u8,
    ) -> Result<Option<MaxwellEngineClass>, MaxwellFrontError> {
        self.subchannels
            .get(usize::from(subchannel))
            .copied()
            .ok_or(MaxwellFrontError::SubchannelOutOfRange(subchannel))
    }

    /// Decodes and validates a 64-bit GPFIFO entry word (4-byte alignment and non-overflowing
    /// byte span), incrementing `gpfifo_entries_processed` on success.
    ///
    /// On error, marks the channel faulted and increments `errors_rejected`. Subsequent calls fail
    /// with [`MaxwellFrontError::ChannelFaulted`] until [`Self::reset`] is called.
    pub fn validate_gpfifo_entry(&mut self, raw: u64) -> Result<GpfifoEntry, MaxwellFrontError> {
        if self.faulted {
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(MaxwellFrontError::ChannelFaulted);
        }
        let entry = GpfifoEntry::decode(raw);
        if (entry.addr.get() & 3) != 0 {
            self.faulted = true;
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(MaxwellFrontError::MisalignedGpfifoAddress(entry.addr));
        }
        let byte_len = ByteLen::new(entry.word_count.get().wrapping_mul(4));
        let end = entry.addr.get().wrapping_add(byte_len.get());
        if end > MAX_GPU_VA_40_EXCLUSIVE {
            self.faulted = true;
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(MaxwellFrontError::InvalidAddressRange {
                context: "gpfifo_entry",
                gpu_va: entry.addr,
                len: byte_len,
            });
        }
        self.counters.gpfifo_entries_processed =
            self.counters.gpfifo_entries_processed.saturating_add(1);
        Ok(entry)
    }

    /// Validates a GPFIFO entry, verifies `words.len() == entry.word_count`, and decodes `words`
    /// into caller-owned `out`.
    ///
    /// On error, marks the channel faulted and increments `errors_rejected`. Subsequent calls fail
    /// with [`MaxwellFrontError::ChannelFaulted`] until [`Self::reset`] is called.
    pub fn push_gpfifo_entry(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        raw_entry: u64,
        words: &[u32],
        out: &mut Vec<MaxwellOp>,
    ) -> Result<GpfifoEntry, MaxwellFrontError> {
        let entry = self.validate_gpfifo_entry(raw_entry)?;
        if u64::try_from(words.len()) != Ok(entry.word_count.get()) {
            self.faulted = true;
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(MaxwellFrontError::InvalidDmaConfig(
                "GPFIFO entry word_count mismatch",
            ));
        }
        self.push_words(channel, work_seq, words, out)?;
        Ok(entry)
    }

    /// Consumes a slice of pushbuffer words for `(channel, work_seq)`, appending decoded
    /// [`MaxwellOp`]s to caller-owned `out`.
    ///
    /// On error, marks the channel faulted, truncates `out` back to its starting length, and
    /// increments `errors_rejected`. Subsequent calls fail with [`MaxwellFrontError::ChannelFaulted`]
    /// until [`Self::reset`] is called.
    pub fn push_words(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        words: &[u32],
        out: &mut Vec<MaxwellOp>,
    ) -> Result<(), MaxwellFrontError> {
        if self.faulted {
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(MaxwellFrontError::ChannelFaulted);
        }
        // Validate work_seq monotonicity before mutating any state.
        if let Some(previous) = self.active_work_seq {
            if work_seq < previous {
                self.faulted = true;
                self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                return Err(MaxwellFrontError::NonMonotonicWorkSeq {
                    actual: work_seq,
                    previous,
                });
            }
            if work_seq > previous {
                self.active_work_seq = Some(work_seq);
                self.next_ordinal = 0;
            }
        } else {
            self.active_work_seq = Some(work_seq);
            self.next_ordinal = 0;
        }

        let start_len = out.len();
        for &word in words {
            if let Err(err) = self.process_word(channel, work_seq, word, start_len, out) {
                out.truncate(start_len);
                self.faulted = true;
                self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                return Err(err);
            }
        }
        Ok(())
    }

    /// Asserts that no multi-word method packet or inline I2M upload was left truncated at the
    /// end of a submission.
    ///
    /// On error, marks the channel faulted and increments `errors_rejected`. Subsequent calls fail
    /// with [`MaxwellFrontError::ChannelFaulted`] until [`Self::reset`] is called.
    pub fn finish_submit(&mut self) -> Result<(), MaxwellFrontError> {
        if self.faulted {
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(MaxwellFrontError::ChannelFaulted);
        }
        if let Some(pending) = self.pending {
            self.faulted = true;
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(MaxwellFrontError::TruncatedCommand {
                remaining_words: pending.remaining_words,
            });
        }
        if let Some((written_bytes, expected_bytes)) = self.i2m.active_progress() {
            self.faulted = true;
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(MaxwellFrontError::TruncatedI2mUpload {
                written_bytes,
                expected_bytes,
            });
        }
        Ok(())
    }

    fn process_word(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        word: u32,
        start_len: usize,
        out: &mut Vec<MaxwellOp>,
    ) -> Result<(), MaxwellFrontError> {
        self.counters.words_consumed = self.counters.words_consumed.saturating_add(1);
        if let Some(mut pending) = self.pending {
            let is_last_call = pending.remaining_words == 1;
            self.dispatch_method(
                channel,
                work_seq,
                pending.subchannel,
                pending.method,
                word,
                is_last_call,
                start_len,
                out,
            )?;
            pending.remaining_words = pending.remaining_words.wrapping_sub(1);
            if pending.remaining_words == 0 {
                self.pending = None;
            } else {
                advance_pending_method(&mut pending)?;
                self.pending = Some(pending);
            }
            return Ok(());
        }

        if let Some(op) = SubDeviceMaskOp::decode(word) {
            match op {
                SubDeviceMaskOp::Set(mask) => self.subdevice_mask = mask,
                SubDeviceMaskOp::Store(mask) => self.stored_subdevice_mask = mask,
                SubDeviceMaskOp::Use => self.subdevice_mask = self.stored_subdevice_mask,
            }
            self.counters.subdevice_mask_ops = self.counters.subdevice_mask_ops.saturating_add(1);
            return Ok(());
        }
        let header = MethodHeader::decode(word)?;
        if header.mode == SubmissionMode::Inline {
            return self.dispatch_method(
                channel,
                work_seq,
                header.subchannel,
                header.method,
                u32::from(header.arg_or_count),
                true,
                start_len,
                out,
            );
        }
        if header.arg_or_count > self.limits.max_method_words {
            return Err(MaxwellFrontError::LimitExceeded {
                field: "max_method_words",
                actual: usize::from(header.arg_or_count),
                limit: usize::from(self.limits.max_method_words),
            });
        }
        if header.arg_or_count > 0 {
            self.pending = Some(PendingMethod {
                mode: header.mode,
                subchannel: header.subchannel,
                method: header.method,
                remaining_words: header.arg_or_count,
                incremented_once: false,
            });
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal stream dispatch carries explicit value-boundary context without extra allocation"
    )]
    fn dispatch_method(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        subchannel: u8,
        method: u16,
        arg: u32,
        is_last_call: bool,
        start_len: usize,
        out: &mut Vec<MaxwellOp>,
    ) -> Result<(), MaxwellFrontError> {
        if self.subdevice_mask & 1 == 0 {
            // Masked off for sub-device 0 (the only Switch GPU): consumed, not executed.
            self.counters.methods_masked = self.counters.methods_masked.saturating_add(1);
            return Ok(());
        }
        self.counters.methods_dispatched = self.counters.methods_dispatched.saturating_add(1);
        if method < puller_method::NON_PULLER_METHODS {
            return self.dispatch_puller_method(
                channel, work_seq, subchannel, method, arg, start_len, out,
            );
        }
        let class = self
            .subchannel_class(subchannel)?
            .ok_or(MaxwellFrontError::UnboundSubchannel { subchannel, method })?;
        match class {
            MaxwellEngineClass::KeplerInlineToMemory => {
                if let Some((upload, write_range)) =
                    self.i2m
                        .call_method(method, arg, self.limits.max_i2m_upload_bytes)?
                {
                    self.counters.i2m_uploads = self.counters.i2m_uploads.saturating_add(1);
                    self.emit_op(
                        channel,
                        work_seq,
                        Vec::new(),
                        vec![write_range],
                        MaxwellOpKind::I2mUpload(Box::new(upload)),
                        start_len,
                        out,
                    )?;
                }
            }
            MaxwellEngineClass::MaxwellDma | MaxwellEngineClass::AmpereDma => {
                let outcome = self.dma.call_method_with_class(class, method, arg)?;
                self.emit_dma_outcome(channel, work_seq, outcome, start_len, out)?;
            }
            MaxwellEngineClass::Fermi2d
            | MaxwellEngineClass::Maxwell3d
            | MaxwellEngineClass::Ampere3d
            | MaxwellEngineClass::MaxwellCompute
            | MaxwellEngineClass::AmpereCompute
            | MaxwellEngineClass::Nv01Timer
            | MaxwellEngineClass::AmpereChannelGpfifo => {
                self.emit_op(
                    channel,
                    work_seq,
                    Vec::new(),
                    Vec::new(),
                    MaxwellOpKind::EngineMethod(EngineMethodDispatch {
                        subchannel,
                        class,
                        method,
                        argument: arg,
                        is_last_call,
                    }),
                    start_len,
                    out,
                )?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal puller dispatch forwards value-boundary parameters directly"
    )]
    fn dispatch_puller_method(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        subchannel: u8,
        method: u16,
        arg: u32,
        start_len: usize,
        out: &mut Vec<MaxwellOp>,
    ) -> Result<(), MaxwellFrontError> {
        match method {
            puller_method::SET_OBJECT => {
                let class = MaxwellEngineClass::decode_set_object(arg)?;
                let slot = self
                    .subchannels
                    .get_mut(usize::from(subchannel))
                    .ok_or(MaxwellFrontError::SubchannelOutOfRange(subchannel))?;
                *slot = Some(class);
                if class.is_ampere() {
                    self.native_ampere_mode = true;
                }
                self.counters.subchannel_binds = self.counters.subchannel_binds.saturating_add(1);
                self.emit_op(
                    channel,
                    work_seq,
                    Vec::new(),
                    Vec::new(),
                    MaxwellOpKind::BindSubchannel { subchannel, class },
                    start_len,
                    out,
                )?;
            }
            puller_method::NOP
            | puller_method::NON_STALL_INTERRUPT
            | puller_method::REF_CNT
            | puller_method::MEM_OP_A
            | puller_method::MEM_OP_C
            | puller_method::MEM_OP_D => {}
            puller_method::SEMAPHORE_ADDRESS_HIGH => self.semaphore_addr_high = arg,
            puller_method::SEMAPHORE_ADDRESS_LOW => self.semaphore_addr_low = arg,
            puller_method::SEMAPHORE_SEQUENCE => self.semaphore_sequence = arg,
            puller_method::SEMAPHORE_TRIGGER => {
                self.emit_semaphore_trigger(channel, work_seq, arg, start_len, out)?;
            }
            puller_method::WRCACHE_FLUSH | puller_method::MEM_OP_B => {
                self.emit_op(
                    channel,
                    work_seq,
                    Vec::new(),
                    Vec::new(),
                    MaxwellOpKind::WriteCacheFlush,
                    start_len,
                    out,
                )?;
            }
            puller_method::SEMAPHORE_ACQUIRE => {
                self.emit_legacy_semaphore(channel, work_seq, arg, false, start_len, out)?;
            }
            puller_method::SEMAPHORE_RELEASE => {
                self.emit_legacy_semaphore(channel, work_seq, arg, true, start_len, out)?;
            }
            puller_method::SYNCPOINT_PAYLOAD => self.syncpoint_payload = arg,
            puller_method::SYNCPOINT_ACTION => {
                self.emit_syncpoint_action(channel, work_seq, arg, start_len, out)?;
            }
            puller_method::WAIT_FOR_IDLE => {
                self.counters.wfi_ops = self.counters.wfi_ops.saturating_add(1);
                self.emit_op(
                    channel,
                    work_seq,
                    Vec::new(),
                    Vec::new(),
                    MaxwellOpKind::WaitForIdle,
                    start_len,
                    out,
                )?;
            }
            _ => return Err(MaxwellFrontError::IllegalPullerMethod(method)),
        }
        Ok(())
    }

    fn emit_legacy_semaphore(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        payload: u32,
        is_release: bool,
        start_len: usize,
        out: &mut Vec<MaxwellOp>,
    ) -> Result<(), MaxwellFrontError> {
        let context = if is_release {
            "puller_semaphore_release"
        } else {
            "puller_semaphore_acquire"
        };
        let addr = combine_gpu_va_40(self.semaphore_addr_high, self.semaphore_addr_low, context)?;
        let byte_len = ByteLen::new(4);
        let range = make_gpu_range(context, addr, byte_len)?;
        if is_release {
            self.emit_op(
                channel,
                work_seq,
                Vec::new(),
                vec![range],
                MaxwellOpKind::Semaphore(SemaphoreAction::Release {
                    addr,
                    payload,
                    byte_len,
                }),
                start_len,
                out,
            )
        } else {
            self.emit_op(
                channel,
                work_seq,
                vec![range],
                Vec::new(),
                MaxwellOpKind::Semaphore(SemaphoreAction::Acquire {
                    addr,
                    payload,
                    op: SemaphoreAcquireOp::Equal,
                }),
                start_len,
                out,
            )
        }
    }

    fn emit_syncpoint_action(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        arg: u32,
        start_len: usize,
        out: &mut Vec<MaxwellOp>,
    ) -> Result<(), MaxwellFrontError> {
        let fence = FenceAction::decode(arg);
        let action = match fence.op {
            FenceOp::Increment => {
                self.counters.syncpoint_increments =
                    self.counters.syncpoint_increments.saturating_add(1);
                SyncpointAction::Increment {
                    id: fence.syncpoint_id,
                    payload: self.syncpoint_payload,
                }
            }
            FenceOp::Acquire => {
                self.counters.syncpoint_acquires =
                    self.counters.syncpoint_acquires.saturating_add(1);
                SyncpointAction::Acquire {
                    id: fence.syncpoint_id,
                    threshold: self.syncpoint_payload,
                }
            }
        };
        self.emit_op(
            channel,
            work_seq,
            Vec::new(),
            Vec::new(),
            MaxwellOpKind::Syncpoint(action),
            start_len,
            out,
        )
    }

    fn emit_semaphore_trigger(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        trigger_word: u32,
        start_len: usize,
        out: &mut Vec<MaxwellOp>,
    ) -> Result<(), MaxwellFrontError> {
        let op = SemaphoreTriggerOp::decode(trigger_word)?;
        let addr = combine_gpu_va_40(
            self.semaphore_addr_high,
            self.semaphore_addr_low,
            "puller_semaphore_trigger",
        )?;
        match op {
            SemaphoreTriggerOp::WriteLong => {
                let byte_len = SemaphoreReleaseSize::decode(trigger_word).byte_len();
                let range = make_gpu_range("puller_semaphore_release", addr, byte_len)?;
                self.emit_op(
                    channel,
                    work_seq,
                    Vec::new(),
                    vec![range],
                    MaxwellOpKind::Semaphore(SemaphoreAction::Release {
                        addr,
                        payload: self.semaphore_sequence,
                        byte_len,
                    }),
                    start_len,
                    out,
                )
            }
            SemaphoreTriggerOp::AcquireEqual
            | SemaphoreTriggerOp::AcquireGequal
            | SemaphoreTriggerOp::AcquireMask => {
                let acq_op = match op {
                    SemaphoreTriggerOp::AcquireEqual => SemaphoreAcquireOp::Equal,
                    SemaphoreTriggerOp::AcquireGequal => SemaphoreAcquireOp::Gequal,
                    SemaphoreTriggerOp::AcquireMask | SemaphoreTriggerOp::WriteLong => {
                        SemaphoreAcquireOp::Mask
                    }
                };
                let range = make_gpu_range("puller_semaphore_acquire", addr, ByteLen::new(4))?;
                self.emit_op(
                    channel,
                    work_seq,
                    vec![range],
                    Vec::new(),
                    MaxwellOpKind::Semaphore(SemaphoreAction::Acquire {
                        addr,
                        payload: self.semaphore_sequence,
                        op: acq_op,
                    }),
                    start_len,
                    out,
                )
            }
        }
    }

    fn emit_dma_outcome(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        outcome: DmaLaunchOutcome,
        start_len: usize,
        out: &mut Vec<MaxwellOp>,
    ) -> Result<(), MaxwellFrontError> {
        let had_transfer = outcome.transfer.is_some();
        let had_query = outcome.query.is_some();
        if let Some(transfer) = outcome.transfer {
            match transfer {
                DmaTransferOutcome::Copy(copy, read_range, write_range) => {
                    self.counters.dma_copies = self.counters.dma_copies.saturating_add(1);
                    self.emit_op(
                        channel,
                        work_seq,
                        vec![read_range],
                        vec![write_range],
                        MaxwellOpKind::DmaCopy(Box::new(copy)),
                        start_len,
                        out,
                    )?;
                }
                DmaTransferOutcome::Clear(clear, write_range) => {
                    self.counters.dma_clears = self.counters.dma_clears.saturating_add(1);
                    self.emit_op(
                        channel,
                        work_seq,
                        Vec::new(),
                        vec![write_range],
                        MaxwellOpKind::DmaClear(Box::new(clear)),
                        start_len,
                        out,
                    )?;
                }
            }
        }
        if let Some((report, write_range)) = outcome.query {
            self.counters.dma_queries = self.counters.dma_queries.saturating_add(1);
            self.emit_op(
                channel,
                work_seq,
                Vec::new(),
                vec![write_range],
                MaxwellOpKind::DmaQueryReport(report),
                start_len,
                out,
            )?;
        }
        if let Some(interrupt_type) = outcome.interrupt {
            self.counters.dma_interrupts = self.counters.dma_interrupts.saturating_add(1);
            self.emit_op(
                channel,
                work_seq,
                Vec::new(),
                Vec::new(),
                MaxwellOpKind::DmaInterrupt {
                    interrupt_type,
                    flush_enable: outcome.flush_enable,
                },
                start_len,
                out,
            )?;
        } else if !had_transfer && !had_query && outcome.flush_enable {
            self.counters.dma_flushes = self.counters.dma_flushes.saturating_add(1);
            self.emit_op(
                channel,
                work_seq,
                Vec::new(),
                Vec::new(),
                MaxwellOpKind::DmaFlush,
                start_len,
                out,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal op emitter avoids intermediate struct allocation on hot path"
    )]
    fn emit_op(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        reads: Vec<GpuVAddrRange>,
        guest_memory_writes: Vec<GpuVAddrRange>,
        kind: MaxwellOpKind,
        start_len: usize,
        out: &mut Vec<MaxwellOp>,
    ) -> Result<(), MaxwellFrontError> {
        let emitted_this_push = out.len().saturating_sub(start_len).saturating_add(1);
        if emitted_this_push > self.limits.max_ops_per_push {
            return Err(MaxwellFrontError::LimitExceeded {
                field: "max_ops_per_push",
                actual: emitted_this_push,
                limit: self.limits.max_ops_per_push,
            });
        }
        let op_ordinal = self.next_ordinal;
        self.next_ordinal = op_ordinal
            .checked_add(1)
            .ok_or(MaxwellFrontError::OrdinalOverflow(work_seq))?;
        out.push(MaxwellOp {
            pos: WritePos::new(work_seq, op_ordinal),
            channel,
            reads,
            guest_memory_writes,
            kind,
        });
        Ok(())
    }

    /// Streams pushbuffer words directly to `on_event` without allocating intermediate
    /// [`MaxwellOp`]s for contiguous 3D engine bursts or inline 3D methods.
    ///
    /// On [`StreamControl::ParkSemaphore`], decodes any remaining words of `words` into
    /// `parked_tail` and returns the unmet semaphore op so the executor can park the channel
    /// with bit-identical ordering to [`Self::push_words`].
    #[expect(
        clippy::too_many_lines,
        reason = "hot streaming puller loop keeps burst fast paths inline without per-word op allocation"
    )]
    pub(crate) fn stream_words<E>(
        &mut self,
        channel: ChannelHandle,
        work_seq: WorkSeq,
        words: &[u32],
        parked_tail: &mut Vec<MaxwellOp>,
        single_op: &mut Vec<MaxwellOp>,
        mut on_event: impl FnMut(PullerStreamEvent<'_>) -> Result<StreamControl, E>,
    ) -> Result<Option<MaxwellOp>, StreamWordsError<E>> {
        if self.faulted {
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(StreamWordsError::Front(MaxwellFrontError::ChannelFaulted));
        }
        if let Some(previous) = self.active_work_seq {
            if work_seq < previous {
                self.faulted = true;
                self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                return Err(StreamWordsError::Front(
                    MaxwellFrontError::NonMonotonicWorkSeq {
                        actual: work_seq,
                        previous,
                    },
                ));
            }
            if work_seq > previous {
                self.active_work_seq = Some(work_seq);
                self.next_ordinal = 0;
            }
        } else {
            self.active_work_seq = Some(work_seq);
            self.next_ordinal = 0;
        }

        let mut emitted_this_push: usize = 0;
        let mut idx: usize = 0;

        while idx < words.len() {
            // Fast path 1: active multi-word packet.
            if let Some(mut pending) = self.pending {
                let remaining_slice = words.len().saturating_sub(idx);
                let take = usize::from(pending.remaining_words).min(remaining_slice);
                if take > 0 {
                    if self.subdevice_mask & 1 == 0 {
                        let ends_packet = take == usize::from(pending.remaining_words);
                        if advance_pending_burst_checked(&mut pending, take, ends_packet) {
                            let take_u64 = u64::try_from(take).unwrap_or(u64::MAX);
                            self.counters.words_consumed =
                                self.counters.words_consumed.saturating_add(take_u64);
                            self.counters.methods_masked =
                                self.counters.methods_masked.saturating_add(take_u64);
                            self.pending = if ends_packet { None } else { Some(pending) };
                            idx = idx.saturating_add(take);
                            continue;
                        }
                        // Fall through to single-word path so error reporting matches exactly.
                    } else if pending.method >= puller_method::NON_PULLER_METHODS
                        && let Ok(Some(class)) = self.subchannel_class(pending.subchannel)
                        && (class.is_3d()
                            || matches!(
                                class,
                                MaxwellEngineClass::MaxwellCompute
                                    | MaxwellEngineClass::AmpereCompute
                            ))
                    {
                        let ends_packet = take == usize::from(pending.remaining_words);
                        let orig_subchannel = pending.subchannel;
                        let orig_method = pending.method;
                        let orig_inc_once = pending.incremented_once;
                        let next_emitted = emitted_this_push.saturating_add(take);
                        let take_u64 = u64::try_from(take).unwrap_or(u64::MAX);
                        if next_emitted <= self.limits.max_ops_per_push
                            && let Ok(take_u32) = u32::try_from(take)
                            && let Some(next_ord) = self.next_ordinal.checked_add(take_u32)
                            && advance_pending_burst_checked(&mut pending, take, ends_packet)
                            && let Some(slice) = words.get(idx..idx.saturating_add(take))
                        {
                            let first_pos = WritePos::new(work_seq, self.next_ordinal);
                            self.next_ordinal = next_ord;
                            emitted_this_push = next_emitted;
                            self.counters.words_consumed =
                                self.counters.words_consumed.saturating_add(take_u64);
                            self.counters.methods_dispatched =
                                self.counters.methods_dispatched.saturating_add(take_u64);
                            self.pending = if ends_packet { None } else { Some(pending) };
                            idx = idx.saturating_add(take);
                            let event = if class.is_3d() {
                                PullerStreamEvent::Engine3dBurst {
                                    first_pos,
                                    channel,
                                    class,
                                    mode: pending.mode,
                                    method: orig_method,
                                    incremented_once: orig_inc_once,
                                    ends_packet,
                                    words: slice,
                                }
                            } else {
                                PullerStreamEvent::ComputeBurst {
                                    subchannel: orig_subchannel,
                                    class,
                                    mode: pending.mode,
                                    method: orig_method,
                                    incremented_once: orig_inc_once,
                                    ends_packet,
                                    native_ampere_mode: self.native_ampere_mode,
                                    words: slice,
                                }
                            };
                            let ctrl = on_event(event).map_err(StreamWordsError::Callback)?;
                            if let StreamControl::ParkSemaphore(op) = ctrl {
                                if let Some(rest) = words.get(idx..)
                                    && !rest.is_empty()
                                {
                                    self.push_words(channel, work_seq, rest, parked_tail)
                                        .map_err(StreamWordsError::Front)?;
                                }
                                return Ok(Some(op));
                            }
                            continue;
                        }
                    }
                }
            } else if let Some(&word) = words.get(idx)
                && SubDeviceMaskOp::decode(word).is_none()
                && let Ok(header) = MethodHeader::decode(word)
                && self.subdevice_mask & 1 != 0
                && header.method >= puller_method::NON_PULLER_METHODS
                && let Ok(Some(class)) = self.subchannel_class(header.subchannel)
                && (class.is_3d()
                    || matches!(
                        class,
                        MaxwellEngineClass::MaxwellCompute | MaxwellEngineClass::AmpereCompute
                    ))
            {
                if header.mode == SubmissionMode::Inline {
                    let next_emitted = emitted_this_push.saturating_add(1);
                    if next_emitted <= self.limits.max_ops_per_push
                        && let Some(next_ord) = self.next_ordinal.checked_add(1)
                    {
                        let pos = WritePos::new(work_seq, self.next_ordinal);
                        self.next_ordinal = next_ord;
                        emitted_this_push = next_emitted;
                        self.counters.words_consumed =
                            self.counters.words_consumed.saturating_add(1);
                        self.counters.methods_dispatched =
                            self.counters.methods_dispatched.saturating_add(1);
                        idx = idx.saturating_add(1);
                        let event = if class.is_3d() {
                            PullerStreamEvent::Engine3dSingle {
                                pos,
                                channel,
                                class,
                                method: header.method,
                                argument: u32::from(header.arg_or_count),
                                is_last_call: true,
                            }
                        } else {
                            PullerStreamEvent::ComputeSingle {
                                subchannel: header.subchannel,
                                class,
                                method: header.method,
                                argument: u32::from(header.arg_or_count),
                                is_last_call: true,
                                native_ampere_mode: self.native_ampere_mode,
                            }
                        };
                        let ctrl = on_event(event).map_err(StreamWordsError::Callback)?;
                        if let StreamControl::ParkSemaphore(op) = ctrl {
                            if let Some(rest) = words.get(idx..)
                                && !rest.is_empty()
                            {
                                self.push_words(channel, work_seq, rest, parked_tail)
                                    .map_err(StreamWordsError::Front)?;
                            }
                            return Ok(Some(op));
                        }
                        continue;
                    }
                } else if header.arg_or_count == 0 {
                    self.counters.words_consumed = self.counters.words_consumed.saturating_add(1);
                    idx = idx.saturating_add(1);
                    continue;
                } else if header.arg_or_count <= self.limits.max_method_words {
                    let payload_start = idx.saturating_add(1);
                    let avail = words.len().saturating_sub(payload_start);
                    if avail == 0 {
                        self.counters.words_consumed =
                            self.counters.words_consumed.saturating_add(1);
                        self.pending = Some(PendingMethod {
                            mode: header.mode,
                            subchannel: header.subchannel,
                            method: header.method,
                            remaining_words: header.arg_or_count,
                            incremented_once: false,
                        });
                        idx = payload_start;
                        continue;
                    }
                    let take = usize::from(header.arg_or_count).min(avail);
                    let ends_packet = take == usize::from(header.arg_or_count);
                    let mut pending = PendingMethod {
                        mode: header.mode,
                        subchannel: header.subchannel,
                        method: header.method,
                        remaining_words: header.arg_or_count,
                        incremented_once: false,
                    };
                    let next_emitted = emitted_this_push.saturating_add(take);
                    let take_u64 = u64::try_from(take).unwrap_or(u64::MAX);
                    if next_emitted <= self.limits.max_ops_per_push
                        && let Ok(take_u32) = u32::try_from(take)
                        && let Some(next_ord) = self.next_ordinal.checked_add(take_u32)
                        && advance_pending_burst_checked(&mut pending, take, ends_packet)
                        && let Some(slice) =
                            words.get(payload_start..payload_start.saturating_add(take))
                    {
                        let first_pos = WritePos::new(work_seq, self.next_ordinal);
                        self.next_ordinal = next_ord;
                        emitted_this_push = next_emitted;
                        self.counters.words_consumed = self
                            .counters
                            .words_consumed
                            .saturating_add(take_u64.saturating_add(1));
                        self.counters.methods_dispatched =
                            self.counters.methods_dispatched.saturating_add(take_u64);
                        self.pending = if ends_packet { None } else { Some(pending) };
                        idx = payload_start.saturating_add(take);
                        let event = if class.is_3d() {
                            PullerStreamEvent::Engine3dBurst {
                                first_pos,
                                channel,
                                class,
                                mode: header.mode,
                                method: header.method,
                                incremented_once: false,
                                ends_packet,
                                words: slice,
                            }
                        } else {
                            PullerStreamEvent::ComputeBurst {
                                subchannel: header.subchannel,
                                class,
                                mode: header.mode,
                                method: header.method,
                                incremented_once: false,
                                ends_packet,
                                native_ampere_mode: self.native_ampere_mode,
                                words: slice,
                            }
                        };
                        let ctrl = on_event(event).map_err(StreamWordsError::Callback)?;
                        if let StreamControl::ParkSemaphore(op) = ctrl {
                            if let Some(rest) = words.get(idx..)
                                && !rest.is_empty()
                            {
                                self.push_words(channel, work_seq, rest, parked_tail)
                                    .map_err(StreamWordsError::Front)?;
                            }
                            return Ok(Some(op));
                        }
                        continue;
                    }
                }
            }

            // General single-word path (headers, subdevice masks, puller methods, non-3D engines,
            // and error/limit edge cases).
            let Some(&word) = words.get(idx) else {
                break;
            };
            single_op.clear();
            if let Err(err) = self.process_word(channel, work_seq, word, 0, single_op) {
                self.faulted = true;
                self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                return Err(StreamWordsError::Front(err));
            }
            idx = idx.saturating_add(1);
            // One word can emit several ops (`LAUNCH_DMA` with a semaphore release emits the
            // transfer and then the report): run them all, in emission order.
            let mut ops = single_op.drain(..);
            while let Some(op) = ops.next() {
                emitted_this_push = emitted_this_push.saturating_add(1);
                if emitted_this_push > self.limits.max_ops_per_push {
                    self.faulted = true;
                    self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                    return Err(StreamWordsError::Front(MaxwellFrontError::LimitExceeded {
                        field: "max_ops_per_push",
                        actual: emitted_this_push,
                        limit: self.limits.max_ops_per_push,
                    }));
                }
                let ctrl = on_event(PullerStreamEvent::Op {
                    op,
                    native_ampere_mode: self.native_ampere_mode,
                })
                .map_err(StreamWordsError::Callback)?;
                if let StreamControl::ParkSemaphore(unmet) = ctrl {
                    parked_tail.extend(ops);
                    if let Some(rest) = words.get(idx..)
                        && !rest.is_empty()
                    {
                        self.push_words(channel, work_seq, rest, parked_tail)
                            .map_err(StreamWordsError::Front)?;
                    }
                    return Ok(Some(unmet));
                }
            }
        }
        Ok(None)
    }
}

pub(crate) enum PullerStreamEvent<'a> {
    Op {
        op: MaxwellOp,
        native_ampere_mode: bool,
    },
    Engine3dSingle {
        pos: WritePos,
        channel: ChannelHandle,
        class: MaxwellEngineClass,
        method: u16,
        argument: u32,
        is_last_call: bool,
    },
    Engine3dBurst {
        first_pos: WritePos,
        channel: ChannelHandle,
        class: MaxwellEngineClass,
        mode: SubmissionMode,
        method: u16,
        incremented_once: bool,
        ends_packet: bool,
        words: &'a [u32],
    },
    ComputeSingle {
        subchannel: u8,
        class: MaxwellEngineClass,
        method: u16,
        argument: u32,
        is_last_call: bool,
        native_ampere_mode: bool,
    },
    ComputeBurst {
        subchannel: u8,
        class: MaxwellEngineClass,
        mode: SubmissionMode,
        method: u16,
        incremented_once: bool,
        ends_packet: bool,
        native_ampere_mode: bool,
        words: &'a [u32],
    },
}

pub(crate) enum StreamControl {
    Continue,
    ParkSemaphore(MaxwellOp),
}

pub(crate) enum StreamWordsError<E> {
    Front(MaxwellFrontError),
    Callback(E),
}

fn advance_pending_burst_checked(
    pending: &mut PendingMethod,
    take: usize,
    ends_packet: bool,
) -> bool {
    let Ok(take_u16) = u16::try_from(take) else {
        return false;
    };
    if take_u16 == 0 || take_u16 > pending.remaining_words {
        return false;
    }
    let next_rem = pending.remaining_words.saturating_sub(take_u16);
    match pending.mode {
        SubmissionMode::Increasing | SubmissionMode::IncreasingOld => {
            let steps = if ends_packet {
                take_u16.saturating_sub(1)
            } else {
                take_u16
            };
            let Some(next_m) = pending.method.checked_add(steps) else {
                return false;
            };
            if next_m > MAX_METHOD_OFFSET {
                return false;
            }
            pending.method = next_m;
            pending.remaining_words = next_rem;
            true
        }
        SubmissionMode::NonIncreasing
        | SubmissionMode::NonIncreasingOld
        | SubmissionMode::Inline => {
            pending.remaining_words = next_rem;
            true
        }
        SubmissionMode::IncreasingOnce => {
            if !pending.incremented_once && (take_u16 > 1 || !ends_packet) {
                let Some(next_m) = pending.method.checked_add(1) else {
                    return false;
                };
                if next_m > MAX_METHOD_OFFSET {
                    return false;
                }
                pending.method = next_m;
                pending.incremented_once = true;
            }
            pending.remaining_words = next_rem;
            true
        }
    }
}

fn advance_pending_method(pending: &mut PendingMethod) -> Result<(), MaxwellFrontError> {
    match pending.mode {
        SubmissionMode::Increasing | SubmissionMode::IncreasingOld => {
            let next = pending
                .method
                .checked_add(1)
                .filter(|&m| m <= MAX_METHOD_OFFSET)
                .ok_or(MaxwellFrontError::InvalidDmaConfig(
                    "increasing method offset overflow",
                ))?;
            pending.method = next;
        }
        SubmissionMode::NonIncreasing
        | SubmissionMode::NonIncreasingOld
        | SubmissionMode::Inline => {}
        SubmissionMode::IncreasingOnce => {
            if !pending.incremented_once {
                let next = pending
                    .method
                    .checked_add(1)
                    .filter(|&m| m <= MAX_METHOD_OFFSET)
                    .ok_or(MaxwellFrontError::InvalidDmaConfig(
                        "increasing-once method offset overflow",
                    ))?;
                pending.method = next;
                pending.incremented_once = true;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::maxwell::{
        FenceAction, FenceOp, GpfifoEntry, MaxwellEngineClass, MaxwellSpecError, MethodHeader,
        SubDeviceMaskOp, SubmissionMode, dma_reg, i2m_reg, puller_method,
    };
    use viberden_memory_model::WritePos;
    use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WordCount, WorkSeq};

    use super::{
        EngineMethodDispatch, Puller, SemaphoreAcquireOp, SemaphoreAction, SyncpointAction,
    };
    use crate::maxwell::{
        DmaClearOp, DmaCopyKind, DmaCopyOp, DmaOperandLayout, DmaQueryReport, DmaRemapPayload,
        I2mLayout, I2mUploadOp, MaxwellFrontError, MaxwellOp, MaxwellOpKind, PullerLimits,
        TextureHandle, TicDescriptor, TscDescriptor,
    };
    use crate::pipeline::GpuVAddrRange;

    fn assert_send_sync<T: Send + Sync + 'static>() {}

    fn new_test_puller(limits: PullerLimits) -> Puller {
        Puller::new(limits).expect("valid test puller limits")
    }

    fn test_channel(index: u32) -> ChannelHandle {
        ChannelHandle::from_raw_parts(index, 1).expect("valid test channel handle")
    }

    fn hdr(mode: SubmissionMode, subchannel: u8, method: u16, arg_or_count: u16) -> u32 {
        MethodHeader {
            method,
            subchannel,
            arg_or_count,
            mode,
        }
        .encode()
        .unwrap_or(0)
    }

    fn push_inc(buf: &mut Vec<u32>, sub: u8, method: u16, words: &[u32]) {
        let count = u16::try_from(words.len()).unwrap_or(0);
        buf.push(hdr(SubmissionMode::Increasing, sub, method, count));
        buf.extend_from_slice(words);
    }

    fn push_non_inc(buf: &mut Vec<u32>, sub: u8, method: u16, words: &[u32]) {
        let count = u16::try_from(words.len()).unwrap_or(0);
        buf.push(hdr(SubmissionMode::NonIncreasing, sub, method, count));
        buf.extend_from_slice(words);
    }

    fn append_bind_and_puller_preamble(s: &mut Vec<u32>) {
        // Bind subchannels 0..=4 (including valid GF100+ engine_id in bits [16..21)).
        push_inc(
            s,
            0,
            puller_method::SET_OBJECT,
            &[(0x15_u32 << 16) | (MaxwellEngineClass::Maxwell3d as u32)],
        );
        push_inc(
            s,
            1,
            puller_method::SET_OBJECT,
            &[MaxwellEngineClass::KeplerInlineToMemory as u32],
        );
        push_inc(
            s,
            2,
            puller_method::SET_OBJECT,
            &[MaxwellEngineClass::MaxwellDma as u32],
        );
        push_inc(
            s,
            3,
            puller_method::SET_OBJECT,
            &[MaxwellEngineClass::Fermi2d as u32],
        );
        push_inc(
            s,
            4,
            puller_method::SET_OBJECT,
            &[MaxwellEngineClass::MaxwellCompute as u32],
        );

        // Count-0 NOP, NOP, NON_STALL_INTERRUPT, REF_CNT, WRCACHE_FLUSH, WAIT_FOR_IDLE.
        s.push(hdr(SubmissionMode::Increasing, 0, puller_method::NOP, 0));
        s.push(hdr(SubmissionMode::Inline, 0, puller_method::NOP, 1));
        s.push(hdr(
            SubmissionMode::Inline,
            0,
            puller_method::NON_STALL_INTERRUPT,
            0,
        ));
        s.push(hdr(SubmissionMode::Inline, 0, puller_method::REF_CNT, 7));
        s.push(hdr(
            SubmissionMode::Inline,
            0,
            puller_method::WRCACHE_FLUSH,
            0,
        ));
        s.push(hdr(
            SubmissionMode::Inline,
            0,
            puller_method::WAIT_FOR_IDLE,
            0,
        ));
    }

    fn build_mixed_stream() -> (Vec<u32>, usize) {
        let mut s = Vec::new();
        append_bind_and_puller_preamble(&mut s);

        // I2M linear upload: 6 bytes (1 line, trims trailing 2 padding bytes) via IncreasingOnce.
        push_inc(
            &mut s,
            1,
            i2m_reg::LINE_LENGTH_IN,
            &[6, 1, 0, 0x0001_0000, 16],
        );
        let mid_i2m_split_index = s.len().saturating_add(2);
        s.push(hdr(
            SubmissionMode::IncreasingOnce,
            1,
            i2m_reg::LAUNCH_EXEC,
            3,
        ));
        s.push(1); // LAUNCH_EXEC (linear)
        s.push(0x4433_2211); // LOAD_INLINE_DATA word 0
        s.push(0xFFFF_6655); // LOAD_INLINE_DATA word 1 -> trimmed to 6 bytes

        // I2M block-linear upload (1 GOB = 512 B footprint, 4 bytes inline payload).
        push_inc(
            &mut s,
            1,
            i2m_reg::LINE_LENGTH_IN,
            &[4, 1, 0, 0x0002_0000, 0, 0, 64, 8, 1, 0, 0, 0, 0],
        );
        push_non_inc(&mut s, 1, i2m_reg::LOAD_INLINE_DATA, &[0xAABB_CCDD]);

        // DMA copy (PitchToBlockLinear) + DMA query (ReleaseFourWord).
        push_inc(
            &mut s,
            2,
            dma_reg::OFFSET_IN_HIGH,
            &[0, 0x3_0000, 0, 0x4_0000, 64, 64, 64, 8],
        );
        push_inc(&mut s, 2, dma_reg::DST_BLOCK_SIZE, &[0, 64, 8, 1, 0, 0]);
        push_inc(
            &mut s,
            2,
            dma_reg::SEMAPHORE_ADDR_HIGH,
            &[0, 0x1FF8, 0xCAFE],
        );
        s.push(hdr(SubmissionMode::Inline, 2, dma_reg::NOP, 0));
        push_inc(
            &mut s,
            2,
            dma_reg::LAUNCH_DMA,
            &[1 | (2 << 3) | (1 << 7) | (1 << 9)],
        );

        // DMA clear (1D, 16 * 4 = 64 B).
        push_inc(&mut s, 2, dma_reg::LINE_LENGTH_IN, &[16]);
        push_inc(
            &mut s,
            2,
            dma_reg::REMAP_CONST_A,
            &[0x1122_3344, 0, 4 | (3 << 16)],
        );
        push_inc(&mut s, 2, dma_reg::LAUNCH_DMA, &[1 | (1 << 8) | (1 << 10)]);

        // Syncpoint increment + acquire, legacy semaphore acquire + release.
        let sp_inc = FenceAction {
            op: FenceOp::Increment,
            syncpoint_id: 9,
        }
        .encode()
        .unwrap_or(0);
        let sp_acq = FenceAction {
            op: FenceOp::Acquire,
            syncpoint_id: 9,
        }
        .encode()
        .unwrap_or(0);
        push_inc(&mut s, 0, puller_method::SYNCPOINT_PAYLOAD, &[42, sp_inc]);
        push_inc(&mut s, 0, puller_method::SYNCPOINT_ACTION, &[sp_acq]);
        push_inc(
            &mut s,
            0,
            puller_method::SEMAPHORE_ADDRESS_HIGH,
            &[0, 0x5000],
        );
        push_inc(&mut s, 0, puller_method::SEMAPHORE_ACQUIRE, &[77]);
        push_inc(&mut s, 0, puller_method::SEMAPHORE_RELEASE, &[88]);

        // Forwarded 3D / 2D / Compute methods using IncreasingOld and NonIncreasingOld.
        s.push(hdr(SubmissionMode::IncreasingOld, 0, 0x0040, 2));
        s.push(0xAA);
        s.push(0xBB);
        s.push(hdr(SubmissionMode::NonIncreasingOld, 3, 0x0050, 2));
        s.push(0xCC);
        s.push(0xDD);
        s.push(hdr(SubmissionMode::Inline, 4, 0x0060, 0x123));

        (s, mid_i2m_split_index)
    }

    #[test]
    fn fragmentation_invariance_burst_chunks_and_mid_i2m_split() {
        let (stream, mid_split) = build_mixed_stream();
        let ch = test_channel(1);
        let seq = WorkSeq::new(10);

        // Reference burst via push_gpfifo_entry.
        let mut puller = new_test_puller(PullerLimits::default());
        let mut ops_burst = Vec::new();
        let entry_raw = GpfifoEntry {
            addr: GpuVAddr::new(0x0000_0001_0000_1000),
            allow_flush: true,
            is_push_buffer: false,
            word_count: WordCount::new(u64::try_from(stream.len()).unwrap_or(0)),
            sync: true,
        }
        .encode()
        .unwrap_or(0);
        assert!(
            puller
                .push_gpfifo_entry(ch, seq, entry_raw, &stream, &mut ops_burst)
                .is_ok()
        );
        assert_eq!(puller.finish_submit(), Ok(()));
        let counters_burst = puller.counters();
        assert_eq!(counters_burst.gpfifo_entries_processed, 1);
        assert_eq!(counters_burst.subchannel_binds, 5);
        assert_eq!(counters_burst.i2m_uploads, 2);
        assert_eq!(counters_burst.dma_copies, 1);
        assert_eq!(counters_burst.dma_clears, 1);
        assert_eq!(counters_burst.dma_queries, 1);
        assert_eq!(counters_burst.syncpoint_increments, 1);
        assert_eq!(counters_burst.syncpoint_acquires, 1);
        assert_eq!(counters_burst.wfi_ops, 1);
        assert_eq!(counters_burst.errors_rejected, 0);
        // Verify legacy semaphore acquire/release and is_last_call transitions explicitly.
        assert!(ops_burst.iter().any(|op| matches!(
            op.kind,
            MaxwellOpKind::Semaphore(SemaphoreAction::Acquire { payload: 77, .. })
        )));
        assert!(ops_burst.iter().any(|op| matches!(
            op.kind,
            MaxwellOpKind::Semaphore(SemaphoreAction::Release {
                payload: 88,
                byte_len,
                ..
            }) if byte_len == ByteLen::new(4)
        )));
        assert!(ops_burst.iter().any(|op| matches!(
            op.kind,
            MaxwellOpKind::EngineMethod(EngineMethodDispatch {
                method: 0x0040,
                argument: 0xAA,
                is_last_call: false,
                ..
            })
        )));
        assert!(ops_burst.iter().any(|op| matches!(
            op.kind,
            MaxwellOpKind::EngineMethod(EngineMethodDispatch {
                method: 0x0041,
                argument: 0xBB,
                is_last_call: true,
                ..
            })
        )));

        // Chunked deliveries (1, 2, 3, 5, 7 words) must match burst bit-for-bit.
        for chunk_size in [1_usize, 2, 3, 5, 7] {
            let mut puller = new_test_puller(PullerLimits::default());
            let mut ops = Vec::new();
            for chunk in stream.chunks(chunk_size) {
                assert_eq!(puller.push_words(ch, seq, chunk, &mut ops), Ok(()));
            }
            assert_eq!(puller.finish_submit(), Ok(()));
            assert_eq!(ops, ops_burst);
            let mut c = puller.counters();
            c.gpfifo_entries_processed = 1;
            assert_eq!(c, counters_burst);
        }

        // Explicit split right in the middle of I2M::LOAD_INLINE_DATA.
        let mut puller = new_test_puller(PullerLimits::default());
        let mut ops = Vec::new();
        let (left, right) = stream.split_at(mid_split);
        assert_eq!(puller.push_words(ch, seq, left, &mut ops), Ok(()));
        assert_eq!(puller.push_words(ch, seq, right, &mut ops), Ok(()));
        assert_eq!(puller.finish_submit(), Ok(()));
        assert_eq!(ops, ops_burst);
    }

    #[test]
    fn write_pos_monotonicity_ordinal_reset_and_overflow() {
        let mut puller = new_test_puller(PullerLimits::default());
        let ch = test_channel(2);
        let mut ops = Vec::new();
        let wfi = [hdr(
            SubmissionMode::Inline,
            0,
            puller_method::WAIT_FOR_IDLE,
            0,
        )];

        // Two pushes in WorkSeq(5) keep incrementing op_ordinal (0, 1).
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(5), &wfi, &mut ops),
            Ok(())
        );
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(5), &wfi, &mut ops),
            Ok(())
        );
        // Advancing to WorkSeq(6) resets op_ordinal to 0.
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(6), &wfi, &mut ops),
            Ok(())
        );

        let positions: Vec<WritePos> = ops.iter().map(|o| o.pos).collect();
        assert_eq!(
            positions,
            vec![
                WritePos::new(WorkSeq::new(5), 0),
                WritePos::new(WorkSeq::new(5), 1),
                WritePos::new(WorkSeq::new(6), 0),
            ]
        );

        // Regressive WorkSeq fails closed without mutating out and faults the channel.
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(5), &wfi, &mut ops),
            Err(MaxwellFrontError::NonMonotonicWorkSeq {
                actual: WorkSeq::new(5),
                previous: WorkSeq::new(6),
            })
        );
        assert_eq!(ops.len(), 3);
        assert!(puller.is_faulted());

        // OrdinalOverflow truncates out back to start_len on a fresh/reset puller.
        let mut puller_ovf = new_test_puller(PullerLimits::default());
        assert_eq!(
            puller_ovf.push_words(ch, WorkSeq::new(6), &wfi, &mut ops),
            Ok(())
        );
        let len_before = ops.len();
        puller_ovf.set_next_ordinal_for_test(u32::MAX);
        assert_eq!(
            puller_ovf.push_words(ch, WorkSeq::new(6), &wfi, &mut ops),
            Err(MaxwellFrontError::OrdinalOverflow(WorkSeq::new(6)))
        );
        assert_eq!(ops.len(), len_before);
        assert!(puller_ovf.is_faulted());
    }

    #[test]
    fn semaphore_trigger_write_long_4b_vs_16b_and_acquires() {
        let mut puller = new_test_puller(PullerLimits::default());
        let ch = test_channel(3);
        let seq = WorkSeq::new(1);
        let mut ops = Vec::new();
        let mut words = Vec::new();

        // Address 0x1FF8 crosses 4 KiB page boundary on 16 B WriteLong, not on 4 B WriteLong.
        push_inc(
            &mut words,
            0,
            puller_method::SEMAPHORE_ADDRESS_HIGH,
            &[0, 0x1FF8, 0x1234],
        );
        // Bit 24 = 0 => 16 B WriteLong.
        push_inc(&mut words, 0, puller_method::SEMAPHORE_TRIGGER, &[0x2]);
        // Bit 24 = 1 => 4 B fence release.
        push_inc(
            &mut words,
            0,
            puller_method::SEMAPHORE_TRIGGER,
            &[(1_u32 << 24) | 0x2],
        );
        // AcquireEqual, AcquireGequal, AcquireMask.
        push_inc(&mut words, 0, puller_method::SEMAPHORE_TRIGGER, &[0x1]);
        push_inc(&mut words, 0, puller_method::SEMAPHORE_TRIGGER, &[0x4]);
        push_inc(&mut words, 0, puller_method::SEMAPHORE_TRIGGER, &[0x8]);

        assert_eq!(puller.push_words(ch, seq, &words, &mut ops), Ok(()));
        assert_eq!(ops.len(), 5);

        let r16 = GpuVAddrRange::new(GpuVAddr::new(0x1FF8), ByteLen::new(16)).ok();
        let r4 = GpuVAddrRange::new(GpuVAddr::new(0x1FF8), ByteLen::new(4)).ok();
        assert_eq!(
            ops.first()
                .map(|o| (&o.kind, o.guest_memory_writes.first().copied())),
            Some((
                &MaxwellOpKind::Semaphore(SemaphoreAction::Release {
                    addr: GpuVAddr::new(0x1FF8),
                    payload: 0x1234,
                    byte_len: ByteLen::new(16),
                }),
                r16,
            ))
        );
        assert_eq!(
            ops.get(1)
                .map(|o| (&o.kind, o.guest_memory_writes.first().copied())),
            Some((
                &MaxwellOpKind::Semaphore(SemaphoreAction::Release {
                    addr: GpuVAddr::new(0x1FF8),
                    payload: 0x1234,
                    byte_len: ByteLen::new(4),
                }),
                r4,
            ))
        );
        assert_eq!(
            ops.get(2).map(|o| (&o.kind, o.reads.first().copied())),
            Some((
                &MaxwellOpKind::Semaphore(SemaphoreAction::Acquire {
                    addr: GpuVAddr::new(0x1FF8),
                    payload: 0x1234,
                    op: SemaphoreAcquireOp::Equal,
                }),
                r4,
            ))
        );
        assert_eq!(
            ops.get(3).map(|o| &o.kind),
            Some(&MaxwellOpKind::Semaphore(SemaphoreAction::Acquire {
                addr: GpuVAddr::new(0x1FF8),
                payload: 0x1234,
                op: SemaphoreAcquireOp::Gequal,
            }))
        );
        assert_eq!(
            ops.get(4).map(|o| &o.kind),
            Some(&MaxwellOpKind::Semaphore(SemaphoreAction::Acquire {
                addr: GpuVAddr::new(0x1FF8),
                payload: 0x1234,
                op: SemaphoreAcquireOp::Mask,
            }))
        );
    }

    #[test]
    fn semaphore_trigger_invalid_op_and_address_wrap_rejected() {
        let ch = test_channel(3);
        let seq = WorkSeq::new(1);
        let mut ops = Vec::new();

        // Reserved trigger op fails closed.
        let mut puller = new_test_puller(PullerLimits::default());
        let mut bad_op = Vec::new();
        push_inc(&mut bad_op, 0, puller_method::SEMAPHORE_TRIGGER, &[0x3]);
        assert!(matches!(
            puller.push_words(ch, seq, &bad_op, &mut ops),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "semaphore_trigger_op",
                    raw: 3,
                }
            ))
        ));

        // Wrap at u64::MAX - 8 (high > 0xFF) and 40-bit ceiling (0xFF_FFFF_FFF8 + 16) fail closed.
        let mut puller = new_test_puller(PullerLimits::default());
        let mut wrap_u64 = Vec::new();
        push_inc(
            &mut wrap_u64,
            0,
            puller_method::SEMAPHORE_ADDRESS_HIGH,
            &[u32::MAX, 0xFFFF_FFF8],
        );
        push_inc(&mut wrap_u64, 0, puller_method::SEMAPHORE_TRIGGER, &[0x2]);
        assert!(matches!(
            puller.push_words(ch, seq, &wrap_u64, &mut ops),
            Err(MaxwellFrontError::InvalidAddressRange { .. })
        ));

        let mut puller = new_test_puller(PullerLimits::default());
        let mut wrap_40 = Vec::new();
        push_inc(
            &mut wrap_40,
            0,
            puller_method::SEMAPHORE_ADDRESS_HIGH,
            &[0xFF, 0xFFFF_FFF8],
        );
        push_inc(&mut wrap_40, 0, puller_method::SEMAPHORE_TRIGGER, &[0x2]);
        assert!(matches!(
            puller.push_words(ch, seq, &wrap_40, &mut ops),
            Err(MaxwellFrontError::InvalidAddressRange { .. })
        ));
    }

    #[test]
    fn subdevice_mask_commands_take_no_data_and_gate_methods() {
        let mut puller = new_test_puller(PullerLimits::default());
        let ch = test_channel(4);
        let seq = WorkSeq::new(1);
        let mut ops = Vec::new();
        let mut words = Vec::new();
        // SET_SUB_DEVICE_MASK(0xFFF) as games emit it (0x0001_FFF0): one word, no data word.
        words.push(0x0001_FFF0);
        push_inc(&mut words, 0, puller_method::WAIT_FOR_IDLE, &[0]);
        // SET(0x002) masks sub-device 0 off: the WFI is consumed but not executed.
        words.push(0x0001_0020);
        push_inc(&mut words, 0, puller_method::WAIT_FOR_IDLE, &[0]);
        // STORE(0x001) + USE re-enables sub-device 0.
        words.push(0x0002_0010);
        words.push(0x0003_0000);
        push_inc(&mut words, 0, puller_method::WAIT_FOR_IDLE, &[0]);
        puller.push_words(ch, seq, &words, &mut ops).unwrap();
        puller.finish_submit().unwrap();
        let c = puller.counters();
        assert_eq!(c.subdevice_mask_ops, 4);
        assert_eq!(c.wfi_ops, 2);
        assert_eq!(c.methods_masked, 1);
        assert_eq!(c.errors_rejected, 0);
        assert_eq!(
            SubDeviceMaskOp::decode(0x0001_FFF0),
            Some(SubDeviceMaskOp::Set(0x0FFF))
        );
        assert_eq!(SubDeviceMaskOp::decode(0x2001_FFF0), None);
        assert_eq!(SubDeviceMaskOp::decode(0x0000_FFF0), None);
    }

    #[test]
    fn puller_limits_validation() {
        // Invalid PullerLimits fail closed.
        assert!(matches!(
            Puller::new(PullerLimits {
                max_method_words: 0,
                ..PullerLimits::default()
            }),
            Err(MaxwellFrontError::InvalidLimit(_))
        ));
        assert!(matches!(
            Puller::new(PullerLimits {
                max_method_words: 0x2000,
                ..PullerLimits::default()
            }),
            Err(MaxwellFrontError::InvalidLimit(_))
        ));
        assert!(matches!(
            Puller::new(PullerLimits {
                max_i2m_upload_bytes: 0,
                ..PullerLimits::default()
            }),
            Err(MaxwellFrontError::InvalidLimit(_))
        ));
        assert!(matches!(
            Puller::new(PullerLimits {
                max_ops_per_push: 0,
                ..PullerLimits::default()
            }),
            Err(MaxwellFrontError::InvalidLimit(_))
        ));
    }

    #[test]
    fn malformed_inputs_and_limit_ceilings() {
        let limits = PullerLimits {
            max_method_words: 4,
            max_i2m_upload_bytes: 16,
            max_ops_per_push: 2,
        };
        let mut puller = new_test_puller(limits);
        assert_eq!(puller.limits(), limits);
        assert_eq!(puller.subchannel_class(0), Ok(None));
        assert_eq!(
            puller.subchannel_class(8),
            Err(MaxwellFrontError::SubchannelOutOfRange(8))
        );

        let ch = test_channel(4);
        let seq = WorkSeq::new(1);
        let mut ops = Vec::new();

        // Unbound subchannel, illegal puller method, reserved submission mode, upper SET_OBJECT bits.
        assert_eq!(
            puller.push_words(
                ch,
                seq,
                &[hdr(SubmissionMode::Inline, 0, 0x0040, 1)],
                &mut ops
            ),
            Err(MaxwellFrontError::UnboundSubchannel {
                subchannel: 0,
                method: 0x0040,
            })
        );
        puller.reset();
        assert_eq!(
            puller.push_words(
                ch,
                seq,
                &[hdr(SubmissionMode::Inline, 0, puller_method::ILLEGAL, 0)],
                &mut ops
            ),
            Err(MaxwellFrontError::IllegalPullerMethod(
                puller_method::ILLEGAL
            ))
        );
        puller.reset();
        assert_eq!(
            puller.push_words(ch, seq, &[6_u32 << 29], &mut ops),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::ReservedSubmissionMode(6)
            ))
        );
        let bad_set_obj = (1_u32 << 21) | (MaxwellEngineClass::Maxwell3d as u32);
        let mut p_bad = new_test_puller(limits);
        assert_eq!(
            p_bad.push_words(
                ch,
                seq,
                &[
                    hdr(SubmissionMode::Increasing, 0, puller_method::SET_OBJECT, 1),
                    bad_set_obj
                ],
                &mut ops
            ),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::UnknownEngineClass(bad_set_obj)
            ))
        );
    }

    #[test]
    fn puller_limit_ceilings_enforced() {
        let limits = PullerLimits {
            max_method_words: 4,
            max_i2m_upload_bytes: 16,
            max_ops_per_push: 2,
        };
        let mut puller = new_test_puller(limits);
        let ch = test_channel(4);
        let seq = WorkSeq::new(1);
        let mut ops = Vec::new();

        // Exact boundary arg_or_count == max_method_words (4) succeeds; 5 fails closed.
        assert_eq!(
            puller.push_words(
                ch,
                seq,
                &[
                    hdr(SubmissionMode::NonIncreasing, 0, puller_method::NOP, 4),
                    0,
                    0,
                    0,
                    0
                ],
                &mut ops
            ),
            Ok(())
        );
        assert_eq!(
            puller.push_words(
                ch,
                seq,
                &[hdr(SubmissionMode::Increasing, 0, puller_method::NOP, 5)],
                &mut ops
            ),
            Err(MaxwellFrontError::LimitExceeded {
                field: "max_method_words",
                actual: 5,
                limit: 4,
            })
        );
        puller.reset();
        let three_wfi = [
            hdr(SubmissionMode::Inline, 0, puller_method::WAIT_FOR_IDLE, 0),
            hdr(SubmissionMode::Inline, 0, puller_method::WAIT_FOR_IDLE, 0),
            hdr(SubmissionMode::Inline, 0, puller_method::WAIT_FOR_IDLE, 0),
        ];
        assert_eq!(
            puller.push_words(ch, seq, &three_wfi, &mut ops),
            Err(MaxwellFrontError::LimitExceeded {
                field: "max_ops_per_push",
                actual: 3,
                limit: 2,
            })
        );
        assert_eq!(ops.len(), 0);
    }

    #[test]
    fn gpfifo_validation_and_truncated_command_rejected() {
        let mut puller = new_test_puller(PullerLimits::default());
        let ch = test_channel(4);
        let seq = WorkSeq::new(1);
        let mut ops = Vec::new();

        // GPFIFO misaligned, 40-bit overflow, and word_count mismatch.
        assert_eq!(
            puller.validate_gpfifo_entry(0x0000_1002),
            Err(MaxwellFrontError::MisalignedGpfifoAddress(GpuVAddr::new(
                0x0000_1002
            )))
        );
        assert!(puller.is_faulted());
        puller.reset();

        // Exact 40-bit ceiling (end == 1 << 40) succeeds; crossing 1 << 40 fails closed.
        let exact_ceiling = GpfifoEntry {
            addr: GpuVAddr::new(0x00FF_FFFF_FFF8),
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::new(2),
            sync: false,
        }
        .encode()
        .unwrap_or(0);
        assert!(puller.validate_gpfifo_entry(exact_ceiling).is_ok());

        let overflow_entry = GpfifoEntry {
            addr: GpuVAddr::new(0x00FF_FFFF_FFFC),
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::new(2),
            sync: false,
        }
        .encode()
        .unwrap_or(0);
        assert!(matches!(
            puller.validate_gpfifo_entry(overflow_entry),
            Err(MaxwellFrontError::InvalidAddressRange {
                context: "gpfifo_entry",
                ..
            })
        ));
        assert!(puller.is_faulted());
        puller.reset();
        let ok_entry = GpfifoEntry {
            addr: GpuVAddr::new(0x1000),
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::new(2),
            sync: false,
        }
        .encode()
        .unwrap_or(0);
        assert!(matches!(
            puller.push_gpfifo_entry(ch, seq, ok_entry, &[0], &mut ops),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
        assert!(puller.is_faulted());
        puller.reset();

        // Truncated command fails closed on finish_submit() and faults the channel.
        assert_eq!(
            puller.push_words(
                ch,
                seq,
                &[hdr(SubmissionMode::Increasing, 0, puller_method::NOP, 2), 0],
                &mut ops
            ),
            Ok(())
        );
        assert_eq!(
            puller.finish_submit(),
            Err(MaxwellFrontError::TruncatedCommand { remaining_words: 1 })
        );
        assert!(puller.is_faulted());
    }

    #[test]
    fn truncated_i2m_method_overflow_send_sync_and_error_display() {
        let mut puller = new_test_puller(PullerLimits::default());
        let ch = test_channel(5);
        let seq = WorkSeq::new(1);
        let mut ops = Vec::new();
        let mut words = Vec::new();
        push_inc(
            &mut words,
            0,
            puller_method::SET_OBJECT,
            &[MaxwellEngineClass::Maxwell3d as u32],
        );
        push_inc(
            &mut words,
            1,
            puller_method::SET_OBJECT,
            &[MaxwellEngineClass::KeplerInlineToMemory as u32],
        );
        // Start an 8-byte I2M upload and supply only 4 bytes.
        push_inc(
            &mut words,
            1,
            i2m_reg::LINE_LENGTH_IN,
            &[8, 1, 0, 0x1000, 8],
        );
        push_inc(&mut words, 1, i2m_reg::LAUNCH_EXEC, &[1]);
        push_non_inc(&mut words, 1, i2m_reg::LOAD_INLINE_DATA, &[0x1122_3344]);
        assert_eq!(puller.push_words(ch, seq, &words, &mut ops), Ok(()));
        assert_eq!(
            puller.finish_submit(),
            Err(MaxwellFrontError::TruncatedI2mUpload {
                written_bytes: 4,
                expected_bytes: 8,
            })
        );
        assert!(puller.is_faulted());

        // Increasing and IncreasingOnce overflow past 0x1FFF fail closed.
        let mut p2 = new_test_puller(PullerLimits::default());
        assert_eq!(
            p2.push_words(
                ch,
                seq,
                &[
                    hdr(SubmissionMode::Increasing, 0, puller_method::SET_OBJECT, 1),
                    MaxwellEngineClass::Maxwell3d as u32,
                ],
                &mut ops
            ),
            Ok(())
        );
        assert!(matches!(
            p2.push_words(
                ch,
                seq,
                &[hdr(SubmissionMode::Increasing, 0, 0x1FFF, 2), 0, 0],
                &mut ops
            ),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));

        let mut p3 = new_test_puller(PullerLimits::default());
        assert_eq!(
            p3.push_words(
                ch,
                seq,
                &[
                    hdr(SubmissionMode::Increasing, 0, puller_method::SET_OBJECT, 1),
                    MaxwellEngineClass::Maxwell3d as u32,
                ],
                &mut ops
            ),
            Ok(())
        );
        assert!(matches!(
            p3.push_words(
                ch,
                seq,
                &[hdr(SubmissionMode::IncreasingOnce, 0, 0x1FFF, 2), 0, 0],
                &mut ops
            ),
            Err(MaxwellFrontError::InvalidDmaConfig(_))
        ));
    }

    #[test]
    fn puller_faulted_state_rejects_until_reset_and_recovers() {
        let limits = PullerLimits {
            max_method_words: 16,
            max_i2m_upload_bytes: 1024,
            max_ops_per_push: 64,
        };
        let mut puller = new_test_puller(limits);
        let ch = test_channel(6);
        let mut ops = Vec::new();
        let wfi = [hdr(
            SubmissionMode::Inline,
            0,
            puller_method::WAIT_FOR_IDLE,
            0,
        )];
        assert!(!puller.is_faulted());

        // Bind subchannel 0 and set WorkSeq(10) + register state before faulting.
        let mut setup = Vec::new();
        push_inc(
            &mut setup,
            0,
            puller_method::SET_OBJECT,
            &[MaxwellEngineClass::Maxwell3d as u32],
        );
        push_inc(
            &mut setup,
            0,
            puller_method::SEMAPHORE_ADDRESS_HIGH,
            &[0, 0x5000, 0x77],
        );
        push_inc(&mut setup, 0, puller_method::SYNCPOINT_PAYLOAD, &[0x55]);
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(10), &setup, &mut ops),
            Ok(())
        );
        assert_eq!(
            puller.subchannel_class(0),
            Ok(Some(MaxwellEngineClass::Maxwell3d))
        );

        // Fault via push_words (illegal puller method).
        let bad = [hdr(SubmissionMode::Inline, 0, puller_method::ILLEGAL, 0)];
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(10), &bad, &mut ops),
            Err(MaxwellFrontError::IllegalPullerMethod(
                puller_method::ILLEGAL
            ))
        );
        assert!(puller.is_faulted());
        assert_eq!(puller.counters().errors_rejected, 1);

        // Subsequent push_words, push_gpfifo_entry, and finish_submit return ChannelFaulted.
        let entry_raw = GpfifoEntry {
            addr: GpuVAddr::new(0x1000),
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::new(1),
            sync: false,
        }
        .encode()
        .unwrap_or(0);
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(10), &wfi, &mut ops),
            Err(MaxwellFrontError::ChannelFaulted)
        );
        assert_eq!(
            puller.push_gpfifo_entry(ch, WorkSeq::new(10), entry_raw, &wfi, &mut ops),
            Err(MaxwellFrontError::ChannelFaulted)
        );
        assert_eq!(
            puller.finish_submit(),
            Err(MaxwellFrontError::ChannelFaulted)
        );
        assert_eq!(puller.counters().errors_rejected, 4);

        // reset() clears protocol/fault state while preserving limits and counters.
        puller.reset();
        assert!(!puller.is_faulted());
        assert_eq!(puller.limits(), limits);
        assert_eq!(puller.counters().errors_rejected, 4);
        assert_eq!(puller.subchannel_class(0), Ok(None));

        // Faulting via push_gpfifo_entry invalid address also faults the channel.
        assert_eq!(
            puller.push_gpfifo_entry(ch, WorkSeq::new(0), 0x1002, &wfi, &mut ops),
            Err(MaxwellFrontError::MisalignedGpfifoAddress(GpuVAddr::new(
                0x1002
            )))
        );
        assert!(puller.is_faulted());
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(0), &wfi, &mut ops),
            Err(MaxwellFrontError::ChannelFaulted)
        );
        assert_eq!(puller.counters().errors_rejected, 6);

        // After reset(), channel operates normally from WorkSeq(0), ordinal 0.
        puller.reset();
        assert!(!puller.is_faulted());
        ops.clear();
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(0), &wfi, &mut ops),
            Ok(())
        );
        assert_eq!(puller.finish_submit(), Ok(()));
        assert_eq!(
            ops.first().map(|o| o.pos),
            Some(WritePos::new(WorkSeq::new(0), 0))
        );
    }

    #[test]
    fn validate_gpfifo_entry_respects_and_latches_channel_fault() {
        let mut puller = new_test_puller(PullerLimits::default());
        let ch = test_channel(6);
        let mut ops = Vec::new();
        let valid_entry = GpfifoEntry {
            addr: GpuVAddr::new(0x1000),
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::new(1),
            sync: false,
        }
        .encode()
        .unwrap_or(0);
        let overflow_entry = GpfifoEntry {
            addr: GpuVAddr::new(0x00FF_FFFF_FFFC),
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::new(2),
            sync: false,
        }
        .encode()
        .unwrap_or(0);

        // 1. Channel faulted beforehand by push_words: validate_gpfifo_entry must not bypass latch.
        let bad = [hdr(SubmissionMode::Inline, 0, puller_method::ILLEGAL, 0)];
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(1), &bad, &mut ops),
            Err(MaxwellFrontError::IllegalPullerMethod(
                puller_method::ILLEGAL
            ))
        );
        assert!(puller.is_faulted());
        assert_eq!(puller.counters().errors_rejected, 1);
        assert_eq!(
            puller.validate_gpfifo_entry(valid_entry),
            Err(MaxwellFrontError::ChannelFaulted)
        );
        assert_eq!(puller.counters().errors_rejected, 2);
        assert_eq!(puller.counters().gpfifo_entries_processed, 0);

        // 2. Misaligned GPFIFO entry latches faulted and blocks subsequent calls until reset().
        puller.reset();
        assert_eq!(
            puller.validate_gpfifo_entry(0x1002),
            Err(MaxwellFrontError::MisalignedGpfifoAddress(GpuVAddr::new(
                0x1002
            )))
        );
        assert!(puller.is_faulted());
        assert_eq!(puller.counters().errors_rejected, 3);
        assert_eq!(
            puller.validate_gpfifo_entry(valid_entry),
            Err(MaxwellFrontError::ChannelFaulted)
        );
        assert_eq!(puller.counters().errors_rejected, 4);

        // 3. 40-bit overflow GPFIFO entry also latches faulted and blocks subsequent calls.
        puller.reset();
        assert!(matches!(
            puller.validate_gpfifo_entry(overflow_entry),
            Err(MaxwellFrontError::InvalidAddressRange {
                context: "gpfifo_entry",
                ..
            })
        ));
        assert!(puller.is_faulted());
        assert_eq!(puller.counters().errors_rejected, 5);
        assert_eq!(
            puller.validate_gpfifo_entry(valid_entry),
            Err(MaxwellFrontError::ChannelFaulted)
        );
        assert_eq!(puller.counters().errors_rejected, 6);

        // 4. After reset(), validate_gpfifo_entry accepts valid entries again.
        puller.reset();
        assert!(!puller.is_faulted());
        assert!(puller.validate_gpfifo_entry(valid_entry).is_ok());
        assert_eq!(puller.counters().gpfifo_entries_processed, 1);
    }

    #[test]
    fn puller_emits_distinct_dma_pitch2d_ops_by_value() {
        let mut puller = new_test_puller(PullerLimits::default());
        let ch = test_channel(7);
        let seq = WorkSeq::new(1);
        let mut stream = Vec::new();
        push_inc(
            &mut stream,
            2,
            puller_method::SET_OBJECT,
            &[MaxwellEngineClass::MaxwellDma as u32],
        );
        // Copy A: 2 lines, (line_length=4, pitch_in=12, pitch_out=12) => 16 B footprint.
        push_inc(
            &mut stream,
            2,
            dma_reg::OFFSET_IN_HIGH,
            &[0, 0x1_0000, 0, 0x2_0000, 12, 12, 4, 2],
        );
        let launch_pitch_2d = 1 | (1 << 7) | (1 << 8) | (1 << 9);
        push_inc(&mut stream, 2, dma_reg::LAUNCH_DMA, &[launch_pitch_2d]);

        // Copy B: 2 lines, (line_length=8, pitch_in=8, pitch_out=8) => same 16 B footprint.
        push_inc(&mut stream, 2, dma_reg::PITCH_IN, &[8, 8, 8, 2]);
        push_inc(&mut stream, 2, dma_reg::LAUNCH_DMA, &[launch_pitch_2d]);

        let mut ops = Vec::new();
        assert_eq!(puller.push_words(ch, seq, &stream, &mut ops), Ok(()));
        assert_eq!(puller.finish_submit(), Ok(()));
        assert_eq!(ops.len(), 3);
        let (Some(op_a), Some(op_b)) = (ops.get(1), ops.get(2)) else {
            assert_eq!(ops.len(), 3);
            return;
        };
        assert_ne!(op_a.kind, op_b.kind);
        assert!(matches!(
            &op_a.kind,
            MaxwellOpKind::DmaCopy(copy)
                if copy.line_length_in == 4
                    && copy.line_count == 2
                    && copy.src_layout == DmaOperandLayout::Pitch2D { pitch: 12 }
                    && copy.dst_layout == DmaOperandLayout::Pitch2D { pitch: 12 }
        ));
        assert!(matches!(
            &op_b.kind,
            MaxwellOpKind::DmaCopy(copy)
                if copy.line_length_in == 8
                    && copy.line_count == 2
                    && copy.src_layout == DmaOperandLayout::Pitch2D { pitch: 8 }
                    && copy.dst_layout == DmaOperandLayout::Pitch2D { pitch: 8 }
        ));
    }

    #[test]
    fn puller_dma_interrupt_and_flush_distinguish_launch_modes() -> Result<(), MaxwellFrontError> {
        let ch = test_channel(8);
        let run_launch = |launch_word: u32| -> Result<
            (Vec<MaxwellOp>, crate::maxwell::PullerCounters),
            MaxwellFrontError,
        > {
            let mut puller = new_test_puller(PullerLimits::default());
            let mut stream = Vec::new();
            push_inc(
                &mut stream,
                2,
                puller_method::SET_OBJECT,
                &[MaxwellEngineClass::MaxwellDma as u32],
            );
            push_inc(
                &mut stream,
                2,
                dma_reg::OFFSET_IN_HIGH,
                &[0, 0x1000, 0, 0x2000, 0, 0, 4],
            );
            push_inc(&mut stream, 2, dma_reg::LAUNCH_DMA, &[launch_word]);
            let mut ops = Vec::new();
            puller.push_words(ch, WorkSeq::new(1), &stream, &mut ops)?;
            puller.finish_submit()?;
            Ok((ops, puller.counters()))
        };

        let (ops_plain, cnt_plain) = run_launch(0x181)?;
        let (ops_blocking, cnt_blocking) = run_launch(0x1A1)?;
        let (ops_nonblocking, cnt_nonblocking) = run_launch(0x1C1)?;
        let (ops_flush, cnt_flush) = run_launch(0x185)?;

        // All four LAUNCH_DMA encodings produce pairwise distinct MaxwellOp vectors.
        let all = [&ops_plain, &ops_blocking, &ops_nonblocking, &ops_flush];
        for (i, lhs) in all.iter().enumerate() {
            for (j, rhs) in all.iter().enumerate() {
                if i != j {
                    assert_ne!(lhs, rhs, "launch modes {i} and {j} must differ");
                }
            }
        }

        assert_eq!(ops_plain.len(), 2);
        assert!(matches!(
            ops_plain.get(1).map(|o| &o.kind),
            Some(MaxwellOpKind::DmaCopy(copy)) if !copy.flush_enable
        ));
        assert_eq!(cnt_plain.dma_copies, 1);
        assert_eq!(cnt_plain.dma_interrupts, 0);
        assert_eq!(cnt_plain.dma_flushes, 0);

        assert_eq!(ops_blocking.len(), 3);
        assert_eq!(
            ops_blocking.get(2).map(|o| &o.kind),
            Some(&MaxwellOpKind::DmaInterrupt {
                interrupt_type: crate::maxwell::DmaInterruptType::Blocking,
                flush_enable: false,
            })
        );
        assert_eq!(cnt_blocking.dma_interrupts, 1);
        assert_eq!(cnt_blocking.dma_flushes, 0);

        assert_eq!(ops_nonblocking.len(), 3);
        assert_eq!(
            ops_nonblocking.get(2).map(|o| &o.kind),
            Some(&MaxwellOpKind::DmaInterrupt {
                interrupt_type: crate::maxwell::DmaInterruptType::NonBlocking,
                flush_enable: false,
            })
        );
        assert_eq!(cnt_nonblocking.dma_interrupts, 1);

        assert_eq!(ops_flush.len(), 2);
        assert!(matches!(
            ops_flush.get(1).map(|o| &o.kind),
            Some(MaxwellOpKind::DmaCopy(copy)) if copy.flush_enable
        ));
        assert_eq!(cnt_flush.dma_flushes, 0);

        // Reserved interrupt_type == 3 fails closed.
        assert_eq!(
            run_launch(0x1E1),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "dma_interrupt_type",
                    raw: 3,
                }
            ))
        );
        Ok(())
    }

    #[test]
    fn puller_dma_no_transfer_interrupt_and_flush_ops() {
        let ch = test_channel(8);
        let mut puller = new_test_puller(PullerLimits::default());
        let mut stream = Vec::new();
        push_inc(
            &mut stream,
            2,
            puller_method::SET_OBJECT,
            &[MaxwellEngineClass::MaxwellDma as u32],
        );
        push_inc(&mut stream, 2, dma_reg::LAUNCH_DMA, &[1 << 5]);
        push_inc(&mut stream, 2, dma_reg::LAUNCH_DMA, &[(2 << 5) | (1 << 2)]);
        push_inc(&mut stream, 2, dma_reg::LAUNCH_DMA, &[1 << 2]);
        // No-transfer query + flush_enable emits DmaQueryReport only (no redundant DmaFlush).
        push_inc(
            &mut stream,
            2,
            dma_reg::SEMAPHORE_ADDR_HIGH,
            &[0, 0x3000, 0xCAFE],
        );
        push_inc(&mut stream, 2, dma_reg::LAUNCH_DMA, &[(1 << 3) | (1 << 2)]);
        let mut ops = Vec::new();
        assert_eq!(
            puller.push_words(ch, WorkSeq::new(2), &stream, &mut ops),
            Ok(())
        );
        assert_eq!(puller.finish_submit(), Ok(()));
        assert_eq!(ops.len(), 5);
        assert_eq!(
            ops.get(1).map(|o| &o.kind),
            Some(&MaxwellOpKind::DmaInterrupt {
                interrupt_type: crate::maxwell::DmaInterruptType::Blocking,
                flush_enable: false,
            })
        );
        assert_eq!(
            ops.get(2).map(|o| &o.kind),
            Some(&MaxwellOpKind::DmaInterrupt {
                interrupt_type: crate::maxwell::DmaInterruptType::NonBlocking,
                flush_enable: true,
            })
        );
        assert_eq!(ops.get(3).map(|o| &o.kind), Some(&MaxwellOpKind::DmaFlush));
        assert_eq!(
            ops.get(4).map(|o| &o.kind),
            Some(&MaxwellOpKind::DmaQueryReport(DmaQueryReport {
                addr: GpuVAddr::new(0x3000),
                payload: 0xCAFE,
                byte_len: ByteLen::new(4),
                flush_enable: true,
            }))
        );
        assert_eq!(puller.counters().dma_interrupts, 2);
        assert_eq!(puller.counters().dma_flushes, 1);
        assert_eq!(puller.counters().dma_queries, 1);
    }

    #[test]
    fn puller_dma_semaphore_only_preserves_flush_enable_without_duplicate_flush() {
        let run_launch = |launch_word: u32| {
            let ch = test_channel(9);
            let mut puller = new_test_puller(PullerLimits::default());
            let mut stream = Vec::new();
            push_inc(&mut stream, 2, puller_method::SET_OBJECT, &[0xB0B5]);
            push_inc(&mut stream, 2, 0x90, &[0, 0x0001_0000, 42]);
            push_inc(&mut stream, 2, 0xC0, &[launch_word]);
            let mut ops = Vec::new();
            assert_eq!(
                puller.push_words(ch, WorkSeq::new(1), &stream, &mut ops),
                Ok(())
            );
            assert_eq!(puller.finish_submit(), Ok(()));
            (ops, puller.counters())
        };

        // 4-byte semaphore release: flush_enable = false (0x08) vs true (0x0C).
        let (ops_4b_no_flush, cnt_4b_no_flush) = run_launch(0x08);
        let (ops_4b_flush, cnt_4b_flush) = run_launch(0x0C);
        assert_ne!(ops_4b_no_flush, ops_4b_flush);
        assert_eq!(ops_4b_no_flush.len(), 2);
        assert_eq!(ops_4b_flush.len(), 2);
        assert_eq!(cnt_4b_no_flush.dma_flushes, 0);
        assert_eq!(cnt_4b_flush.dma_flushes, 0);
        assert_eq!(cnt_4b_no_flush.dma_queries, 1);
        assert_eq!(cnt_4b_flush.dma_queries, 1);
        assert_eq!(
            ops_4b_no_flush.get(1).map(|o| &o.kind),
            Some(&MaxwellOpKind::DmaQueryReport(DmaQueryReport {
                addr: GpuVAddr::new(0x0001_0000),
                payload: 42,
                byte_len: ByteLen::new(4),
                flush_enable: false,
            }))
        );
        assert_eq!(
            ops_4b_flush.get(1).map(|o| &o.kind),
            Some(&MaxwellOpKind::DmaQueryReport(DmaQueryReport {
                addr: GpuVAddr::new(0x0001_0000),
                payload: 42,
                byte_len: ByteLen::new(4),
                flush_enable: true,
            }))
        );

        // 16-byte semaphore release: flush_enable = false (0x10) vs true (0x14).
        let (ops_16b_no_flush, cnt_16b_no_flush) = run_launch(0x10);
        let (ops_16b_flush, cnt_16b_flush) = run_launch(0x14);
        assert_ne!(ops_16b_no_flush, ops_16b_flush);
        assert_eq!(ops_16b_no_flush.len(), 2);
        assert_eq!(ops_16b_flush.len(), 2);
        assert_eq!(cnt_16b_no_flush.dma_flushes, 0);
        assert_eq!(cnt_16b_flush.dma_flushes, 0);
        assert_eq!(cnt_16b_no_flush.dma_queries, 1);
        assert_eq!(cnt_16b_flush.dma_queries, 1);
        assert_eq!(
            ops_16b_no_flush.get(1).map(|o| &o.kind),
            Some(&MaxwellOpKind::DmaQueryReport(DmaQueryReport {
                addr: GpuVAddr::new(0x0001_0000),
                payload: 42,
                byte_len: ByteLen::new(16),
                flush_enable: false,
            }))
        );
        assert_eq!(
            ops_16b_flush.get(1).map(|o| &o.kind),
            Some(&MaxwellOpKind::DmaQueryReport(DmaQueryReport {
                addr: GpuVAddr::new(0x0001_0000),
                payload: 42,
                byte_len: ByteLen::new(16),
                flush_enable: true,
            }))
        );
    }

    #[test]
    fn send_sync_reexports_and_error_display() {
        // Send + Sync + 'static compile-time assertions + canonical re-exports.
        assert_send_sync::<MaxwellOp>();
        assert_send_sync::<MaxwellOpKind>();
        assert_send_sync::<SyncpointAction>();
        assert_send_sync::<SemaphoreAcquireOp>();
        assert_send_sync::<SemaphoreAction>();
        assert_send_sync::<I2mLayout>();
        assert_send_sync::<I2mUploadOp>();
        assert_send_sync::<DmaCopyKind>();
        assert_send_sync::<crate::maxwell::DmaInterruptType>();
        assert_send_sync::<DmaOperandLayout>();
        assert_send_sync::<DmaRemapPayload>();
        assert_send_sync::<DmaCopyOp>();
        assert_send_sync::<DmaClearOp>();
        assert_send_sync::<DmaQueryReport>();
        assert_send_sync::<EngineMethodDispatch>();
        assert_send_sync::<Puller>();
        assert_send_sync::<TicDescriptor>();
        assert_send_sync::<TscDescriptor>();
        assert_send_sync::<TextureHandle>();

        // Verify Display on every MaxwellFrontError variant.
        let errors = [
            MaxwellFrontError::Spec(MaxwellSpecError::ReservedSubmissionMode(6)),
            MaxwellFrontError::InvalidLimit("bad"),
            MaxwellFrontError::SubchannelOutOfRange(8),
            MaxwellFrontError::UnboundSubchannel {
                subchannel: 1,
                method: 0x40,
            },
            MaxwellFrontError::IllegalPullerMethod(1),
            MaxwellFrontError::UnsupportedMethod {
                class: MaxwellEngineClass::MaxwellDma,
                method: 0x1FF,
            },
            MaxwellFrontError::TruncatedCommand { remaining_words: 2 },
            MaxwellFrontError::TruncatedI2mUpload {
                written_bytes: 4,
                expected_bytes: 8,
            },
            MaxwellFrontError::InvalidAddressRange {
                context: "test",
                gpu_va: GpuVAddr::new(0x1000),
                len: ByteLen::new(4),
            },
            MaxwellFrontError::MisalignedGpfifoAddress(GpuVAddr::new(2)),
            MaxwellFrontError::OrdinalOverflow(WorkSeq::new(1)),
            MaxwellFrontError::NonMonotonicWorkSeq {
                actual: WorkSeq::new(1),
                previous: WorkSeq::new(2),
            },
            MaxwellFrontError::LimitExceeded {
                field: "f",
                actual: 3,
                limit: 2,
            },
            MaxwellFrontError::InvalidDmaConfig("cfg"),
            MaxwellFrontError::ChannelFaulted,
        ];
        for err in errors {
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn mem_op_a_c_d_are_nops_mem_op_b_flushes_and_illegal_still_rejects() {
        let ch = test_channel(1);
        let mut puller = new_test_puller(PullerLimits::default());
        let mut out = Vec::new();

        // MEM_OP_A, MEM_OP_C, MEM_OP_D succeed without emitting any ops.
        let mut nops = Vec::new();
        push_inc(&mut nops, 0, puller_method::MEM_OP_A, &[0x1111]);
        push_inc(&mut nops, 0, puller_method::MEM_OP_C, &[0x2222]);
        push_inc(&mut nops, 0, puller_method::MEM_OP_D, &[0x3333]);
        puller
            .push_words(ch, WorkSeq::new(1), &nops, &mut out)
            .expect("MEM_OP_A/C/D should succeed");
        puller.finish_submit().expect("submit complete");
        assert_eq!(out.len(), 0);

        // MEM_OP_B emits WriteCacheFlush.
        let mut flush = Vec::new();
        push_inc(&mut flush, 0, puller_method::MEM_OP_B, &[0x0000_0001]);
        puller
            .push_words(ch, WorkSeq::new(2), &flush, &mut out)
            .expect("MEM_OP_B should succeed");
        puller.finish_submit().expect("submit complete");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].kind, MaxwellOpKind::WriteCacheFlush);

        // puller_method::ILLEGAL still fails closed.
        let mut illegal = Vec::new();
        push_inc(&mut illegal, 0, puller_method::ILLEGAL, &[0]);
        let err = puller
            .push_words(ch, WorkSeq::new(3), &illegal, &mut out)
            .unwrap_err();
        assert_eq!(
            err,
            MaxwellFrontError::IllegalPullerMethod(puller_method::ILLEGAL)
        );
    }

    #[test]
    fn subdevice_mask_bit0_clear_with_bit1_set_still_masks_methods() {
        let ch = test_channel(1);
        let mut puller = new_test_puller(PullerLimits::default());
        let mut out = Vec::new();
        // SET_SUB_DEVICE_MASK (TERT_OP=1) with mask=0b10 (bit 0 clear, bit 1 set) must mask off
        // sub-device 0 even though `0b10 ^ 1 != 0`.
        let set_mask_2 = (1u32 << 16) | (0b10u32 << 4);
        let mut words = vec![set_mask_2];
        push_inc(&mut words, 0, puller_method::MEM_OP_B, &[1]);
        puller
            .push_words(ch, WorkSeq::new(1), &words, &mut out)
            .expect("masked method should be consumed cleanly");
        puller.finish_submit().expect("submit complete");
        assert_eq!(out.len(), 0);
        assert_eq!(puller.counters().methods_masked, 1);
    }

    #[test]
    fn ampere_classes_native_mode_dma_gob_swap_and_semaphore_bit24() {
        let ch = test_channel(7);
        let mut puller = new_test_puller(PullerLimits::default());
        assert!(!puller.is_native_ampere_mode());
        let mut out = Vec::new();

        // Bind NV01_TIMER first: non-Ampere class must NOT enable native_ampere_mode.
        let mut words = Vec::new();
        push_inc(&mut words, 0, puller_method::SET_OBJECT, &[0x0004]);
        puller
            .push_words(ch, WorkSeq::new(1), &words, &mut out)
            .unwrap();
        assert!(!puller.is_native_ampere_mode());
        assert_eq!(
            puller.subchannel_class(0),
            Ok(Some(MaxwellEngineClass::Nv01Timer))
        );

        // Bind Ampere 3D (0xC797), Compute (0xC7C0), DMA (0xC7B5), and Channel GPFIFO (0xC56F).
        words.clear();
        out.clear();
        push_inc(&mut words, 1, puller_method::SET_OBJECT, &[0xC797]);
        push_inc(&mut words, 2, puller_method::SET_OBJECT, &[0xC7C0]);
        push_inc(&mut words, 3, puller_method::SET_OBJECT, &[0xC7B5]);
        push_inc(&mut words, 4, puller_method::SET_OBJECT, &[0xC56F]);
        // Dispatch methods on Ampere 3D, Compute, Timer, and Channel GPFIFO.
        push_inc(&mut words, 1, 0x0141, &[0x0000_0002]);
        push_inc(&mut words, 2, 0x00B0, &[0x0000_0003]);
        push_inc(&mut words, 0, 0x0040, &[0x0000_0000]);
        // Trigger a 0xC7B5 DMA linear copy and verify turing_gob_swap == true.
        push_inc(&mut words, 3, dma_reg::OFFSET_IN_HIGH, &[0]);
        push_inc(&mut words, 3, dma_reg::OFFSET_IN_LOW, &[0x1000]);
        push_inc(&mut words, 3, dma_reg::OFFSET_OUT_HIGH, &[0]);
        push_inc(&mut words, 3, dma_reg::OFFSET_OUT_LOW, &[0x2000]);
        push_inc(&mut words, 3, dma_reg::LINE_LENGTH_IN, &[64]);
        push_inc(
            &mut words,
            3,
            dma_reg::LAUNCH_DMA,
            &[0x1 | (1 << 7) | (1 << 8)],
        );
        // Native semaphore trigger bit 24 = 1 => 4-byte release; bit 24 = 0 => 16-byte release.
        push_inc(&mut words, 1, puller_method::SEMAPHORE_ADDRESS_HIGH, &[0]);
        push_inc(
            &mut words,
            1,
            puller_method::SEMAPHORE_ADDRESS_LOW,
            &[0x3000],
        );
        push_inc(&mut words, 1, puller_method::SEMAPHORE_SEQUENCE, &[0x42]);
        push_inc(
            &mut words,
            1,
            puller_method::SEMAPHORE_TRIGGER,
            &[0x2 | (1 << 24)],
        );
        push_inc(&mut words, 1, puller_method::SEMAPHORE_TRIGGER, &[0x2]);

        puller
            .push_words(ch, WorkSeq::new(2), &words, &mut out)
            .unwrap();
        puller.finish_submit().unwrap();
        assert!(puller.is_native_ampere_mode());
        assert_eq!(
            puller.subchannel_class(1),
            Ok(Some(MaxwellEngineClass::Ampere3d))
        );
        assert_eq!(
            puller.subchannel_class(2),
            Ok(Some(MaxwellEngineClass::AmpereCompute))
        );
        assert_eq!(
            puller.subchannel_class(3),
            Ok(Some(MaxwellEngineClass::AmpereDma))
        );
        assert_eq!(
            puller.subchannel_class(4),
            Ok(Some(MaxwellEngineClass::AmpereChannelGpfifo))
        );

        let dma_copy = out
            .iter()
            .find_map(|op| match &op.kind {
                MaxwellOpKind::DmaCopy(c) => Some(c),
                _ => None,
            })
            .expect("0xC7B5 DMA copy must be emitted");
        assert!(dma_copy.turing_gob_swap);

        let releases: Vec<ByteLen> = out
            .iter()
            .filter_map(|op| match op.kind {
                MaxwellOpKind::Semaphore(SemaphoreAction::Release { byte_len, .. }) => {
                    Some(byte_len)
                }
                _ => None,
            })
            .collect();
        assert_eq!(releases, vec![ByteLen::new(4), ByteLen::new(16)]);

        puller.reset();
        assert!(!puller.is_native_ampere_mode());
    }
}
