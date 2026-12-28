//! Pure, side-effect-free coherence decision functions (`docs/architecture.md` §4.4, §7.2, §10.1).
//!
//! Every decision returns both a typed action and an explicit [`DecisionReason`]:
//! - Read-trap / emulator reads route `Producer`/`Landing` pages through wait-and-land and support
//!   `read_trap=verify` shadow comparison backed by [`VerifyStats`].
//! - CPU/HLE writes refuse turning `Producer`/`Landing` pages `Quiet` (`land-first` / `exact`).
//! - Buffer coherence refuses byte-comparison skipping whenever [`HostRole::Producer`] applies or
//!   a page is `Volatile`, and always revalidates when [`MappingEpoch`] changed.

use std::error::Error;
use std::fmt;

pub use viberden_policy::ReadTrapMode;
use viberden_policy::{VerifySkipReason, VerifyStats};
use viberden_types::{ContentEpoch, GpuFenceSeq, HostRole, MappingEpoch, VisibilityState, WorkSeq};

use crate::page_ledger::PageProtectionState;

/// Errors returned by pure coherence decision functions when required ledger metadata is absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoherenceDecisionError {
    /// A `Producer` or `Landing` page lacked required host fence or GPU [`WorkSeq`] metadata (`§7.2`).
    MissingProducerMetadata {
        /// Logical protection state requiring active producer metadata.
        state: PageProtectionState,
        /// `true` when `producer_fence_seq` was `None` on a `Producer` page.
        missing_fence_seq: bool,
        /// `true` when `producer_work_seq` was `None` on a `Producer` or `Landing` page.
        missing_work_seq: bool,
    },
}

impl fmt::Display for CoherenceDecisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MissingProducerMetadata {
                state,
                missing_fence_seq,
                missing_work_seq,
            } => write!(
                f,
                "producer page state {state:?} missing required metadata \
                 (missing_fence_seq={missing_fence_seq}, missing_work_seq={missing_work_seq})"
            ),
        }
    }
}

impl Error for CoherenceDecisionError {}

/// Explicit reason attached to every pure memory-coherence decision (`PRINCIPLES.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecisionReason {
    /// Target page carries unlanded GPU producer data (`Producer` or `Landing`).
    ActiveGpuProducer,
    /// `read_trap=verify` is enabled on a page covered by live resources.
    ReadTrapVerifyOracle,
    /// Guest RAM is already authoritative and directly readable.
    GuestAuthoritative,
    /// CPU/HLE write hit a `Producer` or `Landing` page; `exact`/`land-first` lands before writing.
    ProducerNeverQuietLandFirst,
    /// RO write-watch arming encountered a live GPU producer on the bytes being watched.
    WatchArmProducer,
    /// Armed write-watch page transitions to `Quiet` on first CPU write and logs to `CpuWriteLog`.
    WriteWatchTriggered,
    /// Page is `Volatile` (`page_rewatch=learned`): always stays unprotected and must be re-read.
    VolatilePageAlwaysReread,
    /// Page is already `Untracked` or `Quiet`; write logs without changing OS protection.
    AlreadyUnprotected,
    /// `MappingEpoch` advanced since span validation; consumer must revalidate before executing.
    MappingEpochChanged,
    /// Another GPU producer owner holds unlanded producer extents on the target range.
    ForeignGpuProducerOverlap,
    /// Device buffer copy has no initialized `ContentEpoch` yet (`device_content_epoch = None`).
    DeviceCopyUninitialized,
    /// Guest RAM `ContentEpoch` is newer than the device copy.
    GuestContentNewer,
    /// Guest RAM `ContentEpoch` advanced while device retains unlanded producer state (§7.3 Rule 4).
    GuestContentNewerPreserveLiveProducer,
    /// Device copy already holds the newest bytes.
    DeviceCopyUpToDate,
    /// Discardable `HostRole::Cache` bytes matched last upload (`bytes_equal_last_upload`).
    CacheBytesEqualLastUpload,
    /// GPU operation writes to the buffer, promoting/retaining it as a GPU producer.
    GpuWritePromotesProducer,
    /// Guest RAM `ContentEpoch` matches the device copy.
    ContentEpochUnchanged,
}

impl DecisionReason {
    /// Returns a stable `snake_case` identifier for logs and counters.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ActiveGpuProducer => "active_gpu_producer",
            Self::ReadTrapVerifyOracle => "read_trap_verify_oracle",
            Self::GuestAuthoritative => "guest_authoritative",
            Self::ProducerNeverQuietLandFirst => "producer_never_quiet_land_first",
            Self::WatchArmProducer => "watch_arm_producer",
            Self::WriteWatchTriggered => "write_watch_triggered",
            Self::VolatilePageAlwaysReread => "volatile_page_always_reread",
            Self::AlreadyUnprotected => "already_unprotected",
            Self::MappingEpochChanged => "mapping_epoch_changed",
            Self::ForeignGpuProducerOverlap => "foreign_gpu_producer_overlap",
            Self::DeviceCopyUninitialized => "device_copy_uninitialized",
            Self::GuestContentNewer => "guest_content_newer",
            Self::GuestContentNewerPreserveLiveProducer => {
                "guest_content_newer_preserve_live_producer"
            }
            Self::DeviceCopyUpToDate => "device_copy_up_to_date",
            Self::CacheBytesEqualLastUpload => "cache_bytes_equal_last_upload",
            Self::GpuWritePromotesProducer => "gpu_write_promotes_producer",
            Self::ContentEpochUnchanged => "content_epoch_unchanged",
        }
    }
}

impl fmt::Display for DecisionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pure inputs to [`decide_cpu_read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuReadDecisionInput {
    /// Current logical protection state of the page being read.
    pub protection_state: PageProtectionState,
    /// Latest host fence associated with an active GPU producer on this page, if any.
    pub producer_fence_seq: Option<GpuFenceSeq>,
    /// Latest GPU work sequence associated with an active producer on this page, if any.
    pub producer_work_seq: Option<WorkSeq>,
    /// Whether any live buffer/image currently covers this page.
    pub has_live_resources: bool,
    /// Active `read_trap` policy mode.
    pub read_trap_mode: ReadTrapMode,
}

/// Pure action emitted by [`decide_cpu_read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuReadAction {
    /// Wait for `fence_seq` and execute safe landing up to `work_seq` before reading guest RAM.
    WaitAndLandProducer {
        /// Fence sequence to wait on.
        fence_seq: GpuFenceSeq,
        /// Latest producer work sequence at decision time.
        work_seq: WorkSeq,
    },
    /// Read guest RAM and compare against live shadow resources (`read_trap=verify`).
    ReadGuestAndVerifyShadow,
    /// Read guest RAM directly.
    ReadGuestDirect,
}

/// Paired action and reason returned by [`decide_cpu_read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuReadDecision {
    /// Selected action.
    pub action: CpuReadAction,
    /// Explicit reason for the action.
    pub reason: DecisionReason,
}

/// Pure decision function for CPU traps and emulator reads (`§7.2`).
pub fn decide_cpu_read(
    input: CpuReadDecisionInput,
) -> Result<CpuReadDecision, CoherenceDecisionError> {
    match input.protection_state {
        PageProtectionState::Producer => {
            let (Some(fence_seq), Some(work_seq)) =
                (input.producer_fence_seq, input.producer_work_seq)
            else {
                return Err(CoherenceDecisionError::MissingProducerMetadata {
                    state: input.protection_state,
                    missing_fence_seq: input.producer_fence_seq.is_none(),
                    missing_work_seq: input.producer_work_seq.is_none(),
                });
            };
            Ok(CpuReadDecision {
                action: CpuReadAction::WaitAndLandProducer {
                    fence_seq,
                    work_seq,
                },
                reason: DecisionReason::ActiveGpuProducer,
            })
        }
        PageProtectionState::Landing(landing_fence) => {
            let Some(work_seq) = input.producer_work_seq else {
                return Err(CoherenceDecisionError::MissingProducerMetadata {
                    state: input.protection_state,
                    missing_fence_seq: false,
                    missing_work_seq: true,
                });
            };
            let fence_seq = input.producer_fence_seq.map_or(landing_fence, |seq| {
                GpuFenceSeq::new(landing_fence.get().max(seq.get()))
            });
            Ok(CpuReadDecision {
                action: CpuReadAction::WaitAndLandProducer {
                    fence_seq,
                    work_seq,
                },
                reason: DecisionReason::ActiveGpuProducer,
            })
        }
        PageProtectionState::Untracked
        | PageProtectionState::Armed
        | PageProtectionState::Quiet
        | PageProtectionState::Volatile => {
            if matches!(input.read_trap_mode, ReadTrapMode::Verify) && input.has_live_resources {
                Ok(CpuReadDecision {
                    action: CpuReadAction::ReadGuestAndVerifyShadow,
                    reason: DecisionReason::ReadTrapVerifyOracle,
                })
            } else {
                Ok(CpuReadDecision {
                    action: CpuReadAction::ReadGuestDirect,
                    reason: DecisionReason::GuestAuthoritative,
                })
            }
        }
    }
}

/// Result of comparing guest RAM against shadow device bytes under `read_trap=verify` (§7.2, §10.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadTrapVerifyOutcome {
    /// Guest RAM and shadow bytes matched across the entire compared slice.
    Match,
    /// Empty comparison slice skipped without claiming a byte match.
    EmptyRangeSkipped,
    /// First byte divergence discovered between guest RAM and live shadow bytes.
    Mismatch {
        /// Zero-based byte offset of the first differing byte.
        first_diff_offset: usize,
        /// Byte observed in guest RAM.
        guest_byte: u8,
        /// Byte observed in shadow live resource.
        shadow_byte: u8,
    },
    /// Guest and shadow slices differed in length.
    LengthMismatch {
        /// Length of guest RAM slice.
        guest_len: usize,
        /// Length of shadow slice.
        shadow_len: usize,
    },
}

/// Compares `guest_bytes` against `shadow_bytes` and updates [`VerifyStats`] cleanly (§10.1).
pub fn evaluate_read_trap_verify(
    guest_bytes: &[u8],
    shadow_bytes: &[u8],
    stats: &mut VerifyStats,
) -> ReadTrapVerifyOutcome {
    if guest_bytes.len() != shadow_bytes.len() {
        stats.record_mismatch();
        return ReadTrapVerifyOutcome::LengthMismatch {
            guest_len: guest_bytes.len(),
            shadow_len: shadow_bytes.len(),
        };
    }

    if guest_bytes.is_empty() {
        stats.record_not_compared(VerifySkipReason::UnsupportedCase);
        return ReadTrapVerifyOutcome::EmptyRangeSkipped;
    }

    if let Some((first_diff_offset, (&guest_byte, &shadow_byte))) = guest_bytes
        .iter()
        .zip(shadow_bytes.iter())
        .enumerate()
        .find(|&(_idx, (g, s))| g != s)
    {
        stats.record_mismatch();
        return ReadTrapVerifyOutcome::Mismatch {
            first_diff_offset,
            guest_byte,
            shadow_byte,
        };
    }

    stats.record_compared_match();
    ReadTrapVerifyOutcome::Match
}

/// Pure inputs to [`decide_cpu_write`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuWriteDecisionInput {
    /// Current protection state of the page being written.
    pub protection_state: PageProtectionState,
    /// Latest host fence associated with an active GPU producer, if any.
    pub producer_fence_seq: Option<GpuFenceSeq>,
    /// Latest GPU work sequence associated with an active producer, if any.
    pub producer_work_seq: Option<WorkSeq>,
    /// Number of active buffer write-watches on this page.
    pub watch_buffers: u32,
    /// Number of active image write-watches on this page.
    pub watch_images: u32,
}

/// Pure action emitted by [`decide_cpu_write`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuWriteAction {
    /// Wait for `fence_seq` and land producer bytes before allowing CPU write (`land-first` / `exact`).
    WaitAndLandBeforeWrite {
        /// Fence sequence to wait on.
        fence_seq: GpuFenceSeq,
        /// Latest producer work sequence at decision time.
        work_seq: WorkSeq,
    },
    /// First write to an `Armed` page: unprotect to `Quiet` and log per-domain invalidation.
    TransitionToQuietAndLog {
        /// `true` when buffer caches must be notified.
        notify_buffers: bool,
        /// `true` when image/texture caches must be notified.
        notify_images: bool,
    },
    /// Page is already unprotected (`Untracked`, `Quiet`, or `Volatile`): write directly and notify.
    WriteDirectNoProtectChange {
        /// `true` when buffer caches must be notified.
        notify_buffers: bool,
        /// `true` when image/texture caches must be notified.
        notify_images: bool,
    },
}

/// Paired action and reason returned by [`decide_cpu_write`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuWriteDecision {
    /// Selected action.
    pub action: CpuWriteAction,
    /// Explicit reason for the action.
    pub reason: DecisionReason,
}

/// Pure decision function for CPU/HLE writes onto a guest page (`§7.2`).
pub fn decide_cpu_write(
    input: CpuWriteDecisionInput,
) -> Result<CpuWriteDecision, CoherenceDecisionError> {
    let notify_buffers = input.watch_buffers > 0;
    let notify_images = input.watch_images > 0;

    match input.protection_state {
        PageProtectionState::Producer => {
            let (Some(fence_seq), Some(work_seq)) =
                (input.producer_fence_seq, input.producer_work_seq)
            else {
                return Err(CoherenceDecisionError::MissingProducerMetadata {
                    state: input.protection_state,
                    missing_fence_seq: input.producer_fence_seq.is_none(),
                    missing_work_seq: input.producer_work_seq.is_none(),
                });
            };
            Ok(CpuWriteDecision {
                action: CpuWriteAction::WaitAndLandBeforeWrite {
                    fence_seq,
                    work_seq,
                },
                reason: DecisionReason::ProducerNeverQuietLandFirst,
            })
        }
        PageProtectionState::Landing(landing_fence) => {
            let Some(work_seq) = input.producer_work_seq else {
                return Err(CoherenceDecisionError::MissingProducerMetadata {
                    state: input.protection_state,
                    missing_fence_seq: false,
                    missing_work_seq: true,
                });
            };
            let fence_seq = input.producer_fence_seq.map_or(landing_fence, |seq| {
                GpuFenceSeq::new(landing_fence.get().max(seq.get()))
            });
            Ok(CpuWriteDecision {
                action: CpuWriteAction::WaitAndLandBeforeWrite {
                    fence_seq,
                    work_seq,
                },
                reason: DecisionReason::ProducerNeverQuietLandFirst,
            })
        }
        PageProtectionState::Armed => Ok(CpuWriteDecision {
            action: CpuWriteAction::TransitionToQuietAndLog {
                notify_buffers,
                notify_images,
            },
            reason: DecisionReason::WriteWatchTriggered,
        }),
        PageProtectionState::Volatile => Ok(CpuWriteDecision {
            action: CpuWriteAction::WriteDirectNoProtectChange {
                notify_buffers,
                notify_images,
            },
            reason: DecisionReason::VolatilePageAlwaysReread,
        }),
        PageProtectionState::Untracked | PageProtectionState::Quiet => Ok(CpuWriteDecision {
            action: CpuWriteAction::WriteDirectNoProtectChange {
                notify_buffers,
                notify_images,
            },
            reason: DecisionReason::AlreadyUnprotected,
        }),
    }
}

/// Whether any foreign GPU producer overlaps a host/device coherence check range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ForeignProducerOverlap {
    /// No foreign GPU producer overlaps the evaluated range.
    None,
    /// At least one foreign GPU producer overlaps the evaluated range.
    Overlapping,
}

/// Pure inputs to [`decide_buffer_action`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferCoherenceInput {
    /// Ownership role of this buffer relative to guest RAM (`Cache` vs `Producer`).
    pub role: HostRole,
    /// `MappingEpoch` captured when the span was validated.
    pub validated_mapping_epoch: MappingEpoch,
    /// Current `MappingEpoch` of the address space.
    pub current_mapping_epoch: MappingEpoch,
    /// Current guest RAM `ContentEpoch`.
    pub guest_content_epoch: ContentEpoch,
    /// `ContentEpoch` recorded on the device buffer copy, or `None` if never uploaded yet.
    pub device_content_epoch: Option<ContentEpoch>,
    /// Current host/device copy visibility state (Fact 10).
    pub visibility: VisibilityState,
    /// Whether any GPU producer other than this buffer's owner overlaps the range (`§7.3` Rule 4).
    pub foreign_producer: ForeignProducerOverlap,
    /// Whether any covering page is in [`PageProtectionState::Volatile`].
    pub page_is_volatile: bool,
    /// Whether guest RAM bytes matched the last uploaded copy (allowed ONLY for pure `Cache`).
    pub bytes_equal_last_upload: bool,
    /// Whether the upcoming GPU operation writes to this buffer.
    pub operation_writes_buffer: bool,
}

/// Pure buffer coherence action emitted by [`decide_buffer_action`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferAction {
    /// `MappingEpoch` changed since validation: abort and revalidate the entire span & guards.
    RevalidateSpanAndRebind,
    /// Foreign GPU producer owns active bytes here: sync/land foreign producer before full upload.
    SyncForeignProducerAndUpload,
    /// Foreign GPU producer owns active bytes here: sync/land foreign producer before upload and mark producer.
    SyncForeignProducerAndMarkProducer,
    /// Upload fresh bytes from guest RAM to the device buffer.
    UploadFromGuest,
    /// Upload fresh bytes from guest RAM and mark the range as an active GPU `Producer`.
    UploadAndMarkProducer,
    /// Upload only guest-owned sub-ranges excluding active GPU producer extents (§7.3 Rule 4).
    UploadUnproducedSubrangesOnly,
    /// Upload only guest-owned sub-ranges excluding active GPU producer extents and mark producer (§7.3 Rule 4).
    UploadUnproducedSubrangesAndMarkProducer,
    /// Skip upload on a pure `HostRole::Cache` because uploaded bytes already match guest RAM.
    SkipUploadContentUnchanged,
    /// Reuse the up-to-date device buffer copy for GPU reads.
    ReuseDeviceCopy,
    /// Reuse the up-to-date device buffer copy and mark it as an active GPU `Producer`.
    ReuseAndMarkProducer,
}

/// Paired action and reason returned by [`decide_buffer_action`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferDecision {
    /// Selected action.
    pub action: BufferAction,
    /// Explicit reason for the action.
    pub reason: DecisionReason,
}

/// Pure decision function for buffer coherence (`docs/architecture.md` §4.4, §7.1, §7.2, §7.3 Rule 4).
///
/// Guarantees:
/// - Stale `MappingEpoch` always returns [`BufferAction::RevalidateSpanAndRebind`].
/// - Overlapping foreign GPU producers always return [`BufferAction::SyncForeignProducerAndUpload`]
///   or [`BufferAction::SyncForeignProducerAndMarkProducer`].
/// - Uninitialized `device_content_epoch == None` never skips or reuses stale device contents.
/// - `DeviceDirty | ReadbackInFlight(_) | HostStaged` never uploads the full range blindly over
///   unlanded GPU producer bytes (`UploadUnproducedSubranges*`).
/// - `Volatile` pages always upload from guest RAM (preserving live producer bytes when dirty).
/// - [`HostRole::Producer`] never uses `bytes_equal_last_upload` skipping (§7.2).
#[must_use]
pub const fn decide_buffer_action(input: BufferCoherenceInput) -> BufferDecision {
    if input.validated_mapping_epoch.get() != input.current_mapping_epoch.get() {
        return BufferDecision {
            action: BufferAction::RevalidateSpanAndRebind,
            reason: DecisionReason::MappingEpochChanged,
        };
    }

    if matches!(input.foreign_producer, ForeignProducerOverlap::Overlapping) {
        return if input.operation_writes_buffer {
            BufferDecision {
                action: BufferAction::SyncForeignProducerAndMarkProducer,
                reason: DecisionReason::ForeignGpuProducerOverlap,
            }
        } else {
            BufferDecision {
                action: BufferAction::SyncForeignProducerAndUpload,
                reason: DecisionReason::ForeignGpuProducerOverlap,
            }
        };
    }

    let Some(device_epoch) = input.device_content_epoch else {
        return decide_uninitialized_buffer(
            input.visibility,
            input.page_is_volatile,
            input.operation_writes_buffer,
        );
    };

    decide_initialized_buffer(input, device_epoch)
}

const fn decide_uninitialized_buffer(
    visibility: VisibilityState,
    page_is_volatile: bool,
    operation_writes_buffer: bool,
) -> BufferDecision {
    let reason = if page_is_volatile {
        DecisionReason::VolatilePageAlwaysReread
    } else {
        DecisionReason::DeviceCopyUninitialized
    };
    let action = match (visibility, operation_writes_buffer) {
        (
            VisibilityState::DeviceDirty
            | VisibilityState::ReadbackInFlight(_)
            | VisibilityState::HostStaged,
            true,
        ) => BufferAction::UploadUnproducedSubrangesAndMarkProducer,
        (
            VisibilityState::DeviceDirty
            | VisibilityState::ReadbackInFlight(_)
            | VisibilityState::HostStaged,
            false,
        ) => BufferAction::UploadUnproducedSubrangesOnly,
        (VisibilityState::GuestAuthoritative, true) => BufferAction::UploadAndMarkProducer,
        (VisibilityState::GuestAuthoritative, false) => BufferAction::UploadFromGuest,
    };
    BufferDecision { action, reason }
}

const fn decide_initialized_buffer(
    input: BufferCoherenceInput,
    device_epoch: ContentEpoch,
) -> BufferDecision {
    match input.visibility {
        VisibilityState::DeviceDirty
        | VisibilityState::ReadbackInFlight(_)
        | VisibilityState::HostStaged => {
            let reason = if input.page_is_volatile {
                Some(DecisionReason::VolatilePageAlwaysReread)
            } else if input.guest_content_epoch.get() > device_epoch.get() {
                Some(DecisionReason::GuestContentNewerPreserveLiveProducer)
            } else {
                None
            };
            if let Some(reason) = reason {
                let action = if input.operation_writes_buffer {
                    BufferAction::UploadUnproducedSubrangesAndMarkProducer
                } else {
                    BufferAction::UploadUnproducedSubrangesOnly
                };
                BufferDecision { action, reason }
            } else if input.operation_writes_buffer {
                BufferDecision {
                    action: BufferAction::ReuseAndMarkProducer,
                    reason: DecisionReason::GpuWritePromotesProducer,
                }
            } else {
                BufferDecision {
                    action: BufferAction::ReuseDeviceCopy,
                    reason: DecisionReason::DeviceCopyUpToDate,
                }
            }
        }
        VisibilityState::GuestAuthoritative => {
            if input.page_is_volatile {
                return if input.operation_writes_buffer {
                    BufferDecision {
                        action: BufferAction::UploadAndMarkProducer,
                        reason: DecisionReason::VolatilePageAlwaysReread,
                    }
                } else {
                    BufferDecision {
                        action: BufferAction::UploadFromGuest,
                        reason: DecisionReason::VolatilePageAlwaysReread,
                    }
                };
            }
            if input.guest_content_epoch.get() > device_epoch.get() {
                if matches!(input.role, HostRole::Cache)
                    && input.bytes_equal_last_upload
                    && !input.operation_writes_buffer
                {
                    BufferDecision {
                        action: BufferAction::SkipUploadContentUnchanged,
                        reason: DecisionReason::CacheBytesEqualLastUpload,
                    }
                } else if input.operation_writes_buffer {
                    BufferDecision {
                        action: BufferAction::UploadAndMarkProducer,
                        reason: DecisionReason::GuestContentNewer,
                    }
                } else {
                    BufferDecision {
                        action: BufferAction::UploadFromGuest,
                        reason: DecisionReason::GuestContentNewer,
                    }
                }
            } else if input.operation_writes_buffer {
                BufferDecision {
                    action: BufferAction::ReuseAndMarkProducer,
                    reason: DecisionReason::GpuWritePromotesProducer,
                }
            } else {
                BufferDecision {
                    action: BufferAction::ReuseDeviceCopy,
                    reason: DecisionReason::ContentEpochUnchanged,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use viberden_policy::{PolicySet, VerifySkipReason, VerifyStats};
    use viberden_types::{
        ByteLen, ContentEpoch, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr, HostPageSize, HostRole,
        MappingEpoch, VisibilityState, WorkSeq,
    };

    use super::{
        BufferAction, BufferCoherenceInput, BufferDecision, CoherenceDecisionError, CpuReadAction,
        CpuReadDecision, CpuReadDecisionInput, CpuWriteAction, CpuWriteDecision,
        CpuWriteDecisionInput, DecisionReason, ForeignProducerOverlap, ReadTrapMode,
        ReadTrapVerifyOutcome, decide_buffer_action, decide_cpu_read, decide_cpu_write,
        evaluate_read_trap_verify,
    };
    use crate::page_ledger::{
        EmulatorWriteKind, PageLedger, PageProtectionState, PageRewatchConfig,
    };

    #[test]
    fn read_trap_mode_reads_policy_registry() {
        let owner_res = PolicySet::resolve(&[], None);
        assert_eq!(
            ReadTrapMode::from_policy(&owner_res.effective),
            ReadTrapMode::Owner
        );

        let verify_res = PolicySet::resolve(&[], Some("read_trap=verify"));
        assert_eq!(
            ReadTrapMode::from_policy(&verify_res.effective),
            ReadTrapMode::Verify
        );
    }

    #[test]
    fn decide_cpu_read_and_verify_oracle_cover_every_branch() {
        assert_eq!(
            decide_cpu_read(CpuReadDecisionInput {
                protection_state: PageProtectionState::Producer,
                producer_fence_seq: Some(GpuFenceSeq::new(9)),
                producer_work_seq: Some(WorkSeq::new(42)),
                has_live_resources: true,
                read_trap_mode: ReadTrapMode::Verify,
            }),
            Ok(CpuReadDecision {
                action: CpuReadAction::WaitAndLandProducer {
                    fence_seq: GpuFenceSeq::new(9),
                    work_seq: WorkSeq::new(42),
                },
                reason: DecisionReason::ActiveGpuProducer,
            })
        );

        assert_eq!(
            decide_cpu_read(CpuReadDecisionInput {
                protection_state: PageProtectionState::Landing(GpuFenceSeq::new(7)),
                producer_fence_seq: None,
                producer_work_seq: Some(WorkSeq::new(43)),
                has_live_resources: false,
                read_trap_mode: ReadTrapMode::Owner,
            }),
            Ok(CpuReadDecision {
                action: CpuReadAction::WaitAndLandProducer {
                    fence_seq: GpuFenceSeq::new(7),
                    work_seq: WorkSeq::new(43),
                },
                reason: DecisionReason::ActiveGpuProducer,
            })
        );

        assert_eq!(
            decide_cpu_read(CpuReadDecisionInput {
                protection_state: PageProtectionState::Armed,
                producer_fence_seq: None,
                producer_work_seq: None,
                has_live_resources: true,
                read_trap_mode: ReadTrapMode::Verify,
            }),
            Ok(CpuReadDecision {
                action: CpuReadAction::ReadGuestAndVerifyShadow,
                reason: DecisionReason::ReadTrapVerifyOracle,
            })
        );

        assert_eq!(
            decide_cpu_read(CpuReadDecisionInput {
                protection_state: PageProtectionState::Armed,
                producer_fence_seq: None,
                producer_work_seq: None,
                has_live_resources: false,
                read_trap_mode: ReadTrapMode::Verify,
            }),
            Ok(CpuReadDecision {
                action: CpuReadAction::ReadGuestDirect,
                reason: DecisionReason::GuestAuthoritative,
            })
        );

        let mut clean_stats = VerifyStats::new();
        assert_eq!(
            evaluate_read_trap_verify(&[1, 2, 3], &[1, 2, 3], &mut clean_stats),
            ReadTrapVerifyOutcome::Match
        );
        assert_eq!(clean_stats.compared(), 1);
        assert_eq!(clean_stats.mismatches(), 0);
        assert!(clean_stats.is_clean());

        assert_eq!(
            evaluate_read_trap_verify(&[1, 9, 3], &[1, 2, 3], &mut clean_stats),
            ReadTrapVerifyOutcome::Mismatch {
                first_diff_offset: 1,
                guest_byte: 9,
                shadow_byte: 2,
            }
        );
        assert!(!clean_stats.is_clean());
        assert_eq!(clean_stats.compared(), 2);
        assert_eq!(clean_stats.mismatches(), 1);

        assert_eq!(
            evaluate_read_trap_verify(&[1, 2], &[1, 2, 3], &mut clean_stats),
            ReadTrapVerifyOutcome::LengthMismatch {
                guest_len: 2,
                shadow_len: 3,
            }
        );
        assert_eq!(clean_stats.mismatches(), 2);
    }

    #[test]
    fn decide_cpu_write_enforces_land_first_and_domain_flags() {
        assert_eq!(
            decide_cpu_write(CpuWriteDecisionInput {
                protection_state: PageProtectionState::Producer,
                producer_fence_seq: Some(GpuFenceSeq::new(4)),
                producer_work_seq: Some(WorkSeq::new(11)),
                watch_buffers: 1,
                watch_images: 1,
            }),
            Ok(CpuWriteDecision {
                action: CpuWriteAction::WaitAndLandBeforeWrite {
                    fence_seq: GpuFenceSeq::new(4),
                    work_seq: WorkSeq::new(11),
                },
                reason: DecisionReason::ProducerNeverQuietLandFirst,
            })
        );

        assert_eq!(
            decide_cpu_write(CpuWriteDecisionInput {
                protection_state: PageProtectionState::Landing(GpuFenceSeq::new(8)),
                producer_fence_seq: None,
                producer_work_seq: Some(WorkSeq::new(12)),
                watch_buffers: 0,
                watch_images: 0,
            }),
            Ok(CpuWriteDecision {
                action: CpuWriteAction::WaitAndLandBeforeWrite {
                    fence_seq: GpuFenceSeq::new(8),
                    work_seq: WorkSeq::new(12),
                },
                reason: DecisionReason::ProducerNeverQuietLandFirst,
            })
        );

        assert_eq!(
            decide_cpu_write(CpuWriteDecisionInput {
                protection_state: PageProtectionState::Armed,
                producer_fence_seq: None,
                producer_work_seq: None,
                watch_buffers: 2,
                watch_images: 0,
            }),
            Ok(CpuWriteDecision {
                action: CpuWriteAction::TransitionToQuietAndLog {
                    notify_buffers: true,
                    notify_images: false,
                },
                reason: DecisionReason::WriteWatchTriggered,
            })
        );

        assert_eq!(
            decide_cpu_write(CpuWriteDecisionInput {
                protection_state: PageProtectionState::Volatile,
                producer_fence_seq: None,
                producer_work_seq: None,
                watch_buffers: 0,
                watch_images: 1,
            }),
            Ok(CpuWriteDecision {
                action: CpuWriteAction::WriteDirectNoProtectChange {
                    notify_buffers: false,
                    notify_images: true,
                },
                reason: DecisionReason::VolatilePageAlwaysReread,
            })
        );

        assert_eq!(
            decide_cpu_write(CpuWriteDecisionInput {
                protection_state: PageProtectionState::Quiet,
                producer_fence_seq: None,
                producer_work_seq: None,
                watch_buffers: 0,
                watch_images: 0,
            }),
            Ok(CpuWriteDecision {
                action: CpuWriteAction::WriteDirectNoProtectChange {
                    notify_buffers: false,
                    notify_images: false,
                },
                reason: DecisionReason::AlreadyUnprotected,
            })
        );
    }

    #[test]
    fn decide_buffer_action_enforces_epoch_volatile_and_producer_guards() {
        let base = BufferCoherenceInput {
            role: HostRole::Cache,
            validated_mapping_epoch: MappingEpoch::new(3),
            current_mapping_epoch: MappingEpoch::new(3),
            guest_content_epoch: ContentEpoch::new(5),
            device_content_epoch: Some(ContentEpoch::new(5)),
            visibility: VisibilityState::GuestAuthoritative,
            foreign_producer: ForeignProducerOverlap::None,
            page_is_volatile: false,
            bytes_equal_last_upload: false,
            operation_writes_buffer: false,
        };

        // 1. Stale mapping epoch always revalidates first (even if volatile or equal).
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                current_mapping_epoch: MappingEpoch::new(4),
                page_is_volatile: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::RevalidateSpanAndRebind,
                reason: DecisionReason::MappingEpochChanged,
            }
        );

        // 2. Volatile always uploads regardless of matching epochs or bytes_equal_last_upload.
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                page_is_volatile: true,
                bytes_equal_last_upload: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadFromGuest,
                reason: DecisionReason::VolatilePageAlwaysReread,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                page_is_volatile: true,
                operation_writes_buffer: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadAndMarkProducer,
                reason: DecisionReason::VolatilePageAlwaysReread,
            }
        );

        // 3. Producer NEVER skips upload via bytes_equal_last_upload (§7.2).
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                role: HostRole::Producer,
                guest_content_epoch: ContentEpoch::new(6),
                bytes_equal_last_upload: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadFromGuest,
                reason: DecisionReason::GuestContentNewer,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                role: HostRole::Producer,
                guest_content_epoch: ContentEpoch::new(6),
                bytes_equal_last_upload: true,
                operation_writes_buffer: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadAndMarkProducer,
                reason: DecisionReason::GuestContentNewer,
            }
        );
    }

    #[test]
    fn decide_buffer_action_handles_cache_skip_and_device_reuse_paths() {
        let base = BufferCoherenceInput {
            role: HostRole::Cache,
            validated_mapping_epoch: MappingEpoch::new(3),
            current_mapping_epoch: MappingEpoch::new(3),
            guest_content_epoch: ContentEpoch::new(5),
            device_content_epoch: Some(ContentEpoch::new(5)),
            visibility: VisibilityState::GuestAuthoritative,
            foreign_producer: ForeignProducerOverlap::None,
            page_is_volatile: false,
            bytes_equal_last_upload: false,
            operation_writes_buffer: false,
        };

        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                role: HostRole::Cache,
                guest_content_epoch: ContentEpoch::new(6),
                bytes_equal_last_upload: true,
                operation_writes_buffer: false,
                ..base
            }),
            BufferDecision {
                action: BufferAction::SkipUploadContentUnchanged,
                reason: DecisionReason::CacheBytesEqualLastUpload,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                visibility: VisibilityState::DeviceDirty,
                ..base
            }),
            BufferDecision {
                action: BufferAction::ReuseDeviceCopy,
                reason: DecisionReason::DeviceCopyUpToDate,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                visibility: VisibilityState::ReadbackInFlight(GpuFenceSeq::new(2)),
                operation_writes_buffer: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::ReuseAndMarkProducer,
                reason: DecisionReason::GpuWritePromotesProducer,
            }
        );
        assert_eq!(
            decide_buffer_action(base),
            BufferDecision {
                action: BufferAction::ReuseDeviceCopy,
                reason: DecisionReason::ContentEpochUnchanged,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                operation_writes_buffer: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::ReuseAndMarkProducer,
                reason: DecisionReason::GpuWritePromotesProducer,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                visibility: VisibilityState::DeviceDirty,
                guest_content_epoch: ContentEpoch::new(6),
                bytes_equal_last_upload: true,
                operation_writes_buffer: false,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadUnproducedSubrangesOnly,
                reason: DecisionReason::GuestContentNewerPreserveLiveProducer,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                visibility: VisibilityState::HostStaged,
                guest_content_epoch: ContentEpoch::new(6),
                bytes_equal_last_upload: true,
                operation_writes_buffer: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadUnproducedSubrangesAndMarkProducer,
                reason: DecisionReason::GuestContentNewerPreserveLiveProducer,
            }
        );
    }

    #[test]
    fn decide_buffer_action_preserves_producer_subranges_on_dirty_volatile() {
        let base = BufferCoherenceInput {
            role: HostRole::Producer,
            validated_mapping_epoch: MappingEpoch::new(3),
            current_mapping_epoch: MappingEpoch::new(3),
            guest_content_epoch: ContentEpoch::new(5),
            device_content_epoch: Some(ContentEpoch::new(5)),
            visibility: VisibilityState::ReadbackInFlight(GpuFenceSeq::new(4)),
            foreign_producer: ForeignProducerOverlap::None,
            page_is_volatile: true,
            bytes_equal_last_upload: false,
            operation_writes_buffer: false,
        };
        assert_eq!(
            decide_buffer_action(base),
            BufferDecision {
                action: BufferAction::UploadUnproducedSubrangesOnly,
                reason: DecisionReason::VolatilePageAlwaysReread,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                visibility: VisibilityState::DeviceDirty,
                operation_writes_buffer: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadUnproducedSubrangesAndMarkProducer,
                reason: DecisionReason::VolatilePageAlwaysReread,
            }
        );
    }

    #[test]
    fn decision_reason_display_tokens_are_stable_and_non_empty() {
        let cases = [
            (DecisionReason::ActiveGpuProducer, "active_gpu_producer"),
            (
                DecisionReason::ReadTrapVerifyOracle,
                "read_trap_verify_oracle",
            ),
            (DecisionReason::GuestAuthoritative, "guest_authoritative"),
            (
                DecisionReason::ProducerNeverQuietLandFirst,
                "producer_never_quiet_land_first",
            ),
            (DecisionReason::WriteWatchTriggered, "write_watch_triggered"),
            (
                DecisionReason::VolatilePageAlwaysReread,
                "volatile_page_always_reread",
            ),
            (DecisionReason::AlreadyUnprotected, "already_unprotected"),
            (DecisionReason::MappingEpochChanged, "mapping_epoch_changed"),
            (
                DecisionReason::ForeignGpuProducerOverlap,
                "foreign_gpu_producer_overlap",
            ),
            (
                DecisionReason::DeviceCopyUninitialized,
                "device_copy_uninitialized",
            ),
            (DecisionReason::GuestContentNewer, "guest_content_newer"),
            (
                DecisionReason::GuestContentNewerPreserveLiveProducer,
                "guest_content_newer_preserve_live_producer",
            ),
            (DecisionReason::DeviceCopyUpToDate, "device_copy_up_to_date"),
            (
                DecisionReason::CacheBytesEqualLastUpload,
                "cache_bytes_equal_last_upload",
            ),
            (
                DecisionReason::GpuWritePromotesProducer,
                "gpu_write_promotes_producer",
            ),
            (
                DecisionReason::ContentEpochUnchanged,
                "content_epoch_unchanged",
            ),
        ];
        for (reason, expected) in cases {
            assert_eq!(reason.as_str(), expected);
            assert_eq!(reason.to_string(), expected);
        }
    }

    #[test]
    fn decide_cpu_read_and_write_reject_missing_producer_metadata() {
        for (fence, work, miss_f, miss_w) in [
            (None, Some(WorkSeq::new(5)), true, false),
            (Some(GpuFenceSeq::new(3)), None, false, true),
            (None, None, true, true),
        ] {
            let err_r = decide_cpu_read(CpuReadDecisionInput {
                protection_state: PageProtectionState::Producer,
                producer_fence_seq: fence,
                producer_work_seq: work,
                has_live_resources: true,
                read_trap_mode: ReadTrapMode::Owner,
            })
            .unwrap_err();
            assert_eq!(
                err_r,
                CoherenceDecisionError::MissingProducerMetadata {
                    state: PageProtectionState::Producer,
                    missing_fence_seq: miss_f,
                    missing_work_seq: miss_w,
                }
            );
            assert_ne!(err_r.to_string(), "");
            assert!(err_r.source().is_none());

            let err_w = decide_cpu_write(CpuWriteDecisionInput {
                protection_state: PageProtectionState::Producer,
                producer_fence_seq: fence,
                producer_work_seq: work,
                watch_buffers: 0,
                watch_images: 0,
            })
            .unwrap_err();
            assert_eq!(err_w, err_r);
        }

        let landing_err = decide_cpu_read(CpuReadDecisionInput {
            protection_state: PageProtectionState::Landing(GpuFenceSeq::new(9)),
            producer_fence_seq: None,
            producer_work_seq: None,
            has_live_resources: false,
            read_trap_mode: ReadTrapMode::Owner,
        })
        .unwrap_err();
        assert_eq!(
            landing_err,
            CoherenceDecisionError::MissingProducerMetadata {
                state: PageProtectionState::Landing(GpuFenceSeq::new(9)),
                missing_fence_seq: false,
                missing_work_seq: true,
            }
        );
    }

    #[test]
    fn rule4_buffer_decision_pairs_with_ledger_unproduced_upload_ranges() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = crate::page_ledger::ProducerOwner::Buffer(
            viberden_types::BufferHandle::from_raw_parts(1, 1).unwrap(),
        );
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x200),
                ByteLen::new(0x400),
                WorkSeq::new(10),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let decision = decide_buffer_action(BufferCoherenceInput {
            role: HostRole::Producer,
            validated_mapping_epoch: MappingEpoch::new(1),
            current_mapping_epoch: MappingEpoch::new(1),
            guest_content_epoch: ContentEpoch::new(4),
            device_content_epoch: Some(ContentEpoch::new(3)),
            visibility: ledger
                .page_snapshot(viberden_types::PageIndex::ZERO)
                .unwrap()
                .visibility,
            foreign_producer: ForeignProducerOverlap::None,
            page_is_volatile: false,
            bytes_equal_last_upload: false,
            operation_writes_buffer: false,
        });
        assert_eq!(
            decision,
            BufferDecision {
                action: BufferAction::UploadUnproducedSubrangesOnly,
                reason: DecisionReason::GuestContentNewerPreserveLiveProducer,
            }
        );

        let ranges = ledger
            .plan_unproduced_upload_ranges(owner, GuestPAddr::ZERO, ByteLen::new(GUEST_PAGE_SIZE))
            .unwrap();
        assert_eq!(
            ranges,
            vec![
                (GuestPAddr::ZERO, ByteLen::new(0x200)),
                (
                    GuestPAddr::new(0x600),
                    ByteLen::new(GUEST_PAGE_SIZE.saturating_sub(0x600))
                ),
            ]
        );
    }

    #[test]
    fn multipage_buffer_coherence_detects_write_on_previously_untouched_page() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let span_addr = GuestPAddr::ZERO;
        let span_len = ByteLen::new(2 * GUEST_PAGE_SIZE);

        for _ in 0..5 {
            let _ = ledger
                .record_guest_ram_write(
                    GuestPAddr::ZERO,
                    ByteLen::new(64),
                    EmulatorWriteKind::CpuTrapWrite,
                    None,
                )
                .unwrap();
        }
        let device_epoch = ledger
            .max_content_epoch_in_range(span_addr, span_len)
            .unwrap();
        assert_eq!(device_epoch, ContentEpoch::new(5));

        // Write on unrelated page 2 advances global epoch to 6 without invalidating [page 0..2).
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::new(2 * GUEST_PAGE_SIZE),
                ByteLen::new(64),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        let guest_epoch_unchanged = ledger
            .max_content_epoch_in_range(span_addr, span_len)
            .unwrap();
        assert_eq!(guest_epoch_unchanged, ContentEpoch::new(5));

        let base_input = BufferCoherenceInput {
            role: HostRole::Cache,
            validated_mapping_epoch: MappingEpoch::new(1),
            current_mapping_epoch: MappingEpoch::new(1),
            guest_content_epoch: guest_epoch_unchanged,
            device_content_epoch: Some(device_epoch),
            visibility: VisibilityState::GuestAuthoritative,
            foreign_producer: ForeignProducerOverlap::None,
            page_is_volatile: false,
            bytes_equal_last_upload: false,
            operation_writes_buffer: false,
        };
        assert_eq!(
            decide_buffer_action(base_input),
            BufferDecision {
                action: BufferAction::ReuseDeviceCopy,
                reason: DecisionReason::ContentEpochUnchanged,
            }
        );

        // Write on previously untouched page 1 must raise span max to 7 > 5 -> re-upload.
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::new(GUEST_PAGE_SIZE + 0x100),
                ByteLen::new(64),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        let guest_epoch_updated = ledger
            .max_content_epoch_in_range(span_addr, span_len)
            .unwrap();
        assert_eq!(guest_epoch_updated, ContentEpoch::new(7));
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                guest_content_epoch: guest_epoch_updated,
                ..base_input
            }),
            BufferDecision {
                action: BufferAction::UploadFromGuest,
                reason: DecisionReason::GuestContentNewer,
            }
        );
    }

    #[test]
    fn evaluate_read_trap_verify_skips_empty_and_landing_uses_max_fence() {
        let mut stats = VerifyStats::new();
        assert_eq!(
            evaluate_read_trap_verify(&[], &[], &mut stats),
            ReadTrapVerifyOutcome::EmptyRangeSkipped
        );
        assert_eq!(stats.compared(), 0);
        assert_eq!(stats.total_not_compared(), 1);
        assert_eq!(stats.not_compared(VerifySkipReason::UnsupportedCase), 1);

        assert_eq!(
            decide_cpu_read(CpuReadDecisionInput {
                protection_state: PageProtectionState::Landing(GpuFenceSeq::new(10)),
                producer_fence_seq: Some(GpuFenceSeq::new(5)),
                producer_work_seq: Some(WorkSeq::new(20)),
                has_live_resources: true,
                read_trap_mode: ReadTrapMode::Owner,
            }),
            Ok(CpuReadDecision {
                action: CpuReadAction::WaitAndLandProducer {
                    fence_seq: GpuFenceSeq::new(10),
                    work_seq: WorkSeq::new(20),
                },
                reason: DecisionReason::ActiveGpuProducer,
            })
        );
        assert_eq!(
            decide_cpu_read(CpuReadDecisionInput {
                protection_state: PageProtectionState::Landing(GpuFenceSeq::new(5)),
                producer_fence_seq: Some(GpuFenceSeq::new(10)),
                producer_work_seq: Some(WorkSeq::new(21)),
                has_live_resources: true,
                read_trap_mode: ReadTrapMode::Owner,
            }),
            Ok(CpuReadDecision {
                action: CpuReadAction::WaitAndLandProducer {
                    fence_seq: GpuFenceSeq::new(10),
                    work_seq: WorkSeq::new(21),
                },
                reason: DecisionReason::ActiveGpuProducer,
            })
        );

        assert_eq!(
            decide_cpu_write(CpuWriteDecisionInput {
                protection_state: PageProtectionState::Landing(GpuFenceSeq::new(10)),
                producer_fence_seq: Some(GpuFenceSeq::new(5)),
                producer_work_seq: Some(WorkSeq::new(22)),
                watch_buffers: 0,
                watch_images: 0,
            }),
            Ok(CpuWriteDecision {
                action: CpuWriteAction::WaitAndLandBeforeWrite {
                    fence_seq: GpuFenceSeq::new(10),
                    work_seq: WorkSeq::new(22),
                },
                reason: DecisionReason::ProducerNeverQuietLandFirst,
            })
        );
        assert_eq!(
            decide_cpu_write(CpuWriteDecisionInput {
                protection_state: PageProtectionState::Landing(GpuFenceSeq::new(5)),
                producer_fence_seq: Some(GpuFenceSeq::new(10)),
                producer_work_seq: Some(WorkSeq::new(23)),
                watch_buffers: 0,
                watch_images: 0,
            }),
            Ok(CpuWriteDecision {
                action: CpuWriteAction::WaitAndLandBeforeWrite {
                    fence_seq: GpuFenceSeq::new(10),
                    work_seq: WorkSeq::new(23),
                },
                reason: DecisionReason::ProducerNeverQuietLandFirst,
            })
        );
    }

    #[test]
    fn decide_buffer_action_prioritizes_foreign_producer_overlap() {
        let base = BufferCoherenceInput {
            role: HostRole::Cache,
            validated_mapping_epoch: MappingEpoch::new(2),
            current_mapping_epoch: MappingEpoch::new(2),
            guest_content_epoch: ContentEpoch::ZERO,
            device_content_epoch: Some(ContentEpoch::ZERO),
            visibility: VisibilityState::DeviceDirty,
            foreign_producer: ForeignProducerOverlap::Overlapping,
            page_is_volatile: true,
            bytes_equal_last_upload: true,
            operation_writes_buffer: false,
        };

        // Stale mapping epoch still takes precedence over foreign producer overlap.
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                current_mapping_epoch: MappingEpoch::new(3),
                ..base
            }),
            BufferDecision {
                action: BufferAction::RevalidateSpanAndRebind,
                reason: DecisionReason::MappingEpochChanged,
            }
        );

        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                device_content_epoch: None,
                ..base
            }),
            BufferDecision {
                action: BufferAction::SyncForeignProducerAndUpload,
                reason: DecisionReason::ForeignGpuProducerOverlap,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                role: HostRole::Producer,
                visibility: VisibilityState::GuestAuthoritative,
                operation_writes_buffer: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::SyncForeignProducerAndMarkProducer,
                reason: DecisionReason::ForeignGpuProducerOverlap,
            }
        );
    }

    #[test]
    fn decide_buffer_action_uploads_when_device_copy_uninitialized() {
        let base = BufferCoherenceInput {
            role: HostRole::Cache,
            validated_mapping_epoch: MappingEpoch::new(1),
            current_mapping_epoch: MappingEpoch::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            device_content_epoch: None,
            visibility: VisibilityState::GuestAuthoritative,
            foreign_producer: ForeignProducerOverlap::None,
            page_is_volatile: false,
            bytes_equal_last_upload: true,
            operation_writes_buffer: false,
        };

        assert_eq!(
            decide_buffer_action(base),
            BufferDecision {
                action: BufferAction::UploadFromGuest,
                reason: DecisionReason::DeviceCopyUninitialized,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                operation_writes_buffer: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadAndMarkProducer,
                reason: DecisionReason::DeviceCopyUninitialized,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                page_is_volatile: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadFromGuest,
                reason: DecisionReason::VolatilePageAlwaysReread,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                visibility: VisibilityState::DeviceDirty,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadUnproducedSubrangesOnly,
                reason: DecisionReason::DeviceCopyUninitialized,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                visibility: VisibilityState::ReadbackInFlight(GpuFenceSeq::new(3)),
                operation_writes_buffer: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadUnproducedSubrangesAndMarkProducer,
                reason: DecisionReason::DeviceCopyUninitialized,
            }
        );
        assert_eq!(
            decide_buffer_action(BufferCoherenceInput {
                visibility: VisibilityState::HostStaged,
                page_is_volatile: true,
                ..base
            }),
            BufferDecision {
                action: BufferAction::UploadUnproducedSubrangesOnly,
                reason: DecisionReason::VolatilePageAlwaysReread,
            }
        );
    }
}
