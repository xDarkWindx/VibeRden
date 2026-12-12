//! Bounded service / SVC gap telemetry and causal ranking (`docs/architecture.md` §14.1).
//!
//! Pure Layer 1 (`#![forbid(unsafe_code)]`) deduplicated report capped at [`MAX_GAP_ENTRIES`]
//! entries, enriched via `viberden_hw_spec::hos_catalog` and rate-limited by [`LogBudget`].

use std::collections::BTreeMap;

use viberden_hw_spec::hos_catalog;

/// Maximum distinct gap entries retained by [`ServiceGapReport`] before counting overflows.
pub const MAX_GAP_ENTRIES: usize = 256;

/// Maximum raw IPC payload bytes sampled in [`IpcWireSummary`].
pub const PAYLOAD_SAMPLE_CAPACITY: usize = 32;

/// Classification of an unimplemented or stubbed HOS interaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ServiceGapKind {
    /// Guest requested a service via `sm::GetService` that is not registered.
    MissingService,
    /// Guest invoked a command on a registered interface that is not implemented.
    UnimplementedCommand,
    /// Guest invoked a command that returned a declared `StubOk` response.
    StubOkCommand,
    /// Guest executed an unimplemented or unknown SVC immediate.
    UnknownSvc,
    /// Guest issued an unknown `nvdrv` IOCTL code.
    UnknownNvdrvIoctl,
}

/// Deduplication key for a single entry in [`ServiceGapReport`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ServiceGapKey {
    /// Target HOS service name (e.g. `"fsp-srv"`, `"sm:"`, or `"svc"`).
    pub service_name: String,
    /// Command ID, SVC immediate, or IOCTL number (`0` for [`ServiceGapKind::MissingService`]).
    pub cmd_id: u32,
    /// Gap classification.
    pub gap_kind: ServiceGapKind,
}

/// Compact wire-level snapshot captured for an unimplemented IPC command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpcWireSummary {
    /// `true` for TIPC frames, `false` for CMIF frames.
    pub is_tipc: bool,
    /// Length in bytes of the raw input payload (clamped to `u16::MAX`).
    pub raw_bytes_len: u16,
    /// Count of `X` input buffer descriptors.
    pub buf_x_count: u8,
    /// Count of `A` input buffer descriptors.
    pub buf_a_count: u8,
    /// Count of `B` output buffer descriptors.
    pub buf_b_count: u8,
    /// Count of `W` exchange buffer descriptors.
    pub buf_w_count: u8,
    /// Count of `C` output buffer descriptors.
    pub buf_c_count: u8,
    /// Count of copy handles in the request.
    pub copy_handle_count: u8,
    /// Count of move handles in the request.
    pub move_handle_count: u8,
    /// First `payload_sample_len` bytes of the raw input payload.
    pub payload_sample: [u8; PAYLOAD_SAMPLE_CAPACITY],
    /// Valid byte count inside `payload_sample` (`0..=32`).
    pub payload_sample_len: u8,
}

impl IpcWireSummary {
    /// Captures a bounded summary from raw IPC request metadata without heap allocation.
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "wire summary captures all 8 HIPC/CMIF/TIPC descriptor dimensions explicitly"
    )]
    pub fn capture(
        is_tipc: bool,
        raw_in: &[u8],
        pointer_x: usize,
        send_a: usize,
        receive_b: usize,
        exchange_w: usize,
        receive_c: usize,
        copy_handles: usize,
        move_handles: usize,
    ) -> Self {
        let mut payload_sample = [0u8; PAYLOAD_SAMPLE_CAPACITY];
        let sample_len = raw_in.len().min(PAYLOAD_SAMPLE_CAPACITY);
        if let (Some(dst), Some(src)) = (
            payload_sample.get_mut(..sample_len),
            raw_in.get(..sample_len),
        ) {
            dst.copy_from_slice(src);
        }
        Self {
            is_tipc,
            raw_bytes_len: u16::try_from(raw_in.len()).unwrap_or(u16::MAX),
            buf_x_count: u8::try_from(pointer_x).unwrap_or(u8::MAX),
            buf_a_count: u8::try_from(send_a).unwrap_or(u8::MAX),
            buf_b_count: u8::try_from(receive_b).unwrap_or(u8::MAX),
            buf_w_count: u8::try_from(exchange_w).unwrap_or(u8::MAX),
            buf_c_count: u8::try_from(receive_c).unwrap_or(u8::MAX),
            copy_handle_count: u8::try_from(copy_handles).unwrap_or(u8::MAX),
            move_handle_count: u8::try_from(move_handles).unwrap_or(u8::MAX),
            payload_sample,
            payload_sample_len: u8::try_from(sample_len).unwrap_or(0),
        }
    }
}

/// Deduplicated gap record stored inside [`ServiceGapReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceGapEntry {
    /// Unique `(service_name, cmd_id, gap_kind)` key.
    pub key: ServiceGapKey,
    /// Canonical HOS command name resolved from `viberden_hw_spec::hos_catalog`, if known.
    pub catalog_name: Option<&'static str>,
    /// Optional wire-level snapshot captured on first occurrence.
    pub wire_summary: Option<IpcWireSummary>,
    /// Total number of hits recorded for this key.
    pub hit_count: u64,
    /// Monotonic sequence number of the first occurrence (1-based).
    pub first_seq: u64,
    /// Monotonic sequence number of the most recent occurrence (1-based).
    pub last_seq: u64,
    /// `true` if a `svcBreak`, fault, or abnormal exit immediately followed this gap.
    pub triggered_fault_or_break: bool,
}

/// Exponential backoff log budget: logs the first `first_n` occurrences (default `8`), then
/// only powers of two (`16`, `32`, `64`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogBudget {
    first_n: u64,
}

impl LogBudget {
    /// Default initial burst of unconditionally logged hits (`8`).
    pub const DEFAULT_FIRST_N: u64 = 8;

    /// Constructs a [`LogBudget`] with a custom initial burst size.
    #[must_use]
    pub const fn new(first_n: u64) -> Self {
        Self { first_n }
    }

    /// Returns `true` when occurrence `hit_count` (1-based) should emit a log line.
    #[must_use]
    pub const fn should_log(self, hit_count: u64) -> bool {
        hit_count > 0 && (hit_count <= self.first_n || hit_count.is_power_of_two())
    }
}

impl Default for LogBudget {
    fn default() -> Self {
        Self::new(Self::DEFAULT_FIRST_N)
    }
}

/// Bounded, deduplicated HOS service/SVC gap report with causal fault attribution.
#[derive(Debug, Default, Clone)]
pub struct ServiceGapReport {
    entries: BTreeMap<ServiceGapKey, ServiceGapEntry>,
    overflow_count: u64,
    next_seq: u64,
    last_recorded_key: Option<ServiceGapKey>,
    log_budget: LogBudget,
}

impl ServiceGapReport {
    /// Creates an empty [`ServiceGapReport`] with the default [`LogBudget`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a gap occurrence, returning `true` when [`LogBudget`] permits logging this hit.
    ///
    /// Resolves `catalog_name` via `hos_catalog::lookup_command(interface, cmd_id)` when
    /// `interface_name` is `Some`, or `hos_catalog::lookup_service_command(service_name, cmd_id)`
    /// when only the service name is known.
    pub fn record(
        &mut self,
        key: ServiceGapKey,
        interface_name: Option<&str>,
        wire_summary: Option<IpcWireSummary>,
    ) -> bool {
        self.next_seq = self.next_seq.saturating_add(1);
        let seq = self.next_seq;

        if let Some(existing) = self.entries.get_mut(&key) {
            existing.hit_count = existing.hit_count.saturating_add(1);
            existing.last_seq = seq;
            if existing.wire_summary.is_none() {
                existing.wire_summary = wire_summary;
            }
            let hits = existing.hit_count;
            self.last_recorded_key = Some(key);
            return self.log_budget.should_log(hits);
        }

        if self.entries.len() >= MAX_GAP_ENTRIES {
            self.overflow_count = self.overflow_count.saturating_add(1);
            // Clear causal pointer so a subsequent fault does not blame an unrelated older gap.
            self.last_recorded_key = None;
            return false;
        }

        let catalog_name = match interface_name {
            Some(iface) => hos_catalog::lookup_command(iface, key.cmd_id),
            None => hos_catalog::lookup_service_command(&key.service_name, key.cmd_id),
        };

        let entry = ServiceGapEntry {
            key: key.clone(),
            catalog_name,
            wire_summary,
            hit_count: 1,
            first_seq: seq,
            last_seq: seq,
            triggered_fault_or_break: false,
        };
        self.entries.insert(key.clone(), entry);
        self.last_recorded_key = Some(key);
        self.log_budget.should_log(1)
    }

    /// Convenience helper recording a [`ServiceGapKind::MissingService`] gap for `service_name`.
    pub fn record_missing_service(&mut self, service_name: &str) -> bool {
        self.record(
            ServiceGapKey {
                service_name: service_name.to_owned(),
                cmd_id: 0,
                gap_kind: ServiceGapKind::MissingService,
            },
            None,
            None,
        )
    }

    /// Convenience helper recording a [`ServiceGapKind::UnknownSvc`] gap for SVC immediate `imm`.
    pub fn record_unimplemented_svc(&mut self, imm: u8) -> bool {
        self.record(
            ServiceGapKey {
                service_name: String::from("svc"),
                cmd_id: u32::from(imm),
                gap_kind: ServiceGapKind::UnknownSvc,
            },
            None,
            None,
        )
    }

    /// Clears the pending causal pointer (called after a successful IPC request).
    pub fn clear_last_recorded(&mut self) {
        self.last_recorded_key = None;
    }

    /// Marks the most recently recorded gap as causal for a subsequent `svcBreak`, fault, or
    /// abnormal exit. Returns `true` if a pending gap was marked.
    pub fn mark_last_causal(&mut self) -> bool {
        let Some(ref key) = self.last_recorded_key else {
            return false;
        };
        let Some(entry) = self.entries.get_mut(key) else {
            return false;
        };
        entry.triggered_fault_or_break = true;
        true
    }

    /// Returns all recorded entries ranked by:
    /// `triggered_fault_or_break DESC, hit_count DESC, first_seq ASC`.
    #[must_use]
    pub fn ranked_entries(&self) -> Vec<&ServiceGapEntry> {
        let mut out: Vec<&ServiceGapEntry> = self.entries.values().collect();
        out.sort_by(|a, b| {
            b.triggered_fault_or_break
                .cmp(&a.triggered_fault_or_break)
                .then_with(|| b.hit_count.cmp(&a.hit_count))
                .then_with(|| a.first_seq.cmp(&b.first_seq))
        });
        out
    }

    /// Looks up a recorded gap entry by key.
    #[must_use]
    pub fn get(&self, key: &ServiceGapKey) -> Option<&ServiceGapEntry> {
        self.entries.get(key)
    }

    /// Returns the number of distinct gap entries currently stored (`<= MAX_GAP_ENTRIES`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no gaps have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of distinct gap recordings dropped after hitting [`MAX_GAP_ENTRIES`].
    #[must_use]
    pub const fn overflow_count(&self) -> u64 {
        self.overflow_count
    }
}

#[cfg(test)]
mod tests {
    use super::{
        IpcWireSummary, LogBudget, MAX_GAP_ENTRIES, PAYLOAD_SAMPLE_CAPACITY, ServiceGapKey,
        ServiceGapKind, ServiceGapReport,
    };

    #[test]
    fn log_budget_allows_first_eight_then_powers_of_two() {
        let budget = LogBudget::default();
        assert!(!budget.should_log(0));
        for hit in 1..=8 {
            assert!(budget.should_log(hit), "hit {hit} should log");
        }
        for hit in 9..=15 {
            assert!(!budget.should_log(hit), "hit {hit} should be suppressed");
        }
        assert!(budget.should_log(16));
        assert!(!budget.should_log(17));
        assert!(!budget.should_log(31));
        assert!(budget.should_log(32));
        assert!(budget.should_log(64));
        assert!(!budget.should_log(65));
    }

    #[test]
    fn deduplication_catalog_lookup_wire_summary_and_log_budget() {
        let mut report = ServiceGapReport::new();
        assert!(report.is_empty());

        let payload: Vec<u8> = (0u8..48u8).collect();
        let summary = IpcWireSummary::capture(false, &payload, 1, 2, 3, 0, 4, 5, 6);
        assert_eq!(summary.raw_bytes_len, 48);
        assert_eq!(
            usize::from(summary.payload_sample_len),
            PAYLOAD_SAMPLE_CAPACITY
        );
        assert_eq!(summary.payload_sample[0], 0);
        assert_eq!(summary.payload_sample[31], 31);
        assert_eq!(summary.buf_x_count, 1);
        assert_eq!(summary.buf_a_count, 2);
        assert_eq!(summary.buf_b_count, 3);
        assert_eq!(summary.buf_c_count, 4);
        assert_eq!(summary.copy_handle_count, 5);
        assert_eq!(summary.move_handle_count, 6);

        // Interface lookup (fsp-srv::IFileSystem cmd 0 -> CreateFile).
        let fs_key = ServiceGapKey {
            service_name: String::from("fsp-srv"),
            cmd_id: 0,
            gap_kind: ServiceGapKind::UnimplementedCommand,
        };
        assert!(report.record(fs_key.clone(), Some("fsp-srv::IFileSystem"), Some(summary)));
        assert!(!report.is_empty());
        let entry = report.get(&fs_key).expect("fs entry recorded");
        assert_eq!(entry.catalog_name, Some("CreateFile"));
        assert_eq!(entry.hit_count, 1);
        assert_eq!(entry.first_seq, 1);
        assert_eq!(entry.last_seq, 1);
        assert_eq!(entry.wire_summary, Some(summary));

        // Repeat hits deduplicate and follow LogBudget (hits 2..=8 log, 9 suppressed, 16 logs).
        for expected_hit in 2u64..=16u64 {
            let logged = report.record(fs_key.clone(), Some("fsp-srv::IFileSystem"), None);
            let should = expected_hit <= 8 || expected_hit == 16;
            assert_eq!(
                logged, should,
                "unexpected log decision at hit {expected_hit}"
            );
        }
        assert_eq!(report.len(), 1);
        let entry = report.get(&fs_key).expect("fs entry still present");
        assert_eq!(entry.hit_count, 16);
        assert_eq!(entry.first_seq, 1);
        assert_eq!(entry.last_seq, 16);
        // Existing wire_summary is preserved when subsequent hits pass None.
        assert_eq!(entry.wire_summary, Some(summary));

        // Service-level lookup (no interface_name -> lookup_service_command).
        assert!(report.record_missing_service("apm"));
        let apm_key = ServiceGapKey {
            service_name: String::from("apm"),
            cmd_id: 0,
            gap_kind: ServiceGapKind::MissingService,
        };
        let apm_entry = report.get(&apm_key).expect("apm missing service");
        assert_eq!(apm_entry.catalog_name, Some("OpenSession"));

        // Unknown SVC helper.
        assert!(report.record_unimplemented_svc(0x7F));
        let svc_key = ServiceGapKey {
            service_name: String::from("svc"),
            cmd_id: 0x7F,
            gap_kind: ServiceGapKind::UnknownSvc,
        };
        let svc_entry = report.get(&svc_key).expect("unknown svc recorded");
        assert_eq!(svc_entry.catalog_name, None);
    }

    #[test]
    fn causal_ranking_and_clear_last_recorded() {
        let mut report = ServiceGapReport::new();

        // No recorded gap yet -> mark_last_causal returns false.
        assert!(!report.mark_last_causal());

        let k_a = ServiceGapKey {
            service_name: String::from("svc-a"),
            cmd_id: 1,
            gap_kind: ServiceGapKind::UnimplementedCommand,
        };
        let k_b = ServiceGapKey {
            service_name: String::from("svc-b"),
            cmd_id: 2,
            gap_kind: ServiceGapKind::StubOkCommand,
        };
        let k_c = ServiceGapKey {
            service_name: String::from("svc-c"),
            cmd_id: 3,
            gap_kind: ServiceGapKind::UnimplementedCommand,
        };

        // k_a: 3 hits, first_seq = 1
        report.record(k_a.clone(), None, None);
        report.record(k_a.clone(), None, None);
        report.record(k_a.clone(), None, None);
        // k_b: 1 hit, first_seq = 4
        report.record(k_b.clone(), None, None);
        // Clear causal pointer (simulating successful IPC call) -> mark_last_causal is false.
        report.clear_last_recorded();
        assert!(!report.mark_last_causal());

        // k_c: 1 hit, first_seq = 5, marked causal -> must jump to rank #0 despite fewer hits.
        report.record(k_c.clone(), None, None);
        assert!(report.mark_last_causal());

        // k_d: 1 hit, first_seq = 6 (tie on causal=false, hit_count=1 with k_b -> k_b wins via first_seq ASC).
        let k_d = ServiceGapKey {
            service_name: String::from("svc-d"),
            cmd_id: 4,
            gap_kind: ServiceGapKind::UnknownNvdrvIoctl,
        };
        report.record(k_d.clone(), None, None);

        let ranked = report.ranked_entries();
        assert_eq!(ranked.len(), 4);
        assert_eq!(ranked[0].key, k_c);
        assert!(ranked[0].triggered_fault_or_break);
        assert_eq!(ranked[1].key, k_a);
        assert_eq!(ranked[2].key, k_b);
        assert_eq!(ranked[3].key, k_d);
    }

    #[test]
    fn enforces_max_gap_entries_cap_and_counts_overflow() {
        let mut report = ServiceGapReport::new();
        for i in 0..MAX_GAP_ENTRIES {
            let cmd_id = u32::try_from(i).expect("fits u32");
            let key = ServiceGapKey {
                service_name: String::from("cap-test"),
                cmd_id,
                gap_kind: ServiceGapKind::UnimplementedCommand,
            };
            assert!(report.record(key, None, None));
        }
        assert_eq!(report.len(), MAX_GAP_ENTRIES);
        assert_eq!(report.overflow_count(), 0);

        // New distinct key beyond 256 increments overflow_count and clears causal pointer.
        let overflow_key = ServiceGapKey {
            service_name: String::from("cap-test"),
            cmd_id: 9999,
            gap_kind: ServiceGapKind::UnimplementedCommand,
        };
        assert!(!report.record(overflow_key.clone(), None, None));
        assert_eq!(report.len(), MAX_GAP_ENTRIES);
        assert_eq!(report.overflow_count(), 1);
        assert_eq!(report.get(&overflow_key), None);
        assert!(!report.mark_last_causal());

        // Existing key still updates even when map is full.
        let existing_key = ServiceGapKey {
            service_name: String::from("cap-test"),
            cmd_id: 0,
            gap_kind: ServiceGapKind::UnimplementedCommand,
        };
        assert!(report.record(existing_key.clone(), None, None));
        assert_eq!(report.get(&existing_key).expect("exists").hit_count, 2);
        assert_eq!(report.overflow_count(), 1);
    }
}
