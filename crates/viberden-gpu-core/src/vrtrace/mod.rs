//! `.vrtrace` v1 domain model, validator, writer, and snapshot materialization.

mod types;
mod validator;

pub use types::{
    AddressSpaceKind, DEFAULT_LZ4_CHUNK_BYTES, EngineState, MAX_SUBCHANNEL, MAX_TRACE_ADDRESS_BITS,
    MIN_TRACE_ADDRESS_BITS, MacroPosition, PixelFormat, PresentLayer, PresentTransform, RegWrite,
    SurfaceBacking, SurfaceMemoryLayout, SurfaceRect, SyncpointState, VRTRACE_FORMAT_VERSION,
    VRTRACE_MAGIC, VrTraceCodec, VrTraceError, VrTraceLimits, VrTraceMetadata, VrTraceRecord,
    Xxh3Hash128,
};

use validator::VrTraceValidator;

/// Validated `.vrtrace` v1 document (born only from [`VrTraceWriter::finish`] or wire decoding).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VrTraceDocument {
    metadata: VrTraceMetadata,
    records: Vec<VrTraceRecord>,
    snapshot_len: usize,
}

impl VrTraceDocument {
    pub(crate) const fn from_validated(
        metadata: VrTraceMetadata,
        records: Vec<VrTraceRecord>,
        snapshot_len: usize,
    ) -> Self {
        Self {
            metadata,
            records,
            snapshot_len,
        }
    }

    /// Returns the validated header metadata.
    #[must_use]
    pub const fn metadata(&self) -> &VrTraceMetadata {
        &self.metadata
    }

    /// Returns all trace records in emission order.
    #[must_use]
    pub fn records(&self) -> &[VrTraceRecord] {
        &self.records
    }

    /// Returns snapshot-phase records up to and including [`VrTraceRecord::SnapshotEnd`].
    #[must_use]
    pub fn snapshot_records(&self) -> &[VrTraceRecord] {
        self.records.get(..self.snapshot_len).unwrap_or(&[])
    }

    /// Returns stream-phase records after [`VrTraceRecord::SnapshotEnd`] through [`VrTraceRecord::End`].
    #[must_use]
    pub fn stream_records(&self) -> &[VrTraceRecord] {
        self.records.get(self.snapshot_len..).unwrap_or(&[])
    }
}

/// Fail-closed builder enforcing `.vrtrace` v1 invariants on every appended record.
#[derive(Debug, Clone)]
pub struct VrTraceWriter {
    metadata: VrTraceMetadata,
    validator: VrTraceValidator,
    records: Vec<VrTraceRecord>,
    snapshot_len: usize,
}

impl VrTraceWriter {
    /// Creates a new writer after validating `limits` and `metadata`.
    pub fn new(metadata: VrTraceMetadata, limits: VrTraceLimits) -> Result<Self, VrTraceError> {
        limits.validate()?;
        metadata.validate()?;
        Ok(Self {
            metadata,
            validator: VrTraceValidator::new(limits),
            records: Vec::new(),
            snapshot_len: 0,
        })
    }

    /// Validates and appends one [`VrTraceRecord`] without mutating state on error.
    pub fn push_record(&mut self, record: VrTraceRecord) -> Result<(), VrTraceError> {
        self.validator.validate_record(&record)?;
        let is_snapshot_end = matches!(record, VrTraceRecord::SnapshotEnd);
        self.records.push(record);
        if is_snapshot_end {
            self.snapshot_len = self.records.len();
        }
        Ok(())
    }

    /// Convenience helper equivalent to `push_record(VrTraceRecord::SnapshotEnd)`.
    pub fn end_snapshot(&mut self) -> Result<(), VrTraceError> {
        self.push_record(VrTraceRecord::SnapshotEnd)
    }

    /// Finalizes into a [`VrTraceDocument`]; fails if [`VrTraceRecord::End`] has not been appended.
    pub fn finish(self) -> Result<VrTraceDocument, VrTraceError> {
        self.validator.finish()?;
        Ok(VrTraceDocument::from_validated(
            self.metadata,
            self.records,
            self.snapshot_len,
        ))
    }
}
