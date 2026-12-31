//! Pipeline cache file format and storage.

use super::Res;
use crate::resources::dev_handles;
use crate::{VkBackendError as E, VkHeadlessContext};

/// Physical-device identity header embedded in persisted disk `VkPipelineCache` blobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineCacheIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub pipeline_cache_uuid: [u8; 16],
}

impl PipelineCacheIdentity {
    /// Queries the physical-device identity (`vendor_id`, `device_id`, `pipeline_cache_uuid`)
    /// from an active [`VkHeadlessContext`] for validating persisted disk `VkPipelineCache` blobs.
    pub fn from_context(ctx: &VkHeadlessContext) -> Res<Self> {
        let (h, _) = dev_handles(ctx)?;
        // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
        let props = unsafe { h.instance.get_physical_device_properties(h.physical_device) };
        Ok(Self {
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
        })
    }
}

const PIPELINE_CACHE_DISK_MAGIC: [u8; 8] = *b"VBPCA002";
const PIPELINE_CACHE_DISK_HEADER_LEN: usize = 48;
/// Maximum persisted `VkPipelineCache` driver payload size accepted from disk (`#322 [B2]`).
pub const MAX_PIPELINE_CACHE_BYTES: usize = 256 * 1024 * 1024;

/// Deterministic 64-bit FNV-1a content hash used for disk cache checksums and GPU decode caches.
#[must_use]
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Single-pass 128-bit (dual independent 64-bit) FNV-1a content hash for texture cache validation.
#[must_use]
pub(crate) fn fnv1a_128_fast(bytes: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x517c_c1b7_2722_0a95;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let word = u64::from_le_bytes(chunk);
        h1 ^= word;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= word.rotate_left(17);
        h2 = h2.wrapping_mul(0x2545_f491_4f6c_dd1d);
    }
    for &b in rem {
        let byte = u64::from(b);
        h1 ^= byte;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= byte;
        h2 = h2.wrapping_mul(0x2545_f491_4f6c_dd1d);
    }
    (h1, h2)
}

/// Checksum of a driver blob. These are hundreds of megabytes, which a hash of single bytes takes
/// most of a second for.
fn blob_checksum(blob: &[u8]) -> u64 {
    let (a, b) = fnv1a_128_fast(blob);
    a ^ b.rotate_left(32)
}

/// Serializes a driver `VkPipelineCache` blob with magic, device identity, length, and 64-bit
/// integrity checksum for safe on-disk persistence.
#[must_use]
pub fn encode_pipeline_cache_blob(identity: &PipelineCacheIdentity, driver_blob: &[u8]) -> Vec<u8> {
    let payload_len = u64::try_from(driver_blob.len()).unwrap_or(u64::MAX);
    let checksum = blob_checksum(driver_blob);
    let mut out =
        Vec::with_capacity(PIPELINE_CACHE_DISK_HEADER_LEN.saturating_add(driver_blob.len()));
    out.extend_from_slice(&PIPELINE_CACHE_DISK_MAGIC);
    out.extend_from_slice(&identity.vendor_id.to_le_bytes());
    out.extend_from_slice(&identity.device_id.to_le_bytes());
    out.extend_from_slice(&identity.pipeline_cache_uuid);
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(driver_blob);
    out
}

/// Validates a persisted disk `VkPipelineCache` blob against `expected` device identity and
/// integrity checksum, failing closed on any truncation, magic/UUID mismatch, or corruption.
pub fn decode_pipeline_cache_blob<'a>(
    expected: &PipelineCacheIdentity,
    file_bytes: &'a [u8],
) -> Result<&'a [u8], &'static str> {
    let (header, payload) = file_bytes
        .split_at_checked(PIPELINE_CACHE_DISK_HEADER_LEN)
        .ok_or("pipeline_cache_truncated_header")?;
    check_pipeline_cache(expected, header, payload)?;
    Ok(payload)
}

fn check_pipeline_cache(
    expected: &PipelineCacheIdentity,
    header: &[u8],
    payload: &[u8],
) -> Result<(), &'static str> {
    if header.get(0..8) != Some(&PIPELINE_CACHE_DISK_MAGIC[..]) {
        return Err("pipeline_cache_bad_magic");
    }
    let read_u32 = |off: usize| -> Result<u32, &'static str> {
        let bytes: [u8; 4] = header
            .get(off..off.saturating_add(4))
            .and_then(|s| s.try_into().ok())
            .ok_or("pipeline_cache_truncated_header")?;
        Ok(u32::from_le_bytes(bytes))
    };
    let read_u64 = |off: usize| -> Result<u64, &'static str> {
        let bytes: [u8; 8] = header
            .get(off..off.saturating_add(8))
            .and_then(|s| s.try_into().ok())
            .ok_or("pipeline_cache_truncated_header")?;
        Ok(u64::from_le_bytes(bytes))
    };
    let vendor_id = read_u32(8)?;
    let device_id = read_u32(12)?;
    let uuid: [u8; 16] = header
        .get(16..32)
        .and_then(|s| s.try_into().ok())
        .ok_or("pipeline_cache_truncated_header")?;
    if vendor_id != expected.vendor_id
        || device_id != expected.device_id
        || uuid != expected.pipeline_cache_uuid
    {
        return Err("pipeline_cache_device_identity_mismatch");
    }
    let payload_len = read_u64(32)?;
    if payload_len > u64::try_from(MAX_PIPELINE_CACHE_BYTES).unwrap_or(u64::MAX) {
        return Err("pipeline_cache_exceeds_max_size");
    }
    let expected_hash = read_u64(40)?;
    if u64::try_from(payload.len()).ok() != Some(payload_len) {
        return Err("pipeline_cache_length_mismatch");
    }
    if blob_checksum(payload) != expected_hash {
        return Err("pipeline_cache_checksum_mismatch");
    }
    Ok(())
}

pub(super) fn is_symlink_or_reparse_point(path: &std::path::Path) -> Result<bool, std::io::Error> {
    let meta = std::fs::symlink_metadata(path)?;
    #[cfg(windows)]
    let reparse_point = {
        use std::os::windows::fs::MetadataExt as _;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    };
    #[cfg(not(windows))]
    let reparse_point = false;
    Ok(meta.file_type().is_symlink() || reparse_point)
}

pub(super) fn reject_reparse_or_symlink_entry(path: &std::path::Path) -> Result<(), String> {
    match is_symlink_or_reparse_point(path) {
        Ok(true) => Err(String::from("pipeline_cache_reparse_or_symlink_rejected")),
        Ok(false) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("pipeline_cache_metadata_error: {e}")),
    }
}

fn reject_reparse_or_symlink_path_and_parent(path: &std::path::Path) -> Result<(), String> {
    reject_reparse_or_symlink_entry(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        reject_reparse_or_symlink_entry(parent)?;
    }
    Ok(())
}

/// Atomically writes a validated `VkPipelineCache` blob to `path` (via unique sibling `.tmp` + rename).
pub fn save_pipeline_cache_to_disk(
    path: &std::path::Path,
    identity: &PipelineCacheIdentity,
    driver_blob: &[u8],
) -> Res<()> {
    save_pipeline_cache_to_disk_with_limit(path, identity, driver_blob, MAX_PIPELINE_CACHE_BYTES)
}

pub(super) fn save_pipeline_cache_to_disk_with_limit(
    path: &std::path::Path,
    identity: &PipelineCacheIdentity,
    driver_blob: &[u8],
    max_payload_bytes: usize,
) -> Res<()> {
    static TMP_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if driver_blob.len() > max_payload_bytes {
        return Err(E::ReadbackError(String::from(
            "pipeline_cache_exceeds_max_size",
        )));
    }
    reject_reparse_or_symlink_path_and_parent(path).map_err(E::ReadbackError)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| E::ReadbackError(format!("pipeline cache mkdir failed: {e}")))?;
    }
    let encoded = encode_pipeline_cache_blob(identity, driver_blob);
    let nonce = TMP_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_name = format!(
        "{}.{}.{nonce}.vbpca.tmp",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("pcache"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, &encoded)
        .map_err(|e| E::ReadbackError(format!("pipeline cache write failed: {e}")))?;
    std::fs::rename(&tmp_path, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        E::ReadbackError(format!("pipeline cache rename failed: {e}"))
    })
}

/// Loads and validates a persisted `VkPipelineCache` blob from `path` with a bounded read cap
/// (`MAX_PIPELINE_CACHE_BYTES + PIPELINE_CACHE_DISK_HEADER_LEN`, `#322 [B2]`).
/// Returns `(Some(driver_blob), None)` on valid hit, `(None, None)` when absent, or
/// `(None, Some(diagnostic))` on oversize/corruption/device mismatch so callers rebuild cleanly.
#[must_use]
pub fn load_pipeline_cache_from_disk(
    path: &std::path::Path,
    expected: &PipelineCacheIdentity,
) -> (Option<Vec<u8>>, Option<String>) {
    load_pipeline_cache_from_disk_with_limit(path, expected, MAX_PIPELINE_CACHE_BYTES)
}

pub(super) fn load_pipeline_cache_from_disk_with_limit(
    path: &std::path::Path,
    expected: &PipelineCacheIdentity,
    max_payload_bytes: usize,
) -> (Option<Vec<u8>>, Option<String>) {
    use std::io::Read as _;

    if let Err(reason) = reject_reparse_or_symlink_path_and_parent(path) {
        return (
            None,
            Some(format!(
                "[VkPipelineCache] rebuild clean: rejected {} ({reason})",
                path.display()
            )),
        );
    }
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (None, None),
        Err(e) => {
            return (
                None,
                Some(format!(
                    "[VkPipelineCache] rebuild clean: read error at {}: {e}",
                    path.display()
                )),
            );
        }
    };
    let max_file_bytes = max_payload_bytes.saturating_add(PIPELINE_CACHE_DISK_HEADER_LEN);
    let read_cap = u64::try_from(max_file_bytes.saturating_add(1)).unwrap_or(u64::MAX);
    // The driver takes the blob as it is read here, without the header.
    let blob_bytes = file.metadata().map_or(0, |meta| meta.len().min(read_cap));
    let (mut header, mut blob) = (Vec::new(), Vec::new());
    blob.reserve_exact(usize::try_from(blob_bytes).unwrap_or(0));
    let mut file = file.take(read_cap);
    let read = (file.by_ref())
        .take(u64::try_from(PIPELINE_CACHE_DISK_HEADER_LEN).unwrap_or(0))
        .read_to_end(&mut header)
        .and_then(|_| file.read_to_end(&mut blob));
    if let Err(e) = read {
        return (
            None,
            Some(format!(
                "[VkPipelineCache] rebuild clean: read error at {}: {e}",
                path.display()
            )),
        );
    }
    if header.len().saturating_add(blob.len()) > max_file_bytes {
        return (
            None,
            Some(format!(
                "[VkPipelineCache] rebuild clean: rejected {} (pipeline_cache_exceeds_max_size)",
                path.display()
            )),
        );
    }
    match check_pipeline_cache(expected, &header, &blob) {
        Ok(()) => (Some(blob), None),
        Err(reason) => (
            None,
            Some(format!(
                "[VkPipelineCache] rebuild clean: rejected {} ({reason})",
                path.display()
            )),
        ),
    }
}
