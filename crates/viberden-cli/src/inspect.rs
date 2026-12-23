//! Static binary inspection (`viberden-cli inspect`) for `.npdm`, `.nro`, and `.nso`.
//!
//! Auto-detects format strictly from binary magic bytes (`META`, `NRO0`, `NSO0`) rather than
//! file extensions, cross-referencing declared SAC entries (`.npdm`) or `.rodata` ASCII strings
//! (`.nro`/`.nso`, explicitly flagged as a heuristic static scan) against `hos_catalog` and
//! `viberden_hos::services::service_status`.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use viberden_hos::container::{
    KeySet, NspProgramExtractor, PFS0_MAGIC, XCI_KEY_AREA_MAGIC_OFFSET, XCI_MAGIC,
    XCI_MAGIC_OFFSET, XciProgramExtractor,
};
use viberden_hos::loader::{
    AcidLayout, EXEFS_NSO_LOAD_ORDER, ExefsModuleInput, LoaderError, Mod0Header, NpdmMetadata,
    NroImage, NroSegment, NsoImage, NsoSegmentKind,
};
use viberden_hos::memory_types::AddressSpaceKind;
use viberden_hos::services::{ServiceSupportStatus, service_status};
use viberden_hw_spec::hos_catalog;

use crate::args::InspectArgs;

const META_MAGIC: &[u8] = b"META";
const NSO0_MAGIC: &[u8] = b"NSO0";
const NRO0_MAGIC: &[u8] = b"NRO0";
const NRO0_MAGIC_OFFSET: usize = 0x10;
const MIN_MAGIC_BYTES: usize = 4;
/// Maximum input file size accepted by `viberden-cli inspect` (`256 MiB`).
pub(crate) const MAX_INSPECT_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum `prod.keys` file size accepted (`1 MiB`).
pub(crate) const MAX_KEYS_FILE_BYTES: u64 = 0x0010_0000;
/// Maximum decompressed `.rodata` size accepted during `NSO0` inspection (`128 MiB`).
pub(crate) const MAX_INSPECT_RODATA_BYTES: u32 = 128 * 1024 * 1024;

/// Loads a [`KeySet`] from a host `prod.keys` file without ever printing key material.
pub(crate) fn load_keyset_from_path(path: &Path) -> Result<KeySet, String> {
    let bytes = read_bounded_inspect_file(path, MAX_KEYS_FILE_BYTES)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| format!("invalid UTF-8 in keys file `{}`", path.display()))?;
    KeySet::parse_prod_keys(text)
        .map_err(|err| format!("failed to parse keys file `{}`: {err}", path.display()))
}

/// Failure returned by [`inspect_bytes`] when input bytes are truncated, unrecognized, or invalid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InspectError {
    /// Input is shorter than the minimum magic header length.
    Truncated { needed: usize, actual: usize },
    /// Input does not match `META`, `NSO0`, or `NRO0` magic bytes.
    UnknownMagic { head: [u8; 4] },
    /// A segment's declared decompressed size exceeds the static inspection cap.
    SegmentTooLarge {
        segment: &'static str,
        size: u32,
        limit: u32,
    },
    /// Underlying HOS loader or LZ4 decompression error.
    Loader(LoaderError),
}

impl fmt::Display for InspectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { needed, actual } => {
                write!(
                    f,
                    "truncated input: needed at least {needed} bytes, got {actual}"
                )
            }
            Self::UnknownMagic { head } => write!(
                f,
                "unrecognized binary magic {:02x}{:02x}{:02x}{:02x} (expected META, NRO0, or NSO0)",
                head[0], head[1], head[2], head[3]
            ),
            Self::SegmentTooLarge {
                segment,
                size,
                limit,
            } => write!(
                f,
                "segment `{segment}` declared size {size} exceeds inspection limit of {limit} bytes"
            ),
            Self::Loader(err) => write!(f, "loader error: {err}"),
        }
    }
}

impl Error for InspectError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Loader(err) => Some(err),
            Self::Truncated { .. } | Self::UnknownMagic { .. } | Self::SegmentTooLarge { .. } => {
                None
            }
        }
    }
}

/// Cross-referenced HOS service entry produced by static inspection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ServiceInspectEntry {
    /// Service name (from NPDM SAC or `.rodata` string scan).
    pub(crate) name: String,
    /// `Some(true)` for SAC server registration, `Some(false)` for SAC client access, `None` for
    /// heuristic `.rodata` scans.
    pub(crate) is_server: Option<bool>,
    /// Canonical CMIF root interface from `hos_catalog`, if known.
    pub(crate) root_interface: Option<&'static str>,
    /// Optional TIPC interface from `hos_catalog`, if known.
    pub(crate) tipc_interface: Option<&'static str>,
    /// Declarative VibeRden support classification.
    pub(crate) status: ServiceSupportStatus,
}

/// Parsed inspection report for a `META` (`.npdm`) binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NpdmInspectReport {
    pub(crate) title_id: u64,
    pub(crate) title_name: String,
    pub(crate) is_64_bit: bool,
    pub(crate) address_space_kind: AddressSpaceKind,
    pub(crate) acid_layout: AcidLayout,
    pub(crate) main_thread_priority: u8,
    pub(crate) main_thread_core_number: u8,
    pub(crate) main_thread_stack_size: u32,
    pub(crate) system_resource_size: u32,
    pub(crate) handle_table_size: u16,
    pub(crate) services: Vec<ServiceInspectEntry>,
}

/// Parsed inspection report for an `NRO0` (`.nro`) binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NroInspectReport {
    pub(crate) size: u32,
    pub(crate) text: NroSegment,
    pub(crate) ro: NroSegment,
    pub(crate) data: NroSegment,
    pub(crate) bss_size: u32,
    pub(crate) build_id: [u8; 32],
    pub(crate) mod0: Option<Mod0Header>,
    pub(crate) heuristic_static_rodata_scan: bool,
    pub(crate) services: Vec<ServiceInspectEntry>,
}

/// Segment metadata summary for an `NSO0` (`.nso`) binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NsoSegmentInspect {
    pub(crate) file_offset: u32,
    pub(crate) memory_offset: u32,
    pub(crate) decompressed_size: u32,
    pub(crate) stored_size: u32,
    pub(crate) compressed: bool,
    pub(crate) sha256: Option<[u8; 32]>,
}

/// Parsed inspection report for an `NSO0` (`.nso`) binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NsoInspectReport {
    pub(crate) version: u32,
    pub(crate) flags: u32,
    pub(crate) zbic_compressed: bool,
    pub(crate) module_id: [u8; 32],
    pub(crate) text: NsoSegmentInspect,
    pub(crate) ro: NsoSegmentInspect,
    pub(crate) data: NsoSegmentInspect,
    pub(crate) bss_size: u32,
    pub(crate) heuristic_static_rodata_scan: bool,
    pub(crate) services: Vec<ServiceInspectEntry>,
}

/// Tagged inspection report across all supported Horizon OS binary formats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InspectReport {
    Npdm(NpdmInspectReport),
    Nro(NroInspectReport),
    Nso(Box<NsoInspectReport>),
}

/// Reads `args.path` (single binary, `ExeFS` directory, or streaming `.nsp` with `--keys`) and
/// writes either text or JSON to `out`.
pub(crate) fn run_inspect<W: Write + ?Sized>(
    args: &InspectArgs,
    out: &mut W,
) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(&args.path)
        && meta.is_dir()
    {
        let rendered = inspect_exefs_dir(&args.path, args.json)?;
        return out
            .write_all(rendered.as_bytes())
            .map_err(|err| format!("failed to write inspect output: {err}"));
    }

    let mut head = [0u8; 4];
    let has_head = File::open(&args.path)
        .and_then(|mut f| f.read_exact(&mut head))
        .is_ok();
    if has_head && head == PFS0_MAGIC {
        let keys_path = args.keys.as_deref().ok_or_else(|| {
            format!(
                "inspecting `.nsp` `{}` requires `--keys <prod.keys>`",
                args.path.display()
            )
        })?;
        let rendered = inspect_nsp_file(&args.path, keys_path, args.json)?;
        return out
            .write_all(rendered.as_bytes())
            .map_err(|err| format!("failed to write inspect output: {err}"));
    }

    let is_known_non_xci = has_head && (head == META_MAGIC || head == NSO0_MAGIC);
    let is_xci = !is_known_non_xci
        && File::open(&args.path).is_ok_and(|mut f| {
            for off in [XCI_MAGIC_OFFSET as u64, XCI_KEY_AREA_MAGIC_OFFSET as u64] {
                if f.seek(SeekFrom::Start(off)).is_ok() {
                    let mut magic = [0u8; 4];
                    if f.read_exact(&mut magic).is_ok() && magic == XCI_MAGIC {
                        return true;
                    }
                }
            }
            false
        });
    if is_xci {
        let keys_path = args.keys.as_deref().ok_or_else(|| {
            format!(
                "inspecting `.xci` `{}` requires `--keys <prod.keys>`",
                args.path.display()
            )
        })?;
        let rendered = inspect_xci_file(&args.path, keys_path, args.json)?;
        return out
            .write_all(rendered.as_bytes())
            .map_err(|err| format!("failed to write inspect output: {err}"));
    }

    let bytes = read_bounded_inspect_file(&args.path, MAX_INSPECT_FILE_BYTES)?;
    let report = inspect_bytes(&bytes)
        .map_err(|err| format!("failed to inspect `{}`: {err}", args.path.display()))?;
    let rendered = if args.json {
        format_report_json(&report)
    } else {
        format_report_text(&report)
    };
    out.write_all(rendered.as_bytes())
        .map_err(|err| format!("failed to write inspect output: {err}"))
}

fn format_bundle_report(
    format_tag: &str,
    npdm: &NpdmInspectReport,
    modules: &[(String, NsoInspectReport)],
    romfs_size: Option<u64>,
    json: bool,
) -> String {
    if json {
        let mut out = String::with_capacity(512);
        let _ = write!(out, "{{\"format\":\"{format_tag}\"");
        if let Some(size) = romfs_size {
            let _ = write!(out, ",\"romfs_size\":{size}");
        }
        out.push_str(",\"npdm\":");
        let npdm_json = format_report_json(&InspectReport::Npdm(npdm.clone()));
        out.push_str(npdm_json.trim_end_matches('\n'));
        out.push_str(",\"modules\":[");
        for (idx, (name, nso)) in modules.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            write_json_str(&mut out, name);
            out.push_str(",\"nso\":");
            let nso_json = format_report_json(&InspectReport::Nso(Box::new(nso.clone())));
            out.push_str(nso_json.trim_end_matches('\n'));
            out.push('}');
        }
        out.push_str("]}\n");
        out
    } else {
        let mut out = format!("format: {format_tag}\n");
        if let Some(size) = romfs_size {
            let _ = writeln!(out, "romfs_size: {size}");
        }
        out.push_str(&format_report_text(&InspectReport::Npdm(npdm.clone())));
        for (name, nso) in modules {
            let _ = writeln!(out, "module: {name}");
            out.push_str(&format_report_text(&InspectReport::Nso(Box::new(
                nso.clone(),
            ))));
        }
        out
    }
}

fn inspect_bundle_parts(
    format_tag: &str,
    npdm_bytes: &[u8],
    modules: &[ExefsModuleInput],
    romfs_size: Option<u64>,
    json: bool,
) -> Result<String, String> {
    let npdm = inspect_npdm(npdm_bytes).map_err(|err| format!("invalid `main.npdm`: {err}"))?;
    let mut parsed_modules = Vec::with_capacity(modules.len());
    for m in modules {
        let nso =
            inspect_nso(&m.bytes).map_err(|err| format!("invalid NSO `{}`: {err}", m.name))?;
        parsed_modules.push((m.name.clone(), nso));
    }
    Ok(format_bundle_report(
        format_tag,
        &npdm,
        &parsed_modules,
        romfs_size,
        json,
    ))
}

fn inspect_exefs_dir(dir: &Path, json: bool) -> Result<String, String> {
    let npdm_bytes = read_bounded_inspect_file(&dir.join("main.npdm"), MAX_KEYS_FILE_BYTES)?;
    let mut modules = Vec::new();
    for &name in &EXEFS_NSO_LOAD_ORDER {
        let candidate = dir.join(name);
        if candidate.is_file() {
            let bytes = read_bounded_inspect_file(&candidate, MAX_INSPECT_FILE_BYTES)?;
            modules.push(ExefsModuleInput {
                name: String::from(name),
                bytes,
            });
        }
    }
    inspect_bundle_parts("exefs", &npdm_bytes, &modules, None, json)
}

fn inspect_nsp_file(nsp_path: &Path, keys_path: &Path, json: bool) -> Result<String, String> {
    let keys = load_keyset_from_path(keys_path)?;
    let file = File::open(nsp_path)
        .map_err(|err| format!("failed to open `.nsp` `{}`: {err}", nsp_path.display()))?;
    let extracted = NspProgramExtractor::extract(file, &keys)
        .map_err(|err| format!("failed to inspect `.nsp` `{}`: {err}", nsp_path.display()))?;
    inspect_bundle_parts(
        "nsp",
        &extracted.exefs.npdm_bytes,
        &extracted.exefs.modules,
        extracted.romfs_region.as_ref().map(|r| r.size),
        json,
    )
}

fn inspect_xci_file(xci_path: &Path, keys_path: &Path, json: bool) -> Result<String, String> {
    let keys = load_keyset_from_path(keys_path)?;
    let file = File::open(xci_path)
        .map_err(|err| format!("failed to open `.xci` `{}`: {err}", xci_path.display()))?;
    let extracted = XciProgramExtractor::extract(file, &keys)
        .map_err(|err| format!("failed to inspect `.xci` `{}`: {err}", xci_path.display()))?;
    inspect_bundle_parts(
        "xci",
        &extracted.exefs.npdm_bytes,
        &extracted.exefs.modules,
        extracted.romfs_region.as_ref().map(|r| r.size),
        json,
    )
}

fn read_bounded_inspect_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let file =
        File::open(path).map_err(|err| format!("failed to read `{}`: {err}", path.display()))?;
    let mut bytes = Vec::new();
    // Read at most `max_bytes + 1` bytes so oversized files fail closed without unbounded RAM use.
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|err| format!("failed to read `{}`: {err}", path.display()))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(format!(
            "failed to read `{}`: file exceeds maximum inspect size of {max_bytes} bytes",
            path.display()
        ));
    }
    Ok(bytes)
}

/// Auto-detects format by magic bytes (`META`, `NSO0`, `NRO0`) and returns a structured report.
pub(crate) fn inspect_bytes(bytes: &[u8]) -> Result<InspectReport, InspectError> {
    let Some(head_slice) = bytes.get(0..MIN_MAGIC_BYTES) else {
        return Err(InspectError::Truncated {
            needed: MIN_MAGIC_BYTES,
            actual: bytes.len(),
        });
    };

    if head_slice == META_MAGIC {
        return inspect_npdm(bytes).map(InspectReport::Npdm);
    }
    if head_slice == NSO0_MAGIC {
        return inspect_nso(bytes).map(|report| InspectReport::Nso(Box::new(report)));
    }
    let nro_end = NRO0_MAGIC_OFFSET.saturating_add(MIN_MAGIC_BYTES);
    if bytes.get(NRO0_MAGIC_OFFSET..nro_end) == Some(NRO0_MAGIC) {
        return inspect_nro(bytes).map(InspectReport::Nro);
    }

    let head = [
        head_slice.first().copied().unwrap_or(0),
        head_slice.get(1).copied().unwrap_or(0),
        head_slice.get(2).copied().unwrap_or(0),
        head_slice.get(3).copied().unwrap_or(0),
    ];
    Err(InspectError::UnknownMagic { head })
}

fn inspect_npdm(bytes: &[u8]) -> Result<NpdmInspectReport, InspectError> {
    let meta = NpdmMetadata::parse(bytes).map_err(InspectError::Loader)?;
    let services = meta
        .sac_entries
        .iter()
        .map(|entry| classify_service(&entry.name, Some(entry.is_server)))
        .collect();
    Ok(NpdmInspectReport {
        title_id: meta.aci.title_id,
        title_name: meta.header.title_name,
        is_64_bit: meta.header.is_64_bit,
        address_space_kind: meta.header.address_space_kind,
        acid_layout: meta.acid.layout,
        main_thread_priority: meta.header.main_thread_priority,
        main_thread_core_number: meta.header.main_thread_core_number,
        main_thread_stack_size: meta.header.main_thread_stack_size,
        system_resource_size: meta.header.system_resource_size,
        handle_table_size: meta.handle_table_size,
        services,
    })
}

fn inspect_nro(bytes: &[u8]) -> Result<NroInspectReport, InspectError> {
    let image = NroImage::parse(bytes).map_err(InspectError::Loader)?;
    let rodata: &[u8] = if image.header.ro.size == 0 {
        &[]
    } else {
        let ro_start = usize::try_from(image.header.ro.file_offset)
            .map_err(|_| InspectError::Loader(LoaderError::Overflow))?;
        let ro_len = usize::try_from(image.header.ro.size)
            .map_err(|_| InspectError::Loader(LoaderError::Overflow))?;
        let ro_end = ro_start
            .checked_add(ro_len)
            .ok_or(InspectError::Loader(LoaderError::Overflow))?;
        bytes.get(ro_start..ro_end).ok_or(InspectError::Truncated {
            needed: ro_end,
            actual: bytes.len(),
        })?
    };
    let services = scan_rodata_services(rodata);

    Ok(NroInspectReport {
        size: image.header.size,
        text: image.header.text,
        ro: image.header.ro,
        data: image.header.data,
        bss_size: image.header.bss_size,
        build_id: image.header.build_id,
        mod0: image.mod0,
        heuristic_static_rodata_scan: true,
        services,
    })
}

fn check_rodata_decompressed_limit(size: u32, limit: u32) -> Result<(), InspectError> {
    if size > limit {
        return Err(InspectError::SegmentTooLarge {
            segment: ".ro",
            size,
            limit,
        });
    }
    Ok(())
}

fn inspect_nso(bytes: &[u8]) -> Result<NsoInspectReport, InspectError> {
    let image = NsoImage::parse(bytes).map_err(InspectError::Loader)?;
    // Cap declared `.ro` decompressed size before allocating/decompressing LZ4 RLE streams.
    check_rodata_decompressed_limit(image.header.ro.decompressed_size, MAX_INSPECT_RODATA_BYTES)?;
    let rodata = image
        .decompress_segment(bytes, NsoSegmentKind::Ro)
        .map_err(InspectError::Loader)?;
    let services = scan_rodata_services(&rodata);

    Ok(NsoInspectReport {
        version: image.header.version,
        flags: image.header.flags,
        zbic_compressed: image.header.is_zbic_compressed(),
        module_id: image.header.module_id,
        text: extract_nso_segment(&image, NsoSegmentKind::Text, 0),
        ro: extract_nso_segment(&image, NsoSegmentKind::Ro, 1),
        data: extract_nso_segment(&image, NsoSegmentKind::Data, 2),
        bss_size: image.header.bss_size(),
        heuristic_static_rodata_scan: true,
        services,
    })
}

fn extract_nso_segment(
    image: &NsoImage,
    kind: NsoSegmentKind,
    hash_index: usize,
) -> NsoSegmentInspect {
    let seg = image.header.segment(kind);
    let sha256 = if image.header.has_segment_hash(kind) {
        image.header.segment_hashes.get(hash_index).copied()
    } else {
        None
    };
    NsoSegmentInspect {
        file_offset: seg.file_offset,
        memory_offset: seg.memory_offset,
        decompressed_size: seg.decompressed_size,
        stored_size: image.header.stored_size(kind),
        compressed: image.header.is_segment_compressed(kind),
        sha256,
    }
}

fn classify_service(name: &str, is_server: Option<bool>) -> ServiceInspectEntry {
    let catalog = hos_catalog::lookup_service(name);
    ServiceInspectEntry {
        name: name.to_owned(),
        is_server,
        root_interface: catalog.map(|entry| entry.root_interface),
        tipc_interface: catalog.and_then(|entry| entry.tipc_interface),
        status: service_status(name),
    }
}

/// Deterministically scans printable ASCII runs in `.rodata` for exact matches in `hos_catalog`.
///
/// Using full printable runs (`0x20..=0x7E`) prevents false positives from substrings inside longer
/// sentences (e.g. `"set"` inside `"Please set mode"`), while matching NUL-terminated service
/// literals such as `"fsp-srv\0"` or `"sm:\0"`.
fn scan_rodata_services(rodata: &[u8]) -> Vec<ServiceInspectEntry> {
    let mut found: BTreeSet<&'static str> = BTreeSet::new();
    let mut run_start: Option<usize> = None;

    for (idx, &byte) in rodata.iter().enumerate() {
        if is_ascii_printable(byte) {
            if run_start.is_none() {
                run_start = Some(idx);
            }
        } else if let Some(start) = run_start.take() {
            record_catalog_match(rodata, start, idx, &mut found);
        }
    }
    if let Some(start) = run_start {
        record_catalog_match(rodata, start, rodata.len(), &mut found);
    }

    found
        .into_iter()
        .map(|name| classify_service(name, None))
        .collect()
}

const fn is_ascii_printable(byte: u8) -> bool {
    byte >= 0x20 && byte <= 0x7E
}

fn record_catalog_match(
    rodata: &[u8],
    start: usize,
    end: usize,
    found: &mut BTreeSet<&'static str>,
) {
    if let Some(slice) = rodata.get(start..end)
        && let Ok(text) = std::str::from_utf8(slice)
        && let Some(entry) = hos_catalog::lookup_service(text)
    {
        let _ = found.insert(entry.name);
    }
}

const fn status_str(status: ServiceSupportStatus) -> &'static str {
    match status {
        ServiceSupportStatus::Implemented => "implemented",
        ServiceSupportStatus::StubOk => "stub_ok",
        ServiceSupportStatus::Unimplemented => "unimplemented",
        ServiceSupportStatus::Unknown => "unknown",
    }
}

const fn address_space_str(kind: AddressSpaceKind) -> &'static str {
    match kind {
        AddressSpaceKind::Bit32 => "Bit32",
        AddressSpaceKind::Bit64Deprecated => "Bit64Deprecated",
        AddressSpaceKind::Bit32WithoutAlias => "Bit32WithoutAlias",
        AddressSpaceKind::Bit64 => "Bit64",
    }
}

const fn acid_layout_str(layout: AcidLayout) -> &'static str {
    match layout {
        AcidLayout::Switch1 => "Switch1",
        AcidLayout::Switch2Extended => "Switch2Extended",
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Formats an [`InspectReport`] as deterministic human-readable text.
pub(crate) fn format_report_text(report: &InspectReport) -> String {
    let mut out = String::new();
    match report {
        InspectReport::Npdm(npdm) => {
            let _ = writeln!(out, "format: npdm");
            let _ = writeln!(out, "title_id: 0x{:016x}", npdm.title_id);
            let _ = writeln!(out, "title_name: {}", npdm.title_name);
            let _ = writeln!(out, "is_64_bit: {}", npdm.is_64_bit);
            let _ = writeln!(
                out,
                "address_space: {} ({}-bit)",
                address_space_str(npdm.address_space_kind),
                npdm.address_space_kind.bits()
            );
            let _ = writeln!(out, "acid_layout: {}", acid_layout_str(npdm.acid_layout));
            let _ = writeln!(
                out,
                "main_thread: priority={} core={} stack_size=0x{:x}",
                npdm.main_thread_priority,
                npdm.main_thread_core_number,
                npdm.main_thread_stack_size
            );
            let _ = writeln!(
                out,
                "system_resource_size: 0x{:x}",
                npdm.system_resource_size
            );
            let _ = writeln!(out, "handle_table_size: {}", npdm.handle_table_size);
            write_services_text(&mut out, &npdm.services);
        }
        InspectReport::Nro(nro) => {
            let _ = writeln!(out, "format: nro0");
            let _ = writeln!(out, "size: 0x{:x}", nro.size);
            let _ = writeln!(out, "build_id: {}", hex_encode(&nro.build_id));
            let _ = writeln!(out, "segments:");
            let _ = writeln!(
                out,
                "  .text: file_offset=0x{:x} size=0x{:x}",
                nro.text.file_offset, nro.text.size
            );
            let _ = writeln!(
                out,
                "  .ro: file_offset=0x{:x} size=0x{:x}",
                nro.ro.file_offset, nro.ro.size
            );
            let _ = writeln!(
                out,
                "  .data: file_offset=0x{:x} size=0x{:x}",
                nro.data.file_offset, nro.data.size
            );
            let _ = writeln!(out, "  .bss: size=0x{:x}", nro.bss_size);
            if let Some(mod0) = nro.mod0 {
                let _ = writeln!(
                    out,
                    "mod0: dynamic=0x{:x} bss=0x{:x}..0x{:x} eh_frame_hdr=0x{:x}..0x{:x} runtime_module=0x{:x}",
                    mod0.dynamic_offset,
                    mod0.bss_start_offset,
                    mod0.bss_end_offset,
                    mod0.eh_frame_hdr_start_offset,
                    mod0.eh_frame_hdr_end_offset,
                    mod0.runtime_module_offset
                );
            } else {
                let _ = writeln!(out, "mod0: none");
            }
            let _ = writeln!(
                out,
                "heuristic_static_rodata_scan: {}",
                nro.heuristic_static_rodata_scan
            );
            write_services_text(&mut out, &nro.services);
        }
        InspectReport::Nso(nso) => {
            let _ = writeln!(out, "format: nso0");
            let _ = writeln!(out, "version: {}", nso.version);
            let _ = writeln!(out, "flags: 0x{:08x}", nso.flags);
            let _ = writeln!(out, "zbic_compressed: {}", nso.zbic_compressed);
            let _ = writeln!(out, "module_id: {}", hex_encode(&nso.module_id));
            let _ = writeln!(out, "segments:");
            write_nso_seg_text(&mut out, ".text", &nso.text);
            write_nso_seg_text(&mut out, ".ro", &nso.ro);
            write_nso_seg_text(&mut out, ".data", &nso.data);
            let _ = writeln!(out, "  .bss: size=0x{:x}", nso.bss_size);
            let _ = writeln!(
                out,
                "heuristic_static_rodata_scan: {}",
                nso.heuristic_static_rodata_scan
            );
            write_services_text(&mut out, &nso.services);
        }
    }
    out
}

fn write_nso_seg_text(out: &mut String, label: &str, seg: &NsoSegmentInspect) {
    let _ = write!(
        out,
        "  {label}: file_offset=0x{:x} mem_offset=0x{:x} decompressed_size=0x{:x} stored_size=0x{:x} compressed={}",
        seg.file_offset, seg.memory_offset, seg.decompressed_size, seg.stored_size, seg.compressed
    );
    if let Some(hash) = seg.sha256 {
        let _ = write!(out, " sha256={}", hex_encode(&hash));
    }
    out.push('\n');
}

fn write_services_text(out: &mut String, services: &[ServiceInspectEntry]) {
    let (mut implemented, mut stub_ok, mut unimplemented, mut unknown) =
        (0usize, 0usize, 0usize, 0usize);
    for svc in services {
        match svc.status {
            ServiceSupportStatus::Implemented => implemented = implemented.saturating_add(1),
            ServiceSupportStatus::StubOk => stub_ok = stub_ok.saturating_add(1),
            ServiceSupportStatus::Unimplemented => unimplemented = unimplemented.saturating_add(1),
            ServiceSupportStatus::Unknown => unknown = unknown.saturating_add(1),
        }
    }
    let _ = writeln!(
        out,
        "services: total={} implemented={implemented} stub_ok={stub_ok} unimplemented={unimplemented} unknown={unknown}",
        services.len()
    );
    for svc in services {
        let _ = write!(out, "  - {}", svc.name);
        if let Some(is_server) = svc.is_server {
            let role = if is_server { "server" } else { "client" };
            let _ = write!(out, " role={role}");
        }
        let _ = write!(out, " status={}", status_str(svc.status));
        if let Some(iface) = svc.root_interface {
            let _ = write!(out, " interface={iface}");
        }
        if let Some(tipc) = svc.tipc_interface {
            let _ = write!(out, " tipc={tipc}");
        }
        out.push('\n');
    }
}

/// Formats an [`InspectReport`] as deterministic compact JSON terminated by `\n`.
pub(crate) fn format_report_json(report: &InspectReport) -> String {
    let mut out = String::new();
    out.push('{');
    match report {
        InspectReport::Npdm(npdm) => {
            let _ = write!(
                out,
                "\"format\":\"npdm\",\"title_id\":\"0x{:016x}\",\"title_name\":",
                npdm.title_id
            );
            write_json_str(&mut out, &npdm.title_name);
            let _ = write!(
                out,
                ",\"is_64_bit\":{},\"address_space\":\"{}\",\"address_space_bits\":{},\"acid_layout\":\"{}\",\"main_thread_priority\":{},\"main_thread_core\":{},\"main_thread_stack_size\":{},\"system_resource_size\":{},\"handle_table_size\":{},\"heuristic_static_rodata_scan\":false,\"services\":",
                npdm.is_64_bit,
                address_space_str(npdm.address_space_kind),
                npdm.address_space_kind.bits(),
                acid_layout_str(npdm.acid_layout),
                npdm.main_thread_priority,
                npdm.main_thread_core_number,
                npdm.main_thread_stack_size,
                npdm.system_resource_size,
                npdm.handle_table_size
            );
            write_services_json(&mut out, &npdm.services);
        }
        InspectReport::Nro(nro) => {
            let _ = write!(
                out,
                "\"format\":\"nro0\",\"size\":{},\"build_id\":\"{}\",\"segments\":{{\"text\":{{\"file_offset\":{},\"size\":{}}},\"ro\":{{\"file_offset\":{},\"size\":{}}},\"data\":{{\"file_offset\":{},\"size\":{}}},\"bss_size\":{}}},\"mod0\":",
                nro.size,
                hex_encode(&nro.build_id),
                nro.text.file_offset,
                nro.text.size,
                nro.ro.file_offset,
                nro.ro.size,
                nro.data.file_offset,
                nro.data.size,
                nro.bss_size
            );
            if let Some(mod0) = nro.mod0 {
                let _ = write!(
                    out,
                    "{{\"dynamic_offset\":{},\"bss_start_offset\":{},\"bss_end_offset\":{},\"eh_frame_hdr_start_offset\":{},\"eh_frame_hdr_end_offset\":{},\"runtime_module_offset\":{}}}",
                    mod0.dynamic_offset,
                    mod0.bss_start_offset,
                    mod0.bss_end_offset,
                    mod0.eh_frame_hdr_start_offset,
                    mod0.eh_frame_hdr_end_offset,
                    mod0.runtime_module_offset
                );
            } else {
                out.push_str("null");
            }
            let _ = write!(
                out,
                ",\"heuristic_static_rodata_scan\":{},\"services\":",
                nro.heuristic_static_rodata_scan
            );
            write_services_json(&mut out, &nro.services);
        }
        InspectReport::Nso(nso) => {
            let _ = write!(
                out,
                "\"format\":\"nso0\",\"version\":{},\"flags\":{},\"zbic_compressed\":{},\"module_id\":\"{}\",\"segments\":{{\"text\":",
                nso.version,
                nso.flags,
                nso.zbic_compressed,
                hex_encode(&nso.module_id)
            );
            write_nso_seg_json(&mut out, &nso.text);
            out.push_str(",\"ro\":");
            write_nso_seg_json(&mut out, &nso.ro);
            out.push_str(",\"data\":");
            write_nso_seg_json(&mut out, &nso.data);
            let _ = write!(
                out,
                ",\"bss_size\":{}}},\"heuristic_static_rodata_scan\":{},\"services\":",
                nso.bss_size, nso.heuristic_static_rodata_scan
            );
            write_services_json(&mut out, &nso.services);
        }
    }
    out.push_str("}\n");
    out
}

fn write_nso_seg_json(out: &mut String, seg: &NsoSegmentInspect) {
    let _ = write!(
        out,
        "{{\"file_offset\":{},\"memory_offset\":{},\"decompressed_size\":{},\"stored_size\":{},\"compressed\":{},\"sha256\":",
        seg.file_offset, seg.memory_offset, seg.decompressed_size, seg.stored_size, seg.compressed
    );
    if let Some(hash) = seg.sha256 {
        let _ = write!(out, "\"{}\"", hex_encode(&hash));
    } else {
        out.push_str("null");
    }
    out.push('}');
}

fn write_services_json(out: &mut String, services: &[ServiceInspectEntry]) {
    out.push('[');
    for (idx, svc) in services.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        write_json_str(out, &svc.name);
        out.push_str(",\"is_server\":");
        match svc.is_server {
            Some(true) => out.push_str("true"),
            Some(false) => out.push_str("false"),
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"status\":\"{}\",\"root_interface\":",
            status_str(svc.status)
        );
        write_json_opt_str(out, svc.root_interface);
        out.push_str(",\"tipc_interface\":");
        write_json_opt_str(out, svc.tipc_interface);
        out.push('}');
    }
    out.push(']');
}

fn write_json_opt_str(out: &mut String, value: Option<&str>) {
    if let Some(s) = value {
        write_json_str(out, s);
    } else {
        out.push_str("null");
    }
}

fn write_json_str(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "synthetic binary builders and assertions in unit tests"
)]
pub(crate) mod tests {
    use std::env;
    use std::fs;
    use std::io::{self, Write};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_hos::loader::npdm::{
        ACI0_HEADER_SIZE, ACID_BODY_OFFSET_SWITCH1, ACID_BODY_OFFSET_SWITCH2, ACID_HEADER_SIZE,
        NPDM_HEADER_SIZE,
    };
    use viberden_hos::loader::{AcidLayout, LoaderError, Mod0Header, NSO_HEADER_SIZE, NroSegment};
    use viberden_hos::memory_types::AddressSpaceKind;
    use viberden_hos::services::ServiceSupportStatus;

    use crate::args::InspectArgs;

    use super::{
        InspectError, InspectReport, MAX_INSPECT_RODATA_BYTES, ServiceInspectEntry,
        check_rodata_decompressed_limit, format_report_json, format_report_text, inspect_bytes,
        read_bounded_inspect_file, run_inspect, write_json_str,
    };

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(label: &str, bytes: &[u8]) -> Self {
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "viberden-inspect-test-{}-{seq}-{label}.bin",
                std::process::id()
            ));
            fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("write failed"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn write_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    fn encode_sac(entries: &[(bool, &str)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(is_server, name) in entries {
            let len_m1 = u8::try_from(name.len() - 1).unwrap();
            let ctrl = (if is_server { 0x80 } else { 0 }) | len_m1;
            out.push(ctrl);
            out.extend_from_slice(name.as_bytes());
        }
        out
    }

    fn build_npdm(
        acid_body_offset: usize,
        sac_entries: &[(bool, &str)],
        flags: u8,
        title_name: &str,
        title_id: u64,
    ) -> Vec<u8> {
        let sac_bytes = encode_sac(sac_entries);
        let aci_offset = NPDM_HEADER_SIZE;
        let fah_offset = ACI0_HEADER_SIZE;
        let fah_size = 0x10;
        let sac_offset = fah_offset + fah_size;
        let kac_offset = (sac_offset + sac_bytes.len() + 3) & !3;
        let aci_len = kac_offset;
        let acid_offset = (aci_offset + aci_len + 0xF) & !0xF;
        let signed_len = acid_body_offset + ACID_HEADER_SIZE + 0x20;
        let mut buf = vec![0u8; acid_offset + signed_len];

        buf[0x00..0x04].copy_from_slice(b"META");
        buf[0x0C] = flags;
        buf[0x0E] = 44;
        buf[0x0F] = 1;
        write_u32(&mut buf, 0x14, 0x20_0000);
        write_u32(&mut buf, 0x1C, 0x10_0000);
        buf[0x20..0x20 + title_name.len()].copy_from_slice(title_name.as_bytes());
        write_u32(&mut buf, 0x70, u32::try_from(aci_offset).unwrap());
        write_u32(&mut buf, 0x74, u32::try_from(aci_len).unwrap());
        write_u32(&mut buf, 0x78, u32::try_from(acid_offset).unwrap());
        write_u32(&mut buf, 0x7C, u32::try_from(signed_len).unwrap());

        buf[aci_offset..aci_offset + 4].copy_from_slice(b"ACI0");
        write_u64(&mut buf, aci_offset + 0x10, title_id);
        write_u32(
            &mut buf,
            aci_offset + 0x20,
            u32::try_from(fah_offset).unwrap(),
        );
        write_u32(
            &mut buf,
            aci_offset + 0x24,
            u32::try_from(fah_size).unwrap(),
        );
        write_u32(
            &mut buf,
            aci_offset + 0x28,
            u32::try_from(sac_offset).unwrap(),
        );
        write_u32(
            &mut buf,
            aci_offset + 0x2C,
            u32::try_from(sac_bytes.len()).unwrap(),
        );
        write_u32(
            &mut buf,
            aci_offset + 0x30,
            u32::try_from(kac_offset).unwrap(),
        );
        write_u32(&mut buf, aci_offset + 0x34, 0);
        buf[aci_offset + sac_offset..aci_offset + sac_offset + sac_bytes.len()]
            .copy_from_slice(&sac_bytes);

        let b = acid_offset + acid_body_offset;
        buf[b..b + 4].copy_from_slice(b"ACID");
        write_u64(&mut buf, b + 0x10, title_id & !0xFFFF);
        write_u64(&mut buf, b + 0x18, title_id | 0xFFFF);
        buf
    }

    fn build_nro(with_mod0: bool, rodata: &[u8]) -> Vec<u8> {
        let text_size: u32 = 0x1000;
        let ro_size: u32 = if rodata.is_empty() { 0 } else { 0x1000 };
        let data_size: u32 = 0x1000;
        let bss_size: u32 = 0x2000;
        let ro_off = text_size;
        let data_off = ro_off + ro_size;
        let total = data_off + data_size;

        let mut buf = vec![0u8; total as usize];
        write_u32(&mut buf, 0x00, 0x1400_0020);
        write_u32(&mut buf, 0x04, if with_mod0 { 0x80 } else { 0 });
        buf[0x10..0x14].copy_from_slice(b"NRO0");
        write_u32(&mut buf, 0x18, total);
        write_u32(&mut buf, 0x20, 0);
        write_u32(&mut buf, 0x24, text_size);
        write_u32(&mut buf, 0x28, ro_off);
        write_u32(&mut buf, 0x2C, ro_size);
        write_u32(&mut buf, 0x30, data_off);
        write_u32(&mut buf, 0x34, data_size);
        write_u32(&mut buf, 0x38, bss_size);
        for (i, b) in buf[0x40..0x60].iter_mut().enumerate() {
            *b = u8::try_from(0xA0 + i).unwrap();
        }
        if with_mod0 {
            let m = 0x80usize;
            buf[m..m + 4].copy_from_slice(b"MOD0");
            write_u32(&mut buf, m + 0x04, 0x200);
            write_u32(&mut buf, m + 0x08, 0x3000);
            write_u32(&mut buf, m + 0x0C, 0x5000);
            write_u32(&mut buf, m + 0x10, 0x100);
            write_u32(&mut buf, m + 0x14, 0x180);
            write_u32(&mut buf, m + 0x18, 0x3000);
        }
        if !rodata.is_empty() {
            let r = ro_off as usize;
            buf[r..r + rodata.len()].copy_from_slice(rodata);
        }
        buf
    }

    fn build_nso(flags: u32, segs: [(&[u8], u32); 3], bss_size: u32) -> Vec<u8> {
        let (text_stored, text_decomp) = segs[0];
        let (ro_stored, ro_decomp) = segs[1];
        let (data_stored, data_decomp) = segs[2];

        let text_off = NSO_HEADER_SIZE;
        let ro_off = text_off + text_stored.len();
        let data_off = ro_off + ro_stored.len();
        let total = data_off + data_stored.len();

        let mut buf = vec![0u8; total];
        buf[0x00..0x04].copy_from_slice(b"NSO0");
        write_u32(&mut buf, 0x04, 1);
        write_u32(&mut buf, 0x0C, flags);

        write_u32(&mut buf, 0x10, u32::try_from(text_off).unwrap());
        write_u32(&mut buf, 0x14, 0x0000);
        write_u32(&mut buf, 0x18, text_decomp);
        write_u32(&mut buf, 0x1C, 0x1000);
        write_u32(&mut buf, 0x20, u32::try_from(ro_off).unwrap());
        write_u32(&mut buf, 0x24, 0x2000);
        write_u32(&mut buf, 0x28, ro_decomp);
        write_u32(&mut buf, 0x2C, 0x1000);
        write_u32(&mut buf, 0x30, u32::try_from(data_off).unwrap());
        write_u32(&mut buf, 0x34, 0x4000);
        write_u32(&mut buf, 0x38, data_decomp);
        write_u32(&mut buf, 0x3C, bss_size);

        for (i, b) in buf[0x40..0x60].iter_mut().enumerate() {
            *b = u8::try_from(0x50 + i).unwrap();
        }
        write_u32(&mut buf, 0x60, u32::try_from(text_stored.len()).unwrap());
        write_u32(&mut buf, 0x64, u32::try_from(ro_stored.len()).unwrap());
        write_u32(&mut buf, 0x68, u32::try_from(data_stored.len()).unwrap());

        for (seg_idx, base) in [0xA0usize, 0xC0, 0xE0].into_iter().enumerate() {
            let fill = u8::try_from(0x11 * (seg_idx + 1)).unwrap();
            buf[base..base + 32].fill(fill);
        }

        buf[text_off..text_off + text_stored.len()].copy_from_slice(text_stored);
        buf[ro_off..ro_off + ro_stored.len()].copy_from_slice(ro_stored);
        buf[data_off..data_off + data_stored.len()].copy_from_slice(data_stored);
        buf
    }

    #[test]
    fn inspect_switch1_npdm_classifies_sac_and_formats_text_and_json() {
        let sac = [
            (false, "sm:"),
            (false, "fsp-srv"),
            (true, "spsm"),
            (false, "custom:x"),
        ];
        let sw1_bytes = build_npdm(
            ACID_BODY_OFFSET_SWITCH1,
            &sac,
            0x07,
            "nxdiag",
            0x0100_0000_0001_0000,
        );
        let report = inspect_bytes(&sw1_bytes).unwrap();
        let InspectReport::Npdm(npdm) = &report else {
            panic!("expected Npdm report");
        };
        assert_eq!(npdm.title_id, 0x0100_0000_0001_0000);
        assert_eq!(npdm.title_name, "nxdiag");
        assert!(npdm.is_64_bit);
        assert_eq!(npdm.address_space_kind, AddressSpaceKind::Bit64);
        assert_eq!(npdm.acid_layout, AcidLayout::Switch1);
        assert_eq!(npdm.main_thread_priority, 44);
        assert_eq!(npdm.main_thread_core_number, 1);
        assert_eq!(npdm.main_thread_stack_size, 0x10_0000);
        assert_eq!(npdm.system_resource_size, 0x20_0000);
        assert_eq!(npdm.handle_table_size, 1024);
        assert_eq!(
            npdm.services,
            vec![
                ServiceInspectEntry {
                    name: String::from("sm:"),
                    is_server: Some(false),
                    root_interface: Some("sm::IUserInterface"),
                    tipc_interface: Some("sm::IUserInterface::tipc"),
                    status: ServiceSupportStatus::Implemented,
                },
                ServiceInspectEntry {
                    name: String::from("fsp-srv"),
                    is_server: Some(false),
                    root_interface: Some("fsp-srv::IFileSystemProxy"),
                    tipc_interface: None,
                    status: ServiceSupportStatus::Implemented,
                },
                ServiceInspectEntry {
                    name: String::from("spsm"),
                    is_server: Some(true),
                    root_interface: Some("spsm::IPowerStateInterface"),
                    tipc_interface: None,
                    status: ServiceSupportStatus::Unimplemented,
                },
                ServiceInspectEntry {
                    name: String::from("custom:x"),
                    is_server: Some(false),
                    root_interface: None,
                    tipc_interface: None,
                    status: ServiceSupportStatus::Unknown,
                },
            ]
        );

        let text = format_report_text(&report);
        assert!(text.contains("format: npdm\n"));
        assert!(text.contains("title_id: 0x0100000000010000\n"));
        assert!(text.contains("title_name: nxdiag\n"));
        assert!(text.contains("is_64_bit: true\n"));
        assert!(text.contains("address_space: Bit64 (39-bit)\n"));
        assert!(text.contains("acid_layout: Switch1\n"));
        assert!(text.contains("main_thread: priority=44 core=1 stack_size=0x100000\n"));
        assert!(text.contains("system_resource_size: 0x200000\n"));
        assert!(text.contains("handle_table_size: 1024\n"));
        assert!(
            text.contains("services: total=4 implemented=2 stub_ok=0 unimplemented=1 unknown=1\n")
        );
        assert!(text.contains(
            "  - sm: role=client status=implemented interface=sm::IUserInterface tipc=sm::IUserInterface::tipc\n"
        ));
        assert!(text.contains(
            "  - spsm role=server status=unimplemented interface=spsm::IPowerStateInterface\n"
        ));
        assert!(text.contains("  - custom:x role=client status=unknown\n"));

        let json = format_report_json(&report);
        assert!(json.starts_with("{\"format\":\"npdm\","));
        assert!(json.ends_with("}\n"));
        assert!(json.contains("\"title_id\":\"0x0100000000010000\""));
        assert!(json.contains("\"title_name\":\"nxdiag\""));
        assert!(json.contains("\"address_space\":\"Bit64\",\"address_space_bits\":39"));
        assert!(json.contains("\"acid_layout\":\"Switch1\""));
        assert!(json.contains("\"heuristic_static_rodata_scan\":false"));
        assert!(json.contains("\"is_server\":true,\"status\":\"unimplemented\""));
        assert!(json.contains("\"name\":\"custom:x\",\"is_server\":false,\"status\":\"unknown\",\"root_interface\":null,\"tipc_interface\":null"));
    }

    #[test]
    fn inspect_switch2_npdm_and_all_address_spaces_and_stub_ok_formatting() {
        let sw2_bytes = build_npdm(
            ACID_BODY_OFFSET_SWITCH2,
            &[(false, "nvdrv")],
            0x07,
            "nx2app",
            0x0400_A3A0_1EE4_C000,
        );
        let sw2_report = inspect_bytes(&sw2_bytes).unwrap();
        let InspectReport::Npdm(sw2) = &sw2_report else {
            panic!("expected Switch 2 Npdm report");
        };
        assert_eq!(sw2.acid_layout, AcidLayout::Switch2Extended);
        assert_eq!(sw2.title_id, 0x0400_A3A0_1EE4_C000);
        assert!(format_report_text(&sw2_report).contains("acid_layout: Switch2Extended\n"));
        assert!(format_report_json(&sw2_report).contains("\"acid_layout\":\"Switch2Extended\""));

        // Verify all AddressSpaceKind labels and ServiceSupportStatus::StubOk rendering.
        for (flags, expected_label, expected_bits) in [
            (0x00u8, "Bit32", 32u8),
            (0x03u8, "Bit64Deprecated", 36u8),
            (0x04u8, "Bit32WithoutAlias", 32u8),
        ] {
            let bytes = build_npdm(ACID_BODY_OFFSET_SWITCH1, &[], flags, "as", 1);
            let rep = inspect_bytes(&bytes).unwrap();
            assert!(format_report_text(&rep).contains(&format!(
                "address_space: {expected_label} ({expected_bits}-bit)\n"
            )));
            assert!(format_report_json(&rep).contains(&format!(
                "\"address_space\":\"{expected_label}\",\"address_space_bits\":{expected_bits}"
            )));
        }

        let mut stub_npdm = sw2.clone();
        stub_npdm.services = vec![ServiceInspectEntry {
            name: String::from("stub:svc"),
            is_server: Some(false),
            root_interface: None,
            tipc_interface: None,
            status: ServiceSupportStatus::StubOk,
        }];
        let stub_rep = InspectReport::Npdm(stub_npdm);
        assert!(
            format_report_text(&stub_rep)
                .contains("services: total=1 implemented=0 stub_ok=1 unimplemented=0 unknown=0\n")
        );
        assert!(format_report_text(&stub_rep).contains("status=stub_ok\n"));
        assert!(format_report_json(&stub_rep).contains("\"status\":\"stub_ok\""));
    }

    #[test]
    fn inspect_nro_extracts_segments_mod0_and_scans_rodata_deterministically() {
        // Includes duplicate service strings, sentence containing "set" (must NOT match),
        // and a service string at the very end of the non-zero payload.
        let rodata = b"\0fsp-srv\0Please set value\0spsm\0fsp-srv\0sm:\0";
        let bytes = build_nro(true, rodata);
        let report = inspect_bytes(&bytes).unwrap();
        let InspectReport::Nro(nro) = &report else {
            panic!("expected Nro report");
        };
        assert_eq!(nro.size, 0x3000);
        assert_eq!(
            nro.text,
            NroSegment {
                file_offset: 0,
                size: 0x1000
            }
        );
        assert_eq!(
            nro.ro,
            NroSegment {
                file_offset: 0x1000,
                size: 0x1000
            }
        );
        assert_eq!(
            nro.data,
            NroSegment {
                file_offset: 0x2000,
                size: 0x1000
            }
        );
        assert_eq!(nro.bss_size, 0x2000);
        assert_eq!(nro.build_id[0], 0xA0);
        assert_eq!(nro.build_id[31], 0xBF);
        assert!(nro.heuristic_static_rodata_scan);
        assert_eq!(
            nro.mod0,
            Some(Mod0Header {
                dynamic_offset: 0x200,
                bss_start_offset: 0x3000,
                bss_end_offset: 0x5000,
                eh_frame_hdr_start_offset: 0x100,
                eh_frame_hdr_end_offset: 0x180,
                runtime_module_offset: 0x3000,
            })
        );
        // Sorted, deduplicated, and no false positive for "set".
        let names: Vec<&str> = nro.services.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["fsp-srv", "sm:", "spsm"]);
        assert!(nro.services.iter().all(|s| s.is_server.is_none()));

        let text = format_report_text(&report);
        assert!(text.contains("format: nro0\n"));
        assert!(text.contains("heuristic_static_rodata_scan: true\n"));
        assert!(text.contains("mod0: dynamic=0x200 bss=0x3000..0x5000"));
        assert!(
            text.contains("services: total=3 implemented=2 stub_ok=0 unimplemented=1 unknown=0\n")
        );

        let json = format_report_json(&report);
        assert!(json.starts_with("{\"format\":\"nro0\","));
        assert!(json.contains("\"heuristic_static_rodata_scan\":true"));
        assert!(json.contains("\"mod0\":{\"dynamic_offset\":512,"));
        // Exact 3-entry JSON array verifies comma placement for idx == 0, 1, 2.
        assert!(json.contains(
            "\"services\":[{\"name\":\"fsp-srv\",\"is_server\":null,\"status\":\"implemented\",\"root_interface\":\"fsp-srv::IFileSystemProxy\",\"tipc_interface\":null},{\"name\":\"sm:\",\"is_server\":null,\"status\":\"implemented\",\"root_interface\":\"sm::IUserInterface\",\"tipc_interface\":\"sm::IUserInterface::tipc\"},{\"name\":\"spsm\",\"is_server\":null,\"status\":\"unimplemented\",\"root_interface\":\"spsm::IPowerStateInterface\",\"tipc_interface\":null}]"
        ));

        // NRO without MOD0 and without .rodata (including ro.file_offset past EOF when ro.size == 0).
        let mut bare = build_nro(false, b"");
        write_u32(&mut bare, 0x28, 0x1_0000);
        let bare_report = inspect_bytes(&bare).unwrap();
        let InspectReport::Nro(bare_nro) = &bare_report else {
            panic!("expected bare Nro report");
        };
        assert_eq!(bare_nro.mod0, None);
        assert_eq!(bare_nro.services, Vec::new());
        assert!(format_report_text(&bare_report).contains("mod0: none\n"));
        assert!(format_report_json(&bare_report).contains("\"mod0\":null"));

        // Printable ASCII boundary checks: 0x1F and 0x7F delimit strings, whereas 0x20 (' ')
        // and 0x7E ('~') stay part of a printable run (preventing false positive matches).
        let boundary_ro = b"\x1fhid\x7fset~\x00set \x00";
        let boundary_img = build_nro(false, boundary_ro);
        let InspectReport::Nro(b_nro) = inspect_bytes(&boundary_img).unwrap() else {
            panic!("expected boundary Nro report");
        };
        let b_names: Vec<&str> = b_nro.services.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(b_names, vec!["hid"]);
    }

    #[test]
    fn inspect_nso_uncompressed_and_lz4_compressed_rodata() {
        // Uncompressed NSO with SHA-256 hash flags on all 3 segments and service at end of rodata.
        let ro_raw = b"\0hid\0time:u";
        let uncompressed = build_nso(
            (1 << 3) | (1 << 4) | (1 << 5),
            [
                (b"TEXT", 4),
                (ro_raw, u32::try_from(ro_raw.len()).unwrap()),
                (b"DATA", 4),
            ],
            0x3000,
        );
        let report = inspect_bytes(&uncompressed).unwrap();
        let InspectReport::Nso(nso) = &report else {
            panic!("expected Nso report");
        };
        assert_eq!(nso.version, 1);
        assert_eq!(nso.flags, (1 << 3) | (1 << 4) | (1 << 5));
        assert!(!nso.zbic_compressed);
        assert!(!nso.ro.compressed);
        assert_eq!(nso.text.sha256, Some([0x11; 32]));
        assert_eq!(nso.ro.sha256, Some([0x22; 32]));
        assert_eq!(nso.data.sha256, Some([0x33; 32]));
        assert_eq!(nso.bss_size, 0x3000);
        assert!(nso.heuristic_static_rodata_scan);
        let names: Vec<&str> = nso.services.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["hid", "time:u"]);

        let text = format_report_text(&report);
        assert!(text.contains("format: nso0\n"));
        assert!(text.contains("zbic_compressed: false\n"));
        assert!(text.contains("heuristic_static_rodata_scan: true\n"));
        assert!(text.contains(&format!("sha256={}", "22".repeat(32))));

        let json = format_report_json(&report);
        assert!(json.starts_with("{\"format\":\"nso0\","));
        assert!(json.contains("\"heuristic_static_rodata_scan\":true"));
        assert!(json.contains(&format!("\"sha256\":\"{}\"", "22".repeat(32))));

        // LZ4-compressed .rodata (11 literal bytes: "\0fsp-srv\0sm:" -> token 0xC0 + 12 bytes).
        let ro_plain = b"\0fsp-srv\0sm:";
        let mut ro_lz4 = vec![0xC0u8];
        ro_lz4.extend_from_slice(ro_plain);
        let compressed = build_nso(
            1 << 1, // .ro compressed, no hashes
            [
                (b"TEXT", 4),
                (&ro_lz4, u32::try_from(ro_plain.len()).unwrap()),
                (b"DATA", 4),
            ],
            0x1000,
        );
        let lz4_report = inspect_bytes(&compressed).unwrap();
        let InspectReport::Nso(lz4_nso) = &lz4_report else {
            panic!("expected LZ4 Nso report");
        };
        assert!(lz4_nso.ro.compressed);
        assert_eq!(lz4_nso.ro.stored_size, u32::try_from(ro_lz4.len()).unwrap());
        assert_eq!(
            lz4_nso.ro.decompressed_size,
            u32::try_from(ro_plain.len()).unwrap()
        );
        assert_eq!(lz4_nso.ro.sha256, None);
        let lz4_names: Vec<&str> = lz4_nso.services.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(lz4_names, vec!["fsp-srv", "sm:"]);
        assert!(format_report_json(&lz4_report).contains("\"sha256\":null"));
    }

    #[test]
    fn inspect_rejects_truncated_unknown_magic_and_corrupt_binaries_fail_closed() {
        assert_eq!(
            inspect_bytes(b""),
            Err(InspectError::Truncated {
                needed: 4,
                actual: 0
            })
        );
        assert_eq!(
            inspect_bytes(b"MET"),
            Err(InspectError::Truncated {
                needed: 4,
                actual: 3
            })
        );
        assert_eq!(
            inspect_bytes(b"XXXX"),
            Err(InspectError::UnknownMagic { head: *b"XXXX" })
        );
        assert_eq!(
            inspect_bytes(&[0xABu8; 32]),
            Err(InspectError::UnknownMagic { head: [0xAB; 4] })
        );

        // Truncated META / NSO0 / NRO0 fail closed with Loader(Truncated).
        assert!(matches!(
            inspect_bytes(b"METAshort"),
            Err(InspectError::Loader(LoaderError::Truncated { .. }))
        ));
        assert!(matches!(
            inspect_bytes(b"NSO0short"),
            Err(InspectError::Loader(LoaderError::Truncated { .. }))
        ));
        let mut short_nro = vec![0u8; 0x20];
        short_nro[0x10..0x14].copy_from_slice(b"NRO0");
        assert!(matches!(
            inspect_bytes(&short_nro),
            Err(InspectError::Loader(LoaderError::Truncated { .. }))
        ));

        // Corrupt LZ4 in NSO .rodata fails closed.
        let bad_lz4 = build_nso(1 << 1, [(b"TEXT", 4), (&[0x40, b'A'], 4), (b"DATA", 4)], 0);
        assert_eq!(
            inspect_bytes(&bad_lz4),
            Err(InspectError::Loader(LoaderError::Lz4Corrupt))
        );

        // Undecodable ZBIC-compressed NSO .rodata fails closed.
        let zbic = build_nso(
            (1 << 1) | (1 << 7),
            [(b"TEXT", 4), (&[0x10, b'A'], 1), (b"DATA", 4)],
            0,
        );
        let zbic_err = inspect_bytes(&zbic).unwrap_err();
        assert_eq!(zbic_err, InspectError::Loader(LoaderError::ZbicCorrupt));

        // Oversized LZ4 `.rodata` (e.g. RLE bomb declaring u32::MAX) fails closed before allocating.
        let rle_bomb_ro: &[u8] = &[0x1F, b'A', 0x01, 0x00, 0xFF, 0xFF, 0x00];
        let huge_ro_nso = build_nso(1 << 1, [(b"TEXT", 4), (rle_bomb_ro, u32::MAX), (b"", 0)], 0);
        let huge_err = inspect_bytes(&huge_ro_nso).unwrap_err();
        assert_eq!(
            huge_err,
            InspectError::SegmentTooLarge {
                segment: ".ro",
                size: u32::MAX,
                limit: MAX_INSPECT_RODATA_BYTES,
            }
        );
        assert!(huge_err.to_string().contains("exceeds inspection limit"));
        assert!(std::error::Error::source(&huge_err).is_none());

        // Exact cap accepted; cap + 1 rejected.
        assert_eq!(
            check_rodata_decompressed_limit(MAX_INSPECT_RODATA_BYTES, MAX_INSPECT_RODATA_BYTES),
            Ok(())
        );
        assert_eq!(
            check_rodata_decompressed_limit(MAX_INSPECT_RODATA_BYTES + 1, MAX_INSPECT_RODATA_BYTES),
            Err(InspectError::SegmentTooLarge {
                segment: ".ro",
                size: MAX_INSPECT_RODATA_BYTES + 1,
                limit: MAX_INSPECT_RODATA_BYTES,
            })
        );

        // Display and Error::source coverage across all InspectError variants.
        let trunc_err = InspectError::Truncated {
            needed: 4,
            actual: 2,
        };
        assert!(
            trunc_err
                .to_string()
                .contains("needed at least 4 bytes, got 2")
        );
        assert!(std::error::Error::source(&trunc_err).is_none());

        let magic_err = InspectError::UnknownMagic { head: *b"ABCD" };
        assert!(magic_err.to_string().contains("41424344"));
        assert!(std::error::Error::source(&magic_err).is_none());

        assert!(zbic_err.to_string().contains("loader error:"));
        assert!(std::error::Error::source(&zbic_err).is_some());
    }

    #[test]
    fn run_inspect_reads_file_regardless_of_extension_and_handles_errors() {
        // File has `.bin` extension (not `.npdm`), proving auto-detection uses magic bytes only.
        let npdm_bytes = build_npdm(
            ACID_BODY_OFFSET_SWITCH1,
            &[(false, "apm")],
            0x07,
            "a\"b\\c\n\r\t\x01",
            0x0100_0000_0000_0042,
        );
        let tmp = TempFile::new("meta_as_bin", &npdm_bytes);

        let mut text_out = Vec::new();
        run_inspect(
            &InspectArgs {
                path: tmp.0.clone(),
                keys: None,
                json: false,
            },
            &mut text_out,
        )
        .unwrap();
        let text = String::from_utf8(text_out).unwrap();
        assert!(text.contains("format: npdm\n"));
        assert!(text.contains("apm role=client status=implemented"));

        let mut json_out = Vec::new();
        run_inspect(
            &InspectArgs {
                path: tmp.0.clone(),
                keys: None,
                json: true,
            },
            &mut json_out,
        )
        .unwrap();
        let json = String::from_utf8(json_out).unwrap();
        assert!(json.contains("\"title_name\":\"a\\\"b\\\\c\\n\\r\\t\\u0001\""));

        // Writer failure propagates as Err.
        let mut failing = FailingWriter;
        assert!(
            run_inspect(
                &InspectArgs {
                    path: tmp.0.clone(),
                    keys: None,
                    json: false,
                },
                &mut failing,
            )
            .is_err()
        );

        // Missing file propagates as Err.
        let missing = tmp.0.with_file_name("does-not-exist-viberden-inspect.bin");
        let mut sink = Vec::new();
        let err = run_inspect(
            &InspectArgs {
                path: missing,
                keys: None,
                json: false,
            },
            &mut sink,
        )
        .unwrap_err();
        assert!(err.contains("failed to read"));

        // Bounded file read: exact limit accepted, limit + 1 rejected fail-closed.
        let exact_cap = u64::try_from(npdm_bytes.len()).unwrap();
        let exact_bytes = read_bounded_inspect_file(&tmp.0, exact_cap).unwrap();
        assert_eq!(exact_bytes, npdm_bytes);
        let over_err = read_bounded_inspect_file(&tmp.0, exact_cap - 1).unwrap_err();
        assert!(over_err.contains("exceeds maximum inspect size"));

        // Explicit JSON escaping check including ASCII space 0x20 (must NOT be \u0020) and 0x1F.
        let mut escaped = String::new();
        write_json_str(&mut escaped, "ok \"\\\n\r\t\x1f");
        assert_eq!(escaped, "\"ok \\\"\\\\\\n\\r\\t\\u001f\"");
    }

    pub(crate) fn build_synthetic_pfs0(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut strtab = Vec::new();
        let mut name_offsets = Vec::with_capacity(files.len());
        for (name, _) in files {
            name_offsets.push(u32::try_from(strtab.len()).unwrap());
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
        }
        while strtab.len() % 0x20 != 0 {
            strtab.push(0);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"PFS0");
        out.extend_from_slice(&u32::try_from(files.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&u32::try_from(strtab.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        let mut data_off = 0_u64;
        for ((_, data), name_off) in files.iter().zip(name_offsets.iter()) {
            out.extend_from_slice(&data_off.to_le_bytes());
            out.extend_from_slice(&u64::try_from(data.len()).unwrap().to_le_bytes());
            out.extend_from_slice(&name_off.to_le_bytes());
            out.extend_from_slice(&0_u32.to_le_bytes());
            data_off += u64::try_from(data.len()).unwrap();
        }
        out.extend_from_slice(&strtab);
        for (_, data) in files {
            out.extend_from_slice(data);
        }
        out
    }

    pub(crate) fn build_synthetic_nocrypto_nsp(
        npdm: &[u8],
        main_nso: &[u8],
        romfs_payload: Option<&[u8]>,
        header_key: [u8; 32],
    ) -> Vec<u8> {
        build_synthetic_nocrypto_nsp_with_title_id(
            0x0100_0000_0000_0099,
            npdm,
            main_nso,
            romfs_payload,
            header_key,
        )
    }

    pub(crate) fn build_synthetic_nocrypto_nsp_with_title_id(
        title_id: u64,
        npdm: &[u8],
        main_nso: &[u8],
        romfs_payload: Option<&[u8]>,
        header_key: [u8; 32],
    ) -> Vec<u8> {
        use viberden_hos::container::crypto::NintendoAes128Xts;
        use viberden_hos::container::{NCA_HEADER_SIZE, NCA_MEDIA_UNIT_SIZE, NcaContentType};

        let exefs_pfs0 = build_synthetic_pfs0(&[("main.npdm", npdm), ("main", main_nso)]);
        let mu_size = usize::try_from(NCA_MEDIA_UNIT_SIZE).unwrap();
        let exefs_media_units = u32::try_from(exefs_pfs0.len().div_ceil(mu_size)).unwrap();
        let exefs_start_mu: u32 = 6; // 0xC00 / 0x200 = 6
        let exefs_end_mu = exefs_start_mu + exefs_media_units;

        let (romfs_start_mu, romfs_end_mu, romfs_len) = match romfs_payload {
            Some(r) => {
                let mu = u32::try_from(r.len().div_ceil(mu_size)).unwrap();
                (
                    exefs_end_mu,
                    exefs_end_mu + mu,
                    u64::try_from(r.len()).unwrap(),
                )
            }
            None => (0, 0, 0),
        };
        let total_mu = if romfs_payload.is_some() {
            romfs_end_mu
        } else {
            exefs_end_mu
        };
        let nca_size = u64::from(total_mu) * NCA_MEDIA_UNIT_SIZE;

        let mut hdr = vec![0u8; NCA_HEADER_SIZE];
        hdr[0x200..0x204].copy_from_slice(b"NCA3");
        hdr[0x205] = NcaContentType::Program as u8;
        hdr[0x208..0x210].copy_from_slice(&nca_size.to_le_bytes());
        hdr[0x210..0x218].copy_from_slice(&title_id.to_le_bytes());
        // Section 0 (ExeFS): media_start, media_end
        hdr[0x240..0x244].copy_from_slice(&exefs_start_mu.to_le_bytes());
        hdr[0x244..0x248].copy_from_slice(&exefs_end_mu.to_le_bytes());
        // FS header 0 at 0x400: version=2, fs_type=1 (PFS0), hash_type=2 (HierarchicalSha256), enc=1 (None)
        hdr[0x400..0x402].copy_from_slice(&2_u16.to_le_bytes());
        hdr[0x402] = 1; // PFS0
        hdr[0x403] = 2; // HierarchicalSha256
        hdr[0x404] = 1; // None
        // HierarchicalSha256: layer_count=2 at fs_hdr+0x2C, layer 1 (pfs0) at fs_hdr+0x40..+0x50
        hdr[0x42C..0x430].copy_from_slice(&2_u32.to_le_bytes());
        hdr[0x440..0x448].copy_from_slice(&0_u64.to_le_bytes());
        hdr[0x448..0x450].copy_from_slice(&u64::try_from(exefs_pfs0.len()).unwrap().to_le_bytes());

        if romfs_payload.is_some() {
            // Section 1 (RomFS)
            hdr[0x250..0x254].copy_from_slice(&romfs_start_mu.to_le_bytes());
            hdr[0x254..0x258].copy_from_slice(&romfs_end_mu.to_le_bytes());
            // FS header 1 at 0x600: version=2, fs_type=0 (RomFS), hash_type=3 (Ivfc), enc=1 (None)
            hdr[0x600..0x602].copy_from_slice(&2_u16.to_le_bytes());
            hdr[0x602] = 0; // RomFS
            hdr[0x603] = 3; // Ivfc
            hdr[0x604] = 1; // None
            // IVFC header at fs_hdr+0x08: magic "IVFC", version=0x20000, max_layers=7 at +0x14,
            // level 6 (index 5) at fs_hdr+0x18 + 5*0x18 = fs_hdr+0x90.
            hdr[0x608..0x60C].copy_from_slice(b"IVFC");
            hdr[0x60C..0x610].copy_from_slice(&0x20000_u32.to_le_bytes());
            hdr[0x614..0x618].copy_from_slice(&7_u32.to_le_bytes());
            hdr[0x690..0x698].copy_from_slice(&0_u64.to_le_bytes());
            hdr[0x698..0x6A0].copy_from_slice(&romfs_len.to_le_bytes());
        }

        let xts = NintendoAes128Xts::new(&header_key);
        xts.encrypt_sectors(0, &mut hdr).unwrap();

        let mut nca = vec![0u8; usize::try_from(nca_size).unwrap()];
        nca[..NCA_HEADER_SIZE].copy_from_slice(&hdr);
        let exefs_off = usize::try_from(u64::from(exefs_start_mu) * NCA_MEDIA_UNIT_SIZE).unwrap();
        nca[exefs_off..exefs_off + exefs_pfs0.len()].copy_from_slice(&exefs_pfs0);
        if let Some(r) = romfs_payload {
            let romfs_off =
                usize::try_from(u64::from(romfs_start_mu) * NCA_MEDIA_UNIT_SIZE).unwrap();
            nca[romfs_off..romfs_off + r.len()].copy_from_slice(r);
        }

        build_synthetic_pfs0(&[("program.nca", &nca)])
    }

    pub(crate) fn build_synthetic_nocrypto_xci(
        npdm: &[u8],
        main_nso: &[u8],
        romfs_payload: Option<&[u8]>,
        header_key: [u8; 32],
    ) -> Vec<u8> {
        let nsp = build_synthetic_nocrypto_nsp(npdm, main_nso, romfs_payload, header_key);
        let pfs0 = viberden_hos::container::Pfs0View::parse(&nsp).unwrap();
        let nca = pfs0.file_bytes("program.nca").unwrap();
        viberden_hos::container::build_synthetic_xci(&[("program.nca", nca)])
    }

    pub(crate) fn build_synthetic_nocrypto_dlc_nsp(
        romfs_payload: &[u8],
        header_key: [u8; 32],
    ) -> Vec<u8> {
        let nca = build_synthetic_nocrypto_data_nca(
            viberden_hos::container::NcaContentType::PublicData,
            0x0100_0000_0000_009A,
            romfs_payload,
            header_key,
        );
        build_synthetic_pfs0(&[("dlc.nca", &nca)])
    }

    pub(crate) fn build_synthetic_nocrypto_data_nca(
        content_type: viberden_hos::container::NcaContentType,
        title_id: u64,
        romfs_payload: &[u8],
        header_key: [u8; 32],
    ) -> Vec<u8> {
        use viberden_hos::container::crypto::NintendoAes128Xts;
        use viberden_hos::container::nca::{NCA_HEADER_SIZE, NCA_MEDIA_UNIT_SIZE};

        let romfs_start_mu: u32 = u32::try_from(NCA_HEADER_SIZE / 0x200).unwrap();
        let romfs_mu = u32::try_from(romfs_payload.len().div_ceil(0x200).max(1)).unwrap();
        let romfs_end_mu = romfs_start_mu + romfs_mu;
        let nca_size = u64::from(romfs_end_mu) * NCA_MEDIA_UNIT_SIZE;

        let mut hdr = vec![0u8; NCA_HEADER_SIZE];
        hdr[0x200..0x204].copy_from_slice(b"NCA3");
        hdr[0x205] = content_type as u8;
        hdr[0x208..0x210].copy_from_slice(&nca_size.to_le_bytes());
        hdr[0x210..0x218].copy_from_slice(&title_id.to_le_bytes());
        hdr[0x240..0x244].copy_from_slice(&romfs_start_mu.to_le_bytes());
        hdr[0x244..0x248].copy_from_slice(&romfs_end_mu.to_le_bytes());
        hdr[0x400..0x402].copy_from_slice(&2_u16.to_le_bytes());
        hdr[0x402] = 0; // RomFS
        hdr[0x403] = 3; // Ivfc
        hdr[0x404] = 1; // None
        hdr[0x408..0x40C].copy_from_slice(b"IVFC");
        hdr[0x40C..0x410].copy_from_slice(&0x20000_u32.to_le_bytes());
        hdr[0x414..0x418].copy_from_slice(&7_u32.to_le_bytes());
        hdr[0x490..0x498].copy_from_slice(&0_u64.to_le_bytes());
        hdr[0x498..0x4A0].copy_from_slice(&(romfs_payload.len() as u64).to_le_bytes());

        let xts = NintendoAes128Xts::new(&header_key);
        xts.encrypt_sectors(0, &mut hdr).unwrap();

        let mut nca = vec![0u8; usize::try_from(nca_size).unwrap()];
        nca[..NCA_HEADER_SIZE].copy_from_slice(&hdr);
        let romfs_off = usize::try_from(u64::from(romfs_start_mu) * NCA_MEDIA_UNIT_SIZE).unwrap();
        nca[romfs_off..romfs_off + romfs_payload.len()].copy_from_slice(romfs_payload);
        nca
    }

    #[test]
    fn run_inspect_handles_exefs_dir_and_synthetic_nsp_without_leaking_keys() {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "viberden-inspect-bundle-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let exefs_dir = dir.join("exefs");
        fs::create_dir_all(&exefs_dir).unwrap();

        let npdm = build_npdm(
            ACID_BODY_OFFSET_SWITCH1,
            &[(false, "apm"), (false, "fsp-srv")],
            0x07,
            "nsp_test",
            0x0100_0000_0000_0099,
        );
        let mut nso = vec![0u8; NSO_HEADER_SIZE + 16];
        nso[0..4].copy_from_slice(b"NSO0");
        write_u32(&mut nso, 0x10, u32::try_from(NSO_HEADER_SIZE).unwrap());
        write_u32(&mut nso, 0x18, 16);
        write_u32(&mut nso, 0x60, 16);
        fs::write(exefs_dir.join("main.npdm"), &npdm).unwrap();
        fs::write(exefs_dir.join("rtld"), &nso).unwrap();
        fs::write(exefs_dir.join("main"), &nso).unwrap();

        // 1. Inspect ExeFS directory (text & JSON).
        let mut exefs_txt = Vec::new();
        run_inspect(
            &InspectArgs {
                path: exefs_dir.clone(),
                keys: None,
                json: false,
            },
            &mut exefs_txt,
        )
        .unwrap();
        let exefs_txt_s = String::from_utf8(exefs_txt).unwrap();
        assert!(exefs_txt_s.contains("format: exefs\n"));
        assert!(exefs_txt_s.contains("module: main\n"));

        let mut exefs_json = Vec::new();
        run_inspect(
            &InspectArgs {
                path: exefs_dir,
                keys: None,
                json: true,
            },
            &mut exefs_json,
        )
        .unwrap();
        let exefs_json_s = String::from_utf8(exefs_json).unwrap();
        assert!(exefs_json_s.contains("\"format\":\"exefs\""));
        assert!(exefs_json_s.contains("\"modules\":[{\"name\":\"rtld\""));
        assert!(exefs_json_s.contains("},{\"name\":\"main\""));

        // 2. Inspect synthetic `.nsp` with dummy keys (must require --keys and never print keys).
        let header_key = [0x11_u8; 32];
        let header_key_hex = "11".repeat(32);
        let kak_hex = "22".repeat(16);
        let keys_path = dir.join("dummy.keys");
        fs::write(
            &keys_path,
            format!("header_key = {header_key_hex}\nkey_area_key_application_00 = {kak_hex}\n"),
        )
        .unwrap();
        let nsp_bytes =
            build_synthetic_nocrypto_nsp(&npdm, &nso, Some(b"SYNTH_ROMFS_PAYLOAD"), header_key);
        let nsp_path = dir.join("synth.nsp");
        fs::write(&nsp_path, &nsp_bytes).unwrap();

        let mut sink = Vec::new();
        let no_keys_err = run_inspect(
            &InspectArgs {
                path: nsp_path.clone(),
                keys: None,
                json: false,
            },
            &mut sink,
        )
        .unwrap_err();
        assert!(no_keys_err.contains("--keys"));

        let mut nsp_txt = Vec::new();
        run_inspect(
            &InspectArgs {
                path: nsp_path.clone(),
                keys: Some(keys_path.clone()),
                json: false,
            },
            &mut nsp_txt,
        )
        .unwrap();
        let nsp_txt_s = String::from_utf8(nsp_txt).unwrap();
        assert!(nsp_txt_s.contains("format: nsp\n"));
        assert!(nsp_txt_s.contains("romfs_size: 19\n"));
        assert!(!nsp_txt_s.contains(&header_key_hex));
        assert!(!nsp_txt_s.contains(&kak_hex));

        let mut nsp_json = Vec::new();
        run_inspect(
            &InspectArgs {
                path: nsp_path,
                keys: Some(keys_path),
                json: true,
            },
            &mut nsp_json,
        )
        .unwrap();
        let nsp_json_s = String::from_utf8(nsp_json).unwrap();
        assert!(nsp_json_s.contains("\"format\":\"nsp\""));
        assert!(nsp_json_s.contains("\"romfs_size\":19"));
        assert!(!nsp_json_s.contains(&header_key_hex));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_inspect_handles_synthetic_xci_and_requires_keys() {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            env::temp_dir().join(format!("viberden-inspect-xci-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let npdm = build_npdm(
            ACID_BODY_OFFSET_SWITCH1,
            &[(false, "fsp-srv")],
            0x07,
            "xci_test",
            0x0100_0000_0000_0099,
        );
        let mut nso = vec![0u8; NSO_HEADER_SIZE + 16];
        nso[0..4].copy_from_slice(b"NSO0");
        write_u32(&mut nso, 0x10, u32::try_from(NSO_HEADER_SIZE).unwrap());
        write_u32(&mut nso, 0x18, 16);

        let header_key = [0x11_u8; 32];
        let keys_path = dir.join("dummy.keys");
        fs::write(
            &keys_path,
            format!(
                "header_key = {}\nkey_area_key_application_00 = {}\n",
                "11".repeat(32),
                "22".repeat(16)
            ),
        )
        .unwrap();
        let xci_bytes =
            build_synthetic_nocrypto_xci(&npdm, &nso, Some(b"XCI_ROMFS_DATA"), header_key);
        let xci_path = dir.join("synth.xci");
        fs::write(&xci_path, &xci_bytes).unwrap();

        let mut sink = Vec::new();
        assert!(
            run_inspect(
                &InspectArgs {
                    path: xci_path.clone(),
                    keys: None,
                    json: false,
                },
                &mut sink,
            )
            .unwrap_err()
            .contains("--keys")
        );

        let mut txt = Vec::new();
        run_inspect(
            &InspectArgs {
                path: xci_path.clone(),
                keys: Some(keys_path.clone()),
                json: false,
            },
            &mut txt,
        )
        .unwrap();
        let txt_s = String::from_utf8(txt).unwrap();
        assert!(txt_s.contains("format: xci\n"));
        assert!(txt_s.contains("romfs_size: 14\n"));

        let mut json_out = Vec::new();
        run_inspect(
            &InspectArgs {
                path: xci_path,
                keys: Some(keys_path.clone()),
                json: true,
            },
            &mut json_out,
        )
        .unwrap();
        let json_s = String::from_utf8(json_out).unwrap();
        assert!(json_s.contains("\"format\":\"xci\""));
        assert!(json_s.contains("\"romfs_size\":14"));

        // `24C [D2]`: 0x1000-byte Key Area prepended XCI is detected and inspected cleanly.
        let mut ka_xci = vec![0xCCu8; viberden_hos::container::XCI_KEY_AREA_SIZE];
        ka_xci.extend_from_slice(&xci_bytes);
        let ka_path = dir.join("ka_cart.xci");
        fs::write(&ka_path, &ka_xci).unwrap();
        let mut ka_out = Vec::new();
        run_inspect(
            &InspectArgs {
                path: ka_path,
                keys: Some(keys_path),
                json: false,
            },
            &mut ka_out,
        )
        .unwrap();
        assert!(String::from_utf8(ka_out).unwrap().contains("format: xci\n"));

        // `24C [D4]`: META or NSO0 files containing `HEAD` at 0x100 are NOT misclassified as XCI.
        let mut nso_with_head = vec![0u8; NSO_HEADER_SIZE + 0x120];
        nso_with_head[0..4].copy_from_slice(b"NSO0");
        write_u32(
            &mut nso_with_head,
            0x10,
            u32::try_from(NSO_HEADER_SIZE).unwrap(),
        );
        write_u32(&mut nso_with_head, 0x18, 0x120);
        nso_with_head[0x100..0x104].copy_from_slice(b"HEAD");
        let nso_head_path = dir.join("has_head.nso");
        fs::write(&nso_head_path, &nso_with_head).unwrap();
        let mut nso_out = Vec::new();
        run_inspect(
            &InspectArgs {
                path: nso_head_path,
                keys: None,
                json: false,
            },
            &mut nso_out,
        )
        .unwrap();
        assert!(
            String::from_utf8(nso_out)
                .unwrap()
                .contains("format: nso0\n")
        );

        let mut npdm_with_head = npdm;
        if npdm_with_head.len() < 0x104 {
            npdm_with_head.resize(0x104, 0);
        }
        npdm_with_head[0x100..0x104].copy_from_slice(b"HEAD");
        let npdm_head_path = dir.join("has_head.npdm");
        fs::write(&npdm_head_path, &npdm_with_head).unwrap();
        let mut npdm_out = Vec::new();
        run_inspect(
            &InspectArgs {
                path: npdm_head_path,
                keys: None,
                json: false,
            },
            &mut npdm_out,
        )
        .unwrap();
        assert!(
            String::from_utf8(npdm_out)
                .unwrap()
                .contains("format: npdm\n")
        );

        // A 0x200-byte file with non-HEAD bytes at 0x100 is NOT classified as XCI (fails with
        // unknown magic rather than asking for `--keys`).
        let non_xci_bin = dir.join("random.bin");
        fs::write(&non_xci_bin, vec![0x55u8; 0x200]).unwrap();
        let mut sink2 = Vec::new();
        let err = run_inspect(
            &InspectArgs {
                path: non_xci_bin,
                keys: None,
                json: false,
            },
            &mut sink2,
        )
        .unwrap_err();
        assert!(
            !err.contains("--keys"),
            "must not misclassify random.bin as XCI: {err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
