//! Host `LayeredFS` + IPS/IPS32/PCHTXT mod loader for `viberden-cli --mod-dir`.
//!
//! Scans `<mod_dir>/<TITLE_ID_UPPER_HEX>/<mod_name>/` in deterministic lexicographic order,
//! applying:
//! - `exefs/main.npdm` and canonical NSO replacements (`rtld`, `main`, `subsdk0..9`, `sdk`)
//! - `exefs/*.ips` (IPS/IPS32) and `exefs/*.pchtxt` (Atmosphère) binary patches onto canonical
//!   decompressed `NSO0` images (`[0x100 header | segments at memory_offset]`)
//! - `cheats/<main build id, 16 hex digits>.txt` Atmosphère cheats, handed to the session
//! - `romfs/` directory trees mounted lazily via [`HostDirRomFsStorage`] onto `OverlayRomFsStorage`
//!
//! Fails closed on symlinks, canonical path escapes, oversized files, invalid patches, or
//! non-`NSO0` patch targets, and always returns an explicit [`ModLoadReport`].

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use viberden_hos::CheatProgram;
use viberden_hos::container::{
    ExefsExtracted, MAX_EXEFS_SECTION_BYTES, MAX_PATCH_OUTPUT_BYTES, apply_patch,
    parse_ips_or_ips32, parse_pchtxt,
};
use viberden_hos::loader::{
    EXEFS_NSO_LOAD_ORDER, ExefsModuleInput, NSO_HEADER_SIZE, NsoImage, NsoSegmentHeader,
    NsoSegmentKind,
};
use viberden_hos::services::VirtualStorage;
use viberden_types::GUEST_PAGE_SIZE;

use crate::host_romfs::HostDirRomFsStorage;

/// Defensive cap on the number of mod subdirectories scanned under one title ID.
pub(crate) const MAX_MOD_SUBDIRS: usize = 256;
/// Defensive cap on the number of files inspected inside a single mod's `exefs/` directory.
pub(crate) const MAX_MOD_EXEFS_FILES: usize = 64;
/// Defensive cap on the number of `.txt` files in a single mod's `cheats/` directory (packs ship
/// one per build of the game).
const MAX_MOD_CHEAT_FILES: usize = 256;
/// Defensive cap on one cheat file; the VM holds 1024 words, so the rest can only be names.
const MAX_CHEAT_FILE_BYTES: usize = 1024 * 1024;

/// Summary of mods applied for a single title launch.
#[derive(Debug, Clone, Default)]
pub(crate) struct ModLoadReport {
    /// Number of mod subdirectories scanned under `<mod_dir>/<TITLE_ID>/`.
    pub(crate) mods_loaded: usize,
    /// Number of `romfs/` files layered onto `OverlayRomFsStorage`.
    pub(crate) romfs_files_overlaid: usize,
    /// Number of `exefs/` files (`main.npdm` or NSO modules) replaced.
    pub(crate) exefs_files_replaced: usize,
    /// Number of IPS/IPS32/PCHTXT patch chunks applied to NSO modules.
    pub(crate) binary_patches_applied: usize,
    /// Number of mod subdirectories skipped because the user disabled them.
    pub(crate) mods_disabled: usize,
    /// Atmosphère cheats of the running `main` build, from every enabled mod.
    pub(crate) cheats: Arc<CheatProgram>,
    /// Number of `cheats/*.txt` files skipped because they target another build of `main`.
    pub(crate) cheat_files_unmatched: usize,
}

impl fmt::Display for ModLoadReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "mods_loaded={} mods_disabled={} romfs_files_overlaid={} exefs_files_replaced={} binary_patches_applied={} cheats_loaded={} cheat_files_unmatched={}",
            self.mods_loaded,
            self.mods_disabled,
            self.romfs_files_overlaid,
            self.exefs_files_replaced,
            self.binary_patches_applied,
            self.cheats.entries(),
            self.cheat_files_unmatched
        )
    }
}

fn validate_contained_dir(
    path: &Path,
    canonical_root: &Path,
    label: &str,
) -> Result<PathBuf, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|err| format!("failed to stat {label} `{}`: {err}", path.display()))?;
    if !meta.file_type().is_dir() {
        return Err(format!(
            "{label} `{}` must be a real directory",
            path.display()
        ));
    }
    let canonical = fs::canonicalize(path)
        .map_err(|err| format!("failed to canonicalize {label} `{}`: {err}", path.display()))?;
    if !canonical.starts_with(canonical_root) {
        return Err(format!(
            "{label} `{}` escapes `--mod-dir` root",
            path.display()
        ));
    }
    Ok(canonical)
}

fn read_contained_file_bounded(
    path: &Path,
    canonical_root: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|err| format!("failed to stat {label} `{}`: {err}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("{label} `{}` must be a real file", path.display()));
    }
    let canonical = fs::canonicalize(path)
        .map_err(|err| format!("failed to canonicalize {label} `{}`: {err}", path.display()))?;
    if !canonical.starts_with(canonical_root) {
        return Err(format!(
            "{label} `{}` escapes `--mod-dir` root",
            path.display()
        ));
    }
    let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if meta.len() > max_u64 {
        return Err(format!(
            "{label} `{}` ({} bytes) exceeds limit ({max_bytes} bytes)",
            path.display(),
            meta.len()
        ));
    }
    fs::read(&canonical)
        .map_err(|err| format!("failed to read {label} `{}`: {err}", path.display()))
}

/// Scans `<mod_dir>/<TITLE_ID_UPPER_HEX>/<mod_name>/` in sorted order and applies `ExeFS`
/// replacements, IPS/IPS32/PCHTXT patches on decompressed `NSO0` images, and lazy `LayeredFS`
/// `romfs/` overlays via [`HostDirRomFsStorage`].
#[cfg(test)]
pub(crate) fn apply_title_mods(
    mod_dir: &Path,
    title_id: u64,
    exefs: &mut ExefsExtracted,
    romfs_layers: &mut Vec<Arc<dyn VirtualStorage>>,
) -> Result<ModLoadReport, String> {
    apply_title_mods_with(mod_dir, title_id, &[], exefs, romfs_layers)
}

/// Same as [`apply_title_mods`], skipping the mod folders named in `disabled` (per-game toggles).
pub(crate) fn apply_title_mods_with(
    mod_dir: &Path,
    title_id: u64,
    disabled: &[String],
    exefs: &mut ExefsExtracted,
    romfs_layers: &mut Vec<Arc<dyn VirtualStorage>>,
) -> Result<ModLoadReport, String> {
    let root_meta = fs::symlink_metadata(mod_dir).map_err(|err| {
        format!(
            "`--mod-dir` `{}` is not accessible: {err}",
            mod_dir.display()
        )
    })?;
    if !root_meta.file_type().is_dir() {
        return Err(format!(
            "`--mod-dir` `{}` must be a real directory",
            mod_dir.display()
        ));
    }
    let canonical_root = fs::canonicalize(mod_dir).map_err(|err| {
        format!(
            "failed to canonicalize `--mod-dir` `{}`: {err}",
            mod_dir.display()
        )
    })?;

    let title_dir = canonical_root.join(format!("{title_id:016X}"));
    if !title_dir.exists() {
        return Ok(ModLoadReport::default());
    }
    let canonical_title = validate_contained_dir(&title_dir, &canonical_root, "mod title path")?;

    let mut mod_entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&canonical_title)
        .map_err(|err| format!("failed to read `{}`: {err}", canonical_title.display()))?
    {
        let entry = entry.map_err(|err| format!("failed to read mod entry: {err}"))?;
        let path = entry.path();
        let fmeta = fs::symlink_metadata(&path)
            .map_err(|err| format!("failed to stat `{}`: {err}", path.display()))?;
        if fmeta.file_type().is_symlink() {
            return Err(format!(
                "refusing symlink inside `--mod-dir`: `{}`",
                path.display()
            ));
        }
        if fmeta.file_type().is_dir() {
            if mod_entries.len() >= MAX_MOD_SUBDIRS {
                return Err(format!(
                    "`--mod-dir` title `{title_id:016X}` exceeds {MAX_MOD_SUBDIRS} mod subdirectories"
                ));
            }
            let canonical_mod = validate_contained_dir(&path, &canonical_root, "mod directory")?;
            let name = entry.file_name().to_string_lossy().into_owned();
            mod_entries.push((name, canonical_mod));
        }
    }
    mod_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut report = ModLoadReport::default();
    let mut cheats = CheatProgram::default();
    let mut cheat_dirs = Vec::new();
    for (mod_name, mod_path) in mod_entries {
        if disabled.iter().any(|d| d == &mod_name) {
            report.mods_disabled = report.mods_disabled.saturating_add(1);
            continue;
        }
        report.mods_loaded = report.mods_loaded.saturating_add(1);
        let exefs_dir = mod_path.join("exefs");
        if exefs_dir.exists() {
            apply_mod_exefs_dir(&exefs_dir, &canonical_root, exefs, &mut report)?;
        }
        let cheats_dir = mod_path.join("cheats");
        if cheats_dir.exists() {
            cheat_dirs.push(cheats_dir);
        }
        let romfs_dir = mod_path.join("romfs");
        if romfs_dir.exists() {
            let canonical_romfs =
                validate_contained_dir(&romfs_dir, &canonical_root, "mod romfs path")?;
            let lazy_romfs = HostDirRomFsStorage::open(&canonical_romfs).map_err(|err| {
                format!(
                    "failed to open lazy mod RomFS `{}`: {err}",
                    romfs_dir.display()
                )
            })?;
            let count = lazy_romfs.file_count();
            if count > 0 {
                report.romfs_files_overlaid = report.romfs_files_overlaid.saturating_add(count);
                romfs_layers.push(Arc::new(lazy_romfs));
            }
        }
    }
    // Only after every ExeFS replacement: the build id that selects the file is the final `main`'s.
    for dir in cheat_dirs {
        load_mod_cheats_dir(&dir, &canonical_root, exefs, &mut cheats, &mut report)?;
    }
    report.cheats = Arc::new(cheats);
    Ok(report)
}

/// Appends `cheats/<first 16 hex digits of main's build id>.txt` (case-insensitive) to `cheats`.
fn load_mod_cheats_dir(
    cheats_dir: &Path,
    canonical_root: &Path,
    exefs: &ExefsExtracted,
    cheats: &mut CheatProgram,
    report: &mut ModLoadReport,
) -> Result<(), String> {
    let canonical_dir = validate_contained_dir(cheats_dir, canonical_root, "mod cheats path")?;
    let build_id = exefs
        .modules
        .iter()
        .find(|m| m.name == "main")
        .and_then(|m| extract_nso_build_id_hex(&m.bytes));
    let wanted = build_id.as_deref().and_then(|id| id.get(..16));
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&canonical_dir)
        .map_err(|err| format!("failed to read `{}`: {err}", canonical_dir.display()))?
    {
        let entry = entry.map_err(|err| format!("failed to read cheat entry: {err}"))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !has_ext_ci(&name, ".txt") {
            continue;
        }
        if files.len() >= MAX_MOD_CHEAT_FILES {
            return Err(format!(
                "mod cheats `{}` exceeds {MAX_MOD_CHEAT_FILES} files",
                cheats_dir.display()
            ));
        }
        files.push((name, entry.path()));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, path) in files {
        let stem = name.get(..name.len().saturating_sub(4)).unwrap_or("");
        if !wanted.is_some_and(|id| stem.eq_ignore_ascii_case(id)) {
            report.cheat_files_unmatched = report.cheat_files_unmatched.saturating_add(1);
            continue;
        }
        let bytes =
            read_contained_file_bounded(&path, canonical_root, MAX_CHEAT_FILE_BYTES, "cheat file")?;
        cheats
            .append_text(&String::from_utf8_lossy(&bytes))
            .map_err(|err| format!("invalid cheat file `{}`: {err}", path.display()))?;
    }
    Ok(())
}

fn apply_mod_exefs_dir(
    exefs_dir: &Path,
    canonical_root: &Path,
    exefs: &mut ExefsExtracted,
    report: &mut ModLoadReport,
) -> Result<(), String> {
    let canonical_exefs = validate_contained_dir(exefs_dir, canonical_root, "mod exefs path")?;
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&canonical_exefs)
        .map_err(|err| format!("failed to read `{}`: {err}", canonical_exefs.display()))?
    {
        let entry = entry.map_err(|err| format!("failed to read exefs mod entry: {err}"))?;
        let path = entry.path();
        let fmeta = fs::symlink_metadata(&path)
            .map_err(|err| format!("failed to stat `{}`: {err}", path.display()))?;
        if fmeta.file_type().is_symlink() {
            return Err(format!(
                "refusing symlink inside mod exefs: `{}`",
                path.display()
            ));
        }
        if fmeta.file_type().is_file() {
            if files.len() >= MAX_MOD_EXEFS_FILES {
                return Err(format!(
                    "mod exefs `{}` exceeds {MAX_MOD_EXEFS_FILES} files",
                    exefs_dir.display()
                ));
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            files.push((name, path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut patch_files = Vec::new();
    for (name, path) in files {
        if name == "main.npdm" {
            exefs.npdm_bytes = read_contained_file_bounded(
                &path,
                canonical_root,
                MAX_EXEFS_SECTION_BYTES,
                "mod main.npdm",
            )?;
            report.exefs_files_replaced = report.exefs_files_replaced.saturating_add(1);
        } else if EXEFS_NSO_LOAD_ORDER.contains(&name.as_str()) {
            let bytes = read_contained_file_bounded(
                &path,
                canonical_root,
                MAX_EXEFS_SECTION_BYTES,
                "mod NSO",
            )?;
            replace_or_insert_nso(exefs, name, bytes);
            report.exefs_files_replaced = report.exefs_files_replaced.saturating_add(1);
        } else if has_ext_ci(&name, ".ips") || has_ext_ci(&name, ".pchtxt") {
            patch_files.push((name, path));
        }
    }

    for (name, path) in patch_files {
        let applied = apply_single_exefs_patch(&name, &path, canonical_root, exefs)?;
        report.binary_patches_applied = report.binary_patches_applied.saturating_add(applied);
    }
    Ok(())
}

/// Rebuilds a valid `NSO0` into its canonical uncompressed layout
/// (`[0x100 header with compression/hash flags cleared | segments at 0x100 + memory_offset]`)
/// so standard Switch IPS/IPS32/PCHTXT offsets match Horizon OS / Atmosphère semantics.
fn decompress_nso_for_patching(raw: &[u8]) -> Result<Vec<u8>, String> {
    let nso = NsoImage::parse(raw)
        .map_err(|err| format!("cannot patch non-NSO0 or corrupt module: {err}"))?;
    let hdr = nso.header;
    let mut text_bytes = nso
        .decompress_segment(raw, NsoSegmentKind::Text)
        .map_err(|err| format!("failed to decompress NSO .text for patching: {err}"))?;
    let mut ro_bytes = nso
        .decompress_segment(raw, NsoSegmentKind::Ro)
        .map_err(|err| format!("failed to decompress NSO .rodata for patching: {err}"))?;
    let data_bytes = nso
        .decompress_segment(raw, NsoSegmentKind::Data)
        .map_err(|err| format!("failed to decompress NSO .data for patching: {err}"))?;

    // The guest maps whole pages, so a patch may put new code in the zero tail of the last page of
    // `.text` / `.rodata`. That tail has to belong to the segment or the loader drops it.
    for (seg, bytes) in [(hdr.text, &mut text_bytes), (hdr.ro, &mut ro_bytes)] {
        if !bytes.is_empty() {
            pad_to_mapped_end(bytes, seg.memory_offset, [hdr.ro, hdr.data])?;
        }
    }

    let mut max_mem_end = 0usize;
    let segments = [
        (hdr.text, text_bytes),
        (hdr.ro, ro_bytes),
        (hdr.data, data_bytes),
    ];
    for (seg, bytes) in &segments {
        if !bytes.is_empty() {
            let end = usize::try_from(seg.memory_offset)
                .ok()
                .and_then(|off| off.checked_add(bytes.len()))
                .ok_or_else(|| String::from("decompressed NSO segment offset overflow"))?;
            max_mem_end = max_mem_end.max(end);
        }
    }
    let total_len = NSO_HEADER_SIZE
        .checked_add(max_mem_end)
        .ok_or_else(|| String::from("decompressed NSO image size overflow"))?;
    check_decompressed_nso_limit(total_len)?;

    let mut out = vec![0u8; total_len];
    if let (Some(src_hdr), Some(dst_hdr)) =
        (raw.get(0..NSO_HEADER_SIZE), out.get_mut(0..NSO_HEADER_SIZE))
    {
        dst_hdr.copy_from_slice(src_hdr);
    }
    // Clear compression (bits 0..=2, 7) and SHA-256 hash check (bits 3..=5) flags since
    // patching modifies segment bytes and outputs uncompressed segments.
    let cleared_flags = hdr.flags & !0xBF_u32;
    if let Some(slot) = out.get_mut(0x0C..0x10) {
        slot.copy_from_slice(&cleared_flags.to_le_bytes());
    }
    for (idx, (seg, bytes)) in segments.iter().enumerate() {
        let seg_hdr_off = 0x10usize.saturating_add(idx.saturating_mul(0x10));
        let comp_size_off = 0x60usize.saturating_add(idx.saturating_mul(4));
        let file_off = u32::try_from(NSO_HEADER_SIZE)
            .ok()
            .and_then(|h| h.checked_add(seg.memory_offset))
            .ok_or_else(|| String::from("decompressed NSO file_offset exceeds u32"))?;
        let byte_len = u32::try_from(bytes.len())
            .map_err(|_| String::from("decompressed NSO segment exceeds u32"))?;
        if let Some(slot) = out.get_mut(seg_hdr_off..seg_hdr_off.saturating_add(4)) {
            slot.copy_from_slice(&file_off.to_le_bytes());
        }
        if let Some(slot) =
            out.get_mut(seg_hdr_off.saturating_add(8)..seg_hdr_off.saturating_add(12))
        {
            slot.copy_from_slice(&byte_len.to_le_bytes());
        }
        if let Some(slot) = out.get_mut(comp_size_off..comp_size_off.saturating_add(4)) {
            slot.copy_from_slice(&byte_len.to_le_bytes());
        }
        if !bytes.is_empty() {
            let start = usize::try_from(file_off)
                .map_err(|_| String::from("decompressed NSO file_offset overflow"))?;
            let end = start
                .checked_add(bytes.len())
                .ok_or_else(|| String::from("decompressed NSO copy overflow"))?;
            if let Some(dst) = out.get_mut(start..end) {
                dst.copy_from_slice(bytes);
            }
        }
    }
    Ok(out)
}

/// Zero-extends the segment at `memory_offset` to the end of its last page, stopping at the first of
/// `followers` that starts before it.
fn pad_to_mapped_end(
    bytes: &mut Vec<u8>,
    memory_offset: u32,
    followers: [NsoSegmentHeader; 2],
) -> Result<(), String> {
    let start = u64::from(memory_offset);
    let len = u64::try_from(bytes.len()).map_err(|err| err.to_string())?;
    let end = start.saturating_add(len);
    let limit = followers
        .iter()
        .map(|next| u64::from(next.memory_offset))
        .filter(|&next| next >= end)
        .fold(end.next_multiple_of(GUEST_PAGE_SIZE), u64::min);
    let padded = usize::try_from(limit.saturating_sub(start)).map_err(|err| err.to_string())?;
    check_decompressed_nso_limit(padded)?;
    bytes.resize(padded, 0);
    Ok(())
}

fn check_decompressed_nso_limit(total_len: usize) -> Result<(), String> {
    if total_len > MAX_EXEFS_SECTION_BYTES {
        return Err(format!(
            "decompressed NSO image ({total_len} bytes) exceeds limit ({MAX_EXEFS_SECTION_BYTES} bytes)"
        ));
    }
    Ok(())
}

fn apply_single_exefs_patch(
    name: &str,
    path: &Path,
    canonical_root: &Path,
    exefs: &mut ExefsExtracted,
) -> Result<usize, String> {
    let raw = read_contained_file_bounded(
        path,
        canonical_root,
        MAX_PATCH_OUTPUT_BYTES,
        "mod binary patch",
    )?;
    let (parsed_patch, stem) = if has_ext_ci(name, ".ips") {
        let parsed = parse_ips_or_ips32(&raw)
            .map_err(|err| format!("invalid IPS patch `{}`: {err}", path.display()))?;
        let stem = name.get(..name.len().saturating_sub(4)).unwrap_or(name);
        (parsed, stem)
    } else {
        let text = String::from_utf8(raw)
            .map_err(|err| format!("non-UTF-8 PCHTXT patch `{}`: {err}", path.display()))?;
        let parsed = parse_pchtxt(&text)
            .map_err(|err| format!("invalid PCHTXT patch `{}`: {err}", path.display()))?;
        let stem = name.get(..name.len().saturating_sub(7)).unwrap_or(name);
        (parsed, stem)
    };

    let module = find_patch_target_module(
        &mut exefs.modules,
        stem,
        parsed_patch.nso_build_id.as_deref(),
        path,
    )?;

    let mut canonical_nso = decompress_nso_for_patching(&module.bytes)?;
    let applied = apply_patch(&mut canonical_nso, &parsed_patch).map_err(|err| {
        format!(
            "failed to apply patch `{}` to `{}`: {err}",
            path.display(),
            module.name
        )
    })?;
    module.bytes = canonical_nso;
    Ok(applied)
}

fn find_patch_target_module<'a>(
    modules: &'a mut [ExefsModuleInput],
    stem: &str,
    nso_build_id: Option<&str>,
    patch_path: &Path,
) -> Result<&'a mut ExefsModuleInput, String> {
    if let Some(raw_bid) = nso_build_id {
        let target_bid = raw_bid.to_ascii_uppercase();
        if target_bid.is_empty()
            || target_bid.len() > 64
            || !target_bid.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(format!(
                "patch `{}` declared an invalid @nsobid build ID `{target_bid}`",
                patch_path.display()
            ));
        }
        let matches: Vec<usize> = modules
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| {
                let bid = extract_nso_build_id_hex(&m.bytes)?;
                bid.starts_with(&target_bid).then_some(idx)
            })
            .collect();
        return match matches.as_slice() {
            [idx] => modules.get_mut(*idx).ok_or_else(|| {
                format!(
                    "patch `{}` resolved out-of-bounds ExeFS module index",
                    patch_path.display()
                )
            }),
            [] => Err(format!(
                "patch `{}` (@nsobid-{target_bid}) does not match any loaded ExeFS NSO build ID",
                patch_path.display()
            )),
            many => Err(format!(
                "patch `{}` (@nsobid-{target_bid}) ambiguously matches {} loaded ExeFS NSO modules",
                patch_path.display(),
                many.len()
            )),
        };
    }

    let target_bid = stem.to_ascii_uppercase();
    let valid_hex_bid = !target_bid.is_empty()
        && target_bid.len() <= 64
        && target_bid.bytes().all(|b| b.is_ascii_hexdigit());
    modules
        .iter_mut()
        .find(|m| {
            m.name.eq_ignore_ascii_case(stem)
                || (valid_hex_bid
                    && extract_nso_build_id_hex(&m.bytes)
                        .is_some_and(|bid| bid.starts_with(&target_bid)))
        })
        .ok_or_else(|| {
            format!(
                "patch `{}` does not match any loaded ExeFS NSO module (stem=`{stem}`)",
                patch_path.display()
            )
        })
}

fn replace_or_insert_nso(exefs: &mut ExefsExtracted, name: String, bytes: Vec<u8>) {
    if let Some(existing) = exefs.modules.iter_mut().find(|m| m.name == name) {
        existing.bytes = bytes;
        return;
    }
    exefs.modules.push(ExefsModuleInput { name, bytes });
    let mut ordered = Vec::with_capacity(exefs.modules.len());
    for canonical in EXEFS_NSO_LOAD_ORDER {
        if let Some(m) = exefs.modules.iter().find(|m| m.name == canonical) {
            ordered.push(m.clone());
        }
    }
    exefs.modules = ordered;
}

fn extract_nso_build_id_hex(nso_bytes: &[u8]) -> Option<String> {
    if nso_bytes.get(0..4) != Some(b"NSO0") {
        return None;
    }
    let id = nso_bytes.get(0x40..0x60)?;
    if id.iter().all(|&b| b == 0) {
        return None;
    }
    let mut hex = String::with_capacity(64);
    for &b in id {
        let _ = fmt::Write::write_fmt(&mut hex, format_args!("{b:02X}"));
    }
    Some(hex)
}

fn has_ext_ci(name: &str, ext: &str) -> bool {
    name.len() >= ext.len()
        && name
            .get(name.len().saturating_sub(ext.len())..)
            .is_some_and(|tail| tail.eq_ignore_ascii_case(ext))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Arc;

    use viberden_hos::container::{ExefsExtracted, IPS_EOF, IPS_MAGIC};
    use viberden_hos::loader::{ExefsModuleInput, NSO_HEADER_SIZE, NsoImage, NsoSegmentKind};
    use viberden_hos::services::{
        MemoryStorage, OverlayRomFsStorage, RomFsEntry, RomFsView, VirtualStorage,
        build_romfs_image,
    };

    use super::{ModLoadReport, apply_title_mods};

    /// Builds a valid LZ4-compressed `NSO0` (`flags = 0x1`) with 16-byte `.text` payload
    /// encoded as a single LZ4 literal block (`token = 0xF0, ext = 0x01, 16 literal bytes`).
    fn build_lz4_compressed_nso(build_id_prefix: [u8; 4], text_16: [u8; 16]) -> Vec<u8> {
        let mut lz4_text = vec![0xF0_u8, 0x01];
        lz4_text.extend_from_slice(&text_16);
        let mut nso = vec![0u8; NSO_HEADER_SIZE];
        nso[0..4].copy_from_slice(b"NSO0");
        nso[0x0C..0x10].copy_from_slice(&1_u32.to_le_bytes()); // text compressed (bit 0)
        // .text: file_offset = 0x100, memory_offset = 0x0, decompressed_size = 16
        nso[0x10..0x14].copy_from_slice(&0x100_u32.to_le_bytes());
        nso[0x14..0x18].copy_from_slice(&0_u32.to_le_bytes());
        nso[0x18..0x1C].copy_from_slice(&16_u32.to_le_bytes());
        nso[0x40..0x44].copy_from_slice(&build_id_prefix);
        nso[0x60..0x64].copy_from_slice(&u32::try_from(lz4_text.len()).unwrap().to_le_bytes());
        nso.extend_from_slice(&lz4_text);
        nso
    }

    #[test]
    fn apply_title_mods_decompresses_lz4_nso_layers_lazy_romfs_and_applies_ips_and_pchtxt() {
        let root = std::env::temp_dir().join(format!(
            "viberden_w26c_mods_{}_{}",
            std::process::id(),
            0x0100_0000_0001_0000u64
        ));
        let _ = fs::remove_dir_all(&root);
        let tid = 0x0100_AABB_CCDD_0000u64;
        let mod_a = root.join(format!("{tid:016X}")).join("01_base_mod");
        let mod_b = root.join(format!("{tid:016X}")).join("02_patch_mod");
        fs::create_dir_all(mod_a.join("romfs").join("sub")).unwrap();
        fs::create_dir_all(mod_a.join("exefs")).unwrap();
        fs::create_dir_all(mod_b.join("exefs")).unwrap();
        fs::create_dir_all(mod_b.join("romfs")).unwrap();

        fs::write(mod_a.join("romfs").join("sub").join("cfg.txt"), b"MOD_CFG").unwrap();
        fs::write(mod_a.join("romfs").join("sub").join("extra.txt"), b"EXTRA").unwrap();
        fs::write(mod_a.join("exefs").join("subsdk0"), b"MOD_SUBSDK0").unwrap();

        // Real LZ4-compressed NSO0 (flags=0x1) with build ID DEADBEEF...
        let main_nso = build_lz4_compressed_nso([0xDE, 0xAD, 0xBE, 0xEF], [0xAA; 16]);
        assert!(
            NsoImage::parse(&main_nso)
                .unwrap()
                .header
                .is_segment_compressed(NsoSegmentKind::Text)
        );

        // IPS patch targeting main by stem ("main.ips"): writes [0x11, 0x22] at NSO image offset 0x104 (text+4).
        let mut ips = Vec::new();
        ips.extend_from_slice(&IPS_MAGIC);
        ips.extend_from_slice(&[0x00, 0x01, 0x04, 0x00, 0x02, 0x11, 0x22]);
        ips.extend_from_slice(&IPS_EOF);
        fs::write(mod_a.join("exefs").join("main.ips"), &ips).unwrap();

        // PCHTXT patch targeting main by @nsobid-DEADBEEF with @flag offset_shift 0x100: writes [0x33, 0x44] at text+8.
        fs::write(
            mod_b.join("exefs").join("fps.pchtxt"),
            "@nsobid-DEADBEEF\n@enabled\n@flag offset_shift 0x100\n00000008 3344\n",
        )
        .unwrap();

        let base_romfs = build_romfs_image(&[RomFsEntry {
            path: String::from("sub/cfg.txt"),
            data: b"BASE_CFG".to_vec(),
        }])
        .unwrap();
        let mut romfs_layers: Vec<Arc<dyn VirtualStorage>> =
            vec![Arc::new(MemoryStorage::new(base_romfs))];
        let mut exefs = ExefsExtracted {
            npdm_bytes: b"BASE_NPDM".to_vec(),
            modules: vec![ExefsModuleInput {
                name: String::from("main"),
                bytes: main_nso,
            }],
        };

        let report = apply_title_mods(&root, tid, &mut exefs, &mut romfs_layers).unwrap();
        assert_eq!(
            report.to_string(),
            "mods_loaded=2 mods_disabled=0 romfs_files_overlaid=2 exefs_files_replaced=1 binary_patches_applied=2 cheats_loaded=0 cheat_files_unmatched=0"
        );
        // mod_b had an empty romfs/ dir and must not add an extra layer.
        assert_eq!(romfs_layers.len(), 2);
        assert_eq!(exefs.modules.len(), 2);
        let patched_nso = NsoImage::parse(&exefs.modules[0].bytes).unwrap();
        assert!(
            !patched_nso
                .header
                .is_segment_compressed(NsoSegmentKind::Text)
        );
        let text_out = patched_nso
            .decompress_segment(&exefs.modules[0].bytes, NsoSegmentKind::Text)
            .unwrap();
        assert_eq!(&text_out[0..4], &[0xAA; 4]);
        assert_eq!(&text_out[4..6], &[0x11, 0x22]);
        assert_eq!(&text_out[8..10], &[0x33, 0x44]);
        assert_eq!(exefs.modules[1].name, "subsdk0");
        assert_eq!(exefs.modules[1].bytes, b"MOD_SUBSDK0");

        let overlaid = OverlayRomFsStorage::new(romfs_layers).unwrap();
        let mut full = vec![0u8; usize::try_from(overlaid.size()).unwrap()];
        overlaid.read_at(0, &mut full).unwrap();
        let view = RomFsView::parse(&full).unwrap();
        assert_eq!(
            view.read_file("sub/cfg.txt").unwrap(),
            Some(&b"MOD_CFG"[..])
        );

        // Patching a non-NSO0 blob fails closed.
        let mut bad_exefs = ExefsExtracted {
            npdm_bytes: b"NPDM".to_vec(),
            modules: vec![ExefsModuleInput {
                name: String::from("main"),
                bytes: b"NOT_AN_NSO_BINARY".to_vec(),
            }],
        };
        let mut tmp_layers = Vec::new();
        assert!(
            apply_title_mods(&root, tid, &mut bad_exefs, &mut tmp_layers)
                .unwrap_err()
                .contains("non-NSO0")
        );

        let _ = fs::remove_dir_all(&root);
    }

    /// A code cave: the patch lies past `.text`'s last byte, inside its last mapped page.
    #[test]
    fn patch_in_the_tail_of_the_last_text_page_stays_in_the_segment() {
        let mut nso = build_lz4_compressed_nso([0xDE, 0xAD, 0xBE, 0xEF], [0xAA; 16]);
        let ro = [0xBB_u8; 4];
        let ro_file = u32::try_from(nso.len()).unwrap();
        nso.extend_from_slice(&ro);
        nso[0x20..0x24].copy_from_slice(&ro_file.to_le_bytes());
        nso[0x24..0x28].copy_from_slice(&0x1000_u32.to_le_bytes());
        nso[0x28..0x2C].copy_from_slice(&4_u32.to_le_bytes());
        nso[0x64..0x68].copy_from_slice(&4_u32.to_le_bytes());

        let mut out = super::decompress_nso_for_patching(&nso).unwrap();
        out[NSO_HEADER_SIZE + 0xFFC..NSO_HEADER_SIZE + 0x1000].copy_from_slice(&[1, 2, 3, 4]);
        let image = NsoImage::parse(&out).unwrap();
        let text = image
            .decompress_segment(&out, NsoSegmentKind::Text)
            .unwrap();
        assert_eq!(text.len(), 0x1000);
        assert_eq!((&text[..16], &text[16..20]), (&[0xAA; 16][..], &[0; 4][..]));
        assert_eq!(text[0xFFC..], [1, 2, 3, 4]);
        let ro_out = image.decompress_segment(&out, NsoSegmentKind::Ro).unwrap();
        assert_eq!(ro_out.len(), 0x1000);
        assert_eq!(ro_out[..4], ro);
    }

    #[test]
    fn cheats_load_only_for_the_running_main_build_and_from_enabled_mods() {
        let root = std::env::temp_dir().join(format!("viberden_mod_cheats_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let tid = 0x0100_AABB_CCDD_0000u64;
        let title = root.join(format!("{tid:016X}"));
        for (mod_name, file, text) in [
            (
                "a",
                "deadbeef00000000.TXT",
                "[one]\n20000000\n[two]\n20000000",
            ),
            ("a", "0123456789ABCDEF.txt", "not a cheat"),
            ("b", "DEADBEEF00000000.txt", "[three]\n20000000"),
            ("off", "DEADBEEF00000000.txt", "not a cheat"),
        ] {
            let dir = title.join(mod_name).join("cheats");
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join(file), text).unwrap();
        }
        let mut exefs = ExefsExtracted {
            npdm_bytes: Vec::new(),
            modules: vec![ExefsModuleInput {
                name: String::from("main"),
                bytes: build_lz4_compressed_nso([0xDE, 0xAD, 0xBE, 0xEF], [0xAA; 16]),
            }],
        };
        let mut load = |disabled: &[String]| {
            super::apply_title_mods_with(&root, tid, disabled, &mut exefs, &mut Vec::new())
        };
        let report = load(&[String::from("off")]).unwrap();
        assert_eq!(report.cheats.entries(), 3);
        assert_eq!(report.cheat_files_unmatched, 1);
        assert!(load(&[]).unwrap_err().contains("invalid cheat file"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn apply_title_mods_enforces_real_directories_bounds_and_build_id_parsing() {
        let root =
            std::env::temp_dir().join(format!("viberden_w26c_mods_err_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let mut exefs = ExefsExtracted {
            npdm_bytes: Vec::new(),
            modules: Vec::new(),
        };
        let mut empty_layers = Vec::new();

        // Missing title_id directory inside existing mod_dir returns empty report cleanly.
        let none_rep =
            apply_title_mods(&root, 0x0100_9999_9999_0000, &mut exefs, &mut empty_layers).unwrap();
        assert_eq!(none_rep.to_string(), ModLoadReport::default().to_string());
        assert!(apply_title_mods(&root.join("missing"), 1, &mut exefs, &mut empty_layers).is_err());

        // extract_nso_build_id_hex rejects non-NSO0 and all-zero build IDs.
        assert_eq!(super::extract_nso_build_id_hex(b"NOT_NSO"), None);
        let mut zero_nso = vec![0u8; 0x80];
        zero_nso[0..4].copy_from_slice(b"NSO0");
        assert_eq!(super::extract_nso_build_id_hex(&zero_nso), None);
        zero_nso[0x40] = 0xAB;
        assert!(
            super::extract_nso_build_id_hex(&zero_nso)
                .expect("hex")
                .starts_with("AB00")
        );

        // Regular files in place of <TITLE_ID>, exefs, or romfs directories fail closed.
        let file_tid = 0x0100_1111_2222_0000u64;
        fs::write(root.join(format!("{file_tid:016X}")), b"not_a_dir").unwrap();
        assert!(
            apply_title_mods(&root, file_tid, &mut exefs, &mut empty_layers)
                .unwrap_err()
                .contains("must be a real directory")
        );

        let bad_exefs_tid = 0x0100_1111_3333_0000u64;
        let bad_exefs_mod = root.join(format!("{bad_exefs_tid:016X}")).join("01_bad");
        fs::create_dir_all(&bad_exefs_mod).unwrap();
        fs::write(bad_exefs_mod.join("exefs"), b"not_a_dir").unwrap();
        assert!(
            apply_title_mods(&root, bad_exefs_tid, &mut exefs, &mut empty_layers)
                .unwrap_err()
                .contains("must be a real directory")
        );

        let bad_romfs_tid = 0x0100_1111_4444_0000u64;
        let bad_romfs_mod = root.join(format!("{bad_romfs_tid:016X}")).join("01_bad");
        fs::create_dir_all(&bad_romfs_mod).unwrap();
        fs::write(bad_romfs_mod.join("romfs"), b"not_a_dir").unwrap();
        assert!(
            apply_title_mods(&root, bad_romfs_tid, &mut exefs, &mut empty_layers)
                .unwrap_err()
                .contains("must be a real directory")
        );

        // read_contained_file_bounded rejects oversized file BEFORE reading.
        let big_file = root.join("tiny.bin");
        fs::write(&big_file, b"12345").unwrap();
        let canon = fs::canonicalize(&root).unwrap();
        assert!(
            super::read_contained_file_bounded(&big_file, &canon, 4, "test")
                .unwrap_err()
                .contains("exceeds limit")
        );
        assert_eq!(
            super::read_contained_file_bounded(&big_file, &canon, 5, "test").unwrap(),
            b"12345"
        );
        // Decompressed NSO size limit boundary (exact MAX ok, MAX+1 fails closed).
        super::check_decompressed_nso_limit(super::MAX_EXEFS_SECTION_BYTES).unwrap();
        assert!(
            super::check_decompressed_nso_limit(super::MAX_EXEFS_SECTION_BYTES + 1)
                .unwrap_err()
                .contains("exceeds limit")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pchtxt_nsobid_requires_unique_build_id_match_without_stem_fallback() {
        let root =
            std::env::temp_dir().join(format!("viberden_w26d1_b1_nsobid_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let tid = 0x0100_5555_6666_0000_u64;
        let mod_exefs = root
            .join(format!("{tid:016X}"))
            .join("01_patch")
            .join("exefs");
        fs::create_dir_all(&mod_exefs).unwrap();

        let make_nso_with_bid = |bid_prefix: [u8; 4], fill: u8| -> Vec<u8> {
            let mut nso = vec![0_u8; 0x200];
            nso[0..4].copy_from_slice(b"NSO0");
            nso[0x10..0x14].copy_from_slice(&0x100_u32.to_le_bytes()); // text file off
            nso[0x18..0x1C].copy_from_slice(&0x100_u32.to_le_bytes()); // text size
            nso[0x40..0x44].copy_from_slice(&bid_prefix);
            nso[0x60..0x64].copy_from_slice(&0x100_u32.to_le_bytes()); // text file size
            nso[0x100..0x200].fill(fill);
            nso
        };

        // 1. #310 [B1]: `main.pchtxt` with mismatched `@nsobid-CAFEBABE` MUST NOT fall back to `main` stem.
        let main_orig = make_nso_with_bid([0xDE, 0xAD, 0xBE, 0xEF], 0x11);
        let mut exefs = ExefsExtracted {
            npdm_bytes: Vec::new(),
            modules: vec![ExefsModuleInput {
                name: String::from("main"),
                bytes: main_orig.clone(),
            }],
        };
        let mut layers = Vec::new();
        fs::write(
            mod_exefs.join("main.pchtxt"),
            "@nsobid-CAFEBABE\n@enabled\n00000104 3344\n",
        )
        .unwrap();
        let err = apply_title_mods(&root, tid, &mut exefs, &mut layers).unwrap_err();
        assert!(err.contains("CAFEBABE"), "unexpected error: {err}");
        assert_eq!(exefs.modules[0].bytes[0x104..0x106], [0x11, 0x11]);
        assert_eq!(exefs.modules[0].bytes, main_orig);

        // 2. Positive case: `@nsobid-DEADBEEF` in `fps_mod.pchtxt` (unrelated stem) applies cleanly to `main`.
        fs::remove_file(mod_exefs.join("main.pchtxt")).unwrap();
        fs::write(
            mod_exefs.join("fps_mod.pchtxt"),
            "@nsobid-DEADBEEF\n@enabled\n00000104 3344\n",
        )
        .unwrap();
        let rep = apply_title_mods(&root, tid, &mut exefs, &mut layers).unwrap();
        assert_eq!(rep.binary_patches_applied, 1);
        assert_eq!(exefs.modules[0].bytes[0x104..0x106], [0x33, 0x44]);

        // 3. Ambiguous prefix: 2 modules sharing `ABCD` prefix + `@nsobid-ABCD` fails closed leaving both intact.
        fs::remove_file(mod_exefs.join("fps_mod.pchtxt")).unwrap();
        fs::write(
            mod_exefs.join("ambig.pchtxt"),
            "@nsobid-ABCD\n@enabled\n00000104 7788\n",
        )
        .unwrap();
        let m0 = make_nso_with_bid([0xAB, 0xCD, 0x11, 0x11], 0x22);
        let m1 = make_nso_with_bid([0xAB, 0xCD, 0x22, 0x22], 0x55);
        let mut exefs_ambig = ExefsExtracted {
            npdm_bytes: Vec::new(),
            modules: vec![
                ExefsModuleInput {
                    name: String::from("main"),
                    bytes: m0.clone(),
                },
                ExefsModuleInput {
                    name: String::from("subsdk0"),
                    bytes: m1.clone(),
                },
            ],
        };
        let ambig_err = apply_title_mods(&root, tid, &mut exefs_ambig, &mut layers).unwrap_err();
        assert!(
            ambig_err.contains("ambiguously matches 2"),
            "unexpected error: {ambig_err}"
        );
        assert_eq!(exefs_ambig.modules[0].bytes, m0);
        assert_eq!(exefs_ambig.modules[1].bytes, m1);

        // Empty explicit @nsobid fails closed without falling back to stem.
        assert!(
            super::find_patch_target_module(
                &mut exefs_ambig.modules,
                "main",
                Some(""),
                std::path::Path::new("main.pchtxt"),
            )
            .unwrap_err()
            .contains("invalid @nsobid")
        );
        assert_build_id_stem_and_len_cap_guards(&mut exefs.modules);

        let _ = fs::remove_dir_all(&root);
    }

    fn assert_build_id_stem_and_len_cap_guards(modules: &mut [ExefsModuleInput]) {
        assert!(
            super::find_patch_target_module(
                modules,
                "main",
                Some("DEADBEEF_BAD"),
                std::path::Path::new("main.pchtxt"),
            )
            .unwrap_err()
            .contains("invalid @nsobid")
        );

        // Stem-only fallback (nso_build_id == None):
        // - Empty stem must NOT match an NSO via empty prefix;
        // - Non-matching stem must fail closed;
        // - Short build-ID stem prefix matches `bid.starts_with(&target_bid)`;
        // - Exact 64-hex build-ID stem matches;
        // - 65-hex build-ID (both @nsobid and stem fallback) MUST fail closed and leave NSO untouched (#315 [B4]).
        assert!(
            super::find_patch_target_module(modules, "", None, std::path::Path::new(".ips"))
                .is_err()
        );
        assert!(
            super::find_patch_target_module(
                modules,
                "CAFEBABE",
                None,
                std::path::Path::new("CAFEBABE.ips"),
            )
            .is_err()
        );
        assert_eq!(
            super::find_patch_target_module(
                modules,
                "DEADBEEF",
                None,
                std::path::Path::new("DEADBEEF.ips"),
            )
            .unwrap()
            .name,
            "main"
        );
        let exact_64_bid = format!("DEADBEEF{}", "00".repeat(28));
        assert_eq!(exact_64_bid.len(), 64);
        assert_eq!(
            super::find_patch_target_module(
                modules,
                &exact_64_bid,
                None,
                std::path::Path::new("full.ips"),
            )
            .unwrap()
            .name,
            "main"
        );
        assert_eq!(
            super::find_patch_target_module(
                modules,
                "main",
                Some(&exact_64_bid),
                std::path::Path::new("exact64.pchtxt"),
            )
            .unwrap()
            .name,
            "main"
        );
        let overlong_65_bid = format!("{exact_64_bid}0");
        assert_eq!(overlong_65_bid.len(), 65);
        let bytes_before = modules[0].bytes.clone();
        assert!(
            super::find_patch_target_module(
                modules,
                "main",
                Some(&overlong_65_bid),
                std::path::Path::new("overlong.pchtxt"),
            )
            .unwrap_err()
            .contains("invalid @nsobid")
        );
        assert!(
            super::find_patch_target_module(
                modules,
                &overlong_65_bid,
                None,
                std::path::Path::new("overlong.ips"),
            )
            .is_err()
        );
        assert_eq!(modules[0].bytes, bytes_before);
    }
}
