//! Host `LayeredFS` + IPS/IPS32/PCHTXT mod loader for `viberden-cli --mod-dir`.
//!
//! Scans `<mod_dir>/<TITLE_ID_UPPER_HEX>/<mod_name>/` in deterministic lexicographic order,
//! applying:
//! - `exefs/main.npdm` and canonical NSO replacements (`rtld`, `main`, `subsdk0..9`, `sdk`)
//! - `exefs/*.ips` (IPS/IPS32) and `exefs/*.pchtxt` (Atmosphère) binary patches onto matching NSOs
//! - `romfs/` directory trees layered onto `OverlayRomFsStorage`
//!
//! Fails closed on symlinks, path traversal, unreadable files, or invalid patches, and always
//! returns an explicit [`ModLoadReport`] so applied mod counts are logged visibly.

use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use viberden_hos::container::{ExefsExtracted, apply_patch, parse_ips_or_ips32, parse_pchtxt};
use viberden_hos::loader::{EXEFS_NSO_LOAD_ORDER, ExefsModuleInput};
use viberden_hos::services::{MemoryStorage, RomFsEntry, VirtualStorage, build_romfs_image};

/// Summary of mods applied for a single title launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ModLoadReport {
    /// Number of mod subdirectories scanned under `<mod_dir>/<TITLE_ID>/`.
    pub(crate) mods_loaded: usize,
    /// Number of `romfs/` files layered onto `OverlayRomFsStorage`.
    pub(crate) romfs_files_overlaid: usize,
    /// Number of `exefs/` files (`main.npdm` or NSO modules) replaced.
    pub(crate) exefs_files_replaced: usize,
    /// Number of IPS/IPS32/PCHTXT patch chunks applied to NSO modules.
    pub(crate) binary_patches_applied: usize,
}

impl fmt::Display for ModLoadReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "mods_loaded={} romfs_files_overlaid={} exefs_files_replaced={} binary_patches_applied={}",
            self.mods_loaded,
            self.romfs_files_overlaid,
            self.exefs_files_replaced,
            self.binary_patches_applied
        )
    }
}

/// Scans `<mod_dir>/<TITLE_ID_UPPER_HEX>/<mod_name>/` in sorted order and applies `ExeFS`
/// replacements, IPS/IPS32/PCHTXT patches, and `LayeredFS` `romfs/` overlays.
pub(crate) fn apply_title_mods(
    mod_dir: &Path,
    title_id: u64,
    exefs: &mut ExefsExtracted,
    romfs_layers: &mut Vec<Arc<dyn VirtualStorage>>,
) -> Result<ModLoadReport, String> {
    if !mod_dir.is_dir() {
        return Err(format!(
            "`--mod-dir` `{}` is not an existing directory",
            mod_dir.display()
        ));
    }
    let title_dir = mod_dir.join(format!("{title_id:016X}"));
    if !title_dir.exists() {
        return Ok(ModLoadReport::default());
    }
    let meta = fs::symlink_metadata(&title_dir).map_err(|err| {
        format!(
            "failed to inspect mod title directory `{}`: {err}",
            title_dir.display()
        )
    })?;
    if !meta.file_type().is_dir() {
        return Err(format!(
            "mod title path `{}` must be a real directory",
            title_dir.display()
        ));
    }

    let mut mod_entries: Vec<(String, std::path::PathBuf)> = Vec::new();
    for entry in fs::read_dir(&title_dir)
        .map_err(|err| format!("failed to read `{}`: {err}", title_dir.display()))?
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
        if fmeta.is_dir() {
            let name = entry.file_name().to_string_lossy().into_owned();
            mod_entries.push((name, path));
        }
    }
    mod_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut report = ModLoadReport::default();
    for (_mod_name, mod_path) in mod_entries {
        report.mods_loaded = report.mods_loaded.saturating_add(1);
        let exefs_dir = mod_path.join("exefs");
        if exefs_dir.exists() {
            apply_mod_exefs_dir(&exefs_dir, exefs, &mut report)?;
        }
        let romfs_dir = mod_path.join("romfs");
        if romfs_dir.exists() {
            let mut entries = Vec::new();
            collect_romfs_mod_entries(&romfs_dir, "", &mut entries)?;
            if !entries.is_empty() {
                report.romfs_files_overlaid =
                    report.romfs_files_overlaid.saturating_add(entries.len());
                let image = build_romfs_image(&entries).map_err(|err| {
                    format!(
                        "failed to build mod RomFS layer from `{}`: {err}",
                        romfs_dir.display()
                    )
                })?;
                romfs_layers.push(Arc::new(MemoryStorage::new(image)));
            }
        }
    }
    Ok(report)
}

fn apply_mod_exefs_dir(
    exefs_dir: &Path,
    exefs: &mut ExefsExtracted,
    report: &mut ModLoadReport,
) -> Result<(), String> {
    let meta = fs::symlink_metadata(exefs_dir)
        .map_err(|err| format!("failed to stat `{}`: {err}", exefs_dir.display()))?;
    if !meta.file_type().is_dir() {
        return Err(format!(
            "mod exefs path `{}` must be a real directory",
            exefs_dir.display()
        ));
    }
    let mut files: Vec<(String, std::path::PathBuf)> = Vec::new();
    for entry in fs::read_dir(exefs_dir)
        .map_err(|err| format!("failed to read `{}`: {err}", exefs_dir.display()))?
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
        if fmeta.is_file() {
            let name = entry.file_name().to_string_lossy().into_owned();
            files.push((name, path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    // Apply file replacements first, then binary patches (so patches apply to replaced NSOs too).
    let mut patch_files = Vec::new();
    for (name, path) in files {
        if name == "main.npdm" {
            exefs.npdm_bytes = fs::read(&path)
                .map_err(|err| format!("failed to read mod `{}`: {err}", path.display()))?;
            report.exefs_files_replaced = report.exefs_files_replaced.saturating_add(1);
        } else if EXEFS_NSO_LOAD_ORDER.contains(&name.as_str()) {
            let bytes = fs::read(&path)
                .map_err(|err| format!("failed to read mod `{}`: {err}", path.display()))?;
            replace_or_insert_nso(exefs, name, bytes);
            report.exefs_files_replaced = report.exefs_files_replaced.saturating_add(1);
        } else if has_ext_ci(&name, ".ips") || has_ext_ci(&name, ".pchtxt") {
            patch_files.push((name, path));
        }
    }

    for (name, path) in patch_files {
        let applied = apply_single_exefs_patch(&name, &path, exefs)?;
        report.binary_patches_applied = report.binary_patches_applied.saturating_add(applied);
    }
    Ok(())
}

fn apply_single_exefs_patch(
    name: &str,
    path: &Path,
    exefs: &mut ExefsExtracted,
) -> Result<usize, String> {
    let (parsed_patch, stem) = if has_ext_ci(name, ".ips") {
        let raw = fs::read(path)
            .map_err(|err| format!("failed to read IPS patch `{}`: {err}", path.display()))?;
        let parsed = parse_ips_or_ips32(&raw)
            .map_err(|err| format!("invalid IPS patch `{}`: {err}", path.display()))?;
        let stem = name.get(..name.len().saturating_sub(4)).unwrap_or(name);
        (parsed, stem)
    } else {
        let text = fs::read_to_string(path)
            .map_err(|err| format!("failed to read PCHTXT patch `{}`: {err}", path.display()))?;
        let parsed = parse_pchtxt(&text)
            .map_err(|err| format!("invalid PCHTXT patch `{}`: {err}", path.display()))?;
        let stem = name.get(..name.len().saturating_sub(7)).unwrap_or(name);
        (parsed, stem)
    };

    let target_bid = parsed_patch
        .nso_build_id
        .as_deref()
        .map_or_else(|| stem.to_ascii_uppercase(), str::to_ascii_uppercase);

    let module = exefs
        .modules
        .iter_mut()
        .find(|m| {
            m.name.eq_ignore_ascii_case(stem)
                || (!target_bid.is_empty()
                    && extract_nso_build_id_hex(&m.bytes).is_some_and(|bid| {
                        !bid.is_empty()
                            && (bid.starts_with(&target_bid) || target_bid.starts_with(&bid))
                    }))
        })
        .ok_or_else(|| {
            format!(
                "patch `{}` does not match any loaded ExeFS NSO module (stem=`{stem}`, nsobid=`{target_bid}`)",
                path.display()
            )
        })?;

    apply_patch(&mut module.bytes, &parsed_patch).map_err(|err| {
        format!(
            "failed to apply patch `{}` to `{}`: {err}",
            path.display(),
            module.name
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
    // NSO0 header stores the 32-byte module/build ID at offset 0x40..0x60.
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

fn collect_romfs_mod_entries(
    dir: &Path,
    prefix: &str,
    out: &mut Vec<RomFsEntry>,
) -> Result<(), String> {
    let meta = fs::symlink_metadata(dir)
        .map_err(|err| format!("failed to stat `{}`: {err}", dir.display()))?;
    if !meta.file_type().is_dir() {
        return Err(format!(
            "mod romfs path `{}` must be a real directory",
            dir.display()
        ));
    }
    let mut children: Vec<(String, std::path::PathBuf, bool)> = Vec::new();
    for entry in
        fs::read_dir(dir).map_err(|err| format!("failed to read `{}`: {err}", dir.display()))?
    {
        let entry = entry.map_err(|err| format!("failed to read romfs mod entry: {err}"))?;
        let path = entry.path();
        let fmeta = fs::symlink_metadata(&path)
            .map_err(|err| format!("failed to stat `{}`: {err}", path.display()))?;
        if fmeta.file_type().is_symlink() {
            return Err(format!(
                "refusing symlink inside mod romfs: `{}`",
                path.display()
            ));
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        children.push((name, path, fmeta.is_dir()));
    }
    children.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path, is_dir) in children {
        let rel = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if is_dir {
            collect_romfs_mod_entries(&path, &rel, out)?;
        } else {
            let data = fs::read(&path)
                .map_err(|err| format!("failed to read mod file `{}`: {err}", path.display()))?;
            out.push(RomFsEntry { path: rel, data });
        }
    }
    Ok(())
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
    use viberden_hos::loader::ExefsModuleInput;
    use viberden_hos::services::{
        MemoryStorage, OverlayRomFsStorage, RomFsEntry, RomFsView, VirtualStorage,
        build_romfs_image,
    };

    use super::{ModLoadReport, apply_title_mods};

    #[test]
    fn apply_title_mods_layers_romfs_replaces_exefs_and_applies_ips_and_pchtxt() {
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

        fs::write(mod_a.join("romfs").join("sub").join("cfg.txt"), b"MOD_CFG").unwrap();
        fs::write(mod_a.join("exefs").join("subsdk0"), b"MOD_SUBSDK0").unwrap();

        // Build synthetic NSO0 main with build ID 0xDEADBEEF...
        let mut main_nso = vec![0u8; 0x80];
        main_nso[0..4].copy_from_slice(b"NSO0");
        main_nso[0x40..0x44].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

        // IPS patch targeting main by name stem ("main.ips") writing 0x11, 0x22 at 0x60.
        let mut ips = Vec::new();
        ips.extend_from_slice(&IPS_MAGIC);
        ips.extend_from_slice(&[0x00, 0x00, 0x60, 0x00, 0x02, 0x11, 0x22]);
        ips.extend_from_slice(&IPS_EOF);
        fs::write(mod_a.join("exefs").join("main.ips"), &ips).unwrap();

        // PCHTXT patch targeting main by @nsobid-DEADBEEF writing 0x33, 0x44 at 0x64.
        fs::write(
            mod_b.join("exefs").join("fps.pchtxt"),
            "@nsobid-DEADBEEF\n@enabled\n00000064 3344\n",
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
            report,
            ModLoadReport {
                mods_loaded: 2,
                romfs_files_overlaid: 1,
                exefs_files_replaced: 1,
                binary_patches_applied: 2,
            }
        );
        assert!(format!("{report}").contains("binary_patches_applied=2"));
        assert_eq!(exefs.modules.len(), 2);
        assert_eq!(exefs.modules[0].name, "main");
        assert_eq!(&exefs.modules[0].bytes[0x60..0x62], &[0x11, 0x22]);
        assert_eq!(&exefs.modules[0].bytes[0x64..0x66], &[0x33, 0x44]);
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

        // Missing title_id directory inside existing mod_dir returns empty report cleanly.
        let mut empty_layers = Vec::new();
        let none_rep =
            apply_title_mods(&root, 0x0100_9999_9999_0000, &mut exefs, &mut empty_layers).unwrap();
        assert_eq!(none_rep, ModLoadReport::default());

        // Missing mod_dir root fails closed.
        assert!(
            apply_title_mods(
                &root.join("does_not_exist"),
                tid,
                &mut exefs,
                &mut empty_layers
            )
            .is_err()
        );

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

        let _ = fs::remove_dir_all(&root);
    }
}
