//! Game metadata & artwork extraction: `.nro` `ASET`/`NACP`, `main.npdm`, `.nsp`/`.xci` Title IDs,
//! and Vibeden-compatible external `library-metadata/` + `media/` resolution.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use viberden_theme::{LibraryMetadata, MAX_METADATA_BYTES, parse_library_metadata};

/// Maximum embedded `.nro` ASET icon size (`4 MiB`).
pub(crate) const MAX_NRO_ICON_BYTES: u32 = 4 * 1024 * 1024;

/// Maximum `NACP` payload read from `.nro` (`0x4000` bytes).
const MAX_NRO_NACP_BYTES: usize = 0x4000;

/// Lazy artwork source resolved during scanning and decoded on-demand when visible.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum ArtSource {
    /// External PNG/JPEG file on disk (e.g. `<meta_dir>/media/<16HEX>/cover.jpg`).
    File(PathBuf),
    /// Embedded JPEG slice inside a `.nro` `ASET` section.
    NroEmbedded {
        /// Path to the `.nro` file.
        nro_path: PathBuf,
        /// Byte offset of JPEG data inside the `.nro` file.
        offset: u64,
        /// Byte length of JPEG data (`<= 4 MiB`).
        len: u32,
    },
}

impl ArtSource {
    /// Stable cache key for [`crate::assets::ThemeAssetCache`].
    #[must_use]
    pub(crate) fn cache_key(&self) -> String {
        match self {
            Self::File(path) => format!("art::file::{}", path.display()),
            Self::NroEmbedded {
                nro_path,
                offset,
                len,
            } => format!("art::nro::{}::{offset}::{len}", nro_path.display()),
        }
    }
}

/// Resolved artwork slots following Vibeden `media_provider.cpp` priority.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct GameArtwork {
    /// Preferred preview art (`cover` -> `screenshot` -> `icon` -> embedded `.nro` icon).
    pub(crate) preview: Option<ArtSource>,
    /// Preferred square/card thumbnail (`cover` -> `icon` -> embedded `.nro` icon -> `screenshot`).
    pub(crate) thumbnail: Option<ArtSource>,
    /// Box art.
    pub(crate) cover: Option<ArtSource>,
    /// Screenshot.
    pub(crate) screenshot: Option<ArtSource>,
    /// Transparent logo.
    pub(crate) logo: Option<ArtSource>,
    /// Icon, from the metadata folder or the package itself.
    pub(crate) icon: Option<ArtSource>,
}

/// Extracted `.nro` `ASET` metadata and embedded icon location.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct NroAsetInfo {
    /// First non-empty UTF-8 title from `NACP` (`0x000..0x200`).
    pub(crate) title: Option<String>,
    /// First non-empty UTF-8 author/developer from `NACP` (`0x200..0x300`).
    pub(crate) author: Option<String>,
    /// Absolute file `(offset, len)` of embedded JPEG icon if valid and `<= 4 MiB`.
    pub(crate) icon_slice: Option<(u64, u32)>,
}

/// Extracted `ExeFS` `main.npdm` identity.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct NpdmInfo {
    /// 64-bit Program / Title ID from `ACI0`.
    pub(crate) title_id: Option<u64>,
    /// Title name from `META` (`0x20..0x30`).
    pub(crate) title_name: Option<String>,
}

/// Reads `.nro` `ASET` header + `NACP` title/author + embedded icon slice from disk without loading
/// the full file into memory.
#[must_use]
pub(crate) fn read_nro_aset_from_file(path: &Path) -> Option<NroAsetInfo> {
    let mut file = File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut nro_hdr = [0u8; 0x20];
    file.read_exact(&mut nro_hdr).ok()?;
    if nro_hdr.get(0x10..0x14) != Some(b"NRO0".as_slice()) {
        return None;
    }
    let nro_size = u64::from(read_le_u32(&nro_hdr, 0x18)?);
    if nro_size.saturating_add(0x28) > file_len {
        return None;
    }
    file.seek(SeekFrom::Start(nro_size)).ok()?;
    let mut aset_hdr = [0u8; 0x28];
    file.read_exact(&mut aset_hdr).ok()?;
    if aset_hdr.get(0x00..0x04) != Some(b"ASET".as_slice()) {
        return None;
    }

    let icon_rel = read_le_u64(&aset_hdr, 0x08)?;
    let icon_size = read_le_u64(&aset_hdr, 0x10)?;
    let nacp_rel = read_le_u64(&aset_hdr, 0x18)?;
    let nacp_size = read_le_u64(&aset_hdr, 0x20)?;

    let icon_slice =
        validate_slice(nro_size, icon_rel, icon_size, file_len).and_then(|(off, len)| {
            u32::try_from(len)
                .ok()
                .filter(|&n| n > 0 && n <= MAX_NRO_ICON_BYTES)
                .map(|n| (off, n))
        });

    let mut info = NroAsetInfo {
        title: None,
        author: None,
        icon_slice,
    };

    if let Some((nacp_off, nacp_len)) = validate_slice(nro_size, nacp_rel, nacp_size, file_len) {
        let to_read = usize::try_from(nacp_len)
            .unwrap_or(0)
            .min(MAX_NRO_NACP_BYTES);
        if to_read >= 0x300 && file.seek(SeekFrom::Start(nacp_off)).is_ok() {
            let mut buf = vec![0u8; to_read];
            if file.read_exact(&mut buf).is_ok() {
                let (title, author) = parse_nacp_title_author(&buf);
                info.title = title;
                info.author = author;
            }
        }
    }
    Some(info)
}

/// Pure in-memory `.nro` `ASET` + `NACP` parser (used directly in unit tests).
#[cfg(test)]
#[must_use]
pub(crate) fn parse_nro_aset_bytes(bytes: &[u8]) -> Option<NroAsetInfo> {
    if bytes.get(0x10..0x14) != Some(b"NRO0".as_slice()) {
        return None;
    }
    let nro_size = usize::try_from(read_le_u32(bytes, 0x18)?).ok()?;
    let aset = bytes.get(nro_size..)?;
    if aset.get(0x00..0x04) != Some(b"ASET".as_slice()) {
        return None;
    }
    let file_len = u64::try_from(bytes.len()).ok()?;
    let nro_size_u64 = u64::try_from(nro_size).ok()?;
    let icon_rel = read_le_u64(aset, 0x08)?;
    let icon_size = read_le_u64(aset, 0x10)?;
    let nacp_rel = read_le_u64(aset, 0x18)?;
    let nacp_size = read_le_u64(aset, 0x20)?;

    let icon_slice =
        validate_slice(nro_size_u64, icon_rel, icon_size, file_len).and_then(|(off, len)| {
            u32::try_from(len)
                .ok()
                .filter(|&n| n > 0 && n <= MAX_NRO_ICON_BYTES)
                .map(|n| (off, n))
        });

    let (title, author) = validate_slice(nro_size_u64, nacp_rel, nacp_size, file_len)
        .and_then(|(off, len)| {
            let start = usize::try_from(off).ok()?;
            let count = usize::try_from(len).ok()?.min(MAX_NRO_NACP_BYTES);
            let end = start.checked_add(count)?;
            bytes.get(start..end)
        })
        .map_or((None, None), parse_nacp_title_author);

    Some(NroAsetInfo {
        title,
        author,
        icon_slice,
    })
}

/// Parses `ExeFS` `main.npdm` (`META` + `ACI0`) to extract Title ID and title name.
#[must_use]
pub(crate) fn parse_npdm_bytes(bytes: &[u8]) -> Option<NpdmInfo> {
    if bytes.get(0x00..0x04) != Some(b"META".as_slice()) {
        return None;
    }
    let title_name = bytes.get(0x20..0x30).and_then(read_c_utf8);
    let aci_off = usize::try_from(read_le_u32(bytes, 0x70)?).ok()?;
    let aci = bytes.get(aci_off..)?;
    let title_id = if aci.get(0x00..0x04) == Some(b"ACI0".as_slice()) {
        read_le_u64(aci, 0x10)
    } else {
        None
    };
    Some(NpdmInfo {
        title_id,
        title_name,
    })
}

/// Extracts a 16-hex Title ID from `[0100...]` brackets in a filename or a bare 16-hex folder name.
#[must_use]
pub(crate) fn extract_title_id_from_name(name: &str) -> Option<u64> {
    let trimmed = name.trim();
    if trimmed.len() == 16 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return u64::from_str_radix(trimmed, 16).ok();
    }
    let mut rest = trimmed;
    while let Some(open) = rest.find('[') {
        let after = rest.get(open.saturating_add(1)..)?;
        let Some(close) = after.find(']') else {
            break;
        };
        let inside = after.get(..close)?.trim();
        if inside.len() == 16 && inside.bytes().all(|b| b.is_ascii_hexdigit()) {
            return u64::from_str_radix(inside, 16).ok();
        }
        rest = after.get(close.saturating_add(1)..)?;
    }
    None
}

/// Returns true for base application Title IDs (low 12 bits `== 0x000`).
///
/// Updates (`...800`) and DLCs (`...001..`) return `false` so they never duplicate base games.
#[must_use]
pub(crate) const fn is_base_title_id(title_id: u64) -> bool {
    title_id.trailing_zeros() >= 12
}

/// Formats a 64-bit Title ID as 16 uppercase hex digits.
#[must_use]
pub(crate) fn format_title_id(title_id: u64) -> String {
    format!("{title_id:016X}")
}

/// Strips release tags like `[0100...]`, `[v0]`, `[US]`, `[APP]`, `(nsw2u.com)` from a filename stem.
#[must_use]
pub(crate) fn clean_filename_title(stem: &str) -> String {
    let mut out = String::with_capacity(stem.len());
    let mut bracket_depth: usize = 0;
    let mut paren_buf = String::new();
    let mut in_paren = false;

    for ch in stem.chars() {
        if ch == '[' {
            bracket_depth = bracket_depth.saturating_add(1);
            continue;
        }
        if ch == ']' {
            bracket_depth = bracket_depth.saturating_sub(1);
            continue;
        }
        if bracket_depth > 0 {
            continue;
        }
        if ch == '(' && !in_paren {
            in_paren = true;
            paren_buf.clear();
            continue;
        }
        if ch == ')' && in_paren {
            in_paren = false;
            let lower = paren_buf.to_ascii_lowercase();
            let is_noise = lower.contains(".com")
                || lower.contains(".net")
                || lower.contains(".org")
                || lower.contains("nsw")
                || matches!(
                    lower.as_str(),
                    "us" | "usa" | "eu" | "eur" | "jp" | "jpn" | "world"
                );
            if !is_noise && !paren_buf.trim().is_empty() {
                out.push('(');
                out.push_str(&paren_buf);
                out.push(')');
            }
            paren_buf.clear();
            continue;
        }
        if in_paren {
            paren_buf.push(ch);
        } else {
            out.push(ch);
        }
    }

    let collapsed: Vec<&str> = out.split_whitespace().collect();
    let cleaned = collapsed.join(" ");
    if cleaned.is_empty() {
        stem.trim().to_owned()
    } else {
        cleaned
    }
}

/// Resolves the Vibeden-compatible metadata/artwork root directory (`user/config`).
#[must_use]
pub(crate) fn resolve_metadata_root(configured: Option<&str>) -> Option<PathBuf> {
    if let Some(raw) = configured
        && !raw.trim().is_empty()
    {
        let path = PathBuf::from(raw);
        if path.is_dir() {
            return Some(path);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("config");
        if sibling.is_dir() {
            return Some(sibling);
        }
    }
    None
}

/// Loads and merges `<meta_root>/library-metadata/<16HEX>/metadata.json` over `scraped/metadata.json`.
#[must_use]
pub(crate) fn load_external_metadata(
    meta_root: &Path,
    title_id_hex: &str,
) -> Option<LibraryMetadata> {
    let base_dir = meta_root.join("library-metadata").join(title_id_hex);
    let manual = read_meta_file(&base_dir.join("metadata.json"));
    let scraped = read_meta_file(&base_dir.join("scraped").join("metadata.json"));
    match (manual, scraped) {
        (Some(m), Some(s)) => Some(m.merge_over(&s)),
        (Some(m), None) => Some(m),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    }
}

/// Resolves artwork sources following Vibeden `media_provider.cpp` priority:
/// `cover` -> `screenshot` -> `icon` -> embedded `.nro` ASET icon.
#[must_use]
pub(crate) fn resolve_artwork(
    meta_root: Option<&Path>,
    title_id_hex: Option<&str>,
    embedded_icon: Option<ArtSource>,
) -> GameArtwork {
    let mut cover = None;
    let mut screenshot = None;
    let mut icon = None;
    let mut logo = None;

    if let (Some(root), Some(tid)) = (meta_root, title_id_hex) {
        let dir = root.join("media").join(tid);
        cover = find_media_image(&dir, "cover").map(ArtSource::File);
        screenshot = find_media_image(&dir, "screenshot").map(ArtSource::File);
        icon = find_media_image(&dir, "icon").map(ArtSource::File);
        logo = find_media_image(&dir, "logo").map(ArtSource::File);
    }
    let icon = icon.or(embedded_icon);

    let preview = cover
        .clone()
        .or_else(|| screenshot.clone())
        .or_else(|| icon.clone());
    let thumbnail = cover
        .clone()
        .or_else(|| icon.clone())
        .or_else(|| screenshot.clone());

    GameArtwork {
        preview,
        thumbnail,
        cover,
        screenshot,
        logo,
        icon,
    }
}

fn find_media_image(media_dir: &Path, stem: &str) -> Option<PathBuf> {
    let candidates = [
        media_dir.join(format!("{stem}.png")),
        media_dir.join(format!("{stem}.jpg")),
        media_dir.join("scraped").join(format!("{stem}.png")),
        media_dir.join("scraped").join(format!("{stem}.jpg")),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn read_meta_file(path: &Path) -> Option<LibraryMetadata> {
    let meta = fs::metadata(path).ok()?;
    if meta.len() > u64::try_from(MAX_METADATA_BYTES).unwrap_or(16_384) {
        return None;
    }
    let raw = fs::read_to_string(path).ok()?;
    parse_library_metadata(&raw).ok()
}

fn parse_nacp_title_author(nacp: &[u8]) -> (Option<String>, Option<String>) {
    // NACP starts with 16 language entries of 0x300 bytes each (0x200 title + 0x100 author).
    let mut title = None;
    let mut author = None;
    for entry_idx in 0..16usize {
        let base = entry_idx.saturating_mul(0x300);
        let Some(entry) = nacp.get(base..base.saturating_add(0x300)) else {
            break;
        };
        if title.is_none() {
            title = entry.get(0x000..0x200).and_then(read_c_utf8);
        }
        if author.is_none() {
            author = entry.get(0x200..0x300).and_then(read_c_utf8);
        }
        if title.is_some() && author.is_some() {
            break;
        }
    }
    (title, author)
}

fn read_c_utf8(slice: &[u8]) -> Option<String> {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let text = std::str::from_utf8(slice.get(..end)?).ok()?.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

fn validate_slice(base: u64, rel: u64, len: u64, file_len: u64) -> Option<(u64, u64)> {
    let off = base.checked_add(rel)?;
    let end = off.checked_add(len)?;
    (len > 0 && end <= file_len).then_some((off, len))
}

fn read_le_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let arr: [u8; 4] = bytes.get(off..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_le_u64(bytes: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let arr: [u8; 8] = bytes.get(off..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_nro_aset_extracts_title_author_and_icon_slice() {
        let nro_size = 0x40u32;
        let icon_off = 0x38u64;
        let icon_bytes = b"\xFF\xD8\xFF\xE0FAKEJPG";
        let nacp_off = icon_off + u64::try_from(icon_bytes.len()).unwrap();
        let nacp_len = 0x300u64;

        let mut buf =
            vec![0u8; usize::try_from(u64::from(nro_size) + nacp_off + nacp_len).unwrap()];
        buf[0x10..0x14].copy_from_slice(b"NRO0");
        buf[0x18..0x1C].copy_from_slice(&nro_size.to_le_bytes());

        let a = usize::try_from(nro_size).unwrap();
        buf[a..a + 4].copy_from_slice(b"ASET");
        buf[a + 0x08..a + 0x10].copy_from_slice(&icon_off.to_le_bytes());
        buf[a + 0x10..a + 0x18].copy_from_slice(&(icon_bytes.len() as u64).to_le_bytes());
        buf[a + 0x18..a + 0x20].copy_from_slice(&nacp_off.to_le_bytes());
        buf[a + 0x20..a + 0x28].copy_from_slice(&nacp_len.to_le_bytes());

        let i_start = a + usize::try_from(icon_off).unwrap();
        buf[i_start..i_start + icon_bytes.len()].copy_from_slice(icon_bytes);

        let n_start = a + usize::try_from(nacp_off).unwrap();
        buf[n_start..n_start + 13].copy_from_slice(b"Homebrew Demo");
        buf[n_start + 0x200..n_start + 0x20A].copy_from_slice(b"Dev Studio");

        let info = parse_nro_aset_bytes(&buf).unwrap();
        assert_eq!(info.title.as_deref(), Some("Homebrew Demo"));
        assert_eq!(info.author.as_deref(), Some("Dev Studio"));
        assert_eq!(
            info.icon_slice,
            Some((
                u64::from(nro_size) + icon_off,
                u32::try_from(icon_bytes.len()).unwrap()
            ))
        );
    }

    #[test]
    fn artwork_slots_stay_apart_and_the_metadata_folder_wins_over_the_package() {
        let root = std::env::temp_dir().join(format!("viberden-art-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let media = root.join("media").join("0100ABCDEF012000");
        fs::create_dir_all(&media).unwrap();
        let file = |name: &str| Some(ArtSource::File(media.join(name)));
        let embedded = ArtSource::File(PathBuf::from("embedded.jpg"));
        let resolve = || {
            resolve_artwork(
                Some(&root),
                Some("0100ABCDEF012000"),
                Some(embedded.clone()),
            )
        };

        let art = resolve();
        assert_eq!(art.icon, Some(embedded.clone()));
        assert_eq!(art.preview, art.icon);
        assert_eq!(art.thumbnail, art.icon);
        assert_eq!((art.cover, art.screenshot, art.logo), (None, None, None));

        fs::write(media.join("screenshot.png"), b"x").unwrap();
        let art = resolve();
        assert_eq!(art.preview, file("screenshot.png"));
        assert_eq!(art.thumbnail, Some(embedded.clone()));

        for name in ["cover.jpg", "icon.jpg", "logo.png"] {
            fs::write(media.join(name), b"x").unwrap();
        }
        let art = resolve();
        assert_eq!(art.icon, file("icon.jpg"));
        assert_eq!(art.logo, file("logo.png"));
        assert_eq!(art.screenshot, file("screenshot.png"));
        assert_eq!((&art.preview, &art.thumbnail), (&art.cover, &art.cover));
        assert_eq!(art.cover, file("cover.jpg"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_npdm_extracts_title_id_and_name() {
        let mut buf = vec![0u8; 0x100];
        buf[0x00..0x04].copy_from_slice(b"META");
        buf[0x20..0x2B].copy_from_slice(b"Application");
        buf[0x70..0x74].copy_from_slice(&0x80u32.to_le_bytes());
        buf[0x80..0x84].copy_from_slice(b"ACI0");
        let tid = 0x0400_4860_24DE_C000u64;
        buf[0x90..0x98].copy_from_slice(&tid.to_le_bytes());

        let info = parse_npdm_bytes(&buf).unwrap();
        assert_eq!(info.title_id, Some(tid));
        assert_eq!(info.title_name.as_deref(), Some("Application"));
        assert!(is_base_title_id(tid));
    }

    #[test]
    fn nsp_title_id_filtering_and_filename_cleaning() {
        let base_name = "Super Adventure [0100ABCDEF012000][v0][US](nsw2u.com)";
        let upd_name = "Super Adventure [0100ABCDEF012800][v65536]";
        let dlc_name = "Super Adventure DLC [0100ABCDEF012001][v0]";

        let base_tid = extract_title_id_from_name(base_name).unwrap();
        let upd_tid = extract_title_id_from_name(upd_name).unwrap();
        let dlc_tid = extract_title_id_from_name(dlc_name).unwrap();

        assert!(is_base_title_id(base_tid));
        assert!(!is_base_title_id(upd_tid));
        assert!(!is_base_title_id(dlc_tid));
        assert_eq!(format_title_id(base_tid), "0100ABCDEF012000");
        assert_eq!(clean_filename_title(base_name), "Super Adventure");
        assert_eq!(
            extract_title_id_from_name("04007EF01F8AE000"),
            Some(0x0400_7EF0_1F8A_E000)
        );
    }
}
