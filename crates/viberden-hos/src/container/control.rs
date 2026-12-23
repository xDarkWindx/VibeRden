//! Title, version, icon and NPDM of an `.nsp`/`.xci`, for the game library.
//!
//! Reads only the NCA headers, the `Control` NCA's small `RomFS` and the `Program` NCA's
//! `main.npdm`, so a multi-gigabyte package costs a few small reads.

use std::io::{Read, Seek, SeekFrom};

use crate::container::keys::KeySet;
use crate::container::nca::{NCA_HEADER_SIZE, NcaArchive, NcaContentType};
use crate::container::nsp::{TicketInfo, find_ticket_titlekey, parse_common_ticket};
use crate::container::pfs0::{PFS0_MAGIC, Pfs0Archive};
use crate::container::xci::XciArchive;
use crate::container::{ContainerError, read_array, read_u32_le, read_u64_le};

const MAX_TICKET_BYTES: u64 = 4096;
const MAX_ICON_BYTES: u64 = 4 * 1024 * 1024;
const MAX_NPDM_BYTES: usize = 1024 * 1024;
const MAX_FILE_META_BYTES: u64 = 1024 * 1024;
const NACP_SIZE: u64 = 0x4000;
const NACP_TITLE_SIZE: usize = 0x300;
const NACP_TITLE_COUNT: usize = 16;
const NACP_NAME_SIZE: usize = 0x200;
const NACP_PUBLISHER_SIZE: usize = 0x100;
const NACP_VERSION_OFFSET: usize = 0x3060;
const NACP_VERSION_SIZE: usize = 0x10;
const ROMFS_HEADER_SIZE: usize = 0x50;
const ROMFS_FILE_ENTRY_SIZE: usize = 0x20;

/// What the library shows about one package.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PackageControl {
    /// Program ID.
    pub title_id: u64,
    /// Name in the first language that has one (American English comes first).
    pub title: Option<String>,
    /// Publisher in the same language as `title`.
    pub publisher: Option<String>,
    /// Display version (e.g. `1.0.0`).
    pub version: Option<String>,
    /// JPEG icon.
    pub icon: Option<Vec<u8>>,
    /// Raw `main.npdm`, which tells the target platform.
    pub npdm: Option<Vec<u8>>,
}

struct PackageFile {
    name: String,
    offset: u64,
    size: u64,
}

struct NcaLocation {
    offset: u64,
    size: u64,
    title_id: u64,
    rights_id: [u8; 16],
}

/// Reads the control data of an `.nsp` or `.xci` stream, told apart by magic bytes.
pub fn read_package_control<R: Read + Seek>(
    mut reader: R,
    keys: &KeySet,
) -> Result<PackageControl, ContainerError> {
    let mut magic = [0u8; 4];
    reader.seek(SeekFrom::Start(0))?;
    reader.read_exact(&mut magic)?;
    let (mut reader, files) = if magic == PFS0_MAGIC {
        let nsp = Pfs0Archive::open(reader)?;
        let mut files = Vec::with_capacity(nsp.entries().len());
        for e in nsp.entries() {
            files.push(PackageFile {
                name: e.name.to_ascii_lowercase(),
                offset: nsp.entry_stream_offset(e)?,
                size: e.size,
            });
        }
        (nsp.into_inner(), files)
    } else {
        let secure = XciArchive::open(reader)?.open_secure_partition()?;
        let mut files = Vec::with_capacity(secure.entries().len());
        for e in secure.entries() {
            files.push(PackageFile {
                name: e.name.to_ascii_lowercase(),
                offset: secure.entry_stream_offset(e)?,
                size: e.size,
            });
        }
        (secure.into_inner(), files)
    };

    let mut tickets = Vec::new();
    for f in files.iter().filter(|f| has_extension(&f.name, "tik")) {
        let raw = read_at(&mut reader, f.offset, f.size, MAX_TICKET_BYTES)?;
        // A personalized ticket only matters if the control NCA needs it, which fails below.
        if let Ok(ticket) = parse_common_ticket(&raw) {
            tickets.push(ticket);
        }
    }

    let (mut control, mut program) = (None::<NcaLocation>, None::<NcaLocation>);
    let min_size = u64::try_from(NCA_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
    for f in files
        .iter()
        .filter(|f| has_extension(&f.name, "nca") && f.size >= min_size)
    {
        let mut raw = [0u8; NCA_HEADER_SIZE];
        reader.seek(SeekFrom::Start(f.offset))?;
        reader.read_exact(&mut raw)?;
        let header = NcaArchive::<R>::parse_header_only(&raw, keys)?;
        let slot = match header.content_type {
            NcaContentType::Control => &mut control,
            NcaContentType::Program => &mut program,
            _ => continue,
        };
        // A package may hold several programs; the lowest ID is the one the console lists.
        if slot.as_ref().is_none_or(|s| header.title_id < s.title_id) {
            *slot = Some(NcaLocation {
                offset: f.offset,
                size: f.size,
                title_id: header.title_id,
                rights_id: header.rights_id,
            });
        }
    }

    let control = control.ok_or(ContainerError::InvalidField("package has no control nca"))?;
    let mut out = read_control_romfs(&mut reader, &control, keys, &tickets)?;
    out.title_id = control.title_id;
    if let Some(program) = program {
        out.npdm = open_nca(&mut reader, &program, keys, &tickets)?.read_npdm(MAX_NPDM_BYTES)?;
    }
    Ok(out)
}

fn open_nca<'r, R: Read + Seek>(
    reader: &'r mut R,
    nca: &NcaLocation,
    keys: &KeySet,
    tickets: &[TicketInfo],
) -> Result<NcaArchive<&'r mut R>, ContainerError> {
    let titlekey = find_ticket_titlekey(tickets, nca.rights_id);
    NcaArchive::open(reader, nca.offset, nca.size, keys, titlekey)
}

fn read_control_romfs<R: Read + Seek>(
    reader: &mut R,
    location: &NcaLocation,
    keys: &KeySet,
    tickets: &[TicketInfo],
) -> Result<PackageControl, ContainerError> {
    let nca = open_nca(reader, location, keys, tickets)?;
    let region = nca
        .romfs_view()?
        .ok_or(ContainerError::InvalidField("control nca missing romfs"))?;
    if region.compression.is_some() {
        return Err(ContainerError::InvalidField("compressed control romfs"));
    }
    let mut romfs = region.open_reader(nca.into_inner(), location.offset)?;

    let mut out = PackageControl::default();
    let mut icon: Option<(bool, u64, u64)> = None;
    for (name, offset, size) in romfs_files(&mut romfs)? {
        if name == "control.nacp" {
            let nacp = read_at(&mut romfs, offset, size.min(NACP_SIZE), NACP_SIZE)?;
            read_nacp(&nacp, &mut out);
        } else if name.starts_with("icon_") {
            let preferred = name == "icon_AmericanEnglish.dat";
            if preferred || icon.is_none() {
                icon = Some((preferred, offset, size));
            }
        }
    }
    if let Some((_, offset, size)) = icon {
        out.icon = Some(read_at(&mut romfs, offset, size, MAX_ICON_BYTES)?);
    }
    Ok(out)
}

/// Walks the `RomFS` file table: `(name, offset in the image, size)`. A control image is flat.
fn romfs_files<R: Read + Seek>(romfs: &mut R) -> Result<Vec<(String, u64, u64)>, ContainerError> {
    let mut header = [0u8; ROMFS_HEADER_SIZE];
    romfs.seek(SeekFrom::Start(0))?;
    romfs.read_exact(&mut header)?;
    let table_offset = read_u64_le(&header, 0x38)?;
    let table_size = read_u64_le(&header, 0x40)?;
    let data_offset = read_u64_le(&header, 0x48)?;
    let table = read_at(romfs, table_offset, table_size, MAX_FILE_META_BYTES)?;

    let mut files = Vec::new();
    let mut at = 0usize;
    while at < table.len() {
        let field = |offset: usize| at.checked_add(offset).ok_or(ContainerError::Overflow);
        let offset = read_u64_le(&table, field(0x08)?)?;
        let size = read_u64_le(&table, field(0x10)?)?;
        let name_len = usize::try_from(read_u32_le(&table, field(0x1C)?)?)
            .map_err(|_| ContainerError::Overflow)?;
        let name_start = field(ROMFS_FILE_ENTRY_SIZE)?;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or(ContainerError::Overflow)?;
        let name = table
            .get(name_start..name_end)
            .ok_or(ContainerError::InvalidField("romfs file name"))?;
        files.push((
            String::from_utf8_lossy(name).into_owned(),
            data_offset
                .checked_add(offset)
                .ok_or(ContainerError::Overflow)?,
            size,
        ));
        at = name_end
            .checked_next_multiple_of(4)
            .ok_or(ContainerError::Overflow)?;
    }
    Ok(files)
}

fn has_extension(name: &str, extension: &str) -> bool {
    std::path::Path::new(name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(extension))
}

fn read_nacp(nacp: &[u8], out: &mut PackageControl) {
    let found = nacp
        .as_chunks::<NACP_TITLE_SIZE>()
        .0
        .iter()
        .take(NACP_TITLE_COUNT)
        .find_map(|entry| {
            let name = read_text::<NACP_NAME_SIZE>(entry, 0)?;
            Some((
                name,
                read_text::<NACP_PUBLISHER_SIZE>(entry, NACP_NAME_SIZE),
            ))
        });
    if let Some((title, publisher)) = found {
        out.title = Some(title);
        out.publisher = publisher;
    }
    out.version = read_text::<NACP_VERSION_SIZE>(nacp, NACP_VERSION_OFFSET);
}

/// Zero-terminated UTF-8 text of a fixed field; `None` when it is blank or not text.
fn read_text<const N: usize>(data: &[u8], offset: usize) -> Option<String> {
    let field = read_array::<N>(data, offset).ok()?;
    let text = std::str::from_utf8(field.split(|&b| b == 0).next()?).ok()?;
    let text = text.trim();
    (!text.is_empty() && !text.contains(char::is_control)).then(|| text.to_owned())
}

fn read_at<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    size: u64,
    limit: u64,
) -> Result<Vec<u8>, ContainerError> {
    let len = usize::try_from(size).map_err(|_| ContainerError::Overflow)?;
    if size > limit {
        return Err(ContainerError::LimitExceeded {
            what: "package metadata file",
            limit: usize::try_from(limit).unwrap_or(usize::MAX),
            actual: len,
        });
    }
    reader.seek(SeekFrom::Start(offset))?;
    let mut out = vec![0u8; len];
    reader.read_exact(&mut out)?;
    Ok(out)
}
