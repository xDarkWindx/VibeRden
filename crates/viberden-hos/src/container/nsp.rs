//! Pure-Rust streaming Nintendo Submission Package (`.nsp`) Program extractor
//! and Switch common ticket (`.tik`) parser.

use std::fmt;
use std::io::{Read, Seek};

use crate::container::keys::KeySet;
use crate::container::nca::{
    ExefsExtracted, NCA_HEADER_SIZE, NcaArchive, NcaContentType, NcaFsType, NcaHeaderInfo,
    NcaRomFsRegion,
};
use crate::container::pfs0::Pfs0Archive;
use crate::container::{ContainerError, read_array, read_u32_le};

const MAX_TICKET_BYTES: usize = 4096;
const TICKET_COMMON_KEY_TYPE: u8 = 0;

/// Parsed Nintendo Switch common ticket (`.tik`) entry.
///
/// [`fmt::Debug`] redacts `encrypted_titlekey`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TicketInfo {
    /// 16-byte NCA rights ID (`TicketData + 0x160`; `0x2A0` in RSA-2048 tickets).
    pub rights_id: [u8; 16],
    /// Encrypted 16-byte common titlekey (`TicketData + 0x40`; `0x180` in RSA-2048 tickets).
    pub encrypted_titlekey: [u8; 16],
}

impl fmt::Debug for TicketInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TicketInfo")
            .field("rights_id", &self.rights_id)
            .field("encrypted_titlekey", &"<redacted>")
            .finish()
    }
}

/// Parses a Nintendo Switch common `.tik` file, extracting `(rights_id, encrypted_titlekey)`.
///
/// Supports RSA-4096 (`0x10000`/`0x10003`), RSA-2048 (`0x10001`/`0x10004`, where
/// titlekey is at `0x180` and `rights_id` at `0x2A0`), and ECDSA (`0x10002`/`0x10005`).
pub fn parse_common_ticket(bytes: &[u8]) -> Result<TicketInfo, ContainerError> {
    let sig_type = read_u32_le(bytes, 0)?;
    let data_offset: usize = match sig_type {
        0x0001_0000 | 0x0001_0003 => 0x240,
        0x0001_0001 | 0x0001_0004 => 0x140,
        0x0001_0002 | 0x0001_0005 => 0x080,
        _ => return Err(ContainerError::InvalidField("ticket signature_type")),
    };

    let titlekey_off = data_offset
        .checked_add(0x40)
        .ok_or(ContainerError::Overflow)?;
    let key_type_off = data_offset
        .checked_add(0x141)
        .ok_or(ContainerError::Overflow)?;
    let rights_id_off = data_offset
        .checked_add(0x160)
        .ok_or(ContainerError::Overflow)?;

    let encrypted_titlekey = read_array::<16>(bytes, titlekey_off)?;
    let key_type = *bytes.get(key_type_off).ok_or(ContainerError::Truncated {
        needed: u64::try_from(key_type_off.saturating_add(1)).unwrap_or(u64::MAX),
        actual: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
    })?;
    if key_type != TICKET_COMMON_KEY_TYPE {
        return Err(ContainerError::InvalidField(
            "personalized ticket unsupported",
        ));
    }
    let rights_id = read_array::<16>(bytes, rights_id_off)?;

    Ok(TicketInfo {
        rights_id,
        encrypted_titlekey,
    })
}

/// Lazy `RomFS` descriptor extracted from a `Data`, `PublicData`, or `Program` NCA inside an
/// `.nsp` or `.xci` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractedRomFs {
    /// 64-bit content / title ID from the NCA header.
    pub title_id: u64,
    /// Byte offset of the NCA inside the outer `.nsp` or `.xci` stream.
    pub nca_offset: u64,
    /// Lazy IVFC level-6 `RomFS` byte range and CTR state.
    pub region: NcaRomFsRegion,
}

/// Extracted `Program` metadata, `ExeFS` modules, and lazy `RomFS` descriptor from an `.nsp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedNspProgram {
    /// 64-bit program / title ID from the `Program` NCA header.
    pub title_id: u64,
    /// Extracted `main.npdm` + canonical NSO modules ready for [`crate::loader::plan_exefs_load`].
    pub exefs: ExefsExtracted,
    /// Optional lazy IVFC level-6 `RomFS` byte range and CTR state.
    pub romfs_region: Option<NcaRomFsRegion>,
    /// Byte offset of the `Program` `.nca` inside the outer `.nsp` stream.
    pub program_nca_offset: u64,
    /// Byte length of the `Program` `.nca` inside the outer `.nsp` stream.
    pub program_nca_size: u64,
}

/// Streaming `.nsp` program extractor.
///
/// Inspects only the outer `PFS0` header, `.tik` entries, and the `0xC00`-byte
/// header of each `.nca` entry, so multi-gigabyte `.nsp` files are never loaded into RAM.
#[derive(Debug, Clone, Copy, Default)]
pub struct NspProgramExtractor;

impl NspProgramExtractor {
    /// Extracts the first program ([`Self::extract_program`] with index 0).
    pub fn extract<R: Read + Seek>(
        reader: R,
        keys: &KeySet,
    ) -> Result<ExtractedNspProgram, ContainerError> {
        Self::extract_program(reader, keys, 0)
    }

    /// Extracts the `ExeFS` and lazy `RomFS` descriptor of program `index` from an `.nsp` stream.
    pub fn extract_program<R: Read + Seek>(
        reader: R,
        keys: &KeySet,
        index: u8,
    ) -> Result<ExtractedNspProgram, ContainerError> {
        let mut pfs0 = Pfs0Archive::open(reader)?;
        let entries = pfs0.entries().to_vec();

        // 1. Parse all common `.tik` entries inside the NSP.
        let mut tickets = Vec::new();
        for entry in &entries {
            if has_ascii_extension(&entry.name, ".tik") {
                let raw_tik = pfs0.read_entry_bounded(entry, MAX_TICKET_BYTES)?;
                if let Ok(ticket) = parse_common_ticket(&raw_tik) {
                    tickets.push(ticket);
                }
            }
        }

        // 2. Locate the Program NCA by decrypting only the 0xC00-byte header of each `.nca`.
        let mut programs = Vec::new();
        for entry in &entries {
            if !has_ascii_extension(&entry.name, ".nca") {
                continue;
            }
            let min_hdr = u64::try_from(NCA_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
            if entry.size < min_hdr {
                continue;
            }
            let mut raw_header = [0u8; NCA_HEADER_SIZE];
            pfs0.read_entry_range_exact(entry, 0, &mut raw_header)?;
            let hdr_info = NcaArchive::<R>::parse_header_only(&raw_header, keys)?;
            if hdr_info.content_type == NcaContentType::Program {
                programs.push((hdr_info.title_id, (entry, hdr_info.rights_id)));
            }
        }

        let (entry, rights_id) = pick_program(&programs, index)?;
        let (program_nca_offset, program_nca_size) = (pfs0.entry_stream_offset(entry)?, entry.size);
        let ticket_titlekey = find_ticket_titlekey(&tickets, rights_id);

        let inner_reader = pfs0.into_inner();
        let mut nca = NcaArchive::open(
            inner_reader,
            program_nca_offset,
            program_nca_size,
            keys,
            ticket_titlekey,
        )?;
        let title_id = nca.header().title_id;
        let exefs = nca.read_exefs_files()?;
        let romfs_region = nca.romfs_view()?;

        Ok(ExtractedNspProgram {
            title_id,
            exefs,
            romfs_region,
            program_nca_offset,
            program_nca_size,
        })
    }

    /// Extracts the first `Data`, `PublicData`, or `Program` NCA `RomFS` region from an `.nsp`
    /// stream (used for DLC / add-on content overlays).
    pub fn extract_romfs_region<R: Read + Seek>(
        reader: R,
        keys: &KeySet,
    ) -> Result<ExtractedRomFs, ContainerError> {
        let mut pfs0 = Pfs0Archive::open(reader)?;
        let entries = pfs0.entries().to_vec();

        let mut tickets = Vec::new();
        for entry in &entries {
            if has_ascii_extension(&entry.name, ".tik") {
                let raw_tik = pfs0.read_entry_bounded(entry, MAX_TICKET_BYTES)?;
                if let Ok(ticket) = parse_common_ticket(&raw_tik) {
                    tickets.push(ticket);
                }
            }
        }

        let min_hdr = u64::try_from(NCA_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
        let mut data_candidate = None;
        let mut program_fallback = None;
        for entry in &entries {
            if !has_ascii_extension(&entry.name, ".nca") {
                continue;
            }
            if entry.size < min_hdr {
                continue;
            }
            let mut raw_header = [0u8; NCA_HEADER_SIZE];
            pfs0.read_entry_range_exact(entry, 0, &mut raw_header)?;
            let hdr_info = NcaArchive::<R>::parse_header_only(&raw_header, keys)?;
            if !nca_has_romfs_section(&hdr_info) {
                continue;
            }
            match hdr_info.content_type {
                NcaContentType::Data | NcaContentType::PublicData => {
                    let nca_offset = pfs0.entry_stream_offset(entry)?;
                    data_candidate = Some((nca_offset, entry.size, hdr_info.rights_id));
                    break;
                }
                NcaContentType::Program => {
                    let nca_offset = pfs0.entry_stream_offset(entry)?;
                    let _ = program_fallback.get_or_insert((
                        nca_offset,
                        entry.size,
                        hdr_info.rights_id,
                    ));
                }
                _ => {}
            }
        }

        let (nca_offset, nca_size, rights_id) = data_candidate
            .or(program_fallback)
            .ok_or(ContainerError::InvalidField("nsp missing romfs nca"))?;
        let ticket_titlekey = find_ticket_titlekey(&tickets, rights_id);
        let inner_reader = pfs0.into_inner();
        let nca = NcaArchive::open(inner_reader, nca_offset, nca_size, keys, ticket_titlekey)?;
        let title_id = nca.header().title_id;
        let region = nca
            .romfs_view()?
            .ok_or(ContainerError::InvalidField("nca missing romfs section"))?;
        Ok(ExtractedRomFs {
            title_id,
            nca_offset,
            region,
        })
    }
}

/// Program `index` among the ones of a package, each with its ID. Programs of one title (the games
/// of a collection) differ in the last digits of the ID and come in any order in the file. The only
/// program of a package is index 0 whatever its ID, except in an update, which may bring any one of
/// a collection.
pub(crate) fn pick_program<T: Copy>(programs: &[(u64, T)], index: u8) -> Result<T, ContainerError> {
    const INDEX_MASK: u64 = 0xFF;
    const UPDATE_BIT: u64 = 0x800;
    if let ([(id, only)], 0) = (programs, index)
        && id & UPDATE_BIT == 0
    {
        return Ok(*only);
    }
    let &(first_id, _) = programs.first().ok_or(ContainerError::MissingProgramNca)?;
    programs
        .iter()
        .find(|(id, _)| id & INDEX_MASK == u64::from(index))
        .map(|&(_, program)| program)
        .ok_or(ContainerError::MissingProgram { index, first_id })
}

pub(crate) fn nca_has_romfs_section(hdr_info: &NcaHeaderInfo) -> bool {
    hdr_info
        .fs_headers
        .iter()
        .flatten()
        .any(|h| h.fs_type == NcaFsType::RomFs)
}

pub(crate) fn find_ticket_titlekey(
    tickets: &[TicketInfo],
    rights_id: [u8; 16],
) -> Option<[u8; 16]> {
    if rights_id == [0u8; 16] {
        return None;
    }
    tickets
        .iter()
        .find(|t| t.rights_id == rights_id)
        .map(|t| t.encrypted_titlekey)
}

fn has_ascii_extension(name: &str, ext: &str) -> bool {
    name.len() >= ext.len()
        && name
            .get(name.len().saturating_sub(ext.len())..)
            .is_some_and(|tail| tail.eq_ignore_ascii_case(ext))
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;
    use std::io::{Cursor, Read, Seek, SeekFrom};

    use super::{NspProgramExtractor, TicketInfo, parse_common_ticket};
    use crate::container::ContainerError;
    use crate::container::crypto::{Aes128, CryptoError, NintendoAes128Xts, aes_128_ctr_apply};
    use crate::container::keys::KeySet;
    use crate::container::nca::{
        IVFC_MAGIC, NCA_HEADER_SIZE, NCA_MEDIA_UNIT_SIZE, NCA3_MAGIC, NcaArchive, NcaContentType,
        NcaEncryptionType, NcaSectionCrypto, NcaSectionReader,
    };
    use crate::container::pfs0::build_synthetic_pfs0;
    use crate::container::{XciProgramExtractor, build_synthetic_xci, read_package_control};

    struct SyntheticNcaSpec<'a> {
        content_type: NcaContentType,
        title_id: u64,
        key_generation_old: u8,
        key_generation_new: u8,
        rights_id: [u8; 16],
        encryption_type: u8,
        exefs_files: Option<&'a [(&'a str, &'a [u8])]>,
        romfs_payload: Option<&'a [u8]>,
        section_key_plain: [u8; 16],
        kak_app: [u8; 16],
        header_key: [u8; 32],
    }

    fn align_up_media(len: usize) -> usize {
        let rem = len & 0x1ff;
        if rem == 0 {
            len
        } else {
            len.saturating_add(0x200usize.saturating_sub(rem))
        }
    }

    fn build_synthetic_nca(spec: &SyntheticNcaSpec<'_>) -> Vec<u8> {
        let mut header = [0u8; NCA_HEADER_SIZE];
        header[0x200..0x204].copy_from_slice(&NCA3_MAGIC);
        header[0x205] = spec.content_type as u8;
        header[0x206] = spec.key_generation_old;
        header[0x210..0x218].copy_from_slice(&spec.title_id.to_le_bytes());
        header[0x220] = spec.key_generation_new;
        header[0x230..0x240].copy_from_slice(&spec.rights_id);

        // Encrypt section_key_plain into key area slot 2 (0x320..0x330) with kak_app.
        let enc_slot2 = Aes128::new(&spec.kak_app).encrypt_block(&spec.section_key_plain);
        header[0x320..0x330].copy_from_slice(&enc_slot2);

        let mut body = Vec::new();
        let mut next_sector: u32 = u32::try_from(NCA_HEADER_SIZE / 0x200).unwrap_or(6);

        // Section 0: ExeFS (PFS0 with HierarchicalSha256)
        if let Some(files) = spec.exefs_files {
            let pfs0 = build_synthetic_pfs0(files);
            let hash_table_pad = 0x200usize;
            let mut section_bytes = vec![0u8; hash_table_pad];
            section_bytes.extend_from_slice(&pfs0);
            let aligned_len = align_up_media(section_bytes.len());
            section_bytes.resize(aligned_len, 0);

            let start_sector = next_sector;
            let sector_count = u32::try_from(aligned_len / 0x200).unwrap_or(0);
            let end_sector = start_sector.saturating_add(sector_count);
            next_sector = end_sector;

            // FsInfo[0] at 0x240
            header[0x240..0x244].copy_from_slice(&start_sector.to_le_bytes());
            header[0x244..0x248].copy_from_slice(&end_sector.to_le_bytes());

            // NcaFsHeader[0] at 0x400
            let fs0 = &mut header[0x400..0x600];
            fs0[0x00..0x02].copy_from_slice(&2u16.to_le_bytes());
            fs0[0x02] = 1; // PartitionFs
            fs0[0x03] = 2; // HierarchicalSha256
            fs0[0x04] = spec.encryption_type;
            fs0[0x28..0x2C].copy_from_slice(&0x1000u32.to_le_bytes());
            fs0[0x2C..0x30].copy_from_slice(&2u32.to_le_bytes()); // layer_count = 2
            fs0[0x40..0x48].copy_from_slice(&(hash_table_pad as u64).to_le_bytes());
            fs0[0x48..0x50].copy_from_slice(&(pfs0.len() as u64).to_le_bytes());
            let upper_iv_le: u64 = 0x0102_0304_0506_0708;
            fs0[0x140..0x148].copy_from_slice(&upper_iv_le.to_le_bytes());

            if spec.encryption_type == NcaEncryptionType::AesCtr as u8 {
                let nca_sec_offset = u64::from(start_sector) * NCA_MEDIA_UNIT_SIZE;
                aes_128_ctr_apply(
                    &spec.section_key_plain,
                    upper_iv_le.to_be_bytes(),
                    nca_sec_offset,
                    &mut section_bytes,
                );
            }
            body.extend_from_slice(&section_bytes);
        }

        // Section 1: RomFS (IVFC level-6)
        if let Some(romfs) = spec.romfs_payload {
            let ivfc_prefix_len = 0x400usize;
            let mut section_bytes = vec![0u8; ivfc_prefix_len];
            section_bytes.extend_from_slice(romfs);
            let aligned_len = align_up_media(section_bytes.len());
            section_bytes.resize(aligned_len, 0);

            let start_sector = next_sector;
            let sector_count = u32::try_from(aligned_len / 0x200).unwrap_or(0);
            let end_sector = start_sector.saturating_add(sector_count);

            // FsInfo[1] at 0x250
            header[0x250..0x254].copy_from_slice(&start_sector.to_le_bytes());
            header[0x254..0x258].copy_from_slice(&end_sector.to_le_bytes());

            // NcaFsHeader[1] at 0x600
            let fs1 = &mut header[0x600..0x800];
            fs1[0x00..0x02].copy_from_slice(&2u16.to_le_bytes());
            fs1[0x02] = 0; // RomFs
            fs1[0x03] = 3; // HierarchicalIntegrity (IVFC)
            fs1[0x04] = spec.encryption_type;
            fs1[0x08..0x0C].copy_from_slice(&IVFC_MAGIC);
            fs1[0x0C..0x10].copy_from_slice(&0x20000u32.to_le_bytes());
            fs1[0x14..0x18].copy_from_slice(&7u32.to_le_bytes()); // max_layers = 7 -> level 6 at index 5 (0x18 + 5*0x18 = 0x90)
            fs1[0x90..0x98].copy_from_slice(&(ivfc_prefix_len as u64).to_le_bytes());
            fs1[0x98..0xA0].copy_from_slice(&(romfs.len() as u64).to_le_bytes());
            let upper_iv_le: u64 = 0x1122_3344_5566_7788;
            fs1[0x140..0x148].copy_from_slice(&upper_iv_le.to_le_bytes());

            if spec.encryption_type == NcaEncryptionType::AesCtr as u8 {
                let nca_sec_offset = u64::from(start_sector) * NCA_MEDIA_UNIT_SIZE;
                aes_128_ctr_apply(
                    &spec.section_key_plain,
                    upper_iv_le.to_be_bytes(),
                    nca_sec_offset,
                    &mut section_bytes,
                );
            }
            body.extend_from_slice(&section_bytes);
        }

        let total_size = u64::try_from(NCA_HEADER_SIZE.saturating_add(body.len())).unwrap_or(0);
        header[0x208..0x210].copy_from_slice(&total_size.to_le_bytes());

        // Encrypt 0xC00 header with Nintendo AES-128-XTS.
        let xts = NintendoAes128Xts::new(&spec.header_key);
        let _ = xts.encrypt_sectors(0, &mut header);

        let mut full = Vec::with_capacity(NCA_HEADER_SIZE.saturating_add(body.len()));
        full.extend_from_slice(&header);
        full.extend_from_slice(&body);
        full
    }

    fn build_synthetic_rsa2048_ticket(rights_id: [u8; 16], enc_titlekey: [u8; 16]) -> Vec<u8> {
        let mut tik = vec![0u8; 0x400];
        tik[0..4].copy_from_slice(&0x0001_0004u32.to_le_bytes()); // RSA-2048-SHA256
        tik[0x180..0x190].copy_from_slice(&enc_titlekey);
        tik[0x281] = 0; // Common
        tik[0x2A0..0x2B0].copy_from_slice(&rights_id);
        tik
    }

    fn test_keys() -> (KeySet, [u8; 32], [u8; 16], [u8; 16]) {
        let header_key = [0x21u8; 32];
        let kak_app = [0x32u8; 16];
        let titlekek = [0x43u8; 16];
        let mut keys = KeySet {
            header_key: Some(header_key),
            ..KeySet::default()
        };
        keys.key_area_key_application[2] = Some(kak_app);
        keys.titlekek[2] = Some(titlekek);
        (keys, header_key, kak_app, titlekek)
    }

    /// Flat `RomFS` image: header, file table, data.
    fn build_flat_romfs(files: &[(&str, &[u8])]) -> Vec<u8> {
        let (mut table, mut data) = (Vec::new(), Vec::new());
        for (name, bytes) in files {
            let mut entry = vec![0u8; 0x20];
            entry[0x08..0x10].copy_from_slice(&(data.len() as u64).to_le_bytes());
            entry[0x10..0x18].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            entry[0x1C..0x20].copy_from_slice(&u32::try_from(name.len()).unwrap().to_le_bytes());
            entry.extend_from_slice(name.as_bytes());
            entry.resize(entry.len().next_multiple_of(4), 0);
            table.extend_from_slice(&entry);
            data.extend_from_slice(bytes);
        }
        let mut image = vec![0u8; 0x50];
        image[0x38..0x40].copy_from_slice(&0x50u64.to_le_bytes());
        image[0x40..0x48].copy_from_slice(&(table.len() as u64).to_le_bytes());
        image[0x48..0x50].copy_from_slice(&(table.len() as u64).saturating_add(0x50).to_le_bytes());
        image.extend_from_slice(&table);
        image.extend_from_slice(&data);
        image
    }

    #[test]
    fn package_control_reads_title_icon_and_npdm_from_nsp_and_xci() {
        let (keys, header_key, kak_app, titlekek) = test_keys();
        let section_key = [0x9du8; 16];
        let rights_id = [0x5au8; 16];
        let mut nacp = vec![0u8; 0x4000];
        // American English is blank: the next language that has a name is used, with its publisher.
        nacp[0x300..0x306].copy_from_slice(b" Name ");
        nacp[0x500..0x503].copy_from_slice(b"Pub");
        nacp[0x3060..0x3065].copy_from_slice(b"1.2.3");
        let romfs = build_flat_romfs(&[
            ("icon_Japanese.dat", b"JP-ICON"),
            ("control.nacp", &nacp),
            ("icon_AmericanEnglish.dat", b"US-ICON!"),
            ("icon_French.dat", b"FR"),
        ]);
        let nca = |content_type, title_id, rights_id, romfs_payload| {
            build_synthetic_nca(&SyntheticNcaSpec {
                content_type,
                title_id,
                key_generation_old: 3,
                key_generation_new: 0,
                rights_id,
                encryption_type: NcaEncryptionType::AesCtr as u8,
                exefs_files: (content_type == NcaContentType::Program)
                    .then_some(&[("main", b"CODE".as_slice()), ("main.npdm", b"META-NPDM")]),
                romfs_payload,
                section_key_plain: section_key,
                kak_app,
                header_key,
            })
        };
        let control = nca(
            NcaContentType::Control,
            0x0100_0000_0001_0000,
            [0; 16],
            Some(&romfs[..]),
        );
        let second = nca(
            NcaContentType::Control,
            0x0100_0000_0001_0001,
            [0; 16],
            None,
        );
        let program = nca(
            NcaContentType::Program,
            0x0100_0000_0001_0000,
            rights_id,
            None,
        );
        let ticket = build_synthetic_rsa2048_ticket(
            rights_id,
            Aes128::new(&titlekek).encrypt_block(&section_key),
        );
        let files: [(&str, &[u8]); 4] = [
            ("second.nca", &second),
            ("control.nca", &control),
            ("program.nca", &program),
            ("key.tik", &ticket),
        ];
        for image in [build_synthetic_pfs0(&files), build_synthetic_xci(&files)] {
            let read = read_package_control(Cursor::new(image), &keys).unwrap();
            assert_eq!(read.title_id, 0x0100_0000_0001_0000);
            assert_eq!(read.title.as_deref(), Some("Name"));
            assert_eq!(read.publisher.as_deref(), Some("Pub"));
            assert_eq!(read.version.as_deref(), Some("1.2.3"));
            assert_eq!(read.icon.as_deref(), Some(b"US-ICON!".as_slice()));
            assert_eq!(read.npdm.as_deref(), Some(b"META-NPDM".as_slice()));
        }

        // The games of a collection are programs of the same title and may come first in the file.
        let games = [0x0100_0000_0001_0001, 0x0100_0000_0001_0002]
            .map(|id| nca(NcaContentType::Program, id, rights_id, None));
        let files: [(&str, &[u8]); 4] = [
            ("game_2.nca", &games[1]),
            ("program.nca", &program),
            ("game.nca", &games[0]),
            ("key.tik", &ticket),
        ];
        let nsp = build_synthetic_pfs0(&files);
        let xci = build_synthetic_xci(&files);
        let missing = |index, first: u64| ContainerError::MissingProgram {
            index,
            first_id: 0x0100_0000_0001_0000 | first,
        };
        for (index, id) in [
            (0, Some(0x0100_0000_0001_0000)),
            (1, Some(0x0100_0000_0001_0001)),
            (2, Some(0x0100_0000_0001_0002)),
            (3, None),
        ] {
            for program in [
                NspProgramExtractor::extract_program(Cursor::new(&nsp), &keys, index),
                XciProgramExtractor::extract_program(Cursor::new(&xci), &keys, index),
            ] {
                match program {
                    Ok(program) => assert_eq!(Some(program.title_id), id),
                    Err(err) => assert_eq!((err, id), (missing(3, 2), None)),
                }
            }
        }
        // The first program is the first one, not the lowest a package happens to hold: an update
        // may bring only some of them.
        let games_only = build_synthetic_pfs0(&[
            ("game.nca", &games[0]),
            ("game_2.nca", &games[1]),
            ("key.tik", &ticket),
        ]);
        let none = NspProgramExtractor::extract(Cursor::new(games_only), &keys);
        assert_eq!(none.map(|program| program.title_id), Err(missing(0, 1)));
        let one = build_synthetic_pfs0(&[("game.nca", &games[0]), ("key.tik", &ticket)]);
        let one = NspProgramExtractor::extract(Cursor::new(one), &keys).unwrap();
        assert_eq!(one.title_id, 0x0100_0000_0001_0001);
        // The only program of an update belongs to the one it has the index of.
        let update = nca(
            NcaContentType::Program,
            0x0100_0000_0001_0801,
            rights_id,
            None,
        );
        let update = build_synthetic_pfs0(&[("game.nca", &update), ("key.tik", &ticket)]);
        for (index, found) in [(0, Err(missing(0, 0x801))), (1, Ok(0x0100_0000_0001_0801))] {
            let program = NspProgramExtractor::extract_program(Cursor::new(&update), &keys, index);
            assert_eq!(program.map(|program| program.title_id), found);
        }

        let only_program = build_synthetic_pfs0(&[("program.nca", &program), ("key.tik", &ticket)]);
        assert!(matches!(
            read_package_control(Cursor::new(only_program), &keys),
            Err(ContainerError::InvalidField(_))
        ));
        let no_ticket =
            build_synthetic_pfs0(&[("control.nca", &control), ("program.nca", &program)]);
        assert!(read_package_control(Cursor::new(no_ticket), &keys).is_err());
    }

    #[test]
    fn nsp_extractor_standard_crypto_roundtrip_and_streaming_romfs_reader() {
        let (keys, header_key, kak_app, _) = test_keys();
        let section_key = [0x9du8; 16];
        let romfs_data: Vec<u8> = (0u8..192u8).map(|i| i.wrapping_mul(11)).collect();

        // Build a Meta NCA (must be skipped) and a Program NCA (must be extracted).
        let meta_nca = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Meta,
            title_id: 0x0100_0000_0000_0001,
            key_generation_old: 3, // master_key_id = 2
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::AesCtr as u8,
            exefs_files: None,
            romfs_payload: None,
            section_key_plain: section_key,
            kak_app,
            header_key,
        });
        let prog_nca = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 0x0100_1234_5678_0000,
            key_generation_old: 0,
            key_generation_new: 3, // max(0, 3) - 1 = 2
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::AesCtr as u8,
            exefs_files: Some(&[
                ("main.npdm", b"META_SYNTHETIC"),
                ("main", b"NSO0_MAIN_CODE"),
                ("sdk", b"NSO0_SDK_CODE"),
                ("ignored.txt", b"not_an_nso"),
            ]),
            romfs_payload: Some(&romfs_data),
            section_key_plain: section_key,
            kak_app,
            header_key,
        });

        let nsp = build_synthetic_pfs0(&[("meta.cnmt.nca", &meta_nca), ("program.nca", &prog_nca)]);
        let extracted = match NspProgramExtractor::extract(Cursor::new(nsp.clone()), &keys) {
            Ok(e) => e,
            Err(err) => {
                assert_eq!(err.to_string(), "");
                return;
            }
        };

        assert_eq!(extracted.title_id, 0x0100_1234_5678_0000);
        assert_eq!(extracted.exefs.npdm_bytes, b"META_SYNTHETIC");
        assert_eq!(extracted.exefs.modules.len(), 2);
        assert_eq!(extracted.exefs.modules[0].name, "main");
        assert_eq!(extracted.exefs.modules[0].bytes, b"NSO0_MAIN_CODE");
        assert_eq!(extracted.exefs.modules[1].name, "sdk");
        assert_eq!(extracted.exefs.modules[1].bytes, b"NSO0_SDK_CODE");
        assert_eq!(
            extracted.program_nca_size,
            u64::try_from(prog_nca.len()).unwrap_or(0)
        );

        let romfs_region = extracted
            .romfs_region
            .unwrap_or(crate::container::NcaRomFsRegion {
                section_index: 99,
                nca_offset: 0,
                size: 0,
                crypto: NcaSectionCrypto::None,
                section_nca_offset: 0,
                section_size: 0,
                data_offset_in_section: 0,
                bktr: None,
                compression: None,
            });
        assert_eq!(romfs_region.section_index, 1);
        assert_eq!(romfs_region.size, 192);

        // Stream-read the RomFS lazily directly from the outer NSP stream!
        let mut reader =
            match romfs_region.open_reader(Cursor::new(nsp), extracted.program_nca_offset) {
                Ok(r) => r,
                Err(err) => {
                    assert_eq!(err.to_string(), "");
                    return;
                }
            };
        assert_eq!(reader.len(), 192);
        assert!(!reader.is_empty());

        // Seek to unaligned offset 13, read 40 bytes across CTR block boundaries.
        assert_eq!(reader.seek(SeekFrom::Start(13)).ok(), Some(13));
        let mut slice_a = [0u8; 40];
        assert_eq!(reader.read_exact(&mut slice_a).ok(), Some(()));
        assert_eq!(&slice_a[..], &romfs_data[13..53]);

        // Seek relative (Current -10 -> 43), then End -16 -> 176.
        assert_eq!(reader.seek(SeekFrom::Current(-10)).ok(), Some(43));
        let mut one = [0u8; 1];
        assert_eq!(reader.read(&mut one).ok(), Some(1));
        assert_eq!(one[0], romfs_data[43]);

        assert_eq!(reader.seek(SeekFrom::End(-16)).ok(), Some(176));
        let mut tail = vec![0u8; 32];
        let got = reader.read(&mut tail).unwrap_or(0);
        assert_eq!(got, 16);
        assert_eq!(&tail[..16], &romfs_data[176..192]);
        // Subsequent read at EOF returns 0.
        assert_eq!(reader.read(&mut tail).ok(), Some(0));

        // Negative seek before start errors cleanly.
        assert!(reader.seek(SeekFrom::Current(-500)).is_err());

        // Debug redacts AES key bytes.
        let r_dbg = format!("{reader:?}");
        assert!(r_dbg.contains("<redacted>"));
        assert!(!r_dbg.contains("157"));
        let _inner = reader.into_inner();
    }

    #[test]
    fn nsp_extractor_titlekey_crypto_and_nocrypto_roundtrip() {
        let (keys, header_key, kak_app, titlekek) = test_keys();
        let rights_id = [0xAAu8; 16];
        let plain_titlekey = [0x77u8; 16];
        let encrypted_titlekey = Aes128::new(&titlekek).encrypt_block(&plain_titlekey);

        let prog_nca = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 0x0100_ABCD_0000_0000,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id,
            encryption_type: NcaEncryptionType::AesCtr as u8,
            exefs_files: Some(&[("main.npdm", b"TK_NPDM"), ("main", b"TK_NSO")]),
            romfs_payload: None,
            section_key_plain: plain_titlekey,
            kak_app,
            header_key,
        });
        let tik = build_synthetic_rsa2048_ticket(rights_id, encrypted_titlekey);
        let nsp = build_synthetic_pfs0(&[("title.TIK", &tik), ("prog.NCA", &prog_nca)]);

        let extracted = match NspProgramExtractor::extract(Cursor::new(nsp), &keys) {
            Ok(e) => e,
            Err(err) => {
                assert_eq!(err.to_string(), "");
                return;
            }
        };
        assert_eq!(extracted.title_id, 0x0100_ABCD_0000_0000);
        assert_eq!(extracted.exefs.npdm_bytes, b"TK_NPDM");
        assert_eq!(extracted.exefs.modules[0].bytes, b"TK_NSO");
        assert_eq!(extracted.romfs_region, None);

        // NoCrypto NCA roundtrip
        let plain_nca = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 0x0100_0000_0000_0099,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::None as u8,
            exefs_files: Some(&[("main.npdm", b"PLAIN_NPDM"), ("main", b"PLAIN_NSO")]),
            romfs_payload: Some(b"PLAIN_ROMFS_DATA"),
            section_key_plain: [0u8; 16],
            kak_app,
            header_key,
        });
        let nca_len = u64::try_from(plain_nca.len()).unwrap_or(0);
        let mut archive =
            match NcaArchive::open(Cursor::new(plain_nca.clone()), 0, nca_len, &keys, None) {
                Ok(a) => a,
                Err(err) => {
                    assert_eq!(err.to_string(), "");
                    return;
                }
            };
        let exefs = archive.read_exefs_files().ok();
        assert_eq!(
            exefs.as_ref().map(|e| e.npdm_bytes.as_slice()),
            Some(&b"PLAIN_NPDM"[..])
        );
        let romfs = archive.romfs_view().ok().flatten();
        assert!(matches!(
            romfs.map(|r| r.crypto),
            Some(NcaSectionCrypto::None)
        ));
        if let Some(region) = romfs {
            let mut r = region
                .open_reader(Cursor::new(plain_nca), 0)
                .unwrap_or_else(|_| {
                    NcaSectionReader::new(Cursor::new(Vec::new()), 0, 0, 0, NcaSectionCrypto::None)
                });
            let mut buf = vec![0u8; 16];
            assert_eq!(r.read_exact(&mut buf).ok(), Some(()));
            assert_eq!(&buf, b"PLAIN_ROMFS_DATA");
        }
        let a_dbg = format!("{archive:?}");
        assert!(a_dbg.contains("<redacted>"));
        let _inner = archive.into_inner();
    }

    #[test]
    fn ticket_parser_handles_rsa4096_ecdsa_and_rejects_invalid_tickets() {
        let rights_id = [0x12u8; 16];
        let enc_tk = [0x34u8; 16];

        // RSA-4096 (data_offset = 0x240)
        let mut tik_4096 = vec![0u8; 0x500];
        tik_4096[0..4].copy_from_slice(&0x0001_0003u32.to_le_bytes());
        tik_4096[0x280..0x290].copy_from_slice(&enc_tk);
        tik_4096[0x3A0..0x3B0].copy_from_slice(&rights_id);
        let parsed_4096 = parse_common_ticket(&tik_4096);
        assert_eq!(
            parsed_4096,
            Ok(TicketInfo {
                rights_id,
                encrypted_titlekey: enc_tk,
            })
        );
        if let Ok(info) = parsed_4096 {
            let dbg = format!("{info:?}");
            assert!(dbg.contains("<redacted>"));
            assert!(!dbg.contains("52"));
        }

        // ECDSA (data_offset = 0x80)
        let mut tik_ecdsa = vec![0u8; 0x340];
        tik_ecdsa[0..4].copy_from_slice(&0x0001_0005u32.to_le_bytes());
        tik_ecdsa[0xC0..0xD0].copy_from_slice(&enc_tk);
        tik_ecdsa[0x1E0..0x1F0].copy_from_slice(&rights_id);
        assert_eq!(
            parse_common_ticket(&tik_ecdsa),
            Ok(TicketInfo {
                rights_id,
                encrypted_titlekey: enc_tk,
            })
        );

        // Personalized ticket rejected
        let mut pers = build_synthetic_rsa2048_ticket(rights_id, enc_tk);
        pers[0x281] = 1;
        assert_eq!(
            parse_common_ticket(&pers),
            Err(ContainerError::InvalidField(
                "personalized ticket unsupported"
            ))
        );

        // Invalid signature type rejected
        let mut bad_sig = vec![0u8; 0x400];
        bad_sig[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        assert_eq!(
            parse_common_ticket(&bad_sig),
            Err(ContainerError::InvalidField("ticket signature_type"))
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one container that breaks each rule of the parser"
    )]
    fn nca_and_nsp_reject_missing_keys_bad_magic_and_malformed_sections() {
        let (keys, header_key, kak_app, _) = test_keys();

        // Missing header_key
        let dummy_hdr = [0u8; NCA_HEADER_SIZE];
        assert_eq!(
            NcaArchive::<Cursor<Vec<u8>>>::parse_header_only(&dummy_hdr, &KeySet::default()),
            Err(ContainerError::MissingKey("header_key"))
        );

        // Wrong header magic
        assert!(matches!(
            NcaArchive::<Cursor<Vec<u8>>>::parse_header_only(&dummy_hdr, &keys),
            Err(ContainerError::InvalidMagic {
                expected: NCA3_MAGIC,
                ..
            })
        ));

        // Missing Program NCA in NSP
        let empty_nsp = build_synthetic_pfs0(&[("readme.txt", b"hello")]);
        assert_eq!(
            NspProgramExtractor::extract(Cursor::new(empty_nsp), &keys),
            Err(ContainerError::MissingProgramNca)
        );

        // Missing ExeFS in Program NCA
        let no_exefs = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 1,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::None as u8,
            exefs_files: None,
            romfs_payload: None,
            section_key_plain: [0u8; 16],
            kak_app,
            header_key,
        });
        let nsp_no_exefs = build_synthetic_pfs0(&[("prog.nca", &no_exefs)]);
        assert_eq!(
            NspProgramExtractor::extract(Cursor::new(nsp_no_exefs), &keys),
            Err(ContainerError::MissingExefs)
        );

        // Missing main.npdm in PartitionFs
        let no_npdm = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 1,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::None as u8,
            exefs_files: Some(&[("logo.bmp", b"BMP")]),
            romfs_payload: None,
            section_key_plain: [0u8; 16],
            kak_app,
            header_key,
        });
        let nsp_no_npdm = build_synthetic_pfs0(&[("prog.nca", &no_npdm)]);
        assert_eq!(
            NspProgramExtractor::extract(Cursor::new(nsp_no_npdm), &keys),
            Err(ContainerError::MissingNpdm)
        );

        // Missing titlekey when rights_id != 0
        let tk_nca = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 1,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0xBBu8; 16],
            encryption_type: NcaEncryptionType::AesCtr as u8,
            exefs_files: Some(&[("main.npdm", b"x")]),
            romfs_payload: None,
            section_key_plain: [0x11u8; 16],
            kak_app,
            header_key,
        });
        let nsp_missing_tk = build_synthetic_pfs0(&[("prog.nca", &tk_nca)]);
        assert_eq!(
            NspProgramExtractor::extract(Cursor::new(nsp_missing_tk), &keys),
            Err(ContainerError::MissingKey("titlekey"))
        );

        // Missing key_area_key_application, of an archive with a section that needs it
        let only_hdr_key = KeySet {
            header_key: Some(header_key),
            ..KeySet::default()
        };
        let encrypted = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 1,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::AesCtr as u8,
            exefs_files: Some(&[("main.npdm", b"x")]),
            romfs_payload: None,
            section_key_plain: [0x11u8; 16],
            kak_app,
            header_key,
        });
        let nsp_missing_kak = build_synthetic_pfs0(&[("prog.nca", &encrypted)]);
        assert_eq!(
            NspProgramExtractor::extract(Cursor::new(nsp_missing_kak), &only_hdr_key),
            Err(ContainerError::MissingKey("key_area_key_application"))
        );

        // A base published without what its update replaces says so, instead of failing on the
        // section that lies past the end of the file.
        let mut sparse = no_npdm.clone();
        let mut header: [u8; NCA_HEADER_SIZE] = sparse[..NCA_HEADER_SIZE].try_into().unwrap();
        let xts = NintendoAes128Xts::new(&header_key);
        xts.decrypt_sectors(0, &mut header).unwrap();
        header[0x400 + 0x170] = 1;
        header[0x244..0x248].copy_from_slice(&0x00FF_FFFF_u32.to_le_bytes());
        xts.encrypt_sectors(0, &mut header).unwrap();
        sparse[..NCA_HEADER_SIZE].copy_from_slice(&header);
        let nsp_sparse = build_synthetic_pfs0(&[("prog.nca", &sparse)]);
        assert_eq!(
            NspProgramExtractor::extract(Cursor::new(nsp_sparse), &keys),
            Err(ContainerError::SparseContent)
        );

        // Cover ContainerError Display and source() for all variants.
        let errs: &[(ContainerError, &str, bool)] = &[
            (
                ContainerError::Io(std::io::ErrorKind::UnexpectedEof),
                "I/O error",
                false,
            ),
            (
                ContainerError::Truncated {
                    needed: 16,
                    actual: 4,
                },
                "truncated",
                false,
            ),
            (
                ContainerError::InvalidMagic {
                    expected: NCA3_MAGIC,
                    found: *b"BAD!",
                },
                "invalid magic",
                false,
            ),
            (ContainerError::Overflow, "overflow", false),
            (
                ContainerError::OutOfBounds {
                    offset: 1,
                    size: 2,
                    limit: 2,
                },
                "exceeds limit",
                false,
            ),
            (
                ContainerError::LimitExceeded {
                    what: "entries",
                    limit: 10,
                    actual: 20,
                },
                "exceeds limit",
                false,
            ),
            (ContainerError::InvalidUtf8, "UTF-8", false),
            (ContainerError::SparseContent, "update", false),
            (ContainerError::InvalidField("bad"), "bad", false),
            (
                ContainerError::UnsupportedEncryption(9),
                "encryption type 9",
                false,
            ),
            (ContainerError::UnsupportedHashType(7), "hash type 7", false),
            (
                ContainerError::MissingKey("header_key"),
                "header_key",
                false,
            ),
            (ContainerError::MissingProgramNca, "no Program NCA", false),
            (
                ContainerError::MissingProgram {
                    index: 2,
                    first_id: 1,
                },
                "no program 2",
                false,
            ),
            (ContainerError::MissingExefs, "no ExeFS", false),
            (ContainerError::MissingNpdm, "no main.npdm", false),
            (
                ContainerError::from(CryptoError::SectorIndexOverflow),
                "crypto error",
                true,
            ),
        ];
        for (err, needle, has_source) in errs {
            let msg = err.to_string();
            assert!(msg.contains(needle), "expected '{needle}' in '{msg}'");
            assert_eq!(err.source().is_some(), *has_source);
        }
    }

    #[test]
    fn nca_header_boundaries_content_types_debug_and_exefs_limit() {
        let (keys, header_key, kak_app, _) = test_keys();
        let xts = NintendoAes128Xts::new(&header_key);

        // Cover all NcaContentType variants (Control=2, Manual=3, Data=4, PublicData=5)
        // plus invalid content_type=6, key_generation boundaries (32 ok, 33 & 34 err),
        // and non-zero start_sector with end_sector=0 (invalid sector range).
        for (raw, expected) in [
            (2u8, NcaContentType::Control),
            (3u8, NcaContentType::Manual),
            (4u8, NcaContentType::Data),
            (5u8, NcaContentType::PublicData),
        ] {
            let mut hdr = [0u8; NCA_HEADER_SIZE];
            hdr[0x200..0x204].copy_from_slice(&NCA3_MAGIC);
            hdr[0x205] = raw;
            hdr[0x206] = 32; // boundary: raw_key_gen == 32 -> master_key_id = 31
            let _ = xts.encrypt_sectors(0, &mut hdr);
            let parsed = NcaArchive::<Cursor<Vec<u8>>>::parse_header_only(&hdr, &keys);
            assert_eq!(parsed.as_ref().map(|h| h.content_type), Ok(expected));
            assert_eq!(parsed.as_ref().map(|h| h.key_generation), Ok(31));
            if let Ok(info) = parsed {
                let dbg = format!("{info:?}");
                assert!(dbg.contains("NcaHeaderInfo"));
                assert!(dbg.contains("<redacted>"));
            }
        }

        // Invalid content_type = 6
        let mut bad_ct = [0u8; NCA_HEADER_SIZE];
        bad_ct[0x200..0x204].copy_from_slice(&NCA3_MAGIC);
        bad_ct[0x205] = 6;
        let _ = xts.encrypt_sectors(0, &mut bad_ct);
        assert_eq!(
            NcaArchive::<Cursor<Vec<u8>>>::parse_header_only(&bad_ct, &keys),
            Err(ContainerError::InvalidField("nca content_type"))
        );

        // Invalid key_generation = 33 and 34 (distinguishes > from == and >=)
        for bad_gen in [33u8, 34u8] {
            let mut bad_kg = [0u8; NCA_HEADER_SIZE];
            bad_kg[0x200..0x204].copy_from_slice(&NCA3_MAGIC);
            bad_kg[0x206] = bad_gen;
            let _ = xts.encrypt_sectors(0, &mut bad_kg);
            assert_eq!(
                NcaArchive::<Cursor<Vec<u8>>>::parse_header_only(&bad_kg, &keys),
                Err(ContainerError::InvalidField("nca key_generation"))
            );
        }

        // start_sector = 6, end_sector = 0 (must NOT be treated as empty slot)
        let mut bad_sec = [0u8; NCA_HEADER_SIZE];
        bad_sec[0x200..0x204].copy_from_slice(&NCA3_MAGIC);
        bad_sec[0x240..0x244].copy_from_slice(&6u32.to_le_bytes());
        let _ = xts.encrypt_sectors(0, &mut bad_sec);
        assert_eq!(
            NcaArchive::<Cursor<Vec<u8>>>::parse_header_only(&bad_sec, &keys),
            Err(ContainerError::InvalidField("nca section sector range"))
        );

        // Empty NcaSectionReader reports is_empty() == true and read returns 0.
        let mut empty_reader =
            NcaSectionReader::new(Cursor::new(Vec::new()), 0, 0, 0, NcaSectionCrypto::None);
        assert!(empty_reader.is_empty());
        let mut tmp = [0u8; 4];
        assert_eq!(empty_reader.read(&mut tmp).ok(), Some(0));

        // Verify fs_hdr.version == 2 (kills read_u16_le -> Ok(0)/Ok(1)) and
        // read_exefs_files_with_limit exact boundary (== succeeds, -1 fails).
        let nca_bytes = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 0x0100_0000_0000_0077,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::None as u8,
            exefs_files: Some(&[("main.npdm", b"NPDM_LIMIT")]),
            romfs_payload: None,
            section_key_plain: [0u8; 16],
            kak_app,
            header_key,
        });
        let nca_len = u64::try_from(nca_bytes.len()).unwrap_or(0);
        let mut archive = match NcaArchive::open(Cursor::new(nca_bytes), 0, nca_len, &keys, None) {
            Ok(a) => a,
            Err(err) => {
                assert_eq!(err.to_string(), "");
                return;
            }
        };
        let fs0 = archive.header().fs_headers[0];
        assert_eq!(fs0.map(|h| h.version), Some(2));
        let exact_size = usize::try_from(fs0.map_or(0, |h| h.data_size)).unwrap_or(0);
        assert!(exact_size > 1);
        assert_eq!(
            archive.read_exefs_files_with_limit(exact_size - 1),
            Err(ContainerError::LimitExceeded {
                what: "exefs section size",
                limit: exact_size - 1,
                actual: exact_size,
            })
        );
        assert_eq!(
            archive.read_exefs_files_with_limit(exact_size - 2),
            Err(ContainerError::LimitExceeded {
                what: "exefs section size",
                limit: exact_size - 2,
                actual: exact_size,
            })
        );
        assert_eq!(
            archive
                .read_exefs_files_with_limit(exact_size)
                .map(|e| e.npdm_bytes),
            Ok(b"NPDM_LIMIT".to_vec())
        );
    }

    #[test]
    fn nsp_extract_romfs_region_and_ticket_lookup() {
        let header_key = [0x11u8; 32];
        let kak_app = [0x22u8; 16];
        let keys_txt = format!(
            "header_key = {}\nkey_area_key_application_02 = {}\n",
            "11".repeat(32),
            "22".repeat(16)
        );
        let keys = KeySet::parse_prod_keys(&keys_txt).unwrap();

        // DLC / PublicData NSP RomFS extraction works without a Program NCA.
        let dlc_nca = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::PublicData,
            title_id: 0x0100_0000_0000_24C2,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::None as u8,
            exefs_files: None,
            romfs_payload: Some(b"NSP_DLC_ROMFS"),
            section_key_plain: [0u8; 16],
            kak_app,
            header_key,
        });
        let dlc_nsp = build_synthetic_pfs0(&[
            ("note.txt", &[0u8; NCA_HEADER_SIZE + 16]),
            ("short.nca", &[0u8; 16]),
            ("dlc.nca", &dlc_nca),
        ]);
        let extracted_dlc =
            NspProgramExtractor::extract_romfs_region(Cursor::new(&dlc_nsp), &keys).unwrap();
        assert_eq!(extracted_dlc.title_id, 0x0100_0000_0000_24C2);
        assert!(extracted_dlc.nca_offset > 0);
        assert_eq!(extracted_dlc.region.size, 13);

        // Header-only NCA (exact NCA_HEADER_SIZE) is not skipped as too short; it is parsed and
        // fails closed with missing RomFS section.
        let hdr_only_nca = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::PublicData,
            title_id: 0x0100_0000_0000_24C3,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::None as u8,
            exefs_files: None,
            romfs_payload: None,
            section_key_plain: [0u8; 16],
            kak_app,
            header_key,
        });
        assert_eq!(hdr_only_nca.len(), NCA_HEADER_SIZE);
        let hdr_only_nsp = build_synthetic_pfs0(&[("empty_dlc.nca", &hdr_only_nca)]);
        assert_eq!(
            NspProgramExtractor::extract_romfs_region(Cursor::new(&hdr_only_nsp), &keys),
            Err(ContainerError::InvalidField("nsp missing romfs nca"))
        );

        // (a) Program ExeFS-only before PublicData with RomFS -> skips Program and picks PublicData.
        let prog_exefs_only = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 0x0100_0000_0000_24C5,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::None as u8,
            exefs_files: Some(&[("main.npdm", b"META")]),
            romfs_payload: None,
            section_key_plain: [0u8; 16],
            kak_app,
            header_key,
        });
        let mixed_a =
            build_synthetic_pfs0(&[("prog.nca", &prog_exefs_only), ("dlc.nca", &dlc_nca)]);
        let res_a =
            NspProgramExtractor::extract_romfs_region(Cursor::new(&mixed_a), &keys).unwrap();
        assert_eq!(res_a.title_id, 0x0100_0000_0000_24C2);

        // (b) Program with RomFS before PublicData with RomFS -> prioritizes PublicData.
        let prog_with_romfs = build_synthetic_nca(&SyntheticNcaSpec {
            content_type: NcaContentType::Program,
            title_id: 0x0100_0000_0000_24C6,
            key_generation_old: 3,
            key_generation_new: 0,
            rights_id: [0u8; 16],
            encryption_type: NcaEncryptionType::None as u8,
            exefs_files: None,
            romfs_payload: Some(b"PROG_ROMFS"),
            section_key_plain: [0u8; 16],
            kak_app,
            header_key,
        });
        let mixed_b =
            build_synthetic_pfs0(&[("prog.nca", &prog_with_romfs), ("dlc.nca", &dlc_nca)]);
        let res_b =
            NspProgramExtractor::extract_romfs_region(Cursor::new(&mixed_b), &keys).unwrap();
        assert_eq!(res_b.title_id, 0x0100_0000_0000_24C2);

        // (c) Program with RomFS alone -> falls back to Program.
        let prog_only = build_synthetic_pfs0(&[("prog.nca", &prog_with_romfs)]);
        let res_c =
            NspProgramExtractor::extract_romfs_region(Cursor::new(&prog_only), &keys).unwrap();
        assert_eq!(res_c.title_id, 0x0100_0000_0000_24C6);

        // NSP with no RomFS NCA fails closed.
        let empty_nsp = build_synthetic_pfs0(&[("readme.txt", b"none")]);
        assert!(matches!(
            NspProgramExtractor::extract_romfs_region(Cursor::new(&empty_nsp), &keys),
            Err(ContainerError::InvalidField(_))
        ));
        let t = TicketInfo {
            rights_id: [0x5A; 16],
            encrypted_titlekey: [0xA5; 16],
        };
        assert_eq!(super::find_ticket_titlekey(&[t], [0u8; 16]), None);
        assert_eq!(
            super::find_ticket_titlekey(&[t], [0x5A; 16]),
            Some([0xA5; 16])
        );
        assert_eq!(super::find_ticket_titlekey(&[t], [0x99; 16]), None);
    }
}
