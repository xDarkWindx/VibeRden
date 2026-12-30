//! The translated shaders of a game, kept on disk from one run to the next.
//!
//! The driver keeps the pipelines that it made (`pipeline_disk_cache`), but each of them starts from
//! the SPIR-V of our translator, and a draw waits for that. The file holds one record per shader,
//! in the order they came, and only grows. It belongs to one translator (`TRANSLATOR_SOURCES`):
//! another one starts it anew. A record that is not whole, as the last one of a run that was cut
//! short, or whose bytes changed, is as good as none.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::{self, JoinHandle};

use viberden_shader::{
    ShaderCacheKey, TRANSLATOR_SOURCES, TranslateResult, validate_spirv_structure,
};

use crate::maxwell_3d::fnv1a_64;

const MAGIC: [u8; 8] = *b"VBSHD001";
/// The magic and the translator.
const FILE_HEAD: usize = 16;
/// Length and checksum of what follows, and the key, which is all that is read at the start.
const RECORD_HEAD: usize = 4 + 8 + 32;
/// Above it no shader is added. The heaviest games known stay far below.
const MAX_FILE_BYTES: u64 = 1 << 30;
/// A record above it is not one of ours.
const MAX_RECORD_BYTES: u32 = 64 << 20;

/// What the cache did in this run, for the log.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ShaderDiskCacheStats {
    /// Shaders found in the file when it was opened.
    pub known: u64,
    pub loaded: u64,
    pub added: u64,
    /// Records whose bytes were not what was written.
    pub broken: u64,
    /// Shaders that could not be kept: the file is full or a write failed.
    pub refused: u64,
}

#[derive(Debug, Clone, Copy)]
struct Place {
    /// Of the bytes after the head of the record.
    at: u64,
    len: u32,
    checksum: u64,
}

#[derive(Debug, Default)]
struct Counts {
    loaded: AtomicU64,
    added: AtomicU64,
    broken: AtomicU64,
    refused: AtomicU64,
}

/// See the module.
#[derive(Debug)]
pub struct ShaderDiskCache {
    file: Arc<Mutex<File>>,
    /// Where each shader is. `None`: added in this run, so whoever wants it has it in memory.
    places: Mutex<HashMap<ShaderCacheKey, Option<Place>>>,
    known: u64,
    counts: Arc<Counts>,
    /// Taken when the cache is dropped, which ends the writer.
    records: Mutex<Option<mpsc::Sender<Vec<u8>>>>,
    writer: Option<JoinHandle<()>>,
}

impl ShaderDiskCache {
    /// Opens the file, or starts one. Fails if another run has it, as both would write to its end.
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::open_for(path, TRANSLATOR_SOURCES)
    }

    fn open_for(path: &Path, translator: u64) -> io::Result<Self> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        file.try_lock().map_err(io::Error::from)?;
        let places = if let Some(places) = read_places(&mut file, translator)? {
            places
        } else {
            file.set_len(0)?;
            file.rewind()?;
            file.write_all(&MAGIC)?;
            file.write_all(&translator.to_le_bytes())?;
            HashMap::new()
        };
        let known = places.len() as u64;
        let file = Arc::new(Mutex::new(file));
        let counts = Arc::new(Counts::default());
        let (records, incoming) = mpsc::channel::<Vec<u8>>();
        let writer = {
            let (file, counts) = (Arc::clone(&file), Arc::clone(&counts));
            thread::Builder::new()
                .name(String::from("viberden-shader-save"))
                .spawn(move || {
                    for record in incoming {
                        let count = match append(&file, &record) {
                            Ok(true) => &counts.added,
                            Ok(false) | Err(_) => &counts.refused,
                        };
                        count.fetch_add(1, Ordering::Relaxed);
                    }
                })?
        };
        Ok(Self {
            file,
            places: Mutex::new(places),
            known,
            counts,
            records: Mutex::new(Some(records)),
            writer: Some(writer),
        })
    }

    /// The translation of `bytecode` under `key`, if a run before this one kept it.
    pub(crate) fn load(&self, key: &ShaderCacheKey, bytecode: &[u8]) -> Option<TranslateResult> {
        let place = {
            let places = self.places.lock().unwrap_or_else(PoisonError::into_inner);
            (*places.get(key)?)?
        };
        let shader = self
            .read(place)
            .and_then(|bytes| shader_of(&bytes, bytecode));
        if shader.is_some() {
            self.counts.loaded.fetch_add(1, Ordering::Relaxed);
        } else {
            self.counts.broken.fetch_add(1, Ordering::Relaxed);
            // The caller translates it now, and its record comes to the end of the file.
            let mut places = self.places.lock().unwrap_or_else(PoisonError::into_inner);
            places.remove(key);
        }
        shader
    }

    /// Hands the SPIR-V of every shader of earlier runs to `show`, in the order of the file, until
    /// it returns `false`. A record that does not read is left for [`Self::load`] to deal with.
    pub(crate) fn each_module(&self, mut show: impl FnMut(&[u32]) -> bool) {
        let mut places: Vec<Place> = {
            let places = self.places.lock().unwrap_or_else(PoisonError::into_inner);
            places.values().copied().flatten().collect()
        };
        places.sort_unstable_by_key(|place| place.at);
        for place in places {
            let shader = self.read(place).and_then(|body| {
                let (len, rest) = body.split_first_chunk()?;
                let bytecode = usize::try_from(u32::from_le_bytes(*len)).ok()?;
                TranslateResult::from_saved(rest.get(bytecode..)?)
            });
            if let Some(shader) = shader
                && validate_spirv_structure(&shader.spirv).is_ok()
                && !show(&shader.spirv)
            {
                return;
            }
        }
    }

    fn read(&self, place: Place) -> Option<Vec<u8>> {
        let mut bytes = vec![0; usize::try_from(place.len).ok()?];
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        file.seek(SeekFrom::Start(place.at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        drop(file);
        (fnv1a_64(&bytes) == place.checksum).then_some(bytes)
    }

    /// Keeps `shader` for the runs to come. Does not wait for the disk.
    pub(crate) fn add(&self, key: ShaderCacheKey, bytecode: &[u8], shader: &TranslateResult) {
        {
            let mut places = self.places.lock().unwrap_or_else(PoisonError::into_inner);
            if places.contains_key(&key) {
                return;
            }
            places.insert(key, None);
        }
        let record = record_of(&key, bytecode, shader);
        let records = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let is_sent = match (&record, records.as_ref()) {
            (Some(_), Some(records)) => record.is_some_and(|record| records.send(record).is_ok()),
            _ => false,
        };
        if !is_sent {
            self.counts.refused.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[must_use]
    pub fn stats(&self) -> ShaderDiskCacheStats {
        let of = |count: &AtomicU64| count.load(Ordering::Relaxed);
        ShaderDiskCacheStats {
            known: self.known,
            loaded: of(&self.counts.loaded),
            added: of(&self.counts.added),
            broken: of(&self.counts.broken),
            refused: of(&self.counts.refused),
        }
    }
}

impl Drop for ShaderDiskCache {
    fn drop(&mut self) {
        let records = self.records.get_mut();
        drop(records.unwrap_or_else(PoisonError::into_inner).take());
        if let Some(writer) = self.writer.take() {
            // A panic there leaves a file that the next run still reads up to its last whole record.
            let _ = writer.join();
        }
    }
}

fn record_of(key: &ShaderCacheKey, bytecode: &[u8], shader: &TranslateResult) -> Option<Vec<u8>> {
    let mut record = vec![0; 4 + 8];
    record.extend_from_slice(&key.0);
    record.extend_from_slice(&u32::try_from(bytecode.len()).ok()?.to_le_bytes());
    record.extend_from_slice(bytecode);
    shader.save(&mut record);
    let body = record.get(RECORD_HEAD..)?;
    let len = u32::try_from(body.len()).ok()?;
    let checksum = fnv1a_64(body);
    record.get_mut(..4)?.copy_from_slice(&len.to_le_bytes());
    record
        .get_mut(4..12)?
        .copy_from_slice(&checksum.to_le_bytes());
    (len <= MAX_RECORD_BYTES).then_some(record)
}

/// The shader in the bytes after the head of a record, if it is the one of `bytecode`. Its SPIR-V is
/// validated like that of a new one: the driver trusts what it gets, and anybody can edit a file.
fn shader_of(body: &[u8], bytecode: &[u8]) -> Option<TranslateResult> {
    let (len, rest) = body.split_first_chunk()?;
    let (kept, shader) = rest.split_at_checked(usize::try_from(u32::from_le_bytes(*len)).ok()?)?;
    (kept == bytecode)
        .then(|| TranslateResult::from_saved(shader))
        .flatten()
        .filter(|shader| validate_spirv_structure(&shader.spirv).is_ok())
}

/// Writes the record at the end of the file, whole or not at all. `false`: the file is full.
fn append(file: &Mutex<File>, record: &[u8]) -> io::Result<bool> {
    let mut file = file.lock().unwrap_or_else(PoisonError::into_inner);
    let end = file.seek(SeekFrom::End(0))?;
    if end.saturating_add(record.len() as u64) > MAX_FILE_BYTES {
        return Ok(false);
    }
    if let Err(err) = file.write_all(record) {
        // What comes next must not land behind half a record.
        file.set_len(end)?;
        return Err(err);
    }
    Ok(true)
}

/// Where the shaders of the file are, without what may follow the last whole record. `None` if the
/// file is not one of `translator`.
fn read_places(
    file: &mut File,
    translator: u64,
) -> io::Result<Option<HashMap<ShaderCacheKey, Option<Place>>>> {
    let end = file.metadata()?.len();
    let mut head = [0; FILE_HEAD];
    if end < FILE_HEAD as u64 {
        return Ok(None);
    }
    file.rewind()?;
    file.read_exact(&mut head)?;
    let is_ours = head.starts_with(&MAGIC) && head.ends_with(&translator.to_le_bytes());
    if !is_ours {
        return Ok(None);
    }
    let mut places = HashMap::new();
    let mut record = FILE_HEAD as u64;
    while record.saturating_add(RECORD_HEAD as u64) <= end {
        let mut head = [0; RECORD_HEAD];
        file.seek(SeekFrom::Start(record))?;
        file.read_exact(&mut head)?;
        let Some((place, key)) = place_of(&head, record) else {
            break;
        };
        let next = place.at.saturating_add(u64::from(place.len));
        if place.len > MAX_RECORD_BYTES || next > end {
            break;
        }
        places.insert(key, Some(place));
        record = next;
    }
    if record < end {
        file.set_len(record)?;
    }
    Ok(Some(places))
}

fn place_of(head: &[u8; RECORD_HEAD], record: u64) -> Option<(Place, ShaderCacheKey)> {
    let (len, rest) = head.split_first_chunk()?;
    let (checksum, rest) = rest.split_first_chunk()?;
    let place = Place {
        at: record.checked_add(RECORD_HEAD as u64)?,
        len: u32::from_le_bytes(*len),
        checksum: u64::from_le_bytes(*checksum),
    };
    Some((place, ShaderCacheKey(*rest.first_chunk()?)))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use viberden_shader::{ResourceInfo, ShaderStage, TranslateStats};

    use super::*;

    const TRANSLATOR: u64 = 5;

    fn shader(number: u32) -> TranslateResult {
        TranslateResult {
            cache_key: key(number),
            stage: ShaderStage::Vertex,
            resources: ResourceInfo::default(),
            spirv: module(number),
            stats: TranslateStats::default(),
        }
    }

    /// The least that is a module, by the generator `number`, and what `OpNop` it takes to be longer
    /// than all the rest of a record.
    fn module(number: u32) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0300, number, 2, 0];
        words.extend([0x0002_0011, 1]); // OpCapability Shader
        words.extend([0x0003_000E, 0, 1]); // OpMemoryModel Logical GLSL450
        words.extend([0x0005_000F, 5, 1, 0x6E69_616D, 0]); // OpEntryPoint GLCompute %1 "main"
        words.resize(100, 0x0001_0000);
        words
    }

    fn key(number: u32) -> ShaderCacheKey {
        let mut key = [0; 32];
        key[..4].copy_from_slice(&number.to_le_bytes());
        ShaderCacheKey(key)
    }

    fn code(number: u32) -> [u8; 4] {
        number.to_le_bytes()
    }

    fn file_of(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!(
            "viberden-shader-cache-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&folder);
        folder.join("game").join("shaders.cache")
    }

    fn open(path: &Path) -> ShaderDiskCache {
        ShaderDiskCache::open_for(path, TRANSLATOR).unwrap()
    }

    fn keep(path: &Path, numbers: &[u32]) {
        let cache = open(path);
        for &number in numbers {
            cache.add(key(number), &code(number), &shader(number));
        }
    }

    fn loaded(cache: &ShaderDiskCache, number: u32) -> Option<TranslateResult> {
        cache.load(&key(number), &code(number))
    }

    #[test]
    fn the_next_run_has_the_shaders_of_the_ones_before() {
        let path = file_of("next-run");
        keep(&path, &[1, 2, 2]);
        keep(&path, &[2, 3]);
        let cache = open(&path);
        for number in 1..=3 {
            assert_eq!(loaded(&cache, number), Some(shader(number)));
        }
        assert_eq!(loaded(&cache, 4), None);
        let stats = cache.stats();
        assert_eq!((stats.known, stats.loaded, stats.broken), (3, 3, 0));
        // The one of other code under the same key is not it.
        assert_eq!(cache.load(&key(1), &code(9)), None);
    }

    #[test]
    fn a_shader_is_kept_once() {
        let path = file_of("once");
        keep(&path, &[1]);
        let len = std::fs::metadata(&path).unwrap().len();
        keep(&path, &[1, 1]);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), len);
    }

    #[test]
    fn another_translator_starts_the_file_anew() {
        let path = file_of("translator");
        keep(&path, &[1, 2]);
        let cache = ShaderDiskCache::open_for(&path, TRANSLATOR + 1).unwrap();
        assert_eq!(cache.stats().known, 0);
        assert_eq!(loaded(&cache, 1), None);
        cache.add(key(3), &code(3), &shader(3));
        drop(cache);
        let cache = ShaderDiskCache::open_for(&path, TRANSLATOR + 1).unwrap();
        assert_eq!(cache.stats().known, 1);
        assert_eq!(loaded(&cache, 3), Some(shader(3)));
    }

    #[test]
    fn a_file_of_something_else_is_started_anew() {
        let path = file_of("foreign");
        keep(&path, &[1]);
        for bytes in [&b"short"[..], &[0x55; 400]] {
            std::fs::write(&path, bytes).unwrap();
            keep(&path, &[7]);
            assert_eq!(loaded(&open(&path), 7), Some(shader(7)));
        }
    }

    #[test]
    fn a_run_that_was_cut_short_costs_its_last_shader() {
        let path = file_of("cut");
        keep(&path, &[1, 2]);
        let whole = std::fs::read(&path).unwrap();
        // In the shader, and in the head of the record.
        let record = (whole.len() - FILE_HEAD) / 2;
        for cut in [1, record - 10] {
            std::fs::write(&path, &whole[..whole.len() - cut]).unwrap();
            keep(&path, &[3]);
            let cache = open(&path);
            assert_eq!(cache.stats().known, 2);
            assert_eq!(loaded(&cache, 1), Some(shader(1)));
            assert_eq!(loaded(&cache, 2), None);
            assert_eq!(loaded(&cache, 3), Some(shader(3)));
        }
    }

    #[test]
    fn a_shader_whose_bytes_changed_is_translated_and_kept_again() {
        let path = file_of("changed");
        keep(&path, &[1, 2]);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[FILE_HEAD + RECORD_HEAD + 60] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        let cache = open(&path);
        assert_eq!(loaded(&cache, 1), None);
        assert_eq!(cache.stats().broken, 1);
        assert_eq!(loaded(&cache, 2), Some(shader(2)));
        cache.add(key(1), &code(1), &shader(1));
        drop(cache);
        let cache = open(&path);
        assert_eq!(loaded(&cache, 1), Some(shader(1)));
        assert_eq!(cache.stats().broken, 0);
    }

    #[test]
    fn spirv_that_is_not_valid_does_not_come_back() {
        let path = file_of("invalid");
        let mut invalid = shader(1);
        invalid.spirv.push(0);
        let cache = open(&path);
        cache.add(key(1), &code(1), &invalid);
        drop(cache);
        let cache = open(&path);
        assert_eq!(loaded(&cache, 1), None);
        assert_eq!(cache.stats().broken, 1);
    }

    #[test]
    fn two_runs_do_not_write_to_one_file() {
        let path = file_of("two");
        let first = open(&path);
        assert!(ShaderDiskCache::open_for(&path, TRANSLATOR).is_err());
        drop(first);
        assert!(ShaderDiskCache::open_for(&path, TRANSLATOR).is_ok());
    }

    #[test]
    fn a_full_file_refuses_and_stays_whole() {
        let path = file_of("full");
        keep(&path, &[1]);
        let cache = open(&path);
        let len = std::fs::metadata(&path).unwrap().len();
        cache.file.lock().unwrap().set_len(MAX_FILE_BYTES).unwrap();
        cache.add(key(2), &code(2), &shader(2));
        while cache.stats().refused == 0 {
            thread::yield_now();
        }
        assert_eq!(std::fs::metadata(&path).unwrap().len(), MAX_FILE_BYTES);
        cache.file.lock().unwrap().set_len(len).unwrap();
        assert_eq!(loaded(&cache, 1), Some(shader(1)));
    }
}
