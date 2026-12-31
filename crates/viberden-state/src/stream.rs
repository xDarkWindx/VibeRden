//! The two ends of a save state: what is written, and what a reader is given to rebuild it.

use std::any::{Any, TypeId, type_name};
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::sync::Arc;

use crate::{SaveShared, StateError};

/// Collects the state of a session.
#[derive(Debug, Default)]
pub struct StateWriter {
    bytes: Vec<u8>,
    /// Address of each shared part that is in the file, and its number.
    shared: HashMap<usize, u32>,
    types: BTreeMap<&'static str, u64>,
    host: Host,
    names: Vec<&'static str>,
    /// Where each field and each value of a named type begins, for [`Self::differences`].
    marks: Option<Vec<(usize, &'static str)>>,
}

/// What the running session has, one value for each type.
#[derive(Default)]
struct Host(HashMap<TypeId, Box<dyn Any>>);

impl std::fmt::Debug for Host {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Host({})", self.0.len())
    }
}

impl Host {
    fn give<T: Clone + 'static>(&mut self, value: T) {
        self.0.insert(TypeId::of::<T>(), Box::new(value));
    }

    fn get<T: Clone + 'static>(&self) -> Result<T, StateError> {
        self.0
            .get(&TypeId::of::<T>())
            .and_then(|value| value.downcast_ref::<T>())
            .cloned()
            .ok_or(StateError::MissingHost(type_name::<T>()))
    }
}

impl StateWriter {
    /// A writer that can tell afterwards in which types it differs from another state.
    #[must_use]
    pub fn to_compare() -> Self {
        Self {
            marks: Some(Vec::new()),
            ..Self::default()
        }
    }

    /// The fields in which this state is not the same as `other`, each with the number of bytes. None
    /// if both are the same. The names stop being right after a value of another length.
    #[must_use]
    pub fn differences(mut self, other: &[u8]) -> Vec<(&'static str, usize)> {
        let marks = self.marks.take().unwrap_or_default();
        let body = self.bytes.len();
        let mine = self.finish();
        let head = mine.len().saturating_sub(body);
        let mut found: Vec<(&'static str, usize)> = Vec::new();
        let mut note = |name, bytes| match found.iter_mut().find(|(known, _)| *known == name) {
            Some((_, count)) => *count += bytes,
            None => found.push((name, bytes)),
        };
        for (at, _) in (mine.iter().zip(other).enumerate()).filter(|(_, (a, b))| a != b) {
            let name = at.checked_sub(head).map(|at| {
                let next = marks.partition_point(|&(begin, _)| begin <= at);
                let mark = next.checked_sub(1).and_then(|last| marks.get(last));
                mark.map_or("no type", |&(_, name)| name)
            });
            note(name.unwrap_or("the list of types"), 1);
        }
        if mine.len() != other.len() {
            note("the length", mine.len().abs_diff(other.len()));
        }
        found
    }

    /// Creates an empty writer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Hands over what stands for `T` in this session.
    pub fn give<T: Clone + 'static>(&mut self, value: T) {
        self.host.give(value);
    }

    /// What this session has for `T`.
    pub fn host<T: Clone + 'static>(&self) -> Result<T, StateError> {
        self.host.get()
    }

    /// Adds texts that a `&'static str` can turn out to be, the same as for the reader.
    pub fn know_names(&mut self, names: &[&'static str]) {
        self.names.extend_from_slice(names);
    }

    /// Whether the reader will find `text`. Better to hear of it now than with the file in hand.
    pub fn check_name(&self, text: &'static str) -> Result<(), StateError> {
        if self.names.contains(&text) {
            return Ok(());
        }
        Err(StateError::Unsupported(format!("the name {text:?}")))
    }

    /// Appends raw bytes.
    pub fn put_bytes(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    /// Appends one byte.
    pub fn put_u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    /// Appends a number.
    pub fn put_u32(&mut self, value: u32) {
        self.put_bytes(&value.to_le_bytes());
    }

    /// Appends a number.
    pub fn put_u64(&mut self, value: u64) {
        self.put_bytes(&value.to_le_bytes());
    }

    /// Appends the length of a list.
    pub fn put_len(&mut self, len: usize) {
        self.put_u64(u64::try_from(len).unwrap_or(u64::MAX));
    }

    /// The next bytes are those of the field `name`.
    pub fn at_field(&mut self, name: &'static str) {
        if let Some(marks) = &mut self.marks {
            marks.push((self.bytes.len(), name));
        }
    }

    /// Records that the file has a `name` with this layout.
    pub fn note_type(&mut self, name: &'static str, layout: u64) -> Result<(), StateError> {
        self.at_field(name);
        match self.types.insert(name, layout) {
            Some(before) if before != layout => Err(StateError::AmbiguousType(name)),
            _ => Ok(()),
        }
    }

    /// Writes a shared part: its contents the first time, its number after that.
    pub fn put_shared<T: SaveShared>(&mut self, part: &Arc<T>) -> Result<(), StateError> {
        let address = Arc::as_ptr(part).addr();
        if let Some(&id) = self.shared.get(&address) {
            self.put_u8(0);
            self.put_u32(id);
            return Ok(());
        }
        let id = u32::try_from(self.shared.len()).unwrap_or(u32::MAX);
        // Known before its contents are written: a part that leads back to itself ends here.
        self.shared.insert(address, id);
        self.put_u8(1);
        self.put_u32(id);
        part.save_shared(self)
    }

    /// The file: the layouts, then the state.
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        let mut out = Self::new();
        out.put_len(self.types.len());
        for (name, layout) in &self.types {
            out.put_len(name.len());
            out.put_bytes(name.as_bytes());
            out.put_u64(*layout);
        }
        out.put_bytes(&self.bytes);
        out.bytes
    }
}

/// Reads a state back, together with what the running session gives to it.
pub struct StateReader<'a> {
    rest: &'a [u8],
    types: BTreeMap<String, u64>,
    shared: HashMap<u32, Box<dyn Any>>,
    host: Host,
    names: Vec<&'static str>,
}

impl std::fmt::Debug for StateReader<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateReader")
            .field("rest", &self.rest.len())
            .field("types", &self.types.len())
            .field("shared", &self.shared.len())
            .finish_non_exhaustive()
    }
}

impl<'a> StateReader<'a> {
    /// Opens what [`StateWriter::finish`] made.
    pub fn new(data: &'a [u8]) -> Result<Self, StateError> {
        let mut reader = Self {
            rest: data,
            types: BTreeMap::new(),
            shared: HashMap::new(),
            host: Host::default(),
            names: Vec::new(),
        };
        let types = reader.get_len(1)?;
        for _ in 0..types {
            let len = reader.get_len(1)?;
            let name = reader.get_bytes(len)?;
            let name = std::str::from_utf8(name).map_err(|_| StateError::Value("type name"))?;
            let layout = reader.get_u64()?;
            reader.types.insert(name.to_owned(), layout);
        }
        Ok(reader)
    }

    /// Hands over what stands for `T` in this session.
    pub fn give<T: Clone + 'static>(&mut self, value: T) {
        self.host.give(value);
    }

    /// What this session has for `T`.
    pub fn host<T: Clone + 'static>(&self) -> Result<T, StateError> {
        self.host.get()
    }

    /// Adds texts that a `&'static str` can turn out to be.
    pub fn know_names(&mut self, names: &[&'static str]) {
        self.names.extend_from_slice(names);
    }

    /// The text of the program that reads the same.
    pub fn static_name(&self, text: &str) -> Result<&'static str, StateError> {
        self.names
            .iter()
            .copied()
            .find(|name| *name == text)
            .ok_or_else(|| StateError::Unsupported(format!("the name {text:?}")))
    }

    /// Takes the next `len` bytes.
    pub fn get_bytes(&mut self, len: usize) -> Result<&'a [u8], StateError> {
        let (bytes, rest) = self
            .rest
            .split_at_checked(len)
            .ok_or(StateError::Truncated)?;
        self.rest = rest;
        Ok(bytes)
    }

    /// Takes the next `N` bytes.
    pub fn get_array<const N: usize>(&mut self) -> Result<[u8; N], StateError> {
        let (bytes, rest) = self
            .rest
            .split_first_chunk::<N>()
            .ok_or(StateError::Truncated)?;
        self.rest = rest;
        Ok(*bytes)
    }

    /// Takes one byte.
    pub fn get_u8(&mut self) -> Result<u8, StateError> {
        self.get_array::<1>().map(|[byte]| byte)
    }

    /// Takes a number.
    pub fn get_u32(&mut self) -> Result<u32, StateError> {
        self.get_array().map(u32::from_le_bytes)
    }

    /// Takes a number.
    pub fn get_u64(&mut self) -> Result<u64, StateError> {
        self.get_array().map(u64::from_le_bytes)
    }

    /// Takes the length of a list whose elements have at least `each` bytes, which bounds what a
    /// damaged file can make us allocate.
    pub fn get_len(&mut self, each: usize) -> Result<usize, StateError> {
        let len = self.get_u64()?;
        let most = self.rest.len().checked_div(each.max(1)).unwrap_or(0);
        usize::try_from(len)
            .ok()
            .filter(|&len| len <= most)
            .ok_or(StateError::TooLong(len))
    }

    /// Checks that `name` had this layout when the file was written.
    pub fn check_type(&self, name: &'static str, layout: u64) -> Result<(), StateError> {
        if self.types.get(name) == Some(&layout) {
            Ok(())
        } else {
            Err(StateError::LayoutChanged(name.to_owned()))
        }
    }

    fn known_shared<T: 'static>(&self, id: u32) -> Result<Arc<T>, StateError> {
        self.shared
            .get(&id)
            .and_then(|part| part.downcast_ref::<Arc<T>>())
            .cloned()
            .ok_or(StateError::Shared(id))
    }

    /// Reads a shared part that nobody in this session holds yet, or finds the one that was read.
    pub fn load_shared<T: SaveShared + 'static>(&mut self) -> Result<Arc<T>, StateError> {
        let has_contents = self.get_u8()?;
        let id = self.get_u32()?;
        if has_contents == 0 {
            return self.known_shared(id);
        }
        let part = Arc::new(T::load_shared(self)?);
        self.shared.insert(id, Box::new(Arc::clone(&part)));
        Ok(part)
    }

    /// Fills `part`, which others in this session hold too.
    pub fn restore_shared<T: SaveShared + 'static>(
        &mut self,
        part: &mut Arc<T>,
    ) -> Result<(), StateError> {
        let has_contents = self.get_u8()?;
        let id = self.get_u32()?;
        if has_contents == 0 {
            *part = self.known_shared(id)?;
            return Ok(());
        }
        self.shared.insert(id, Box::new(Arc::clone(part)));
        part.restore_shared(self)
    }

    /// Ends the reading: anything left means that it went wrong somewhere.
    pub fn finish(self) -> Result<(), StateError> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(StateError::Value("data after the end"))
        }
    }
}
