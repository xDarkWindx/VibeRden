//! [`SaveState`] for what the standard library has.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::marker::PhantomData;
use std::num::{NonZeroU16, NonZeroU32, NonZeroU64};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicI64, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};
use std::time::Duration;

use crate::{SaveShared, SaveState, StateError, StateReader, StateWriter};

macro_rules! numbers {
    ($($ty:ty),*) => {$(
        impl SaveState for $ty {
            fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
                w.put_bytes(&self.to_le_bytes());
                Ok(())
            }
            fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
                r.get_array().map(Self::from_le_bytes)
            }
        }
    )*};
}
numbers!(u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64);

macro_rules! sizes {
    ($($ty:ty => $wide:ty),*) => {$(
        impl SaveState for $ty {
            fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
                <$wide>::try_from(*self)
                    .map_err(|_| StateError::Value(stringify!($ty)))?
                    .save(w)
            }
            fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
                Self::try_from(<$wide>::load(r)?).map_err(|_| StateError::Value(stringify!($ty)))
            }
        }
    )*};
}
sizes!(usize => u64, isize => i64);

macro_rules! nonzero {
    ($($ty:ty),*) => {$(
        impl SaveState for $ty {
            fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
                self.get().save(w)
            }
            fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
                Self::new(SaveState::load(r)?).ok_or(StateError::Value(stringify!($ty)))
            }
        }
    )*};
}
nonzero!(NonZeroU16, NonZeroU32, NonZeroU64);

macro_rules! atomics {
    ($($ty:ty),*) => {$(
        // The session stands still while it is written or filled, and whoever goes on afterwards is
        // released by a lock, so the order of these accesses among themselves says nothing.
        impl SaveShared for $ty {
            fn save_shared(&self, w: &mut StateWriter) -> Result<(), StateError> {
                self.load(Ordering::Acquire).save(w)
            }
            fn restore_shared(&self, r: &mut StateReader<'_>) -> Result<(), StateError> {
                self.store(SaveState::load(r)?, Ordering::Release);
                Ok(())
            }
            fn load_shared(r: &mut StateReader<'_>) -> Result<Self, StateError> {
                SaveState::load(r).map(Self::new)
            }
        }
        impl SaveState for $ty {
            fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
                self.save_shared(w)
            }
            fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
                Self::load_shared(r)
            }
        }
    )*};
}
atomics!(
    AtomicBool,
    AtomicU8,
    AtomicU32,
    AtomicU64,
    AtomicUsize,
    AtomicI32,
    AtomicI64
);

impl SaveState for bool {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.put_u8(u8::from(*self));
        Ok(())
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        match r.get_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(StateError::Value("bool")),
        }
    }
}

impl SaveState for () {
    fn save(&self, _w: &mut StateWriter) -> Result<(), StateError> {
        Ok(())
    }
    fn load(_r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Ok(())
    }
}

impl<T: ?Sized> SaveState for PhantomData<T> {
    fn save(&self, _w: &mut StateWriter) -> Result<(), StateError> {
        Ok(())
    }
    fn load(_r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Ok(Self)
    }
}

impl SaveState for Duration {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.put_u64(self.as_secs());
        w.put_u32(self.subsec_nanos());
        Ok(())
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let (secs, nanos) = (r.get_u64()?, r.get_u32()?);
        if nanos >= 1_000_000_000 {
            return Err(StateError::Value("Duration"));
        }
        Ok(Self::new(secs, nanos))
    }
}

impl SaveState for String {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.put_len(self.len());
        w.put_bytes(self.as_bytes());
        Ok(())
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let len = r.get_len(1)?;
        let bytes = r.get_bytes(len)?.to_vec();
        Self::from_utf8(bytes).map_err(|_| StateError::Value("text"))
    }
}

/// Only for texts that the program itself has, see [`StateReader::know_names`].
impl SaveState for &'static str {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.check_name(self)?;
        w.put_len(self.len());
        w.put_bytes(self.as_bytes());
        Ok(())
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let text = String::load(r)?;
        r.static_name(&text)
    }
}

impl<T: SaveState> SaveState for Option<T> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.put_u8(u8::from(self.is_some()));
        self.as_ref().map_or(Ok(()), |value| value.save(w))
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        bool::load(r)?.then(|| T::load(r)).transpose()
    }
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        if !bool::load(r)? {
            *self = None;
        } else if let Some(value) = self {
            value.restore(r)?;
        } else {
            *self = Some(T::load(r)?);
        }
        Ok(())
    }
}

impl<T: SaveState> SaveState for Box<T> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        T::save(self, w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        T::load(r).map(Self::new)
    }
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        T::restore(self, r)
    }
}

fn save_all<'a, T: SaveState + 'a>(
    len: usize,
    values: impl Iterator<Item = &'a T>,
    w: &mut StateWriter,
) -> Result<(), StateError> {
    w.put_len(len);
    for value in values {
        value.save(w)?;
    }
    Ok(())
}

/// Reads `len` values. The room for them grows as they come: a type may take more memory than its
/// bytes in the file, and the length is only known not to exceed those.
fn load_all<T: SaveState>(len: usize, r: &mut StateReader<'_>) -> Result<Vec<T>, StateError> {
    let mut values = Vec::with_capacity(len.min(4096));
    for _ in 0..len {
        values.push(T::load(r)?);
    }
    Ok(values)
}

impl<T: SaveState> SaveState for Vec<T> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        save_all(self.len(), self.iter(), w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let len = r.get_len(1)?;
        load_all(len, r)
    }
}

impl<T: SaveState> SaveState for Box<[T]> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        save_all(self.len(), self.iter(), w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Vec::load(r).map(Vec::into_boxed_slice)
    }
}

impl<T: SaveState> SaveState for VecDeque<T> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        save_all(self.len(), self.iter(), w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Vec::load(r).map(Self::from)
    }
}

impl<T: SaveState + Ord> SaveState for BTreeSet<T> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        save_all(self.len(), self.iter(), w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Vec::load(r).map(Self::from_iter)
    }
}

impl<K: SaveState + Ord, V: SaveState> SaveState for BTreeMap<K, V> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.put_len(self.len());
        for (key, value) in self {
            key.save(w)?;
            value.save(w)?;
        }
        Ok(())
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let len = r.get_len(1)?;
        load_all::<(K, V)>(len, r).map(Self::from_iter)
    }
}

impl<T: SaveState, const N: usize> SaveState for [T; N] {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.iter().try_for_each(|value| value.save(w))
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Self::try_from(load_all(N, r)?).map_err(|_| StateError::Truncated)
    }
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.iter_mut().try_for_each(|value| value.restore(r))
    }
}

macro_rules! tuples {
    ($(($($name:ident $at:tt),+)),+) => {$(
        impl<$($name: SaveState),+> SaveState for ($($name,)+) {
            fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
                $(self.$at.save(w)?;)+
                Ok(())
            }
            fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
                Ok(($($name::load(r)?,)+))
            }
        }
    )+};
}
tuples!(
    (A 0),
    (A 0, B 1),
    (A 0, B 1, C 2),
    (A 0, B 1, C 2, D 3),
    (A 0, B 1, C 2, D 3, E 4),
    (A 0, B 1, C 2, D 3, E 4, F 5)
);

impl<T: SaveState> SaveShared for Mutex<T> {
    fn save_shared(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.lock().unwrap_or_else(PoisonError::into_inner).save(w)
    }
    fn restore_shared(&self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        (self.lock().unwrap_or_else(PoisonError::into_inner)).restore(r)
    }
    fn load_shared(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        T::load(r).map(Self::new)
    }
}

impl<T: SaveState> SaveShared for RwLock<T> {
    fn save_shared(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.read().unwrap_or_else(PoisonError::into_inner).save(w)
    }
    fn restore_shared(&self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        (self.write().unwrap_or_else(PoisonError::into_inner)).restore(r)
    }
    fn load_shared(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        T::load(r).map(Self::new)
    }
}

impl<T: SaveShared + 'static> SaveState for Arc<T> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.put_shared(self)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        r.load_shared()
    }
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        r.restore_shared(self)
    }
}

/// A part that somebody else owns. It is gone after loading if no owner of it is loaded too.
impl<T: SaveShared + 'static> SaveState for Weak<T> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.upgrade().save(w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let part = Option::<Arc<T>>::load(r)?;
        Ok(part.map_or_else(Self::new, |part| Arc::downgrade(&part)))
    }
}

/// Something that is only counted.
impl SaveShared for () {
    fn save_shared(&self, _w: &mut StateWriter) -> Result<(), StateError> {
        Ok(())
    }
    fn restore_shared(&self, _r: &mut StateReader<'_>) -> Result<(), StateError> {
        Ok(())
    }
    fn load_shared(_r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Ok(())
    }
}

impl<T: SaveShared, const N: usize> SaveShared for [T; N] {
    fn save_shared(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.iter().try_for_each(|value| value.save_shared(w))
    }
    fn restore_shared(&self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.iter().try_for_each(|value| value.restore_shared(r))
    }
    fn load_shared(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let values = (0..N)
            .map(|_| T::load_shared(r))
            .collect::<Result<Vec<_>, _>>()?;
        Self::try_from(values).map_err(|_| StateError::Truncated)
    }
}

/// A lock that only one owner has is saved like its contents.
impl<T: SaveState> SaveState for Mutex<T> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.save_shared(w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Self::load_shared(r)
    }
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.restore_shared(r)
    }
}
