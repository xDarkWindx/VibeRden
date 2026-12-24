//! Pointers that a program reads from a table in memory, at an index known only at run time.
//!
//! A storage buffer needs its address before the draw. By then the table can be read, so the host
//! binds, as one buffer, the memory that holds everything the pointers lead to
//! ([`TablePart::Memory`]), and tells the program where that buffer starts ([`TablePart::Place`]).
//! The program compares the address it computed with that place, whichever pointer it came from.

/// A table of pointers in the storage buffer whose address is in the driver's constant buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PointerTable {
    /// Constant buffer offset of the descriptor of the buffer with the table: address, then size.
    pub holder: u32,
    /// Offset of the first pointer in the table.
    pub first: u32,
    /// Bytes between pointers. Zero when the program always takes the first one.
    pub stride: u32,
}

/// What a storage buffer named by a [`PointerTable`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TablePart {
    /// The memory that the pointers lead to.
    Memory,
    /// Where that memory is bound: the two words of its first guest address.
    Place,
}

impl PointerTable {
    /// Bytes of a [`TablePart::Place`].
    pub const PLACE_BYTES: u32 = 8;

    /// Packs the table to take the place of a constant buffer offset in the instructions and in
    /// [`SsboBinding`](super::SsboBinding).
    ///
    /// Bit 1 tells it from [`pack_table_entry`](super::pack_table_entry) and bit 0 from
    /// [`PointerArray`](super::PointerArray). `None` if an offset is unaligned or does not fit.
    #[must_use]
    pub const fn pack(self, part: TablePart) -> Option<u32> {
        if self.holder > 0xFF8
            || self.holder & 7 != 0
            || self.first > 0x3FFC
            || self.first & 3 != 0
            || self.stride > 0x7F8
            || self.stride & 7 != 0
        {
            return None;
        }
        let part = match part {
            TablePart::Memory => 0,
            TablePart::Place => 1,
        };
        Some(
            (self.holder >> 3) << 23
                | (self.stride >> 3) << 15
                | (self.first >> 2) << 3
                | part << 2
                | 2,
        )
    }

    /// The table in a location made by [`Self::pack`].
    #[must_use]
    pub const fn unpack(location: u32) -> Option<(Self, TablePart)> {
        if location & 3 != 2 {
            return None;
        }
        let part = if location & 4 == 0 {
            TablePart::Memory
        } else {
            TablePart::Place
        };
        let table = Self {
            holder: (location >> 23) << 3,
            first: (location >> 3 & 0xFFF) << 2,
            stride: (location >> 15 & 0xFF) << 3,
        };
        Some((table, part))
    }

    /// The pointers in the bytes of the table, without the null ones.
    pub fn pointers(self, table: &[u8]) -> impl Iterator<Item = u64> + '_ {
        let to_usize = |bytes: u32| usize::try_from(bytes).unwrap_or(usize::MAX);
        let (stride, count) = match self.stride {
            0 => (8, 1),
            stride => (to_usize(stride), usize::MAX),
        };
        table
            .get(to_usize(self.first)..)
            .unwrap_or(&[])
            .chunks(stride)
            .take(count)
            .filter_map(|entry| entry.first_chunk::<8>())
            .map(|&pointer| u64::from_le_bytes(pointer))
            .filter(|&pointer| pointer != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::{PointerTable, TablePart};
    use crate::ir::{PointerArray, pack_table_entry, split_table_entry};

    const TABLE: PointerTable = PointerTable {
        holder: 0x110,
        first: 4,
        stride: 16,
    };

    #[test]
    fn a_table_survives_its_location_and_is_no_other_kind() {
        for table in [
            TABLE,
            PointerTable {
                holder: 0xFF8,
                first: 0x3FFC,
                stride: 0x7F8,
            },
            PointerTable { stride: 0, ..TABLE },
        ] {
            for part in [TablePart::Memory, TablePart::Place] {
                let location = table.pack(part).unwrap();
                assert_eq!(PointerTable::unpack(location), Some((table, part)));
                assert_eq!(PointerArray::unpack(location), None);
                assert_eq!(split_table_entry(location), (table.holder, None));
            }
        }
        let array = PointerArray {
            first: 0x118,
            stride: 8,
            entry: None,
        };
        for other in [
            0x110,
            pack_table_entry(0x110, 8).unwrap(),
            array.pack().unwrap(),
        ] {
            assert_eq!(PointerTable::unpack(other), None);
        }
    }

    #[test]
    fn what_does_not_fit_has_no_location() {
        for table in [
            PointerTable {
                holder: 0x1000,
                ..TABLE
            },
            PointerTable {
                holder: 0x114,
                ..TABLE
            },
            PointerTable {
                first: 0x4000,
                ..TABLE
            },
            PointerTable { first: 2, ..TABLE },
            PointerTable {
                stride: 0x800,
                ..TABLE
            },
            PointerTable {
                stride: 12,
                ..TABLE
            },
        ] {
            assert_eq!(table.pack(TablePart::Memory), None, "{table:?}");
        }
    }

    #[test]
    fn pointers_are_read_where_the_program_takes_them() {
        let mut bytes = vec![0u8; 44];
        for (at, pointer) in [(4, 0x1000u64), (12, 0x2000), (20, 0x3000)] {
            bytes[at..at + 8].copy_from_slice(&pointer.to_le_bytes());
        }
        let read = |table: PointerTable, bytes: &[u8]| table.pointers(bytes).collect::<Vec<_>>();
        // The third is null and there is no room for a fourth.
        assert_eq!(read(TABLE, &bytes), [0x1000, 0x3000]);
        assert_eq!(read(TABLE, &bytes[..27]), [0x1000]);
        assert_eq!(
            read(PointerTable { stride: 8, ..TABLE }, &bytes),
            [0x1000, 0x2000, 0x3000]
        );
        assert_eq!(read(PointerTable { stride: 0, ..TABLE }, &bytes), [0x1000]);
        assert_eq!(read(TABLE, &[]), [0u64; 0]);
    }
}
