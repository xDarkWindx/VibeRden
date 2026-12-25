//! What the driver of the console keeps in constant buffer 0 for a program of Switch 2.
//!
//! A shader finds its storage buffers there as descriptors, one after the other: an address and the
//! size of the buffer. A kernel of a compute library finds its arguments there instead, and an
//! address may come before anything: another address, or a count that would pass for a size. The
//! program tells which it is: a kernel takes its stack pointer and the descriptor of all memory from
//! the bank, whoever takes an argument reads it, and descriptors are aligned.
//!
//! Measured in Ocarina and Fire Emblem: all 12 programs with arguments read both and none of the 97
//! with descriptors does. The sizes fit what each program is known to reach, and where buffers
//! follow each other in memory each ends where the next one starts.

use std::collections::BTreeSet;

use crate::contract::ShaderStage;
use crate::ir::{Inst, IrProgram};

const DRIVER_BANK: u32 = 0;
/// Where a kernel finds its stack pointer, and the descriptor that its accesses to any memory name.
/// One without a stack has only the second.
const OF_KERNELS: [u32; 2] = [0x28, 0x118];
/// Bytes of the descriptor of a storage buffer. Its size is in the second half.
const DESCRIPTOR_BYTES: u32 = 16;
/// The largest constant buffer. A location past it is an entry of a table in memory.
const CONSTANT_BUFFER_BYTES: u32 = 0x1_0000;

/// Marks the buffers whose address comes from a descriptor that also holds their size.
pub(crate) fn mark_sized_buffers(program: &mut IrProgram) {
    let mut read = BTreeSet::new();
    let mut may_be_kernel = false;
    for node in program.blocks.iter().flat_map(|block| &block.insts) {
        match node.inst {
            Inst::LoadCbuf {
                binding: DRIVER_BANK,
                byte_offset,
            } => {
                read.insert(byte_offset);
            }
            Inst::LoadCbufDynamic {
                binding: DRIVER_BANK,
                ..
            } => may_be_kernel = true,
            _ => {}
        }
    }
    // Handles that an instruction names itself.
    let resources = &program.resources;
    let textures = resources.textures_2d.iter();
    let images = resources.storage_images.iter().map(|image| image.handle);
    let handles = (textures.map(|t| (t.cbuf_binding, t.cbuf_byte_offset)))
        .chain(images.map(|handle| (handle.cbuf_binding, handle.cbuf_byte_offset)));
    read.extend(handles.filter_map(|(bank, at)| (bank == Some(DRIVER_BANK)).then_some(at)));
    // The locations of what is in tables are past the bank, or no multiple of a word.
    let is_address =
        |bank, at: u32| bank == DRIVER_BANK && at < CONSTANT_BUFFER_BYTES && at.is_multiple_of(4);
    let is_descriptor = |at: u32| {
        let size = at.saturating_add(DESCRIPTOR_BYTES / 2)..at.saturating_add(DESCRIPTOR_BYTES);
        at.is_multiple_of(DESCRIPTOR_BYTES) && read.range(size).next().is_none()
    };
    may_be_kernel |=
        program.stage == ShaderStage::Compute && OF_KERNELS.iter().any(|word| read.contains(word));
    let ssbos = &mut program.resources.ssbos;
    // A program has either descriptors or arguments.
    let has_descriptors = !may_be_kernel
        && (ssbos.iter())
            .filter(|s| is_address(s.cbuf_binding, s.cbuf_byte_offset))
            .all(|s| is_descriptor(s.cbuf_byte_offset));
    for ssbo in ssbos {
        ssbo.size_follows = has_descriptors && is_address(ssbo.cbuf_binding, ssbo.cbuf_byte_offset);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        IrType, PointerTable, SsboBinding, SsboWriteExtent, StorageImageBinding, StorageImageDim,
        StorageImageFormat, StorageImageHandle, TablePart, TexTarget, Texture2dBinding,
        pack_table_entry,
    };

    /// Which of the buffers with their address at `places` have a size, in a program that reads the
    /// words `read` of constant buffers besides.
    fn sized(places: &[(u32, u32)], read: &[(u32, u32)]) -> Vec<bool> {
        sized_in(IrProgram::new(ShaderStage::Compute), places, read)
    }

    fn sized_in(mut program: IrProgram, places: &[(u32, u32)], read: &[(u32, u32)]) -> Vec<bool> {
        let block = program.new_block();
        let words = places
            .iter()
            .flat_map(|&(b, at)| [(b, at), (b, at.saturating_add(4))]);
        for (binding, byte_offset) in words.chain(read.iter().copied()) {
            let load = Inst::LoadCbuf {
                binding,
                byte_offset,
            };
            program.emit(block, Some(IrType::U32), load);
        }
        let ssbo = |&(cbuf_binding, cbuf_byte_offset): &(u32, u32)| SsboBinding {
            binding: 0,
            cbuf_binding,
            cbuf_byte_offset,
            writable: false,
            min_byte_range: 4,
            write_extent: SsboWriteExtent::default(),
            array: None,
            size_follows: false,
        };
        program.resources.ssbos = places.iter().map(ssbo).collect();
        mark_sized_buffers(&mut program);
        let ssbos = program.resources.ssbos.iter();
        ssbos.map(|s| s.size_follows).collect()
    }

    #[test]
    fn a_descriptor_of_the_driver_holds_a_size() {
        assert_eq!(sized(&[(0, 0x10), (0, 0x20)], &[(0, 0x30)]), [true, true]);
        // The game keeps addresses without a size in its own banks, and in tables in memory.
        let entry = pack_table_entry(0x40, 0x20).unwrap();
        let places = [(4, 0x10), (0, entry), (0, 0x10)];
        assert_eq!(sized(&places, &[(4, 0x18)]), [false, false, true]);
        let table = PointerTable {
            holder: 0,
            first: 0x10,
            stride: 8,
        };
        let place = table.pack(TablePart::Memory).unwrap();
        assert!(place < CONSTANT_BUFFER_BYTES);
        assert_eq!(sized(&[(0, place), (0, 0x10)], &[]), [false, true]);
    }

    #[test]
    fn a_handle_after_an_address_is_no_size() {
        for (bank, has_size) in [(Some(0), false), (Some(2), true), (None, true)] {
            let mut program = IrProgram::new(ShaderStage::Compute);
            program.resources.textures_2d = vec![Texture2dBinding {
                binding: 0,
                cbuf_binding: bank,
                cbuf_byte_offset: 0x18,
                target: TexTarget::Color2D,
                query_only: false,
            }];
            assert_eq!(sized_in(program, &[(0, 0x10)], &[]), [has_size]);
            let mut program = IrProgram::new(ShaderStage::Compute);
            program.resources.storage_images = vec![StorageImageBinding {
                binding: 0,
                handle: StorageImageHandle {
                    cbuf_binding: bank,
                    cbuf_byte_offset: 0x18,
                },
                dim: StorageImageDim::Dim2D,
                format: StorageImageFormat::Rgba16f,
                readable: false,
                writable: true,
            }];
            assert_eq!(sized_in(program, &[(0, 0x10)], &[]), [has_size]);
        }
    }

    #[test]
    fn an_argument_after_an_address_is_no_size() {
        // The program reads what follows one of its addresses.
        for word in [0x178, 0x17C] {
            assert_eq!(sized(&[(0, 0x160), (0, 0x170)], &[(0, word)]), [false; 2]);
        }
        // Another address follows.
        assert_eq!(sized(&[(0, 0x160), (0, 0x168)], &[]), [false; 2]);
        assert_eq!(sized(&[(0, 0x170), (0, 0x2D8)], &[]), [false; 2]);
    }

    #[test]
    fn a_kernel_has_no_descriptors() {
        // Its only address comes before an argument that it does not use.
        for word in [0x28, 0x118] {
            assert_eq!(sized(&[(0, 0x180)], &[(0, word)]), [false]);
            assert_eq!(sized(&[(0, 0x180)], &[(4, word)]), [true]);
            // What draws is no kernel.
            let program = IrProgram::new(ShaderStage::Fragment);
            assert_eq!(sized_in(program, &[(0, 0x180)], &[(0, word)]), [true]);
        }
    }

    #[test]
    fn a_program_that_can_read_the_whole_bank_may_read_a_size() {
        let mut program = IrProgram::new(ShaderStage::Compute);
        let block = program.new_block();
        let byte_offset = program.emit(block, Some(IrType::U32), Inst::ConstU32(8));
        let load = Inst::LoadCbufDynamic {
            binding: 0,
            byte_offset,
        };
        program.emit(block, Some(IrType::U32), load);
        program.resources.ssbos = vec![SsboBinding {
            binding: 0,
            cbuf_binding: 0,
            cbuf_byte_offset: 0x10,
            writable: false,
            min_byte_range: 4,
            write_extent: SsboWriteExtent::default(),
            array: None,
            size_follows: false,
        }];
        mark_sized_buffers(&mut program);
        assert!(!program.resources.ssbos[0].size_follows);
    }
}
