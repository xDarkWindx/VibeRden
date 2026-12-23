//! Pass-through geometry programs, written out as ordinary ones.
//!
//! The header of such a program tells the hardware to copy the vertices of the primitive to the
//! output; the code only says which viewports receive it. The host extension that does the same
//! exists on one vendor alone, so every exit of the program copies the vertices itself.

use std::collections::BTreeSet;

use super::lower::LowerCtx;
use super::lower_io::attr_from_byte_offset;
use crate::contract::{AttributeWords, GeometryOutputTopology, ShaderError};
use crate::ir::{AttrId, BlockId, CmpOp, Inst, IrType, LocalId, ValueId};

/// Byte offset of the mask of the viewports that receive the primitive.
pub(super) const VIEWPORT_MASK_OFFSET: u32 = 0x3A0;

/// Viewports of the hardware, one bit each in the mask.
const VIEWPORTS: u32 = 16;

/// What a pass-through program does on its exits.
#[derive(Debug, Clone)]
pub(super) struct Passthrough {
    attrs: AttributeWords,
    /// The mask the program stored last.
    mask: LocalId,
    /// Every viewport that some mask of the program names. `None` until it stores one: the
    /// primitive then goes to the first viewport.
    viewports: Option<u32>,
    /// Blocks that store a mask whenever they run.
    stores: BTreeSet<BlockId>,
}

/// Where the program may go on after its block ends with `last`.
fn next_blocks(last: &Inst) -> Vec<BlockId> {
    match last {
        Inst::Branch(next) => vec![*next],
        Inst::CondBranch {
            true_block,
            false_block,
            ..
        } => vec![*true_block, *false_block],
        Inst::LoopCondBranch {
            body_block,
            merge_block,
            ..
        } => vec![*body_block, *merge_block],
        Inst::Switch {
            default_block,
            targets,
            ..
        } => targets
            .iter()
            .map(|&(_, block)| block)
            .chain([*default_block])
            .collect(),
        _ => Vec::new(),
    }
}

impl LowerCtx<'_> {
    /// Notes what a pass-through program copies. Any other program is left alone.
    pub(super) fn open_passthrough(&mut self, attrs: AttributeWords) {
        if self.header.geometry_passthrough() {
            self.passthrough = Some(Passthrough {
                attrs,
                mask: self.program.new_local(IrType::U32),
                viewports: None,
                stores: BTreeSet::new(),
            });
        }
    }

    /// Until the program stores a mask, the primitive goes to the first viewport.
    pub(super) fn init_viewport_mask(&mut self) {
        if let Some(&Passthrough { mask, .. }) = self.passthrough.as_ref() {
            let value = self.const_u32(1);
            self.emit(None, Inst::StoreLocal { local: mask, value });
        }
    }

    /// `AST a[0x3A0]`: `value` names the viewports that receive the primitive.
    pub(super) fn store_viewport_mask(
        &mut self,
        value: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let value = self.resolve_u32_under_guard(value, guard);
        // A host geometry shader declares how many vertices it writes at most, so the viewports
        // have to be known here.
        let Some(&Inst::ConstU32(mask)) = self.program.get_inst(value).map(|node| &node.inst)
        else {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "viewport mask that is not a constant",
            });
        };
        let block = self.cur_block();
        let Some(passthrough) = self.passthrough.as_mut() else {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "viewport mask outside a pass-through geometry program",
            });
        };
        passthrough.viewports = Some(passthrough.viewports.unwrap_or(0) | mask);
        if guard.is_none() {
            passthrough.stores.insert(block);
        }
        let local = passthrough.mask;
        let value = match guard {
            None => value,
            Some(cond) => {
                let old = self.emit(Some(IrType::U32), Inst::LoadLocal(local));
                self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond,
                        if_true: value,
                        if_false: old,
                        ty: IrType::U32,
                    },
                )
            }
        };
        self.emit(None, Inst::StoreLocal { local, value });
        Ok(())
    }

    fn last_inst(&self, block: BlockId) -> Option<&Inst> {
        let block = self.program.blocks.iter().find(|other| other.id == block)?;
        block.insts.last().map(|node| &node.inst)
    }

    /// Whether the program that starts at `start` may end before any of `stores` has run.
    fn may_end_before(&self, stores: &BTreeSet<BlockId>, start: BlockId) -> bool {
        let mut seen = stores.clone();
        let mut left = vec![start];
        while let Some(block) = left.pop() {
            if !seen.insert(block) {
                continue;
            }
            match self.last_inst(block) {
                Some(Inst::Return) => return true,
                Some(last) => left.extend(next_blocks(last)),
                None => {}
            }
        }
        false
    }

    /// Copies the primitive on every exit of a pass-through program, once for each viewport of
    /// the mask. The code of the program starts at `start`.
    pub(super) fn copy_vertices_on_exits(&mut self, start: BlockId) -> Result<(), ShaderError> {
        let Some(Passthrough {
            attrs,
            mask,
            mut viewports,
            stores,
        }) = self.passthrough.take()
        else {
            return Ok(());
        };
        if let Some(viewports) = &mut viewports
            && self.may_end_before(&stores, start)
        {
            *viewports |= 1;
        }
        let Some(info) = self.program.geometry.as_mut() else {
            return Ok(());
        };
        let vertices = match info.output_topology {
            GeometryOutputTopology::Points => 1,
            GeometryOutputTopology::LineStrip => 2,
            GeometryOutputTopology::TriangleStrip => 3,
        };
        if info.input_topology.vertex_count() != vertices {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "pass-through geometry program for another kind of primitive",
            });
        }
        let copies = viewports.map_or(1, |all| (all & 0xFFFF).count_ones());
        info.max_output_vertices = copies.max(1).saturating_mul(vertices);
        let attrs = attrs
            .byte_offsets()
            .map(|byte| attr_from_byte_offset(byte, 0))
            .collect::<Result<Vec<_>, _>>()?;
        if attrs
            .iter()
            .any(|attr| matches!(attr, AttrId::Layer | AttrId::ViewportIndex))
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "pass-through geometry program that copies the layer or the viewport",
            });
        }

        let exits: Vec<BlockId> = self
            .program
            .blocks
            .iter_mut()
            .filter(|block| {
                matches!(
                    block.insts.last().map(|node| &node.inst),
                    Some(Inst::Return)
                )
            })
            .map(|block| {
                block.insts.pop();
                block.id
            })
            .collect();
        for exit in exits {
            self.set_cur_block(exit);
            match viewports {
                None => self.copy_vertices(&attrs, vertices, None),
                // No primitive comes out, but the next stage still needs the outputs declared.
                Some(all) if all & 0xFFFF == 0 => self.copy_vertex(&attrs, 0),
                Some(all) => {
                    for viewport in (0..VIEWPORTS).filter(|n| (all >> n) & 1 != 0) {
                        // A primitive goes to the first viewport anyway, and naming it needs a
                        // device that has several.
                        let index = (all & 0xFFFF != 1).then_some(viewport);
                        self.copy_vertices_if_named(&attrs, vertices, mask, viewport, index);
                    }
                }
            }
            self.emit(None, Inst::Return);
        }
        Ok(())
    }

    fn copy_vertices_if_named(
        &mut self,
        attrs: &[AttrId],
        vertices: u32,
        mask: LocalId,
        viewport: u32,
        index: Option<u32>,
    ) {
        let named = self.emit(Some(IrType::U32), Inst::LoadLocal(mask));
        let bit = self.const_u32(1 << (viewport & 31));
        let zero = self.const_u32(0);
        let own = self.emit(Some(IrType::U32), Inst::BitAnd(named, bit));
        let cond = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: own,
                rhs: zero,
            },
        );
        let copy = self.new_block();
        let merge = self.new_block();
        self.emit(
            None,
            Inst::CondBranch {
                cond,
                true_block: copy,
                false_block: merge,
                merge_block: merge,
            },
        );
        self.set_cur_block(copy);
        self.copy_vertices(attrs, vertices, index);
        self.emit(None, Inst::Branch(merge));
        self.set_cur_block(merge);
    }

    fn copy_vertex(&mut self, attrs: &[AttrId], vertex: u32) {
        let vertex = self.const_u32(vertex);
        for &attr in attrs {
            let value = self.emit(Some(IrType::F32), Inst::LoadAttrVertex { attr, vertex });
            self.emit(None, Inst::StoreAttr { attr, value });
        }
    }

    fn copy_vertices(&mut self, attrs: &[AttrId], vertices: u32, viewport: Option<u32>) {
        for vertex in 0..vertices {
            self.copy_vertex(attrs, vertex);
            if let Some(viewport) = viewport {
                let value = self.const_u32(viewport);
                self.emit(
                    None,
                    Inst::StoreAttr {
                        attr: AttrId::ViewportIndex,
                        value,
                    },
                );
            }
            self.emit(None, Inst::EmitVertex);
        }
        self.emit(None, Inst::EndPrimitive);
    }
}
