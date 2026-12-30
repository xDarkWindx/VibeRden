//! Ampere `SM_86`/`SM_87` constant buffer (`LDC`, `ULDC`), global (`LDG`, `STG`, `ATOMG`, `RED`),
//! local (`LDL`, `STL`), shared (`LDS`, `STS`, `ATOMS`), and barrier (`BAR`, `MEMBAR`) lowering.
//!
//! Supports constant buffer banks `0..32` (including Ampere `NativeRootTables` banks `24..31`)
//! and `UR`-indexed dynamic constant buffer loads (`ULDC` `0xABB`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_memory,ops_misc}.cpp`.

use crate::contract::{MAX_UBOS_PER_STAGE, ShaderError};
use crate::frontend::ampere::decode::{AmpereGuard, AmpereInsn, PRED_PT, REG_RZ, UREG_URZ};
use crate::frontend::ampere::lower::{AmpereLowerCtx, CbufOrigin};
use crate::frontend::ampere::lower_ptr_array::GlobalAddress;
use crate::ir::pass::static_word_index;
use crate::ir::{
    AtomicOp, BarrierScope, CmpOp, Inst, IrType, PointerArray, PointerTable, ValueId,
    low_word_location, pack_table_entry, split_table_entry,
};

fn sign_extend_24(raw: u32) -> i32 {
    ((raw << 8).cast_signed()) >> 8
}

fn decode_atomic_op(code: u32, signed: bool, offset: u32) -> Result<AtomicOp, ShaderError> {
    match code {
        0 => Ok(AtomicOp::IAdd),
        1 => Ok(if signed {
            AtomicOp::SMin
        } else {
            AtomicOp::UMin
        }),
        2 => Ok(if signed {
            AtomicOp::SMax
        } else {
            AtomicOp::UMax
        }),
        3 => Ok(AtomicOp::Inc),
        4 => Ok(AtomicOp::Dec),
        5 => Ok(AtomicOp::And),
        6 => Ok(AtomicOp::Or),
        7 => Ok(AtomicOp::Xor),
        8 => Ok(AtomicOp::Exchange),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "Ampere unsupported atomic operation",
        }),
    }
}

impl AmpereLowerCtx<'_> {
    fn extract_subword(&mut self, word: ValueId, byte_off: ValueId, width_code: u32) -> ValueId {
        let (bits, signed, mask) = match width_code {
            0 => (8u32, false, 24u32),
            1 => (8u32, true, 24u32),
            2 => (16u32, false, 16u32),
            _ => (16u32, true, 16u32),
        };
        let c3 = self.const_u32(3);
        let shifted = self.emit(Some(IrType::U32), Inst::Shl(byte_off, c3));
        let cmask = self.const_u32(mask);
        let bit_off = self.emit(Some(IrType::U32), Inst::BitAnd(shifted, cmask));
        let cnt = self.const_u32(bits);
        self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: word,
                offset: bit_off,
                count: cnt,
                signed,
            },
        )
    }

    /// `LDC` (`0xB82`): constant buffer load into `R` registers (banks `0..32`, static or dynamic `R` index).
    pub(super) fn lower_ldc(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let offset_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let imm_off = i32::from(u16::try_from(insn.bits(38, 16)).unwrap_or(0).cast_signed());
        let bank = insn.bits(54, 5);
        let width = insn.bits(73, 3);
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDC constant buffer bank >= 32",
            });
        }
        if width > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDC unsupported width",
            });
        }
        let dyn_idx = if offset_reg == REG_RZ {
            None
        } else {
            Some(self.read_u32(offset_reg))
        };
        let index_array = self.array_index_in(offset_reg, false);
        self.lower_cbuf_load_common(
            dst,
            dyn_idx,
            index_array,
            imm_off,
            bank,
            width,
            false,
            guard,
            insn.offset,
        )
    }

    /// `ULDC` (`0xAB9` static / `0xABB` `UR`-indexed): constant buffer load into `UR` registers
    /// (banks `0..32`, including Ampere `NativeRootTables` banks `24..31`).
    pub(super) fn lower_uldc(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 6)).unwrap_or(UREG_URZ);
        let indexed = insn.op12() == 0xABB;
        let idx_reg = if indexed {
            u8::try_from(insn.bits(24, 6)).unwrap_or(UREG_URZ)
        } else {
            UREG_URZ
        };
        let imm_off = i32::from(u16::try_from(insn.bits(38, 16)).unwrap_or(0).cast_signed());
        let bank = insn.bits(54, 5);
        let width = insn.bits(73, 3);
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere ULDC constant buffer bank >= 32",
            });
        }
        if width > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere ULDC unsupported width",
            });
        }
        let dyn_idx = if indexed && idx_reg != UREG_URZ {
            Some(self.read_ur(idx_reg))
        } else {
            None
        };
        let index_array = self.array_index_in(idx_reg, true);
        self.lower_cbuf_load_common(
            dst,
            dyn_idx,
            index_array,
            imm_off,
            bank,
            width,
            true,
            guard,
            insn.offset,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared static/dynamic cbuf load helper for LDC and ULDC"
    )]
    fn lower_cbuf_load_common(
        &mut self,
        dst: u8,
        dyn_idx: Option<ValueId>,
        index_array: Option<PointerArray>,
        imm_off: i32,
        bank: u32,
        width: u32,
        uniform: bool,
        guard: Option<ValueId>,
        insn_offset: u32,
    ) -> Result<(), ShaderError> {
        let zero_reg = if uniform { UREG_URZ } else { REG_RZ };
        let word_count: u8 = match width {
            0..=4 => 1,
            5 => 2,
            _ => 4,
        };
        if dst != zero_reg
            && word_count > 1
            && (!dst.is_multiple_of(word_count) || dst.saturating_add(word_count) > zero_reg)
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn_offset,
                detail: "Ampere LDC/ULDC unaligned multi-word destination",
            });
        }

        if let Some(idx_val) = dyn_idx {
            let base_off = if imm_off == 0 {
                idx_val
            } else {
                let k = self.const_u32(imm_off.cast_unsigned());
                self.emit(Some(IrType::U32), Inst::IAdd(idx_val, k))
            };
            if width < 4 {
                let mask = self.const_u32(!3u32);
                let aligned = self.emit(Some(IrType::U32), Inst::BitAnd(base_off, mask));
                let word = self.emit(
                    Some(IrType::U32),
                    Inst::LoadCbufDynamic {
                        binding: bank,
                        byte_offset: aligned,
                    },
                );
                let extracted = self.extract_subword(word, base_off, width);
                self.write_dst(dst, extracted, uniform, guard);
            } else {
                let array = index_array.filter(|_| word_count > 1).and_then(|array| {
                    let first = array.first.checked_add_signed(imm_off)?;
                    Some(PointerArray { first, ..array })
                });
                let mut words = Vec::with_capacity(usize::from(word_count));
                for k in 0..word_count {
                    let off_k = if k == 0 {
                        base_off
                    } else {
                        let d = self.const_u32(u32::from(k).saturating_mul(4));
                        self.emit(Some(IrType::U32), Inst::IAdd(base_off, d))
                    };
                    words.push(self.emit(
                        Some(IrType::U32),
                        Inst::LoadCbufDynamic {
                            binding: bank,
                            byte_offset: off_k,
                        },
                    ));
                }
                if array.is_some() {
                    self.track_element(words.get(..2).unwrap_or_default(), base_off);
                }
                for (k, val) in (0u8..).zip(words) {
                    if dst != zero_reg {
                        let origin = array.filter(|_| k < 2).and_then(|array| {
                            let word = u32::from(k).saturating_mul(4);
                            let array = PointerArray {
                                first: array.first.checked_add(word)?,
                                ..array
                            };
                            Some(CbufOrigin::Exact {
                                bank,
                                byte_offset: array.pack()?,
                            })
                        });
                        self.write_dst_with_origin(
                            dst.saturating_add(k),
                            val,
                            uniform,
                            guard,
                            origin,
                        );
                    }
                }
            }
            return Ok(());
        }

        // Static constant buffer offset
        let base_u32 = u32::try_from(imm_off).map_err(|_| ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "Ampere negative static constant buffer offset",
        })?;
        if width < 4 {
            let aligned = base_u32 & !3u32;
            let word = self.read_cbuf_u32(bank, aligned, insn_offset)?;
            let off_val = self.const_u32(base_u32);
            let extracted = self.extract_subword(word, off_val, width);
            self.write_dst(dst, extracted, uniform, guard);
        } else {
            for k in 0..word_count {
                let off_k = base_u32.saturating_add(u32::from(k).saturating_mul(4));
                let val = self.read_cbuf_u32(bank, off_k, insn_offset)?;
                let orig = if off_k.is_multiple_of(4) {
                    Some(CbufOrigin::Exact {
                        bank,
                        byte_offset: off_k,
                    })
                } else {
                    None
                };
                if dst != zero_reg {
                    self.write_dst_with_origin(dst.saturating_add(k), val, uniform, guard, orig);
                }
            }
        }
        Ok(())
    }

    /// If `address_lo` is `(offset + LoadCbuf(bank, location))` (modulo `+ 0`), returns `offset`
    /// directly so callers avoid a redundant `ISub` and preserve index scaling for `PointerTable`.
    pub(super) fn strip_cbuf_base(
        &self,
        address_lo: ValueId,
        bank: u32,
        location: u32,
    ) -> Option<ValueId> {
        let mut cur = address_lo;
        for _ in 0..4 {
            let Inst::IAdd(a, b) = self.program.get_inst(cur)?.inst else {
                return None;
            };
            let is_base = |id| {
                matches!(
                    self.program.get_inst(id).map(|n| &n.inst),
                    Some(&Inst::LoadCbuf {
                        binding,
                        byte_offset,
                    }) if binding == bank && byte_offset == location
                )
            };
            let is_zero = |id| {
                matches!(
                    self.program.get_inst(id).map(|n| &n.inst),
                    Some(Inst::ConstU32(0))
                )
            };
            if is_base(b) {
                return Some(a);
            }
            if is_base(a) {
                return Some(b);
            }
            if is_zero(b) {
                cur = a;
            } else if is_zero(a) {
                cur = b;
            } else {
                return None;
            }
        }
        None
    }

    /// Bytes from the start of the storage buffer `origin` names to the address with low word
    /// `address_lo`.
    ///
    /// The start of a buffer of a table is its address rounded down to the alignment of the host,
    /// which is where it is bound; the backend adds the rest for the others.
    fn ssbo_byte_offset(
        &mut self,
        origin: CbufOrigin,
        address_lo: ValueId,
        insn_offset: u32,
    ) -> Result<ValueId, ShaderError> {
        let (bank, location) = origin.base();
        let exact = matches!(origin, CbufOrigin::Exact { .. });
        let (holder, Some(entry)) = split_table_entry(location) else {
            if exact {
                return Ok(self.const_u32(0));
            }
            if let Some(offset) = self.strip_cbuf_base(address_lo, bank, location) {
                return Ok(offset);
            }
            let base_lo = self.read_cbuf_u32(bank, location, insn_offset)?;
            return Ok(self.emit(Some(IrType::U32), Inst::ISub(address_lo, base_lo)));
        };
        let mask = self
            .config
            .device_caps
            .effective_ssbo_offset_align()
            .saturating_sub(1);
        if exact {
            let mask = self.const_u32(mask);
            return Ok(self.emit(Some(IrType::U32), Inst::BitAnd(address_lo, mask)));
        }
        let byte_offset = self.const_u32(entry);
        let base_lo = self.emit(
            Some(IrType::U32),
            Inst::LoadGlobalU32 {
                cbuf_binding: bank,
                cbuf_byte_offset: holder,
                byte_offset,
                access_bytes: 4,
            },
        );
        let keep = self.const_u32(!mask);
        let start = self.emit(Some(IrType::U32), Inst::BitAnd(base_lo, keep));
        Ok(self.emit(Some(IrType::U32), Inst::ISub(address_lo, start)))
    }

    /// Address whose low bits select the bytes of a sub-word access to `target`.
    fn ssbo_byte_address(
        &mut self,
        target: GlobalAddress,
        insn_offset: u32,
    ) -> Result<ValueId, ShaderError> {
        if let Some(element) = target.element {
            return Ok(element.address_lo);
        }
        let byte_offset = self.buffer_offset(target, 0);
        if split_table_entry(target.location).1.is_some()
            || PointerTable::unpack(target.location).is_some()
        {
            // Measured from an aligned start already (`ssbo_byte_offset` / `table_address`).
            return Ok(byte_offset);
        }
        let base_lo = self.read_cbuf_u32(target.bank, target.location, insn_offset)?;
        Ok(self.emit(Some(IrType::U32), Inst::IAdd(byte_offset, base_lo)))
    }

    /// Location of the pointer that word `word` of a load from `(location, byte_offset)` holds,
    /// when the load reads a fixed entry of a table a constant buffer points to.
    pub(super) fn table_entry_origin(
        &self,
        bank: u32,
        location: u32,
        byte_offset: ValueId,
        word: u32,
    ) -> Option<CbufOrigin> {
        if PointerArray::unpack(location).is_some() || split_table_entry(location).1.is_some() {
            return None;
        }
        let entry =
            static_word_index(&self.program, byte_offset)?.checked_add(word.checked_mul(4)?)?;
        Some(CbufOrigin::Exact {
            bank,
            byte_offset: pack_table_entry(location, entry)?,
        })
    }

    /// Resolves an Ampere 64-bit global address `(reg, uniform, signed_offset24)` into Model `(a)`
    /// `(cbuf_binding, cbuf_byte_offset, dynamic_byte_offset)`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Ampere global address encodes GPR + UREG + signed 24-bit displacement"
    )]
    fn resolve_global_ssbo_addr(
        &mut self,
        reg: u8,
        reg_pair: bool,
        use_uniform: bool,
        uniform_reg: u8,
        uniform_pair: bool,
        offset24: u32,
        access_bytes: u32,
        guard: Option<ValueId>,
        insn_offset: u32,
    ) -> Result<GlobalAddress, ShaderError> {
        let signed_off = sign_extend_24(offset24).cast_unsigned();
        let offset_uniform = (use_uniform && uniform_reg < UREG_URZ).then_some(uniform_reg);
        let buffer = GlobalAddress::buffer;
        let add_delta = |ctx: &mut Self, base: ValueId, delta: u32| -> ValueId {
            if delta == 0 {
                base
            } else {
                let d = ctx.const_u32(delta);
                ctx.emit(Some(IrType::U32), Inst::IAdd(base, d))
            }
        };

        // 1. General-purpose register base (e.g. `LDG.E Rd, [R2 + imm]` or `[R2 + UR0 + imm]`).
        // SM80+ `desc[URn][Ra.64]` cache-policy descriptors are stripped by `lower_ldg`/`lower_stg`
        // (`use_uniform == false`), so when `use_uniform` is still true here `uniform_reg` is a real
        // uniform address operand to add to the effective byte offset.
        if reg < REG_RZ {
            let r_orig = self.reg_origin(reg);
            let r_lo = self.read_u32(reg);
            if let Some(orig) = r_orig {
                let (bank, byte_offset) = orig.base();
                if PointerArray::unpack(byte_offset).is_some() {
                    return self.pointer_array_address(
                        orig,
                        reg,
                        offset_uniform,
                        false,
                        signed_off,
                        insn_offset,
                    );
                }
                let mut dyn_off = self.ssbo_byte_offset(orig, r_lo, insn_offset)?;
                if use_uniform && uniform_reg < UREG_URZ {
                    let u_val = self.read_ur(uniform_reg);
                    dyn_off = self.emit(Some(IrType::U32), Inst::IAdd(dyn_off, u_val));
                }
                self.known_ssbos.insert((bank, byte_offset));
                let dyn_off = add_delta(self, dyn_off, signed_off);
                return Ok(buffer(bank, byte_offset, dyn_off));
            }
            // If the low word lost provenance (e.g. mixed scalar+pointer `IADD3`), check the
            // paired high register (`reg + 1`): an exact high-word origin `c[bank][off + 4]`
            // (from `LEA.HI`/`LDC.64`/`IMAD.WIDE`, with 8-byte aligned `off`) uniquely proves the
            // 64-bit SSBO base `(bank, off)`. Guarded by `!self.probing_origins` so initial CFG
            // probes never pollute `known_ssbos` with unpropagated stride high words.
            if !self.probing_origins
                && reg_pair
                && reg.is_multiple_of(2)
                && reg < 254
                && let Some(CbufOrigin::Exact {
                    bank,
                    byte_offset: hi_off,
                }) = self.reg_origin(reg.saturating_add(1))
                && let Some(lo_off) = low_word_location(hi_off)
            {
                if PointerArray::unpack(lo_off).is_some() {
                    return self.pointer_array_address(
                        CbufOrigin::Based {
                            bank,
                            byte_offset: lo_off,
                        },
                        reg,
                        offset_uniform,
                        false,
                        signed_off,
                        insn_offset,
                    );
                }
                let based = CbufOrigin::Based {
                    bank,
                    byte_offset: lo_off,
                };
                let mut dyn_off = self.ssbo_byte_offset(based, r_lo, insn_offset)?;
                if use_uniform && uniform_reg < UREG_URZ {
                    let u_val = self.read_ur(uniform_reg);
                    dyn_off = self.emit(Some(IrType::U32), Inst::IAdd(dyn_off, u_val));
                }
                self.known_ssbos.insert((bank, lo_off));
                let dyn_off = add_delta(self, dyn_off, signed_off);
                return Ok(buffer(bank, lo_off, dyn_off));
            }
        }

        // 2. Uniform register base (e.g. `LDG.E Rd, [UR4 + R2 + imm]` where UR4:UR5 came from ULDC.64)
        if use_uniform && uniform_reg < UREG_URZ {
            let u_orig = self.ureg_origin(uniform_reg);
            if let Some(orig) = u_orig {
                let (bank, byte_offset) = orig.base();
                if PointerArray::unpack(byte_offset).is_some() {
                    return self.pointer_array_address(
                        orig,
                        reg,
                        offset_uniform,
                        true,
                        signed_off,
                        insn_offset,
                    );
                }
                let u_lo = self.read_ur(uniform_reg);
                let mut dyn_off = self.ssbo_byte_offset(orig, u_lo, insn_offset)?;
                if reg != REG_RZ {
                    let r_val = self.read_u32(reg);
                    dyn_off = self.emit(Some(IrType::U32), Inst::IAdd(dyn_off, r_val));
                }
                self.known_ssbos.insert((bank, byte_offset));
                let dyn_off = add_delta(self, dyn_off, signed_off);
                return Ok(buffer(bank, byte_offset, dyn_off));
            }
            if !self.probing_origins
                && uniform_pair
                && uniform_reg.is_multiple_of(2)
                && uniform_reg < 62
                && let Some(CbufOrigin::Exact {
                    bank,
                    byte_offset: hi_off,
                }) = self.ureg_origin(uniform_reg.saturating_add(1))
                && let Some(lo_off) = low_word_location(hi_off)
            {
                if PointerArray::unpack(lo_off).is_some() {
                    return self.pointer_array_address(
                        CbufOrigin::Based {
                            bank,
                            byte_offset: lo_off,
                        },
                        reg,
                        offset_uniform,
                        true,
                        signed_off,
                        insn_offset,
                    );
                }
                let based = CbufOrigin::Based {
                    bank,
                    byte_offset: lo_off,
                };
                let u_lo = self.read_ur(uniform_reg);
                let mut dyn_off = self.ssbo_byte_offset(based, u_lo, insn_offset)?;
                if reg != REG_RZ {
                    let r_val = self.read_u32(reg);
                    dyn_off = self.emit(Some(IrType::U32), Inst::IAdd(dyn_off, r_val));
                }
                self.known_ssbos.insert((bank, lo_off));
                let dyn_off = add_delta(self, dyn_off, signed_off);
                return Ok(buffer(bank, lo_off, dyn_off));
            }
        }

        if reg < REG_RZ {
            let r_lo = self.read_u32(reg);
            // Fallback: SSA trace on r_lo (or IAdd arm of r_lo)
            if let Ok((bank, byte_offset)) = self.resolve_cbuf_handle(r_lo, None, insn_offset) {
                let mut dyn_off = self.const_u32(0);
                if use_uniform && uniform_reg < UREG_URZ {
                    let u_val = self.read_ur(uniform_reg);
                    dyn_off = self.emit(Some(IrType::U32), Inst::IAdd(dyn_off, u_val));
                }
                self.known_ssbos.insert((bank, byte_offset));
                let dyn_off = add_delta(self, dyn_off, signed_off);
                return Ok(buffer(bank, byte_offset, dyn_off));
            }
        }

        // 3. Fallback SSA trace on uniform_reg
        if use_uniform && uniform_reg < UREG_URZ {
            let u_lo = self.read_ur(uniform_reg);
            if let Ok((bank, byte_offset)) = self.resolve_cbuf_handle(u_lo, None, insn_offset) {
                let dyn_off = if reg == REG_RZ {
                    self.const_u32(0)
                } else {
                    self.read_u32(reg)
                };
                self.known_ssbos.insert((bank, byte_offset));
                let dyn_off = add_delta(self, dyn_off, signed_off);
                return Ok(buffer(bank, byte_offset, dyn_off));
            }
        }

        // 4. Pointer loaded from a sized driver-bank table in memory (`PointerTable`).
        if reg < REG_RZ && reg_pair && reg.is_multiple_of(2) && reg < 254 {
            let lo = self.read_u32(reg);
            let hi = self.read_u32(reg.saturating_add(1));
            let extra = (use_uniform && uniform_reg < UREG_URZ).then(|| self.read_ur(uniform_reg));
            if let Some(target) =
                self.table_address((lo, hi), (signed_off, extra, access_bytes), guard)
            {
                return Ok(target);
            }
        }
        if use_uniform && uniform_pair && uniform_reg.is_multiple_of(2) && uniform_reg < 62 {
            let lo = self.read_ur(uniform_reg);
            let hi = self.read_ur(uniform_reg.saturating_add(1));
            let extra = (reg < REG_RZ).then(|| self.read_u32(reg));
            if let Some(target) =
                self.table_address((lo, hi), (signed_off, extra, access_bytes), guard)
            {
                return Ok(target);
            }
        }

        self.origin_missing = true;
        if self.probing_origins {
            let zero = self.const_u32(0);
            return Ok(buffer(0, 0, zero));
        }
        Err(ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "Ampere global memory address not resolvable to cbuf SSBO (Model a)",
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one load per access size, each with its robust form"
    )]
    pub(super) fn lower_ldg(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let uniform_form = insn.op12() == 0x981;
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let (use_uniform, uniform_reg, uniform_pair, reg_pair, pred_field, pred_neg) =
            if uniform_form {
                let raw_use_uniform = insn.bits(91, 1) != 0;
                let reg_pair = insn.bits(90, 1) != 0;
                // SM80+ `desc[URn][Ra.64]` sets bit 76 alongside bits 90..91: `URn` is an L2 cache
                // policy descriptor, not a base/offset operand (`Vibeden` `lowering/memory.h:162`).
                let descriptor_address = raw_use_uniform && reg_pair && insn.bits(76, 1) != 0;
                if descriptor_address {
                    (false, UREG_URZ, false, true, 0u8, false)
                } else {
                    (
                        raw_use_uniform,
                        u8::try_from(insn.bits(32, 6)).unwrap_or(UREG_URZ),
                        insn.bits(72, 1) != 0,
                        reg_pair,
                        u8::try_from(insn.bits(64, 3)).unwrap_or(0),
                        insn.bits(67, 1) != 0,
                    )
                }
            } else {
                (false, UREG_URZ, false, insn.bits(72, 1) != 0, 0u8, false)
            };
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDG unsupported memory type",
            });
        }
        let access_bytes = match mem_type {
            0..=1 => 1,
            2..=3 => 2,
            4 => 4,
            5 => 8,
            _ => 16,
        };
        let target = self.resolve_global_ssbo_addr(
            reg,
            reg_pair,
            use_uniform,
            uniform_reg,
            uniform_pair,
            offset24,
            access_bytes,
            guard,
            insn.offset,
        )?;

        let zero_pred = if pred_field != 0 || pred_neg {
            Some(self.read_pred(7u8.saturating_sub(pred_field), pred_neg))
        } else {
            None
        };
        let apply_zero = |ctx: &mut Self, v: ValueId| -> ValueId {
            if let Some(en) = zero_pred {
                let z = ctx.const_u32(0);
                ctx.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: en,
                        if_true: v,
                        if_false: z,
                        ty: IrType::U32,
                    },
                )
            } else {
                v
            }
        };

        let GlobalAddress {
            bank: cbuf_binding,
            location: cbuf_byte_offset,
            ..
        } = target;
        let byte_offset = self.buffer_offset(target, 0);

        match mem_type {
            0..=3 => {
                let access_bytes = if mem_type < 2 { 1u8 } else { 2u8 };
                let word = self.emit(
                    Some(IrType::U32),
                    Inst::LoadGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        access_bytes,
                    },
                );
                let eff_byte = self.ssbo_byte_address(target, insn.offset)?;
                let extracted = self.extract_subword(word, eff_byte, mem_type);
                let final_v = apply_zero(self, extracted);
                self.write_u32(dst, final_v, guard);
            }
            4 => {
                let val = self.emit(
                    Some(IrType::U32),
                    Inst::LoadGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        access_bytes: 4,
                    },
                );
                let final_v = apply_zero(self, val);
                self.write_u32(dst, final_v, guard);
            }
            5 | 6 => {
                let count: u8 = if mem_type == 5 { 2 } else { 4 };
                if dst != REG_RZ && (!dst.is_multiple_of(count) || dst.checked_add(count).is_none())
                {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere LDG unaligned multi-word destination",
                    });
                }
                let in_bounds = self.emit(
                    Some(IrType::U1),
                    Inst::SsboInBounds {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        width_bytes: u32::from(count).saturating_mul(4),
                    },
                );
                let zero = self.const_u32(0);
                let mut words = Vec::with_capacity(usize::from(count));
                for k in 0..count {
                    let off_k = if k == 0 {
                        byte_offset
                    } else {
                        self.buffer_offset(target, u32::from(k).saturating_mul(4))
                    };
                    let raw = self.emit(
                        Some(IrType::U32),
                        Inst::LoadGlobalU32 {
                            cbuf_binding,
                            cbuf_byte_offset,
                            byte_offset: off_k,
                            access_bytes: 4,
                        },
                    );
                    let bounded = self.emit(
                        Some(IrType::U32),
                        Inst::Select {
                            cond: in_bounds,
                            if_true: raw,
                            if_false: zero,
                            ty: IrType::U32,
                        },
                    );
                    let final_v = apply_zero(self, bounded);
                    words.push(final_v);
                    if dst != REG_RZ {
                        let origin = if zero_pred.is_none() {
                            self.loaded_pointer_origin(target, &words)
                        } else {
                            None
                        };
                        self.write_u32_with_origin(dst.saturating_add(k), final_v, guard, origin);
                    }
                }
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere LDG unsupported memory type",
                });
            }
        }
        Ok(())
    }

    pub(super) fn lower_stg(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let uniform_form = insn.op12() == 0x986;
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let (use_uniform, uniform_reg, uniform_pair, reg_pair) = if uniform_form {
            let raw_use_uniform = insn.bits(91, 1) != 0;
            let reg_pair = insn.bits(90, 1) != 0;
            // SM80+ `desc[URn][Ra.64]` sets bit 76 alongside bits 90..91: `URn` is an L2 cache
            // policy descriptor, not a base/offset operand (`Vibeden` `lowering/memory.h:209`).
            let descriptor_address = raw_use_uniform && reg_pair && insn.bits(76, 1) != 0;
            if descriptor_address {
                (false, UREG_URZ, false, true)
            } else {
                (
                    raw_use_uniform,
                    u8::try_from(insn.bits(64, 6)).unwrap_or(UREG_URZ),
                    insn.bits(72, 1) != 0,
                    reg_pair,
                )
            }
        } else {
            (false, UREG_URZ, false, insn.bits(72, 1) != 0)
        };
        let mem_type = insn.bits(73, 3);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere STG unsupported memory type",
            });
        }
        let access_bytes = match mem_type {
            0..=1 => 1,
            2..=3 => 2,
            4 => 4,
            5 => 8,
            _ => 16,
        };
        let target = self.resolve_global_ssbo_addr(
            reg,
            reg_pair,
            use_uniform,
            uniform_reg,
            uniform_pair,
            offset24,
            access_bytes,
            guard,
            insn.offset,
        )?;

        match mem_type {
            0..=3 => {
                // Atomic sub-word bitfield clear + set avoids data races when adjacent threads write
                // disjoint 8-bit or 16-bit lanes of the same 32-bit SSBO word (e.g. FP16 tensors).
                let (width_mask, shift_mask) = if mem_type < 2 {
                    (0xFFu32, 24u32)
                } else {
                    (0xFFFFu32, 16u32)
                };
                let src_val = self.read_u32(data);
                let eff_byte = self.ssbo_byte_address(target, insn.offset)?;
                self.emit_predicated_side_effect(guard, |c| {
                    let c3 = c.const_u32(3);
                    let sh = c.emit(Some(IrType::U32), Inst::Shl(eff_byte, c3));
                    let cmask = c.const_u32(shift_mask);
                    let bit_off = c.emit(Some(IrType::U32), Inst::BitAnd(sh, cmask));
                    let wmask = c.const_u32(width_mask);
                    let lane_mask = c.emit(Some(IrType::U32), Inst::Shl(wmask, bit_off));
                    let clear_mask = c.emit(Some(IrType::U32), Inst::BitNot(lane_mask));
                    let val_masked = c.emit(Some(IrType::U32), Inst::BitAnd(src_val, wmask));
                    let ins_bits = c.emit(Some(IrType::U32), Inst::Shl(val_masked, bit_off));
                    let byte_offset = c.buffer_offset(target, 0);
                    for (op, value) in [(AtomicOp::And, clear_mask), (AtomicOp::Or, ins_bits)] {
                        let _ = c.emit(
                            Some(IrType::U32),
                            Inst::AtomicGlobalU32 {
                                cbuf_binding: target.bank,
                                cbuf_byte_offset: target.location,
                                byte_offset,
                                op,
                                value,
                            },
                        );
                    }
                });
            }
            4..=6 => {
                let count: u8 = match mem_type {
                    4 => 1,
                    5 => 2,
                    _ => 4,
                };
                if data != REG_RZ
                    && count > 1
                    && (!data.is_multiple_of(count) || data.checked_add(count).is_none())
                {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere STG unaligned multi-word source",
                    });
                }
                let mut vals = Vec::with_capacity(usize::from(count));
                for k in 0..count {
                    let r = if data == REG_RZ {
                        REG_RZ
                    } else {
                        data.saturating_add(k)
                    };
                    vals.push(self.read_u32(r));
                }
                self.emit_predicated_side_effect(guard, |c| {
                    for (k, &value) in (0u32..).zip(&vals) {
                        let byte_offset = c.buffer_offset(target, k.saturating_mul(4));
                        c.emit(
                            None,
                            Inst::StoreGlobalU32 {
                                cbuf_binding: target.bank,
                                cbuf_byte_offset: target.location,
                                byte_offset,
                                value,
                            },
                        );
                    }
                });
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere STG unsupported memory type",
                });
            }
        }
        Ok(())
    }

    pub(super) fn lower_atomg(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let reduction = insn.op12() == 0x98E;
        let uniform_form = insn.op12() == 0x9A8;
        let dst = if reduction {
            REG_RZ
        } else {
            u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ)
        };
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let (use_uniform, uniform_reg, uniform_pair, reg_pair) = if uniform_form {
            (
                insn.bits(91, 1) != 0,
                u8::try_from(insn.bits(64, 6)).unwrap_or(UREG_URZ),
                insn.bits(72, 1) != 0,
                insn.bits(70, 1) != 0,
            )
        } else if reduction && reg == REG_RZ && insn.bits(91, 1) != 0 {
            // `RED [URn]`: the whole address is a uniform register pair.
            let base = u8::try_from(insn.bits(64, 6)).unwrap_or(UREG_URZ);
            (true, base, insn.bits(72, 1) != 0, false)
        } else {
            (false, UREG_URZ, false, insn.bits(72, 1) != 0)
        };
        let mem_type = insn.bits(73, 3);
        let atom_code = if reduction {
            insn.bits(87, 3)
        } else {
            insn.bits(87, 4)
        };
        let op = if mem_type == 3 && atom_code == 0 {
            AtomicOp::F32Add
        } else if mem_type <= 1 {
            decode_atomic_op(atom_code, mem_type == 1, insn.offset)?
        } else {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere ATOMG/RED unsupported type",
            });
        };
        let target = self.resolve_global_ssbo_addr(
            reg,
            reg_pair,
            use_uniform,
            uniform_reg,
            uniform_pair,
            offset24,
            4,
            guard,
            insn.offset,
        )?;
        let val = self.read_u32(data);
        let atomic = |c: &mut Self| {
            let byte_offset = c.buffer_offset(target, 0);
            c.emit(
                Some(IrType::U32),
                Inst::AtomicGlobalU32 {
                    cbuf_binding: target.bank,
                    cbuf_byte_offset: target.location,
                    byte_offset,
                    op,
                    value: val,
                },
            )
        };
        if guard.is_some() {
            let res_local = if dst == REG_RZ {
                None
            } else {
                let loc = self.program.new_local(IrType::U32);
                let old_dst = self.read_u32(dst);
                self.emit(
                    None,
                    Inst::StoreLocal {
                        local: loc,
                        value: old_dst,
                    },
                );
                Some(loc)
            };
            self.emit_predicated_side_effect(guard, |c| {
                let old = atomic(c);
                if let Some(loc) = res_local {
                    c.emit(
                        None,
                        Inst::StoreLocal {
                            local: loc,
                            value: old,
                        },
                    );
                }
            });
            if let Some(loc) = res_local {
                let loaded = self.emit(Some(IrType::U32), Inst::LoadLocal(loc));
                self.write_u32(dst, loaded, None);
            }
        } else {
            let old = atomic(self);
            if dst != REG_RZ {
                self.write_u32(dst, old, None);
            }
        }
        Ok(())
    }

    fn compute_shared_offset(&mut self, reg: u8, stride: u32, offset24: u32) -> ValueId {
        if reg == REG_RZ {
            return self.const_u32(offset24);
        }
        let mut base = self.read_u32(reg);
        if stride != 0 {
            let s = self.const_u32(stride.saturating_add(1));
            base = self.emit(Some(IrType::U32), Inst::Shl(base, s));
        }
        let rel = sign_extend_24(offset24);
        if rel == 0 {
            base
        } else {
            let d = self.const_u32(rel.cast_unsigned());
            self.emit(Some(IrType::U32), Inst::IAdd(base, d))
        }
    }

    pub(super) fn lower_ldl(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDL unsupported width",
            });
        }
        let byte_off = self.compute_shared_offset(reg, 0, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        if mem_type < 4 {
            let word = self.emit(
                Some(IrType::U32),
                Inst::LoadLocalMemU32 {
                    word_index: word_idx,
                },
            );
            let extracted = self.extract_subword(word, byte_off, mem_type);
            self.write_u32(dst, extracted, guard);
        } else {
            let count: u8 = match mem_type {
                4 => 1,
                5 => 2,
                _ => 4,
            };
            for k in 0..count {
                let idx_k = if k == 0 {
                    word_idx
                } else {
                    let d = self.const_u32(u32::from(k));
                    self.emit(Some(IrType::U32), Inst::IAdd(word_idx, d))
                };
                let v = self.emit(
                    Some(IrType::U32),
                    Inst::LoadLocalMemU32 { word_index: idx_k },
                );
                if dst != REG_RZ && dst.saturating_add(k) < REG_RZ {
                    self.write_u32(dst.saturating_add(k), v, guard);
                }
            }
        }
        Ok(())
    }

    pub(super) fn lower_stl(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere STL unsupported width",
            });
        }
        let byte_off = self.compute_shared_offset(reg, 0, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        if mem_type < 4 {
            let (bits, mask) = if mem_type < 2 {
                (8u32, 24u32)
            } else {
                (16u32, 16u32)
            };
            let val = self.read_u32(data);
            self.emit_predicated_side_effect(guard, |c| {
                let old = c.emit(
                    Some(IrType::U32),
                    Inst::LoadLocalMemU32 {
                        word_index: word_idx,
                    },
                );
                let c3 = c.const_u32(3);
                let sh = c.emit(Some(IrType::U32), Inst::Shl(byte_off, c3));
                let cmask = c.const_u32(mask);
                let bit_off = c.emit(Some(IrType::U32), Inst::BitAnd(sh, cmask));
                let cnt = c.const_u32(bits);
                let merged = c.emit(
                    Some(IrType::U32),
                    Inst::BitFieldInsert {
                        base: old,
                        insert: val,
                        offset: bit_off,
                        count: cnt,
                    },
                );
                c.emit(
                    None,
                    Inst::StoreLocalMemU32 {
                        word_index: word_idx,
                        value: merged,
                    },
                );
            });
        } else {
            let count: u8 = match mem_type {
                4 => 1,
                5 => 2,
                _ => 4,
            };
            let mut vals = Vec::with_capacity(usize::from(count));
            for k in 0..count {
                let r = if data == REG_RZ {
                    REG_RZ
                } else {
                    data.saturating_add(k)
                };
                vals.push(self.read_u32(r));
            }
            self.emit_predicated_side_effect(guard, |c| {
                for (k, &v) in vals.iter().enumerate() {
                    let idx_k = if k == 0 {
                        word_idx
                    } else {
                        let d = c.const_u32(u32::try_from(k).unwrap_or(0));
                        c.emit(Some(IrType::U32), Inst::IAdd(word_idx, d))
                    };
                    c.emit(
                        None,
                        Inst::StoreLocalMemU32 {
                            word_index: idx_k,
                            value: v,
                        },
                    );
                }
            });
        }
        Ok(())
    }

    pub(super) fn lower_lds(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        let stride = insn.bits(78, 2);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDS unsupported width",
            });
        }
        let byte_off = self.compute_shared_offset(reg, stride, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        if mem_type < 4 {
            let word = self.emit(
                Some(IrType::U32),
                Inst::LoadSharedU32 {
                    word_index: word_idx,
                },
            );
            let extracted = self.extract_subword(word, byte_off, mem_type);
            self.write_u32(dst, extracted, guard);
        } else {
            let count: u8 = match mem_type {
                4 => 1,
                5 => 2,
                _ => 4,
            };
            for k in 0..count {
                let idx_k = if k == 0 {
                    word_idx
                } else {
                    let d = self.const_u32(u32::from(k));
                    self.emit(Some(IrType::U32), Inst::IAdd(word_idx, d))
                };
                let v = self.emit(Some(IrType::U32), Inst::LoadSharedU32 { word_index: idx_k });
                if dst != REG_RZ && dst.saturating_add(k) < REG_RZ {
                    self.write_u32(dst.saturating_add(k), v, guard);
                }
            }
        }
        Ok(())
    }

    pub(super) fn lower_sts(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        let stride = insn.bits(78, 2);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere STS unsupported width",
            });
        }
        let byte_off = self.compute_shared_offset(reg, stride, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        if mem_type < 4 {
            // Atomic sub-word bitfield clear + set prevents workgroup races on shared 32-bit words.
            let (width_mask, shift_mask) = if mem_type < 2 {
                (0xFFu32, 24u32)
            } else {
                (0xFFFFu32, 16u32)
            };
            let val = self.read_u32(data);
            self.emit_predicated_side_effect(guard, |c| {
                let c3 = c.const_u32(3);
                let sh = c.emit(Some(IrType::U32), Inst::Shl(byte_off, c3));
                let cmask = c.const_u32(shift_mask);
                let bit_off = c.emit(Some(IrType::U32), Inst::BitAnd(sh, cmask));
                let wmask = c.const_u32(width_mask);
                let lane_mask = c.emit(Some(IrType::U32), Inst::Shl(wmask, bit_off));
                let clear_mask = c.emit(Some(IrType::U32), Inst::BitNot(lane_mask));
                let val_masked = c.emit(Some(IrType::U32), Inst::BitAnd(val, wmask));
                let ins_bits = c.emit(Some(IrType::U32), Inst::Shl(val_masked, bit_off));
                let _ = c.emit(
                    Some(IrType::U32),
                    Inst::AtomicSharedU32 {
                        word_index: word_idx,
                        op: AtomicOp::And,
                        value: clear_mask,
                    },
                );
                let _ = c.emit(
                    Some(IrType::U32),
                    Inst::AtomicSharedU32 {
                        word_index: word_idx,
                        op: AtomicOp::Or,
                        value: ins_bits,
                    },
                );
            });
        } else {
            let count: u8 = match mem_type {
                4 => 1,
                5 => 2,
                _ => 4,
            };
            let mut vals = Vec::with_capacity(usize::from(count));
            for k in 0..count {
                let r = if data == REG_RZ {
                    REG_RZ
                } else {
                    data.saturating_add(k)
                };
                vals.push(self.read_u32(r));
            }
            self.emit_predicated_side_effect(guard, |c| {
                for (k, &v) in vals.iter().enumerate() {
                    let idx_k = if k == 0 {
                        word_idx
                    } else {
                        let d = c.const_u32(u32::try_from(k).unwrap_or(0));
                        c.emit(Some(IrType::U32), Inst::IAdd(word_idx, d))
                    };
                    c.emit(
                        None,
                        Inst::StoreSharedU32 {
                            word_index: idx_k,
                            value: v,
                        },
                    );
                }
            });
        }
        Ok(())
    }

    pub(super) fn lower_atoms(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        let stride = insn.bits(78, 2);
        let atom_code = insn.bits(87, 4);
        if mem_type > 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere ATOMS unsupported type",
            });
        }
        let op = decode_atomic_op(atom_code, mem_type == 1, insn.offset)?;
        let byte_off = self.compute_shared_offset(reg, stride, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        let val = self.read_u32(data);
        if guard.is_some() {
            let res_local = if dst == REG_RZ {
                None
            } else {
                let loc = self.program.new_local(IrType::U32);
                let old_dst = self.read_u32(dst);
                self.emit(
                    None,
                    Inst::StoreLocal {
                        local: loc,
                        value: old_dst,
                    },
                );
                Some(loc)
            };
            self.emit_predicated_side_effect(guard, |c| {
                let old = c.emit(
                    Some(IrType::U32),
                    Inst::AtomicSharedU32 {
                        word_index: word_idx,
                        op,
                        value: val,
                    },
                );
                if let Some(loc) = res_local {
                    c.emit(
                        None,
                        Inst::StoreLocal {
                            local: loc,
                            value: old,
                        },
                    );
                }
            });
            if let Some(loc) = res_local {
                let loaded = self.emit(Some(IrType::U32), Inst::LoadLocal(loc));
                self.write_u32(dst, loaded, None);
            }
        } else {
            let old = self.emit(
                Some(IrType::U32),
                Inst::AtomicSharedU32 {
                    word_index: word_idx,
                    op,
                    value: val,
                },
            );
            if dst != REG_RZ {
                self.write_u32(dst, old, None);
            }
        }
        Ok(())
    }

    pub(super) fn lower_atoms_popc(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let stride = insn.bits(78, 2);
        let byte_off = self.compute_shared_offset(reg, stride, 0);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        let one = self.const_u32(1);
        self.emit_predicated_side_effect(guard, |c| {
            let _ = c.emit(
                Some(IrType::U32),
                Inst::AtomicSharedU32 {
                    word_index: word_idx,
                    op: AtomicOp::IAdd,
                    value: one,
                },
            );
        });
        let _ = CmpOp::Eq;
    }

    /// The barrier waits for every thread of the group, so a shader that ends on the console gives
    /// them all the same predicate.
    pub(super) fn lower_bar(&mut self, guard: Option<ValueId>) {
        self.emit_predicated_side_effect(guard, |c| {
            c.emit(None, Inst::ControlBarrier);
        });
    }

    pub(super) fn lower_membar(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let scope = if insn.bits(76, 3) == 0 {
            BarrierScope::Workgroup
        } else {
            BarrierScope::Device
        };
        self.emit_predicated_side_effect(guard, |c| {
            c.emit(None, Inst::MemoryBarrier(scope));
        });
    }

    /// Transposes an 8x8 b16 register matrix across the 32-lane warp (`MOVM.16.MT88` & `LDSM.*.T`).
    ///
    /// Matches `Vibeden/src/shader_recompiler/frontend/ampere/ops_half.cpp` `TransposeB16`:
    /// lane `l` (`r = l / 4`, `q = l % 4`) gathers elements `(2q, r)` and `(2q + 1, r)`.
    fn transpose_b16(&mut self, value: ValueId) -> ValueId {
        let lane = self.guest_lane_id();
        let part_base = self.warp_partition_base();
        let c3 = self.const_u32(3);
        let c4 = self.const_u32(4);
        let c2 = self.const_u32(2);
        let c16 = self.const_u32(16);
        let mask16 = self.const_u32(0xFFFF);

        let lane_mod4 = self.emit(Some(IrType::U32), Inst::BitAnd(lane, c3));
        let lane_hi = self.emit(Some(IrType::U32), Inst::Shl(lane_mod4, c3));
        let lane_div8 = self.emit(Some(IrType::U32), Inst::ShrU(lane, c3));
        let low_lane = self.emit(Some(IrType::U32), Inst::IAdd(lane_hi, lane_div8));
        let high_lane = self.emit(Some(IrType::U32), Inst::IAdd(low_lane, c4));

        let lane_bit2 = self.emit(Some(IrType::U32), Inst::BitAnd(lane, c4));
        let shift = self.emit(Some(IrType::U32), Inst::Shl(lane_bit2, c2));

        let shuf0 = self.shuffle_idx_in_warp(value, low_lane, part_base);
        let first_shifted = self.emit(Some(IrType::U32), Inst::ShrU(shuf0, shift));
        let first = self.emit(Some(IrType::U32), Inst::BitAnd(first_shifted, mask16));

        let shuf1 = self.shuffle_idx_in_warp(value, high_lane, part_base);
        let second_shifted = self.emit(Some(IrType::U32), Inst::ShrU(shuf1, shift));
        let second = self.emit(Some(IrType::U32), Inst::BitAnd(second_shifted, mask16));
        let second_hi = self.emit(Some(IrType::U32), Inst::Shl(second, c16));
        self.emit(Some(IrType::U32), Inst::BitOr(first, second_hi))
    }

    /// `MOVM.16.MT88` (`0x23A`): warp-wide 8x8 b16 register matrix transpose.
    pub(super) fn lower_movm(
        &mut self,
        insn: &AmpereInsn,
        raw_guard: AmpereGuard,
    ) -> Result<(), ShaderError> {
        if !raw_guard.is_always_true() {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere predicated MOVM not supported",
            });
        }
        if insn.bits(78, 2) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere MOVM unsupported layout mode",
            });
        }
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let src = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let val = self.read_u32(src);
        let transposed = self.transpose_b16(val);
        self.write_u32(dst, transposed, None);
        Ok(())
    }

    /// `LDSM` (`0x83B`): warp-wide shared-memory matrix load (`LDSM.16.M88.1/.2/.4`, optional `.T`).
    ///
    /// Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/ops_half.cpp:273`.
    pub(super) fn lower_ldsm(
        &mut self,
        insn: &AmpereInsn,
        raw_guard: AmpereGuard,
    ) -> Result<(), ShaderError> {
        if !raw_guard.is_always_true() {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere predicated LDSM not supported",
            });
        }
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let addr_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let uniform_reg = u8::try_from(insn.bits(32, 6)).unwrap_or(UREG_URZ);
        let offset24 = sign_extend_24(insn.bits(40, 24)).cast_unsigned();
        let count_select = insn.bits(72, 2);
        let layout_select = insn.bits(78, 2);
        let uniform_addr = insn.bits(91, 1) != 0;

        let matrices: u8 = match count_select {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere LDSM unsupported matrix count",
                });
            }
        };
        if layout_select > 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDSM unsupported matrix layout",
            });
        }
        if dst != REG_RZ
            && (!dst.is_multiple_of(matrices)
                || usize::from(dst).saturating_add(usize::from(matrices)) > usize::from(REG_RZ))
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDSM unaligned destination register range",
            });
        }

        let mut address = self.read_u32(addr_reg);
        if uniform_addr && uniform_reg < UREG_URZ {
            let u_val = self.read_ur(uniform_reg);
            address = self.emit(Some(IrType::U32), Inst::IAdd(address, u_val));
        }

        let lane = self.guest_lane_id();
        let part_base = self.warp_partition_base();
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let row = self.emit(Some(IrType::U32), Inst::ShrU(lane, c2));
        let col_idx = self.emit(Some(IrType::U32), Inst::BitAnd(lane, c3));
        let col_bytes = self.emit(Some(IrType::U32), Inst::Shl(col_idx, c2));

        let mut loaded = Vec::with_capacity(usize::from(matrices));
        for matrix in 0..matrices {
            let src_lane = if matrix == 0 {
                row
            } else {
                let d = self.const_u32(u32::from(matrix).saturating_mul(8));
                self.emit(Some(IrType::U32), Inst::IAdd(row, d))
            };
            let row_addr = self.shuffle_idx_in_warp(address, src_lane, part_base);
            let with_col = self.emit(Some(IrType::U32), Inst::IAdd(row_addr, col_bytes));
            let byte_addr = if offset24 == 0 {
                with_col
            } else {
                let off_v = self.const_u32(offset24);
                self.emit(Some(IrType::U32), Inst::IAdd(with_col, off_v))
            };
            let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_addr, c2));
            let mut val = self.emit(
                Some(IrType::U32),
                Inst::LoadSharedU32 {
                    word_index: word_idx,
                },
            );
            if layout_select == 1 {
                val = self.transpose_b16(val);
            }
            loaded.push(val);
        }

        if dst != REG_RZ {
            for (matrix, val) in loaded.into_iter().enumerate() {
                let target = dst.saturating_add(u8::try_from(matrix).unwrap_or(0));
                self.write_u32(target, val, None);
            }
        }
        Ok(())
    }

    /// `LDGSTS` (`0xFAE`): synchronous global-to-shared memory copy (32/64/128-bit, descriptor & promoted forms).
    ///
    /// Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_memory.cpp:484,lowering/memory.h:331}`.
    pub(super) fn lower_ldgsts(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let shared_reg = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let global_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        if global_reg >= REG_RZ.saturating_sub(1) || !global_reg.is_multiple_of(2) {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDGSTS global address must be an aligned register pair",
            });
        }
        if insn.bits(44, 4) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDGSTS unsupported offset flags",
            });
        }
        let width_code = insn.bits(73, 3);
        let words: u32 = match width_code {
            4 => 1,
            5 => 2,
            6 => 4,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere LDGSTS unsupported copy width",
                });
            }
        };

        let global_imm12 = insn.bits(32, 12);
        let global_offset = ((global_imm12 << 20).cast_signed()) >> 20;
        let shared_offset = i32::from(u16::try_from(insn.bits(48, 16)).unwrap_or(0).cast_signed())
            .saturating_mul(16);

        // Promoted form sets bit 72 + bit 66 and stores enable negate at bit 90;
        // descriptor form clears bit 72 and stores enable negate at bit 70.
        let promoted_copy = insn.bits(72, 1) != 0 && insn.bits(66, 1) != 0;
        let enable_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let enable_neg = if promoted_copy {
            insn.bits(90, 1) != 0
        } else {
            insn.bits(70, 1) != 0
        };
        let always_disabled = enable_idx == PRED_PT && enable_neg;
        let always_enabled = enable_idx == PRED_PT && !enable_neg;

        let shared_base = self.read_u32(shared_reg);
        let enabled_val = if always_enabled || always_disabled {
            None
        } else {
            Some(self.read_pred(enable_idx, enable_neg))
        };

        let resolved_global = if always_disabled {
            None
        } else {
            let off24 = global_offset.cast_unsigned() & 0x00FF_FFFF;
            Some(self.resolve_global_ssbo_addr(
                global_reg,
                true,
                false,
                UREG_URZ,
                false,
                off24,
                u32::from(words).saturating_mul(4),
                guard,
                insn.offset,
            )?)
        };

        self.emit_predicated_side_effect(guard, |c| {
            let zero = c.const_u32(0);
            let c2 = c.const_u32(2);
            for k in 0..words {
                let delta = k.saturating_mul(4);
                let val = if let Some(target) = resolved_global {
                    let byte_offset = c.buffer_offset(target, delta);
                    let loaded = c.emit(
                        Some(IrType::U32),
                        Inst::LoadGlobalU32 {
                            cbuf_binding: target.bank,
                            cbuf_byte_offset: target.location,
                            byte_offset,
                            access_bytes: 4,
                        },
                    );
                    if let Some(en) = enabled_val {
                        c.emit(
                            Some(IrType::U32),
                            Inst::Select {
                                cond: en,
                                if_true: loaded,
                                if_false: zero,
                                ty: IrType::U32,
                            },
                        )
                    } else {
                        loaded
                    }
                } else {
                    zero
                };

                let s_delta = shared_offset
                    .wrapping_add(delta.cast_signed())
                    .cast_unsigned();
                let s_byte = if s_delta == 0 {
                    shared_base
                } else {
                    let d = c.const_u32(s_delta);
                    c.emit(Some(IrType::U32), Inst::IAdd(shared_base, d))
                };
                let word_idx = c.emit(Some(IrType::U32), Inst::ShrU(s_byte, c2));
                c.emit(
                    None,
                    Inst::StoreSharedU32 {
                        word_index: word_idx,
                        value: val,
                    },
                );
            }
            c.emit(None, Inst::MemoryBarrier(BarrierScope::Workgroup));
        });
        Ok(())
    }

    /// `HMMA` (`0x23C`): warp-wide Tensor Core matrix multiply-accumulate (`16x8x8` & `16x8x16`,
    /// FP16 inputs A/B with FP16 or FP32 accumulator/destination), lowered to pure Vulkan 1.3
    /// subgroup shuffles + FP32/FP16 arithmetic (no cooperative-matrix extension required).
    ///
    /// Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_half.cpp:315,ampere_isa_table.h:54}`.
    pub(super) fn lower_hmma(
        &mut self,
        insn: &AmpereInsn,
        raw_guard: AmpereGuard,
    ) -> Result<(), ShaderError> {
        if !raw_guard.is_always_true() {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere predicated HMMA not supported",
            });
        }
        if insn.bits(82, 2) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere HMMA non-FP16 input type (BF16/TF32) not supported",
            });
        }
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg_a = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let reg_b = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let reg_c = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
        let deep = insn.bits(75, 1) != 0;
        let dst_f32 = insn.bits(76, 1) != 0;
        let src_c_f32 = insn.bits(78, 1) != 0;

        let depth: usize = if deep { 16 } else { 8 };
        let a_count: u8 = if deep { 4 } else { 2 };
        let b_count: u8 = if deep { 2 } else { 1 };
        let dst_count: u8 = if dst_f32 { 4 } else { 2 };
        let c_count: u8 = if src_c_f32 { 4 } else { 2 };

        if (dst != REG_RZ
            && (!dst.is_multiple_of(2)
                || usize::from(dst).saturating_add(usize::from(dst_count)) > usize::from(REG_RZ)))
            || (!reg_a.is_multiple_of(a_count)
                || usize::from(reg_a).saturating_add(usize::from(a_count)) > usize::from(REG_RZ))
            || (!reg_b.is_multiple_of(b_count)
                || usize::from(reg_b).saturating_add(usize::from(b_count)) > usize::from(REG_RZ))
            || (reg_c != REG_RZ
                && (!reg_c.is_multiple_of(2)
                    || usize::from(reg_c).saturating_add(usize::from(c_count))
                        > usize::from(REG_RZ)))
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere HMMA unaligned or out-of-range register operands",
            });
        }

        // Snapshot all source registers before writing destination (D frequently aliases C).
        let zero_u = self.const_u32(0);
        let mut c_vals = [zero_u; 4];
        if reg_c != REG_RZ {
            for (i, slot) in c_vals.iter_mut().take(usize::from(c_count)).enumerate() {
                let r = reg_c.saturating_add(u8::try_from(i).unwrap_or(0));
                *slot = self.read_u32(r);
            }
        }
        let mut a_vals = [zero_u; 4];
        for (i, slot) in a_vals.iter_mut().take(usize::from(a_count)).enumerate() {
            let r = reg_a.saturating_add(u8::try_from(i).unwrap_or(0));
            *slot = self.read_u32(r);
        }
        let mut b_vals = [zero_u; 2];
        for (i, slot) in b_vals.iter_mut().take(usize::from(b_count)).enumerate() {
            let r = reg_b.saturating_add(u8::try_from(i).unwrap_or(0));
            *slot = self.read_u32(r);
        }

        let res = self.emit(
            Some(IrType::Vec4F32),
            Inst::TensorMulAdd168 {
                a: a_vals,
                b: b_vals,
                c: c_vals,
                depth: u8::try_from(depth).unwrap_or(8),
                src_c_f32,
                dst_f32,
            },
        );

        if dst != REG_RZ {
            for i in 0..dst_count {
                let lane_f = self.emit(
                    Some(IrType::F32),
                    Inst::Vec4ExtractF32 {
                        vec: res,
                        component: i,
                    },
                );
                let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(lane_f));
                self.write_u32(dst.saturating_add(i), bits, None);
            }
        }
        Ok(())
    }
}
