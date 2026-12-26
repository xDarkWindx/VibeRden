// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#define CONCATENATE_TOKENS(x, y) CONCATENATE_TOKENS_IMPL(x, y)
#define CONCATENATE_TOKENS_IMPL(x, y) x##y

#define AxxEmitX64 CONCATENATE_TOKENS(Axx, EmitX64)
#define AxxEmitContext CONCATENATE_TOKENS(Axx, EmitContext)
#define AxxJitState CONCATENATE_TOKENS(Axx, JitState)
#define AxxUserConfig Axx::UserConfig

namespace {
using Vector = std::array<u64, 2>;
}

std::optional<AxxEmitX64::DoNotFastmemMarker> AxxEmitX64::ShouldFastmem(AxxEmitContext& ctx, IR::Inst* inst) const {
    if (!conf.fastmem_pointer || !exception_handler.SupportsFastmem()) {
        return std::nullopt;
    }

    const auto marker = std::make_tuple(ctx.Location(), inst->GetName());
    if (const auto cached = ctx.GetCachedFastmemDecision(inst)) {
        return *cached ? std::optional<DoNotFastmemMarker>{marker} : std::nullopt;
    }

    bool allow = do_not_fastmem.count(marker) == 0;
    // Fritchii (FRITCHII_JIT_SHARED_FASTMEM_MARKS): an access that faulted on another core.
    if (allow && shared_fastmem_marks) {
        bool marked = false;
        {
            std::shared_lock lock{shared_fastmem_marks->mutex};
            marked = shared_fastmem_marks->marks.count(marker) > 0;
        }
        if (marked) {
            NoteSharedFastmemMarkUsed(*shared_fastmem_marks, unsigned(conf.processor_id));
            allow = false;
        }
    }
    ctx.CacheFastmemDecision(inst, allow);
    return allow ? std::optional<DoNotFastmemMarker>{marker} : std::nullopt;
}

void AxxEmitX64::AddFastmemPatch(CodePtr location, CodePtr resume_location, void (*callback)(), const DoNotFastmemMarker& marker, bool recompile) {
    const u64 base = std::bit_cast<u64>(code.getCode());
    const auto offset = [base](u64 address) {
        ASSERT(address >= base && address - base <= UINT32_MAX);
        return u32(address - base);
    };
    FastmemPatchInfo info{
        .rip = offset(std::bit_cast<u64>(location)),
        .resume_rip = offset(std::bit_cast<u64>(resume_location)),
        .callback = offset(std::bit_cast<u64>(callback)),
        .inst_name = 0,
        .recompile = 0,
        .location = std::get<0>(marker),
    };
    info.inst_name = std::get<1>(marker);
    info.recompile = recompile ? 1 : 0;
    // Code is emitted in address order; only a block's deferred fallbacks can come after a later
    // access of the same block.
    auto it = fastmem_patch_info.end();
    if (!fastmem_patch_info.empty() && fastmem_patch_info.back().rip >= info.rip) {
        it = std::lower_bound(fastmem_patch_info.begin(), fastmem_patch_info.end(), info.rip,
                              [](const FastmemPatchInfo& entry, u32 value) { return entry.rip < value; });
        if (it != fastmem_patch_info.end() && it->rip == info.rip) {
            return;
        }
    }
    fastmem_patch_info.insert(it, info);
}

FakeCall AxxEmitX64::FastmemCallback(u64 rip_, u64 fault_addr) {
    // Fritchii (FRITCHII_JIT_SHARED): the patch table, the markers and the block map are the
    // process's, written by whichever core compiles; the compile lock covers them. No thread holds
    // it while running generated code, so the faulting core can always take it.
    std::unique_lock<std::mutex> shared_lock;
    if (shared_code) {
        shared_lock = std::unique_lock<std::mutex>{shared_code->compile_mutex};
    }
    const u64 base = std::bit_cast<u64>(code.getCode());
    const auto iter = rip_ >= base && rip_ - base <= UINT32_MAX
                        ? std::lower_bound(fastmem_patch_info.begin(), fastmem_patch_info.end(), u32(rip_ - base),
                                           [](const FastmemPatchInfo& entry, u32 value) { return entry.rip < value; })
                        : fastmem_patch_info.end();
    if (iter != fastmem_patch_info.end() && iter->rip == u32(rip_ - base)) {
        FakeCall result{
            .call_rip = base + iter->callback,
            .ret_rip = base + iter->resume_rip,
        };
        if (iter->recompile) {
            const bool should_recompile = !conf.should_recompile_on_fastmem_fault || conf.should_recompile_on_fastmem_fault(fault_addr);
            if (should_recompile) {
                const DoNotFastmemMarker marker{iter->location, static_cast<unsigned>(iter->inst_name)};
                do_not_fastmem.insert(marker);
                if (shared_fastmem_marks) {
                    // Fritchii (FRITCHII_JIT_SHARED_FASTMEM_MARKS): the other cores compile this
                    // access without fastmem from now on (their blocks already compiled still fault
                    // once each, as before).
                    std::unique_lock lock{shared_fastmem_marks->mutex};
                    if (shared_fastmem_marks->marks.insert(marker).second) {
                        shared_fastmem_marks->faults.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                bool drop = true;
                if (shared_code) {
                    // FRITCHII_JIT_SHARED: another core may still run a copy dropped before (its own
                    // dispatch table drops it at its next entry); only the block now in the map, the
                    // one holding this access, goes, not the one compiled again without fastmem.
                    const auto current = block_descriptors.find(iter->location);
                    const u64 entry = current != block_descriptors.end() ? std::bit_cast<u64>(current->second.entrypoint) : 0;
                    drop = entry != 0 && rip_ >= entry && rip_ - entry < current->second.size;
                }
                if (drop) {
                    InvalidateBasicBlocks(RemovedTogether(std::get<0>(marker)));
                }
            }
        }
        return result;
    }
    fmt::print("dynarmic: Segfault happened within JITted code at rip = {:016x}\n"
        "Segfault wasn't at a fastmem patch location!\n", rip_);
    UNREACHABLE(); //("iter != fastmem_patch_info.end()");
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryRead(AxxEmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    const s32 disp = ctx.GetFoldedMemDisp(inst);
    const int direct_pin_idx = (bitsize != 128 && !ordered) ? ctx.GetDirectPinLoadRegIdx(inst) : -1;

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.HostCall(code, nullptr, {}, args[1]);
            if (disp != 0) {
                code.lea(code.ABI_PARAM2, ptr[code.ABI_PARAM2 + disp]);
            }
            if (ordered) code.mfence();
            code.CallFunction(memory_read_128);
            ctx.reg_alloc.DefineValue(code, inst, xmm1);
        } else if (direct_pin_idx >= 0) {
            ctx.reg_alloc.HostCall(code, nullptr, {}, args[1]);
            if (disp != 0) {
                code.lea(code.ABI_PARAM2, ptr[code.ABI_PARAM2 + disp]);
            }
            code.mov(code.ABI_PARAM3.cvt32(), bitsize / CHAR_BIT);
            if (ordered) code.mfence();
            Devirtualize<callback>(conf.callbacks).EmitCall(code);
            code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
            code.mov(Xbyak::Reg64{direct_pin_idx}, code.ABI_RETURN);
            if (inst->HasUses()) {
                ctx.reg_alloc.DefinePinnedValue(inst, Xbyak::Reg64{direct_pin_idx});
            }
        } else {
            ctx.reg_alloc.HostCall(code, inst, {}, args[1]);
            if (disp != 0) {
                code.lea(code.ABI_PARAM2, ptr[code.ABI_PARAM2 + disp]);
            }
            code.mov(code.ABI_PARAM3.cvt32(), bitsize / CHAR_BIT);
            if (ordered) code.mfence();
            if constexpr (std::is_same_v<AxxUserConfig, A64::UserConfig>) {
                if (ordered) {
                    Devirtualize<&Axx::UserCallbacks::MemoryReadOrdered>(conf.callbacks).EmitCall(code);
                } else {
                    Devirtualize<callback>(conf.callbacks).EmitCall(code);
                }
            } else {
                Devirtualize<callback>(conf.callbacks).EmitCall(code);
            }
            code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
        }
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
    }

#ifdef AXX_HAS_XMM_FASTMEM
    if constexpr (bitsize == 32 || bitsize == 64) {
        if (!ordered && fastmem_marker && args[2].GetImmediateAccType() == IR::AccType::VEC &&
            !JitOptOff(JitOpt::XmmFastmem)) {
            const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
            const Xbyak::Xmm value = ctx.reg_alloc.ScratchXmm(code);
            const auto wrapped_fn = read_xmm_fallbacks[std::make_tuple(bitsize, vaddr.getIdx(), value.getIdx())];
            const int tmp_idx = (vaddr.getIdx() == 0) ? 1 : 0;
            const auto fault_wrapped_fn = disp != 0
                                              ? read_xmm_fallbacks[std::make_tuple(bitsize, tmp_idx, value.getIdx())]
                                              : wrapped_fn;
            SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();

            bool require_abort_handling = false;
            const auto base_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);
            const auto src_ptr = disp != 0 ? (base_ptr + disp) : base_ptr;

            const void* location = code.getCurr();
            if constexpr (bitsize == 32) {
                if (code.HasHostFeature(HostFeature::AVX)) {
                    code.vmovd(value, dword[src_ptr]);
                } else {
                    code.movd(value, dword[src_ptr]);
                }
            } else {
                if (code.HasHostFeature(HostFeature::AVX)) {
                    code.vmovq(value, qword[src_ptr]);
                } else {
                    code.movq(value, qword[src_ptr]);
                }
            }

            ctx.deferred_emits.emplace_back([=, this, &ctx] {
                if (disp != 0) {
                    const auto fault_cb = code.getCurr<void (*)()>();
                    const Xbyak::Reg64 tmp{tmp_idx};
                    code.push(tmp);
                    code.lea(tmp, ptr[vaddr + disp]);
                    code.call(fault_wrapped_fn);
                    code.pop(tmp);
                    code.ret();
                    code.L(*abort);
                    code.call(fault_cb);
                    AddFastmemPatch(location, code.getCurr(), fault_cb, *fastmem_marker, conf.recompile_on_fastmem_failure);
                } else {
                    code.L(*abort);
                    code.call(wrapped_fn);
                    AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_fastmem_failure);
                }

                EmitCheckMemoryAbort(ctx, inst, end);
                code.jmp(*end, code.T_NEAR);
            });
            code.L(*end);

            ctx.reg_alloc.DefineValue(code, inst, value);
            if constexpr (bitsize == 32) {
                ctx.MarkXmmUpper32Zero(inst);
            } else {
                ctx.MarkXmmUpper64Zero(inst);
            }
            return;
        }
    }
#endif

    if (direct_pin_idx >= 0) {
        ctx.reg_alloc.PreparePinnedWrite(code, Xbyak::Reg64{direct_pin_idx});
    }
    const Xbyak::Reg64 base_vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
    Xbyak::Reg64 vaddr = base_vaddr;
    if (!fastmem_marker && disp != 0) {
        vaddr = ctx.reg_alloc.ScratchGpr(code);
        code.lea(vaddr, ptr[base_vaddr + disp]);
    }
    const int value_idx = direct_pin_idx >= 0
                              ? direct_pin_idx
                              : (bitsize == 128 ? ctx.reg_alloc.ScratchXmm(code).getIdx()
                                                : ctx.reg_alloc.ScratchGpr(code).getIdx());

    const auto wrapped_fn = read_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];
    int tmp_idx = 0;
    while (tmp_idx == vaddr.getIdx() || (bitsize != 128 && tmp_idx == value_idx)) {
        ++tmp_idx;
    }
    const auto fault_wrapped_fn = disp != 0
                                      ? read_fallbacks[std::make_tuple(ordered, bitsize, tmp_idx, value_idx)]
                                      : wrapped_fn;

    SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling = false;
        const auto base_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);
        const auto src_ptr = disp != 0 ? (base_ptr + disp) : base_ptr;

        if constexpr (std::is_same_v<AxxUserConfig, A64::UserConfig> && bitsize > 8) {
            if (ordered) {
                code.test(vaddr, static_cast<u32>((bitsize / CHAR_BIT) - 1));
                code.jnz(*abort, code.T_NEAR);
            }
        }

        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            if (disp != 0) {
                const auto fault_cb = code.getCurr<void (*)()>();
                const Xbyak::Reg64 tmp{tmp_idx};
                code.push(tmp);
                code.lea(tmp, ptr[vaddr + disp]);
                code.call(fault_wrapped_fn);
                code.pop(tmp);
                code.ret();
                code.L(*abort);
                code.call(fault_cb);
                AddFastmemPatch(location, code.getCurr(), fault_cb, *fastmem_marker, conf.recompile_on_fastmem_failure);
            } else {
                code.L(*abort);
                code.call(wrapped_fn);
                AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_fastmem_failure);
            }

            EmitCheckMemoryAbort(ctx, inst, end);
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto src_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        if constexpr (std::is_same_v<AxxUserConfig, A64::UserConfig> && bitsize > 8) {
            if (ordered) {
                code.test(vaddr, static_cast<u32>((bitsize / CHAR_BIT) - 1));
                code.jnz(*abort, code.T_NEAR);
            }
        }
        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);
        const DoNotFastmemMarker page_table_marker = std::make_tuple(ctx.Location(), inst->GetName());

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);
            if (exception_handler.SupportsFastmem()) {
                AddFastmemPatch(location, code.getCurr(), wrapped_fn, page_table_marker, false);
            }
            EmitCheckMemoryAbort(ctx, inst, end);
            code.jmp(*end, code.T_NEAR);
        });
    }
    code.L(*end);

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(code, inst, Xbyak::Xmm{value_idx});
    } else if (direct_pin_idx >= 0) {
        if (inst->HasUses()) {
            ctx.reg_alloc.DefinePinnedValue(inst, Xbyak::Reg64{direct_pin_idx});
        }
    } else {
        ctx.reg_alloc.DefineValue(code, inst, Xbyak::Reg64{value_idx});
    }
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryWrite(AxxEmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    const s32 disp = ctx.GetFoldedMemDisp(inst);

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.Use(code, args[1], ABI_PARAM2);
            ctx.reg_alloc.Use(code, args[2], HostLoc::XMM1);
            ctx.reg_alloc.EndOfAllocScope();
            ctx.reg_alloc.HostCall(code, nullptr);
            if (disp != 0) {
                code.lea(code.ABI_PARAM2, ptr[code.ABI_PARAM2 + disp]);
            }
            code.CallFunction(memory_write_128);
        } else {
            // { this, vaddr, value, size }
            ctx.reg_alloc.HostCall(code, nullptr, {}, args[1], args[2]);
            if (disp != 0) {
                code.lea(code.ABI_PARAM2, ptr[code.ABI_PARAM2 + disp]);
            }
            code.mov(code.ABI_PARAM4.cvt32(), bitsize / CHAR_BIT);
            if constexpr (std::is_same_v<AxxUserConfig, A64::UserConfig>) {
                if (ordered) {
                    Devirtualize<&Axx::UserCallbacks::MemoryWriteOrdered>(conf.callbacks).EmitCall(code);
                } else {
                    Devirtualize<callback>(conf.callbacks).EmitCall(code);
                }
            } else {
                Devirtualize<callback>(conf.callbacks).EmitCall(code);
            }
        }
        if (ordered) code.mfence();
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
    }

#ifdef AXX_HAS_XMM_FASTMEM
    if constexpr (bitsize == 32 || bitsize == 64) {
        if (!ordered && fastmem_marker && !args[2].IsImmediate() && !JitOptOff(JitOpt::XmmFastmem) &&
            (args[3].GetImmediateAccType() == IR::AccType::VEC || args[2].IsInXmm(ctx.reg_alloc))) {
            const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
            const Xbyak::Xmm value = ctx.reg_alloc.UseXmm(code, args[2]);
            const auto wrapped_fn = write_xmm_fallbacks[std::make_tuple(bitsize, vaddr.getIdx(), value.getIdx())];
            const int tmp_idx = (vaddr.getIdx() == 0) ? 1 : 0;
            const auto fault_wrapped_fn = disp != 0
                                              ? write_xmm_fallbacks[std::make_tuple(bitsize, tmp_idx, value.getIdx())]
                                              : wrapped_fn;
            SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();

            bool require_abort_handling = false;
            const auto base_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);
            const auto dest_ptr = disp != 0 ? (base_ptr + disp) : base_ptr;

            const void* location = code.getCurr();
            if constexpr (bitsize == 32) {
                if (code.HasHostFeature(HostFeature::AVX)) {
                    code.vmovd(dword[dest_ptr], value);
                } else {
                    code.movd(dword[dest_ptr], value);
                }
            } else {
                if (code.HasHostFeature(HostFeature::AVX)) {
                    code.vmovq(qword[dest_ptr], value);
                } else {
                    code.movq(qword[dest_ptr], value);
                }
            }

            ctx.deferred_emits.emplace_back([=, this, &ctx] {
                if (disp != 0) {
                    const auto fault_cb = code.getCurr<void (*)()>();
                    const Xbyak::Reg64 tmp{tmp_idx};
                    code.push(tmp);
                    code.lea(tmp, ptr[vaddr + disp]);
                    code.call(fault_wrapped_fn);
                    code.pop(tmp);
                    code.ret();
                    code.L(*abort);
                    code.call(fault_cb);
                    AddFastmemPatch(location, code.getCurr(), fault_cb, *fastmem_marker, conf.recompile_on_fastmem_failure);
                } else {
                    code.L(*abort);
                    code.call(wrapped_fn);
                    AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_fastmem_failure);
                }

                EmitCheckMemoryAbort(ctx, inst, end);
                code.jmp(*end, code.T_NEAR);
            });
            code.L(*end);
            return;
        }
    }
#endif

    const Xbyak::Reg64 base_vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
    Xbyak::Reg64 vaddr = base_vaddr;
    if (!fastmem_marker && disp != 0) {
        vaddr = ctx.reg_alloc.ScratchGpr(code);
        code.lea(vaddr, ptr[base_vaddr + disp]);
    }
    const int value_idx = bitsize == 128
                            ? ctx.reg_alloc.UseXmm(code, args[2]).getIdx()
                            : (ordered ? ctx.reg_alloc.UseScratchGpr(code, args[2]).getIdx() : ctx.reg_alloc.UseGpr(code, args[2]).getIdx());

    const auto wrapped_fn = write_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];
    int tmp_idx = 0;
    while (tmp_idx == vaddr.getIdx() || (bitsize != 128 && tmp_idx == value_idx)) {
        ++tmp_idx;
    }
    const auto fault_wrapped_fn = disp != 0
                                      ? write_fallbacks[std::make_tuple(ordered, bitsize, tmp_idx, value_idx)]
                                      : wrapped_fn;

    SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling = false;
        const auto base_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);
        const auto dest_ptr = disp != 0 ? (base_ptr + disp) : base_ptr;

        if constexpr (std::is_same_v<AxxUserConfig, A64::UserConfig> && bitsize > 8) {
            if (ordered) {
                code.test(vaddr, static_cast<u32>((bitsize / CHAR_BIT) - 1));
                code.jnz(*abort, code.T_NEAR);
            }
        }

        const auto location = EmitWriteMemoryMov<bitsize>(code, dest_ptr, value_idx, ordered);

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            if (disp != 0) {
                const auto fault_cb = code.getCurr<void (*)()>();
                const Xbyak::Reg64 tmp{tmp_idx};
                code.push(tmp);
                code.lea(tmp, ptr[vaddr + disp]);
                code.call(fault_wrapped_fn);
                code.pop(tmp);
                code.ret();
                code.L(*abort);
                code.call(fault_cb);
                AddFastmemPatch(location, code.getCurr(), fault_cb, *fastmem_marker, conf.recompile_on_fastmem_failure);
            } else {
                code.L(*abort);
                code.call(wrapped_fn);
                AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_fastmem_failure);
            }

            EmitCheckMemoryAbort(ctx, inst, end);
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto dest_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        if constexpr (std::is_same_v<AxxUserConfig, A64::UserConfig> && bitsize > 8) {
            if (ordered) {
                code.test(vaddr, static_cast<u32>((bitsize / CHAR_BIT) - 1));
                code.jnz(*abort, code.T_NEAR);
            }
        }
        const auto location = EmitWriteMemoryMov<bitsize>(code, dest_ptr, value_idx, ordered);
        const DoNotFastmemMarker page_table_marker = std::make_tuple(ctx.Location(), inst->GetName());

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);
            if (exception_handler.SupportsFastmem()) {
                AddFastmemPatch(location, code.getCurr(), wrapped_fn, page_table_marker, false);
            }
            EmitCheckMemoryAbort(ctx, inst, end);
            code.jmp(*end, code.T_NEAR);
        });
    }
    code.L(*end);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());

    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;

        ctx.reg_alloc.HostCall(code, inst, {}, args[1]);

        code.mov(code.byte[code.ABI_JIT_PTR + offsetof(AxxJitState, exclusive_state)], u8(1));
        code.MovCoreRef(code.ABI_PARAM1, CoreRef::Conf, reinterpret_cast<u64>(&conf));
        if (ordered) {
            code.mfence();
        }
        code.CallLambda([](AxxUserConfig& conf, Axx::VAddr vaddr) -> T {
            if constexpr (bitsize == 8) {
                return conf.callbacks->MemoryReadExclusive8(vaddr);
            } else if constexpr (bitsize == 16) {
                return conf.callbacks->MemoryReadExclusive16(vaddr);
            } else if constexpr (bitsize == 32) {
                return conf.callbacks->MemoryReadExclusive32(vaddr);
            } else {
                return conf.callbacks->MemoryReadExclusive64(vaddr);
            }
        });
        code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
    } else {
        const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm(code);
        ctx.reg_alloc.Use(code, args[1], ABI_PARAM2);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(code, nullptr);

        code.mov(code.byte[code.ABI_JIT_PTR + offsetof(AxxJitState, exclusive_state)], u8(1));
        code.MovCoreRef(code.ABI_PARAM1, CoreRef::Conf, reinterpret_cast<u64>(&conf));
        ctx.reg_alloc.AllocStackSpace(code, 16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        if (ordered) {
            code.mfence();
        }
        code.CallLambda([](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& ret) {
            ret = conf.callbacks->MemoryReadExclusive128(vaddr);
        });
        code.movups(result, xword[rsp + ABI_SHADOW_SPACE]);
        ctx.reg_alloc.ReleaseStackSpace(code, 16 + ABI_SHADOW_SPACE);

        ctx.reg_alloc.DefineValue(code, inst, result);
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.Use(code, args[1], ABI_PARAM2);
        ctx.reg_alloc.Use(code, args[2], HostLoc::XMM1);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(code, inst);
    } else {
        ctx.reg_alloc.HostCall(code, inst, {}, args[1], args[2]);
    }

    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr(code);
    Xbyak::Label end;
    code.mov(code.ABI_RETURN, u32(1));
    code.movzx(tmp.cvt32(), code.byte[code.ABI_JIT_PTR + offsetof(AxxJitState, exclusive_state)]);
    code.test(tmp.cvt8(), tmp.cvt8());
    // Fritchii (FRITCHII_JIT_PIN): the call's pin stores and reloads may outgrow a short jump.
    code.je(end, code.Pins().regs.empty() ? code.T_AUTO : code.T_NEAR);
    code.xor_(tmp.cvt32(), tmp.cvt32());
    code.xchg(tmp.cvt8(), code.byte[code.ABI_JIT_PTR + offsetof(AxxJitState, exclusive_state)]);
    code.MovCoreRef(code.ABI_PARAM1, CoreRef::Conf, u64(&conf));
    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;
        code.CallLambda([](AxxUserConfig& conf, Axx::VAddr vaddr, T value) -> u32 {
            if constexpr (bitsize == 8) {
                return conf.callbacks->MemoryWriteExclusiveDirect8(vaddr, value) ? 0 : 1;
            } else if constexpr (bitsize == 16) {
                return conf.callbacks->MemoryWriteExclusiveDirect16(vaddr, value) ? 0 : 1;
            } else if constexpr (bitsize == 32) {
                return conf.callbacks->MemoryWriteExclusiveDirect32(vaddr, value) ? 0 : 1;
            } else {
                return conf.callbacks->MemoryWriteExclusiveDirect64(vaddr, value) ? 0 : 1;
            }
        });
        if (ordered) {
            code.mfence();
        }
    } else {
        ctx.reg_alloc.AllocStackSpace(code, 16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        code.movaps(xword[code.ABI_PARAM3], xmm1);
        code.CallLambda([](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& value) -> u32 {
            return conf.callbacks->MemoryWriteExclusiveDirect128(vaddr, value) ? 0 : 1;
        });
        if (ordered) {
            code.mfence();
        }
        ctx.reg_alloc.ReleaseStackSpace(code, 16 + ABI_SHADOW_SPACE);
    }
    code.L(end);

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!exception_handler.SupportsFastmem()) {
        EmitExclusiveReadMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    if constexpr (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
    }

    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
    const int value_idx = bitsize == 128 ? ctx.reg_alloc.ScratchXmm(code).getIdx() : ctx.reg_alloc.ScratchGpr(code).getIdx();
    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr(code);
    const Xbyak::Reg64 tmp2 = ctx.reg_alloc.ScratchGpr(code);

    const auto wrapped_fn = read_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];

    EmitExclusiveLock(code, conf, vaddr, tmp, tmp2.cvt32());

    code.mov(code.byte[code.ABI_JIT_PTR + offsetof(AxxJitState, exclusive_state)], u8(1));
    code.MovCoreRef(tmp, CoreRef::MonitorAddress, std::bit_cast<u64>(GetExclusiveMonitorAddressPointer(conf.global_monitor, conf.processor_id)));
    code.mov(qword[tmp], vaddr);

    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    if (fastmem_marker) {
        SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();
        bool require_abort_handling = false;

        const auto src_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);

        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);

        AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);

        code.L(*end);

        if (require_abort_handling) {
            ctx.deferred_emits.emplace_back([=, this] {
                code.L(*abort);
                code.call(wrapped_fn);
                code.jmp(*end, code.T_NEAR);
            });
        }
    } else {
        code.call(wrapped_fn);
    }

    code.MovCoreRef(tmp, CoreRef::MonitorValue, std::bit_cast<u64>(GetExclusiveMonitorValuePointer(conf.global_monitor, conf.processor_id)));
    EmitWriteMemoryMov<bitsize>(code, tmp, value_idx, false);

    EmitExclusiveUnlock(code, conf, vaddr, tmp, tmp2.cvt32());

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(code, inst, Xbyak::Xmm{value_idx});
    } else {
        ctx.reg_alloc.DefineValue(code, inst, Xbyak::Reg64{value_idx});
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!exception_handler.SupportsFastmem()) {
        EmitExclusiveWriteMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    const auto value = [&] {
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RBX);
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RCX);
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
            return ctx.reg_alloc.UseXmm(code, args[2]);
        } else {
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
            return ctx.reg_alloc.UseGpr(code, args[2]);
        }
    }();
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
    const Xbyak::Reg32 status = ctx.reg_alloc.ScratchGpr(code).cvt32();
    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr(code);
    const Xbyak::Reg64 tmp2 = ctx.reg_alloc.ScratchGpr(code);

    const auto wrapped_fn = exclusive_write_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value.getIdx())];

    EmitExclusiveLock(code, conf, vaddr, tmp, tmp2.cvt32());

    SharedLabel end = ctx.GenSharedLabel();

    code.mov(status, u32(1));
    code.movzx(tmp.cvt32(), code.byte[code.ABI_JIT_PTR + offsetof(AxxJitState, exclusive_state)]);
    code.test(tmp.cvt8(), tmp.cvt8());
    code.je(*end, code.T_NEAR);
    code.MovCoreRef(tmp, CoreRef::MonitorAddress, std::bit_cast<u64>(GetExclusiveMonitorAddressPointer(conf.global_monitor, conf.processor_id)));
    code.cmp(qword[tmp], vaddr);
    code.jne(*end, code.T_NEAR);

    EmitExclusiveTestAndClear(code, conf, vaddr, tmp, rax);

    code.mov(code.byte[code.ABI_JIT_PTR + offsetof(AxxJitState, exclusive_state)], u8(0));
    code.MovCoreRef(tmp, CoreRef::MonitorValue, std::bit_cast<u64>(GetExclusiveMonitorValuePointer(conf.global_monitor, conf.processor_id)));

    if constexpr (bitsize == 128) {
        code.mov(rax, qword[tmp + 0]);
        code.mov(rdx, qword[tmp + 8]);
        if (code.HasHostFeature(HostFeature::SSE41)) {
            code.movq(rbx, value);
            code.pextrq(rcx, value, 1);
        } else {
            code.movaps(xmm0, value);
            code.movq(rbx, xmm0);
            code.punpckhqdq(xmm0, xmm0);
            code.movq(rcx, xmm0);
        }
    } else {
        EmitReadMemoryMov<bitsize>(code, rax.getIdx(), tmp, false);
    }

    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    if (fastmem_marker) {
        SharedLabel abort = ctx.GenSharedLabel();
        bool require_abort_handling = false;

        const auto dest_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling, tmp);

        const auto location = code.getCurr();

        switch (bitsize) {
        case 8:
            code.lock();
            code.cmpxchg(code.byte[dest_ptr], value.cvt8());
            break;
        case 16:
            code.lock();
            code.cmpxchg(word[dest_ptr], value.cvt16());
            break;
        case 32:
            code.lock();
            code.cmpxchg(dword[dest_ptr], value.cvt32());
            break;
        case 64:
            code.lock();
            code.cmpxchg(qword[dest_ptr], value.cvt64());
            break;
        case 128:
            code.lock();
            code.cmpxchg16b(ptr[dest_ptr]);
            break;
        default:
            UNREACHABLE();
        }

        code.setnz(status.cvt8());
        ctx.deferred_emits.emplace_back([=, this] {
            code.L(*abort);
            code.call(wrapped_fn);

            AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);

            code.xor_(status.cvt32(), status.cvt32()); //dep-break
            code.test(code.al, code.al);
            code.setz(status.cvt8());
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        code.call(wrapped_fn);
        code.xor_(status.cvt32(), status.cvt32()); //dep-break
        code.test(code.al, code.al);
        code.setz(status.cvt8());
    }

    code.L(*end);
    EmitExclusiveUnlock(code, conf, vaddr, tmp, eax);
    ctx.reg_alloc.DefineValue(code, inst, status);
    EmitCheckMemoryAbort(ctx, inst);
}

#undef AxxEmitX64
#undef AxxEmitContext
#undef AxxJitState
#undef AxxUserConfig
