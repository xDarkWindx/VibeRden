// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"
#include <boost/container/stable_vector.hpp>
#include <boost/container/small_vector.hpp>

#include "dynarmic/common/jit_opt_off.h"
#include "dynarmic/backend/x64/xbyak.h"
#include "dynarmic/mcl/bit.hpp"
#include "dynarmic/backend/exception_handler.h"
#include "dynarmic/backend/x64/reg_alloc.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/ir/location_descriptor.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::IR {
class Block;
class Inst;
}  // namespace Dynarmic::IR

namespace Dynarmic {
enum class OptimizationFlag : u32;
}  // namespace Dynarmic

namespace Dynarmic::Backend::X64 {

class A64EmitX64;
class BlockOfCode;
struct SharedCode;

using A64FullVectorWidth = std::integral_constant<size_t, 128>;

// Array alias that always sizes itself according to the given type T
// relative to the size of a vector register. e.g. T = u32 would result
// in a std::array<u32, 4>.
template<typename T>
using VectorArray = std::array<T, A64FullVectorWidth::value / mcl::bitsizeof<T>>;

template<typename T>
using HalfVectorArray = std::array<T, A64FullVectorWidth::value / mcl::bitsizeof<T> / 2>;

/// Fritchii (FRITCHII_JIT_SHARED_FASTMEM_MARKS, boot): the fastmem accesses that faulted (the
/// do_not_fastmem markers), one set for every JIT on the same fastmem arena (one process), so an
/// access that faulted on one core is compiled without fastmem by the others instead of faulting
/// and recompiling there too (port of the idea of zortos293/Lichii #1861, arm64 there). A marker
/// only sends that access to the page table path, so sharing changes no results. The lock is held
/// only around a lookup while a block is emitted and around an insert in the fault handler; no
/// thread faults while it holds it.
struct SharedFastmemMarks {
    std::shared_mutex mutex;
    ::Common::unordered_set<std::tuple<IR::LocationDescriptor, unsigned>> marks;
    std::atomic<std::uint64_t> used_from_other{0};  ///< compiles that took another core's marker
    std::atomic<std::uint64_t> faults{0};           ///< markers added (first fault per access)
};
/// The set for this fastmem arena (null when the switch is off or there is no fastmem).
std::shared_ptr<SharedFastmemMarks> SharedFastmemMarksFor(const void* fastmem_arena);
/// Counts a compile that used another core's marker; logs at powers of two.
void NoteSharedFastmemMarkUsed(SharedFastmemMarks& shared, unsigned core);

using SharedLabel = Xbyak::Label*;
struct EmitContext {
    EmitContext(RegAlloc& reg_alloc, IR::Block& block, boost::container::stable_vector<Xbyak::Label>& shared_labels);
    virtual ~EmitContext();
    virtual FP::FPCR FPCR(bool fpcr_controlled = true) const = 0;
    virtual bool HasOptimization(OptimizationFlag flag) const = 0;

    [[nodiscard]] inline Xbyak::Label* GenSharedLabel() noexcept {
        return &shared_labels.emplace_back();
    }

    std::vector<std::function<void()>> deferred_emits;
    RegAlloc& reg_alloc;
    IR::Block& block;
    boost::container::stable_vector<Xbyak::Label>& shared_labels;

    // Fritchii: FRITCHII_JIT_FLAG_BRANCH (A64 blocks only; A64EmitX64::Emit sets track_host_flags
    // and keeps the rest current, see there). What the host flags hold at the current point of
    // the emitted code, so a block's conditional terminal can branch on them directly.
    bool track_host_flags = false;
    /// The NZCV value (a GetNZCVFromOp or FPCompare32/64) whose snapshot is still in host flags.
    IR::Inst* host_flags_nzcv = nullptr;
    /// The guest NZCV is host_flags_nzcv (an A64SetNZCV of it ran since the flags got it).
    bool guest_nzcv_in_host_flags = false;
    /// True when host flags hold raw x86 ucomis/comis (ZF, PF, CF) rather than lahf+seto NZCV.
    bool host_flags_are_ucomis = false;
    /// Host flag encoding for the CheckBit terminal.
    enum class CheckBitHostFlag : u8 {
        None = 0,
        NonZeroIsTrue = 1,  ///< ZF == 0 means check_bit is true (test byte, byte or test reg, 1<<b)
        ZeroIsTrue = 2,     ///< ZF == 1 means check_bit is true (fused IsZero: test reg, reg)
        CarryIsTrue = 3,    ///< CF == 1 means check_bit is true (fused TestBit >= 32: bt reg, b)
    };
    CheckBitHostFlag check_bit_host_flag = CheckBitHostFlag::None;
    /// Set by an emitter whose code left the host flags as recorded above.
    bool host_flags_set_here = false;

    /// Per-block snapshot of ShouldFastmem decisions so pre-passes and emission always agree
    /// even when another core publishes a shared fastmem mark concurrently.
    boost::container::small_vector<std::pair<const IR::Inst*, bool>, 16> fastmem_decisions;
    [[nodiscard]] std::optional<bool> GetCachedFastmemDecision(const IR::Inst* inst) const noexcept {
        for (const auto& [k, v] : fastmem_decisions) {
            if (k == inst) {
                return v;
            }
        }
        return std::nullopt;
    }
    void CacheFastmemDecision(const IR::Inst* inst, bool allow) {
        fastmem_decisions.emplace_back(inst, allow);
    }

    /// Folded signed 32-bit displacements for fastmem memory instructions (base + disp32).
    boost::container::small_vector<std::pair<const IR::Inst*, s32>, 8> folded_mem_disp;
    [[nodiscard]] s32 GetFoldedMemDisp(const IR::Inst* inst) const noexcept {
        for (const auto& [k, v] : folded_mem_disp) {
            if (k == inst) {
                return v;
            }
        }
        return 0;
    }

    /// Folded shift amounts (1, 2, or 3) for Add64(base, LSL(idx, shift), 0) -> lea [base + idx*(1<<shift)].
    boost::container::small_vector<std::pair<const IR::Inst*, u8>, 8> folded_lea_scale;
    [[nodiscard]] u8 GetFoldedLeaScale(const IR::Inst* inst) const noexcept {
        for (const auto& [k, v] : folded_lea_scale) {
            if (k == inst) {
                return v;
            }
        }
        return 0;
    }

    /// VectorGetElement32/64 (index > 0) instructions whose consumers are all XMM-friendly.
    boost::container::small_vector<const IR::Inst*, 8> prefer_xmm_get_elem;
    [[nodiscard]] bool PreferXmmGetElem(const IR::Inst* inst) const noexcept {
        for (const auto* k : prefer_xmm_get_elem) {
            if (k == inst) {
                return true;
            }
        }
        return false;
    }

    /// FPCompare32/64 instructions whose NZCV output is consumed solely via host ucomis flags
    /// and overwritten before block exit (skipping 9-insn NZCV bitmask packing and cpsr_nzcv store).
    boost::container::small_vector<const IR::Inst*, 4> flags_only_fp_compare;
    boost::container::small_vector<const IR::Inst*, 4> skip_set_nzcv;
    [[nodiscard]] bool IsFlagsOnlyFPCompare(const IR::Inst* inst) const noexcept {
        for (const auto* k : flags_only_fp_compare) {
            if (k == inst) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] bool ShouldSkipSetNZCV(const IR::Inst* inst) const noexcept {
        for (const auto* k : skip_set_nzcv) {
            if (k == inst) {
                return true;
            }
        }
        return false;
    }

    /// Instructions whose XMM value is guaranteed to have bits 32..127 (or 64..127) cleared to zero.
    boost::container::small_vector<const IR::Inst*, 16> xmm_upper32_zero;
    boost::container::small_vector<const IR::Inst*, 16> xmm_upper64_zero;
    void MarkXmmUpper32Zero(const IR::Inst* inst) noexcept {
        xmm_upper32_zero.push_back(inst);
    }
    void MarkXmmUpper64Zero(const IR::Inst* inst) noexcept {
        xmm_upper64_zero.push_back(inst);
    }
    [[nodiscard]] bool IsXmmUpper32Zero(const IR::Inst* inst) const noexcept {
        if (JitOptOff(JitOpt::UpperZero)) {
            return false;
        }
        for (const auto* k : xmm_upper32_zero) {
            if (k == inst) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] bool IsXmmUpper64Zero(const IR::Inst* inst) const noexcept {
        if (JitOptOff(JitOpt::UpperZero)) {
            return false;
        }
        if (IsXmmUpper32Zero(inst)) {
            return true;
        }
        for (const auto* k : xmm_upper64_zero) {
            if (k == inst) {
                return true;
            }
        }
        return false;
    }

    /// A64GetQ instructions whose consumers only ever read lane 0 as 32-bit or 64-bit scalar.
    boost::container::small_vector<const IR::Inst*, 8> scalar32_getq;
    boost::container::small_vector<const IR::Inst*, 8> scalar64_getq;
    [[nodiscard]] bool IsScalar32GetQ(const IR::Inst* inst) const noexcept {
        for (const auto* k : scalar32_getq) {
            if (k == inst) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] bool IsScalar64GetQ(const IR::Inst* inst) const noexcept {
        for (const auto* k : scalar64_getq) {
            if (k == inst) {
                return true;
            }
        }
        return false;
    }

    /// Direct-to-pin fastmem loads: maps A64ReadMemory{8,16,32,64} -> pinned host Reg64, and marks
    /// the immediately following A64SetX/A64SetW as skipped (its value is already in the pin).
    boost::container::small_vector<std::pair<const IR::Inst*, int>, 8> direct_pin_loads;
    boost::container::small_vector<const IR::Inst*, 8> skip_direct_pin_sets;
    [[nodiscard]] int GetDirectPinLoadRegIdx(const IR::Inst* inst) const noexcept {
        for (const auto& [k, v] : direct_pin_loads) {
            if (k == inst) {
                return v;
            }
        }
        return -1;
    }
    [[nodiscard]] bool ShouldSkipDirectPinSet(const IR::Inst* inst) const noexcept {
        for (const auto* k : skip_direct_pin_sets) {
            if (k == inst) {
                return true;
            }
        }
        return false;
    }

    void HostFlagsHoldNZCV(IR::Inst* nzcv) noexcept {
        host_flags_nzcv = nzcv;
        guest_nzcv_in_host_flags = false;
        host_flags_are_ucomis = false;
        check_bit_host_flag = CheckBitHostFlag::None;
        host_flags_set_here = true;
    }
    void HostFlagsHoldFPCompare(IR::Inst* nzcv) noexcept {
        host_flags_nzcv = nzcv;
        guest_nzcv_in_host_flags = false;
        host_flags_are_ucomis = true;
        check_bit_host_flag = CheckBitHostFlag::None;
        host_flags_set_here = true;
    }
    void HostFlagsHoldCheckBit(CheckBitHostFlag kind = CheckBitHostFlag::NonZeroIsTrue) noexcept {
        host_flags_nzcv = nullptr;
        guest_nzcv_in_host_flags = false;
        host_flags_are_ucomis = false;
        check_bit_host_flag = kind;
        host_flags_set_here = true;
    }
    void HostFlagsUnknown() noexcept {
        host_flags_nzcv = nullptr;
        guest_nzcv_in_host_flags = false;
        host_flags_are_ucomis = false;
        check_bit_host_flag = CheckBitHostFlag::None;
    }
};

class EmitX64 {
public:
    struct BlockDescriptor {
        CodePtr entrypoint;  // Entrypoint of emitted code
        u32 size;            // Length in bytes of emitted code
        bool is_linked;      // Whether links go to it. If not, its next run comes through the dispatcher
    };
    static_assert(sizeof(BlockDescriptor) == 16);

    explicit EmitX64(BlockOfCode& code);
    virtual ~EmitX64();

    /// Looks up an emitted host block in the cache.
    std::optional<BlockDescriptor> GetBasicBlock(IR::LocationDescriptor descriptor) const;

    /// Empties the entire cache.
    virtual void ClearCache();

    /// Invalidates a selection of basic blocks.
    void InvalidateBasicBlocks(const ::Common::unordered_set<IR::LocationDescriptor>& locations);

//protected:
    // Microinstruction emitters
#define OPCODE(name, type, ...) void Emit##name(EmitContext& ctx, IR::Inst* inst);
#define A32OPC(...)
#define A64OPC(...)
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    void EmitInvalid(EmitContext& ctx, IR::Inst* inst);

    // Helpers
    virtual std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const = 0;
    void EmitAddCycles(size_t cycles);
    /// EDEN_JIT_VERIFY_UPPERZERO: checks that the bits of `value` above `low_bits` (32 or 64) are zero
    /// and reports a miss (site: 1 SetS, 2 SetD, 3 ZeroExtendWordToLong alias, 4 ZeroExtendLongToQuad
    /// alias; producer: the trusted value). Emits nothing when the switch is off. Keeps flags and xmm0.
    void EmitVerifyUpperZero(EmitContext& ctx, Xbyak::Xmm value, unsigned low_bits, u16 site, const IR::Inst* producer);
    Xbyak::Label EmitCond(IR::Cond cond);
    /// Branch on packed NZCV flags already held in eax (skips [r15 + cpsr_nzcv] reload).
    Xbyak::Label EmitCondFromEax(IR::Cond cond);
    /// Fritchii (FRITCHII_JIT_FLAG_BRANCH): EmitCond's jump without its reload, for when the host
    /// SF, ZF, CF and OF are the ones whose lahf + seto snapshot is the guest NZCV.
    Xbyak::Label EmitCondFromHostFlags(IR::Cond cond);
    /// Branch directly on x86 ucomis/comis (ZF, PF, CF) host flags produced by FPCompare32/64.
    Xbyak::Label EmitCondFromUcomisFlags(IR::Cond cond);
    /// The jump to `pass` for `cond`, the flags in EmitCond's reloaded form.
    void EmitCondJump(IR::Cond cond, Xbyak::Label& pass);
    BlockDescriptor RegisterBlock(const IR::LocationDescriptor& location_descriptor, CodePtr entrypoint, size_t size);
    /// Where a link to the block goes, null to go through the dispatcher.
    CodePtr LinkTarget(const IR::LocationDescriptor& target) const;
    /// The dispatcher found `block` for the guest: from now on it is linked.
    void Runs(const IR::LocationDescriptor& descriptor, BlockDescriptor& block);
    void PushRSBHelper(Xbyak::Reg64 loc_desc_reg, Xbyak::Reg64 index_reg, IR::LocationDescriptor target);

#ifndef NDEBUG
    void EmitVerboseDebuggingOutput(RegAlloc& reg_alloc);
#endif
    virtual bool EmitLeafTerminal(IR::Term::LeafTerminal const& terminal, IR::LocationDescriptor initial_location, bool is_single_step) noexcept = 0;
    virtual bool EmitTerminal(IR::Term::Terminal const& terminal, IR::LocationDescriptor initial_location, bool is_single_step) noexcept = 0;

    // Patching
    enum class PatchKind : u32 { Jg, Jz, Jmp, MovRcx };
    /// Places in emitted code that jump to a block (or load its entrypoint), patched when it is
    /// compiled or invalidated: each the place's offset in the code space times four plus its
    /// PatchKind, 0 when unused. Most blocks are linked from one or two places.
    struct PatchInformation {
        std::array<u32, 2> first{};
        std::unique_ptr<std::vector<u32>> rest;
    };
    /// Records that the code about to be emitted at the current position is a patch of `kind`.
    void AddPatchLocation(const IR::LocationDescriptor& target_desc, PatchKind kind);
    void Patch(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr);
    virtual void Unpatch(const IR::LocationDescriptor& target_desc);
    virtual void EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) = 0;
    virtual void EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) = 0;
    virtual void EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) = 0;
    virtual void EmitPatchMovRcx(CodePtr target_code_ptr = nullptr) = 0;
    /// Fritchii (FRITCHII_JIT_SHARED): where an unlinked compact jump goes (the A64 link stub).
    virtual CodePtr UnlinkedJumpTarget(const IR::LocationDescriptor& target_desc) { return nullptr; }
    /// Fritchii (FRITCHII_JIT_SHARED): pads with nops so the patched field of the patch site about
    /// to be emitted (`field_offset` bytes into it, `field_size` bytes long) is aligned, so one
    /// atomic store rewrites it while other cores may run that code. Nothing per core.
    void AlignPatchField(size_t field_offset, size_t field_size);

    // State
    BlockOfCode& code;
    ExceptionHandler exception_handler;
    ::Common::unordered_map<IR::LocationDescriptor, BlockDescriptor> block_descriptors;
    ::Common::unordered_map<IR::LocationDescriptor, PatchInformation> patch_information;
    /// Blocks that are registered now were not asked for by the guest.
    bool translates_ahead = false;
    /// Notes in `run_blocks` which blocks the guest runs, each at its first run since then. Nothing
    /// links to a block before that, so that the run comes through the dispatcher and is seen.
    bool watches_runs = false;
    std::vector<u64> run_blocks;
    /// Fritchii (FRITCHII_JIT_SHARED_FASTMEM_MARKS): set by the A64 emitter only; null = per-core.
    std::shared_ptr<SharedFastmemMarks> shared_fastmem_marks;
    /// Fritchii (FRITCHII_JIT_SHARED): set when this emitter's cache is run by every guest core of
    /// the process (A64 only); null = one cache per core, the old code. With it, blocks go into its
    /// lock-free map, removals into its log, and patches are single aligned atomic stores.
    SharedCode* shared_code = nullptr;

    // We need materialized protected members
    friend class A64EmitX64;
};

}  // namespace Dynarmic::Backend::X64
