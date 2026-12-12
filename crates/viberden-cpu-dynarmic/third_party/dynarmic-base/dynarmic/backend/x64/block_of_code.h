// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <type_traits>

#include "common/common_types.h"
#include "common/x64/xbyak.h"
#include "dynarmic/mcl/bit.hpp"
#include "dynarmic/backend/x64/xbyak.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/callback.h"
#include "dynarmic/backend/x64/constant_pool.h"
#include "dynarmic/backend/x64/host_feature.h"
#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/ir/cond.h"

namespace Dynarmic::Backend::X64 {

using CodePtr = const void*;

struct RunCodeCallbacks {
    ArgCallback LookupBlock;
    ArgCallback AddTicks;
    ArgCallback GetTicksRemaining;
    bool enable_cycle_counting;
};

class BlockOfCode final : public Xbyak::CodeGenerator {
public:
    BlockOfCode(RunCodeCallbacks cb, JitStateInfo jsi, size_t total_code_size, std::function<void(BlockOfCode&)> rcp, u64 host_feature_mask = 0);
    BlockOfCode(const BlockOfCode&) = delete;

    /// Call when external emitters have finished emitting their preludes.
    void PreludeComplete();

    /// Change permissions to RW. This is required to support systems with W^X enforced.
    void EnableWriting();
    /// Change permissions to RX. This is required to support systems with W^X enforced.
    void DisableWriting();

    /// Clears this block of code and resets code pointer to beginning.
    void ClearCache();
    /// Calculates how much space is remaining to use.
    size_t SpaceRemaining() const;
    /// Ensure at least codesize bytes of code cache memory are committed at the current code_ptr.
    void EnsureMemoryCommitted(size_t codesize);

    /// Runs emulated code from code_ptr.
    HaltReason RunCode(void* jit_state, CodePtr code_ptr) const;
    /// Runs emulated code from code_ptr for a single cycle.
    HaltReason StepCode(void* jit_state, CodePtr code_ptr) const;
    /// Code emitter: Returns to dispatcher
    void ReturnFromRunCode(bool mxcsr_already_exited = false);
    /// Code emitter: Returns to dispatcher, forces return to host
    void ForceReturnFromRunCode(bool mxcsr_already_exited = false);
    /// Code emitter: Makes guest MXCSR the current MXCSR
    void SwitchMxcsrOnEntry();
    /// Code emitter: Makes saved host MXCSR the current MXCSR
    void SwitchMxcsrOnExit();
    /// Code emitter: Enter standard ASIMD MXCSR region
    void EnterStandardASIMD();
    /// Code emitter: Leave standard ASIMD MXCSR region
    void LeaveStandardASIMD();
    /// Code emitter: Updates cycles remaining my calling cb.AddTicks and cb.GetTicksRemaining
    /// @note this clobbers ABI caller-save registers
    void UpdateTicks();
    /// Code emitter: Performs a block lookup based on current state
    /// @note this clobbers ABI caller-save registers
    void LookupBlock();

    /// Code emitter: Load required flags for conditional cond from rax into host rflags
    void LoadRequiredFlagsForCondFromRax(IR::Cond cond);

    /// @brief Code emitter: Calls the function
    template<typename F>
        requires std::is_pointer_v<F> && std::is_function_v<std::remove_pointer_t<F>>
    void CallFunction(F fn) {
        ::Common::X64::CallFarFunction(*this, fn);
    }

    /// @brief Code emitter: Calls the lambda. Lambda must not have any captures.
    template<typename Lambda>
    void CallLambda(Lambda l) {
        ::Common::X64::CallFarFunction(*this, Common::FptrCast(l));
    }

    void ZeroExtendFrom(size_t bitsize, Xbyak::Reg64 reg) {
        switch (bitsize) {
        case 8:
            movzx(reg.cvt32(), reg.cvt8());
            return;
        case 16:
            movzx(reg.cvt32(), reg.cvt16());
            return;
        case 32:
            mov(reg.cvt32(), reg.cvt32());
            return;
        case 64:
            return;
        default:
            UNREACHABLE();
        }
    }

    Xbyak::Address Const(const Xbyak::AddressFrame& frame, u64 lower, u64 upper = 0);

    template<size_t esize>
    Xbyak::Address BConst(const Xbyak::AddressFrame& frame, u64 value) {
        return Const(frame, mcl::bit::replicate_element<u64>(esize, value),
                     mcl::bit::replicate_element<u64>(esize, value));
    }

    CodePtr GetCodeBegin() const;
    size_t GetTotalCodeSize() const;

    const void* GetReturnFromRunCodeAddress() const {
        return return_from_run_code[0];
    }

    const void* GetForceReturnFromRunCodeAddress() const {
        return return_from_run_code[FORCE_RETURN];
    }

    void int3() { db(0xCC); }

    /// Allocate memory of `size` bytes from the same block of memory the code is in.
    /// This is useful for objects that need to be placed close to or within code.
    /// The lifetime of this memory is the same as the code around it.
    void* AllocateFromCodeSpace(size_t size);

    void SetCodePtr(CodePtr code_ptr);
    void EnsurePatchLocationSize(CodePtr begin, size_t size);

    static const Xbyak::Reg64 ABI_JIT_PTR;
    // ABI registers
#ifdef _WIN32
    static const Xbyak::Reg64 ABI_RETURN;
    static const Xbyak::Reg64 ABI_PARAM1;
    static const Xbyak::Reg64 ABI_PARAM2;
    static const Xbyak::Reg64 ABI_PARAM3;
    static const Xbyak::Reg64 ABI_PARAM4;
    static const std::array<Xbyak::Reg64, ABI_PARAM_COUNT> ABI_PARAMS;
#else
    static const Xbyak::Reg64 ABI_RETURN;
    static const Xbyak::Reg64 ABI_RETURN2;
    static const Xbyak::Reg64 ABI_PARAM1;
    static const Xbyak::Reg64 ABI_PARAM2;
    static const Xbyak::Reg64 ABI_PARAM3;
    static const Xbyak::Reg64 ABI_PARAM4;
    static const Xbyak::Reg64 ABI_PARAM5;
    static const Xbyak::Reg64 ABI_PARAM6;
    static const std::array<Xbyak::Reg64, ABI_PARAM_COUNT> ABI_PARAMS;
#endif

    JitStateInfo GetJitStateInfo() const { return jsi; }

    bool HasHostFeature(HostFeature feature) const noexcept;
    static u64 SupportedHostFeatureMask() noexcept;

    /// Verification guard (`97e7c73d`, `[B6]`): tracks forward branches opened inside the current
    /// IR instruction so RegAlloc throws `Dynarmic::RegAllocBranchGuardError` if any allocation,
    /// spill, or relocation occurs while a conditional branch is open.
    void SetOpenBranchGuard(bool enable) noexcept {
        open_branch_guard = enable;
        open_inst_label_count = 0;
        open_inst_label_overflow = false;
    }
    [[nodiscard]] bool HasOpenInstBranch() const noexcept {
        return open_branch_guard && (open_inst_label_count != 0 || open_inst_label_overflow);
    }
    void ResetInstBranchGuard() noexcept {
        if (open_branch_guard) [[unlikely]] {
            open_inst_label_count = 0;
            open_inst_label_overflow = false;
        }
    }

    using Xbyak::CodeGenerator::L;
    void L(Xbyak::Label& label) {
        if (open_branch_guard) [[unlikely]] {
            NoteLabelDefined(label);
        }
        Xbyak::CodeGenerator::L(label);
    }

#define DYNARMIC_TRACK_JCC(name)                                                       \
    using Xbyak::CodeGenerator::name;                                                  \
    void name(const Xbyak::Label& label, LabelType type = T_AUTO) {                    \
        if (open_branch_guard) [[unlikely]] {                                          \
            const bool was_defined = label.isDefined();                                \
            Xbyak::CodeGenerator::name(label, type);                                   \
            NoteForwardBranch(label, was_defined);                                     \
            return;                                                                    \
        }                                                                              \
        Xbyak::CodeGenerator::name(label, type);                                       \
    }
    DYNARMIC_TRACK_JCC(jmp)
    DYNARMIC_TRACK_JCC(ja)
    DYNARMIC_TRACK_JCC(jae)
    DYNARMIC_TRACK_JCC(jb)
    DYNARMIC_TRACK_JCC(jbe)
    DYNARMIC_TRACK_JCC(jc)
    DYNARMIC_TRACK_JCC(je)
    DYNARMIC_TRACK_JCC(jg)
    DYNARMIC_TRACK_JCC(jge)
    DYNARMIC_TRACK_JCC(jl)
    DYNARMIC_TRACK_JCC(jle)
    DYNARMIC_TRACK_JCC(jna)
    DYNARMIC_TRACK_JCC(jnae)
    DYNARMIC_TRACK_JCC(jnb)
    DYNARMIC_TRACK_JCC(jnbe)
    DYNARMIC_TRACK_JCC(jnc)
    DYNARMIC_TRACK_JCC(jne)
    DYNARMIC_TRACK_JCC(jng)
    DYNARMIC_TRACK_JCC(jnge)
    DYNARMIC_TRACK_JCC(jnl)
    DYNARMIC_TRACK_JCC(jnle)
    DYNARMIC_TRACK_JCC(jno)
    DYNARMIC_TRACK_JCC(jnp)
    DYNARMIC_TRACK_JCC(jns)
    DYNARMIC_TRACK_JCC(jnz)
    DYNARMIC_TRACK_JCC(jo)
    DYNARMIC_TRACK_JCC(jp)
    DYNARMIC_TRACK_JCC(jpe)
    DYNARMIC_TRACK_JCC(jpo)
    DYNARMIC_TRACK_JCC(js)
    DYNARMIC_TRACK_JCC(jz)
#undef DYNARMIC_TRACK_JCC

private:
    using RunCodeFuncType = HaltReason (*)(void*, CodePtr);
    static constexpr size_t MXCSR_ALREADY_EXITED = 1 << 0;
    static constexpr size_t FORCE_RETURN = 1 << 1;

    ConstantPool constant_pool;
    JitStateInfo jsi;
    std::array<const void*, 4> return_from_run_code;
    RunCodeFuncType run_code = nullptr;
    RunCodeFuncType step_code = nullptr;
    RunCodeCallbacks cb;
    CodePtr code_begin = nullptr;
#ifdef _WIN32
    size_t committed_size = 0;
#endif
    bool prelude_complete = false;
    HostFeature effective_features{};
    bool open_branch_guard = false;
    bool open_inst_label_overflow = false;
    size_t open_inst_label_count = 0;
    std::array<int, 16> open_inst_labels{};

    void NoteForwardBranch(const Xbyak::Label& label, bool was_defined) noexcept {
        if (was_defined) {
            return;
        }
        const int id = label.getId();
        if (id == 0) {
            return;
        }
        for (size_t i = 0; i < open_inst_label_count; ++i) {
            if (open_inst_labels[i] == id) {
                return;
            }
        }
        if (open_inst_label_count < open_inst_labels.size()) {
            open_inst_labels[open_inst_label_count++] = id;
        } else {
            open_inst_label_overflow = true;
        }
    }

    void NoteLabelDefined(const Xbyak::Label& label) noexcept {
        const int id = label.getId();
        if (id == 0) {
            return;
        }
        for (size_t i = 0; i < open_inst_label_count; ++i) {
            if (open_inst_labels[i] == id) {
                open_inst_labels[i] = open_inst_labels[--open_inst_label_count];
                return;
            }
        }
    }

    void GenRunCode(std::function<void(BlockOfCode&)> rcp);
};

}  // namespace Dynarmic::Backend::X64
