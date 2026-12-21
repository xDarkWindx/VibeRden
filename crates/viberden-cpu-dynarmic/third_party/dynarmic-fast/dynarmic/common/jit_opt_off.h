// SPDX-License-Identifier: GPL-3.0-or-later

// EDEN_JIT_OFF (boot): a comma list of JIT optimizations to turn off, to bisect a miscompile in one
// build. Unset, empty, or "none": all on (default). "all" turns every listed one off. Names: superblock, irfold, bitfield, memdisp, leascale, xmmhints, fusecb,
// fpflags, fpucomis, termregs, selfloop, directpin, regmove, xmmfastmem, addlea, inlinersb,
// bytecopy, upperzero (and its two consumers alone: uzstore, uzalias). An unknown name is logged as an error and ignored (nothing else turns off).
// Off means the code path before the optimization (the commits c502c8d, f334540); what stays on
// regardless: the five pinned registers (EDEN_JIT_PIN_REGS), RSB size 32, the 4-entry indirect
// slots (EDEN_JIT_INDIRECT_CACHE), AVX 3-operand forms.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string_view>

namespace Dynarmic {

enum class JitOpt : unsigned {
    Superblock,  ///< frontend: B-following and leaf BL inlining
    IrFold,      ///< opt passes: wider get/set elimination, x&x/x|x/x^x, add/sub folds, vector folds
    Bitfield,    ///< frontend: SBFM/BFM/UBFM lowered to shifts
    MemDisp,     ///< backend pre-pass 1: base + imm32 folded into the fastmem address
    LeaScale,    ///< pre-pass 1b: base + (idx << 1..3) as one scaled lea
    XmmHints,    ///< pre-pass 1c: VectorGetElement kept in XMM, scalar-only GetQ loads
    FuseCheckBit,///< pre-pass 2: IsZero/TestBit fused into the CheckBit terminal
    FpFlagsOnly, ///< pre-pass 2b: FPCompare whose NZCV store is skipped (flags only)
    FpUcomis,    ///< FPCompare's NZCV packed without touching the host flags (ucomis kept)
    TermRegs,    ///< pre-pass 2c: terminal pc in r9, terminal NZCV in eax
    SelfLoop,    ///< pre-pass 3: guest registers promoted to rbx/r10/r11 in self-loops
    DirectPin,   ///< pre-pass 3b: fastmem loads straight into a pinned register
    RegMove,     ///< reg alloc: move to a free register instead of spilling
    XmmFastmem,  ///< 32/64-bit fastmem loads and stores through XMM
    AddLea,      ///< Add32/64 without flags as a non-destructive lea
    InlineRsb,   ///< per-site inline RSB pop (else the shared handler)
    UpperZero,   ///< XMM upper-zero tracking that skips zeroing moves (all of what follows)
    UzStore,     ///< only the SetS/SetD stores of a whole XMM trusted to be zero above
    UzAlias,     ///< only the ZeroExtendWordToLong/LongToQuad aliases onto the same XMM
    ByteCopy,    ///< frontend: byte-by-byte copy loops run 16 bytes at a time
    Count,
};

namespace JitOptOffDetail {

inline constexpr std::string_view names[] = {
    "superblock", "irfold",   "bitfield", "memdisp",   "leascale",   "xmmhints",
    "fusecb",     "fpflags",  "fpucomis", "termregs",  "selfloop",   "directpin",
    "regmove",    "xmmfastmem", "addlea", "inlinersb", "upperzero",
    "uzstore",    "uzalias",  "bytecopy",
};
static_assert(std::size(names) == static_cast<size_t>(JitOpt::Count));

inline std::atomic<uint32_t>& MaskStorage() noexcept {
    static std::atomic<uint32_t> mask{0};
    return mask;
}

}  // namespace JitOptOffDetail

inline void SetJitOptOffMask(uint32_t mask) noexcept {
    JitOptOffDetail::MaskStorage().store(mask, std::memory_order_relaxed);
}

inline int JitOptBitIndexByName(const char* name) noexcept {
    if (name == nullptr) {
        return -1;
    }
    const std::string_view sv{name};
    for (size_t i = 0; i < std::size(JitOptOffDetail::names); ++i) {
        if (sv == JitOptOffDetail::names[i]) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

inline bool VerifyUpperZero() noexcept {
    return false;
}

/// Returns true if the given fast-JIT optimization is disabled via C ABI `cpu_jit_off_mask`.
inline bool JitOptOff(JitOpt opt) noexcept {
    const uint32_t mask = JitOptOffDetail::MaskStorage().load(std::memory_order_relaxed);
    return ((mask >> static_cast<unsigned>(opt)) & 1u) != 0;
}

}  // namespace Dynarmic
