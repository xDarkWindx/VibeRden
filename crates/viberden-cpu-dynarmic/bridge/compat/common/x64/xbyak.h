// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <type_traits>

#include "common/common_types.h"

#ifndef XBYAK_NO_OP_NAMES
#define XBYAK_NO_OP_NAMES
#endif

#include <xbyak/xbyak.h>
#include <xbyak/xbyak_util.h>

namespace Common::X64 {

constexpr inline Xbyak::Reg ABI_RETURN = Xbyak::util::rax;

constexpr bool FitsSignedInt32Diff(std::uint64_t target, std::uint64_t base) noexcept {
    if (target >= base) {
        return (target - base) <= 0x7FFF'FFFFULL;
    }
    return (base - target) <= 0x8000'0000ULL;
}

constexpr bool IsWithin2G(std::uintptr_t ref, std::uintptr_t target) noexcept {
    const std::uint64_t r = static_cast<std::uint64_t>(ref);
    const std::uint64_t t = static_cast<std::uint64_t>(target);
    if (r > UINT64_MAX - 5ULL) {
        return false;
    }
    // Both `target - ref` (checked by Xbyak::CodeGenerator::opJmpAbs VerifyInInt32) and
    // `target - (ref + 5)` (final x86-64 `call rel32` displacement) must fit in signed int32_t.
    return FitsSignedInt32Diff(t, r) && FitsSignedInt32Diff(t, r + 5ULL);
}

static_assert(!IsWithin2G(0x1000ULL, 0x1000ULL + 0x8000'0000ULL));
static_assert(!IsWithin2G(0x1000ULL, 0x1000ULL + 0xFFFF'FFFFULL));
static_assert(IsWithin2G(0x1000ULL, 0x1000ULL + 0x7FFF'FFF0ULL));
static_assert(IsWithin2G(0x1'0000'0000ULL, 0x1'0000'0000ULL - 0x1000ULL));
static_assert(!IsWithin2G(0x1'0000'0000ULL, 0x1'0000'0000ULL - 0x8000'0000ULL));
static_assert(IsWithin2G(0x1'0000'0000ULL, 0x1'0000'0000ULL - 0x7FFF'FFFBULL));

template <typename T>
    requires std::is_pointer_v<T>
inline void CallFarFunction(Xbyak::CodeGenerator& code, const T f) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(f);
    if (IsWithin2G(reinterpret_cast<uintptr_t>(code.getCurr()), addr)) {
        code.call(f);
    } else {
        code.mov(ABI_RETURN, addr);
        code.call(ABI_RETURN);
    }
}

}  // namespace Common::X64
