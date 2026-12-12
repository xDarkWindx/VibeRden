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

constexpr bool IsWithin2G(uintptr_t ref, uintptr_t target) noexcept {
    const u64 distance = target - (ref + 5);
    return (distance & 0xffff'ffffULL) == distance;
}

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
