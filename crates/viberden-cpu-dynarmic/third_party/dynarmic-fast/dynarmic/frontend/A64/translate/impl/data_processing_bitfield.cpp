/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/jit_opt_off.h"
#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

bool TranslatorVisitor::SBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const u8 S = imms.ZeroExtend<u8>();
    const auto masks = DecodeBitMasks(N, imms, immr, false);
    if (!masks) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const auto src = X(datasize, Rn);
    if (JitOptOff(JitOpt::Bitfield)) {
        auto bot_exact = ir.And(ir.RotateRight(src, ir.Imm8(R)), I(datasize, masks->wmask));
        auto top_exact = ir.ReplicateBit(src, S);
        top_exact = ir.And(top_exact, I(datasize, ~masks->tmask));
        bot_exact = ir.And(bot_exact, I(datasize, masks->tmask));
        X(datasize, Rd, ir.Or(top_exact, bot_exact));
        return true;
    }
    const u64 full_mask = sf ? ~u64(0) : u64(0xFFFF'FFFFu);
    const u64 bot_mask = (masks->wmask & masks->tmask) & full_mask;

    IR::U32U64 bot;
    if (R == 0) {
        bot = ir.And(src, I(datasize, bot_mask));
    } else {
        bot = ir.And(ir.RotateRight(src, ir.Imm8(R)), I(datasize, bot_mask));
    }
    auto top = ir.ReplicateBit(src, S);

    top = ir.And(top, I(datasize, ~masks->tmask));

    X(datasize, Rd, ir.Or(top, bot));
    return true;
}

bool TranslatorVisitor::BFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const auto masks = DecodeBitMasks(N, imms, immr, false);
    if (!masks) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const auto dst = X(datasize, Rd);
    const auto src = X(datasize, Rn);
    if (JitOptOff(JitOpt::Bitfield)) {
        const auto bot = ir.Or(ir.And(dst, I(datasize, ~masks->wmask)), ir.And(ir.RotateRight(src, ir.Imm8(R)), I(datasize, masks->wmask)));
        X(datasize, Rd, ir.Or(ir.And(dst, I(datasize, ~masks->tmask)), ir.And(bot, I(datasize, masks->tmask))));
        return true;
    }
    const u64 full_mask = sf ? ~u64(0) : u64(0xFFFF'FFFFu);
    // Exact Boolean identity: (dst & ~tmask) | (((dst & ~wmask) | (ror(src, R) & wmask)) & tmask)
    // == (dst & ~(wmask & tmask)) | (ror(src, R) & (wmask & tmask)).
    const u64 insert_mask = (masks->wmask & masks->tmask) & full_mask;

    IR::U32U64 ins_part;
    if (R == 0) {
        ins_part = ir.And(src, I(datasize, insert_mask));
    } else if (insert_mask == ((full_mask << (datasize - R)) & full_mask)) {
        // Upper-bits BFI (e.g. BFI Xd, Xn, #32, #32): ror(src, R) & top_mask == shl(src, datasize - R).
        ins_part = ir.LogicalShiftLeft(src, ir.Imm8(u8(datasize - R)));
    } else if (insert_mask == (full_mask >> R)) {
        ins_part = ir.LogicalShiftRight(src, ir.Imm8(R));
    } else if ((insert_mask >> (datasize - R)) == 0) {
        ins_part = ir.And(ir.LogicalShiftRight(src, ir.Imm8(R)), I(datasize, insert_mask));
    } else {
        ins_part = ir.And(ir.RotateRight(src, ir.Imm8(R)), I(datasize, insert_mask));
    }

    const auto dst_part = ir.And(dst, I(datasize, (~insert_mask) & full_mask));
    X(datasize, Rd, ir.Or(dst_part, ins_part));
    return true;
}

bool TranslatorVisitor::UBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const auto masks = DecodeBitMasks(N, imms, immr, false);
    if (!masks) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const auto src = X(datasize, Rn);
    if (JitOptOff(JitOpt::Bitfield)) {
        const auto bot = ir.And(ir.RotateRight(src, ir.Imm8(R)), I(datasize, masks->wmask));
        X(datasize, Rd, ir.And(bot, I(datasize, masks->tmask)));
        return true;
    }
    const u64 full_mask = sf ? ~u64(0) : u64(0xFFFF'FFFFu);
    const u64 mask = (masks->wmask & masks->tmask) & full_mask;

    IR::U32U64 result;
    if (R == 0) {
        result = ir.And(src, I(datasize, mask));
    } else if (mask == ((full_mask << (datasize - R)) & full_mask)) {
        result = ir.LogicalShiftLeft(src, ir.Imm8(u8(datasize - R)));
    } else if (mask == (full_mask >> R)) {
        result = ir.LogicalShiftRight(src, ir.Imm8(R));
    } else if ((mask >> (datasize - R)) == 0) {
        result = ir.And(ir.LogicalShiftRight(src, ir.Imm8(R)), I(datasize, mask));
    } else {
        result = ir.And(ir.RotateRight(src, ir.Imm8(R)), I(datasize, mask));
    }

    X(datasize, Rd, result);
    return true;
}

bool TranslatorVisitor::ASR_1(Imm<5> immr, Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm32(immr.ZeroExtend<u32>()));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::ASR_2(Imm<6> immr, Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm64(immr.ZeroExtend<u64>()));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantByte(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantByte(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantHalf(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantHalf(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTW(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantWord(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::EXTR(bool sf, bool N, Reg Rm, Imm<6> imms, Reg Rn, Reg Rd) {
    if (N != sf) {
        return UnallocatedEncoding();
    }

    if (!sf && imms.Bit<5>()) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;

    const IR::U32U64 m = X(datasize, Rm);
    const IR::U32U64 n = X(datasize, Rn);
    const IR::U32U64 result = ir.ExtractRegister(m, n, ir.Imm8(imms.ZeroExtend<u8>()));

    X(datasize, Rd, result);
    return true;
}

}  // namespace Dynarmic::A64
