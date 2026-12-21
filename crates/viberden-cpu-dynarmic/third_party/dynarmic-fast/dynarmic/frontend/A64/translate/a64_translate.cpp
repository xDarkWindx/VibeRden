// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/a64_translate.h"

#include <algorithm>
#include <boost/container/small_vector.hpp>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/decoder/a64.h"
#include "dynarmic/frontend/A64/translate/impl/impl.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::A64 {

namespace {

/// `ldrb wT, [xS], #step; subs xN, xN, #1; strb wT, [xD], #step; b.ne <the ldrb>`: how the guest's
/// memmove copies what it cannot align.
struct ByteCopyLoop {
    static constexpr u64 instructions = 4;
    static constexpr u64 wide_bytes = 16;

    Reg value, source, destination, count;
    bool backward;
};

std::optional<ByteCopyLoop> MatchByteCopyLoop(u64 pc, const MemoryReadCodeFuncType& memory_read_code) {
    const auto load = memory_read_code(pc);
    if (!load) {
        return std::nullopt;
    }
    const bool backward = (*load & 0xFFFF'FC00u) == 0x385F'F400u;
    if (!backward && (*load & 0xFFFF'FC00u) != 0x3840'1400u) {
        return std::nullopt;
    }
    const auto subtract = memory_read_code(pc + 4);
    const auto store = memory_read_code(pc + 8);
    const auto branch = memory_read_code(pc + 12);
    if (!subtract || !store || branch != std::optional<u32>{0x54FF'FFA1u} ||
        (*subtract & 0xFFFF'FC00u) != 0xF100'0400u ||
        (*store & 0xFFFF'FC00u) != (backward ? 0x381F'F400u : 0x3800'1400u)) {
        return std::nullopt;
    }
    const u32 value = *load & 31;
    const u32 source = (*load >> 5) & 31;
    const u32 count = *subtract & 31;
    const u32 destination = (*store >> 5) & 31;
    // Register 31 is SP or XZR here, and a register with two roles is not a plain copy.
    if (((*subtract >> 5) & 31) != count || (*store & 31) != value ||
        value == 31 || source == 31 || count == 31 || destination == 31 ||
        value == source || value == count || value == destination ||
        source == count || source == destination || count == destination) {
        return std::nullopt;
    }
    return ByteCopyLoop{Reg(value), Reg(source), Reg(destination), Reg(count), backward};
}

/// The ordinary location of the loop only picks how to run it: ByteCopyWide while more than 16 bytes
/// are left and a byte stored is never one of the next 16 loaded, ByteCopyNarrow (the loop as
/// written) for everything else. ByteCopyNarrow always runs last, so it leaves the flags and the
/// value register as the guest expects; a halt resumes at the ordinary location.
void TranslateByteCopyLoop(IR::Block& block, LocationDescriptor descriptor, const ByteCopyLoop& loop,
                           const MemoryReadCodeFuncType& memory_read_code, TranslationOptions options) {
    const u64 pc = descriptor.PC();
    const auto wide = descriptor.SetKind(BlockKind::ByteCopyWide);
    const auto narrow = descriptor.SetKind(BlockKind::ByteCopyNarrow);
    options.code_ranges->emplace_back(pc, pc + ByteCopyLoop::instructions * 4);
    TranslatorVisitor visitor{block, descriptor, std::move(options)};
    auto& ir = visitor.ir;

    if (descriptor.Kind() == BlockKind::ByteCopyNarrow) {
        for (u64 i = 0; i + 1 < ByteCopyLoop::instructions; ++i) {
            const auto decoder = Decode<TranslatorVisitor, bool>(visitor, *memory_read_code(pc + i * 4));
            ASSERT(decoder && *decoder);
            ir.current_location = ir.current_location->AdvancePC(4);
        }
        block.CycleCount() = ByteCopyLoop::instructions;
        ir.current_location = descriptor.AdvancePC(ByteCopyLoop::instructions * 4);
        ir.SetTerm(IR::Term::If{IR::Cond::NE, IR::Term::LinkBlock{narrow}, IR::Term::LinkBlock{*ir.current_location}});
        block.SetEndLocation(*ir.current_location);
        return;
    }

    // Nonzero while more than 16 bytes are left.
    const auto more_than_wide = [&](const IR::U64& count) -> IR::U64 {
        return ir.LogicalShiftRight(IR::U64(ir.Sub(count, ir.Imm64(1))), ir.Imm8(4));
    };
    const IR::U64 source = visitor.X(64, loop.source);
    const IR::U64 destination = visitor.X(64, loop.destination);
    const IR::U64 count = visitor.X(64, loop.count);

    if (descriptor.Kind() == BlockKind::ByteCopyWide) {
        constexpr u64 bytes = ByteCopyLoop::wide_bytes;
        const IR::U64 below = ir.Imm64(loop.backward ? u64(0) - (bytes - 1) : 0);
        const IR::U64 step = ir.Imm64(loop.backward ? u64(0) - bytes : bytes);
        const auto data = visitor.Mem(ir.Add(source, below), bytes, IR::AccType::NORMAL);
        visitor.Mem(ir.Add(destination, below), bytes, IR::AccType::NORMAL, data);
        const IR::U64 left = ir.Sub(count, ir.Imm64(bytes));
        visitor.X(64, loop.source, ir.Add(source, step));
        visitor.X(64, loop.destination, ir.Add(destination, step));
        visitor.X(64, loop.count, left);
        ir.SetCheckBit(ir.IsZero(more_than_wide(left)));
        block.CycleCount() = ByteCopyLoop::instructions * bytes;
    } else {
        // How far the stores run ahead of the loads, without the tag byte of the addresses.
        const IR::U64 ahead = loop.backward ? ir.Sub(source, destination) : ir.Sub(destination, source);
        const IR::U64 apart = ir.LogicalShiftRight(IR::U64(ir.LogicalShiftLeft(ahead, ir.Imm8(8))), ir.Imm8(12));
        ir.SetCheckBit(ir.IsZero(ir.MinUnsigned(apart, more_than_wide(count))));
    }
    ir.SetTerm(IR::Term::CheckBit{IR::Term::LinkBlock{narrow}, IR::Term::LinkBlock{wide}});
    block.SetEndLocation(descriptor.AdvancePC(ByteCopyLoop::instructions * 4));
}

}  // namespace

void Translate(IR::Block& block, LocationDescriptor descriptor, MemoryReadCodeFuncType memory_read_code, TranslationOptions options) {
    constexpr std::size_t kMaxBlockInstructions = 72;
    const bool single_step = descriptor.SingleStepping();
    auto* const code_ranges = options.code_ranges;
    if (code_ranges != nullptr) {
        code_ranges->clear();
    }
    if (options.enable_wide_byte_copy && !single_step && code_ranges != nullptr) {
        if (const auto loop = MatchByteCopyLoop(descriptor.PC(), memory_read_code)) {
            return TranslateByteCopyLoop(block, descriptor, *loop, memory_read_code, std::move(options));
        }
    }
    // Reached by a copy loop only if its code changed since it was linked: an ordinary block then.
    const bool allow_superblock = options.enable_superblock && !single_step &&
                                  code_ranges != nullptr;
    TranslatorVisitor visitor{block, descriptor, std::move(options)};

    constexpr size_t max_superblock_insns = 72;
    constexpr size_t max_b_hops = 3;
    constexpr size_t max_bl_inlines = 2;
    constexpr size_t max_leaf_insns = 16;

    size_t b_hops = 0;
    size_t bl_inlines = 0;
    boost::container::small_vector<u64, 8> visited_targets;
    visited_targets.push_back(descriptor.PC());

    u64 seg_start = descriptor.PC();
    u64 seg_end = seg_start;

    auto flush_segment = [&]() {
        if (code_ranges != nullptr && seg_end > seg_start) {
            code_ranges->emplace_back(seg_start, seg_end);
        }
    };

    auto decode_one = [&](u32 word) -> bool {
        if (auto decoder = Decode<TranslatorVisitor, bool>(visitor, word)) {
            return *decoder;
        }
        return visitor.RaiseException(Exception::UnallocatedEncoding);
    };

    // Pre-scan a BL target to verify it is a tiny straight-line leaf ending in RET x30
    // with no branches/exceptions/system ops and no reads/writes of x30 (LR).
    auto try_scan_leaf_callee = [&](u64 target, boost::container::small_vector<u32, max_leaf_insns>& out_words) -> bool {
        out_words.clear();
        for (size_t i = 0; i < max_leaf_insns; ++i) {
            const auto maybe_word = memory_read_code(target + i * 4);
            if (!maybe_word) {
                return false;
            }
            const u32 w = *maybe_word;
            const bool is_ret_x30 = (w == 0xD65F03C0u) ||
                                    (visitor.options.enable_pauth_returns &&
                                     (w == 0xD65F0BFFu || w == 0xD65F0FFFu));
            if (is_ret_x30) {
                out_words.push_back(w);
                return true;
            }
            // Reject all Branch, Exception Generating, and System instructions (op0 == 101x),
            // except plain NOP (0xD503201F).
            if ((w & 0x1C00'0000u) == 0x1400'0000u && w != 0xD503201Fu) {
                return false;
            }
            // Conservatively reject any instruction referencing register index 30 (LR).
            if ((w & 0x1Fu) == 30u || ((w >> 5) & 0x1Fu) == 30u ||
                ((w >> 10) & 0x1Fu) == 30u || ((w >> 16) & 0x1Fu) == 30u) {
                return false;
            }
            out_words.push_back(w);
        }
        return false;
    };

    bool should_continue = true;
    do {
        const u64 pc = visitor.ir.current_location->PC();
        const auto instruction = memory_read_code(pc);
        if (!instruction) {
            should_continue = visitor.RaiseException(Exception::NoExecuteFault);
            visitor.ir.current_location = visitor.ir.current_location->AdvancePC(4);
            seg_end = pc + 4;
            block.CycleCount()++;
            break;
        }
        const u32 word = *instruction;

        // 1) Follow unconditional B imm26 (000101 imm26) into the same superblock.
        if (allow_superblock && b_hops < max_b_hops && block.CycleCount() + 1 < max_superblock_insns &&
            (word & 0xFC00'0000u) == 0x1400'0000u) {
            const s64 imm26 = s64(s32(word << 6) >> 6) * 4;
            const u64 target = pc + u64(imm26);
            const bool already_visited =
                std::find(visited_targets.begin(), visited_targets.end(), target) != visited_targets.end();
            if (target != pc && !already_visited && memory_read_code(target).has_value()) {
                seg_end = pc + 4;
                flush_segment();
                block.CycleCount()++;
                ++b_hops;
                visited_targets.push_back(target);
                visitor.ir.current_location = visitor.ir.current_location->SetPC(target);
                seg_start = target;
                seg_end = target;
                continue;
            }
        }

        // 2) Inline tiny straight-line leaf BL imm26 (100101 imm26) callees ending in RET x30.
        if (allow_superblock && bl_inlines < max_bl_inlines &&
            block.CycleCount() + max_leaf_insns < max_superblock_insns &&
            (word & 0xFC00'0000u) == 0x9400'0000u) {
            const s64 imm26 = s64(s32(word << 6) >> 6) * 4;
            const u64 target = pc + u64(imm26);
            boost::container::small_vector<u32, max_leaf_insns> leaf_words;
            if (target != pc && try_scan_leaf_callee(target, leaf_words)) {
                seg_end = pc + 4;
                flush_segment();

                const u64 ret_pc = pc + 4;
                visitor.X(64, Reg::R30, visitor.ir.Imm64(ret_pc));
                block.CycleCount()++;  // BL itself

                const size_t body_len = leaf_words.size() - 1;  // exclude trailing RET x30
                u64 callee_pc = target;
                bool callee_ok = true;
                for (size_t i = 0; i < body_len; ++i) {
                    visitor.ir.current_location = visitor.ir.current_location->SetPC(callee_pc);
                    if (!decode_one(leaf_words[i])) {
                        callee_ok = false;
                        callee_pc += 4;
                        block.CycleCount()++;
                        break;
                    }
                    callee_pc += 4;
                    block.CycleCount()++;
                }
                if (!callee_ok) {
                    code_ranges->emplace_back(target, callee_pc);
                    visitor.ir.current_location = visitor.ir.current_location->SetPC(callee_pc);
                    seg_start = callee_pc;
                    seg_end = callee_pc;
                    should_continue = false;
                    break;
                }
                code_ranges->emplace_back(target, target + leaf_words.size() * 4);
                block.CycleCount()++;  // RET x30
                ++bl_inlines;

                visitor.ir.current_location = visitor.ir.current_location->SetPC(ret_pc);
                seg_start = ret_pc;
                seg_end = ret_pc;
                continue;
            }
        }

        should_continue = decode_one(word);
        visitor.ir.current_location = visitor.ir.current_location->AdvancePC(4);
        seg_end = pc + 4;
        block.CycleCount()++;
    } while (should_continue && !single_step && block.CycleCount() < kMaxBlockInstructions);

    flush_segment();
    if (should_continue) {
        visitor.ir.SetTerm(IR::Term::LinkBlock{*visitor.ir.current_location});
    }
    ASSERT(block.HasTerminal() && "Terminal has not been set");
    block.SetEndLocation(*visitor.ir.current_location);
}

bool TranslateSingleInstruction(IR::Block& block, LocationDescriptor descriptor, u32 instruction) {
    TranslatorVisitor visitor{block, descriptor, {}};

    bool should_continue = false;
    if (auto const decoder = Decode<TranslatorVisitor, bool>(visitor, instruction))
        should_continue = *decoder;

    visitor.ir.current_location = visitor.ir.current_location->AdvancePC(4);
    block.CycleCount()++;
    block.SetEndLocation(*visitor.ir.current_location);
    return should_continue;
}

}  // namespace Dynarmic::A64

// ls -l | awk '{print "#include \"dynarmic/frontend/A64/translate/impl/" $9 "\""}'
#include "dynarmic/frontend/A64/translate/impl/a64_branch.cpp"
#include "dynarmic/frontend/A64/translate/impl/a64_exception_generating.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_addsub.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_bitfield.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_conditional_compare.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_conditional_select.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_crc32.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_logical.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_multiply.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_pcrel.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_shift.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_compare.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_conditional_compare.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_conditional_select.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_conversion_fixed_point.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_conversion_integer.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_data_processing_one_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_data_processing_three_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_data_processing_two_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/impl.cpp"
#include "dynarmic/frontend/A64/translate/impl/impl.h"
#include "dynarmic/frontend/A64/translate/impl/load_store_exclusive.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_load_literal.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_multiple_structures.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_no_allocate_pair.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_register_immediate.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_register_pair.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_register_register_offset.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_register_unprivileged.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_single_structure.cpp"
#include "dynarmic/frontend/A64/translate/impl/move_wide.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_across_lanes.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_aes.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_copy.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_crypto_four_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_crypto_three_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_extract.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_modified_immediate.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_permute.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_pairwise.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_shift_by_immediate.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_three_same.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_two_register_misc.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_x_indexed_element.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_sha512.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_sha.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_shift_by_immediate.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_table_lookup.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_three_different.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_three_same.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_three_same_extra.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_two_register_misc.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_vector_x_indexed_element.cpp"
#include "dynarmic/frontend/A64/translate/impl/sys_dc.cpp"
#include "dynarmic/frontend/A64/translate/impl/sys_ic.cpp"
#include "dynarmic/frontend/A64/translate/impl/system.cpp"
#include "dynarmic/frontend/A64/translate/impl/system_flag_format.cpp"
#include "dynarmic/frontend/A64/translate/impl/system_flag_manipulation.cpp"
