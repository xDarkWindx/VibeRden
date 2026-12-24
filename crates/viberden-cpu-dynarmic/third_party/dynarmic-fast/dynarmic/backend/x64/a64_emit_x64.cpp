// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/a64_emit_x64.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <exception>
#include <cctype>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <fmt/format.h>
#include <fmt/ostream.h>
#include "common/assert.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "dynarmic/ir/terminal.h"
#include "dynarmic/mcl/integer_of_size.hpp"
#include <boost/container/static_vector.hpp>

#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/exclusive_monitor_friend.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/shared_code.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/common/jit_opt_off.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

// TODO: Have ARM flags in host flags and not have them use up GPR registers unless necessary.
// TODO: Actually implement that proper instruction selector you've always wanted to sweetheart.

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

A64EmitContext::A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block, boost::container::stable_vector<Xbyak::Label>& shared_labels)
    : EmitContext(reg_alloc, block, shared_labels)
    , conf(conf)
{}

A64::LocationDescriptor A64EmitContext::Location() const {
    return A64::LocationDescriptor{block.Location()};
}

bool A64EmitContext::IsSingleStep() const {
    return Location().SingleStepping();
}

FP::FPCR A64EmitContext::FPCR(bool fpcr_controlled) const {
    return fpcr_controlled ? Location().FPCR() : Location().FPCR().ASIMDStandardValue();
}

namespace {

// Fritchii: FRITCHII_JIT_DISPATCH_BITS, the A64 fast dispatch table holds 2^bits entries
// (12..20, default 20, which is the old fixed size). The table only caches block lookups (a
// miss takes the full lookup and refills the slot), so its size changes nothing the guest
// sees. Read once per process; logged once.
unsigned FastDispatchTableBits(unsigned default_bits, unsigned /*min_bits*/) {
    return default_bits;
}

int EnvSwitch(const char* /*name*/) {
    return 0;
}

int EnvSwitchDefault(const char* /*eden_name*/, const char* /*fritchii_name*/, int default_value) {
    return default_value;
}

}  // namespace

int A64EmitX64::IndirectCacheMode() {
    static const int mode = [] {
        const int value = EnvSwitchDefault("EDEN_JIT_INDIRECT_CACHE", "FRITCHII_JIT_INDIRECT_CACHE", 2);
        if (value < 0 || value > 3) {
            LOG_WARNING(Core_ARM, "EDEN_JIT_INDIRECT_CACHE={} is outside 0..3, using 2", value);
            return 2;
        }
        LOG_INFO(Core_ARM, "JIT indirect cache (EDEN_JIT_INDIRECT_CACHE={}): {}", value,
                 value == 0   ? "off"
                 : value == 1 ? "dry, per-site last-target counters"
                 : value == 2 ? "per-site caches at indirect branches"
                              : "per-site caches at indirect branches, returns pop inline");
        return value;
    }();
    return mode;
}

namespace {
bool SharedFastmemMarksEnabled() {
    static const bool enabled = [] {
        const bool value = EnvSwitchDefault("EDEN_JIT_SHARED_FASTMEM_MARKS", "FRITCHII_JIT_SHARED_FASTMEM_MARKS", 1) != 0;
        if (value) {
            LOG_INFO(Core_ARM, "EDEN_JIT_SHARED_FASTMEM_MARKS=1: fastmem fault marks shared by every core's JIT");
        }
        return value;
    }();
    return enabled;
}
}  // namespace

std::shared_ptr<SharedFastmemMarks> SharedFastmemMarksFor(const void* fastmem_arena) {
    if (fastmem_arena == nullptr || !SharedFastmemMarksEnabled()) {
        return nullptr;
    }
    // One set per arena while any JIT on it lives; a later process on the same arena (a game
    // started again) gets a new one.
    static std::mutex registry_mutex;
    static std::unordered_map<const void*, std::weak_ptr<SharedFastmemMarks>> registry;
    std::scoped_lock lock{registry_mutex};
    std::weak_ptr<SharedFastmemMarks>& entry = registry[fastmem_arena];
    if (auto shared = entry.lock()) {
        return shared;
    }
    auto shared = std::make_shared<SharedFastmemMarks>();
    entry = shared;
    return shared;
}

void NoteSharedFastmemMarkUsed(SharedFastmemMarks& shared, unsigned core) {
    const std::uint64_t used = shared.used_from_other.fetch_add(1, std::memory_order_relaxed) + 1;
    if ((used & (used - 1)) == 0) {
        LOG_INFO(Core_ARM,
                 "JIT shared fastmem marks (FRITCHII_JIT_SHARED_FASTMEM_MARKS): {} accesses compiled "
                 "without fastmem from another core's fault ({} marks; this one on core {})",
                 used, shared.faults.load(std::memory_order_relaxed), core);
    }
}

int A64EmitX64::StateRefsMode() {
    static const int mode = [] {
        const int value = EnvSwitchDefault("EDEN_JIT_STATE_REFS", "FRITCHII_JIT_STATE_REFS", 1);
        if (value < 0 || value > 2) {
            LOG_WARNING(Core_ARM, "EDEN_JIT_STATE_REFS={} is outside 0..2, using 1", value);
            return 1;
        }
        if (value != 0) {
            LOG_INFO(Core_ARM, "EDEN_JIT_STATE_REFS={}: per-core addresses read through the state register{}", value,
                     value == 2 ? ", blocks scanned for any left (must be 0)" : "");
        }
        return value;
    }();
    return mode;
}

int A64EmitX64::SharedMode() {
    static const int mode = [] {
        // One translator for all cores is one lock for all cores: a thread of the game would wait for
        // the translation of another one.
        const int value = EnvSwitchDefault("EDEN_JIT_SHARED", "FRITCHII_JIT_SHARED", 0);
        if (value < 0 || value > 2) {
            LOG_WARNING(Core_ARM, "EDEN_JIT_SHARED={} is outside 0..2, using 0", value);
            return 0;
        }
        if (value != 0) {
            LOG_INFO(Core_ARM, "EDEN_JIT_SHARED={}: one code cache for every guest core of a process{}", value,
                     value == 2 ? ", with checks (must-be-0 counters)" : "");
        }
        return value;
    }();
    return mode;
}

StateRefConfig A64EmitX64::StateRefSetup(const A64::UserConfig& conf, const void* jit) {
    StateRefConfig refs;
    refs.mode = StateRefsMode();
    if (refs.mode == 0) {
        return refs;
    }
    refs.base_offset = u32(offsetof(A64JitState, core_refs));
    const auto set = [&refs](CoreRef which, u64 value) { refs.values[size_t(which)] = value; };
    set(CoreRef::Callbacks, u64(reinterpret_cast<uintptr_t>(conf.callbacks)));
    set(CoreRef::Jit, u64(reinterpret_cast<uintptr_t>(jit)));
    set(CoreRef::Tpidr, u64(reinterpret_cast<uintptr_t>(conf.tpidr_el0)));
    set(CoreRef::Tpidrro, u64(reinterpret_cast<uintptr_t>(conf.tpidrro_el0)));
    if (conf.global_monitor != nullptr && conf.processor_id < GetExclusiveMonitorProcessorCount(conf.global_monitor)) {
        set(CoreRef::MonitorAddress, std::bit_cast<u64>(GetExclusiveMonitorAddressPointer(conf.global_monitor, conf.processor_id)));
        set(CoreRef::MonitorValue, std::bit_cast<u64>(GetExclusiveMonitorValuePointer(conf.global_monitor, conf.processor_id)));
    }
    set(CoreRef::CntpctLast, u64(reinterpret_cast<uintptr_t>(conf.inline_cntpct_last)));
    set(CoreRef::PageTable, std::bit_cast<u64>(conf.page_table));
    // Conf, FastDispatchTable, IndirectSlots and IndirectCounters: the emitter's constructor.
    return refs;
}

void A64EmitX64::AddStateRefScanRange(const void* begin, size_t size, const char* name) {
    if (state_refs == 2 && begin != nullptr && size != 0) {
        state_ref_ranges.push_back(StateRefScanRange{u64(reinterpret_cast<uintptr_t>(begin)), u64(size), name});
    }
}

size_t A64EmitX64::ScanStateRefs(const u8* begin, size_t size, u64 pc, const char* what) {
    size_t hits = 0;
    for (size_t i = 0; i + sizeof(u64) <= size; ++i) {
        u64 value;
        std::memcpy(&value, begin + i, sizeof(value));
        for (const StateRefScanRange& range : state_ref_ranges) {
            if (value - range.begin >= range.size) {
                continue;
            }
            ++hits;
            if (state_ref_hits_logged < 8) {
                ++state_ref_hits_logged;
                LOG_WARNING(Core_ARM,
                            "JIT state refs (FRITCHII_JIT_STATE_REFS=2) core {}: {} {:#x} +{:#x} holds {:#x} = {} +{:#x} "
                            "(bytes before: {:02x} {:02x})",
                            conf.processor_id, what, pc, i, value, range.name, value - range.begin,
                            i >= 2 ? begin[i - 2] : 0, i >= 1 ? begin[i - 1] : 0);
            }
            break;
        }
    }
    return hits;
}

void A64EmitX64::LogStateRefs(const char* when) {
    LOG_INFO(Core_ARM,
             "JIT state refs (FRITCHII_JIT_STATE_REFS=2) core {} {}: {} per-core constants left in {} blocks "
             "of {} scanned (must be 0); prelude {}",
             conf.processor_id, when, state_ref_hits, state_ref_hit_blocks, state_ref_blocks, state_ref_prelude_hits);
}

bool A64EmitX64::OmitFramePointer() {
    static const bool omit = [] {
        const bool value = EnvSwitchDefault("EDEN_JIT_NO_FRAME_POINTER", "FRITCHII_JIT_NO_FRAME_POINTER", 1) != 0;
        if (value) {
            LOG_INFO(Core_ARM, "EDEN_JIT_NO_FRAME_POINTER=1: blocks do not set up rbp");
        }
        return value;
    }();
    return omit;
}

bool A64EmitX64::FarCodeEnabled() {
    static const bool enabled = [] {
        const bool value = EnvSwitchDefault("EDEN_JIT_FAR_CODE", "FRITCHII_JIT_FAR_CODE", 1) != 0;
        if (value) {
            LOG_INFO(Core_ARM, "EDEN_JIT_FAR_CODE=1: slow paths in a far region (3/8 of the code cache)");
        }
        return value;
    }();
    return enabled;
}

int A64EmitX64::ChainBits() {
    static const int bits = [] {
        const int value = EnvSwitchDefault("EDEN_JIT_CHAIN", "FRITCHII_JIT_CHAIN", 6);
        if (value < 0 || value > 7) {
            LOG_WARNING(Core_ARM, "EDEN_JIT_CHAIN={} is outside 0..7, using 6", value);
            return 6;
        }
        if (value != 0) {
            LOG_INFO(Core_ARM, "EDEN_JIT_CHAIN={}: chain successors {}, halt checks only backward {}, compact links {}",
                     value, (value & 1) != 0 ? "on" : "off", (value & 2) != 0 ? "on" : "off",
                     (value & 5) != 0 ? "on" : "off");
        }
        return value;
    }();
    return bits;
}

int A64EmitX64::ChainDepth() {
    static const int depth = [] {
        const int value = EnvSwitchDefault("EDEN_JIT_CHAIN_DEPTH", "FRITCHII_JIT_CHAIN_DEPTH", 4);
        return std::clamp(value, 0, 64);
    }();
    return depth;
}

int A64EmitX64::FlagBranchMode() {
    static const int mode = [] {
        const int value = EnvSwitchDefault("EDEN_JIT_FLAG_BRANCH", "FRITCHII_JIT_FLAG_BRANCH", 2);
        if (value < 0 || value > 2) {
            LOG_WARNING(Core_ARM, "EDEN_JIT_FLAG_BRANCH={} is outside 0..2, using 2", value);
            return 2;
        }
        if (value != 0) {
            LOG_INFO(Core_ARM, "EDEN_JIT_FLAG_BRANCH={}: {}", value,
                     value == 1 ? "conditional branches on host flags"
                                : "conditional branches and cbz/tbz on host flags");
        }
        return value;
    }();
    return mode;
}

PinConfig A64EmitX64::PinSetup(const A64::UserConfig& conf) {
    PinConfig pins;
#ifdef _WIN32
    constexpr int default_pin = 1;
#else
    constexpr int default_pin = 0;
#endif
    if (EnvSwitchDefault("EDEN_JIT_PIN", "FRITCHII_JIT_PIN", default_pin) != 1) {
        return pins;
    }
#ifdef _WIN32
    if (conf.very_verbose_debugging_output) {
        return pins;  // its register dump reads the state block between instructions
    }
    // Windows callee-saved GPRs free for pinning:
    //   rsi: never named by any emitter.
    //   rbp: free when EDEN_JIT_NO_FRAME_POINTER=1.
    //   r14: freed by reading page_table via CoreRef::PageTable on the rare non-fastmem path.
    //   r12, rdi: freed by rewriting EmitCalculateLocationDescriptor/GenTerminalHandlers to use r9/rbx/rcx/rdx.
    std::vector<Xbyak::Reg64> hosts{Xbyak::util::rsi};
    if (OmitFramePointer()) {
        hosts.push_back(Xbyak::util::rbp);
    }
    hosts.push_back(Xbyak::util::r14);
    hosts.push_back(Xbyak::util::r12);
    hosts.push_back(Xbyak::util::rdi);
    const std::string list = "x8,x0,x9,x19,x30";
    std::string names;
    size_t start = 0;
    while (start <= list.size() && pins.regs.size() < hosts.size()) {
        size_t end = list.find(',', start);
        if (end == std::string::npos) {
            end = list.size();
        }
        std::string item;
        for (size_t i = start; i < end; ++i) {
            if (list[i] != ' ') {
                item += char(std::tolower(static_cast<unsigned char>(list[i])));
            }
        }
        start = end + 1;
        if (item.empty()) {
            continue;
        }
        u32 offset = 0;
        if (item == "sp") {
            offset = u32(offsetof(A64JitState, sp));
        } else {
            const char* digits = item.c_str() + (item[0] == 'x' ? 1 : 0);
            char* digits_end = nullptr;
            const unsigned long index = std::strtoul(digits, &digits_end, 10);
            if (*digits == '\0' || *digits_end != '\0' || index > 30) {
                LOG_WARNING(Core_ARM, "FRITCHII_JIT_PIN_REGS: '{}' is not sp or x0..x30, skipped", item);
                continue;
            }
            offset = u32(offsetof(A64JitState, reg) + sizeof(u64) * index);
        }
        const bool duplicate = std::any_of(pins.regs.begin(), pins.regs.end(),
                                           [offset](const PinnedRegister& pin) { return pin.state_offset == offset; });
        if (duplicate) {
            continue;
        }
        const Xbyak::Reg64 host = hosts[pins.regs.size()];
        pins.regs.push_back(PinnedRegister{host, offset});
        names += (names.empty() ? "" : ", ") + item + " in " + host.toString();
    }
    if (pins.regs.empty()) {
        LOG_WARNING(Core_ARM, "FRITCHII_JIT_PIN=1: no usable register in FRITCHII_JIT_PIN_REGS, off");
        return pins;
    }
    const int verify = EnvSwitch("FRITCHII_JIT_VERIFY");
    pins.verify = verify == 1 || verify == 2;
    pins.mismatch_offset = u32(offsetof(A64JitState, pin_mismatches));
    // FRITCHII_JIT_VERIFY=2: a shadow per pin and a poison per own slot (PinConfig::shadow).
    if (verify == 2) {
        static_assert(A64JitState::max_pins >= 2);
        pins.shadow = true;
        pins.slot_written_offset = u32(offsetof(A64JitState, pin_slot_written));
        pins.store_missed_offset = u32(offsetof(A64JitState, pin_store_missed));
        for (size_t k = 0; k < pins.regs.size(); ++k) {
            PinnedRegister& pin = pins.regs[k];
            const size_t index = pin.state_offset == offsetof(A64JitState, sp)
                                     ? 31
                                     : (pin.state_offset - offsetof(A64JitState, reg)) / sizeof(u64);
            pin.shadow_offset = u32(offsetof(A64JitState, pin_shadow) + sizeof(u64) * k);
            pin.poison = A64JitState::PinPoison(index);
        }
    }
    static const bool logged = [&] {
        LOG_INFO(Core_ARM, "FRITCHII_JIT_PIN=1: {}{}{}", names,
                 OmitFramePointer() ? "" : " (rbp needs FRITCHII_JIT_NO_FRAME_POINTER=1)",
                 pins.shadow   ? "; FRITCHII_JIT_VERIFY=2: writes go to a shadow, the own slots hold a poison, "
                                 "every pinned read and every call out and exit checked"
                 : pins.verify ? "; FRITCHII_JIT_VERIFY=1: writes also go to the state block, checked at calls and exits"
                               : "");
        return true;
    }();
    (void)logged;
#else
    (void)conf;
    static const bool logged = [] {
        LOG_WARNING(Core_ARM, "FRITCHII_JIT_PIN=1 is Windows only (rsi is a parameter register here), off");
        return true;
    }();
    (void)logged;
#endif
    return pins;
}

bool A64EmitX64::PinStatsMode() {
    static const bool on = [] {
        const bool value = EnvSwitch("FRITCHII_JIT_PIN_STATS") == 1;
        if (value) {
            LOG_INFO(Core_ARM, "FRITCHII_JIT_PIN_STATS=1: guest register reads and writes counted, "
                               "FRITCHII_JIT_FLAG_BRANCH off");
        }
        return value;
    }();
    return on;
}

void A64EmitX64::LogPinStats(const std::array<u64, 64>& counts) {
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    if (pin_stats_log_ns == 0) {
        pin_stats_log_ns = now;
        pin_stats_logged = counts;
        return;
    }
    if (now - pin_stats_log_ns < 10'000'000'000LL) {
        return;
    }
    const double seconds = double(now - pin_stats_log_ns) / 1e9;
    std::array<size_t, 32> order;
    std::array<u64, 32> total;
    u64 all = 0;
    for (size_t i = 0; i < 32; ++i) {
        order[i] = i;
        total[i] = (counts[i] - pin_stats_logged[i]) + (counts[i + 32] - pin_stats_logged[i + 32]);
        all += total[i];
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return total[a] > total[b]; });
    std::string line;
    for (size_t k = 0; k < 8; ++k) {
        const size_t i = order[k];
        line += fmt::format("{}{} {:.1f}M/s ({:.0f}% reads)", k == 0 ? "" : ", ",
                            i == 31 ? std::string("sp") : fmt::format("x{}", i), double(total[i]) / seconds / 1e6,
                            total[i] == 0 ? 0.0 : 100.0 * double(counts[i] - pin_stats_logged[i]) / double(total[i]));
    }
    LOG_INFO(Core_ARM, "JIT register use (FRITCHII_JIT_PIN_STATS=1) core {} {:.1f} s: all {:.1f}M/s; {}",
             conf.processor_id, seconds, double(all) / seconds / 1e6, line);
    pin_stats_log_ns = now;
    pin_stats_logged = counts;
}

void A64EmitX64::LogPinChecks(const A64JitState& state, u64 poison_reads, u64 exit_poison) {
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    if (pin_log_ns != 0 && now - pin_log_ns < 1'000'000'000LL) {
        return;
    }
    const u64 bad = state.pin_mismatches + state.pin_read_mismatches + state.pin_slot_written +
                    state.pin_store_missed + poison_reads + exit_poison;
    LOG_INFO(Core_ARM, "JIT pin check (FRITCHII_JIT_VERIFY=2) core {}: {} new, {} total (must be 0); "
                       "read mismatches {}, checkpoint mismatches {}, slot written {}, store missed {}, "
                       "C++ poison reads {}, exit poison {}; reads checked {}",
             conf.processor_id, bad - pin_checks_logged, bad, state.pin_read_mismatches, state.pin_mismatches,
             state.pin_slot_written, state.pin_store_missed, poison_reads, exit_poison, state.pin_reads_checked);
    pin_log_ns = now;
    pin_checks_logged = bad;
}

void A64EmitX64::LogPinMismatches(u64 total) {
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    if (pin_log_ns != 0 && now - pin_log_ns < 1'000'000'000LL) {
        return;
    }
    LOG_INFO(Core_ARM, "JIT pin check (FRITCHII_JIT_VERIFY=1) core {}: mismatches {} new, {} total (must be 0)",
             conf.processor_id, total - pin_mismatches_logged, total);
    pin_log_ns = now;
    pin_mismatches_logged = total;
}

namespace {

// Fritchii (FRITCHII_JIT_FLAG_BRANCH): IR instructions whose code (with reg_alloc's moves, spills
// and fills: mov, movd/movq, movaps/movss/movsd, xchg) never writes the host flags and which do
// not change the guest NZCV or check bit, so what the flags were recorded to hold stays true
// across them. Anything else may (an immediate 0 is loaded with xor, host calls, memory accesses,
// arithmetic), and drops the record.
bool PreservesHostFlags(const IR::Inst& inst, bool has_sse41) {
    // An immediate a store takes as mov m, imm32; an immediate that does not fit is nonzero,
    // loaded with mov r, imm (LoadImmediate's xor is for 0 only). Checked anyway.
    const auto plain_store_arg = [&](size_t i) {
        const IR::Value arg = inst.GetArg(i);
        if (!arg.IsImmediate()) {
            return true;
        }
        const s64 imm = s64(arg.GetImmediateAsU64());
        return imm >= -s64(0x80000000) && imm <= s64(0x7FFFFFFF);
    };
    switch (inst.GetOpcode()) {
    case IR::Opcode::Void:
    case IR::Opcode::Identity:          // no code for a non-immediate (EmitIdentity)
    case IR::Opcode::GetCarryFromOp:    // pseudo operations, no code
    case IR::Opcode::GetOverflowFromOp:
    case IR::Opcode::A64GetW:           // loads from the state block
    case IR::Opcode::A64GetX:
    case IR::Opcode::A64GetSP:
    case IR::Opcode::A64GetS:
    case IR::Opcode::A64GetD:
    case IR::Opcode::A64GetQ:
        return true;
    // Note: GetNZCVFromOp is intentionally NOT listed here; a standalone GetNZCVFromOp
    // emits `test` and clobbers EFLAGS (when already materialized by its parent op,
    // EmitGetNZCVFromOp sets ctx.host_flags_set_here = true so live flags survive).
    case IR::Opcode::A64SetNZCV:        // a store; it updates the record itself
        return !inst.GetArg(0).IsImmediate();
    case IR::Opcode::A64SetW:           // stores to the state block
    case IR::Opcode::A64SetX:
        return plain_store_arg(1);
    case IR::Opcode::A64SetSP:
        return plain_store_arg(0);
    case IR::Opcode::A64SetS:
    case IR::Opcode::A64SetD:
    case IR::Opcode::A64SetQ:
        return !inst.GetArg(1).IsImmediate();
    case IR::Opcode::VectorGetElement32:
    case IR::Opcode::VectorGetElement64:
        return inst.GetArg(1).IsImmediate() && !inst.GetArg(0).IsImmediate();
    case IR::Opcode::VectorSetElement32:
        return has_sse41 && inst.GetArg(1).IsImmediate() && !inst.GetArg(0).IsImmediate() && !inst.GetArg(2).IsImmediate();
    case IR::Opcode::VectorSetElement64:
        return inst.GetArg(1).IsImmediate() && !inst.GetArg(0).IsImmediate() && !inst.GetArg(2).IsImmediate();
    case IR::Opcode::VectorBroadcast32:
    case IR::Opcode::VectorBroadcast64:
    case IR::Opcode::VectorBroadcastLower32:
    case IR::Opcode::ZeroVector:
        return true;
    case IR::Opcode::VectorZeroUpper:
    case IR::Opcode::ZeroExtendWordToLong:
    case IR::Opcode::ZeroExtendLongToQuad:
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::ZeroExtendByteToLong:
    case IR::Opcode::ZeroExtendHalfToLong:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendHalfToWord:
    case IR::Opcode::SignExtendByteToLong:
    case IR::Opcode::SignExtendHalfToLong:
    case IR::Opcode::SignExtendWordToLong:
    case IR::Opcode::LeastSignificantWord:
    case IR::Opcode::LeastSignificantHalf:
    case IR::Opcode::LeastSignificantByte:
        return !inst.GetArg(0).IsImmediate();
    default:
        return false;
    }
}

bool IsGprZeroExtended32(IR::Opcode op) {
    // Guaranteed 32-bit zero-extended GPR producers (never A64GetW: pinned GetW may hold dirty upper bits).
    switch (op) {
    case IR::Opcode::A64ReadMemory8:
    case IR::Opcode::A64ReadMemory16:
    case IR::Opcode::A64ReadMemory32:
    case IR::Opcode::Add32:
    case IR::Opcode::Sub32:
    case IR::Opcode::And32:
    case IR::Opcode::AndNot32:
    case IR::Opcode::Or32:
    case IR::Opcode::Eor32:
    case IR::Opcode::Not32:
    case IR::Opcode::Mul32:
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::ZeroExtendByteToLong:
    case IR::Opcode::ZeroExtendHalfToLong:
    case IR::Opcode::ZeroExtendWordToLong:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendHalfToWord:
        return true;
    default:
        return false;
    }
}

bool LeafLinksToLocation(const IR::Term::LeafTerminal& leaf, const IR::LocationDescriptor& location) {
    if (const auto x = std::get_if<IR::Term::LinkBlock>(&leaf)) {
        return x->next == location;
    }
    if (const auto x = std::get_if<IR::Term::LinkBlockFast>(&leaf)) {
        return x->next == location;
    }
    return false;
}

bool IsUnorderedMemoryAcc(IR::AccType acc) {
    return acc == IR::AccType::NORMAL || acc == IR::AccType::VEC ||
           acc == IR::AccType::STREAM || acc == IR::AccType::VECSTREAM ||
           acc == IR::AccType::UNPRIV;
}

}  // namespace

A64EmitX64::A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface)
        : EmitX64(code), conf(conf)
        , fast_dispatch_table_size{size_t{1} << FastDispatchTableBits(fast_dispatch_table_default_bits, fast_dispatch_table_min_bits)}
        , fast_dispatch_table_mask{u32((fast_dispatch_table_size - 1) * sizeof(FastDispatchEntry))}
        , fast_dispatch_table{new FastDispatchEntry[fast_dispatch_table_size]}
        , jit_interface{jit_interface} {
    // Fritchii: the per-site caches fall back on the fast dispatch table.
    indirect_cache_mode = conf.HasOptimization(OptimizationFlag::FastDispatch) ? IndirectCacheMode() : 0;
    // Fritchii (FRITCHII_JIT_SHARED_FASTMEM_MARKS): one marker set per process (fastmem arena).
    if (conf.fastmem_pointer) {
        shared_fastmem_marks = SharedFastmemMarksFor(reinterpret_cast<const void*>(*conf.fastmem_pointer));
    }
    omit_frame_pointer = OmitFramePointer();
    // Fritchii: the debug output between instructions calls out and clobbers the flags.
    flag_branch_mode = conf.very_verbose_debugging_output ? 0 : FlagBranchMode();
    // Fritchii (FRITCHII_JIT_PIN_STATS): its counts are incs, which write the flags.
    pin_stats = PinStatsMode();
    if (pin_stats) {
        flag_branch_mode = 0;
    }
    if (indirect_cache_mode != 0) {
        indirect_slots.reset(new FastDispatchEntry[indirect_slot_capacity]);
    }
    // Fritchii (FRITCHII_JIT_STATE_REFS): the per-core addresses this emitter owns, before any
    // code that uses them; Jit::Impl copies them all into the state block.
    state_refs = code.StateRefsMode();
    if (state_refs != 0) {
        code.SetCoreRef(CoreRef::Conf, u64(reinterpret_cast<uintptr_t>(&this->conf)));
        code.SetCoreRef(CoreRef::FastDispatchTable, u64(reinterpret_cast<uintptr_t>(fast_dispatch_table.get())));
        code.SetCoreRef(CoreRef::IndirectSlots, u64(reinterpret_cast<uintptr_t>(indirect_slots.get())));
        code.SetCoreRef(CoreRef::IndirectCounters, u64(reinterpret_cast<uintptr_t>(indirect_counters.data())));
    }
    if (state_refs == 2) {
        // The scan's targets: this core's objects (Jit::Impl adds the JIT object, which holds
        // the state block, the code object and this emitter).
        AddStateRefScanRange(conf.callbacks, sizeof(void*), "callbacks");
        AddStateRefScanRange(conf.tpidr_el0, sizeof(u64), "tpidr_el0");
        AddStateRefScanRange(conf.tpidrro_el0, sizeof(u64), "tpidrro_el0");
        const StateRefConfig& refs = code.StateRefs();
        AddStateRefScanRange(reinterpret_cast<const void*>(refs.values[size_t(CoreRef::MonitorAddress)]), sizeof(u64), "own monitor address");
        AddStateRefScanRange(reinterpret_cast<const void*>(refs.values[size_t(CoreRef::MonitorValue)]), 16, "own monitor value");
        AddStateRefScanRange(conf.inline_cntpct_last, conf.inline_cntpct_last ? sizeof(u64) : 0, "inline cntpct last read");
        AddStateRefScanRange(this, sizeof(*this), "emitter");
        AddStateRefScanRange(fast_dispatch_table.get(), fast_dispatch_table_size * sizeof(FastDispatchEntry), "fast dispatch table");
        AddStateRefScanRange(indirect_slots.get(), indirect_slots ? indirect_slot_capacity * sizeof(FastDispatchEntry) : 0, "indirect slots");
    }
    // Fritchii (FRITCHII_JIT_PIN): BlockOfCode holds the pins; everything emitted from here runs
    // with them loaded (the exception handler's code, emitted by the base, does not).
    pin_host_index.fill(-1);
    for (const PinnedRegister& pin : code.Pins().regs) {
        const size_t index = pin.state_offset == offsetof(A64JitState, sp)
                                 ? 31
                                 : (pin.state_offset - offsetof(A64JitState, reg)) / sizeof(u64);
        pin_host_index[index] = pin.host.getIdx();
    }
    pin_verify = code.Pins().verify;
    pin_shadow = code.Pins().shadow;  // FRITCHII_JIT_VERIFY=2
    if (this->conf.enable_regalloc_branch_guard || pin_verify || conf.very_verbose_debugging_output) {
        code.SetOpenBranchGuard(true);
    }
    if (pin_shadow) {
        for (const PinnedRegister& pin : code.Pins().regs) {
            pin_shadow_offset[size_t(pin.poison & 31)] = pin.shadow_offset;  // low half = register
        }
    }
    code.SetPinCallHook(true);
    GenMemory128Accessors();
    GenFastmemFallbacks();
    GenCntpctFallback();
    GenTerminalHandlers();
    // Fritchii (FRITCHII_JIT_FAR_CODE): 5/8 of the space for blocks, 3/8 for their slow paths.
    if (FarCodeEnabled() && code.GetTotalCodeSize() >= (size_t{64} << 20)) {
        code.EnableFarCode(code.GetTotalCodeSize() / 8 * 3);
        far_code = true;
    }
    // Fritchii (FRITCHII_JIT_CHAIN): the halt checks it moves stand in for cycle counting's
    // checks too, so not with cycle counting; compact links need the far region for their stubs.
    if (const int chain = ChainBits(); chain != 0 && conf.HasOptimization(OptimizationFlag::BlockLinking)) {
        if (conf.enable_cycle_counting) {
            LOG_WARNING(Core_ARM, "FRITCHII_JIT_CHAIN={} is off with cycle counting", chain);
        } else {
            backward_halt_checks = (chain & 2) != 0;
            if ((chain & 5) != 0) {
                if (far_code) {
                    compact_links = true;
                    chain_successors = (chain & 1) != 0;
                } else if (conf.processor_id == 0) {
                    LOG_WARNING(Core_ARM, "FRITCHII_JIT_CHAIN={}: compact links and chaining need FRITCHII_JIT_FAR_CODE=1, off", chain);
                }
            }
        }
    }
    code.PreludeComplete();
    ClearFastDispatchTable();

    if (conf.fastmem_pointer.has_value()) {
        exception_handler.SetFastmemCallback([this](u64 rip_, u64 fault_addr) {
            return FastmemCallback(rip_, fault_addr);
        });
    }
}

A64EmitX64::~A64EmitX64() {
    if (state_refs == 2 && state_ref_blocks != 0) {
        LogStateRefs("at the end");
    }
}

A64EmitX64::BlockDescriptor A64EmitX64::Emit(IR::Block& block, bool chained, const std::vector<std::pair<u64, u64>>* code_ranges) try {
    if (conf.very_verbose_debugging_output) [[unlikely]] {
        std::puts(IR::DumpBlock(block).c_str());
    }

    code.EnableWriting();
    std::bitset<32> gprs = any_gpr;
    std::bitset<32> pinned_gprs;
    if (conf.fastmem_pointer)
        gprs.reset(size_t(HostLoc::R13));
    for (const PinnedRegister& pin : code.Pins().regs) {  // Fritchii (FRITCHII_JIT_PIN)
        gprs.reset(size_t(pin.host.getIdx()));
        pinned_gprs.set(size_t(pin.host.getIdx()));
    }
    this->reg_alloc.Reset(gprs, any_xmm, pinned_gprs);

    A64EmitContext ctx{conf, reg_alloc, block, shared_labels};
    // Fritchii: FRITCHII_JIT_FLAG_BRANCH. The block entry's flags are the dispatcher's or the
    // previous block's, never recorded.
    const bool track_host_flags = flag_branch_mode != 0;
    ctx.track_host_flags = track_host_flags;

    // Pre-pass 1: fold Add64(base, imm32, 0) / Sub64(base, imm32, 1) directly into fastmem
    // addressing [r13 + base + disp32] when 64-bit fastmem is active.
    if (conf.fastmem_pointer && exception_handler.SupportsFastmem() && conf.fastmem_address_space_bits == 64 &&
        !JitOptOff(JitOpt::MemDisp)) {
        for (auto& inst : block.instructions) {
            const auto op = inst.GetOpcode();
            const bool is_read = op == IR::Opcode::A64ReadMemory8 || op == IR::Opcode::A64ReadMemory16 ||
                                 op == IR::Opcode::A64ReadMemory32 || op == IR::Opcode::A64ReadMemory64 ||
                                 op == IR::Opcode::A64ReadMemory128;
            const bool is_write = op == IR::Opcode::A64WriteMemory8 || op == IR::Opcode::A64WriteMemory16 ||
                                  op == IR::Opcode::A64WriteMemory32 || op == IR::Opcode::A64WriteMemory64 ||
                                  op == IR::Opcode::A64WriteMemory128;
            if (!is_read && !is_write) {
                continue;
            }
            if (!ShouldFastmem(ctx, &inst)) {
                continue;
            }
            const auto vaddr = inst.GetArg(1);
            if (vaddr.IsImmediate()) {
                continue;
            }
            IR::Inst* const addr_inst = vaddr.GetInst();
            if (addr_inst->HasAssociatedPseudoOperation()) {
                continue;
            }
            const auto addr_op = addr_inst->GetOpcode();
            s64 disp = 0;
            bool match = false;
            if (addr_op == IR::Opcode::Add64 && !addr_inst->GetArg(0).IsImmediate() &&
                addr_inst->GetArg(1).IsImmediate() && addr_inst->GetArg(2).IsImmediate() &&
                !addr_inst->GetArg(2).GetU1()) {
                disp = s64(addr_inst->GetArg(1).GetU64());
                match = true;
            } else if (addr_op == IR::Opcode::Sub64 && !addr_inst->GetArg(0).IsImmediate() &&
                       addr_inst->GetArg(1).IsImmediate() && addr_inst->GetArg(2).IsImmediate() &&
                       addr_inst->GetArg(2).GetU1()) {
                const u64 sub_imm = addr_inst->GetArg(1).GetU64();
                if (sub_imm <= u64(0x7FFF'FFFF)) {
                    disp = -s64(sub_imm);
                    match = true;
                }
            }
            // Exclude INT32_MIN so -disp in the far fault adapter never overflows s32.
            if (!match || disp == 0 || disp < -s64(0x7FFF'FFFF) || disp > s64(0x7FFF'FFFF)) {
                continue;
            }
            const IR::Value base = addr_inst->GetArg(0);
            if (is_write && !inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetInst() == base.GetInst()) {
                continue;
            }
            ctx.folded_mem_disp.emplace_back(&inst, s32(disp));
            inst.SetArg(1, base);
            if (addr_inst->UseCount() == 0) {
                addr_inst->Invalidate();
            }
        }
    }

    // Pre-pass 1b: fold Add64(base, LogicalShiftLeft64(idx, 1/2/3), 0) -> scaled LEA [base + idx*(1<<s)].
    for (auto& inst : block.instructions) {
        if (JitOptOff(JitOpt::LeaScale)) {
            break;
        }
        if (inst.GetOpcode() != IR::Opcode::Add64 || inst.HasAssociatedPseudoOperation()) {
            continue;
        }
        if (!inst.GetArg(2).IsImmediate() || inst.GetArg(2).GetU1()) {
            continue;
        }
        auto try_fold = [&](size_t shift_arg, size_t base_arg) -> bool {
            const auto sv = inst.GetArg(shift_arg);
            const auto bv = inst.GetArg(base_arg);
            if (sv.IsImmediate() || bv.IsImmediate()) {
                return false;
            }
            IR::Inst* const shift_inst = sv.GetInst();
            if (shift_inst->GetOpcode() != IR::Opcode::LogicalShiftLeft64 ||
                shift_inst->HasAssociatedPseudoOperation() ||
                shift_inst->GetArg(0).IsImmediate() || !shift_inst->GetArg(1).IsImmediate()) {
                return false;
            }
            const u8 sh = shift_inst->GetArg(1).GetU8();
            if (sh < 1 || sh > 3) {
                return false;
            }
            const IR::Value idx = shift_inst->GetArg(0);
            ctx.folded_lea_scale.emplace_back(&inst, sh);
            inst.SetArg(0, bv);
            inst.SetArg(1, idx);
            if (shift_inst->UseCount() == 0) {
                shift_inst->Invalidate();
            }
            return true;
        };
        if (!try_fold(1, 0)) {
            try_fold(0, 1);
        }
    }

    // Pre-pass 1c: mark VectorGetElement32/64 (index > 0) whose consumers are all XMM-friendly,
    // and check whether this block modifies FPCR.
    bool block_writes_fpcr = false;
    {
        auto is_xmm_friendly_consumer = [](const IR::Inst& use, const IR::Inst* val) -> bool {
            switch (use.GetOpcode()) {
            case IR::Opcode::ZeroExtendWordToLong:
            case IR::Opcode::ZeroExtendLongToQuad:
            case IR::Opcode::A64SetS:
            case IR::Opcode::A64SetD:
            case IR::Opcode::VectorBroadcast32:
            case IR::Opcode::VectorBroadcast64:
            case IR::Opcode::VectorBroadcastLower32:
            case IR::Opcode::FPAbs32:
            case IR::Opcode::FPAbs64:
            case IR::Opcode::FPNeg32:
            case IR::Opcode::FPNeg64:
            case IR::Opcode::FPAdd32:
            case IR::Opcode::FPAdd64:
            case IR::Opcode::FPSub32:
            case IR::Opcode::FPSub64:
            case IR::Opcode::FPMul32:
            case IR::Opcode::FPMul64:
            case IR::Opcode::FPDiv32:
            case IR::Opcode::FPDiv64:
            case IR::Opcode::FPMulAdd32:
            case IR::Opcode::FPMulAdd64:
            case IR::Opcode::FPMulSub32:
            case IR::Opcode::FPMulSub64:
            case IR::Opcode::FPSqrt32:
            case IR::Opcode::FPSqrt64:
            case IR::Opcode::FPCompare32:
            case IR::Opcode::FPCompare64:
            case IR::Opcode::FPMin32:
            case IR::Opcode::FPMin64:
            case IR::Opcode::FPMax32:
            case IR::Opcode::FPMax64:
            case IR::Opcode::FPMinNumeric32:
            case IR::Opcode::FPMinNumeric64:
            case IR::Opcode::FPMaxNumeric32:
            case IR::Opcode::FPMaxNumeric64:
            case IR::Opcode::FPRoundInt32:
            case IR::Opcode::FPRoundInt64:
            case IR::Opcode::FPSingleToDouble:
            case IR::Opcode::FPDoubleToSingle:
            case IR::Opcode::FPSingleToFixedS16:
            case IR::Opcode::FPSingleToFixedS32:
            case IR::Opcode::FPSingleToFixedS64:
            case IR::Opcode::FPSingleToFixedU16:
            case IR::Opcode::FPSingleToFixedU32:
            case IR::Opcode::FPSingleToFixedU64:
            case IR::Opcode::FPDoubleToFixedS16:
            case IR::Opcode::FPDoubleToFixedS32:
            case IR::Opcode::FPDoubleToFixedS64:
            case IR::Opcode::FPDoubleToFixedU16:
            case IR::Opcode::FPDoubleToFixedU32:
            case IR::Opcode::FPDoubleToFixedU64:
                return true;
            case IR::Opcode::VectorSetElement32:
            case IR::Opcode::VectorSetElement64:
                return !use.GetArg(2).IsImmediate() && use.GetArg(2).GetInst() == val;
            case IR::Opcode::A64WriteMemory32:
            case IR::Opcode::A64WriteMemory64:
                return !use.GetArg(2).IsImmediate() && use.GetArg(2).GetInst() == val &&
                       use.GetArg(3).GetAccType() == IR::AccType::VEC;
            default:
                return false;
            }
        };
        enum class QUse : u8 { None, Only32, Only64, Mixed };
        boost::container::small_vector<std::pair<const IR::Inst*, bool>, 8> get_elem_candidates;
        boost::container::small_vector<std::pair<const IR::Inst*, QUse>, 12> getq_candidates;
        for (const auto& inst : block.instructions) {
            const auto op = inst.GetOpcode();
            if (op == IR::Opcode::A64SetFPCR) {
                block_writes_fpcr = true;
            }
            if ((op == IR::Opcode::VectorGetElement32 || op == IR::Opcode::VectorGetElement64) &&
                inst.UseCount() > 0 && inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetU8() != 0) {
                get_elem_candidates.emplace_back(&inst, true);
            }
            if (op == IR::Opcode::A64GetQ && inst.UseCount() > 0) {
                getq_candidates.emplace_back(&inst, QUse::None);
            }
            if (!get_elem_candidates.empty() || !getq_candidates.empty()) {
                for (size_t a = 0; a < inst.NumArgs(); ++a) {
                    const auto arg = inst.GetArg(a);
                    if (arg.IsImmediate()) {
                        continue;
                    }
                    const IR::Inst* arg_inst = arg.GetInst();
                    for (auto& [cand, ok] : get_elem_candidates) {
                        if (cand == arg_inst && ok && !is_xmm_friendly_consumer(inst, cand)) {
                            ok = false;
                        }
                    }
                    for (auto& [qcand, quse] : getq_candidates) {
                        if (qcand != arg_inst || quse == QUse::Mixed) {
                            continue;
                        }
                        if (op == IR::Opcode::VectorGetElement32 && a == 0 &&
                            inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetU8() == 0) {
                            quse = (quse == QUse::None || quse == QUse::Only32) ? QUse::Only32 : QUse::Mixed;
                        } else if (op == IR::Opcode::VectorGetElement64 && a == 0 &&
                                   inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetU8() == 0) {
                            quse = (quse == QUse::None || quse == QUse::Only64) ? QUse::Only64 : QUse::Mixed;
                        } else {
                            quse = QUse::Mixed;
                        }
                    }
                }
            }
        }
        if (JitOptOff(JitOpt::XmmHints)) {
            get_elem_candidates.clear();
            getq_candidates.clear();
        }
        for (const auto& [cand, ok] : get_elem_candidates) {
            if (ok) {
                ctx.prefer_xmm_get_elem.push_back(cand);
            }
        }
        for (const auto& [qcand, quse] : getq_candidates) {
            if (quse == QUse::Only32) {
                ctx.scalar32_getq.push_back(qcand);
            } else if (quse == QUse::Only64) {
                ctx.scalar64_getq.push_back(qcand);
            }
        }
    }

    // Pre-pass 2: fuse IsZero32/64 or TestBit directly into A64SetCheckBit -> CheckBit terminal
    // so CBZ/CBNZ/TBZ/TBNZ emit a single `test` or `bt` with no sete/movzx/stack store.
    const bool has_sse41 = code.HasHostFeature(HostFeature::SSE41);
    if (flag_branch_mode >= 2 && !conf.enable_cycle_counting && !JitOptOff(JitOpt::FuseCheckBit) &&
        std::holds_alternative<IR::Term::CheckBit>(block.terminal)) {
        IR::Inst* last_set_cb = nullptr;
        bool flags_ok_after_cb = true;
        for (auto& inst : block.instructions) {
            if (inst.GetOpcode() == IR::Opcode::A64SetCheckBit) {
                last_set_cb = &inst;
                flags_ok_after_cb = true;
            } else if (last_set_cb != nullptr && !PreservesHostFlags(inst, has_sse41)) {
                flags_ok_after_cb = false;
            }
        }
        if (last_set_cb != nullptr && flags_ok_after_cb && !last_set_cb->GetArg(0).IsImmediate()) {
            IR::Inst* const pred = last_set_cb->GetArg(0).GetInst();
            const auto pop = pred->GetOpcode();
            const bool fuseable_pred =
                pred->UseCount() == 1 &&
                (pop == IR::Opcode::IsZero32 || pop == IR::Opcode::IsZero64 ||
                 (pop == IR::Opcode::TestBit && pred->GetArg(1).IsImmediate())) &&
                !pred->GetArg(0).IsImmediate();
            if (fuseable_pred) {
                // Verify no flag-clobbering instruction sits between pred and last_set_cb.
                bool in_between = false;
                bool ok_between = true;
                for (auto& inst : block.instructions) {
                    if (&inst == pred) {
                        in_between = true;
                        continue;
                    }
                    if (&inst == last_set_cb) {
                        break;
                    }
                    if (in_between && !PreservesHostFlags(inst, has_sse41)) {
                        ok_between = false;
                        break;
                    }
                }
                if (ok_between) {
                    ctx.fused_check_bit_pred = pred;
                    ctx.fused_check_bit_set = last_set_cb;
                }
            }
        }
    }

    // Pre-pass 2b: flags-only FPCompare32/64 + dead A64SetNZCV elimination.
    // When FPCompare -> A64SetNZCV is only consumed by ucomis-compatible ConditionalSelect32/64
    // (preserving host flags) and cpsr_nzcv is overwritten later in the same block with no
    // intervening NZCV reads or block-exiting ops, emit only ucomiss/ucomisd (skipping the
    // 9-insn NZCV bit-packing and [r15+cpsr_nzcv] store).
    if (track_host_flags && !conf.very_verbose_debugging_output && !conf.check_halt_on_memory_access &&
        !JitOptOff(JitOpt::FpFlagsOnly)) {
        for (auto it = block.instructions.begin(); it != block.instructions.end(); ++it) {
            if (it->GetOpcode() != IR::Opcode::A64SetNZCV || it->GetArg(0).IsImmediate()) {
                continue;
            }
            IR::Inst* const cmp = it->GetArg(0).GetInst();
            const auto cop = cmp->GetOpcode();
            if ((cop != IR::Opcode::FPCompare32 && cop != IR::Opcode::FPCompare64) || cmp->UseCount() != 1) {
                continue;
            }
            // Verify host flags are preserved between cmp and this A64SetNZCV.
            bool ok_before = true;
            for (auto back = it; back != block.instructions.begin(); ) {
                --back;
                if (&*back == cmp) {
                    break;
                }
                if (!PreservesHostFlags(*back, has_sse41)) {
                    ok_before = false;
                    break;
                }
            }
            if (!ok_before) {
                continue;
            }
            bool flags_live = true;
            bool overwritten = false;
            for (auto fwd = std::next(it); fwd != block.instructions.end(); ++fwd) {
                const auto fop = fwd->GetOpcode();
                if (fop == IR::Opcode::A64SetNZCV || fop == IR::Opcode::A64SetNZCVRaw) {
                    overwritten = true;
                    break;
                }
                if (fop == IR::Opcode::ConditionalSelect32 || fop == IR::Opcode::ConditionalSelect64) {
                    const IR::Cond cond = fwd->GetArg(0).GetCond();
                    const bool ucomis_cmov = cond == IR::Cond::GT || cond == IR::Cond::LE ||
                                             cond == IR::Cond::GE || cond == IR::Cond::LT ||
                                             cond == IR::Cond::VS || cond == IR::Cond::VC;
                    if (!flags_live || !ucomis_cmov) {
                        break;
                    }
                    continue;
                }
                if (fop == IR::Opcode::ConditionalSelectNZCV ||
                    fop == IR::Opcode::A64GetCFlag ||
                    fop == IR::Opcode::A64GetNZCVRaw ||
                    fop == IR::Opcode::A64CallSupervisor ||
                    fop == IR::Opcode::A64ExceptionRaised ||
                    fop == IR::Opcode::A64SetFPCR ||
                    fop == IR::Opcode::A64SetFPSR ||
                    fop == IR::Opcode::A64GetFPSR ||
                    fop == IR::Opcode::A64DataSynchronizationBarrier ||
                    fop == IR::Opcode::A64InstructionSynchronizationBarrier) {
                    break;
                }
                if (flags_live && !PreservesHostFlags(*fwd, has_sse41)) {
                    flags_live = false;
                }
            }
            if (overwritten) {
                ctx.flags_only_fp_compare.push_back(cmp);
                ctx.skip_set_nzcv.push_back(&*it);
            }
        }
    }

    // Pre-pass 2c: keep the target PC of a terminal A64SetPC live in r9 for FastDispatchHint /
    // PopRSBHint, and keep packed NZCV of a terminal A64SetNZCV live in eax for If terminals
    // (avoiding [r15 + pc] and [r15 + cpsr_nzcv] store-to-load forwarding stalls).
    if (!conf.enable_cycle_counting && !ctx.IsSingleStep() && !JitOptOff(JitOpt::TermRegs)) {
        IR::Inst* last_non_void = nullptr;
        for (auto& inst : block.instructions) {
            if (inst.GetOpcode() != IR::Opcode::Void) {
                last_non_void = &inst;
            }
        }
        if (const auto* leaf = std::get_if<IR::Term::LeafTerminal>(&block.terminal)) {
            if ((std::holds_alternative<IR::Term::FastDispatchHint>(*leaf) ||
                 std::holds_alternative<IR::Term::PopRSBHint>(*leaf)) &&
                last_non_void != nullptr && last_non_void->GetOpcode() == IR::Opcode::A64SetPC) {
                ctx.terminal_set_pc_inst = last_non_void;
            }
        } else if (std::holds_alternative<IR::Term::If>(block.terminal)) {
            if (last_non_void != nullptr && last_non_void->GetOpcode() == IR::Opcode::A64SetNZCV &&
                !ctx.ShouldSkipSetNZCV(last_non_void)) {
                ctx.terminal_set_nzcv_inst = last_non_void;
            }
        }
    }

    // Pre-pass 3: Block-local self-loop register promotion.
    // For tight pure-ALU/fastmem self-loops, keep up to 3 non-pinned guest GPRs in rbx/r10/r11
    // across the back-edge, loading once at entry and flushing modified regs only on exit/halt.
    struct PromotedLoopReg {
        size_t guest_idx;
        u32 state_offset;
        Xbyak::Reg64 host;
        bool read;
        bool written;
    };
    boost::container::small_vector<PromotedLoopReg, 3> promoted_loop_regs;
    bool self_loop_on_true = false;
    bool self_loop_is_if = false;
    IR::Cond self_loop_if_cond = IR::Cond::AL;
    const IR::Term::LeafTerminal* self_loop_exit_leaf = nullptr;

    if (omit_frame_pointer && !conf.enable_cycle_counting && !JitOptOff(JitOpt::SelfLoop) &&
        !ctx.IsSingleStep() && !conf.very_verbose_debugging_output &&
        !pin_stats && !pin_verify && !conf.check_halt_on_memory_access) {
        const IR::LocationDescriptor self_loc = block.Location();
        bool candidate_terminal = false;
        if (const auto* term_if = std::get_if<IR::Term::If>(&block.terminal)) {
            if (term_if->if_ != IR::Cond::AL && term_if->if_ != IR::Cond::NV) {
                const bool then_self = LeafLinksToLocation(term_if->then_, self_loc);
                const bool else_self = LeafLinksToLocation(term_if->else_, self_loc);
                if (then_self != else_self) {
                    candidate_terminal = true;
                    self_loop_is_if = true;
                    self_loop_on_true = then_self;
                    self_loop_if_cond = term_if->if_;
                    self_loop_exit_leaf = then_self ? &term_if->else_ : &term_if->then_;
                }
            }
        } else if (const auto* term_cb = std::get_if<IR::Term::CheckBit>(&block.terminal)) {
            const bool then_self = LeafLinksToLocation(term_cb->then_, self_loc);
            const bool else_self = LeafLinksToLocation(term_cb->else_, self_loc);
            if (then_self != else_self) {
                candidate_terminal = true;
                self_loop_is_if = false;
                self_loop_on_true = then_self;
                self_loop_exit_leaf = then_self ? &term_cb->else_ : &term_cb->then_;
            }
        }

        if (candidate_terminal) {
            // EmitFPMulAdd requires both FMA and AVX to stay off the HostCall fallback path,
            // which would clobber caller-saved promoted loop registers (r10/r11).
            const bool has_fma = code.HasHostFeature(HostFeature::FMA | HostFeature::AVX);
            std::array<u16, 32> gpr_reads{};
            std::array<u16, 32> gpr_writes{};
            size_t inst_count = 0;
            bool loop_safe = true;
            for (auto& inst : block.instructions) {
                if (++inst_count > 48) {
                    loop_safe = false;
                    break;
                }
                const auto op = inst.GetOpcode();
                switch (op) {
                case IR::Opcode::A64GetW:
                case IR::Opcode::A64GetX:
                    ++gpr_reads[size_t(inst.GetArg(0).GetA64RegRef())];
                    break;
                case IR::Opcode::A64GetSP:
                    ++gpr_reads[31];
                    break;
                case IR::Opcode::A64SetW:
                case IR::Opcode::A64SetX:
                    ++gpr_writes[size_t(inst.GetArg(0).GetA64RegRef())];
                    break;
                case IR::Opcode::A64SetSP:
                    ++gpr_writes[31];
                    break;
                case IR::Opcode::A64ReadMemory8:
                case IR::Opcode::A64ReadMemory16:
                case IR::Opcode::A64ReadMemory32:
                case IR::Opcode::A64ReadMemory64:
                case IR::Opcode::A64ReadMemory128:
                    if (!IsUnorderedMemoryAcc(inst.GetArg(2).GetAccType()) || !ShouldFastmem(ctx, &inst)) {
                        loop_safe = false;
                    }
                    break;
                case IR::Opcode::A64WriteMemory8:
                case IR::Opcode::A64WriteMemory16:
                case IR::Opcode::A64WriteMemory32:
                case IR::Opcode::A64WriteMemory64:
                case IR::Opcode::A64WriteMemory128:
                    if (!IsUnorderedMemoryAcc(inst.GetArg(3).GetAccType()) || !ShouldFastmem(ctx, &inst)) {
                        loop_safe = false;
                    }
                    break;
                case IR::Opcode::FPMulAdd32:
                case IR::Opcode::FPMulAdd64:
                case IR::Opcode::FPMulSub32:
                case IR::Opcode::FPMulSub64:
                    if (!has_fma) {
                        loop_safe = false;
                    }
                    break;
                case IR::Opcode::Void:
                case IR::Opcode::Identity:
                case IR::Opcode::A64GetS:
                case IR::Opcode::A64GetD:
                case IR::Opcode::A64GetQ:
                case IR::Opcode::A64SetS:
                case IR::Opcode::A64SetD:
                case IR::Opcode::A64SetQ:
                case IR::Opcode::A64SetNZCV:
                case IR::Opcode::A64SetCheckBit:
                case IR::Opcode::A64GetCFlag:
                case IR::Opcode::GetNZCVFromOp:
                case IR::Opcode::GetNZFromOp:
                case IR::Opcode::GetCarryFromOp:
                case IR::Opcode::GetOverflowFromOp:
                case IR::Opcode::Add32:
                case IR::Opcode::Add64:
                case IR::Opcode::Sub32:
                case IR::Opcode::Sub64:
                case IR::Opcode::And32:
                case IR::Opcode::And64:
                case IR::Opcode::Or32:
                case IR::Opcode::Or64:
                case IR::Opcode::Eor32:
                case IR::Opcode::Eor64:
                case IR::Opcode::Not32:
                case IR::Opcode::Not64:
                case IR::Opcode::Mul32:
                case IR::Opcode::Mul64:
                case IR::Opcode::LogicalShiftLeft32:
                case IR::Opcode::LogicalShiftLeft64:
                case IR::Opcode::LogicalShiftRight32:
                case IR::Opcode::LogicalShiftRight64:
                case IR::Opcode::ArithmeticShiftRight32:
                case IR::Opcode::ArithmeticShiftRight64:
                case IR::Opcode::ZeroExtendByteToWord:
                case IR::Opcode::ZeroExtendHalfToWord:
                case IR::Opcode::ZeroExtendByteToLong:
                case IR::Opcode::ZeroExtendHalfToLong:
                case IR::Opcode::ZeroExtendWordToLong:
                case IR::Opcode::ZeroExtendLongToQuad:
                case IR::Opcode::SignExtendByteToWord:
                case IR::Opcode::SignExtendHalfToWord:
                case IR::Opcode::SignExtendByteToLong:
                case IR::Opcode::SignExtendHalfToLong:
                case IR::Opcode::SignExtendWordToLong:
                case IR::Opcode::LeastSignificantWord:
                case IR::Opcode::LeastSignificantHalf:
                case IR::Opcode::LeastSignificantByte:
                case IR::Opcode::MostSignificantBit:
                case IR::Opcode::IsZero32:
                case IR::Opcode::IsZero64:
                case IR::Opcode::TestBit:
                case IR::Opcode::ConditionalSelect32:
                case IR::Opcode::ConditionalSelect64:
                case IR::Opcode::ConditionalSelectNZCV:
                case IR::Opcode::NZCVFromPackedFlags:
                case IR::Opcode::ByteReverseWord:
                case IR::Opcode::ByteReverseHalf:
                case IR::Opcode::ByteReverseDual:
                case IR::Opcode::CountLeadingZeros32:
                case IR::Opcode::CountLeadingZeros64:
                case IR::Opcode::FPAdd32:
                case IR::Opcode::FPAdd64:
                case IR::Opcode::FPSub32:
                case IR::Opcode::FPSub64:
                case IR::Opcode::FPMul32:
                case IR::Opcode::FPMul64:
                case IR::Opcode::FPDiv32:
                case IR::Opcode::FPDiv64:
                case IR::Opcode::FPAbs32:
                case IR::Opcode::FPAbs64:
                case IR::Opcode::FPNeg32:
                case IR::Opcode::FPNeg64:
                case IR::Opcode::FPSqrt32:
                case IR::Opcode::FPSqrt64:
                case IR::Opcode::FPCompare32:
                case IR::Opcode::FPCompare64:
                case IR::Opcode::VectorGetElement8:
                case IR::Opcode::VectorGetElement16:
                case IR::Opcode::VectorGetElement32:
                case IR::Opcode::VectorGetElement64:
                case IR::Opcode::VectorSetElement8:
                case IR::Opcode::VectorSetElement16:
                case IR::Opcode::VectorSetElement32:
                case IR::Opcode::VectorSetElement64:
                case IR::Opcode::VectorBroadcast8:
                case IR::Opcode::VectorBroadcast16:
                case IR::Opcode::VectorBroadcast32:
                case IR::Opcode::VectorBroadcast64:
                case IR::Opcode::VectorBroadcastLower8:
                case IR::Opcode::VectorBroadcastLower16:
                case IR::Opcode::VectorBroadcastLower32:
                case IR::Opcode::VectorAdd8:
                case IR::Opcode::VectorAdd16:
                case IR::Opcode::VectorAdd32:
                case IR::Opcode::VectorAdd64:
                case IR::Opcode::VectorSub8:
                case IR::Opcode::VectorSub16:
                case IR::Opcode::VectorSub32:
                case IR::Opcode::VectorSub64:
                case IR::Opcode::VectorAnd:
                case IR::Opcode::VectorOr:
                case IR::Opcode::VectorEor:
                case IR::Opcode::VectorZeroUpper:
                case IR::Opcode::ZeroVector:
                case IR::Opcode::FPVectorAdd32:
                case IR::Opcode::FPVectorAdd64:
                case IR::Opcode::FPVectorSub32:
                case IR::Opcode::FPVectorSub64:
                case IR::Opcode::FPVectorMul32:
                case IR::Opcode::FPVectorMul64:
                    break;
                default:
                    loop_safe = false;
                    break;
                }
                if (!loop_safe) {
                    break;
                }
            }

            if (loop_safe) {
                constexpr std::array<Xbyak::Reg64, 3> loop_host_pool = {rbx, r10, r11};
                std::array<bool, 32> picked{};
                for (const Xbyak::Reg64 host : loop_host_pool) {
                    if (!gprs.test(size_t(host.getIdx()))) {
                        continue;
                    }
                    int best_idx = -1;
                    u32 best_score = 0;
                    for (size_t g = 0; g < 32; ++g) {
                        if (picked[g] || pin_host_index[g] >= 0) {
                            continue;
                        }
                        if (gpr_reads[g] == 0 && gpr_writes[g] == 0) {
                            continue;
                        }
                        const u32 score = u32(gpr_reads[g]) * 3u + u32(gpr_writes[g]) * 2u +
                                          ((gpr_reads[g] && gpr_writes[g]) ? 4u : 0u);
                        if (score > best_score) {
                            best_score = score;
                            best_idx = int(g);
                        }
                    }
                    if (best_idx < 0) {
                        break;
                    }
                    picked[size_t(best_idx)] = true;
                    const u32 offset = best_idx == 31
                                           ? u32(offsetof(A64JitState, sp))
                                           : u32(offsetof(A64JitState, reg) + sizeof(u64) * size_t(best_idx));
                    promoted_loop_regs.push_back(PromotedLoopReg{
                        .guest_idx = size_t(best_idx),
                        .state_offset = offset,
                        .host = host,
                        .read = gpr_reads[size_t(best_idx)] > 0,
                        .written = gpr_writes[size_t(best_idx)] > 0,
                    });
                    gprs.reset(size_t(host.getIdx()));
                    pinned_gprs.set(size_t(host.getIdx()));
                }
                if (!promoted_loop_regs.empty()) {
                    this->reg_alloc.Reset(gprs, any_xmm, pinned_gprs);
                    for (const auto& p : promoted_loop_regs) {
                        pin_host_index[p.guest_idx] = p.host.getIdx();
                    }
                }
            }
        }
    }

    // Pre-pass 3b: direct-to-pin fastmem loads (runs after Pre-pass 3 so loop-promoted regs also benefit).
    // Fuses A64ReadMemory{8,16,32,64} -> [optional ZeroExtend] -> A64SetX/A64SetW(pinned) directly into
    // `mov pin, [r13 + vaddr + disp]` (eliminating scratch reg + copy on hot loads and virtual calls).
    if (!pin_verify && !pin_stats && !conf.check_halt_on_memory_access && !JitOptOff(JitOpt::DirectPin) &&
        !conf.very_verbose_debugging_output && conf.fastmem_pointer && exception_handler.SupportsFastmem()) {
        const auto next_non_void = [&](auto it) {
            ++it;
            while (it != block.instructions.end() && it->GetOpcode() == IR::Opcode::Void) {
                ++it;
            }
            return it;
        };
        for (auto it = block.instructions.begin(); it != block.instructions.end(); ++it) {
            const auto op = it->GetOpcode();
            if (op != IR::Opcode::A64ReadMemory8 && op != IR::Opcode::A64ReadMemory16 &&
                op != IR::Opcode::A64ReadMemory32 && op != IR::Opcode::A64ReadMemory64) {
                continue;
            }
            const auto acc = it->GetArg(2).GetAccType();
            const bool ordered = acc == IR::AccType::ORDERED || acc == IR::AccType::ORDEREDRW ||
                                 acc == IR::AccType::LIMITEDORDERED;
            if (ordered || !ShouldFastmem(ctx, &*it).has_value()) {
                continue;
            }
            if ((op == IR::Opcode::A64ReadMemory32 || op == IR::Opcode::A64ReadMemory64) &&
                acc == IR::AccType::VEC) {
                continue;
            }
            auto n1 = next_non_void(it);
            if (n1 == block.instructions.end()) {
                continue;
            }
            auto try_match_set = [&](IR::Inst* set_inst, const IR::Inst* expected_val, bool allow_setx, bool allow_setw) -> bool {
                const auto sop = set_inst->GetOpcode();
                if (allow_setx && sop == IR::Opcode::A64SetX && !set_inst->GetArg(1).IsImmediate() &&
                    set_inst->GetArg(1).GetInst() == expected_val) {
                    const auto host = PinnedHost(size_t(set_inst->GetArg(0).GetA64RegRef()));
                    if (host) {
                        ctx.direct_pin_loads.emplace_back(&*it, host->getIdx());
                        ctx.skip_direct_pin_sets.push_back(set_inst);
                        return true;
                    }
                } else if (allow_setw && sop == IR::Opcode::A64SetW && !set_inst->GetArg(1).IsImmediate() &&
                           set_inst->GetArg(1).GetInst() == expected_val) {
                    const auto host = PinnedHost(size_t(set_inst->GetArg(0).GetA64RegRef()));
                    if (host) {
                        ctx.direct_pin_loads.emplace_back(&*it, host->getIdx());
                        ctx.skip_direct_pin_sets.push_back(set_inst);
                        return true;
                    }
                }
                return false;
            };
            if (try_match_set(&*n1, &*it, op == IR::Opcode::A64ReadMemory64, op == IR::Opcode::A64ReadMemory32)) {
                continue;
            }
            const auto n1op = n1->GetOpcode();
            const bool is_matching_zext_op =
                (op == IR::Opcode::A64ReadMemory8 &&
                 (n1op == IR::Opcode::ZeroExtendByteToWord || n1op == IR::Opcode::ZeroExtendByteToLong)) ||
                (op == IR::Opcode::A64ReadMemory16 &&
                 (n1op == IR::Opcode::ZeroExtendHalfToWord || n1op == IR::Opcode::ZeroExtendHalfToLong)) ||
                (op == IR::Opcode::A64ReadMemory32 && n1op == IR::Opcode::ZeroExtendWordToLong);
            if (is_matching_zext_op && !n1->GetArg(0).IsImmediate() && n1->GetArg(0).GetInst() == &*it) {
                auto n2 = next_non_void(n1);
                if (n2 != block.instructions.end()) {
                    const bool is_long = n1op == IR::Opcode::ZeroExtendByteToLong ||
                                         n1op == IR::Opcode::ZeroExtendHalfToLong ||
                                         n1op == IR::Opcode::ZeroExtendWordToLong;
                    try_match_set(&*n2, &*n1, is_long, !is_long);
                }
            }
        }
    }

    // Start emitting.
    if (!chained) {
        code.align();
    }
    const auto* const entrypoint = code.getCurr();
    current_block_entrypoint = entrypoint;
    // Fritchii: FRITCHII_JIT_NO_FRAME_POINTER leaves rbp as the dispatcher set it (no block
    // allocates rbp either way, reg_alloc.cpp): only stack walkers that follow rbp see a change.
    if (!omit_frame_pointer) {
        code.mov(code.qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, abi_base_pointer)], rbp);
        code.lea(rbp, code.ptr[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, abi_base_pointer) - 8]);
    }

    Xbyak::Label self_loop_body;
    if (!promoted_loop_regs.empty()) {
        for (const auto& p : promoted_loop_regs) {
            if (p.read) {
                code.mov(p.host, qword[code.ABI_JIT_PTR + p.state_offset]);
            }
        }
        code.L(self_loop_body);
    }

    DEBUG_ASSERT(block.GetCondition() == IR::Cond::AL);
    typedef void (EmitX64::*EmitHandlerFn)(EmitContext& context, IR::Inst* inst);
    static constexpr EmitHandlerFn opcode_handlers[] = {
#define OPCODE(name, type, ...) &EmitX64::Emit##name,
#define A32OPC(name, type, ...)
#define A64OPC(name, type, ...)
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    };
    typedef void (A64EmitX64::*A64EmitHandlerFn)(A64EmitContext& context, IR::Inst* inst);
    static constexpr A64EmitHandlerFn a64_handlers[] = {
#define OPCODE(...)
#define A32OPC(...)
#define A64OPC(name, type, ...) &A64EmitX64::EmitA64##name,
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    };

    code.ResetInstBranchGuard();
    for (auto& inst : block.instructions) {
        auto const opcode = inst.GetOpcode();
        ctx.host_flags_set_here = false;
        if (&inst == ctx.fused_check_bit_pred) {
            auto args = ctx.reg_alloc.GetArgumentInfo(&inst);
            if (opcode == IR::Opcode::IsZero32) {
                const Xbyak::Reg32 reg = ctx.reg_alloc.UseGpr(code, args[0]).cvt32();
                code.test(reg, reg);
                ctx.HostFlagsHoldCheckBit(EmitContext::CheckBitHostFlag::ZeroIsTrue);
            } else if (opcode == IR::Opcode::IsZero64) {
                const Xbyak::Reg64 reg = ctx.reg_alloc.UseGpr(code, args[0]);
                code.test(reg, reg);
                ctx.HostFlagsHoldCheckBit(EmitContext::CheckBitHostFlag::ZeroIsTrue);
            } else {
                const u8 bit = args[1].GetImmediateU8();
                if (bit < 32) {
                    const Xbyak::Reg32 reg = ctx.reg_alloc.UseGpr(code, args[0]).cvt32();
                    code.test(reg, u32(1u << bit));
                    ctx.HostFlagsHoldCheckBit(EmitContext::CheckBitHostFlag::NonZeroIsTrue);
                } else {
                    const Xbyak::Reg64 reg = ctx.reg_alloc.UseGpr(code, args[0]);
                    code.bt(reg, bit);
                    ctx.HostFlagsHoldCheckBit(EmitContext::CheckBitHostFlag::CarryIsTrue);
                }
            }
            goto finish_this_inst;
        }
        // Call the relevant Emit* member function.
        switch (opcode) {
#define OPCODE(name, type, ...) case IR::Opcode::name: goto opcode_branch;
#define A32OPC(name, type, ...)
#define A64OPC(name, type, ...) case IR::Opcode::A64##name: goto a64_branch;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
        default:
            UNREACHABLE();
        }
opcode_branch:
        (this->*opcode_handlers[size_t(opcode)])(ctx, &inst);
        goto finish_this_inst;
a64_branch:
        (this->*a64_handlers[size_t(opcode) - std::size(opcode_handlers)])(ctx, &inst);
finish_this_inst:
        ctx.reg_alloc.EndOfAllocScope();
        code.ResetInstBranchGuard();
        // Fritchii (FRITCHII_JIT_FLAG_BRANCH): an instruction that neither recorded the flags it
        // left nor is known to leave them alone ends what the record says.
        if (track_host_flags && !ctx.host_flags_set_here && !PreservesHostFlags(inst, has_sse41)) {
            ctx.HostFlagsUnknown();
        }
#ifndef NDEBUG
        if (conf.very_verbose_debugging_output)
            EmitVerboseDebuggingOutput(reg_alloc);
#endif
    }

    reg_alloc.AssertNoMoreUses();
    for (const auto& p : promoted_loop_regs) {
        pin_host_index[p.guest_idx] = -1;
    }
    if (conf.enable_cycle_counting)
        EmitAddCycles(block.CycleCount());
    if (!omit_frame_pointer) {
        code.mov(rbp, code.qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, abi_base_pointer)]);
    }
    // Fritchii (FRITCHII_JIT_FLAG_BRANCH): between the last instruction and the terminal only the
    // rbp mov above runs, unless cycle counting's sub (which writes the flags) does.
    terminal_nzcv_in_host_flags = track_host_flags && !conf.enable_cycle_counting && ctx.guest_nzcv_in_host_flags;
    terminal_flags_are_ucomis = terminal_nzcv_in_host_flags && ctx.host_flags_are_ucomis;
    terminal_pc_in_r9 = !conf.enable_cycle_counting && ctx.terminal_pc_in_r9;
    terminal_nzcv_in_eax = !conf.enable_cycle_counting && !terminal_nzcv_in_host_flags && ctx.terminal_nzcv_in_eax;
    terminal_known_fpcr = block_writes_fpcr ? std::nullopt : std::optional<u32>{ctx.Location().FPCR().Value()};
    terminal_check_bit_host_flag = (flag_branch_mode >= 2 && !conf.enable_cycle_counting)
                                       ? ctx.check_bit_host_flag
                                       : EmitContext::CheckBitHostFlag::None;
    current_end_location = block.EndLocation();
    current_max_pc = A64::LocationDescriptor{block.Location()}.PC();
    if (code_ranges != nullptr && !code_ranges->empty()) {
        for (const auto& [lo, hi] : *code_ranges) {
            if (hi >= 4) {
                current_max_pc = std::max(current_max_pc, hi - 4);
            }
        }
    }
    chain_target.reset();
    if (!promoted_loop_regs.empty()) {
        const auto emit_cond = [&](IR::Cond cond) {
            if (!terminal_nzcv_in_host_flags) {
                return terminal_nzcv_in_eax ? EmitCondFromEax(cond) : EmitCond(cond);
            }
            return terminal_flags_are_ucomis ? EmitCondFromUcomisFlags(cond) : EmitCondFromHostFlags(cond);
        };
        Xbyak::Label exit_label;
        if (self_loop_is_if) {
            const IR::Cond exit_cond = self_loop_on_true ? IR::Cond(u32(self_loop_if_cond) ^ 1u) : self_loop_if_cond;
            exit_label = emit_cond(exit_cond);
        } else {
            using FlagKind = EmitContext::CheckBitHostFlag;
            const FlagKind fk = terminal_check_bit_host_flag;
            if (fk == FlagKind::None) {
                code.cmp(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], u8(0));
            }
            if (self_loop_on_true) {
                if (fk == FlagKind::ZeroIsTrue) {
                    code.jnz(exit_label);
                } else if (fk == FlagKind::CarryIsTrue) {
                    code.jnc(exit_label);
                } else {
                    code.jz(exit_label);
                }
            } else {
                if (fk == FlagKind::ZeroIsTrue) {
                    code.jz(exit_label);
                } else if (fk == FlagKind::CarryIsTrue) {
                    code.jc(exit_label);
                } else {
                    code.jnz(exit_label);
                }
            }
        }
        const SharedLabel halt_flush = ctx.GenSharedLabel();
        const CodePtr halt_stub = far_code ? HaltStub(block.Location()) : nullptr;
        code.cmp(dword[code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)], 0);
        code.jne(*halt_flush, code.T_NEAR);
        code.jmp(self_loop_body);

        code.L(exit_label);
        for (const auto& p : promoted_loop_regs) {
            if (p.written) {
                code.mov(qword[code.ABI_JIT_PTR + p.state_offset], p.host);
            }
        }
        EmitLeafTerminal(*self_loop_exit_leaf, ctx.Location().SetSingleStepping(false), false);

        const u64 loop_pc = A64::LocationDescriptor{block.Location()}.PC();
        ctx.deferred_emits.emplace_back([this, halt_flush, halt_stub, loop_pc, promoted_loop_regs] {
            code.L(*halt_flush);
            for (const auto& p : promoted_loop_regs) {
                if (p.written) {
                    code.mov(qword[code.ABI_JIT_PTR + p.state_offset], p.host);
                }
            }
            if (halt_stub != nullptr) {
                code.jmp(halt_stub, code.T_NEAR);
            } else {
                code.mov(rax, loop_pc);
                code.mov(qword[code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
                code.ForceReturnFromRunCode();
            }
        });
    } else {
        EmitTerminal(block.terminal, ctx.Location().SetSingleStepping(false), ctx.IsSingleStep());
    }
    terminal_nzcv_in_host_flags = false;
    terminal_flags_are_ucomis = false;
    terminal_pc_in_r9 = false;
    terminal_nzcv_in_eax = false;
    terminal_known_fpcr.reset();
    terminal_check_bit_host_flag = EmitContext::CheckBitHostFlag::None;
    if (chain_target && code.getCurr() != chain_slot_end) {
        chain_target.reset(); // something follows the last slot
    }
    last_far_entry = nullptr;
    last_far_size = 0;
    if (far_code) {
        // Fritchii (FRITCHII_JIT_FAR_CODE): the terminal ends in a jump; the slow paths go to the
        // far region (their jumps from the block are near jumps, their jumps back go to labels
        // already defined), so the next block follows this one's terminal.
        if (!ctx.deferred_emits.empty()) {
            code.SwitchToFarCode();
            last_far_entry = code.getCurr();
            for (auto& deferred_emit : ctx.deferred_emits)
                deferred_emit();
            code.int3();
            last_far_size = size_t(code.getCurr() - static_cast<const u8*>(last_far_entry));
            code.SwitchToNearCode();
        }
    } else {
        code.int3();
        for (auto& deferred_emit : ctx.deferred_emits)
            deferred_emit();
        code.int3();
    }

    const size_t size = size_t(code.getCurr() - entrypoint);

    const A64::LocationDescriptor descriptor{block.Location()};
    const A64::LocationDescriptor end_location{block.EndLocation()};

    if (code_ranges != nullptr && !code_ranges->empty()) {
        for (const auto& [lo, hi] : *code_ranges) {
            if (hi > lo) {
                const auto range = boost::icl::discrete_interval<u64>::closed(lo, hi - 1);
                block_ranges.AddRange(range, descriptor);
            }
        }
    } else {
        const auto range = boost::icl::discrete_interval<u64>::closed(descriptor.PC(), end_location.PC() - 1);
        block_ranges.AddRange(range, descriptor);
    }

    auto bdesc = RegisterBlock(descriptor, entrypoint, size);
    if (state_refs == 2) [[unlikely]] {
        // Fritchii (FRITCHII_JIT_STATE_REFS=2): what of this core the block's bytes still hold.
        if (!state_ref_prelude_scanned) {
            state_ref_prelude_scanned = true;
            const u8* const prelude = code.getCode();
            state_ref_prelude_hits = ScanStateRefs(prelude, size_t(static_cast<const u8*>(code.GetCodeBegin()) - prelude), 0, "prelude");
        }
        size_t hits = ScanStateRefs(static_cast<const u8*>(entrypoint), size, descriptor.PC(), "block");
        if (last_far_size != 0) {
            hits += ScanStateRefs(static_cast<const u8*>(last_far_entry), last_far_size, descriptor.PC(), "far part of block");
        }
        ++state_ref_blocks;
        if (hits != 0) {
            ++state_ref_hit_blocks;
            state_ref_hits += hits;
        }
        if (state_ref_blocks >= state_ref_next_log || (hits != 0 && state_ref_hit_blocks == 1)) {
            LogStateRefs("so far");
            while (state_ref_next_log <= state_ref_blocks) {
                state_ref_next_log *= 2;
            }
        }
    }
    code.DisableWriting();
    shared_labels.clear();
    return bdesc;
} catch (const Dynarmic::RegAllocBranchGuardError&) {
    throw;
} catch (const std::exception& error) {
    LOG_CRITICAL(Core_ARM, "JIT emit of block {:#x} (core {}) threw: {}; indirect sites {}",
                 A64::LocationDescriptor{block.Location()}.PC(), conf.processor_id,
                 error.what(), indirect_slots_used.load(std::memory_order_relaxed));
    std::abort();
}

void A64EmitX64::ClearCache() {
    EmitX64::ClearCache();
    block_ranges.ClearCache();
    if (shared_code) {
        // Fritchii (FRITCHII_JIT_SHARED): the tables and slots are per core (and this emitter's
        // are one core's); each core empties its own when it sees the clear.
        indirect_slots_used.store(0, std::memory_order_relaxed);
    } else {
        ClearFastDispatchTable();
        ClearIndirectSlots(true);
    }
    fastmem_patch_info.clear();
    link_stubs.clear();
    halt_stubs.clear();
    chain_target.reset();
}

std::optional<IR::LocationDescriptor> A64EmitX64::ChainCandidate() const {
    if (!chain_successors || !chain_target || code.getCurr() != chain_slot_end) {
        return std::nullopt;
    }
    return chain_target;
}

CodePtr A64EmitX64::UnlinkedJumpTarget(const IR::LocationDescriptor& target_desc) {
    const auto stub = link_stubs.find(target_desc.Value());
    return stub != link_stubs.end() ? stub->second : nullptr;
}

CodePtr A64EmitX64::LinkStub(const IR::LocationDescriptor& target) {
    if (const auto it = link_stubs.find(target.Value()); it != link_stubs.end()) {
        return it->second;
    }
    code.SwitchToFarCode();
    const CodePtr stub = code.getCurr();
    code.mov(rax, A64::LocationDescriptor{target}.PC());
    code.mov(qword[code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
    code.jmp(code.GetReturnFromRunCodeAddress(), code.T_NEAR);
    code.SwitchToNearCode();
    link_stubs.emplace(target.Value(), stub);
    return stub;
}

CodePtr A64EmitX64::HaltStub(const IR::LocationDescriptor& target) {
    if (const auto it = halt_stubs.find(target.Value()); it != halt_stubs.end()) {
        return it->second;
    }
    code.SwitchToFarCode();
    const CodePtr stub = code.getCurr();
    code.mov(rax, A64::LocationDescriptor{target}.PC());
    code.mov(qword[code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
    code.ForceReturnFromRunCode();
    code.SwitchToNearCode();
    halt_stubs.emplace(target.Value(), stub);
    return stub;
}

void A64EmitX64::EmitFritchiiLink(const IR::LocationDescriptor& target, IR::LocationDescriptor initial_location, bool checked_by_default) {
    // FRITCHII_JIT_CHAIN=2: only a link that can close a loop checks for a halt.
    const u64 loop_bound = std::max(A64::LocationDescriptor{initial_location}.PC(), current_max_pc);
    const bool checked = backward_halt_checks
                           ? A64::LocationDescriptor{target}.PC() <= loop_bound
                           : checked_by_default;
    const auto next_bb = GetBasicBlock(target);
    if (compact_links) {
        // Both stubs exist before the slot is recorded: Unpatch rewrites it to the link stub.
        static_cast<void>(LinkStub(target));
        if (checked) {
            const CodePtr halt_stub = HaltStub(target);
            code.cmp(dword[code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)], 0);
            code.jne(halt_stub);
        }
        if (shared_code) {
            AlignPatchField(1, 4);  // Fritchii (FRITCHII_JIT_SHARED): the jump's rel32
        }
        AddPatchLocation(target, EmitX64::PatchKind::Jmp);
        EmitPatchJmp(target, next_bb ? next_bb->entrypoint : nullptr);
        chain_target = target;
        chain_slot_end = code.getCurr();
        return;
    }
    if (checked) {
        // LinkBlock's shape.
        code.cmp(dword[code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)], 0);
        AddPatchLocation(target, EmitX64::PatchKind::Jz);
        if (next_bb) {
            EmitPatchJz(target, next_bb->entrypoint);
        } else {
            EmitPatchJz(target);
        }
        code.mov(rax, A64::LocationDescriptor{target}.PC());
        code.mov(qword[code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
        code.ForceReturnFromRunCode();
    } else {
        // LinkBlockFast's shape.
        AddPatchLocation(target, EmitX64::PatchKind::Jmp);
        if (next_bb) {
            EmitPatchJmp(target, next_bb->entrypoint);
        } else {
            EmitPatchJmp(target);
        }
    }
}

void A64EmitX64::InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges) {
    // A slot may hold a block just removed; the table entries go one by one (Unpatch),
    // the slots all go once after (code removal is rare, they refill from the table).
    indirect_bulk_invalidation = true;
    InvalidateBasicBlocks(block_ranges.InvalidateRanges(ranges));
    indirect_bulk_invalidation = false;
    if (!shared_code) {
        ClearIndirectSlots(false);  // EDEN_JIT_SHARED: each core empties its own
    }
}

A64EmitX64::FastDispatchEntry* A64EmitX64::AllocateIndirectSlot() {
    return AllocateIndirectSlots(1);
}

A64EmitX64::FastDispatchEntry* A64EmitX64::AllocateIndirectSlots(size_t count) {
    const size_t used = indirect_slots_used.load(std::memory_order_relaxed);
    if (!indirect_slots || used + count > indirect_slot_capacity) {
        return nullptr;
    }
    indirect_slots_used.store(used + count, std::memory_order_relaxed);
    return &indirect_slots[used];
}

void A64EmitX64::ClearIndirectSlots(bool release) {
    if (!indirect_slots) {
        return;
    }
    std::fill_n(indirect_slots.get(), indirect_slots_used.load(std::memory_order_relaxed), FastDispatchEntry{});
    if (release) {
        indirect_slots_used.store(0, std::memory_order_relaxed);
    }
}

void A64EmitX64::EmitCalculateLocationDescriptor(std::optional<u32> known_fpcr, bool pc_in_r9) {
    // This calculation has to match up with A64::LocationDescriptor::UniqueHash.
    // Result is placed in r9 (clobbers rcx, edx); never touches rdi, rbx, r12, r14, rsi, or rbp.
    if (!pc_in_r9) {
        code.mov(r9, qword[code.ABI_JIT_PTR + offsetof(A64JitState, pc)]);
    }
    if (code.HasHostFeature(HostFeature::BMI2)) {
        code.mov(ecx, u32(56));
        code.bzhi(r9, r9, rcx);
    } else {
        code.mov(rcx, A64::LocationDescriptor::pc_mask);
        code.and_(r9, rcx);
    }
    if (known_fpcr.has_value()) {
        const u64 fpcr_bits = u64(*known_fpcr & A64::LocationDescriptor::fpcr_mask) << A64::LocationDescriptor::fpcr_shift;
        if (fpcr_bits != 0) {
            code.mov(rcx, fpcr_bits);
            code.or_(r9, rcx);
        }
        return;
    }
    code.mov(edx, dword[code.ABI_JIT_PTR + offsetof(A64JitState, fpcr)]);
    code.and_(edx, A64::LocationDescriptor::fpcr_mask);
    code.shl(rdx, A64::LocationDescriptor::fpcr_shift);
    code.or_(r9, rdx);
}

void A64EmitX64::LogIndirectCounters() {
    LogIndirectCounters(indirect_counters.data(), indirect_log, conf.processor_id);
}

void A64EmitX64::LogIndirectCounters(const u64* counters, IndirectLog& log, unsigned core) {
    std::array<u64, IndirectCounterCount> now_counters;
    std::copy_n(counters, size_t(IndirectCounterCount), now_counters.begin());
    const size_t sites = indirect_slots_used.load(std::memory_order_relaxed);
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    if (log.log_ns == 0) {
        log.log_ns = now;
        log.logged = now_counters;
        return;
    }
    if (now - log.log_ns < 10'000'000'000LL) {
        return;
    }
    const double seconds = double(now - log.log_ns) / 1e9;
    std::array<u64, IndirectCounterCount> d{};
    for (size_t i = 0; i < IndirectCounterCount; ++i) {
        d[i] = now_counters[i] - log.logged[i];
    }
    const auto share = [](u64 part, u64 whole) {
        return whole == 0 ? 0.0 : 100.0 * double(part) / double(whole);
    };
    if (indirect_cache_mode == 1) {
        LOG_INFO(Core_ARM,
                 "JIT indirect sites (FRITCHII_JIT_INDIRECT_CACHE=1) core {} {:.1f} s: indirect "
                 "branches {:.0f}/s, same target as the site's last {:.1f}%; returns {:.0f}/s, same "
                 "target as the site's last {:.1f}%, return buffer hits {:.1f}%; sites {}",
                 core, seconds, double(d[IndirectRuns]) / seconds,
                 share(d[IndirectSameTarget], d[IndirectRuns]), double(d[ReturnRuns]) / seconds,
                 share(d[ReturnSameTarget], d[ReturnRuns]), share(d[ReturnRsbHits], d[ReturnRuns]),
                 sites);
    } else {
        LOG_INFO(Core_ARM,
                 "JIT indirect sites (FRITCHII_JIT_INDIRECT_CACHE={}) core {} {:.1f} s: slot misses "
                 "{:.0f}/s; sites {}",
                 indirect_cache_mode, core, seconds, double(d[SlotMisses]) / seconds,
                 sites);
    }
    log.log_ns = now;
    log.logged = now_counters;
}

void A64EmitX64::ClearFastDispatchTable() {
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        std::fill_n(fast_dispatch_table.get(), fast_dispatch_table_size, FastDispatchEntry{});
    }
}

void A64EmitX64::GenTerminalHandlers() {
    // location_descriptor ends up in r9; table entry pointer uses rbx (preserved across LookupBlock).
    // Never touches rdi, r12, r14, rsi, or rbp so all five can hold pinned guest registers on Windows.
    const auto calculate_location_descriptor = [this] {
        EmitCalculateLocationDescriptor();
    };

    Xbyak::Label fast_dispatch_cache_miss;
    Xbyak::Label rsb_cache_miss;

    code.align();
    terminal_handler_pop_rsb_hint = code.getCurr<const void*>();
    calculate_location_descriptor();
    code.mov(eax, dword[code.ABI_JIT_PTR + offsetof(A64JitState, rsb_ptr)]);
    code.sub(eax, 1);
    code.and_(eax, u32(A64JitState::RSB_PTR_MASK));
    code.mov(dword[code.ABI_JIT_PTR + offsetof(A64JitState, rsb_ptr)], eax);
    code.cmp(r9, qword[code.ABI_JIT_PTR + offsetof(A64JitState, rsb_location_descriptors) + rax * sizeof(u64)]);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.jne(rsb_cache_miss, code.T_NEAR);
    } else {
        code.jne(code.GetReturnFromRunCodeAddress());
    }
    code.mov(rax, qword[code.ABI_JIT_PTR + offsetof(A64JitState, rsb_codeptrs) + rax * sizeof(u64)]);
    code.jmp(rax);
    PerfMapRegister(terminal_handler_pop_rsb_hint, code.getCurr(), "a64_terminal_handler_pop_rsb_hint");

    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.align();
        terminal_handler_fast_dispatch_hint = code.getCurr<const void*>();
        calculate_location_descriptor();
        code.L(rsb_cache_miss);
        terminal_handler_fast_dispatch_after_calc = code.getCurr<const void*>();
        code.MovCoreRef(r8, CoreRef::FastDispatchTable, u64(fast_dispatch_table.get()));
        code.mov(rbx, r9);
        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.crc32(rbx, r8);
        }
        code.and_(ebx, fast_dispatch_table_mask);
        code.lea(rbx, ptr[r8 + rbx]);
        code.cmp(r9, qword[rbx + offsetof(FastDispatchEntry, location_descriptor)]);
        code.jne(fast_dispatch_cache_miss, code.T_NEAR);
        code.jmp(ptr[rbx + offsetof(FastDispatchEntry, code_ptr)]);
        code.L(fast_dispatch_cache_miss);
        code.mov(qword[rbx + offsetof(FastDispatchEntry, location_descriptor)], r9);
        code.LookupBlock();
        code.mov(ptr[rbx + offsetof(FastDispatchEntry, code_ptr)], rax);
        code.jmp(rax);
        PerfMapRegister(terminal_handler_fast_dispatch_hint, code.getCurr(), "a64_terminal_handler_fast_dispatch_hint");

        code.align();
        // Fritchii (FRITCHII_JIT_STATE_REFS): called from C++ (no state register): the table
        // comes as the second argument instead of an immediate.
        if (state_refs != 0) {
            fast_dispatch_table_lookup_in = code.getCurr<FastDispatchEntry& (*)(u64, FastDispatchEntry*)>();
        } else {
            fast_dispatch_table_lookup = code.getCurr<FastDispatchEntry& (*)(u64)>();
            code.mov(code.ABI_PARAM2, u64(fast_dispatch_table.get()));
        }
        const void* const lookup_begin = code.getCurr<const void*>();
        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.crc32(code.ABI_PARAM1, code.ABI_PARAM2);
        }
        code.and_(code.ABI_PARAM1.cvt32(), fast_dispatch_table_mask);
        code.lea(code.ABI_RETURN, code.ptr[code.ABI_PARAM2 + code.ABI_PARAM1]);
        code.ret();
        if (state_refs != 0) {
            PerfMapRegister(lookup_begin, code.getCurr(), "a64_fast_dispatch_table_lookup");
        } else {
            PerfMapRegister(fast_dispatch_table_lookup, code.getCurr(), "a64_fast_dispatch_table_lookup");
        }
    }

    // Fritchii: FRITCHII_JIT_INDIRECT_CACHE's shared parts (the sites are in EmitTerminalImpl).
    // Each ends in the fast dispatch handler right after its descriptor calculation, so what a
    // site's guest code reaches is decided by the same table and lookup as before.
    if (indirect_cache_mode == 1) {
        // Dry, rax = the site's slot: count a target equal to the site's last, then remember it.
        const auto count_same_target = [this](IndirectCounter runs, IndirectCounter same) {
            Xbyak::Label differs;
            code.MovCoreRef(r8, CoreRef::IndirectCounters, u64(indirect_counters.data()));
            code.inc(qword[r8 + runs * sizeof(u64)]);
            code.cmp(r9, qword[rax + offsetof(FastDispatchEntry, location_descriptor)]);
            code.jne(differs);
            code.inc(qword[r8 + same * sizeof(u64)]);
            code.L(differs);
            code.mov(qword[rax + offsetof(FastDispatchEntry, location_descriptor)], r9);
        };

        code.align();
        terminal_handler_indirect_dry = code.getCurr<const void*>();
        calculate_location_descriptor();
        count_same_target(IndirectRuns, IndirectSameTarget);
        code.jmp(terminal_handler_fast_dispatch_after_calc);
        PerfMapRegister(terminal_handler_indirect_dry, code.getCurr(), "a64_terminal_handler_indirect_dry");

        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            // As terminal_handler_pop_rsb_hint, counting its hits (r8 still holds the counters).
            code.align();
            terminal_handler_pop_rsb_dry = code.getCurr<const void*>();
            calculate_location_descriptor();
            count_same_target(ReturnRuns, ReturnSameTarget);
            code.mov(eax, dword[code.ABI_JIT_PTR + offsetof(A64JitState, rsb_ptr)]);
            code.sub(eax, 1);
            code.and_(eax, u32(A64JitState::RSB_PTR_MASK));
            code.mov(dword[code.ABI_JIT_PTR + offsetof(A64JitState, rsb_ptr)], eax);
            code.cmp(r9, qword[code.ABI_JIT_PTR + offsetof(A64JitState, rsb_location_descriptors) + rax * sizeof(u64)]);
            code.jne(terminal_handler_fast_dispatch_after_calc);
            code.inc(qword[r8 + ReturnRsbHits * sizeof(u64)]);
            code.mov(rax, qword[code.ABI_JIT_PTR + offsetof(A64JitState, rsb_codeptrs) + rax * sizeof(u64)]);
            code.jmp(rax);
            PerfMapRegister(terminal_handler_pop_rsb_dry, code.getCurr(), "a64_terminal_handler_pop_rsb_dry");
        }
    } else if (indirect_cache_mode >= 2) {
        // A site's slot did not match (r9 = descriptor, rax = slot): the table entry as the fast
        // dispatch handler finds it; on a table hit the slot takes it, else the handler's own
        // miss path (lookup, table refill) runs and the slot is filled at the next miss.
        code.align();
        terminal_handler_indirect_slot_miss = code.getCurr<const void*>();
        code.MovCoreRef(r8, CoreRef::IndirectCounters, u64(indirect_counters.data()));
        code.inc(qword[r8 + SlotMisses * sizeof(u64)]);
        code.MovCoreRef(r8, CoreRef::FastDispatchTable, u64(fast_dispatch_table.get()));
        code.mov(rbx, r9);
        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.crc32(rbx, r8);
        }
        code.and_(ebx, fast_dispatch_table_mask);
        code.lea(rbx, ptr[r8 + rbx]);
        code.cmp(r9, qword[rbx + offsetof(FastDispatchEntry, location_descriptor)]);
        code.jne(terminal_handler_fast_dispatch_after_calc);
        code.mov(rcx, qword[rbx + offsetof(FastDispatchEntry, code_ptr)]);
        // 4-entry polymorphic indirect cache: LRU shift [2]->[3], [1]->[2], [0]->[1], new->[0].
        constexpr size_t S = sizeof(FastDispatchEntry);
        constexpr size_t loc_off = offsetof(FastDispatchEntry, location_descriptor);
        constexpr size_t ptr_off = offsetof(FastDispatchEntry, code_ptr);
        for (int i = 2; i >= 0; --i) {
            code.mov(rdx, qword[rax + i * S + loc_off]);
            code.mov(rbx, qword[rax + i * S + ptr_off]);
            code.mov(qword[rax + (i + 1) * S + loc_off], rdx);
            code.mov(qword[rax + (i + 1) * S + ptr_off], rbx);
        }
        code.mov(qword[rax + loc_off], r9);
        code.mov(qword[rax + ptr_off], rcx);
        code.jmp(rcx);
        PerfMapRegister(terminal_handler_indirect_slot_miss, code.getCurr(), "a64_terminal_handler_indirect_slot_miss");
    }
}

void A64EmitX64::EmitPushRSB(EmitContext& ctx, IR::Inst* inst) {
    if (!conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
        return;
    }

    EmitX64::EmitPushRSB(ctx, inst);
}

void A64EmitX64::EmitA64SetCheckBit(A64EmitContext& ctx, IR::Inst* inst) {
    if (inst == ctx.fused_check_bit_set) {
        // Fused IsZero/TestBit already set host flags for the CheckBit terminal.
        ctx.host_flags_set_here = true;
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg8 to_store = ctx.reg_alloc.UseGpr(code, args[0]).cvt8();
    code.mov(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], to_store);
    if (flag_branch_mode >= 2) {
        // Fritchii (FRITCHII_JIT_FLAG_BRANCH=2): ZF = (stored byte == 0), as the CheckBit
        // terminal's cmp byte, 0 would find it.
        code.test(to_store, to_store);
        ctx.HostFlagsHoldCheckBit(EmitContext::CheckBitHostFlag::NonZeroIsTrue);
    }
}

void A64EmitX64::EmitA64GetCFlag(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, dword[code.ABI_JIT_PTR + offsetof(A64JitState, cpsr_nzcv)]);
    code.shr(result, NZCV::x64_c_flag_bit);
    code.and_(result, 1);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.ScratchGpr(code).cvt32();

    code.mov(nzcv_raw, dword[code.ABI_JIT_PTR + offsetof(A64JitState, cpsr_nzcv)]);

    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr(code).cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pext(nzcv_raw, nzcv_raw, tmp);
        code.shl(nzcv_raw, 28);
    } else {
        code.and_(nzcv_raw, NZCV::x64_mask);
        code.imul(nzcv_raw, nzcv_raw, NZCV::from_x64_multiplier);
        code.and_(nzcv_raw, NZCV::arm_mask);
    }

    ctx.reg_alloc.DefineValue(code, inst, nzcv_raw);
}

void A64EmitX64::EmitA64SetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.UseScratchGpr(code, args[0]).cvt32();

    code.shr(nzcv_raw, 28);
    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr(code).cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pdep(nzcv_raw, nzcv_raw, tmp);
    } else {
        code.imul(nzcv_raw, nzcv_raw, NZCV::to_x64_multiplier);
        code.and_(nzcv_raw, NZCV::x64_mask);
    }
    code.mov(dword[code.ABI_JIT_PTR + offsetof(A64JitState, cpsr_nzcv)], nzcv_raw);
}

void A64EmitX64::EmitA64SetNZCV(A64EmitContext& ctx, IR::Inst* inst) {
    if (ctx.ShouldSkipSetNZCV(inst)) {
        if (ctx.track_host_flags) {
            const IR::Value value = inst->GetArg(0);
            ctx.guest_nzcv_in_host_flags = !value.IsImmediate() && ctx.host_flags_nzcv != nullptr &&
                                           value.GetInst() == ctx.host_flags_nzcv;
            ctx.host_flags_set_here = true;
        }
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    // Fritchii (FRITCHII_JIT_FLAG_BRANCH): the guest NZCV becomes this value; it is in the host
    // flags when they hold this very value's snapshot.
    if (ctx.track_host_flags) {
        const IR::Value value = inst->GetArg(0);
        ctx.guest_nzcv_in_host_flags = !value.IsImmediate() && ctx.host_flags_nzcv != nullptr &&
                                       value.GetInst() == ctx.host_flags_nzcv;
    }
    const Xbyak::Reg32 to_store = ctx.reg_alloc.UseGpr(code, args[0]).cvt32();
    code.mov(dword[code.ABI_JIT_PTR + offsetof(A64JitState, cpsr_nzcv)], to_store);
    if (inst == ctx.terminal_set_nzcv_inst && !ctx.guest_nzcv_in_host_flags) {
        if (to_store != eax) {
            code.mov(eax, to_store);
        }
        ctx.terminal_nzcv_in_eax = true;
    }
}

void A64EmitX64::EmitA64GetW(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    EmitPinStat(size_t(reg), false);  // Fritchii (FRITCHII_JIT_PIN_STATS)

    // Fritchii (FRITCHII_JIT_PIN): zero-copy alias directly onto the pinned host register.
    if (const auto host = PinnedHost(size_t(reg))) {
        EmitPinnedReadCheck(ctx, size_t(reg), *host);
        if (inst->HasUses()) {
            ctx.reg_alloc.DefinePinnedValue(inst, *host);
        }
        return;
    }
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, dword[code.ABI_JIT_PTR + offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetX(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    EmitPinStat(size_t(reg), false);  // Fritchii (FRITCHII_JIT_PIN_STATS)

    if (const auto host = PinnedHost(size_t(reg))) {  // Fritchii (FRITCHII_JIT_PIN)
        EmitPinnedReadCheck(ctx, size_t(reg), *host);
        if (inst->HasUses()) {
            ctx.reg_alloc.DefinePinnedValue(inst, *host);
        }
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);
    code.mov(result, qword[code.ABI_JIT_PTR + offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetS(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = qword[code.ABI_JIT_PTR + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm(code);
    code.movd(result, addr);
    ctx.reg_alloc.DefineValue(code, inst, result);
    ctx.MarkXmmUpper32Zero(inst);
}

void A64EmitX64::EmitA64GetD(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = qword[code.ABI_JIT_PTR + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm(code);
    code.movq(result, addr);
    ctx.reg_alloc.DefineValue(code, inst, result);
    ctx.MarkXmmUpper64Zero(inst);
}

void A64EmitX64::EmitA64GetQ(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const size_t vec_offset = offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec);

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm(code);
    if (ctx.IsScalar32GetQ(inst)) {
        const auto addr32 = dword[code.ABI_JIT_PTR + vec_offset];
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovd(result, addr32);
        } else {
            code.movd(result, addr32);
        }
        ctx.reg_alloc.DefineValue(code, inst, result);
        ctx.MarkXmmUpper32Zero(inst);
        return;
    }
    if (ctx.IsScalar64GetQ(inst)) {
        const auto addr64 = qword[code.ABI_JIT_PTR + vec_offset];
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovq(result, addr64);
        } else {
            code.movq(result, addr64);
        }
        ctx.reg_alloc.DefineValue(code, inst, result);
        ctx.MarkXmmUpper64Zero(inst);
        return;
    }
    const auto addr = xword[code.ABI_JIT_PTR + vec_offset];
    code.movaps(result, addr);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetSP(A64EmitContext& ctx, IR::Inst* inst) {
    EmitPinStat(31, false);  // Fritchii (FRITCHII_JIT_PIN_STATS)
    if (const auto host = PinnedHost(31)) {  // Fritchii (FRITCHII_JIT_PIN)
        EmitPinnedReadCheck(ctx, 31, *host);
        if (inst->HasUses()) {
            ctx.reg_alloc.DefinePinnedValue(inst, *host);
        }
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);
    code.mov(result, qword[code.ABI_JIT_PTR + offsetof(A64JitState, sp)]);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, dword[code.ABI_JIT_PTR + offsetof(A64JitState, fpcr)]);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

static u32 GetFPSRImpl(A64JitState* jit_state) {
    return jit_state->GetFpsr();
}

void A64EmitX64::EmitA64GetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.HostCall(code, inst);
    code.mov(code.ABI_PARAM1, code.ABI_JIT_PTR);
    code.stmxcsr(code.dword[code.ABI_JIT_PTR + offsetof(A64JitState, guest_MXCSR)]);
    code.CallFunction(GetFPSRImpl);
}

void A64EmitX64::EmitA64SetW(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (ctx.ShouldSkipDirectPinSet(inst)) {
        return;
    }
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    EmitPinStat(size_t(reg), true);  // Fritchii (FRITCHII_JIT_PIN_STATS)
    const auto addr = qword[code.ABI_JIT_PTR + offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg)];
    // Fritchii (FRITCHII_JIT_PIN): the host register takes the value the qword store would
    // have (an imm32 sign extends in both, a register's low half zero extends); with
    // FRITCHII_JIT_VERIFY its copy gets it too (=1 the state block, =2 the shadow).
    if (const auto host = PinnedHost(size_t(reg))) {
        ctx.reg_alloc.PreparePinnedWrite(code, *host);
        if (args[1].IsImmediate()) {
            code.mov(host->cvt32(), args[1].GetImmediateU32());
            if (pin_verify) {
                code.mov(PinnedCopy(size_t(reg), addr), *host);
            }
        } else {
            const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[1]);
            code.mov(host->cvt32(), to_store.cvt32());
            if (pin_verify) {
                code.mov(PinnedCopy(size_t(reg), addr), *host);
            }
        }
        return;
    }
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (!args[1].IsImmediate() && !args[1].IsInXmm(ctx.reg_alloc) &&
               IsGprZeroExtended32(inst->GetArg(1).GetInst()->GetOpcode())) {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[1]);
        code.mov(addr, to_store);
    } else {
        const Xbyak::Reg32 src = ctx.reg_alloc.UseGpr(code, args[1]).cvt32();
        const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr(code);
        code.mov(tmp.cvt32(), src);
        code.mov(addr, tmp);
    }
}

void A64EmitX64::EmitA64SetX(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (ctx.ShouldSkipDirectPinSet(inst)) {
        return;
    }
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    EmitPinStat(size_t(reg), true);  // Fritchii (FRITCHII_JIT_PIN_STATS)
    const auto addr = qword[code.ABI_JIT_PTR + offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg)];
    if (const auto host = PinnedHost(size_t(reg))) {  // Fritchii (FRITCHII_JIT_PIN)
        EmitPinnedSet(ctx, size_t(reg), *host, addr, args[1]);
        return;
    }
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (args[1].IsInXmm(ctx.reg_alloc)) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[1]);
        code.mov(addr, to_store);
    }
}

// Fritchii (FRITCHII_JIT_PIN): SetX/SetSP of a pinned register. The host register takes the
// value the qword store would have (an imm32 sign extends in both); with FRITCHII_JIT_VERIFY its
// copy gets it too (=1 the state block, =2 the shadow).
void A64EmitX64::EmitPinnedSet(A64EmitContext& ctx, size_t index, Xbyak::Reg64 host, const Xbyak::Address& addr, Argument& arg) {
    ctx.reg_alloc.PreparePinnedWrite(code, host);
    if (arg.FitsInImmediateU32()) {
        code.mov(host.cvt32(), arg.GetImmediateU32());
    } else if (arg.FitsInImmediateS32()) {
        code.mov(host, u64(s64(arg.GetImmediateS32())));
    } else if (arg.IsImmediate()) {
        code.mov(host, arg.GetImmediateU64());
    } else if (arg.IsInXmm(ctx.reg_alloc)) {
        code.movq(host, ctx.reg_alloc.UseXmm(code, arg));
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, arg);
        if (to_store != host) {
            code.mov(host, to_store);
        }
    }
    if (pin_verify) {
        code.mov(PinnedCopy(index, addr), host);
    }
}

// Fritchii (FRITCHII_JIT_VERIFY=2): every pinned read compares the host register with the
// shadow, so a host register changed behind the JIT's back is caught where it is used, also when
// a pinned write follows before the next checkpoint. GetW/GetX/GetSP keep the host flags
// (PreservesHostFlags), so while FRITCHII_JIT_FLAG_BRANCH tracks them the check saves them.
void A64EmitX64::EmitPinnedReadCheck(A64EmitContext& ctx, size_t index, Xbyak::Reg64 host) {
    if (!pin_shadow) {
        return;
    }
    const auto shadow = code.qword[code.ABI_JIT_PTR + pin_shadow_offset[index]];
    if (ctx.track_host_flags) {
        code.pushfq();
    }
    Xbyak::Label same;
    code.cmp(host, shadow);
    code.je(same);
    code.inc(code.qword[code.ABI_JIT_PTR + offsetof(A64JitState, pin_read_mismatches)]);
    code.mov(host, shadow);
    code.L(same);
    code.inc(code.qword[code.ABI_JIT_PTR + offsetof(A64JitState, pin_reads_checked)]);
    if (ctx.track_host_flags) {
        code.popfq();
    }
}

void A64EmitX64::EmitA64SetS(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[code.ABI_JIT_PTR + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
    const auto arg1 = inst->GetArg(1);
    if (!arg1.IsImmediate() && !JitOptOff(JitOpt::UpperZero) && !JitOptOff(JitOpt::UzStore)) {
        const IR::Inst* src = arg1.GetInst();
        const auto op = src->GetOpcode();
        if (op == IR::Opcode::A64GetS || op == IR::Opcode::ZeroVector || ctx.IsXmmUpper32Zero(src)) {
            EmitVerifyUpperZero(ctx, to_store, 32, 1, src);
            code.movaps(addr, to_store);
            return;
        }
    }
    const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm(code);
    if (code.HasHostFeature(HostFeature::AVX)) {
        code.vinsertps(tmp, to_store, to_store, 0b00'00'1110);
        code.vmovaps(addr, tmp);
    } else {
        code.pxor(tmp, tmp);
        code.movss(tmp, to_store);
        code.movaps(addr, tmp);
    }
}

void A64EmitX64::EmitA64SetD(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[code.ABI_JIT_PTR + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const auto arg1 = inst->GetArg(1);
    if (!arg1.IsImmediate() && !JitOptOff(JitOpt::UpperZero) && !JitOptOff(JitOpt::UzStore)) {
        const IR::Inst* src = arg1.GetInst();
        const auto op = src->GetOpcode();
        if (op == IR::Opcode::VectorZeroUpper || op == IR::Opcode::ZeroExtendLongToQuad ||
            op == IR::Opcode::ZeroVector || op == IR::Opcode::A64GetS || op == IR::Opcode::A64GetD ||
            ctx.IsXmmUpper64Zero(src)) {
            const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
            EmitVerifyUpperZero(ctx, to_store, 64, 2, src);
            code.movaps(addr, to_store);
            return;
        }
    }
    if (code.HasHostFeature(HostFeature::AVX)) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
        const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm(code);
        code.vmovq(tmp, to_store);
        code.vmovaps(addr, tmp);
    } else {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseScratchXmm(code, args[1]);
        code.movq(to_store, to_store);
        code.movaps(addr, to_store);
    }
}

void A64EmitX64::EmitA64SetQ(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[code.ABI_JIT_PTR + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
    code.movaps(addr, to_store);
}

void A64EmitX64::EmitA64SetSP(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    EmitPinStat(31, true);  // Fritchii (FRITCHII_JIT_PIN_STATS)
    const auto addr = qword[code.ABI_JIT_PTR + offsetof(A64JitState, sp)];
    if (const auto host = PinnedHost(31)) {  // Fritchii (FRITCHII_JIT_PIN)
        EmitPinnedSet(ctx, 31, *host, addr, args[0]);
        return;
    }
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm(ctx.reg_alloc)) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[0]);
        code.mov(addr, to_store);
    }
}

static void SetFPCRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpcr(value);
}

void A64EmitX64::EmitA64SetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(code, nullptr, {}, args[0]);
    code.mov(code.ABI_PARAM1, code.ABI_JIT_PTR);
    code.CallFunction(SetFPCRImpl);
    code.ldmxcsr(code.dword[code.ABI_JIT_PTR + offsetof(A64JitState, guest_MXCSR)]);
}

static void SetFPSRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpsr(value);
}

void A64EmitX64::EmitA64SetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(code, nullptr, {}, args[0]);
    code.mov(code.ABI_PARAM1, code.ABI_JIT_PTR);
    code.CallFunction(SetFPSRImpl);
    code.ldmxcsr(code.dword[code.ABI_JIT_PTR + offsetof(A64JitState, guest_MXCSR)]);
}

void A64EmitX64::EmitA64SetPC(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const auto addr = qword[code.ABI_JIT_PTR + offsetof(A64JitState, pc)];
    if (inst == ctx.terminal_set_pc_inst) {
        if (args[0].IsImmediate()) {
            code.mov(r9, args[0].GetImmediateU64());
            code.mov(addr, r9);
        } else if (args[0].IsInXmm(ctx.reg_alloc)) {
            const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[0]);
            code.movq(r9, to_store);
            code.mov(addr, r9);
        } else {
            const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[0]);
            code.mov(addr, to_store);
            if (to_store != r9) {
                code.mov(r9, to_store);
            }
        }
        ctx.terminal_pc_in_r9 = true;
        return;
    }
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm(ctx.reg_alloc)) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[0]);
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64CallSupervisor(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.HostCall(code, nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const u32 imm = args[0].GetImmediateU32();
    Devirtualize<&A64::UserCallbacks::CallSVC>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], imm);
    });
    // The kernel would have to execute ERET to get here, which would clear exclusive state.
    code.mov(code.byte[code.ABI_JIT_PTR + offsetof(A64JitState, exclusive_state)], u8(0));
}

void A64EmitX64::EmitA64ExceptionRaised(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.HostCall(code, nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate() && args[1].IsImmediate());
    const u64 pc = args[0].GetImmediateU64();
    const u64 exception = args[1].GetImmediateU64();
    Devirtualize<&A64::UserCallbacks::ExceptionRaised>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], pc);
        code.mov(param[1], exception);
    });
}

void A64EmitX64::EmitA64DataCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(code, nullptr, {}, args[1], args[2]);
    Devirtualize<&A64::UserCallbacks::DataCacheOperationRaised>(conf.callbacks).EmitCall(code);
    EmitCheckMemoryAbort(ctx, inst);
}

void A64EmitX64::EmitA64InstructionCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(code, nullptr, {}, args[0], args[1]);
    Devirtualize<&A64::UserCallbacks::InstructionCacheOperationRaised>(conf.callbacks).EmitCall(code);
    Xbyak::Label skip;
    code.test(dword[code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)],
              static_cast<u32>(HaltReason::MemoryAbort) | static_cast<u32>(HaltReason::UserDefined4));
    code.jz(skip, code.T_NEAR);
    code.ForceReturnFromRunCode();
    code.L(skip);
}

void A64EmitX64::EmitA64DataSynchronizationBarrier(A64EmitContext&, IR::Inst*) {
    code.mfence();
    code.lfence();
}

void A64EmitX64::EmitA64DataMemoryBarrier(A64EmitContext&, IR::Inst*) {
    code.mfence();
}

void A64EmitX64::EmitA64InstructionSynchronizationBarrier(A64EmitContext& ctx, IR::Inst*) {
    if (!conf.hook_isb) {
        return;
    }

    ctx.reg_alloc.HostCall(code, nullptr);
    Devirtualize<&A64::UserCallbacks::InstructionSynchronizationBarrierRaised>(conf.callbacks).EmitCall(code);
}

void A64EmitX64::EmitA64GetCNTFRQ(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, conf.cntfrq_el0);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::GenCntpctFallback() {
    if (!conf.wall_clock_cntpct || conf.inline_cntpct_factor == nullptr) {
        return;
    }
    code.align();
    cntpct_fallback = code.getCurr();
    ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLoc::RDX);
    Devirtualize<&A64::UserCallbacks::GetCNTPCT>(conf.callbacks).EmitCall(code);
    code.mov(rdx, rax);
    ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLoc::RDX);
    code.ret();
    PerfMapRegister(cntpct_fallback, code.getCurr(), "a64_cntpct_fallback");
}

void A64EmitX64::EmitA64GetCNTPCT(A64EmitContext& ctx, IR::Inst* inst) {
    if (cntpct_fallback != nullptr) {
        // Inline CNTPCT: MultiplyHigh(RDTSC(), factor) with optional lfence (guest_counter_read=fenced).
        // The factor is read at run time so a changed CPU clock or core speed sync (factor 0) falls back.
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
        const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
        const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr(code);
        const SharedLabel fallback = ctx.GenSharedLabel();
        const SharedLabel done = ctx.GenSharedLabel();
        if (conf.inline_cntpct_fenced) {
            code.lfence();
            code.rdtsc();
            code.lfence();
        } else {
            code.rdtsc();
        }
        code.shl(rdx, 32);
        code.or_(rax, rdx);
        code.mov(tmp, reinterpret_cast<u64>(conf.inline_cntpct_factor));
        code.mov(tmp, qword[tmp]);
        code.test(tmp, tmp);
        code.jz(*fallback, code.T_NEAR);
        code.mul(tmp);  // rdx:rax = tsc * factor; the counter is rdx
        if (conf.inline_cntpct_last != nullptr) {
            // Polling pause: two reads within spin_ticks pause twice to yield SMT resources.
            Xbyak::Label no_pause;
            code.MovCoreRef(tmp, CoreRef::CntpctLast, reinterpret_cast<u64>(conf.inline_cntpct_last));
            code.mov(rax, rdx);
            code.sub(rax, qword[tmp]);
            code.cmp(rax, static_cast<u32>(conf.inline_cntpct_spin_ticks & 0x7fffffff));
            code.jae(no_pause);
            code.pause();
            code.pause();
            code.L(no_pause);
            code.mov(qword[tmp], rdx);
        }
        code.L(*done);
        ctx.deferred_emits.emplace_back([this, fallback, done] {
            code.L(*fallback);
            code.call(cntpct_fallback);
            code.jmp(*done, code.T_NEAR);
        });
        ctx.reg_alloc.DefineValue(code, inst, result);
        return;
    }
    ctx.reg_alloc.HostCall(code, inst);
    if (!conf.wall_clock_cntpct) {
        code.UpdateTicks();
    }
    Devirtualize<&A64::UserCallbacks::GetCNTPCT>(conf.callbacks).EmitCall(code);
}

void A64EmitX64::EmitA64GetCTR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, conf.ctr_el0);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetDCZID(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, conf.dczid_el0);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);
    if (conf.tpidr_el0) {
        code.MovCoreRef(result, CoreRef::Tpidr, u64(conf.tpidr_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetTPIDRRO(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);
    if (conf.tpidrro_el0) {
        code.MovCoreRef(result, CoreRef::Tpidrro, u64(conf.tpidrro_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64SetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg64 value = ctx.reg_alloc.UseGpr(code, args[0]);
    const Xbyak::Reg64 addr = ctx.reg_alloc.ScratchGpr(code);
    if (conf.tpidr_el0) {
        code.MovCoreRef(addr, CoreRef::Tpidr, u64(conf.tpidr_el0));
        code.mov(qword[addr], value);
    }
}

std::string A64EmitX64::LocationDescriptorToFriendlyName(const IR::LocationDescriptor& ir_descriptor) const {
    const A64::LocationDescriptor descriptor{ir_descriptor};
    return fmt::format("a64_{:016X}_fpcr{:08X}",
                       descriptor.PC(),
                       descriptor.FPCR().Value());
}

namespace {
/// Fritchii (FRITCHII_JIT_CHAIN): the leaf is a direct link to `location`.
bool LeafLinksTo(const IR::Term::LeafTerminal& leaf, const IR::LocationDescriptor& location) {
    if (const auto x = std::get_if<IR::Term::LinkBlock>(&leaf)) {
        return x->next == location;
    }
    if (const auto x = std::get_if<IR::Term::LinkBlockFast>(&leaf)) {
        return x->next == location;
    }
    return false;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::ReturnToDispatch, IR::LocationDescriptor, bool) {
    e.code.ReturnFromRunCode();
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    // Used for patches and linking
    if (e.conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step) {
        if (e.compact_links || e.backward_halt_checks) {
            // Fritchii (FRITCHII_JIT_CHAIN; never with cycle counting).
            e.EmitFritchiiLink(terminal.next, initial_location, true);
            return true;
        }
        if (e.conf.enable_cycle_counting) {
            // Check halt_reason before taking the linked block so UserDefined1..4 are never masked (`[D5]`).
            Xbyak::Label force_exit;
            e.code.cmp(dword[e.code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)], 0);
            e.code.jne(force_exit);
            e.code.cmp(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 0);
            e.AddPatchLocation(terminal.next, EmitX64::PatchKind::Jg);
            if (const auto next_bb = e.GetBasicBlock(terminal.next)) {
                e.EmitPatchJg(terminal.next, next_bb->entrypoint);
            } else {
                e.EmitPatchJg(terminal.next);
            }
            e.code.L(force_exit);
        } else {
            e.code.cmp(dword[e.code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)], 0);
            e.AddPatchLocation(terminal.next, EmitX64::PatchKind::Jz);
            if (const auto next_bb = e.GetBasicBlock(terminal.next)) {
                e.EmitPatchJz(terminal.next, next_bb->entrypoint);
            } else {
                e.EmitPatchJz(terminal.next);
            }
        }
        e.code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        e.code.mov(qword[e.code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
        e.code.ForceReturnFromRunCode();
    } else {
        e.code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        e.code.mov(qword[e.code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
        e.code.ReturnFromRunCode();
    }
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    // Under cycle counting, check halt_reason and cycle budget so tight `B loop` blocks cannot
    // spin past the budget or mask PAUSE/STOP (`[D5]`).
    if (e.conf.enable_cycle_counting) {
        return EmitTerminalImpl(e, IR::Term::LinkBlock{terminal.next}, initial_location, is_single_step);
    }
    if (e.conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step && (e.compact_links || e.backward_halt_checks)) {
        // Fritchii (FRITCHII_JIT_CHAIN).
        e.EmitFritchiiLink(terminal.next, initial_location, false);
    } else if (e.conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step) {
        e.AddPatchLocation(terminal.next, EmitX64::PatchKind::Jmp);
        if (auto next_bb = e.GetBasicBlock(terminal.next)) {
            e.EmitPatchJmp(terminal.next, next_bb->entrypoint);
        } else {
            e.EmitPatchJmp(terminal.next);
        }
    } else {
        e.code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        e.code.mov(qword[e.code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
        e.code.ReturnFromRunCode();
    }
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::PopRSBHint, IR::LocationDescriptor, bool is_single_step) {
    if (e.conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) && !is_single_step) {
        if (e.backward_halt_checks) {
            // FRITCHII_JIT_CHAIN=2: a return may go back (the pc is already stored).
            e.code.cmp(dword[e.code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)], 0);
            e.code.jne(e.code.GetForceReturnFromRunCodeAddress());
        }
        if (e.indirect_cache_mode == 1 && e.terminal_handler_pop_rsb_dry != nullptr) {
            // FRITCHII_JIT_INDIRECT_CACHE=1: the dry handler counts this site's targets.
            if (auto* const slot = e.AllocateIndirectSlot()) {
                e.EmitIndirectSlotAddress(rax, slot);
                e.code.jmp(e.terminal_handler_pop_rsb_dry);
                return true;
            }
        } else if (e.indirect_cache_mode != 1 && !JitOptOff(JitOpt::InlineRsb)) {
            // Per-site inline RSB pop: gives each RET its own indirect jump RIP for hardware BTB/ITTAGE
            // prediction, and reuses PC already in r9 + compile-time known FPCR.
            e.EmitCalculateLocationDescriptor(e.terminal_known_fpcr, e.terminal_pc_in_r9);
            e.code.mov(eax, dword[e.code.ABI_JIT_PTR + offsetof(A64JitState, rsb_ptr)]);
            e.code.sub(eax, 1);
            e.code.and_(eax, u32(A64JitState::RSB_PTR_MASK));
            e.code.mov(dword[e.code.ABI_JIT_PTR + offsetof(A64JitState, rsb_ptr)], eax);
            e.code.cmp(r9, qword[e.code.ABI_JIT_PTR + offsetof(A64JitState, rsb_location_descriptors) + rax * sizeof(u64)]);
            if (e.conf.HasOptimization(OptimizationFlag::FastDispatch)) {
                e.code.jne(e.terminal_handler_fast_dispatch_after_calc);
            } else {
                e.code.jne(e.code.GetReturnFromRunCodeAddress());
            }
            e.code.jmp(ptr[e.code.ABI_JIT_PTR + offsetof(A64JitState, rsb_codeptrs) + rax * sizeof(u64)]);
            return true;
        }
        e.code.jmp(e.terminal_handler_pop_rsb_hint);
    } else {
        e.code.ReturnFromRunCode();
    }
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::FastDispatchHint, IR::LocationDescriptor, bool is_single_step) {
    if (!e.conf.HasOptimization(OptimizationFlag::FastDispatch) || is_single_step) {
        e.code.ReturnFromRunCode();
        return true;
    }
    if (e.backward_halt_checks) {
        // FRITCHII_JIT_CHAIN=2: an indirect branch may go back (the pc is already stored).
        e.code.cmp(dword[e.code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)], 0);
        e.code.jne(e.code.GetForceReturnFromRunCodeAddress());
    }
    if (e.indirect_cache_mode != 0) {
        const size_t slot_count = e.indirect_cache_mode >= 2 ? 4u : 1u;
        if (auto* const slot = e.AllocateIndirectSlots(slot_count)) {
            if (e.indirect_cache_mode == 1) {
                // FRITCHII_JIT_INDIRECT_CACHE=1: the dry handler counts this site's targets.
                e.EmitIndirectSlotAddress(rax, slot);
                e.code.jmp(e.terminal_handler_indirect_dry);
                return true;
            }
            // FRITCHII_JIT_INDIRECT_CACHE>=2: 4-entry (1 cache line = 64B) polymorphic inline cache.
            // Slot 0 hits with zero extra instructions; slots 1..3 catch 2-to-4-target virtual calls.
            constexpr size_t S = sizeof(A64EmitX64::FastDispatchEntry);
            constexpr size_t loc_off = offsetof(A64EmitX64::FastDispatchEntry, location_descriptor);
            constexpr size_t ptr_off = offsetof(A64EmitX64::FastDispatchEntry, code_ptr);
            Xbyak::Label check_slot1, check_slot2, check_slot3, miss;
            e.EmitCalculateLocationDescriptor(e.terminal_known_fpcr, e.terminal_pc_in_r9);
            if (e.state_refs != 0) {
                const u32 disp = e.IndirectSlotOffset(slot);
                e.code.mov(rax, qword[e.code.ABI_JIT_PTR + e.code.CoreRefOffset(CoreRef::IndirectSlots)]);
                e.code.cmp(r9, qword[rax + disp + 0 * S + loc_off]);
                e.code.jne(check_slot1);
                e.code.jmp(ptr[rax + disp + 0 * S + ptr_off]);
                e.code.L(check_slot1);
                e.code.cmp(r9, qword[rax + disp + 1 * S + loc_off]);
                e.code.jne(check_slot2);
                e.code.jmp(ptr[rax + disp + 1 * S + ptr_off]);
                e.code.L(check_slot2);
                e.code.cmp(r9, qword[rax + disp + 2 * S + loc_off]);
                e.code.jne(check_slot3);
                e.code.jmp(ptr[rax + disp + 2 * S + ptr_off]);
                e.code.L(check_slot3);
                e.code.cmp(r9, qword[rax + disp + 3 * S + loc_off]);
                e.code.jne(miss);
                e.code.jmp(ptr[rax + disp + 3 * S + ptr_off]);
                e.code.L(miss);
                e.code.lea(rax, ptr[rax + disp]);
                e.code.jmp(e.terminal_handler_indirect_slot_miss);
                return true;
            }
            e.code.mov(rax, u64(slot));
            e.code.cmp(r9, qword[rax + 0 * S + loc_off]);
            e.code.jne(check_slot1);
            e.code.jmp(ptr[rax + 0 * S + ptr_off]);
            e.code.L(check_slot1);
            e.code.cmp(r9, qword[rax + 1 * S + loc_off]);
            e.code.jne(check_slot2);
            e.code.jmp(ptr[rax + 1 * S + ptr_off]);
            e.code.L(check_slot2);
            e.code.cmp(r9, qword[rax + 2 * S + loc_off]);
            e.code.jne(check_slot3);
            e.code.jmp(ptr[rax + 2 * S + ptr_off]);
            e.code.L(check_slot3);
            e.code.cmp(r9, qword[rax + 3 * S + loc_off]);
            e.code.jne(miss);
            e.code.jmp(ptr[rax + 3 * S + ptr_off]);
            e.code.L(miss);
            e.code.jmp(e.terminal_handler_indirect_slot_miss);
            return true;
        }
    }
    e.code.jmp(e.terminal_handler_fast_dispatch_hint);
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    const auto emit_cond = [&](IR::Cond cond) {
        if (!e.terminal_nzcv_in_host_flags) {
            return e.terminal_nzcv_in_eax ? e.EmitCondFromEax(cond) : e.EmitCond(cond);
        }
        return e.terminal_flags_are_ucomis ? e.EmitCondFromUcomisFlags(cond) : e.EmitCondFromHostFlags(cond);
    };
    switch (terminal.if_) {
    case IR::Cond::AL:
    case IR::Cond::NV:
        e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
        break;
    default:
        // Fritchii (FRITCHII_JIT_FLAG_BRANCH): no reload when the host flags hold the NZCV.
        if (e.chain_successors && !is_single_step && LeafLinksTo(terminal.else_, e.current_end_location) &&
            !LeafLinksTo(terminal.then_, e.current_end_location)) {
            // FRITCHII_JIT_CHAIN=1: the fall-through leaf last, so it can be chained (the
            // inverted condition; the halt checks are inside the leaves, after the jump).
            const IR::Cond inverted = IR::Cond(u32(terminal.if_) ^ 1);
            Xbyak::Label fail = emit_cond(inverted);
            e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
            e.code.L(fail);
            e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
            break;
        }
        Xbyak::Label pass = emit_cond(terminal.if_);
        e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
        e.code.L(pass);
        e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
        break;
    }
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    using FlagKind = EmitContext::CheckBitHostFlag;
    const FlagKind flag_kind = e.terminal_check_bit_host_flag;
    if (flag_kind == FlagKind::None) {
        e.code.cmp(e.code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], u8(0));
    }
    if (e.chain_successors && !is_single_step && LeafLinksTo(terminal.then_, e.current_end_location) &&
        !LeafLinksTo(terminal.else_, e.current_end_location)) {
        // FRITCHII_JIT_CHAIN=1: the fall-through leaf last, so it can be chained.
        Xbyak::Label pass;
        if (flag_kind == FlagKind::ZeroIsTrue) {
            e.code.jz(pass);
        } else if (flag_kind == FlagKind::CarryIsTrue) {
            e.code.jc(pass);
        } else {
            e.code.jnz(pass);
        }
        e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
        e.code.L(pass);
        e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
        return true;
    }
    Xbyak::Label fail;
    if (flag_kind == FlagKind::ZeroIsTrue) {
        e.code.jnz(fail);
    } else if (flag_kind == FlagKind::CarryIsTrue) {
        e.code.jnc(fail);
    } else {
        e.code.jz(fail);
    }
    e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
    e.code.L(fail);
    // Distinguish internal LSE CAS/LDADD retry (`terminal.is_lse_retry`) from architectural
    // conditional self-branches (`CBNZ`/`TBZ` to `.`) under Step(): retry in-place while no
    // non-Step halt is armed (`[D7]` / `[B1]`).
    if (is_single_step && terminal.is_lse_retry && e.current_block_entrypoint != nullptr) {
        const auto* then_link = std::get_if<IR::Term::LinkBlock>(&terminal.then_);
        const auto* else_link = std::get_if<IR::Term::LinkBlock>(&terminal.else_);
        const u64 initial_pc = A64::LocationDescriptor{initial_location}.PC();
        if (then_link && else_link &&
            A64::LocationDescriptor{else_link->next}.PC() == initial_pc &&
            A64::LocationDescriptor{then_link->next}.PC() == initial_pc + 4) {
            Xbyak::Label abort_retry;
            e.code.test(dword[e.code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)],
                        ~static_cast<u32>(HaltReason::Step));
            e.code.jnz(abort_retry);
            if (e.conf.enable_cycle_counting) {
                e.code.mov(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 1);
            }
            e.code.jmp(e.current_block_entrypoint);
            e.code.L(abort_retry);
            e.code.mov(rax, initial_pc);
            e.code.mov(qword[e.code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
            e.code.lock();
            e.code.and_(dword[e.code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)],
                        ~static_cast<u32>(HaltReason::Step));
            e.code.ForceReturnFromRunCode();
            return true;
        }
    }
    e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    e.code.cmp(dword[e.code.ABI_JIT_PTR + offsetof(A64JitState, halt_reason)], 0);
    e.code.jne(e.code.GetForceReturnFromRunCodeAddress());
    e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
    return true;
}

}

bool A64EmitX64::EmitLeafTerminal(IR::Term::LeafTerminal const& terminal, IR::LocationDescriptor initial_location, bool is_single_step) noexcept {
    if (auto const x = std::get_if<IR::Term::ReturnToDispatch>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::LinkBlock>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::LinkBlockFast>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::PopRSBHint>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::FastDispatchHint>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    UNREACHABLE();
}

bool A64EmitX64::EmitTerminal(IR::Term::Terminal const& terminal, IR::LocationDescriptor initial_location, bool is_single_step) noexcept {
    if (auto const x = std::get_if<IR::Term::LeafTerminal>(&terminal))
        return EmitLeafTerminal(*x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::If>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::CheckBit>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::CheckHalt>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    UNREACHABLE();
}

void A64EmitX64::EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jg(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
        code.jg(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jz(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
        code.jz(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const CodePtr patch_location = code.getCurr();
    if (compact_links) {
        // Fritchii (FRITCHII_JIT_CHAIN): one 5-byte slot; falls through when the block follows.
        // FRITCHII_JIT_SHARED: always a jump (jmp +0 for the block behind), as a nop cannot be
        // turned into a jump by one atomic store while another core runs it.
        if (target_code_ptr == static_cast<const u8*>(patch_location) + 5 && !shared_code) {
            code.nop(5);
        } else if (target_code_ptr) {
            code.jmp(target_code_ptr, code.T_NEAR);
        } else {
            const auto stub = link_stubs.find(target_desc.Value());
            ASSERT(stub != link_stubs.end());
            code.jmp(stub->second, code.T_NEAR);
        }
        code.EnsurePatchLocationSize(patch_location, 5);
        return;
    }
    if (target_code_ptr) {
        code.jmp(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[code.ABI_JIT_PTR + offsetof(A64JitState, pc)], rax);
        code.jmp(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 22);
}

void A64EmitX64::EmitPatchMovRcx(CodePtr target_code_ptr) {
    if (!target_code_ptr) {
        target_code_ptr = code.GetReturnFromRunCodeAddress();
    }
    const CodePtr patch_location = code.getCurr();
    if (shared_code) {
        // Fritchii (FRITCHII_JIT_SHARED): always the 10-byte form (Xbyak picks a shorter one for
        // small values), so the immediate is the one field a patch rewrites.
        code.db(0x48);
        code.db(0xB9);
        code.dq(u64(target_code_ptr));
        return;
    }
    code.mov(code.rcx, u64(target_code_ptr));
    code.EnsurePatchLocationSize(patch_location, 10);
}

void A64EmitX64::ForgetDispatchTarget(const IR::LocationDescriptor& location) {
    if (!conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        return;
    }
    if (fast_dispatch_table_lookup_in != nullptr) {
        (*fast_dispatch_table_lookup_in)(location.Value(), fast_dispatch_table.get()) = {};
    } else {
        (*fast_dispatch_table_lookup)(location.Value()) = {};
    }
}

::Common::unordered_set<IR::LocationDescriptor> A64EmitX64::RemovedTogether(const IR::LocationDescriptor& location) {
    const A64::LocationDescriptor block{location};
    if (block.Kind() != A64::BlockKind::ByteCopyWide && block.Kind() != A64::BlockKind::ByteCopyNarrow) {
        return {location};
    }
    return {block.SetKind(A64::BlockKind::Normal), block.SetKind(A64::BlockKind::ByteCopyWide), block.SetKind(A64::BlockKind::ByteCopyNarrow)};
}

void A64EmitX64::Unpatch(const IR::LocationDescriptor& location) {
    EmitX64::Unpatch(location);
    if (shared_code) {
        // Fritchii (FRITCHII_JIT_SHARED): the dispatch tables and slots belong to the cores, which
        // drop the block at their next entry (SharedCode's removal log).
        return;
    }
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.DisableWriting();
        ForgetDispatchTarget(location);
        code.EnableWriting();
    }
    // Fritchii (FRITCHII_JIT_INDIRECT_CACHE): a block removed outside a range invalidation (the
    // fastmem fault handler's recompile, emit_x64_memory.cpp.inc) may sit in a slot; the slots all
    // go, as the table entry did.
    if (!indirect_bulk_invalidation) {
        ClearIndirectSlots(false);
    }
}

}  // namespace Dynarmic::Backend::X64
