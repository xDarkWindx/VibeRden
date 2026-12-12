// SPDX-License-Identifier: GPL-3.0-or-later

#if defined(_MSC_VER)
#include "viberden_dynarmic_v1.h"
#define VIBERDEN_API
#pragma comment(linker, "/export:viberden_dynarmic_abi_info")
#pragma comment(linker, "/export:viberden_dynarmic_opt_bit_by_name")
#pragma comment(linker, "/export:viberden_dynarmic_monitor_create")
#pragma comment(linker, "/export:viberden_dynarmic_monitor_destroy")
#pragma comment(linker, "/export:viberden_dynarmic_monitor_clear")
#pragma comment(linker, "/export:viberden_dynarmic_monitor_clear_processor")
#pragma comment(linker, "/export:viberden_dynarmic_create")
#pragma comment(linker, "/export:viberden_dynarmic_destroy")
#pragma comment(linker, "/export:viberden_dynarmic_run")
#pragma comment(linker, "/export:viberden_dynarmic_step")
#pragma comment(linker, "/export:viberden_dynarmic_halt_execution")
#pragma comment(linker, "/export:viberden_dynarmic_clear_halt")
#pragma comment(linker, "/export:viberden_dynarmic_get_context")
#pragma comment(linker, "/export:viberden_dynarmic_set_context")
#pragma comment(linker, "/export:viberden_dynarmic_set_tpidrro_el0")
#pragma comment(linker, "/export:viberden_dynarmic_invalidate_cache_range")
#pragma comment(linker, "/export:viberden_dynarmic_clear_cache")
#pragma comment(linker, "/export:viberden_dynarmic_clear_exclusive_state")
#else
#pragma GCC visibility push(default)
#include "viberden_dynarmic_v1.h"
#pragma GCC visibility pop
#define VIBERDEN_API __attribute__((visibility("default")))
#endif

#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>

#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/interface/optimization_flags.h"

#ifndef VIBERDEN_BRIDGE_CXX_COMPILER
#define VIBERDEN_BRIDGE_CXX_COMPILER "unknown"
#endif

namespace {

constexpr uint64_t kSupportedJitOffMask = 0x1FULL;
constexpr uint32_t kBaseSupportedConfigFlags =
    VIBERDEN_CFG_ALL_KNOWN & ~VIBERDEN_CFG_ALLOW_UNSAFE_OPTIMIZATIONS;

constexpr uint8_t kPriorityPanic = 6;
constexpr uint8_t kPriorityBackendError = 5;
constexpr uint8_t kPriorityMemoryFault = 4;
constexpr uint8_t kPrioritySyncTrap = 3;

struct PendingHaltRecord {
    bool active = false;
    bool needs_post_run_pc = false;
    uint8_t priority = 0;
    ViberdenHaltInfo info{};

    void Reset() noexcept {
        active = false;
        needs_post_run_pc = false;
        priority = 0;
        std::memset(&info, 0, sizeof(info));
    }

    void Record(uint8_t new_priority, const ViberdenHaltInfo& new_info, bool post_run_pc = false) noexcept {
        if (!active || new_priority > priority) {
            active = true;
            needs_post_run_pc = post_run_pc;
            priority = new_priority;
            info = new_info;
        }
    }
};

uint32_t MapDataCacheOp(Dynarmic::A64::DataCacheOperation op) noexcept {
    using Op = Dynarmic::A64::DataCacheOperation;
    switch (op) {
    case Op::CleanAndInvalidateBySetWay:
        return VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_SET_WAY;
    case Op::CleanAndInvalidateByVAToPoC:
        return VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_VA_TO_POC;
    case Op::CleanBySetWay:
        return VIBERDEN_DC_CLEAN_BY_SET_WAY;
    case Op::CleanByVAToPoC:
        return VIBERDEN_DC_CLEAN_BY_VA_TO_POC;
    case Op::CleanByVAToPoU:
        return VIBERDEN_DC_CLEAN_BY_VA_TO_POU;
    case Op::CleanByVAToPoP:
        return VIBERDEN_DC_CLEAN_BY_VA_TO_POP;
    case Op::InvalidateBySetWay:
        return VIBERDEN_DC_INVALIDATE_BY_SET_WAY;
    case Op::InvalidateByVAToPoC:
        return VIBERDEN_DC_INVALIDATE_BY_VA_TO_POC;
    case Op::ZeroByVA:
        return VIBERDEN_DC_ZERO_BY_VA;
    }
    return 0;
}

uint32_t MapInstructionCacheOp(Dynarmic::A64::InstructionCacheOperation op) noexcept {
    using Op = Dynarmic::A64::InstructionCacheOperation;
    switch (op) {
    case Op::InvalidateByVAToPoU:
        return VIBERDEN_IC_INVALIDATE_BY_VA_TO_POU;
    case Op::InvalidateAllToPoU:
        return VIBERDEN_IC_INVALIDATE_ALL_TO_POU;
    case Op::InvalidateAllToPoUInnerSharable:
        return VIBERDEN_IC_INVALIDATE_ALL_TO_POU_INNER_SHAREABLE;
    }
    return 0;
}

ViberdenHaltInfo MakeMemoryFaultInfo(uint64_t fault_pc, const ViberdenMemoryFaultOut& fault) noexcept {
    ViberdenHaltInfo info{};
    info.kind = VIBERDEN_HALT_MEMORY_FAULT;
    info.fault_pc = fault_pc;
    info.fault_addr = fault.addr;
    info.fault_size = fault.size;
    info.memory_access = fault.access;
    info.memory_fault_kind = fault.kind;
    return info;
}

ViberdenHaltInfo MakeInternalFaultInfo(uint32_t internal_kind) noexcept {
    ViberdenHaltInfo info{};
    info.kind = VIBERDEN_HALT_INTERNAL_FAULT;
    info.internal_fault_kind = internal_kind;
    return info;
}

bool ValidateCallbacksNonNull(const ViberdenDynarmicCallbacks& cb) noexcept {
    return cb.memory_read_8 != nullptr && cb.memory_read_16 != nullptr &&
           cb.memory_read_32 != nullptr && cb.memory_read_64 != nullptr &&
           cb.memory_read_128 != nullptr && cb.memory_read_code != nullptr &&
           cb.memory_read_exclusive_8 != nullptr && cb.memory_read_exclusive_16 != nullptr &&
           cb.memory_read_exclusive_32 != nullptr && cb.memory_read_exclusive_64 != nullptr &&
           cb.memory_read_exclusive_128 != nullptr && cb.memory_write_8 != nullptr &&
           cb.memory_write_16 != nullptr && cb.memory_write_32 != nullptr &&
           cb.memory_write_64 != nullptr && cb.memory_write_128 != nullptr &&
           cb.memory_write_exclusive_8 != nullptr && cb.memory_write_exclusive_16 != nullptr &&
           cb.memory_write_exclusive_32 != nullptr && cb.memory_write_exclusive_64 != nullptr &&
           cb.memory_write_exclusive_128 != nullptr && cb.memory_clear_exclusive != nullptr &&
           cb.is_read_only_memory != nullptr && cb.data_cache_op != nullptr &&
           cb.instruction_cache_op != nullptr && cb.isb_raised != nullptr &&
           cb.add_ticks != nullptr && cb.get_ticks_remaining != nullptr &&
           cb.get_cntpct != nullptr;
}

}  // namespace

struct ViberdenExclusiveMonitorHandle {
    uint32_t processor_count;
    Dynarmic::ExclusiveMonitor monitor;

    explicit ViberdenExclusiveMonitorHandle(uint32_t count)
        : processor_count(count), monitor(count) {}
};

struct ViberdenDynarmicHandle final : Dynarmic::A64::UserCallbacks {
    ViberdenDynarmicCallbacks cb{};
    uint64_t tpidr_el0 = 0;
    uint64_t tpidrro_el0 = 0;
    uint64_t exclusive_expected[2]{0, 0};
    bool exclusive_armed = false;
    void* active_user_data = nullptr;
    bool executing = false;
    bool suppress_one_trap_tick = false;
    PendingHaltRecord pending_halt{};
    std::unique_ptr<Dynarmic::A64::Jit> jit;

    void ClearLocalExclusive() noexcept {
        exclusive_armed = false;
        exclusive_expected[0] = 0;
        exclusive_expected[1] = 0;
    }

    void SignalMemoryFault(const ViberdenMemoryFaultOut& fault) noexcept {
        pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(0, fault), true);
        if (jit) {
            jit->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
        }
    }

    void SignalCallbackPanic(bool with_memory_abort) noexcept {
        pending_halt.Record(kPriorityPanic, MakeInternalFaultInfo(VIBERDEN_INTERNAL_FAULT_FFI_CALLBACK_PANIC), false);
        if (jit) {
            const auto hr = with_memory_abort
                                ? (Dynarmic::HaltReason::MemoryAbort | Dynarmic::HaltReason::UserDefined4)
                                : Dynarmic::HaltReason::UserDefined4;
            jit->HaltExecution(hr);
        }
    }

    std::optional<std::uint32_t> MemoryReadCode(Dynarmic::A64::VAddr vaddr) override {
        uint32_t opcode = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_code(active_user_data, vaddr, &opcode, &fault);
        if (st == VIBERDEN_CB_OK) {
            return opcode;
        }
        if (st == VIBERDEN_CB_PANIC) {
            SignalCallbackPanic(false);
        }
        // Speculative block translation fault must NOT arm HaltExecution(MemoryAbort) (`[B7]`).
        return std::nullopt;
    }

    std::uint64_t MemoryRead(Dynarmic::A64::VAddr vaddr, std::size_t size) override {
        ViberdenMemoryFaultOut fault{};
        uint32_t st = VIBERDEN_CB_PANIC;
        uint64_t result = 0;
        switch (size) {
        case 1: {
            uint8_t v = 0;
            st = cb.memory_read_8(active_user_data, vaddr, &v, &fault);
            result = v;
            break;
        }
        case 2: {
            uint16_t v = 0;
            st = cb.memory_read_16(active_user_data, vaddr, &v, &fault);
            result = v;
            break;
        }
        case 4: {
            uint32_t v = 0;
            st = cb.memory_read_32(active_user_data, vaddr, &v, &fault);
            result = v;
            break;
        }
        case 8: {
            uint64_t v = 0;
            st = cb.memory_read_64(active_user_data, vaddr, &v, &fault);
            result = v;
            break;
        }
        default:
            pending_halt.Record(kPriorityBackendError, MakeInternalFaultInfo(VIBERDEN_INTERNAL_FAULT_BACKEND_ERROR), false);
            if (jit) {
                jit->HaltExecution(Dynarmic::HaltReason::MemoryAbort | Dynarmic::HaltReason::UserDefined4);
            }
            return 0;
        }
        if (st == VIBERDEN_CB_OK) {
            return result;
        }
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return 0;
    }

    Dynarmic::A64::Vector MemoryRead128(Dynarmic::A64::VAddr vaddr) override {
        uint64_t lo = 0;
        uint64_t hi = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_128(active_user_data, vaddr, &lo, &hi, &fault);
        if (st == VIBERDEN_CB_OK) {
            return {lo, hi};
        }
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return {0, 0};
    }

    void MemoryWrite(Dynarmic::A64::VAddr vaddr, std::uint64_t value, std::size_t size) override {
        ViberdenMemoryFaultOut fault{};
        uint32_t st = VIBERDEN_CB_PANIC;
        switch (size) {
        case 1:
            st = cb.memory_write_8(active_user_data, vaddr, static_cast<uint8_t>(value), &fault);
            break;
        case 2:
            st = cb.memory_write_16(active_user_data, vaddr, static_cast<uint16_t>(value), &fault);
            break;
        case 4:
            st = cb.memory_write_32(active_user_data, vaddr, static_cast<uint32_t>(value), &fault);
            break;
        case 8:
            st = cb.memory_write_64(active_user_data, vaddr, value, &fault);
            break;
        default:
            pending_halt.Record(kPriorityBackendError, MakeInternalFaultInfo(VIBERDEN_INTERNAL_FAULT_BACKEND_ERROR), false);
            if (jit) {
                jit->HaltExecution(Dynarmic::HaltReason::MemoryAbort | Dynarmic::HaltReason::UserDefined4);
            }
            return;
        }
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(true);
        }
    }

    void MemoryWrite128(Dynarmic::A64::VAddr vaddr, Dynarmic::A64::Vector value) override {
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_128(active_user_data, vaddr, value[0], value[1], &fault);
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(true);
        }
    }

    std::uint64_t MemoryReadOrdered(Dynarmic::A64::VAddr vaddr, std::size_t size) override {
        if (size > 1 && (vaddr & (size - 1)) != 0) {
            ViberdenMemoryFaultOut fault{};
            fault.addr = vaddr;
            fault.size = static_cast<uint64_t>(size);
            fault.access = VIBERDEN_MEM_ACCESS_READ;
            fault.kind = VIBERDEN_MEM_FAULT_ALIGNMENT;
            SignalMemoryFault(fault);
            return 0;
        }
        return MemoryRead(vaddr, size);
    }

    void MemoryWriteOrdered(Dynarmic::A64::VAddr vaddr, std::uint64_t value, std::size_t size) override {
        if (size > 1 && (vaddr & (size - 1)) != 0) {
            ViberdenMemoryFaultOut fault{};
            fault.addr = vaddr;
            fault.size = static_cast<uint64_t>(size);
            fault.access = VIBERDEN_MEM_ACCESS_WRITE;
            fault.kind = VIBERDEN_MEM_FAULT_ALIGNMENT;
            SignalMemoryFault(fault);
            return;
        }
        MemoryWrite(vaddr, value, size);
    }

    std::uint8_t MemoryReadExclusive8(Dynarmic::A64::VAddr vaddr) override {
        uint8_t v = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_exclusive_8(active_user_data, vaddr, &v, &fault);
        if (st == VIBERDEN_CB_OK) {
            exclusive_expected[0] = v;
            exclusive_expected[1] = 0;
            exclusive_armed = true;
            return v;
        }
        ClearLocalExclusive();
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return 0;
    }

    std::uint16_t MemoryReadExclusive16(Dynarmic::A64::VAddr vaddr) override {
        uint16_t v = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_exclusive_16(active_user_data, vaddr, &v, &fault);
        if (st == VIBERDEN_CB_OK) {
            exclusive_expected[0] = v;
            exclusive_expected[1] = 0;
            exclusive_armed = true;
            return v;
        }
        ClearLocalExclusive();
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return 0;
    }

    std::uint32_t MemoryReadExclusive32(Dynarmic::A64::VAddr vaddr) override {
        uint32_t v = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_exclusive_32(active_user_data, vaddr, &v, &fault);
        if (st == VIBERDEN_CB_OK) {
            exclusive_expected[0] = v;
            exclusive_expected[1] = 0;
            exclusive_armed = true;
            return v;
        }
        ClearLocalExclusive();
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return 0;
    }

    std::uint64_t MemoryReadExclusive64(Dynarmic::A64::VAddr vaddr) override {
        uint64_t v = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_exclusive_64(active_user_data, vaddr, &v, &fault);
        if (st == VIBERDEN_CB_OK) {
            exclusive_expected[0] = v;
            exclusive_expected[1] = 0;
            exclusive_armed = true;
            return v;
        }
        ClearLocalExclusive();
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return 0;
    }

    Dynarmic::A64::Vector MemoryReadExclusive128(Dynarmic::A64::VAddr vaddr) override {
        uint64_t lo = 0;
        uint64_t hi = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_exclusive_128(active_user_data, vaddr, &lo, &hi, &fault);
        if (st == VIBERDEN_CB_OK) {
            exclusive_expected[0] = lo;
            exclusive_expected[1] = hi;
            exclusive_armed = true;
            return {lo, hi};
        }
        ClearLocalExclusive();
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return {0, 0};
    }

    bool MemoryWriteExclusiveDirect8(Dynarmic::A64::VAddr vaddr, std::uint8_t value) override {
        if (!exclusive_armed) {
            return false;
        }
        const uint8_t expected = static_cast<uint8_t>(exclusive_expected[0]);
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_8(active_user_data, vaddr, value, expected, &ok, &fault);
        if (st == VIBERDEN_CB_OK) {
            return ok != 0;
        }
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return false;
    }

    bool MemoryWriteExclusiveDirect16(Dynarmic::A64::VAddr vaddr, std::uint16_t value) override {
        if (!exclusive_armed) {
            return false;
        }
        const uint16_t expected = static_cast<uint16_t>(exclusive_expected[0]);
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_16(active_user_data, vaddr, value, expected, &ok, &fault);
        if (st == VIBERDEN_CB_OK) {
            return ok != 0;
        }
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return false;
    }

    bool MemoryWriteExclusiveDirect32(Dynarmic::A64::VAddr vaddr, std::uint32_t value) override {
        if (!exclusive_armed) {
            return false;
        }
        const uint32_t expected = static_cast<uint32_t>(exclusive_expected[0]);
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_32(active_user_data, vaddr, value, expected, &ok, &fault);
        if (st == VIBERDEN_CB_OK) {
            return ok != 0;
        }
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return false;
    }

    bool MemoryWriteExclusiveDirect64(Dynarmic::A64::VAddr vaddr, std::uint64_t value) override {
        if (!exclusive_armed) {
            return false;
        }
        const uint64_t expected = exclusive_expected[0];
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_64(active_user_data, vaddr, value, expected, &ok, &fault);
        if (st == VIBERDEN_CB_OK) {
            return ok != 0;
        }
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return false;
    }

    bool MemoryWriteExclusiveDirect128(Dynarmic::A64::VAddr vaddr, Dynarmic::A64::Vector value) override {
        if (!exclusive_armed) {
            return false;
        }
        const uint64_t exp_lo = exclusive_expected[0];
        const uint64_t exp_hi = exclusive_expected[1];
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_128(
            active_user_data, vaddr, value[0], value[1], exp_lo, exp_hi, &ok, &fault);
        if (st == VIBERDEN_CB_OK) {
            return ok != 0;
        }
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else {
            SignalCallbackPanic(true);
        }
        return false;
    }

    void MemoryClearExclusive() override {
        ClearLocalExclusive();
        const uint32_t st = cb.memory_clear_exclusive(active_user_data);
        if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(false);
        }
    }

    bool IsReadOnlyMemory(Dynarmic::A64::VAddr vaddr) override {
        uint8_t is_ro = 0;
        const uint32_t st = cb.is_read_only_memory(active_user_data, vaddr, &is_ro);
        if (st == VIBERDEN_CB_OK) {
            return is_ro != 0;
        }
        SignalCallbackPanic(false);
        return false;
    }

    void CallSVC(std::uint32_t swi) override {
        ClearLocalExclusive();
        ViberdenHaltInfo info{};
        info.kind = VIBERDEN_HALT_SVC;
        info.imm16 = static_cast<uint16_t>(swi & 0xFFFFu);
        pending_halt.Record(kPrioritySyncTrap, info, false);
        if (jit) {
            jit->HaltExecution(Dynarmic::HaltReason::UserDefined2);
        }
    }

    void ExceptionRaised(Dynarmic::A64::VAddr pc, Dynarmic::A64::Exception exception) override {
        using Ex = Dynarmic::A64::Exception;
        switch (exception) {
        case Ex::WaitForInterrupt:
        case Ex::WaitForEvent:
        case Ex::SendEvent:
        case Ex::SendEventLocal:
        case Ex::Yield:
            // Architectural hint instructions are explicit no-ops when hooked (`[D4]`).
            return;
        case Ex::NoExecuteFault: {
            // Dynarmic increments block.CycleCount() for the trapping instruction in Translate()
            // (`a64_translate.cpp`); suppress that 1 extra tick in AddTicks() to match InterpA64 (`[D64]`).
            suppress_one_trap_tick = true;
            // Non-speculative re-query at the exact execution point (`[B4b]`, `[B7]`).
            uint32_t opcode = 0;
            ViberdenMemoryFaultOut fault{};
            const uint32_t st = cb.memory_read_code(active_user_data, pc, &opcode, &fault);
            if (st == VIBERDEN_CB_FAULT) {
                pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(pc, fault), false);
                if (jit) {
                    jit->HaltExecution(Dynarmic::HaltReason::UserDefined3);
                }
            } else if (st == VIBERDEN_CB_PANIC) {
                SignalCallbackPanic(false);
            } else {
                // Page became executable without cache invalidation: fail closed (`[B4b]`).
                pending_halt.Record(
                    kPriorityBackendError,
                    MakeInternalFaultInfo(VIBERDEN_INTERNAL_FAULT_INVALID_STATE),
                    false);
                if (jit) {
                    jit->HaltExecution(Dynarmic::HaltReason::UserDefined4);
                }
            }
            return;
        }
        case Ex::PcAlignmentFault: {
            ViberdenMemoryFaultOut fault{};
            fault.addr = pc;
            fault.size = 4;
            fault.access = VIBERDEN_MEM_ACCESS_EXECUTE;
            fault.kind = VIBERDEN_MEM_FAULT_ALIGNMENT;
            pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(pc, fault), false);
            if (jit) {
                jit->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
            }
            return;
        }
        case Ex::InvalidPc: {
            ViberdenMemoryFaultOut fault{};
            fault.addr = pc;
            fault.size = 4;
            fault.access = VIBERDEN_MEM_ACCESS_EXECUTE;
            fault.kind = VIBERDEN_MEM_FAULT_UNMAPPED;
            pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(pc, fault), false);
            if (jit) {
                jit->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
            }
            return;
        }
        case Ex::Breakpoint:
        case Ex::UnallocatedEncoding:
        case Ex::ReservedValue:
        case Ex::UnpredictableInstruction: {
            // Dynarmic increments block.CycleCount() for the trapping instruction in Translate()
            // (`a64_translate.cpp`); suppress that 1 extra tick in AddTicks() to match InterpA64 (`[D64]`).
            suppress_one_trap_tick = true;
            uint32_t opcode = 0;
            ViberdenMemoryFaultOut fault{};
            const uint32_t st = cb.memory_read_code(active_user_data, pc, &opcode, &fault);
            if (st == VIBERDEN_CB_PANIC) {
                SignalCallbackPanic(false);
                return;
            }
            if (st == VIBERDEN_CB_FAULT) {
                pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(pc, fault), false);
                if (jit) {
                    jit->HaltExecution(Dynarmic::HaltReason::UserDefined3);
                }
                return;
            }
            ViberdenHaltInfo info{};
            info.fault_pc = pc;
            if (exception == Ex::Breakpoint) {
                info.kind = VIBERDEN_HALT_BREAKPOINT;
                info.imm16 = static_cast<uint16_t>((opcode >> 5) & 0xFFFFu);
            } else if (exception == Ex::UnpredictableInstruction) {
                info.kind = VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION;
                info.opcode = opcode;
            } else {
                info.kind = VIBERDEN_HALT_UNDEFINED_INSTRUCTION;
                info.opcode = opcode;
            }
            pending_halt.Record(kPrioritySyncTrap, info, false);
            if (jit) {
                jit->HaltExecution(Dynarmic::HaltReason::UserDefined3);
            }
            return;
        }
        }
    }

    void DataCacheOperationRaised(Dynarmic::A64::DataCacheOperation op, Dynarmic::A64::VAddr value) override {
        ViberdenMemoryFaultOut fault{};
        const uint32_t raw_op = MapDataCacheOp(op);
        const uint32_t st = cb.data_cache_op(active_user_data, raw_op, value, &fault);
        if (st == VIBERDEN_CB_FAULT) {
            SignalMemoryFault(fault);
        } else if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(true);
        }
    }

    void InstructionCacheOperationRaised(Dynarmic::A64::InstructionCacheOperation op, Dynarmic::A64::VAddr value) override {
        const uint32_t raw_op = MapInstructionCacheOp(op);
        const uint32_t st = cb.instruction_cache_op(active_user_data, raw_op, value);
        if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(false);
            return;
        }
        if (!jit) {
            return;
        }
        using Op = Dynarmic::A64::InstructionCacheOperation;
        switch (op) {
        case Op::InvalidateByVAToPoU:
            jit->InvalidateCacheRange(value & ~63ULL, 64);
            break;
        case Op::InvalidateAllToPoU:
        case Op::InvalidateAllToPoUInnerSharable:
            jit->ClearCache();
            break;
        }
    }

    void InstructionSynchronizationBarrierRaised() override {
        const uint32_t st = cb.isb_raised(active_user_data);
        if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(false);
        }
    }

    void AddTicks(std::uint64_t ticks) override {
        if (suppress_one_trap_tick) {
            suppress_one_trap_tick = false;
            if (ticks > 0) {
                --ticks;
            }
            if (ticks == 0) {
                return;
            }
        }
        const uint32_t st = cb.add_ticks(active_user_data, ticks);
        if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(false);
        }
    }

    std::uint64_t GetTicksRemaining() override {
        uint64_t ticks = 0;
        const uint32_t st = cb.get_ticks_remaining(active_user_data, &ticks);
        if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(false);
            return 0;
        }
        return ticks;
    }

    std::uint64_t GetCNTPCT() override {
        uint64_t cntpct = 0;
        const uint32_t st = cb.get_cntpct(active_user_data, &cntpct);
        if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(false);
            return 0;
        }
        return cntpct;
    }
};

namespace {

uint32_t RunOrStep(ViberdenDynarmicHandle* handle,
                   void* call_user_data,
                   ViberdenHaltInfo* out_halt,
                   bool is_step) noexcept {
    if (handle == nullptr || out_halt == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (handle->executing) {
        return VIBERDEN_STATUS_REENTRANT_EXECUTION;
    }

    std::memset(out_halt, 0, sizeof(*out_halt));
    handle->executing = true;
    handle->active_user_data = call_user_data;
    handle->pending_halt.Reset();
    handle->suppress_one_trap_tick = false;

    // Clear synchronous/internal halt bits; NEVER clear UserDefined1 (owned by clear_halt C1).
    handle->jit->ClearHalt(Dynarmic::HaltReason::UserDefined2 | Dynarmic::HaltReason::UserDefined3 |
                           Dynarmic::HaltReason::UserDefined4 | Dynarmic::HaltReason::MemoryAbort |
                           Dynarmic::HaltReason::Step);

    Dynarmic::HaltReason hr{};
    try {
        while (true) {
            hr = is_step ? handle->jit->Step() : handle->jit->Run();
            if (!is_step && !handle->pending_halt.active &&
                hr == Dynarmic::HaltReason::CacheInvalidation) {
                uint64_t ticks = 0;
                const uint32_t st = handle->cb.get_ticks_remaining(call_user_data, &ticks);
                if (st != VIBERDEN_CB_OK) {
                    handle->SignalCallbackPanic(false);
                    break;
                }
                if (ticks > 0) {
                    continue;
                }
            }
            break;
        }
    } catch (const Dynarmic::RegAllocBranchGuardError&) {
        handle->pending_halt.Record(
            kPriorityBackendError,
            MakeInternalFaultInfo(VIBERDEN_INTERNAL_FAULT_BACKEND_ERROR),
            false);
    } catch (...) {
        handle->pending_halt.Record(
            kPriorityBackendError,
            MakeInternalFaultInfo(VIBERDEN_INTERNAL_FAULT_BACKEND_ERROR),
            false);
    }

    handle->active_user_data = nullptr;
    handle->executing = false;

    if (handle->pending_halt.active) {
        if (handle->pending_halt.needs_post_run_pc) {
            handle->pending_halt.info.fault_pc = handle->jit->GetPC();
        } else {
            const uint32_t kind = handle->pending_halt.info.kind;
            if (kind == VIBERDEN_HALT_BREAKPOINT ||
                kind == VIBERDEN_HALT_UNDEFINED_INSTRUCTION ||
                kind == VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION ||
                kind == VIBERDEN_HALT_MEMORY_FAULT) {
                // Dynarmic advances jit_state.pc by +4 before raising ExceptionRaised traps;
                // rewind PC to fault_pc so context().pc == fault_pc per HaltReason contract.
                handle->jit->SetPC(handle->pending_halt.info.fault_pc);
            }
        }
        *out_halt = handle->pending_halt.info;
        return VIBERDEN_STATUS_OK;
    }

    if (is_step && static_cast<uint32_t>(hr & Dynarmic::HaltReason::Step) != 0) {
        out_halt->kind = VIBERDEN_HALT_STEP_COMPLETE;
        return VIBERDEN_STATUS_OK;
    }

    if (static_cast<uint32_t>(hr & Dynarmic::HaltReason::UserDefined1) != 0) {
        out_halt->kind = VIBERDEN_HALT_EXTERNAL_INTERRUPT;
        return VIBERDEN_STATUS_OK;
    }

    out_halt->kind = is_step ? VIBERDEN_HALT_STEP_COMPLETE : VIBERDEN_HALT_TICKS_EXHAUSTED;
    return VIBERDEN_STATUS_OK;
}

}  // namespace

extern "C" {

VIBERDEN_API uint32_t viberden_dynarmic_abi_info(ViberdenDynarmicAbiInfo* out_info) {
    if (out_info == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = VIBERDEN_DYNARMIC_ABI_VERSION;
    out_info->struct_size = sizeof(ViberdenDynarmicAbiInfo);
    out_info->image_kind = VIBERDEN_IMAGE_BASE;
    out_info->backend_arch = VIBERDEN_ARCH_X86_64;
    out_info->config_struct_size = sizeof(ViberdenCpuConfig);
    out_info->callbacks_struct_size = sizeof(ViberdenDynarmicCallbacks);
    out_info->context_struct_size = sizeof(ViberdenCpuContext);
    out_info->halt_info_struct_size = sizeof(ViberdenHaltInfo);
    out_info->memory_fault_out_struct_size = sizeof(ViberdenMemoryFaultOut);
    out_info->flags = 0;
    out_info->supported_jit_off_mask = kSupportedJitOffMask;
    out_info->supported_host_feature_mask = Dynarmic::Backend::X64::BlockOfCode::SupportedHostFeatureMask();

    const char* id = "dynarmic-base/" VIBERDEN_BRIDGE_CXX_COMPILER;
    const size_t len = std::strlen(id);
    const size_t copy_len = len < (sizeof(out_info->build_id) - 1) ? len : (sizeof(out_info->build_id) - 1);
    std::memcpy(out_info->build_id, id, copy_len);

    out_info->supported_config_flags = kBaseSupportedConfigFlags;
    out_info->_reserved = 0;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API int32_t viberden_dynarmic_opt_bit_by_name(const char* name) {
    if (name == nullptr) {
        return -1;
    }
    if (std::strcmp(name, "block_linking") == 0) {
        return 0;
    }
    if (std::strcmp(name, "fast_dispatch") == 0) {
        return 1;
    }
    if (std::strcmp(name, "rsb") == 0) {
        return 2;
    }
    if (std::strcmp(name, "const_prop") == 0) {
        return 3;
    }
    if (std::strcmp(name, "misc_ir") == 0) {
        return 4;
    }
    return -1;
}

VIBERDEN_API uint32_t viberden_dynarmic_monitor_create(
    uint32_t processor_count,
    ViberdenExclusiveMonitorHandle** out_monitor) {
    if (out_monitor == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    *out_monitor = nullptr;
    if (processor_count == 0 || processor_count > 256u) {
        return VIBERDEN_STATUS_INVALID_ARGUMENT;
    }
    try {
        *out_monitor = new ViberdenExclusiveMonitorHandle(processor_count);
    } catch (...) {
        return VIBERDEN_STATUS_ALLOCATION_FAILED;
    }
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API void viberden_dynarmic_monitor_destroy(ViberdenExclusiveMonitorHandle* monitor) {
    delete monitor;
}

VIBERDEN_API uint32_t viberden_dynarmic_monitor_clear(ViberdenExclusiveMonitorHandle* monitor) {
    if (monitor == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    try {
        monitor->monitor.Clear();
    } catch (...) {
        return VIBERDEN_STATUS_INTERNAL_ERROR;
    }
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_monitor_clear_processor(
    ViberdenExclusiveMonitorHandle* monitor,
    uint32_t processor_id) {
    if (monitor == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (processor_id >= monitor->processor_count) {
        return VIBERDEN_STATUS_INVALID_ARGUMENT;
    }
    try {
        monitor->monitor.ClearProcessor(processor_id);
    } catch (...) {
        return VIBERDEN_STATUS_INTERNAL_ERROR;
    }
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_create(
    const ViberdenCpuConfig* config,
    const ViberdenDynarmicCallbacks* callbacks,
    ViberdenDynarmicHandle** out_handle) {
    if (config == nullptr || callbacks == nullptr || out_handle == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    *out_handle = nullptr;

    if (config->abi_version != VIBERDEN_DYNARMIC_ABI_VERSION ||
        callbacks->abi_version != VIBERDEN_DYNARMIC_ABI_VERSION) {
        return VIBERDEN_STATUS_ABI_MISMATCH;
    }
    if (config->struct_size != sizeof(ViberdenCpuConfig) ||
        callbacks->struct_size != sizeof(ViberdenDynarmicCallbacks)) {
        return VIBERDEN_STATUS_SIZE_MISMATCH;
    }
    if (!ValidateCallbacksNonNull(*callbacks)) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if (config->exclusive_monitor == nullptr) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if (config->processor_count == 0 || config->processor_count > 256u ||
        config->processor_count != config->exclusive_monitor->processor_count ||
        config->processor_id >= config->processor_count) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if (config->address_space_bits < 12u || config->address_space_bits > 48u) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if ((config->config_flags & ~kBaseSupportedConfigFlags) != 0) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if ((config->config_flags & VIBERDEN_CFG_HOOK_DATA_CACHE_OPS) != 0 &&
        config->check_halt_on_memory_access == 0) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if ((config->config_flags & VIBERDEN_CFG_FASTMEM_EXCLUSIVE_ACCESS) != 0 &&
        config->fastmem_arena_ptr == nullptr) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if ((config->cpu_jit_off_mask & ~kSupportedJitOffMask) != 0) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if ((config->host_feature_mask & ~Dynarmic::Backend::X64::BlockOfCode::SupportedHostFeatureMask()) != 0) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }

    try {
        auto handle = std::make_unique<ViberdenDynarmicHandle>();
        handle->cb = *callbacks;

        Dynarmic::A64::UserConfig uc{};
        uc.callbacks = handle.get();
        uc.global_monitor = &config->exclusive_monitor->monitor;
        uc.processor_id = static_cast<uint8_t>(config->processor_id);
        uc.tpidr_el0 = &handle->tpidr_el0;
        uc.tpidrro_el0 = &handle->tpidrro_el0;
        uc.cntfrq_el0 = config->cntfrq_el0;
        uc.code_cache_size = config->code_cache_size;
        uc.page_table_address_space_bits = config->address_space_bits;
        uc.enable_cycle_counting = config->enable_cycle_counting != 0;
        uc.check_halt_on_memory_access = config->check_halt_on_memory_access != 0;
        uc.detect_misaligned_access_via_page_table = config->detect_misaligned_vaddr != 0 ? 128u : 0u;
        uc.hook_isb = (config->config_flags & VIBERDEN_CFG_HOOK_ISB) != 0;
        uc.hook_data_cache_operations = (config->config_flags & VIBERDEN_CFG_HOOK_DATA_CACHE_OPS) != 0;
        uc.hook_hint_instructions = (config->config_flags & VIBERDEN_CFG_HOOK_HINT_INSTRUCTIONS) != 0;
        uc.enable_pauth_returns = (config->config_flags & VIBERDEN_CFG_ENABLE_PAUTH_RETURNS) != 0;
        uc.define_unpredictable_behaviour = (config->config_flags & VIBERDEN_CFG_DEFINE_UNPREDICTABLE_BEHAVIOUR) != 0;
        uc.unsafe_optimizations = false;
        uc.enable_regalloc_branch_guard = (config->config_flags & VIBERDEN_CFG_ENABLE_REGALLOC_BRANCH_GUARD) != 0;
        uc.host_feature_mask = config->host_feature_mask;

        if (config->fastmem_arena_ptr != nullptr) {
            uc.fastmem_pointer = reinterpret_cast<std::uintptr_t>(config->fastmem_arena_ptr);
            uc.fastmem_address_space_bits = config->fastmem_address_space_bits;
            uc.fastmem_exclusive_access = (config->config_flags & VIBERDEN_CFG_FASTMEM_EXCLUSIVE_ACCESS) != 0;
            uc.recompile_on_fastmem_failure =
                config->fastmem_fault_site_mode == VIBERDEN_FASTMEM_FAULT_RECOMPILE;
        }

        if ((config->config_flags & VIBERDEN_CFG_DISABLE_IR_OPTIMIZATIONS) != 0) {
            uc.optimizations = Dynarmic::no_optimizations;
        } else {
            auto opts = Dynarmic::all_safe_optimizations;
            if ((config->cpu_jit_off_mask & (1ULL << 0)) != 0) {
                opts &= ~Dynarmic::OptimizationFlag::BlockLinking;
            }
            if ((config->cpu_jit_off_mask & (1ULL << 1)) != 0) {
                opts &= ~Dynarmic::OptimizationFlag::FastDispatch;
            }
            if ((config->cpu_jit_off_mask & (1ULL << 2)) != 0) {
                opts &= ~Dynarmic::OptimizationFlag::ReturnStackBuffer;
            }
            if ((config->cpu_jit_off_mask & (1ULL << 3)) != 0) {
                opts &= ~Dynarmic::OptimizationFlag::ConstProp;
            }
            if ((config->cpu_jit_off_mask & (1ULL << 4)) != 0) {
                opts &= ~Dynarmic::OptimizationFlag::MiscIROpt;
            }
            uc.optimizations = opts;
        }

        handle->jit = std::make_unique<Dynarmic::A64::Jit>(uc);
        *out_handle = handle.release();
        return VIBERDEN_STATUS_OK;
    } catch (const std::bad_alloc&) {
        return VIBERDEN_STATUS_ALLOCATION_FAILED;
    } catch (...) {
        return VIBERDEN_STATUS_INTERNAL_ERROR;
    }
}

VIBERDEN_API void viberden_dynarmic_destroy(ViberdenDynarmicHandle* handle) {
    delete handle;
}

VIBERDEN_API uint32_t viberden_dynarmic_run(
    ViberdenDynarmicHandle* handle,
    void* call_user_data,
    ViberdenHaltInfo* out_halt) {
    return RunOrStep(handle, call_user_data, out_halt, false);
}

VIBERDEN_API uint32_t viberden_dynarmic_step(
    ViberdenDynarmicHandle* handle,
    void* call_user_data,
    ViberdenHaltInfo* out_halt) {
    return RunOrStep(handle, call_user_data, out_halt, true);
}

VIBERDEN_API uint32_t viberden_dynarmic_halt_execution(ViberdenDynarmicHandle* handle) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->jit->HaltExecution(Dynarmic::HaltReason::UserDefined1);
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_clear_halt(ViberdenDynarmicHandle* handle) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->jit->ClearHalt(Dynarmic::HaltReason::UserDefined1);
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_get_context(
    const ViberdenDynarmicHandle* handle,
    ViberdenCpuContext* out_ctx) {
    if (handle == nullptr || out_ctx == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    std::memset(out_ctx, 0, sizeof(*out_ctx));
    const auto regs = handle->jit->GetRegisters();
    std::memcpy(out_ctx->x, regs.data(), sizeof(out_ctx->x));
    out_ctx->sp = handle->jit->GetSP();
    out_ctx->pc = handle->jit->GetPC();
    const auto vecs = handle->jit->GetVectors();
    for (size_t i = 0; i < 32; ++i) {
        out_ctx->v[i][0] = vecs[i][0];
        out_ctx->v[i][1] = vecs[i][1];
    }
    out_ctx->tpidr_el0 = handle->tpidr_el0;
    out_ctx->tpidrro_el0 = handle->tpidrro_el0;
    out_ctx->pstate = handle->jit->GetPstate();
    out_ctx->fpcr = handle->jit->GetFpcr();
    out_ctx->fpsr = handle->jit->GetFpsr();
    out_ctx->_reserved = 0;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_set_context(
    ViberdenDynarmicHandle* handle,
    const ViberdenCpuContext* ctx) {
    if (handle == nullptr || ctx == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (ctx->_reserved != 0) {
        return VIBERDEN_STATUS_INVALID_ARGUMENT;
    }
    std::array<uint64_t, 31> regs{};
    std::memcpy(regs.data(), ctx->x, sizeof(ctx->x));
    handle->jit->SetRegisters(regs);
    handle->jit->SetSP(ctx->sp);
    handle->jit->SetPC(ctx->pc);
    std::array<Dynarmic::A64::Vector, 32> vecs{};
    for (size_t i = 0; i < 32; ++i) {
        vecs[i] = {ctx->v[i][0], ctx->v[i][1]};
    }
    handle->jit->SetVectors(vecs);
    handle->tpidr_el0 = ctx->tpidr_el0;
    handle->tpidrro_el0 = ctx->tpidrro_el0;
    handle->jit->SetPstate(ctx->pstate);
    handle->jit->SetFpcr(ctx->fpcr);
    handle->jit->SetFpsr(ctx->fpsr);
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_set_tpidrro_el0(
    ViberdenDynarmicHandle* handle,
    uint64_t value) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->tpidrro_el0 = value;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_invalidate_cache_range(
    ViberdenDynarmicHandle* handle,
    uint64_t addr,
    uint64_t size) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (size == 0) {
        return VIBERDEN_STATUS_OK;
    }
    try {
        handle->jit->InvalidateCacheRange(addr, static_cast<size_t>(size));
    } catch (...) {
        return VIBERDEN_STATUS_INTERNAL_ERROR;
    }
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_clear_cache(ViberdenDynarmicHandle* handle) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    try {
        handle->jit->ClearCache();
    } catch (...) {
        return VIBERDEN_STATUS_INTERNAL_ERROR;
    }
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_clear_exclusive_state(ViberdenDynarmicHandle* handle) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->ClearLocalExclusive();
    handle->jit->ClearExclusiveState();
    return VIBERDEN_STATUS_OK;
}

}  // extern "C"
