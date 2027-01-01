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
#pragma comment(linker, "/export:viberden_dynarmic_create_with_page_table")
#pragma comment(linker, "/export:viberden_dynarmic_create_with_fastmem_tables")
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
#ifdef VIBERDEN_DYNARMIC_FAST
#pragma comment(linker, "/export:viberden_dynarmic_enter_cold_block")
#pragma comment(linker, "/export:viberden_dynarmic_mark_exclusive")
#pragma comment(linker, "/export:viberden_dynarmic_keep_exclusive")
#pragma comment(linker, "/export:viberden_dynarmic_store_exclusive")
#pragma comment(linker, "/export:viberden_dynarmic_code_stats")
#pragma comment(linker, "/export:viberden_dynarmic_dump_block_map")
#pragma comment(linker, "/export:viberden_dynarmic_translate_ahead")
#pragma comment(linker, "/export:viberden_dynarmic_translated_blocks")
#pragma comment(linker, "/export:viberden_dynarmic_watch_runs")
#pragma comment(linker, "/export:viberden_dynarmic_run_blocks")
#endif
#pragma comment(linker, "/export:viberden_dynarmic_a32_query_abi")
#pragma comment(linker, "/export:viberden_dynarmic_a32_create")
#pragma comment(linker, "/export:viberden_dynarmic_a32_create_with_fastmem_tables")
#pragma comment(linker, "/export:viberden_dynarmic_a32_destroy")
#pragma comment(linker, "/export:viberden_dynarmic_a32_run")
#pragma comment(linker, "/export:viberden_dynarmic_a32_step")
#pragma comment(linker, "/export:viberden_dynarmic_a32_halt_execution")
#pragma comment(linker, "/export:viberden_dynarmic_a32_clear_halt")
#pragma comment(linker, "/export:viberden_dynarmic_a32_get_context")
#pragma comment(linker, "/export:viberden_dynarmic_a32_set_context")
#pragma comment(linker, "/export:viberden_dynarmic_a32_set_tpidruro")
#pragma comment(linker, "/export:viberden_dynarmic_a32_invalidate_cache_range")
#pragma comment(linker, "/export:viberden_dynarmic_a32_clear_cache")
#pragma comment(linker, "/export:viberden_dynarmic_a32_clear_exclusive_state")
#else
#pragma GCC visibility push(default)
#include "viberden_dynarmic_v1.h"
#pragma GCC visibility pop
#define VIBERDEN_API __attribute__((visibility("default")))
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/interface/A32/a32.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/A32/coprocessor.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/interface/optimization_flags.h"
#ifdef VIBERDEN_DYNARMIC_FAST
#include "dynarmic/common/jit_opt_off.h"
#endif

#ifndef VIBERDEN_BRIDGE_CXX_COMPILER
#define VIBERDEN_BRIDGE_CXX_COMPILER "unknown"
#endif

namespace {

#ifdef VIBERDEN_DYNARMIC_FAST
constexpr uint32_t kImageKind = VIBERDEN_IMAGE_FAST;
constexpr const char* kImageBuildId = "dynarmic-fast/" VIBERDEN_BRIDGE_CXX_COMPILER;
constexpr uint64_t kSupportedJitOffMask =
    (1ULL << (5u + static_cast<unsigned>(Dynarmic::JitOpt::Count))) - 1ULL;
constexpr uint32_t kSupportedConfigFlags = VIBERDEN_CFG_ALL_KNOWN;
#else
constexpr uint32_t kImageKind = VIBERDEN_IMAGE_BASE;
constexpr const char* kImageBuildId = "dynarmic-base/" VIBERDEN_BRIDGE_CXX_COMPILER;
constexpr uint64_t kSupportedJitOffMask = 0x1FULL;
constexpr uint32_t kSupportedConfigFlags =
    VIBERDEN_CFG_ALL_KNOWN & ~(VIBERDEN_CFG_ALLOW_UNSAFE_OPTIMIZATIONS | VIBERDEN_CFG_INTERPRET_COLD_BLOCKS);
#endif
constexpr uint32_t kA32SupportedConfigFlags =
    VIBERDEN_CFG_ALL_KNOWN & ~(VIBERDEN_CFG_ALLOW_UNSAFE_OPTIMIZATIONS | VIBERDEN_CFG_INTERPRET_COLD_BLOCKS);

constexpr uint8_t kPriorityPanic = 6;
constexpr uint8_t kPriorityBackendError = 5;
constexpr uint8_t kPriorityMemoryFault = 4;
constexpr uint8_t kPrioritySyncTrap = 3;

template <typename UserConfig>
void ConfigureFastmemFaultPolicy(UserConfig& uc,
                                 const ViberdenCpuConfig* config,
                                 void** page_table,
                                 uint64_t* ro_bitmap,
                                 size_t ro_bitmap_words) {
    if (config->fastmem_fault_site_mode == VIBERDEN_FASTMEM_FAULT_BY_CAUSE) {
        uc.recompile_on_fastmem_failure = true;
        uc.recompile_on_exclusive_fastmem_failure = true;
        const uint64_t arena_base = reinterpret_cast<uintptr_t>(config->fastmem_arena_ptr);
        const uint64_t arena_end =
            (config->fastmem_arena_size <= UINT64_MAX - arena_base)
                ? (arena_base + config->fastmem_arena_size)
                : UINT64_MAX;
        const size_t pt_entries =
            (page_table != nullptr && config->address_space_bits >= 12u &&
             config->address_space_bits <= 39u)
                ? (size_t{1} << (config->address_space_bits - 12u))
                : 0u;
        if (page_table != nullptr || ro_bitmap != nullptr) {
            // Lock-free O(1) user-space classification: avoids Windows VirtualQuery's O(N^2)
            // kernel PTE walk under EPROCESS->AddressCreationLock on large contiguous RO pools
            // and provides identical ByCause behavior across Windows, Linux, and Android.
            uc.should_recompile_on_fastmem_fault =
                [arena_base, arena_end, page_table, pt_entries, ro_bitmap, ro_bitmap_words](
                    std::uint64_t fault_addr) -> bool {
                    if (fault_addr < arena_base || fault_addr >= arena_end) {
                        return true;
                    }
                    const size_t guest_page =
                        static_cast<size_t>((fault_addr - arena_base) >> 12);
                    if (page_table != nullptr && guest_page < pt_entries) {
                        auto* pt_raw = reinterpret_cast<uintptr_t*>(page_table);
                        if (std::atomic_ref<uintptr_t>(pt_raw[guest_page])
                                .load(std::memory_order_acquire) != 0) {
                            return false;
                        }
                    }
                    if (ro_bitmap != nullptr) {
                        const size_t word_idx = guest_page >> 6;
                        if (word_idx < ro_bitmap_words &&
                            (std::atomic_ref<uint64_t>(ro_bitmap[word_idx])
                                 .load(std::memory_order_acquire) &
                             (uint64_t{1} << (guest_page & 63u))) != 0) {
                            return false;
                        }
                    }
                    return true;
                };
        } else {
            uc.should_recompile_on_fastmem_fault = [](std::uint64_t) -> bool { return true; };
        }
    } else {
        uc.recompile_on_fastmem_failure =
            config->fastmem_fault_site_mode == VIBERDEN_FASTMEM_FAULT_RECOMPILE;
        uc.recompile_on_exclusive_fastmem_failure = uc.recompile_on_fastmem_failure;
    }
}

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
    /// The generated code keeps address and value in the global monitor, not here and in the callbacks.
    bool inline_exclusives = false;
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

    /// As `is_single_copy_atomic` in viberden-types: all bytes in one aligned block of 16.
    static constexpr bool IsSingleCopyAtomic(Dynarmic::A64::VAddr vaddr, std::size_t size) noexcept {
        return size <= 16 - (vaddr & 15);
    }

    std::uint64_t MemoryReadOrdered(Dynarmic::A64::VAddr vaddr, std::size_t size) override {
        if (!IsSingleCopyAtomic(vaddr, size)) {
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
        if (!IsSingleCopyAtomic(vaddr, size)) {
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

    bool MemoryWriteExclusive8(Dynarmic::A64::VAddr vaddr, std::uint8_t value, std::uint8_t expected) override {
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

    bool MemoryWriteExclusive16(Dynarmic::A64::VAddr vaddr, std::uint16_t value, std::uint16_t expected) override {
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

    bool MemoryWriteExclusive32(Dynarmic::A64::VAddr vaddr, std::uint32_t value, std::uint32_t expected) override {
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

    bool MemoryWriteExclusive64(Dynarmic::A64::VAddr vaddr, std::uint64_t value, std::uint64_t expected) override {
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

    bool MemoryWriteExclusive128(
        Dynarmic::A64::VAddr vaddr,
        Dynarmic::A64::Vector value,
        Dynarmic::A64::Vector expected) override {
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_128(
            active_user_data, vaddr, value[0], value[1], expected[0], expected[1], &ok, &fault);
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

    if (static_cast<uint32_t>(hr & Dynarmic::HaltReason::UserDefined5) != 0) {
        out_halt->kind = VIBERDEN_HALT_COLD_BLOCK;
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
    out_info->image_kind = kImageKind;
    out_info->backend_arch = VIBERDEN_ARCH_X86_64;
    out_info->config_struct_size = sizeof(ViberdenCpuConfig);
    out_info->callbacks_struct_size = sizeof(ViberdenDynarmicCallbacks);
    out_info->context_struct_size = sizeof(ViberdenCpuContext);
    out_info->halt_info_struct_size = sizeof(ViberdenHaltInfo);
    out_info->memory_fault_out_struct_size = sizeof(ViberdenMemoryFaultOut);
    out_info->flags = 0;
    out_info->supported_jit_off_mask = kSupportedJitOffMask;
    out_info->supported_host_feature_mask = Dynarmic::Backend::X64::BlockOfCode::SupportedHostFeatureMask();

    const char* id = kImageBuildId;
    const size_t len = std::strlen(id);
    const size_t copy_len = len < (sizeof(out_info->build_id) - 1) ? len : (sizeof(out_info->build_id) - 1);
    std::memcpy(out_info->build_id, id, copy_len);

    out_info->supported_config_flags = kSupportedConfigFlags;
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
#ifdef VIBERDEN_DYNARMIC_FAST
    if (const int idx = Dynarmic::JitOptBitIndexByName(name); idx >= 0) {
        return 5 + idx;
    }
#endif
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

static uint32_t CreateA64Core(
    const ViberdenCpuConfig* config,
    const ViberdenDynarmicCallbacks* callbacks,
    void** page_table,
    uint64_t* ro_bitmap,
    size_t ro_bitmap_words,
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
    if (page_table != nullptr && config->address_space_bits > 39u) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if ((config->config_flags & ~kSupportedConfigFlags) != 0) {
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
    if ((config->config_flags & VIBERDEN_CFG_INTERPRET_COLD_BLOCKS) != 0 &&
        config->enable_cycle_counting != 0) {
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
        uc.wall_clock_cntpct = !uc.enable_cycle_counting;
        uc.check_halt_on_memory_access = config->check_halt_on_memory_access != 0;
        uc.detect_misaligned_access_via_page_table = config->detect_misaligned_vaddr != 0 ? 128u : 0u;
        if (page_table != nullptr) {
            uc.page_table = page_table;
            uc.page_table_address_space_bits = config->address_space_bits;
            uc.page_table_pointer_mask = 0;
            uc.page_table_marked_bit = std::nullopt;
            uc.absolute_offset_page_table = true;
            uc.silently_mirror_page_table = false;
            uc.detect_misaligned_access_via_page_table = 16u | 32u | 64u | 128u;
            uc.only_detect_misalignment_via_page_table_on_page_boundary = true;
        }
        uc.hook_isb = (config->config_flags & VIBERDEN_CFG_HOOK_ISB) != 0;
        uc.hook_data_cache_operations = (config->config_flags & VIBERDEN_CFG_HOOK_DATA_CACHE_OPS) != 0;
        uc.hook_hint_instructions = (config->config_flags & VIBERDEN_CFG_HOOK_HINT_INSTRUCTIONS) != 0;
        uc.enable_pauth_returns = (config->config_flags & VIBERDEN_CFG_ENABLE_PAUTH_RETURNS) != 0;
        uc.define_unpredictable_behaviour = (config->config_flags & VIBERDEN_CFG_DEFINE_UNPREDICTABLE_BEHAVIOUR) != 0;
        const bool allow_unsafe = (config->config_flags & VIBERDEN_CFG_ALLOW_UNSAFE_OPTIMIZATIONS) != 0;
        uc.unsafe_optimizations = allow_unsafe;
        uc.enable_regalloc_branch_guard = (config->config_flags & VIBERDEN_CFG_ENABLE_REGALLOC_BRANCH_GUARD) != 0;
        uc.host_feature_mask = config->host_feature_mask;

#ifdef VIBERDEN_DYNARMIC_FAST
        uc.jit_off_mask = static_cast<uint32_t>(config->cpu_jit_off_mask >> 5);
        uc.cold_block_runs = (config->config_flags & VIBERDEN_CFG_INTERPRET_COLD_BLOCKS) != 0 ? VIBERDEN_COLD_BLOCK_RUNS : 0;
#endif

        if (config->fastmem_arena_ptr != nullptr) {
            uc.fastmem_pointer = reinterpret_cast<std::uintptr_t>(config->fastmem_arena_ptr);
            uc.fastmem_address_space_bits = allow_unsafe ? 64u : config->fastmem_address_space_bits;
            uc.fastmem_exclusive_access = (config->config_flags & VIBERDEN_CFG_FASTMEM_EXCLUSIVE_ACCESS) != 0;
            handle->inline_exclusives = uc.fastmem_exclusive_access;
            ConfigureFastmemFaultPolicy(uc, config, page_table, ro_bitmap, ro_bitmap_words);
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
            if (allow_unsafe) {
                opts |= Dynarmic::OptimizationFlag::Unsafe_UnfuseFMA;
                opts |= Dynarmic::OptimizationFlag::Unsafe_IgnoreGlobalMonitor;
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

VIBERDEN_API uint32_t viberden_dynarmic_create(
    const ViberdenCpuConfig* config,
    const ViberdenDynarmicCallbacks* callbacks,
    ViberdenDynarmicHandle** out_handle) {
    return CreateA64Core(config, callbacks, nullptr, nullptr, 0, out_handle);
}

VIBERDEN_API uint32_t viberden_dynarmic_create_with_page_table(
    const ViberdenCpuConfig* config,
    const ViberdenDynarmicCallbacks* callbacks,
    void** page_table,
    ViberdenDynarmicHandle** out_handle) {
    if (page_table == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    return CreateA64Core(config, callbacks, page_table, nullptr, 0, out_handle);
}

VIBERDEN_API uint32_t viberden_dynarmic_create_with_fastmem_tables(
    const ViberdenCpuConfig* config,
    const ViberdenDynarmicCallbacks* callbacks,
    void** page_table,
    uint64_t* ro_bitmap,
    size_t ro_bitmap_words,
    ViberdenDynarmicHandle** out_handle) {
    if ((ro_bitmap == nullptr) != (ro_bitmap_words == 0)) {
        return VIBERDEN_STATUS_INVALID_ARGUMENT;
    }
    return CreateA64Core(config, callbacks, page_table, ro_bitmap, ro_bitmap_words, out_handle);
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

#ifdef VIBERDEN_DYNARMIC_FAST
VIBERDEN_API uint32_t viberden_dynarmic_enter_cold_block(
    ViberdenDynarmicHandle* handle,
    uint64_t pc,
    uint32_t fpcr,
    uint32_t translate) {
    // Without a core the answer is to go back to `run`, which reports the null pointer.
    if (handle == nullptr || !handle->jit) {
        return 1;
    }
    return handle->jit->EnterColdBlock(pc, fpcr, translate != 0) ? 1 : 0;
}

VIBERDEN_API uint32_t viberden_dynarmic_mark_exclusive(ViberdenDynarmicHandle* handle, uint64_t vaddr) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->jit->MarkExclusive(vaddr);
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_keep_exclusive(ViberdenDynarmicHandle* handle, uint64_t lo, uint64_t hi) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (handle->inline_exclusives) {
        handle->jit->KeepExclusiveValue({lo, hi});
    } else {
        handle->exclusive_expected[0] = lo;
        handle->exclusive_expected[1] = hi;
        handle->exclusive_armed = true;
    }
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_store_exclusive(
    ViberdenDynarmicHandle* handle,
    uint64_t vaddr,
    ViberdenExclusiveStoreFn store,
    void* store_data) {
    if (handle == nullptr || store == nullptr || !handle->jit) {
        return 0;
    }
    if (!handle->inline_exclusives) {
        // The callbacks hold the reservations of all cores, and `store` goes through them.
        const bool held = handle->exclusive_armed;
        const uint64_t lo = handle->exclusive_expected[0];
        const uint64_t hi = handle->exclusive_expected[1];
        handle->ClearLocalExclusive();
        return held && store(store_data, lo, hi) != 0 ? 1 : 0;
    }
    const bool stored = handle->jit->StoreExclusive(vaddr, [&](Dynarmic::A64::Vector expected) {
        return store(store_data, expected[0], expected[1]) != 0;
    });
    return stored ? 1 : 0;
}

VIBERDEN_API uint32_t viberden_dynarmic_code_stats(
    const ViberdenDynarmicHandle* handle,
    ViberdenCodeStats* out_stats) {
    if (handle == nullptr || out_stats == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    const auto stats = handle->jit->GetCodeStats();
    *out_stats = {stats.cold_stops, stats.cold_runs, stats.translations, stats.translation_ns, stats.longest_translation_ns};
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_translate_ahead(
    ViberdenDynarmicHandle* handle,
    void* call_user_data,
    const uint64_t* blocks,
    uint32_t count,
    uint64_t budget_ns) {
    if (handle == nullptr || !handle->jit || blocks == nullptr || handle->executing) {
        return VIBERDEN_AHEAD_FAILED;
    }
    handle->executing = true;
    handle->active_user_data = call_user_data;
    handle->pending_halt.Reset();
    const auto end = std::chrono::steady_clock::now() + std::chrono::nanoseconds(budget_ns);
    uint32_t done = 0;
    try {
        while (done < count) {
            if (!handle->jit->WarmSpaceLeft()) {
                done = count;
                break;
            }
            // The list comes from a file: only what TranslatedBlocks could have named is a block.
            const Dynarmic::A64::LocationDescriptor block{Dynarmic::IR::LocationDescriptor{blocks[done]}};
            const bool is_block =
                block.Kind() == Dynarmic::A64::BlockKind::Normal && block.PC() % 4 == 0;
            // A module that is not there yet: a block that raises a fault would stay when it is.
            if (is_block && handle->MemoryReadCode(block.PC())) {
                handle->jit->PrecompileBlock(blocks[done]);
            }
            ++done;
            if (handle->pending_halt.active || std::chrono::steady_clock::now() >= end) {
                break;
            }
        }
    } catch (...) {
        done = VIBERDEN_AHEAD_FAILED;
    }
    handle->active_user_data = nullptr;
    handle->executing = false;
    return handle->pending_halt.active ? VIBERDEN_AHEAD_FAILED : done;
}

static uint32_t CopyBlocks(
    const ViberdenDynarmicHandle* handle,
    std::vector<std::uint64_t> (Dynarmic::A64::Jit::*list)() const,
    uint64_t* out_blocks,
    uint32_t capacity,
    uint32_t* out_count) {
    if (handle == nullptr || out_count == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    try {
        const auto blocks = ((*handle->jit).*list)();
        *out_count = blocks.size() > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(blocks.size());
        if (out_blocks != nullptr) {
            std::copy_n(blocks.begin(), std::min(capacity, *out_count), out_blocks);
        }
        return VIBERDEN_STATUS_OK;
    } catch (...) {
        return VIBERDEN_STATUS_INTERNAL_ERROR;
    }
}

VIBERDEN_API uint32_t viberden_dynarmic_translated_blocks(
    const ViberdenDynarmicHandle* handle,
    uint64_t* out_blocks,
    uint32_t capacity,
    uint32_t* out_count) {
    return CopyBlocks(handle, &Dynarmic::A64::Jit::TranslatedBlocks, out_blocks, capacity, out_count);
}

VIBERDEN_API uint32_t viberden_dynarmic_watch_runs(ViberdenDynarmicHandle* handle, uint32_t on) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (handle->executing) {
        return VIBERDEN_STATUS_INVALID_ARGUMENT;
    }
    handle->jit->WatchRuns(on != 0);
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_run_blocks(
    const ViberdenDynarmicHandle* handle,
    uint64_t* out_blocks,
    uint32_t capacity,
    uint32_t* out_count) {
    return CopyBlocks(handle, &Dynarmic::A64::Jit::RunBlocks, out_blocks, capacity, out_count);
}

VIBERDEN_API uint32_t viberden_dynarmic_dump_block_map(
    const ViberdenDynarmicHandle* handle,
    ViberdenJitBlockEntry* out_entries,
    uint32_t capacity,
    uint32_t* out_count) {
    if (handle == nullptr || out_count == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    try {
        const auto blocks = handle->jit->GetBlockMap();
        const uint32_t total = blocks.size() > UINT32_MAX
                                   ? UINT32_MAX
                                   : static_cast<uint32_t>(blocks.size());
        *out_count = total;
        if (out_entries != nullptr && capacity > 0) {
            const uint32_t to_copy = total < capacity ? total : capacity;
            for (uint32_t i = 0; i < to_copy; ++i) {
                const auto& b = blocks[i];
                out_entries[i] = {
                    b.host_addr,
                    b.guest_pc,
                    b.host_size,
                    b.fastmem_sites,
                    b.page_table_sites,
                    0u,
                };
            }
        }
        return VIBERDEN_STATUS_OK;
    } catch (...) {
        return VIBERDEN_STATUS_INTERNAL_ERROR;
    }
}
#endif

}  // extern "C"

namespace {

constexpr uint32_t kA32InitialCpsr = 0x00000010u;  // EL0 User mode, ARM, little-endian.
constexpr uint32_t kA32CpsrForbiddenMask = 0x01F00000u;  // Jazelle (bit 24) + RES0 (bits 23:20).

bool ValidateA32Cpsr(uint32_t cpsr) noexcept {
    if ((cpsr & 0x1Fu) != 0x10u) {
        return false;
    }
    if ((cpsr & kA32CpsrForbiddenMask) != 0u) {
        return false;
    }
    return true;
}

bool ValidateA32PcAlignment(uint32_t pc, uint32_t cpsr) noexcept {
    const bool is_thumb = ((cpsr >> 5u) & 1u) != 0u;
    return is_thumb ? ((pc & 1u) == 0u) : ((pc & 3u) == 0u);
}

uint32_t PackCp15Key(Dynarmic::A32::CoprocReg crn,
                     Dynarmic::A32::CoprocReg crm,
                     unsigned opc1,
                     unsigned opc2) noexcept {
    return (static_cast<uint32_t>(crn) << 12) |
           (static_cast<uint32_t>(crm) << 8) |
           ((static_cast<uint32_t>(opc1) & 0xFu) << 4) |
           (static_cast<uint32_t>(opc2) & 0xFu);
}

}  // namespace

struct ViberdenDynarmicA32Handle;

class ViberdenA32Cp15 final : public Dynarmic::A32::Coprocessor {
public:
    explicit ViberdenA32Cp15(ViberdenDynarmicA32Handle* owner_in) : owner(owner_in) {}

    std::optional<Callback> CompileInternalOperation(
        bool /*two*/,
        unsigned opc1,
        Dynarmic::A32::CoprocReg /*CRd*/,
        Dynarmic::A32::CoprocReg CRn,
        Dynarmic::A32::CoprocReg CRm,
        unsigned opc2) override {
        RecordUnimplemented(CRn, CRm, opc1, opc2);
        return std::nullopt;
    }

    CallbackOrAccessOneWord CompileSendOneWord(
        bool two,
        unsigned opc1,
        Dynarmic::A32::CoprocReg CRn,
        Dynarmic::A32::CoprocReg CRm,
        unsigned opc2) override;

    CallbackOrAccessTwoWords CompileSendTwoWords(
        bool /*two*/,
        unsigned opc,
        Dynarmic::A32::CoprocReg CRm) override {
        RecordUnimplemented(Dynarmic::A32::CoprocReg::C0, CRm, opc, 0);
        return std::monostate{};
    }

    CallbackOrAccessOneWord CompileGetOneWord(
        bool two,
        unsigned opc1,
        Dynarmic::A32::CoprocReg CRn,
        Dynarmic::A32::CoprocReg CRm,
        unsigned opc2) override;

    CallbackOrAccessTwoWords CompileGetTwoWords(
        bool two,
        unsigned opc,
        Dynarmic::A32::CoprocReg CRm) override;

    std::optional<Callback> CompileLoadWords(
        bool /*two*/,
        bool /*long_transfer*/,
        Dynarmic::A32::CoprocReg CRd,
        std::optional<std::uint8_t> /*option*/) override {
        RecordUnimplemented(CRd, Dynarmic::A32::CoprocReg::C0, 0, 0);
        return std::nullopt;
    }

    std::optional<Callback> CompileStoreWords(
        bool /*two*/,
        bool /*long_transfer*/,
        Dynarmic::A32::CoprocReg CRd,
        std::optional<std::uint8_t> /*option*/) override {
        RecordUnimplemented(CRd, Dynarmic::A32::CoprocReg::C0, 0, 0);
        return std::nullopt;
    }

    std::unordered_map<uint32_t, uint64_t> unimplemented_counts;

private:
    void RecordUnimplemented(Dynarmic::A32::CoprocReg crn,
                             Dynarmic::A32::CoprocReg crm,
                             unsigned opc1,
                             unsigned opc2) {
        const uint32_t key = PackCp15Key(crn, crm, opc1, opc2);
        unimplemented_counts[key] += 1u;
    }

    ViberdenDynarmicA32Handle* owner;
};

struct ViberdenDynarmicA32Handle final : public Dynarmic::A32::UserCallbacks {
    ViberdenDynarmicCallbacks cb{};
    std::shared_ptr<ViberdenA32Cp15> cp15;
    std::unique_ptr<Dynarmic::A32::Jit> jit;
    void* active_user_data = nullptr;
    bool executing = false;
    bool hook_isb = false;
    bool suppress_one_trap_tick = false;
    uint32_t tpidr_urw = 0;
    uint32_t tpidr_uro = 0;
    uint64_t exclusive_expected = 0;
    bool exclusive_armed = false;
    PendingHaltRecord pending_halt{};

    void ClearLocalExclusive() noexcept {
        exclusive_expected = 0;
        exclusive_armed = false;
    }

    void SignalMemoryFault(const ViberdenMemoryFaultOut& fault) {
        pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(0, fault), true);
        if (jit) {
            jit->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
        }
    }

    void SignalCallbackPanic(bool is_memory_access) {
        pending_halt.Record(
            kPriorityPanic,
            MakeInternalFaultInfo(VIBERDEN_INTERNAL_FAULT_FFI_CALLBACK_PANIC),
            false);
        if (jit) {
            auto hr = Dynarmic::HaltReason::UserDefined4;
            if (is_memory_access) {
                hr |= Dynarmic::HaltReason::MemoryAbort;
            }
            jit->HaltExecution(hr);
        }
    }

    void OnCp15Isb() {
        if (!hook_isb) {
            return;
        }
        const uint32_t st = cb.isb_raised(active_user_data);
        if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(false);
        }
    }

    uint64_t ReadCntpct() {
        uint64_t cntpct = 0;
        const uint32_t st = cb.get_cntpct(active_user_data, &cntpct);
        if (st != VIBERDEN_CB_OK) {
            SignalCallbackPanic(false);
            return 0;
        }
        return cntpct;
    }

    std::optional<std::uint32_t> MemoryReadCode(Dynarmic::A32::VAddr vaddr) override {
        uint32_t opcode = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_code(active_user_data, static_cast<uint64_t>(vaddr), &opcode, &fault);
        if (st == VIBERDEN_CB_OK) {
            return opcode;
        }
        if (st == VIBERDEN_CB_FAULT) {
            // Speculative fetch fault: return nullopt without arming MemoryAbort.
            return std::nullopt;
        }
        SignalCallbackPanic(false);
        return std::nullopt;
    }

    std::uint64_t MemoryRead(Dynarmic::A32::VAddr vaddr, std::size_t size) override {
        ViberdenMemoryFaultOut fault{};
        uint32_t st = VIBERDEN_CB_PANIC;
        uint64_t result = 0;
        switch (size) {
        case 1: {
            uint8_t v = 0;
            st = cb.memory_read_8(active_user_data, static_cast<uint64_t>(vaddr), &v, &fault);
            result = v;
            break;
        }
        case 2: {
            uint16_t v = 0;
            st = cb.memory_read_16(active_user_data, static_cast<uint64_t>(vaddr), &v, &fault);
            result = v;
            break;
        }
        case 4: {
            uint32_t v = 0;
            st = cb.memory_read_32(active_user_data, static_cast<uint64_t>(vaddr), &v, &fault);
            result = v;
            break;
        }
        case 8: {
            uint64_t v = 0;
            st = cb.memory_read_64(active_user_data, static_cast<uint64_t>(vaddr), &v, &fault);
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

    void MemoryWrite(Dynarmic::A32::VAddr vaddr, std::uint64_t value, std::size_t size) override {
        ViberdenMemoryFaultOut fault{};
        uint32_t st = VIBERDEN_CB_PANIC;
        switch (size) {
        case 1:
            st = cb.memory_write_8(active_user_data, static_cast<uint64_t>(vaddr), static_cast<uint8_t>(value), &fault);
            break;
        case 2:
            st = cb.memory_write_16(active_user_data, static_cast<uint64_t>(vaddr), static_cast<uint16_t>(value), &fault);
            break;
        case 4:
            st = cb.memory_write_32(active_user_data, static_cast<uint64_t>(vaddr), static_cast<uint32_t>(value), &fault);
            break;
        case 8:
            st = cb.memory_write_64(active_user_data, static_cast<uint64_t>(vaddr), value, &fault);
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

    std::uint8_t MemoryReadExclusive8(Dynarmic::A32::VAddr vaddr) override {
        uint8_t v = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_exclusive_8(active_user_data, static_cast<uint64_t>(vaddr), &v, &fault);
        if (st == VIBERDEN_CB_OK) {
            exclusive_expected = v;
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

    std::uint16_t MemoryReadExclusive16(Dynarmic::A32::VAddr vaddr) override {
        uint16_t v = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_exclusive_16(active_user_data, static_cast<uint64_t>(vaddr), &v, &fault);
        if (st == VIBERDEN_CB_OK) {
            exclusive_expected = v;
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

    std::uint32_t MemoryReadExclusive32(Dynarmic::A32::VAddr vaddr) override {
        uint32_t v = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_exclusive_32(active_user_data, static_cast<uint64_t>(vaddr), &v, &fault);
        if (st == VIBERDEN_CB_OK) {
            exclusive_expected = v;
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

    std::uint64_t MemoryReadExclusive64(Dynarmic::A32::VAddr vaddr) override {
        uint64_t v = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_read_exclusive_64(active_user_data, static_cast<uint64_t>(vaddr), &v, &fault);
        if (st == VIBERDEN_CB_OK) {
            exclusive_expected = v;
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

    bool MemoryWriteExclusive8(Dynarmic::A32::VAddr vaddr, std::uint8_t value, std::uint8_t expected) override {
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_8(
            active_user_data, static_cast<uint64_t>(vaddr), value, expected, &ok, &fault);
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

    bool MemoryWriteExclusive16(Dynarmic::A32::VAddr vaddr, std::uint16_t value, std::uint16_t expected) override {
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_16(
            active_user_data, static_cast<uint64_t>(vaddr), value, expected, &ok, &fault);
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

    bool MemoryWriteExclusive32(Dynarmic::A32::VAddr vaddr, std::uint32_t value, std::uint32_t expected) override {
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_32(
            active_user_data, static_cast<uint64_t>(vaddr), value, expected, &ok, &fault);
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

    bool MemoryWriteExclusive64(Dynarmic::A32::VAddr vaddr, std::uint64_t value, std::uint64_t expected) override {
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_64(
            active_user_data, static_cast<uint64_t>(vaddr), value, expected, &ok, &fault);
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

    bool MemoryWriteExclusiveDirect8(Dynarmic::A32::VAddr vaddr, std::uint8_t value) override {
        if (!exclusive_armed) {
            return false;
        }
        const uint8_t expected = static_cast<uint8_t>(exclusive_expected);
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_8(
            active_user_data, static_cast<uint64_t>(vaddr), value, expected, &ok, &fault);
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

    bool MemoryWriteExclusiveDirect16(Dynarmic::A32::VAddr vaddr, std::uint16_t value) override {
        if (!exclusive_armed) {
            return false;
        }
        const uint16_t expected = static_cast<uint16_t>(exclusive_expected);
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_16(
            active_user_data, static_cast<uint64_t>(vaddr), value, expected, &ok, &fault);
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

    bool MemoryWriteExclusiveDirect32(Dynarmic::A32::VAddr vaddr, std::uint32_t value) override {
        if (!exclusive_armed) {
            return false;
        }
        const uint32_t expected = static_cast<uint32_t>(exclusive_expected);
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_32(
            active_user_data, static_cast<uint64_t>(vaddr), value, expected, &ok, &fault);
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

    bool MemoryWriteExclusiveDirect64(Dynarmic::A32::VAddr vaddr, std::uint64_t value) override {
        if (!exclusive_armed) {
            return false;
        }
        const uint64_t expected = exclusive_expected;
        ClearLocalExclusive();
        uint8_t ok = 0;
        ViberdenMemoryFaultOut fault{};
        const uint32_t st = cb.memory_write_exclusive_64(
            active_user_data, static_cast<uint64_t>(vaddr), value, expected, &ok, &fault);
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

    bool IsReadOnlyMemory(Dynarmic::A32::VAddr vaddr) override {
        uint8_t is_ro = 0;
        const uint32_t st = cb.is_read_only_memory(active_user_data, static_cast<uint64_t>(vaddr), &is_ro);
        if (st == VIBERDEN_CB_OK) {
            return is_ro != 0;
        }
        SignalCallbackPanic(false);
        return false;
    }

    void CallSVC(std::uint32_t swi) override {
        ClearLocalExclusive();
        if (swi > 0xFFFFu) {
            // Fail closed: never silently truncate ARM SVC #imm24 > 0xFFFF into imm16.
            suppress_one_trap_tick = true;
            const uint32_t fault_pc = jit ? (jit->Regs()[15] - 4u) : 0u;
            uint32_t opcode = 0;
            ViberdenMemoryFaultOut fault{};
            const uint32_t st = cb.memory_read_code(active_user_data, static_cast<uint64_t>(fault_pc & ~3u), &opcode, &fault);
            if (st == VIBERDEN_CB_PANIC) {
                SignalCallbackPanic(false);
                return;
            }
            ViberdenHaltInfo info{};
            info.kind = VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION;
            info.fault_pc = static_cast<uint64_t>(fault_pc);
            info.opcode = opcode;
            pending_halt.Record(kPrioritySyncTrap, info, false);
            if (jit) {
                jit->HaltExecution(Dynarmic::HaltReason::UserDefined3);
            }
            return;
        }
        ViberdenHaltInfo info{};
        info.kind = VIBERDEN_HALT_SVC;
        info.imm16 = static_cast<uint16_t>(swi);
        pending_halt.Record(kPrioritySyncTrap, info, false);
        if (jit) {
            jit->HaltExecution(Dynarmic::HaltReason::UserDefined2);
        }
    }

    void ExceptionRaised(Dynarmic::A32::VAddr pc, Dynarmic::A32::Exception exception) override {
        using Ex = Dynarmic::A32::Exception;
        switch (exception) {
        case Ex::WaitForInterrupt:
        case Ex::WaitForEvent:
        case Ex::SendEvent:
        case Ex::SendEventLocal:
        case Ex::Yield:
        case Ex::PreloadData:
        case Ex::PreloadDataWithIntentToWrite:
        case Ex::PreloadInstruction:
            return;
        case Ex::NoExecuteFault: {
            suppress_one_trap_tick = true;
            uint32_t word = 0;
            ViberdenMemoryFaultOut fault{};
            const uint32_t st = cb.memory_read_code(active_user_data, static_cast<uint64_t>(pc & ~3u), &word, &fault);
            if (st == VIBERDEN_CB_FAULT) {
                pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(static_cast<uint64_t>(pc), fault), false);
                if (jit) {
                    jit->HaltExecution(Dynarmic::HaltReason::UserDefined3);
                }
                return;
            }
            if (st == VIBERDEN_CB_PANIC) {
                SignalCallbackPanic(false);
                return;
            }
            // In Thumb mode, a 32-bit instruction straddling a page boundary may fault on the
            // second halfword at (pc + 2) & ~3u (`[B3]`).
            const bool is_thumb = jit && ((jit->Cpsr() & (1u << 5)) != 0u);
            if (is_thumb) {
                const uint16_t hw1 = static_cast<uint16_t>((pc & 2u) != 0u ? (word >> 16) : (word & 0xFFFFu));
                if (hw1 >= 0xE800u) {
                    const uint32_t pc2 = pc + 2u;
                    uint32_t word2 = 0;
                    ViberdenMemoryFaultOut fault2{};
                    const uint32_t st2 = cb.memory_read_code(active_user_data, static_cast<uint64_t>(pc2 & ~3u), &word2, &fault2);
                    if (st2 == VIBERDEN_CB_FAULT) {
                        pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(static_cast<uint64_t>(pc), fault2), false);
                        if (jit) {
                            jit->HaltExecution(Dynarmic::HaltReason::UserDefined3);
                        }
                        return;
                    }
                    if (st2 == VIBERDEN_CB_PANIC) {
                        SignalCallbackPanic(false);
                        return;
                    }
                }
            }
            pending_halt.Record(
                kPriorityBackendError,
                MakeInternalFaultInfo(VIBERDEN_INTERNAL_FAULT_INVALID_STATE),
                false);
            if (jit) {
                jit->HaltExecution(Dynarmic::HaltReason::UserDefined4);
            }
            return;
        }
        case Ex::Breakpoint:
        case Ex::UndefinedInstruction:
        case Ex::UnpredictableInstruction:
        case Ex::DecodeError: {
            suppress_one_trap_tick = true;
            uint32_t word = 0;
            ViberdenMemoryFaultOut fault{};
            const uint32_t st = cb.memory_read_code(active_user_data, static_cast<uint64_t>(pc & ~3u), &word, &fault);
            if (st == VIBERDEN_CB_PANIC) {
                SignalCallbackPanic(false);
                return;
            }
            if (st == VIBERDEN_CB_FAULT) {
                pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(static_cast<uint64_t>(pc), fault), false);
                if (jit) {
                    jit->HaltExecution(Dynarmic::HaltReason::UserDefined3);
                }
                return;
            }
            const bool is_thumb = jit && ((jit->Cpsr() & (1u << 5)) != 0u);
            uint32_t opcode = word;
            if (is_thumb) {
                const uint16_t hw1 = static_cast<uint16_t>((pc & 2u) != 0u ? (word >> 16) : (word & 0xFFFFu));
                if (hw1 >= 0xE800u) {
                    const uint32_t pc2 = pc + 2u;
                    uint32_t word2 = word;
                    if ((pc2 & ~3u) != (pc & ~3u)) {
                        ViberdenMemoryFaultOut fault2{};
                        const uint32_t st2 = cb.memory_read_code(active_user_data, static_cast<uint64_t>(pc2 & ~3u), &word2, &fault2);
                        if (st2 == VIBERDEN_CB_PANIC) {
                            SignalCallbackPanic(false);
                            return;
                        }
                        if (st2 == VIBERDEN_CB_FAULT) {
                            pending_halt.Record(kPriorityMemoryFault, MakeMemoryFaultInfo(static_cast<uint64_t>(pc), fault2), false);
                            if (jit) {
                                jit->HaltExecution(Dynarmic::HaltReason::UserDefined3);
                            }
                            return;
                        }
                    }
                    const uint16_t hw2 = static_cast<uint16_t>((pc2 & 2u) != 0u ? (word2 >> 16) : (word2 & 0xFFFFu));
                    opcode = (static_cast<uint32_t>(hw1) << 16) | static_cast<uint32_t>(hw2);
                } else {
                    opcode = static_cast<uint32_t>(hw1);
                }
            }
            ViberdenHaltInfo info{};
            info.fault_pc = static_cast<uint64_t>(pc);
            if (exception == Ex::Breakpoint) {
                info.kind = VIBERDEN_HALT_BREAKPOINT;
                if (is_thumb) {
                    info.imm16 = static_cast<uint16_t>(opcode & 0xFFu);
                } else {
                    info.imm16 = static_cast<uint16_t>(((opcode >> 4) & 0xFFF0u) | (opcode & 0xFu));
                }
            } else if (exception == Ex::UndefinedInstruction) {
                info.kind = VIBERDEN_HALT_UNDEFINED_INSTRUCTION;
                info.opcode = opcode;
            } else {
                info.kind = VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION;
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
};

namespace {

std::uint64_t Cp15IsbTrampoline(void* user_arg, std::uint32_t /*arg0*/, std::uint32_t /*arg1*/) {
    auto* handle = static_cast<ViberdenDynarmicA32Handle*>(user_arg);
    if (handle != nullptr) {
        handle->OnCp15Isb();
    }
    return 0;
}

std::uint64_t Cp15BarrierTrampoline(void* /*user_arg*/, std::uint32_t /*arg0*/, std::uint32_t /*arg1*/) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return 0;
}

std::uint64_t Cp15CntpctTrampoline(void* user_arg, std::uint32_t /*arg0*/, std::uint32_t /*arg1*/) {
    auto* handle = static_cast<ViberdenDynarmicA32Handle*>(user_arg);
    if (handle != nullptr) {
        return handle->ReadCntpct();
    }
    return 0;
}

}  // namespace

Dynarmic::A32::Coprocessor::CallbackOrAccessOneWord ViberdenA32Cp15::CompileSendOneWord(
    bool two,
    unsigned opc1,
    Dynarmic::A32::CoprocReg CRn,
    Dynarmic::A32::CoprocReg CRm,
    unsigned opc2) {
    using Reg = Dynarmic::A32::CoprocReg;
    if (!two && opc1 == 0) {
        if (CRn == Reg::C7 && CRm == Reg::C5 && opc2 == 4) {
            return Callback{&Cp15IsbTrampoline, owner};
        }
        if (CRn == Reg::C7 && CRm == Reg::C10 && (opc2 == 4 || opc2 == 5)) {
            return Callback{&Cp15BarrierTrampoline, owner};
        }
        if (CRn == Reg::C13 && CRm == Reg::C0 && opc2 == 2) {
            return &owner->tpidr_urw;
        }
    }
    RecordUnimplemented(CRn, CRm, opc1, opc2);
    return std::monostate{};
}

Dynarmic::A32::Coprocessor::CallbackOrAccessOneWord ViberdenA32Cp15::CompileGetOneWord(
    bool two,
    unsigned opc1,
    Dynarmic::A32::CoprocReg CRn,
    Dynarmic::A32::CoprocReg CRm,
    unsigned opc2) {
    using Reg = Dynarmic::A32::CoprocReg;
    if (!two && opc1 == 0 && CRn == Reg::C13 && CRm == Reg::C0) {
        if (opc2 == 2) {
            return &owner->tpidr_urw;
        }
        if (opc2 == 3) {
            return &owner->tpidr_uro;
        }
    }
    RecordUnimplemented(CRn, CRm, opc1, opc2);
    return std::monostate{};
}

Dynarmic::A32::Coprocessor::CallbackOrAccessTwoWords ViberdenA32Cp15::CompileGetTwoWords(
    bool two,
    unsigned opc,
    Dynarmic::A32::CoprocReg CRm) {
    using Reg = Dynarmic::A32::CoprocReg;
    if (!two && opc == 0 && CRm == Reg::C14) {
        return Callback{&Cp15CntpctTrampoline, owner};
    }
    RecordUnimplemented(Reg::C0, CRm, opc, 0);
    return std::monostate{};
}

namespace {

uint32_t RunOrStepA32(ViberdenDynarmicA32Handle* handle,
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
            handle->pending_halt.info.fault_pc = static_cast<uint64_t>(handle->jit->Regs()[15]);
        } else {
            const uint32_t kind = handle->pending_halt.info.kind;
            if (kind == VIBERDEN_HALT_BREAKPOINT ||
                kind == VIBERDEN_HALT_UNDEFINED_INSTRUCTION ||
                kind == VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION ||
                kind == VIBERDEN_HALT_MEMORY_FAULT) {
                handle->jit->Regs()[15] = static_cast<uint32_t>(handle->pending_halt.info.fault_pc);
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

VIBERDEN_API uint32_t viberden_dynarmic_a32_query_abi(ViberdenDynarmicA32AbiInfo* out_info) {
    if (out_info == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = VIBERDEN_DYNARMIC_ABI_VERSION;
    out_info->struct_size = static_cast<uint32_t>(sizeof(ViberdenDynarmicA32AbiInfo));
    out_info->context_a32_struct_size = static_cast<uint32_t>(sizeof(ViberdenCpuContextA32));
    out_info->_reserved = 0u;
    return VIBERDEN_STATUS_OK;
}

static uint32_t CreateA32Core(
    const ViberdenCpuConfig* config,
    const ViberdenDynarmicCallbacks* callbacks,
    void** page_table,
    uint64_t* ro_bitmap,
    size_t ro_bitmap_words,
    size_t context_a32_size,
    ViberdenDynarmicA32Handle** out_handle) {
    if (config == nullptr || callbacks == nullptr || out_handle == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    *out_handle = nullptr;

    if (config->abi_version != VIBERDEN_DYNARMIC_ABI_VERSION ||
        callbacks->abi_version != VIBERDEN_DYNARMIC_ABI_VERSION) {
        return VIBERDEN_STATUS_ABI_MISMATCH;
    }
    if (config->struct_size != sizeof(ViberdenCpuConfig) ||
        callbacks->struct_size != sizeof(ViberdenDynarmicCallbacks) ||
        context_a32_size != sizeof(ViberdenCpuContextA32)) {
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
    if (config->address_space_bits < 12u || config->address_space_bits > 32u) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if (config->detect_misaligned_vaddr != 0) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    constexpr uint32_t kA32ForbiddenConfigFlags =
        VIBERDEN_CFG_HOOK_DATA_CACHE_OPS |
        VIBERDEN_CFG_ENABLE_PAUTH_RETURNS |
        VIBERDEN_CFG_FASTMEM_EXCLUSIVE_ACCESS;
    if ((config->config_flags & ~kA32SupportedConfigFlags) != 0 ||
        (config->config_flags & kA32ForbiddenConfigFlags) != 0) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if ((config->cpu_jit_off_mask & ~kSupportedJitOffMask) != 0) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if ((config->host_feature_mask & ~Dynarmic::Backend::X64::BlockOfCode::SupportedHostFeatureMask()) != 0) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    if (config->fastmem_arena_ptr != nullptr && config->fastmem_address_space_bits != 32u) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }

    try {
        auto handle = std::make_unique<ViberdenDynarmicA32Handle>();
        handle->cb = *callbacks;
        handle->hook_isb = (config->config_flags & VIBERDEN_CFG_HOOK_ISB) != 0;
        handle->cp15 = std::make_shared<ViberdenA32Cp15>(handle.get());

        Dynarmic::A32::UserConfig uc{};
        uc.callbacks = handle.get();
        uc.global_monitor = &config->exclusive_monitor->monitor;
        uc.processor_id = static_cast<uint8_t>(config->processor_id);
        uc.arch_version = Dynarmic::A32::ArchVersion::v8;
        uc.code_cache_size = config->code_cache_size;
        uc.enable_cycle_counting = config->enable_cycle_counting != 0;
        uc.wall_clock_cntpct = false;
        uc.check_halt_on_memory_access = config->check_halt_on_memory_access != 0;
        uc.hook_isb = handle->hook_isb;
        uc.hook_hint_instructions = (config->config_flags & VIBERDEN_CFG_HOOK_HINT_INSTRUCTIONS) != 0;
        uc.define_unpredictable_behaviour = (config->config_flags & VIBERDEN_CFG_DEFINE_UNPREDICTABLE_BEHAVIOUR) != 0;
        uc.always_little_endian = false;
        uc.unsafe_optimizations = false;
        uc.page_table = nullptr;
        uc.fastmem_exclusive_access = false;
        uc.enable_regalloc_branch_guard = (config->config_flags & VIBERDEN_CFG_ENABLE_REGALLOC_BRANCH_GUARD) != 0;
        uc.host_feature_mask = config->host_feature_mask;
        uc.coprocessors[15] = handle->cp15;
#ifdef VIBERDEN_DYNARMIC_FAST
        uc.jit_off_mask = static_cast<uint32_t>(config->cpu_jit_off_mask >> 5);
#endif

        if (config->fastmem_arena_ptr != nullptr) {
            uc.fastmem_pointer = reinterpret_cast<std::uintptr_t>(config->fastmem_arena_ptr);
            // The tables only tell the causes of a fault apart here: `uc.page_table` stays null.
            ConfigureFastmemFaultPolicy(uc, config, page_table, ro_bitmap, ro_bitmap_words);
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

        handle->jit = std::make_unique<Dynarmic::A32::Jit>(uc);
        handle->jit->Regs().fill(0u);
        handle->jit->ExtRegs().fill(0u);
        handle->jit->SetCpsr(kA32InitialCpsr);
        handle->jit->SetFpscr(0u);
        handle->tpidr_urw = 0u;
        handle->tpidr_uro = 0u;

        // Validate normative initial state (#245 [B2], [D7], D-A32W1-3).
        if (handle->jit->Cpsr() != kA32InitialCpsr || handle->jit->Fpscr() != 0u ||
            !ValidateA32PcAlignment(handle->jit->Regs()[15], handle->jit->Cpsr())) {
            return VIBERDEN_STATUS_INTERNAL_ERROR;
        }
        for (uint32_t reg : handle->jit->Regs()) {
            if (reg != 0u) {
                return VIBERDEN_STATUS_INTERNAL_ERROR;
            }
        }
        for (uint32_t reg : handle->jit->ExtRegs()) {
            if (reg != 0u) {
                return VIBERDEN_STATUS_INTERNAL_ERROR;
            }
        }

        *out_handle = handle.release();
        return VIBERDEN_STATUS_OK;
    } catch (const std::bad_alloc&) {
        return VIBERDEN_STATUS_ALLOCATION_FAILED;
    } catch (...) {
        return VIBERDEN_STATUS_INTERNAL_ERROR;
    }
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_create(
    const ViberdenCpuConfig* config,
    const ViberdenDynarmicCallbacks* callbacks,
    size_t context_a32_size,
    ViberdenDynarmicA32Handle** out_handle) {
    return CreateA32Core(config, callbacks, nullptr, nullptr, 0, context_a32_size, out_handle);
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_create_with_fastmem_tables(
    const ViberdenCpuConfig* config,
    const ViberdenDynarmicCallbacks* callbacks,
    void** page_table,
    uint64_t* ro_bitmap,
    size_t ro_bitmap_words,
    size_t context_a32_size,
    ViberdenDynarmicA32Handle** out_handle) {
    if ((ro_bitmap == nullptr) != (ro_bitmap_words == 0)) {
        return VIBERDEN_STATUS_INVALID_ARGUMENT;
    }
    return CreateA32Core(config, callbacks, page_table, ro_bitmap, ro_bitmap_words,
                         context_a32_size, out_handle);
}

VIBERDEN_API void viberden_dynarmic_a32_destroy(ViberdenDynarmicA32Handle* handle) {
    delete handle;
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_run(
    ViberdenDynarmicA32Handle* handle,
    void* call_user_data,
    ViberdenHaltInfo* out_halt) {
    return RunOrStepA32(handle, call_user_data, out_halt, false);
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_step(
    ViberdenDynarmicA32Handle* handle,
    void* call_user_data,
    ViberdenHaltInfo* out_halt) {
    return RunOrStepA32(handle, call_user_data, out_halt, true);
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_halt_execution(ViberdenDynarmicA32Handle* handle) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->jit->HaltExecution(Dynarmic::HaltReason::UserDefined1);
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_clear_halt(ViberdenDynarmicA32Handle* handle) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->jit->ClearHalt(Dynarmic::HaltReason::UserDefined1);
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_get_context(
    const ViberdenDynarmicA32Handle* handle,
    size_t context_a32_size,
    ViberdenCpuContextA32* out_ctx) {
    if (handle == nullptr || out_ctx == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (context_a32_size != sizeof(ViberdenCpuContextA32)) {
        return VIBERDEN_STATUS_SIZE_MISMATCH;
    }
    std::memset(out_ctx, 0, sizeof(*out_ctx));
    const auto& regs = handle->jit->Regs();
    std::memcpy(out_ctx->r, regs.data(), sizeof(out_ctx->r));
    const auto& ext = handle->jit->ExtRegs();
    std::memcpy(out_ctx->ext_regs, ext.data(), sizeof(out_ctx->ext_regs));
    out_ctx->cpsr = handle->jit->Cpsr();
    out_ctx->fpscr = handle->jit->Fpscr();
    out_ctx->tpidr_urw = handle->tpidr_urw;
    out_ctx->tpidr_uro = handle->tpidr_uro;
    out_ctx->_reserved = 0;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_set_context(
    ViberdenDynarmicA32Handle* handle,
    size_t context_a32_size,
    const ViberdenCpuContextA32* ctx) {
    if (handle == nullptr || ctx == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (context_a32_size != sizeof(ViberdenCpuContextA32)) {
        return VIBERDEN_STATUS_SIZE_MISMATCH;
    }
    if (ctx->_reserved != 0 || !ValidateA32Cpsr(ctx->cpsr) ||
        !ValidateA32PcAlignment(ctx->r[15], ctx->cpsr)) {
        return VIBERDEN_STATUS_INVALID_ARGUMENT;
    }
    std::memcpy(handle->jit->Regs().data(), ctx->r, sizeof(ctx->r));
    std::memcpy(handle->jit->ExtRegs().data(), ctx->ext_regs, sizeof(ctx->ext_regs));
    handle->jit->SetCpsr(ctx->cpsr);
    handle->jit->SetFpscr(ctx->fpscr);
    handle->tpidr_urw = ctx->tpidr_urw;
    handle->tpidr_uro = ctx->tpidr_uro;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_set_tpidruro(
    ViberdenDynarmicA32Handle* handle,
    uint32_t value) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->tpidr_uro = value;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_API uint32_t viberden_dynarmic_a32_invalidate_cache_range(
    ViberdenDynarmicA32Handle* handle,
    uint32_t addr,
    uint32_t size) {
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

VIBERDEN_API uint32_t viberden_dynarmic_a32_clear_cache(ViberdenDynarmicA32Handle* handle) {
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

VIBERDEN_API uint32_t viberden_dynarmic_a32_clear_exclusive_state(ViberdenDynarmicA32Handle* handle) {
    if (handle == nullptr || !handle->jit) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->ClearLocalExclusive();
    handle->jit->ClearExclusiveState();
    return VIBERDEN_STATUS_OK;
}

}  // extern "C"
