/*
 * Minimal C++20 smoke shared library implementing VibeRden Dynarmic A64 C ABI v1.
 *
 * Validates all compile-time layout assertions in `viberden_dynarmic_v1.h` under the host C++20
 * compiler and exports the 18 C ABI v1 symbols (or 17 when compiled with
 * `-DVIBERDEN_SMOKE_OMIT_CLEAR_CACHE` to test fail-closed `MissingSymbol` detection).
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#if defined(_MSC_VER)
#include "viberden_dynarmic_v1.h"
#define VIBERDEN_EXPORT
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
#ifndef VIBERDEN_SMOKE_OMIT_CLEAR_CACHE
#pragma comment(linker, "/export:viberden_dynarmic_clear_cache")
#endif
#pragma comment(linker, "/export:viberden_dynarmic_clear_exclusive_state")
#else
#pragma GCC visibility push(default)
#include "viberden_dynarmic_v1.h"
#pragma GCC visibility pop
#define VIBERDEN_EXPORT __attribute__((visibility("default")))
#endif

#include <atomic>
#include <cstdint>
#include <cstring>
#include <new>

#ifndef VIBERDEN_SMOKE_CXX_COMPILER
#define VIBERDEN_SMOKE_CXX_COMPILER "unknown"
#endif

struct ViberdenExclusiveMonitorHandle {
    std::uint32_t processor_count;
};

struct ViberdenDynarmicHandle {
    ViberdenCpuContext ctx{};
    ViberdenDynarmicCallbacks cb{};
    std::atomic<bool> halted{false};
};

namespace {

constexpr std::uint32_t kMaxProcessorCount = 256u;

constexpr ViberdenDynarmicBackendArch host_backend_arch() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    return VIBERDEN_ARCH_AARCH64;
#else
    return VIBERDEN_ARCH_X86_64;
#endif
}

} // namespace

extern "C" {

VIBERDEN_EXPORT uint32_t viberden_dynarmic_abi_info(ViberdenDynarmicAbiInfo* out_info) {
    if (out_info == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = VIBERDEN_DYNARMIC_ABI_VERSION;
    out_info->struct_size = static_cast<uint32_t>(sizeof(ViberdenDynarmicAbiInfo));
    out_info->image_kind = VIBERDEN_IMAGE_BASE;
    out_info->backend_arch = host_backend_arch();
    out_info->config_struct_size = static_cast<uint32_t>(sizeof(ViberdenCpuConfig));
    out_info->callbacks_struct_size = static_cast<uint32_t>(sizeof(ViberdenDynarmicCallbacks));
    out_info->context_struct_size = static_cast<uint32_t>(sizeof(ViberdenCpuContext));
    out_info->halt_info_struct_size = static_cast<uint32_t>(sizeof(ViberdenHaltInfo));
    out_info->memory_fault_out_struct_size = static_cast<uint32_t>(sizeof(ViberdenMemoryFaultOut));
    out_info->flags = 0u;
    out_info->supported_jit_off_mask = 0x3u;
    out_info->supported_host_feature_mask = 0x07FFu;
    // Without the functions of the cold blocks.
    out_info->supported_config_flags = VIBERDEN_CFG_ALL_KNOWN & ~VIBERDEN_CFG_INTERPRET_COLD_BLOCKS;
    out_info->_reserved = 0u;

    const char* build_str = "smoke:" VIBERDEN_SMOKE_CXX_COMPILER;
    const std::size_t len = std::strlen(build_str);
    const std::size_t copy_len = len < (sizeof(out_info->build_id) - 1u)
        ? len
        : (sizeof(out_info->build_id) - 1u);
    std::memcpy(out_info->build_id, build_str, copy_len);
    out_info->build_id[copy_len] = '\0';
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT int32_t viberden_dynarmic_opt_bit_by_name(const char* name) {
    if (name == nullptr) {
        return -1;
    }
    if (std::strcmp(name, "superblock") == 0) {
        return 0;
    }
    if (std::strcmp(name, "block_linking") == 0) {
        return 1;
    }
    return -1;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_monitor_create(
    uint32_t processor_count,
    ViberdenExclusiveMonitorHandle** out_monitor
) {
    if (out_monitor == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (processor_count == 0u || processor_count > kMaxProcessorCount) {
        return VIBERDEN_STATUS_INVALID_ARGUMENT;
    }
    auto* handle = new (std::nothrow) ViberdenExclusiveMonitorHandle{processor_count};
    if (handle == nullptr) {
        return VIBERDEN_STATUS_ALLOCATION_FAILED;
    }
    *out_monitor = handle;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT void viberden_dynarmic_monitor_destroy(ViberdenExclusiveMonitorHandle* monitor) {
    delete monitor;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_monitor_clear(ViberdenExclusiveMonitorHandle* monitor) {
    if (monitor == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_monitor_clear_processor(
    ViberdenExclusiveMonitorHandle* monitor,
    uint32_t processor_id
) {
    if (monitor == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (processor_id >= monitor->processor_count) {
        return VIBERDEN_STATUS_INVALID_ARGUMENT;
    }
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_create(
    const ViberdenCpuConfig* config,
    const ViberdenDynarmicCallbacks* callbacks,
    ViberdenDynarmicHandle** out_handle
) {
    if (config == nullptr || callbacks == nullptr || out_handle == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    if (config->abi_version != VIBERDEN_DYNARMIC_ABI_VERSION ||
        callbacks->abi_version != VIBERDEN_DYNARMIC_ABI_VERSION) {
        return VIBERDEN_STATUS_ABI_MISMATCH;
    }
    if (config->struct_size != sizeof(ViberdenCpuConfig) ||
        callbacks->struct_size != sizeof(ViberdenDynarmicCallbacks)) {
        return VIBERDEN_STATUS_SIZE_MISMATCH;
    }
    if (config->exclusive_monitor == nullptr ||
        config->processor_id >= config->processor_count) {
        return VIBERDEN_STATUS_INVALID_CONFIG;
    }
    auto* handle = new (std::nothrow) ViberdenDynarmicHandle{};
    if (handle == nullptr) {
        return VIBERDEN_STATUS_ALLOCATION_FAILED;
    }
    handle->cb = *callbacks;
    *out_handle = handle;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT void viberden_dynarmic_destroy(ViberdenDynarmicHandle* handle) {
    delete handle;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_run(
    ViberdenDynarmicHandle* handle,
    void* call_user_data,
    ViberdenHaltInfo* out_halt
) {
    if (handle == nullptr || out_halt == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    std::memset(out_halt, 0, sizeof(*out_halt));
    if (handle->halted.load(std::memory_order_seq_cst)) {
        out_halt->kind = VIBERDEN_HALT_EXTERNAL_INTERRUPT;
        return VIBERDEN_STATUS_OK;
    }
    uint64_t ticks_remaining = 0u;
    if (handle->cb.get_ticks_remaining != nullptr &&
        handle->cb.get_ticks_remaining(call_user_data, &ticks_remaining) == VIBERDEN_CB_OK &&
        ticks_remaining > 0u && handle->cb.add_ticks != nullptr) {
        (void)handle->cb.add_ticks(call_user_data, ticks_remaining);
    }
    out_halt->kind = VIBERDEN_HALT_TICKS_EXHAUSTED;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_step(
    ViberdenDynarmicHandle* handle,
    void* call_user_data,
    ViberdenHaltInfo* out_halt
) {
    if (handle == nullptr || out_halt == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    std::memset(out_halt, 0, sizeof(*out_halt));
    if (handle->cb.add_ticks != nullptr) {
        (void)handle->cb.add_ticks(call_user_data, 1u);
    }
    handle->ctx.pc += 4u;
    out_halt->kind = VIBERDEN_HALT_STEP_COMPLETE;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_halt_execution(ViberdenDynarmicHandle* handle) {
    if (handle == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->halted.store(true, std::memory_order_seq_cst);
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_clear_halt(ViberdenDynarmicHandle* handle) {
    if (handle == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->halted.store(false, std::memory_order_seq_cst);
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_get_context(
    const ViberdenDynarmicHandle* handle,
    ViberdenCpuContext* out_ctx
) {
    if (handle == nullptr || out_ctx == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    *out_ctx = handle->ctx;
    out_ctx->_reserved = 0u;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_set_context(
    ViberdenDynarmicHandle* handle,
    const ViberdenCpuContext* ctx
) {
    if (handle == nullptr || ctx == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->ctx = *ctx;
    handle->ctx._reserved = 0u;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_set_tpidrro_el0(
    ViberdenDynarmicHandle* handle,
    uint64_t value
) {
    if (handle == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    handle->ctx.tpidrro_el0 = value;
    return VIBERDEN_STATUS_OK;
}

VIBERDEN_EXPORT uint32_t viberden_dynarmic_invalidate_cache_range(
    ViberdenDynarmicHandle* handle,
    uint64_t addr,
    uint64_t size
) {
    if (handle == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    (void)addr;
    (void)size;
    return VIBERDEN_STATUS_OK;
}

#ifndef VIBERDEN_SMOKE_OMIT_CLEAR_CACHE
VIBERDEN_EXPORT uint32_t viberden_dynarmic_clear_cache(ViberdenDynarmicHandle* handle) {
    if (handle == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    return VIBERDEN_STATUS_OK;
}
#endif

VIBERDEN_EXPORT uint32_t viberden_dynarmic_clear_exclusive_state(ViberdenDynarmicHandle* handle) {
    if (handle == nullptr) {
        return VIBERDEN_STATUS_NULL_POINTER;
    }
    return VIBERDEN_STATUS_OK;
}

} // extern "C"
