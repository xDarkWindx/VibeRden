/*
 * VibeRden Dynarmic A64 C ABI v1 (normative header)
 *
 * Shared by `dynarmic-base` and `dynarmic-fast` dynamic libraries and
 * `crates/viberden-cpu-dynarmic/src/abi.rs`.
 *
 * Requirements:
 * - C11 or C++20 on 64-bit hosts (`sizeof(void*) == 8`).
 * - Explicit zero-initialized padding in every struct; zero unions.
 * - Zero host-architecture-specific fields in guest architectural state.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef VIBERDEN_DYNARMIC_V1_H
#define VIBERDEN_DYNARMIC_V1_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define VIBERDEN_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define VIBERDEN_ALIGNOF(type) alignof(type)
extern "C" {
#else
#define VIBERDEN_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define VIBERDEN_ALIGNOF(type) _Alignof(type)
#endif

VIBERDEN_STATIC_ASSERT(sizeof(void*) == 8, "VibeRden Dynarmic ABI v1 requires a 64-bit host");

/* ABI version */
#define VIBERDEN_DYNARMIC_ABI_VERSION 1u

/* Status codes returned by exported C ABI functions */
typedef uint32_t ViberdenDynarmicStatus;
#define VIBERDEN_STATUS_OK 0u
#define VIBERDEN_STATUS_NULL_POINTER 1u
#define VIBERDEN_STATUS_ABI_MISMATCH 2u
#define VIBERDEN_STATUS_SIZE_MISMATCH 3u
#define VIBERDEN_STATUS_INVALID_CONFIG 4u
#define VIBERDEN_STATUS_INVALID_ARGUMENT 5u
#define VIBERDEN_STATUS_ALLOCATION_FAILED 6u
#define VIBERDEN_STATUS_REENTRANT_EXECUTION 7u
#define VIBERDEN_STATUS_INTERNAL_ERROR 8u

/* Callback return status codes */
typedef uint32_t ViberdenCallbackStatus;
#define VIBERDEN_CB_OK 0u
#define VIBERDEN_CB_FAULT 1u
#define VIBERDEN_CB_PANIC 2u

/* Dynamic library image variant (`PolicyBoundary::Process`) */
typedef uint32_t ViberdenDynarmicImageKind;
#define VIBERDEN_IMAGE_BASE 1u
#define VIBERDEN_IMAGE_FAST 2u
#define VIBERDEN_IMAGE_ARM64 3u

/* Host JIT backend architecture (telemetry only) */
typedef uint32_t ViberdenDynarmicBackendArch;
#define VIBERDEN_ARCH_X86_64 1u
#define VIBERDEN_ARCH_AARCH64 2u

/* Memory access kind (`0` invalid) */
typedef uint32_t ViberdenMemoryAccessKind;
#define VIBERDEN_MEM_ACCESS_READ 1u
#define VIBERDEN_MEM_ACCESS_WRITE 2u
#define VIBERDEN_MEM_ACCESS_EXECUTE 3u

/* Memory fault kind (`0` invalid) */
typedef uint32_t ViberdenMemoryFaultKind;
#define VIBERDEN_MEM_FAULT_UNMAPPED 1u
#define VIBERDEN_MEM_FAULT_PERMISSION_DENIED 2u
#define VIBERDEN_MEM_FAULT_ALIGNMENT 3u
#define VIBERDEN_MEM_FAULT_HOST_ARENA_FAULT 4u

/* Internal fault kind (`0` invalid) */
typedef uint32_t ViberdenInternalFaultKind;
#define VIBERDEN_INTERNAL_FAULT_FFI_CALLBACK_PANIC 1u
#define VIBERDEN_INTERNAL_FAULT_BACKEND_ERROR 2u
#define VIBERDEN_INTERNAL_FAULT_INVALID_STATE 3u

/* Halt kind (`0` and `>= 11` invalid) */
typedef uint32_t ViberdenHaltKind;
#define VIBERDEN_HALT_STEP_COMPLETE 1u
#define VIBERDEN_HALT_TICKS_EXHAUSTED 2u
#define VIBERDEN_HALT_EXTERNAL_INTERRUPT 3u
#define VIBERDEN_HALT_SVC 4u
#define VIBERDEN_HALT_BREAKPOINT 5u
#define VIBERDEN_HALT_UNDEFINED_INSTRUCTION 6u
#define VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION 7u
#define VIBERDEN_HALT_MEMORY_FAULT 8u
#define VIBERDEN_HALT_INTERNAL_FAULT 9u
/* Only with VIBERDEN_CFG_INTERPRET_COLD_BLOCKS: the caller runs the next block itself. */
#define VIBERDEN_HALT_COLD_BLOCK 10u

/* Data cache operations (`0` invalid) */
typedef uint32_t ViberdenDataCacheOp;
#define VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_SET_WAY 1u
#define VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_VA_TO_POC 2u
#define VIBERDEN_DC_CLEAN_BY_SET_WAY 3u
#define VIBERDEN_DC_CLEAN_BY_VA_TO_POC 4u
#define VIBERDEN_DC_CLEAN_BY_VA_TO_POU 5u
#define VIBERDEN_DC_CLEAN_BY_VA_TO_POP 6u
#define VIBERDEN_DC_INVALIDATE_BY_SET_WAY 7u
#define VIBERDEN_DC_INVALIDATE_BY_VA_TO_POC 8u
#define VIBERDEN_DC_ZERO_BY_VA 9u

/* Instruction cache operations (`0` invalid) */
typedef uint32_t ViberdenInstructionCacheOp;
#define VIBERDEN_IC_INVALIDATE_BY_VA_TO_POU 1u
#define VIBERDEN_IC_INVALIDATE_ALL_TO_POU 2u
#define VIBERDEN_IC_INVALIDATE_ALL_TO_POU_INNER_SHAREABLE 3u

/* Fastmem fault site handling mode (`> 2` invalid) */
typedef uint8_t ViberdenFastmemFaultSiteMode;
#define VIBERDEN_FASTMEM_FAULT_RECOMPILE 0u
#define VIBERDEN_FASTMEM_FAULT_KEEP 1u
#define VIBERDEN_FASTMEM_FAULT_BY_CAUSE 2u

/* Closed bitmask for `ViberdenCpuConfig::config_flags` (bits 0..=9; bits 10..=31 reserved 0) */
#define VIBERDEN_CFG_HOOK_ISB (1u << 0)
#define VIBERDEN_CFG_HOOK_DATA_CACHE_OPS (1u << 1)
#define VIBERDEN_CFG_HOOK_HINT_INSTRUCTIONS (1u << 2)
#define VIBERDEN_CFG_ENABLE_PAUTH_RETURNS (1u << 3)
#define VIBERDEN_CFG_DEFINE_UNPREDICTABLE_BEHAVIOUR (1u << 4)
#define VIBERDEN_CFG_ALLOW_UNSAFE_OPTIMIZATIONS (1u << 5)
#define VIBERDEN_CFG_DISABLE_IR_OPTIMIZATIONS (1u << 6)
#define VIBERDEN_CFG_ENABLE_REGALLOC_BRANCH_GUARD (1u << 7)
#define VIBERDEN_CFG_FASTMEM_EXCLUSIVE_ACCESS (1u << 8)
/* Leave blocks that ran only VIBERDEN_COLD_BLOCK_RUNS times to the caller (A64 core of the fast
   image, without cycle counting). */
#define VIBERDEN_CFG_INTERPRET_COLD_BLOCKS (1u << 9)
#define VIBERDEN_CFG_ALL_KNOWN 0x000003FFu

/* How often a block runs in the interpreter before it is translated. */
#define VIBERDEN_COLD_BLOCK_RUNS 8u

/* Opaque handles */
typedef struct ViberdenDynarmicHandle ViberdenDynarmicHandle;
typedef struct ViberdenDynarmicA32Handle ViberdenDynarmicA32Handle;
typedef struct ViberdenExclusiveMonitorHandle ViberdenExclusiveMonitorHandle;

/* 1. ViberdenDynarmicAbiInfo (128 bytes, align 8) */
typedef struct ViberdenDynarmicAbiInfo {
    uint32_t abi_version;                  /*   0 */
    uint32_t struct_size;                  /*   4: 128 */
    uint32_t image_kind;                   /*   8 */
    uint32_t backend_arch;                 /*  12 */
    uint32_t config_struct_size;           /*  16: 80 */
    uint32_t callbacks_struct_size;        /*  20: 240 */
    uint32_t context_struct_size;          /*  24: 808 */
    uint32_t halt_info_struct_size;        /*  28: 48 */
    uint32_t memory_fault_out_struct_size; /*  32: 32 */
    uint32_t flags;                        /*  36: 0 */
    uint64_t supported_jit_off_mask;       /*  40 */
    uint64_t supported_host_feature_mask;  /*  48 */
    uint8_t  build_id[64];                 /*  56 */
    uint32_t supported_config_flags;       /* 120: known VIBERDEN_CFG_* bits supported by image */
    uint32_t _reserved;                    /* 124: 0 */
} ViberdenDynarmicAbiInfo;

VIBERDEN_STATIC_ASSERT(sizeof(ViberdenDynarmicAbiInfo) == 128, "ViberdenDynarmicAbiInfo size must be 128");
VIBERDEN_STATIC_ASSERT(VIBERDEN_ALIGNOF(ViberdenDynarmicAbiInfo) == 8, "ViberdenDynarmicAbiInfo align must be 8");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenDynarmicAbiInfo, supported_config_flags) == 120, "ViberdenDynarmicAbiInfo.supported_config_flags offset");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenDynarmicAbiInfo, _reserved) == 124, "ViberdenDynarmicAbiInfo._reserved offset");

/* 2. ViberdenCpuContext (808 bytes, align 8) */
typedef struct ViberdenCpuContext {
    uint64_t x[31];       /*   0: X0..X30 */
    uint64_t sp;          /* 248 */
    uint64_t pc;          /* 256 */
    uint64_t v[32][2];    /* 264: V0..V31 little-endian [lo, hi] */
    uint64_t tpidr_el0;   /* 776 */
    uint64_t tpidrro_el0; /* 784 */
    uint32_t pstate;      /* 792 */
    uint32_t fpcr;        /* 796 */
    uint32_t fpsr;        /* 800 */
    uint32_t _reserved;   /* 804: must be 0 */
} ViberdenCpuContext;

VIBERDEN_STATIC_ASSERT(sizeof(ViberdenCpuContext) == 808, "ViberdenCpuContext size must be 808");
VIBERDEN_STATIC_ASSERT(VIBERDEN_ALIGNOF(ViberdenCpuContext) == 8, "ViberdenCpuContext align must be 8");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenCpuContext, _reserved) == 804, "ViberdenCpuContext._reserved offset");

/* 2b. ViberdenDynarmicA32AbiInfo (16 bytes, align 4) — returned by optional A32 discovery symbol */
typedef struct ViberdenDynarmicA32AbiInfo {
    uint32_t abi_version;             /*  0: must equal VIBERDEN_DYNARMIC_ABI_VERSION (1) */
    uint32_t struct_size;             /*  4: 16 */
    uint32_t context_a32_struct_size; /*  8: 344 */
    uint32_t _reserved;               /* 12: must be 0 */
} ViberdenDynarmicA32AbiInfo;

VIBERDEN_STATIC_ASSERT(sizeof(ViberdenDynarmicA32AbiInfo) == 16, "ViberdenDynarmicA32AbiInfo size must be 16");
VIBERDEN_STATIC_ASSERT(VIBERDEN_ALIGNOF(ViberdenDynarmicA32AbiInfo) == 4, "ViberdenDynarmicA32AbiInfo align must be 4");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenDynarmicA32AbiInfo, _reserved) == 12, "ViberdenDynarmicA32AbiInfo._reserved offset");

/* 2c. ViberdenCpuContextA32 (344 bytes, align 8) */
typedef struct ViberdenCpuContextA32 {
    uint32_t r[16];        /*   0: R0..R15 (R13=SP, R14=LR, R15=PC) */
    uint32_t ext_regs[64]; /*  64: VFP/NEON S0..S31 / D0..D31 / Q0..Q15 */
    uint32_t cpsr;         /* 320: raw 32-bit CPSR */
    uint32_t fpscr;        /* 324: raw 32-bit FPSCR */
    uint32_t tpidr_urw;    /* 328: CP15 TPIDRURW (c13,c0,2) */
    uint32_t tpidr_uro;    /* 332: CP15 TPIDRURO (c13,c0,3) */
    uint64_t _reserved;    /* 336: must be 0 */
} ViberdenCpuContextA32;

VIBERDEN_STATIC_ASSERT(sizeof(ViberdenCpuContextA32) == 344, "ViberdenCpuContextA32 size must be 344");
VIBERDEN_STATIC_ASSERT(VIBERDEN_ALIGNOF(ViberdenCpuContextA32) == 8, "ViberdenCpuContextA32 align must be 8");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenCpuContextA32, ext_regs) == 64, "ViberdenCpuContextA32.ext_regs offset");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenCpuContextA32, cpsr) == 320, "ViberdenCpuContextA32.cpsr offset");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenCpuContextA32, fpscr) == 324, "ViberdenCpuContextA32.fpscr offset");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenCpuContextA32, tpidr_urw) == 328, "ViberdenCpuContextA32.tpidr_urw offset");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenCpuContextA32, tpidr_uro) == 332, "ViberdenCpuContextA32.tpidr_uro offset");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenCpuContextA32, _reserved) == 336, "ViberdenCpuContextA32._reserved offset");

/* 3. ViberdenMemoryFaultOut (32 bytes, align 8) */
typedef struct ViberdenMemoryFaultOut {
    uint64_t addr;      /*  0 */
    uint64_t size;      /*  8 */
    uint32_t access;    /* 16 */
    uint32_t kind;      /* 20 */
    uint64_t _reserved; /* 24: must be 0 */
} ViberdenMemoryFaultOut;

VIBERDEN_STATIC_ASSERT(sizeof(ViberdenMemoryFaultOut) == 32, "ViberdenMemoryFaultOut size must be 32");
VIBERDEN_STATIC_ASSERT(VIBERDEN_ALIGNOF(ViberdenMemoryFaultOut) == 8, "ViberdenMemoryFaultOut align must be 8");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenMemoryFaultOut, _reserved) == 24, "ViberdenMemoryFaultOut._reserved offset");

/* 4. ViberdenHaltInfo (48 bytes, align 8) */
typedef struct ViberdenHaltInfo {
    uint32_t kind;                /*  0: 1..=10 */
    uint32_t opcode;              /*  4 */
    uint64_t fault_pc;            /*  8 */
    uint64_t fault_addr;          /* 16 */
    uint64_t fault_size;          /* 24 */
    uint32_t memory_access;       /* 32 */
    uint32_t memory_fault_kind;   /* 36 */
    uint32_t internal_fault_kind; /* 40 */
    uint16_t imm16;               /* 44 */
    uint16_t _reserved;           /* 46: must be 0 */
} ViberdenHaltInfo;

VIBERDEN_STATIC_ASSERT(sizeof(ViberdenHaltInfo) == 48, "ViberdenHaltInfo size must be 48");
VIBERDEN_STATIC_ASSERT(VIBERDEN_ALIGNOF(ViberdenHaltInfo) == 8, "ViberdenHaltInfo align must be 8");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenHaltInfo, _reserved) == 46, "ViberdenHaltInfo._reserved offset");

/* 5. ViberdenCpuConfig (80 bytes, align 8) */
typedef struct ViberdenCpuConfig {
    uint32_t abi_version;                      /*  0: 1 */
    uint32_t struct_size;                      /*  4: 80 */
    uint32_t cntfrq_el0;                       /*  8 */
    uint32_t address_space_bits;               /* 12: 12..=48 */
    uint32_t fastmem_address_space_bits;       /* 16 */
    uint32_t code_cache_size;                  /* 20 */
    uint32_t processor_id;                     /* 24 */
    uint32_t processor_count;                  /* 28: 1..=256 */
    ViberdenExclusiveMonitorHandle* exclusive_monitor; /* 32 */
    void*    fastmem_arena_ptr;                /* 40 */
    uint64_t fastmem_arena_size;               /* 48 */
    uint64_t cpu_jit_off_mask;                 /* 56 */
    uint64_t host_feature_mask;                /* 64 */
    uint8_t  enable_cycle_counting;            /* 72 */
    uint8_t  check_halt_on_memory_access;      /* 73 */
    uint8_t  detect_misaligned_vaddr;          /* 74 */
    uint8_t  fastmem_fault_site_mode;          /* 75 */
    uint32_t config_flags;                     /* 76 */
} ViberdenCpuConfig;

VIBERDEN_STATIC_ASSERT(sizeof(ViberdenCpuConfig) == 80, "ViberdenCpuConfig size must be 80");
VIBERDEN_STATIC_ASSERT(VIBERDEN_ALIGNOF(ViberdenCpuConfig) == 8, "ViberdenCpuConfig align must be 8");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenCpuConfig, config_flags) == 76, "ViberdenCpuConfig.config_flags offset");

/* 6. ViberdenDynarmicCallbacks (240 bytes, align 8; 8 + 29 * 8) */
typedef struct ViberdenDynarmicCallbacks {
    uint32_t abi_version; /*   0: 1 */
    uint32_t struct_size; /*   4: 240 */
    uint32_t (*memory_read_8)(void* user_data, uint64_t vaddr, uint8_t* out_val, ViberdenMemoryFaultOut* out_fault);                         /*   8 */
    uint32_t (*memory_read_16)(void* user_data, uint64_t vaddr, uint16_t* out_val, ViberdenMemoryFaultOut* out_fault);                       /*  16 */
    uint32_t (*memory_read_32)(void* user_data, uint64_t vaddr, uint32_t* out_val, ViberdenMemoryFaultOut* out_fault);                       /*  24 */
    uint32_t (*memory_read_64)(void* user_data, uint64_t vaddr, uint64_t* out_val, ViberdenMemoryFaultOut* out_fault);                       /*  32 */
    uint32_t (*memory_read_128)(void* user_data, uint64_t vaddr, uint64_t* out_lo, uint64_t* out_hi, ViberdenMemoryFaultOut* out_fault);     /*  40 */
    uint32_t (*memory_read_code)(void* user_data, uint64_t vaddr, uint32_t* out_opcode, ViberdenMemoryFaultOut* out_fault);                  /*  48 */
    uint32_t (*memory_read_exclusive_8)(void* user_data, uint64_t vaddr, uint8_t* out_val, ViberdenMemoryFaultOut* out_fault);               /*  56 */
    uint32_t (*memory_read_exclusive_16)(void* user_data, uint64_t vaddr, uint16_t* out_val, ViberdenMemoryFaultOut* out_fault);             /*  64 */
    uint32_t (*memory_read_exclusive_32)(void* user_data, uint64_t vaddr, uint32_t* out_val, ViberdenMemoryFaultOut* out_fault);             /*  72 */
    uint32_t (*memory_read_exclusive_64)(void* user_data, uint64_t vaddr, uint64_t* out_val, ViberdenMemoryFaultOut* out_fault);             /*  80 */
    uint32_t (*memory_read_exclusive_128)(void* user_data, uint64_t vaddr, uint64_t* out_lo, uint64_t* out_hi, ViberdenMemoryFaultOut* out_fault); /* 88 */
    uint32_t (*memory_write_8)(void* user_data, uint64_t vaddr, uint8_t val, ViberdenMemoryFaultOut* out_fault);                             /*  96 */
    uint32_t (*memory_write_16)(void* user_data, uint64_t vaddr, uint16_t val, ViberdenMemoryFaultOut* out_fault);                           /* 104 */
    uint32_t (*memory_write_32)(void* user_data, uint64_t vaddr, uint32_t val, ViberdenMemoryFaultOut* out_fault);                           /* 112 */
    uint32_t (*memory_write_64)(void* user_data, uint64_t vaddr, uint64_t val, ViberdenMemoryFaultOut* out_fault);                           /* 120 */
    uint32_t (*memory_write_128)(void* user_data, uint64_t vaddr, uint64_t lo, uint64_t hi, ViberdenMemoryFaultOut* out_fault);              /* 128 */
    uint32_t (*memory_write_exclusive_8)(void* user_data, uint64_t vaddr, uint8_t val, uint8_t expected, uint8_t* out_ok, ViberdenMemoryFaultOut* out_fault);   /* 136 */
    uint32_t (*memory_write_exclusive_16)(void* user_data, uint64_t vaddr, uint16_t val, uint16_t expected, uint8_t* out_ok, ViberdenMemoryFaultOut* out_fault); /* 144 */
    uint32_t (*memory_write_exclusive_32)(void* user_data, uint64_t vaddr, uint32_t val, uint32_t expected, uint8_t* out_ok, ViberdenMemoryFaultOut* out_fault); /* 152 */
    uint32_t (*memory_write_exclusive_64)(void* user_data, uint64_t vaddr, uint64_t val, uint64_t expected, uint8_t* out_ok, ViberdenMemoryFaultOut* out_fault); /* 160 */
    uint32_t (*memory_write_exclusive_128)(void* user_data, uint64_t vaddr, uint64_t val_lo, uint64_t val_hi, uint64_t exp_lo, uint64_t exp_hi, uint8_t* out_ok, ViberdenMemoryFaultOut* out_fault); /* 168 */
    uint32_t (*memory_clear_exclusive)(void* user_data);                                                                                     /* 176 */
    uint32_t (*is_read_only_memory)(void* user_data, uint64_t vaddr, uint8_t* out_is_ro);                                                    /* 184 */
    uint32_t (*data_cache_op)(void* user_data, uint32_t op, uint64_t value, ViberdenMemoryFaultOut* out_fault);                              /* 192 */
    uint32_t (*instruction_cache_op)(void* user_data, uint32_t op, uint64_t value);                                                          /* 200 */
    uint32_t (*isb_raised)(void* user_data);                                                                                                 /* 208 */
    uint32_t (*add_ticks)(void* user_data, uint64_t ticks);                                                                                  /* 216 */
    uint32_t (*get_ticks_remaining)(void* user_data, uint64_t* out_ticks);                                                                   /* 224 */
    uint32_t (*get_cntpct)(void* user_data, uint64_t* out_cntpct);                                                                           /* 232 */
} ViberdenDynarmicCallbacks;

VIBERDEN_STATIC_ASSERT(sizeof(ViberdenDynarmicCallbacks) == 240, "ViberdenDynarmicCallbacks size must be 240");
VIBERDEN_STATIC_ASSERT(VIBERDEN_ALIGNOF(ViberdenDynarmicCallbacks) == 8, "ViberdenDynarmicCallbacks align must be 8");
VIBERDEN_STATIC_ASSERT(offsetof(ViberdenDynarmicCallbacks, get_cntpct) == 232, "ViberdenDynarmicCallbacks.get_cntpct offset");

/* Exported C ABI v1 functions (18 symbols) */
uint32_t viberden_dynarmic_abi_info(ViberdenDynarmicAbiInfo* out_info);
int32_t  viberden_dynarmic_opt_bit_by_name(const char* name);

uint32_t viberden_dynarmic_monitor_create(uint32_t processor_count,
                                          ViberdenExclusiveMonitorHandle** out_monitor);
void     viberden_dynarmic_monitor_destroy(ViberdenExclusiveMonitorHandle* monitor);
uint32_t viberden_dynarmic_monitor_clear(ViberdenExclusiveMonitorHandle* monitor);
uint32_t viberden_dynarmic_monitor_clear_processor(ViberdenExclusiveMonitorHandle* monitor,
                                                   uint32_t processor_id);

uint32_t viberden_dynarmic_create(const ViberdenCpuConfig* config,
                                  const ViberdenDynarmicCallbacks* callbacks,
                                  ViberdenDynarmicHandle** out_handle);
/* Optional additive constructor enabling Dynarmic's absolute-offset software page table. */
uint32_t viberden_dynarmic_create_with_page_table(const ViberdenCpuConfig* config,
                                                  const ViberdenDynarmicCallbacks* callbacks,
                                                  void** page_table,
                                                  ViberdenDynarmicHandle** out_handle);
/* Optional additive constructor attaching both software page table and lock-free RO page bitmap
   for O(1) user-space ByCause fault classification (zero OS VirtualQuery syscalls). */
uint32_t viberden_dynarmic_create_with_fastmem_tables(const ViberdenCpuConfig* config,
                                                      const ViberdenDynarmicCallbacks* callbacks,
                                                      void** page_table,
                                                      uint64_t* ro_bitmap,
                                                      size_t ro_bitmap_words,
                                                      ViberdenDynarmicHandle** out_handle);
void     viberden_dynarmic_destroy(ViberdenDynarmicHandle* handle);
uint32_t viberden_dynarmic_run(ViberdenDynarmicHandle* handle,
                               void* call_user_data,
                               ViberdenHaltInfo* out_halt);
uint32_t viberden_dynarmic_step(ViberdenDynarmicHandle* handle,
                                void* call_user_data,
                                ViberdenHaltInfo* out_halt);
uint32_t viberden_dynarmic_halt_execution(ViberdenDynarmicHandle* handle);
uint32_t viberden_dynarmic_clear_halt(ViberdenDynarmicHandle* handle);
uint32_t viberden_dynarmic_get_context(const ViberdenDynarmicHandle* handle,
                                       ViberdenCpuContext* out_ctx);
uint32_t viberden_dynarmic_set_context(ViberdenDynarmicHandle* handle,
                                       const ViberdenCpuContext* ctx);
uint32_t viberden_dynarmic_set_tpidrro_el0(ViberdenDynarmicHandle* handle, uint64_t value);
uint32_t viberden_dynarmic_invalidate_cache_range(ViberdenDynarmicHandle* handle,
                                                  uint64_t addr,
                                                  uint64_t size);
uint32_t viberden_dynarmic_clear_cache(ViberdenDynarmicHandle* handle);
uint32_t viberden_dynarmic_clear_exclusive_state(ViberdenDynarmicHandle* handle);

/* Functions of an image with VIBERDEN_CFG_INTERPRET_COLD_BLOCKS (9 symbols). For the thread that owns
   the handle, not while it runs. */
typedef struct ViberdenCodeStats {
    uint64_t cold_stops;             /*  0: returns with VIBERDEN_HALT_COLD_BLOCK */
    uint64_t cold_runs;              /*  8: runs of blocks by the caller */
    uint64_t translations;           /* 16 */
    uint64_t translation_ns;         /* 24 */
    uint64_t longest_translation_ns; /* 32 */
} ViberdenCodeStats;
VIBERDEN_STATIC_ASSERT(sizeof(ViberdenCodeStats) == 40, "ViberdenCodeStats size must be 40");

/* 1: `run` goes on at `pc`. 0: the caller runs this block, and the run is counted. With `translate`
   it is always 1. */
uint32_t viberden_dynarmic_enter_cold_block(ViberdenDynarmicHandle* handle,
                                            uint64_t pc,
                                            uint32_t fpcr,
                                            uint32_t translate);
/* An exclusive load by the caller: `mark` before the load, `keep` with its value after it. */
uint32_t viberden_dynarmic_mark_exclusive(ViberdenDynarmicHandle* handle, uint64_t vaddr);
uint32_t viberden_dynarmic_keep_exclusive(ViberdenDynarmicHandle* handle, uint64_t lo, uint64_t hi);
/* An exclusive store by the caller, which uses the reservation up. If it was on `vaddr` and still
   held, those of all cores there end, and `store` is called with what memory must still hold. It
   makes the store and says whether it did. No core reserves anything until it returns, and it must
   not call back into the library. Returns what `store` returned, or 0 without a call. */
typedef uint32_t (*ViberdenExclusiveStoreFn)(void* store_data, uint64_t expected_lo, uint64_t expected_hi);
uint32_t viberden_dynarmic_store_exclusive(ViberdenDynarmicHandle* handle,
                                           uint64_t vaddr,
                                           ViberdenExclusiveStoreFn store,
                                           void* store_data);
uint32_t viberden_dynarmic_code_stats(const ViberdenDynarmicHandle* handle, ViberdenCodeStats* out_stats);

/* Translates blocks that `translated_blocks` named, in this run or another one of the same program,
   without running them, for about `budget_ns`. Those that the core has, and those whose code is not
   there, are passed over. Returns how many from the front it is done with, or
   VIBERDEN_AHEAD_FAILED, after which the core must not run. Not while it runs. */
#define VIBERDEN_AHEAD_FAILED 0xFFFFFFFFu
uint32_t viberden_dynarmic_translate_ahead(ViberdenDynarmicHandle* handle,
                                           void* call_user_data,
                                           const uint64_t* blocks,
                                           uint32_t count,
                                           uint64_t budget_ns);
/* The blocks that the core has a translation of. With `out_blocks == NULL` only their number. */
uint32_t viberden_dynarmic_translated_blocks(const ViberdenDynarmicHandle* handle,
                                             uint64_t* out_blocks,
                                             uint32_t capacity,
                                             uint32_t* out_count);
/* `on` != 0: from now on the core notes which blocks the guest runs. It finds each once through the
   dispatcher, so the next moments are slower. 0: it stops and forgets them. */
uint32_t viberden_dynarmic_watch_runs(ViberdenDynarmicHandle* handle, uint32_t on);
/* The blocks that ran since the watch began, in the order of their first run. One whose code changed
   meanwhile may come twice. With `out_blocks == NULL` only their number. */
uint32_t viberden_dynarmic_run_blocks(const ViberdenDynarmicHandle* handle,
                                      uint64_t* out_blocks,
                                      uint32_t capacity,
                                      uint32_t* out_count);

typedef struct ViberdenJitBlockEntry {
    uint64_t host_addr;        /*  0: host entrypoint address in code cache */
    uint64_t guest_pc;         /*  8: guest A64 starting PC */
    uint32_t host_size;        /* 16: emitted x86-64 block size in bytes */
    uint32_t fastmem_sites;    /* 20: emitted fastmem sites (recompile=1) */
    uint32_t page_table_sites; /* 24: emitted page-table sites (recompile=0) */
    uint32_t reserved;         /* 28: zero padding */
} ViberdenJitBlockEntry;
VIBERDEN_STATIC_ASSERT(sizeof(ViberdenJitBlockEntry) == 32, "ViberdenJitBlockEntry size must be 32");

/* Optional diagnostic symbol (dynarmic-fast): queries total compiled block count when
   `out_entries == NULL || capacity == 0`, or writes up to `capacity` entries sorted by host_addr. */
uint32_t viberden_dynarmic_dump_block_map(const ViberdenDynarmicHandle* handle,
                                          ViberdenJitBlockEntry* out_entries,
                                          uint32_t capacity,
                                          uint32_t* out_count);

/* Optional additive A32 C ABI v1 functions (13 symbols; discovered lazily via query_abi) */
uint32_t viberden_dynarmic_a32_query_abi(ViberdenDynarmicA32AbiInfo* out_info);
uint32_t viberden_dynarmic_a32_create(const ViberdenCpuConfig* config,
                                      const ViberdenDynarmicCallbacks* callbacks,
                                      size_t context_a32_size,
                                      ViberdenDynarmicA32Handle** out_handle);
/* Not one of the 13: optional, with the tables of viberden_dynarmic_create_with_fastmem_tables.
   They only tell the causes of a fault apart; the translated code does not read them. */
uint32_t viberden_dynarmic_a32_create_with_fastmem_tables(const ViberdenCpuConfig* config,
                                                          const ViberdenDynarmicCallbacks* callbacks,
                                                          void** page_table,
                                                          uint64_t* ro_bitmap,
                                                          size_t ro_bitmap_words,
                                                          size_t context_a32_size,
                                                          ViberdenDynarmicA32Handle** out_handle);
void     viberden_dynarmic_a32_destroy(ViberdenDynarmicA32Handle* handle);
uint32_t viberden_dynarmic_a32_run(ViberdenDynarmicA32Handle* handle,
                                   void* call_user_data,
                                   ViberdenHaltInfo* out_halt);
uint32_t viberden_dynarmic_a32_step(ViberdenDynarmicA32Handle* handle,
                                    void* call_user_data,
                                    ViberdenHaltInfo* out_halt);
uint32_t viberden_dynarmic_a32_halt_execution(ViberdenDynarmicA32Handle* handle);
uint32_t viberden_dynarmic_a32_clear_halt(ViberdenDynarmicA32Handle* handle);
uint32_t viberden_dynarmic_a32_get_context(const ViberdenDynarmicA32Handle* handle,
                                           size_t context_a32_size,
                                           ViberdenCpuContextA32* out_ctx);
uint32_t viberden_dynarmic_a32_set_context(ViberdenDynarmicA32Handle* handle,
                                           size_t context_a32_size,
                                           const ViberdenCpuContextA32* ctx);
uint32_t viberden_dynarmic_a32_set_tpidruro(ViberdenDynarmicA32Handle* handle, uint32_t value);
uint32_t viberden_dynarmic_a32_invalidate_cache_range(ViberdenDynarmicA32Handle* handle,
                                                      uint32_t addr,
                                                      uint32_t size);
uint32_t viberden_dynarmic_a32_clear_cache(ViberdenDynarmicA32Handle* handle);
uint32_t viberden_dynarmic_a32_clear_exclusive_state(ViberdenDynarmicA32Handle* handle);

#ifdef __cplusplus
}
#endif

#endif /* VIBERDEN_DYNARMIC_V1_H */
