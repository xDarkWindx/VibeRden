# Local Patches to Vendored `dynarmic-base`

## Upstream Source

- **Origin:** `Vibeden` commit `3c88b753` (upstream `dynarmic` tree).
- **Vendored scope:**
  - **A64 + shared IR/x64 backend** (`7267913`): ARM64 frontend, IR/optimization passes, and x86-64 JIT backend, built hermetically alongside vendored `third_party/xbyak` (7.40.1), `third_party/fmt` (12.1.0), and offline C++20 shims in `bridge/compat/`.
  - **A32 frontend + x64 backend** (`cb0233c`): 67 added ARM32/Thumb-16/Thumb-2 decoder, translator, and x86-64 backend files (4 backend + 63 frontend) plus 2 modified existing files (`backend/x64/emit_x64_memory.cpp.inc`, `interface/A32/config.h`) wired into `bridge/CMakeLists.txt` (adapted to VibeRden's `RegAlloc` and direct exclusive callback ABI).

## Local Patches Applied Relative to Upstream

### Shared / x64 Backend & A64

| Commit | Summary | Touched Files (under `dynarmic/`) |
| :--- | :--- | :--- |
| `583ad2a` | Mandatory `B3`/`B6`/`B8`/`D5`/`D7` correctness fixes (regalloc branch guard, host feature mask, MXCSR/FP rounding, exclusive monitor hooks, memory emission). | `backend/x64/{a64_emit_x64.cpp, a64_emit_x64.h, a64_emit_x64_memory.cpp, a64_interface.cpp, block_of_code.cpp, block_of_code.h, emit_x64_floating_point.cpp, emit_x64_memory.cpp.inc, emit_x64_memory.h, reg_alloc.cpp, reg_alloc.h}`, `interface/A64/config.h`, `interface/exclusive_monitor.h` |
| `ca1dd63` | C++20 bridge integration adjustments for `viberden_dynarmic_base`. | `backend/x64/{a32_emit_x64.h, a32_jitstate.h, a64_emit_x64.cpp}`, `frontend/A32/translate/translate_callbacks.h` |
| `4c84522` | Distinguish LSE retry `CheckBit` and clear `Step` halt bit on abort. | `backend/x64/a64_emit_x64.cpp`, `frontend/A64/translate/impl/load_store_exclusive.cpp`, `ir/terminal.h` |
| `5b8dab5` | Validate canonical aligned fetch PC before dispatch / RSB. | `backend/x64/{a64_emit_x64.cpp, a64_interface.cpp}`, `interface/A64/config.h` |
| `ea903b9` | Enforce natural alignment on ordered loads/stores (`B1`, `D19`). | `backend/x64/{a64_emit_x64_memory.cpp, emit_x64_memory.cpp.inc}`, `interface/A64/config.h` |
| `5adbe9d` | Fix `EmitFPRoundThunk` unpacking and suppress `IXC` on non-exact `FRINT` (`B7`, `D50`). | `backend/x64/{emit_x64_floating_point.cpp, emit_x64_vector_floating_point.cpp}` |
| `401a0ea` | Cap A64 basic blocks at 64 instructions for bounded tick slices. | `frontend/A64/translate/a64_translate.cpp` |
| `a8f7de0` | Fix `SDIV32`/0, SM4 pointer load, `SQSHLU`, `FRINT`/`FRSQRTE` `IXC`, and `MRS CNTVCT`/`DAIF`. | `backend/x64/{emit_x64_data_processing.cpp, emit_x64_floating_point.cpp, emit_x64_sm4.cpp, emit_x64_vector.cpp, emit_x64_vector_floating_point.cpp}`, `frontend/A64/translate/impl/system.cpp` |
| `2c26ff9` | Implement A64 `SQRSHL`/`UQRSHL`, `SQDMLAL`/`SQDMLSL`/`SQDMULL`, and scalar `SQRSHRN`/`UQRSHRN`. | `frontend/A64/decoder/a64.inc`, `frontend/A64/translate/impl/{impl.h, simd_scalar_shift_by_immediate.cpp, simd_scalar_three_same.cpp, simd_scalar_x_indexed_element.cpp, simd_three_different.cpp, simd_three_same.cpp, simd_vector_x_indexed_element.cpp}` |
| `880dc11` | Allocate Win64 ABI 32-byte shadow space in SEH fastmem handler. | `backend/x64/exception_handler_windows.cpp` |
| (`UserCallbacks::TranslationRaised`) | Tell when the core stops its guest to translate code (`TranslationNotice`), in A64 and A32. | `backend/x64/{a32_interface.cpp, a64_interface.cpp}`, `interface/{A32,A64}/config.h` |

### A32 Frontend & x64 Backend

| Commit | Summary | Touched Files (under `dynarmic/`) |
| :--- | :--- | :--- |
| `cb0233c` | Initial A32 vendoring + adaptation to VibeRden `RegAlloc` and direct exclusive callback ABI. | `backend/x64/{a32_emit_x64.cpp, a32_emit_x64_memory.cpp, a32_interface.cpp, a32_jitstate.cpp, emit_x64_memory.cpp.inc}`, `interface/A32/config.h` + 63 A32 frontend files |
| `7e27d5a` | Wire A32 memory emission for additive A32 C ABI v1 callbacks. | `backend/x64/a32_emit_x64_memory.cpp` |
| `05fef6f` | Replace `UNREACHABLE` abort in `EmitCoprocessorException` with fail-closed trap dispatch. | `backend/x64/a32_emit_x64.cpp` |
| `0d921df` | Fix `EmitCoprocessorException` MXCSR/PC/ticks, port `[D5]` `LinkBlock` guard and `SwitchMxcsrOnEntry`, fix Thumb-2 `NoExecuteFault` straddling and 32-bit opcode reporting, wire `host_feature_mask`/`enable_regalloc_branch_guard`. | `backend/x64/{a32_emit_x64.cpp, a32_interface.cpp}`, `frontend/A32/translate/{a32_translate.h, impl/coprocessor.cpp, impl/thumb32_coprocessor.cpp}`, `interface/A32/config.h` |
| `4a363c3` | Trap rejected ARM and Thumb-2 `LDC`/`STC` at frontend (`CompileLoadWords`/`CompileStoreWords`) with exact PC/opcode/ticks and preserved `FPSCR`. | `frontend/A32/translate/impl/{coprocessor.cpp, thumb32_coprocessor.cpp}` |

## Auditing Local Divergence

To inspect all commits and diffs applied to this directory since initial vendoring:

```sh
git log --stat 7267913..HEAD -- crates/viberden-cpu-dynarmic/third_party/dynarmic-base
```
