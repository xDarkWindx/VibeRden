# Etapa 1.0 — Desenho Consolidado de Contratos da Fase 1 (1.0.1–1.0.6)

Arquivo de passagem descartável da Etapa 1.0 (`git rm` ao encerrar a preparação da Fase 1).
Branch isolada: `feat/phase1-contracts` em `E:\GitRepos\VibeRden-wt\phase1-integ` (base `a09b5ae`; `E:\GitRepos\VibeRden` na `dev` intacto).
**Estado:** 100% desenho (zero código Rust/C ou `Cargo.toml` alterado ainda). Todos os 5 lotes individuais (1.0.1–1.0.5) foram revisados por revisores independentes e aprovados com **0 `[B]`** antes desta consolidação.

## Sumário

1. [Mapa da Etapa 1.0 e fronteiras de crates](#1-mapa-da-etapa-10-e-fronteiras-de-crates)
2. [Lote 1.0.1 — `viberden-types::cpu::{context, halt}`](#2-lote-101--viberden-typescpucontext-halt)
3. [Lote 1.0.2 — `viberden-types::cpu::{interrupt, core, env}` + `docs/architecture.md` §6.1](#3-lote-102--viberden-typescpuinterrupt-core-env--docsarchitecturemd-61)
4. [Lote 1.0.3 — `viberden-cpu-dynarmic` (ABI C v1 e ilha `unsafe`)](#4-lote-103--viberden-cpu-dynarmic-abi-c-v1-e-ilha-unsafe)
5. [Lote 1.0.4 — `viberden-memory-model::guest_access` (`GuestMemoryAccess`, `GuestPod`, `GuestPtr<T>`)](#5-lote-104--viberden-memory-modelguest_access)
6. [Lote 1.0.5 — `viberden-hw-spec::platform`](#6-lote-105--viberden-hw-specplatform)
7. [Lote 1.0.6 — Checagem cruzada, posse exclusiva e abertura dos 5 worktrees da Rodada 1](#7-lote-106--checagem-cruzada-posse-exclusiva-e-abertura-dos-5-worktrees-da-rodada-1)

---

## 1. Mapa da Etapa 1.0 e fronteiras de crates

| Lote | Crate / Camada | Dependências | Entra no `Cargo.toml`? | Revisão de desenho |
| --- | --- | --- | --- | --- |
| **1.0.1** | `viberden-types` (Camada 1 `pure`) | Nenhuma | Já está | Aprovado (`2ff38df`, 0 `[B]`) |
| **1.0.2** | `viberden-types` (Camada 1 `pure`) + `docs/architecture.md` §6.1 | Nenhuma | Já está | Aprovado (`81ef10d`, 0 `[B]`) |
| **1.0.3** | `viberden-cpu-dynarmic` (Camada 2 `unsafe-island`, sem CMake/C++ ainda) | `viberden-types` | Sim (com testes reais) | Aprovado (`6db1db2`, 0 `[B]`) |
| **1.0.4** | `viberden-memory-model` (Camada 1 `pure`) | `viberden-types`, `viberden-policy` | Já está | Aprovado (`0b7ed5a`, 0 `[B]`) |
| **1.0.5** | `viberden-hw-spec` (Camada 1 `pure`, `layer = "pure"`) | `viberden-types` | Sim (com testes reais) | Aprovado (`9ee17dd`, 0 `[B]`) |
| **1.0.6** | Checagem cruzada + mapa de posse para 5 worktrees da Rodada 1 | — | — | Revisão cruzada |

**Regra anti-crate-vazio (`xtask/src/main.rs:279-291`):** `viberden-cpu-interp`, `viberden-host-mem` e `viberden-hos` **não** entram vazios na Etapa 1.0; cada um entra em `[workspace].members` no seu primeiro lote real testável da Rodada 1.

**Restrições transversais a todos os lotes:**
- Crates da Camada 1 mantêm `#![forbid(unsafe_code)]` e zero dependências C/OS/gráficas.
- Zero `unwrap`/`expect`/`panic`/`indexing_slicing`/`arithmetic_side_effects`/`cast_possible_truncation`/`cast_possible_wrap`/`cast_sign_loss`/`allow_attributes` em produção.
- Zero campos específicos de `x86_64` ou do host em tipos da Camada 1 ou na ABI C v1 (`docs/architecture.md` §15).
- Cada lote de implementação respeita o teto de ~400 LOC de produção, 1 efeito por commit, `cargo-mutants` com `caught > 0`, `missed == 0`, `timeout == 0` e revisão independente do diff.

---

## 2. Lote 1.0.1 — `viberden-types::cpu::{context, halt}`

- **Superfície:** `Contrato` (`pub` API em `viberden-types`, Camada 1 `#![forbid(unsafe_code)]`).
- **Arquivos:** `crates/viberden-types/src/lib.rs`, `crates/viberden-types/src/cpu/{mod.rs, context.rs, halt.rs}`.

### 2.1 `viberden_types::cpu::context`
- `pub const GPR_COUNT: usize = 31;` (`X0..X30`) e `pub const SIMD_COUNT: usize = 32;` (`V0..V31`).
- `Pstate(u32)` (`#[repr(transparent)]`, `Debug`, `Default`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`):
  - `N_BIT = 0x8000_0000`, `Z_BIT = 0x4000_0000`, `C_BIT = 0x2000_0000`, `V_BIT = 0x1000_0000`, `NZCV_MASK = 0xF000_0000`.
  - Métodos `const`: `new(raw: u32)`, `raw(self) -> u32`, `n/z/c/v(self) -> bool`, `nzcv_bits(self) -> u32`, `with_nzcv(self, n: bool, z: bool, c: bool, v: bool) -> Self` (preserva bits fora de `NZCV_MASK`).
- `FpRoundingMode` (`Debug`, `Default`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`): `TieEven` (`0b00`, padrão), `PlusInfinity` (`0b01`), `MinusInfinity` (`0b10`), `Zero` (`0b11`).
- `Fpcr(u32)` (`#[repr(transparent)]`, `Debug`, `Default`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`):
  - `AHP_BIT = 0x0400_0000` (bit 26), `DN_BIT = 0x0200_0000` (bit 25), `FZ_BIT = 0x0100_0000` (bit 24, §6.2), `RMODE_MASK = 0x00C0_0000` (bits 23..22), `FZ16_BIT = 0x0008_0000` (bit 19, ARMv8.2-FP16).
  - Métodos `const`: `new(raw: u32)`, `raw(self) -> u32`, `ahp/dn/fz/fz16(self) -> bool`, `rounding_mode(self) -> FpRoundingMode`. Preserva todos os bits brutos em `raw()`.
- `Fpsr(u32)` (`#[repr(transparent)]`, `Debug`, `Default`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`):
  - `QC_BIT = 0x0800_0000` (bit 27, saturação SIMD), `IDC_BIT = 0x0000_0080` (bit 7), `IXC_BIT = 0x0000_0010` (bit 4), `UFC_BIT = 0x0000_0008` (bit 3), `OFC_BIT = 0x0000_0004` (bit 2), `DZC_BIT = 0x0000_0002` (bit 1), `IOC_BIT = 0x0000_0001` (bit 0).
  - `EXCEPTION_MASK = 0x0000_009F` (as 6 flags IEEE-754) e `CUMULATIVE_MASK = 0x0800_009F` (`QC | EXCEPTION_MASK`).
  - Métodos `const`: `new(raw: u32)`, `raw(self) -> u32`, `qc/idc/ixc/ufc/ofc/dzc/ioc(self) -> bool`, `has_any_exception(self) -> bool` (`EXCEPTION_MASK`), `has_any_cumulative_flag(self) -> bool` (`CUMULATIVE_MASK`), `union_cumulative(self, other: Self) -> Self` (OR apenas sobre `CUMULATIVE_MASK`, preservando bits reservados de `self`). Preserva todos os bits brutos em `raw()` para o `viberden-cpu-oracle` (§6.2).
- `CpuContext` (`#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]`):
  - Campos públicos: `x: [u64; GPR_COUNT]`, `sp: u64`, `pc: GuestVAddr`, `pstate: Pstate`, `v: [u128; SIMD_COUNT]` (little-endian: lane 0 = bits `0..63`, lane 1 = bits `64..127`), `fpcr: Fpcr`, `fpsr: Fpsr`, `tpidr_el0: u64`, `tpidrro_el0: u64`.
  - Acessores checados (sem indexação que possa dar panic): `gpr(index: u8) -> Option<u64>`, `set_gpr(index: u8, value: u64) -> bool`, `simd(index: u8) -> Option<u128>`, `set_simd(index: u8, value: u128) -> bool`, `simd_u64_pair(index: u8) -> Option<[u64; 2]>`, `set_simd_u64_pair(index: u8, pair: [u64; 2]) -> bool`.
  - Helpers `const fn`: `u128_to_le_u64_pair(u128) -> [u64; 2]` e `u128_from_le_u64_pair([u64; 2]) -> u128` via desestruturação de `to_le_bytes`/`from_le_bytes`.

### 2.2 `viberden_types::cpu::halt`
- `InterruptMask(u32)` (`#[repr(transparent)]`, `Copy`, `Eq`, `Hash`, `Default`, `Display`):
  - `NONE (0)`, `IRQ (1 << 0)` (kernel/timer/IPI → scheduler), `PAUSE (1 << 1)` (`SessionCoordinator` → fronteira de pausa §3.1/§9.2), `STOP (1 << 2)` (`SessionCoordinator` → `StoppingProducers` §3), `BREAK_LOOP (1 << 3)` (scheduler/debugger → quebra local de fatia), `ALL_KNOWN (0x0000_000F)`.
  - `from_bits(bits: u32) -> Option<Self>` (falha fechado em bits desconhecidos), `bits()`, `is_empty()`, `contains()`, `intersects()`, `union()`, `difference()`.
- `ActiveInterrupts(NonZeroU32)` (`#[repr(transparent)]`, `Copy`, `Eq`, `Hash`, `Display`, nicho de 4 bytes em `Option<ActiveInterrupts>`):
  - Torna `HaltReason::Interrupt` vazio irrepresentável em compilação.
  - `new(mask: InterruptMask) -> Option<Self>`, `from_bits(bits: u32) -> Option<Self>`, `mask()`, `bits()`, `contains()`, `intersects()`.
- `MemoryAccessKind` (`Read | Write | Execute`), `MemoryFaultKind` (`Unmapped | PermissionDenied | Alignment | HostArenaFault`), `CpuMemoryFault { addr: GuestVAddr, size: ByteLen, access: MemoryAccessKind, kind: MemoryFaultKind }`, `InternalFaultKind` (`FfiCallbackPanic | BackendError | InvalidState`) — todos `Copy`, `Eq`, `Hash`, `Display`.
- `HaltReason` (`#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]`, `Display`):
  1. `StepComplete` — `step()` aposentou 1 instrução normalmente.
  2. `TicksExhausted` — término normal de orçamento determinístico de ciclos/ticks em `run()` (`InterpA64::run()`, `Dynarmic::A64::Jit::Run()` devolvendo `HaltReason(0)`, §3.1 e §6.2).
  3. `Interrupt(ActiveInterrupts)` — parada assíncrona não-vazia.
  4. `Svc { imm: u16 }` — `SVC #imm16`; **`context.pc == svc_pc + 4`**.
  5. `Breakpoint { pc: GuestVAddr, imm: u16 }` — `BRK #imm16`; **`context.pc == pc`** (ponte `dynarmic` rebobina `pc + 4 → pc` e extrai `imm16 = (opcode >> 5) & 0xFFFF`).
  6. `UndefinedInstruction { pc: GuestVAddr, opcode: u32 }` — codificação arquiteturalmente indefinida (§6.2); **`context.pc == pc`** (rebobinada na ponte `dynarmic`).
  7. `UnsupportedInstruction { pc: GuestVAddr, opcode: u32 }` — codificação AArch64 válida ainda não implementada (§6.2); **`context.pc == pc`**.
  8. `MemoryFault { pc: GuestVAddr, fault: CpuMemoryFault }` — falta estruturada (§6.3 item 4); **`context.pc == pc`** em modo preciso (obrigatório em `exact`/`verify`/`InterpA64`/`NoExecuteFault`/`check_halt_on_memory_access = true`; em eventual modo rápido futuro com `check_halt_on_memory_access = false`, proibido em `verify`, `pc` reporta fronteira do bloco).
  9. `InternalFault(InternalFaultKind)` — erro fatal de backend/FFI (§6.3 item 2, sem panic cruzando FFI).
- **Fronteira 1.0.1 → 1.0.3:** `Dynarmic::HaltReason::CacheInvalidation` é consumido internamente em `run()` (e resulta em `StepComplete` em `step()`); parada síncrona tem prioridade sobre `Interrupt`, preservando o bit pendente no `CpuInterruptController`.

---

## 3. Lote 1.0.2 — `viberden-types::cpu::{interrupt, core, env}` + `docs/architecture.md` §6.1

- **Superfície:** `Contrato` (`pub` API em `viberden-types`, Camada 1 `#![forbid(unsafe_code)]`, ~320 LOC + sincronização de `docs/architecture.md` §6.1).
- **Arquivos:** `crates/viberden-types/src/{lib.rs, cpu/{mod.rs, interrupt.rs, core.rs, env.rs}}`, `docs/architecture.md` (§6.1).

### 3.1 `InterruptWake`, `CpuInterruptController` (dono único) e `CpuInterruptHandle` (produtores)
- Separação de capacidades em tempo de compilação (elimina *split-brain*):
  - `pub trait InterruptWake: Send + Sync { fn wake_core(&self, mask: InterruptMask); }` (caminho frio; `InterpA64` usa `None`; `DynarmicA64` injeta hook UAF-free chamando `viberden_dynarmic_halt_execution`).
  - `CpuInterruptController` (**não-`Clone`**, `Send + Sync`, posse exclusiva do backend `CpuCore`): `new(wake: Option<Arc<dyn InterruptWake>>) -> Self`, `handle(&self) -> CpuInterruptHandle`, `pending(&self) -> InterruptMask`, `active(&self) -> Option<ActiveInterrupts>`, `clear(&mut self, mask: InterruptMask)` (`fetch_and(!mask.bits(), SeqCst)`, exposto externamente apenas via `CpuCore::clear_interrupt`).
  - `CpuInterruptHandle` (`Clone + Send + Sync`, **sem `clear`**): `request(&self, mask: InterruptMask)` (no-op se `mask.is_empty()`; caso contrário `fetch_or(mask.bits(), SeqCst)` **estritamente antes** de `wake_core(mask)`), `pending(&self) -> InterruptMask`, `active(&self) -> Option<ActiveInterrupts>`.
  - Isolamento de linha de cache: `Arc<CachePadded<AtomicU32>>` (`viberden_types::CachePadded`, §15).

### 3.2 Protocolo `SeqCst` anti-lost-wakeup e `EXT` espúrio (§5.3 regra 2 + ARM64 §15)
- **Produtor:** `(P1) pending.fetch_or(mask, SeqCst)` → `(P2) wake_core(mask)` → `viberden_dynarmic_halt_execution` (`Atomic::Or` `SeqCst` em `UserDefined1`).
- **Consumidor (`DynarmicA64::run()`):**
  - `(C0)` Checa `controller.active()`: se `Some(active)` retorna `HaltReason::Interrupt(active)`; em seguida checa `env.ticks_remaining() == 0`: se zero, retorna `HaltReason::TicksExhausted` sem entrar no JIT (alinhando `InterpA64` e `DynarmicA64` em `verify-base`).
  - `(C1)` `viberden_dynarmic_clear_halt` (`ClearHalt(UserDefined1)`, `SeqCst`).
  - `(C2)` Recheca `controller.active()`: se `Some(active)`, retorna `HaltReason::Interrupt(active)` sem entrar em `jit->Run()`.
  - `(C3)` Chama `viberden_dynarmic_run`.
  - `(C4)` Se sair apenas por `ExternalInterrupt` com `controller.active() == None` (wake atrasado/espúrio após `clear_interrupt`), **reitera a partir de `(C0)`**.
- **Consumidor (`DynarmicA64::step()`):** executa `(C0) pending → (C1) ClearHalt(UserDefined1) → (C2) recheck pending → (C3) viberden_dynarmic_step`, com retry `(C4)` se sair apenas por `ExternalInterrupt` sem aposentar instrução e `pending == NONE`; se a instrução aposentou concorrentemente com `UserDefined1`, retorna `StepComplete` preservando `pending`.
- **Prova (`S` = ordem total `SeqCst`):** `P1 <S P2` e `C1 <S C2`. Se `P1 <S C2`, `(C2)` observa `pending` e sai; se `C2 <S P1`, então `C1 <S P2` e `UserDefined1` permanece armado forçando `(C3)` a sair imediatamente. Zero *lost wakeup* em `x86_64` e `aarch64`.

### 3.3 `CpuCore` e `CpuEnv` (estritamente não-reentrante)
```rust
pub trait CpuCore {
    fn run(&mut self, env: &mut impl CpuEnv) -> HaltReason;
    fn step(&mut self, env: &mut impl CpuEnv) -> HaltReason;
    fn context(&self) -> CpuContext;
    fn set_context(&mut self, ctx: &CpuContext);
    fn set_tpidrro_el0(&mut self, val: u64);
    fn interrupt_handle(&self) -> CpuInterruptHandle;
    fn clear_interrupt(&mut self, mask: InterruptMask);
    fn invalidate_cache_range(&mut self, addr: GuestVAddr, len: ByteLen); // satura no limite u64
    fn clear_cache(&mut self);
    fn clear_exclusive_state(&mut self);
}
```
- `CpuCore` não é *dyn-compatible* por construção (`&mut impl CpuEnv` impede `dyn CpuCore` no caminho quente).
- `DataCacheOp` (9 variantes alinhadas a `dynarmic/config.h:57-76`: `CleanAndInvalidateBySetWay`, `CleanAndInvalidateByVaToPoC`, `CleanBySetWay`, `CleanByVaToPoC`, `CleanByVaToPoU`, `CleanByVaToPoP`, `InvalidateBySetWay`, `InvalidateByVaToPoC`, `ZeroByVa`) e `InstructionCacheOp` (3 variantes: `InvalidateByVaToPoU`, `InvalidateAllToPoU`, `InvalidateAllToPoUInnerShareable`), ambos com `Display`.
- `CpuEnv` (sem `CallSVC` nem `ExceptionRaised` — tudo retorna via `HaltReason`):
  - `read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault>`
  - `read_u8/u16/u32/u64/u128(&mut self, addr: GuestVAddr) -> Result<..., CpuMemoryFault>` (little-endian: `u128` = `[low64, high64]` em `[addr, addr + 8]`)
  - `write_u8/u16/u32/u64/u128(&mut self, addr: GuestVAddr, value: ...) -> Result<(), CpuMemoryFault>`
  - `write_exclusive_u8/u16/u32/u64/u128(&mut self, addr: GuestVAddr, value: ..., expected: ...) -> Result<bool, CpuMemoryFault>` (`Ok(true)`=gravou, `Ok(false)`=reserva perdida, `Err`=falta)
  - `instruction_barrier(&mut self) {}`
  - `data_cache_op(&mut self, op: DataCacheOp, addr: GuestVAddr) -> Result<(), CpuMemoryFault>` (sem default silencioso; `DC ZVA` alinha `addr & !63` para baixo ao bloco de 64 B `DCZID_EL0`)
  - `instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr)`
  - `add_ticks(&mut self, ticks: u64)`, `ticks_remaining(&self) -> u64`, `cntpct_el0(&self) -> u64`, `cntfrq_el0(&self) -> u32` *(constante de plataforma/sessão alinhada 1:1 a `PlatformFacts::cntfrq_hz: u32` e `ViberdenCpuConfig::cntfrq_el0: u32`)*
  - `is_read_only_memory(&self, _addr: GuestVAddr) -> bool { false }` (caminho frio de tradução JIT; `false` obrigatório em `exact`/`verify`).

### 3.4 Diff proposto para `docs/architecture.md` §6.1 *(aplicado somente na implementação do Lote 1.0.2)*
```diff
 ### 6.1 Interface única `CpuCore`
 Tanto o interpretador puro (`viberden-cpu-interp`) quanto o JIT (`viberden-cpu-dynarmic`) expõem
-exatamente o mesmo contrato (selecionado via enum fechado, sem `dyn` no caminho quente):
+exatamente o mesmo contrato em `viberden-types::cpu` (selecionado via genérico ou enum fechado;
+`CpuCore` não é *dyn-compatible* por construção, impedindo `dyn` no caminho quente):
 - `run(&mut self, env: &mut impl CpuEnv) -> HaltReason`
 - `step(&mut self, env: &mut impl CpuEnv) -> HaltReason`
 - `context(&self) -> CpuContext` / `set_context(&mut self, ctx: &CpuContext)`
 - `set_tpidrro_el0(&mut self, val: u64)`
-- `signal_interrupt(&self)` (atômico, chamável de outra thread)
-- `invalidate_cache_range(&mut self, addr: GuestVAddr, size: u64)` / `clear_cache(&mut self)`
+- `interrupt_handle(&self) -> CpuInterruptHandle` (somente produtor: `Clone + Send + Sync`,
+  `Arc<CachePadded<AtomicU32>>` + `Option<Arc<dyn InterruptWake>>` no caminho frio, sem `clear`;
+  ordenação `SeqCst` sem *lost wakeup* em ARM64 conforme §5.3 regra 2 e §15) e
+  `clear_interrupt(&mut self, mask: InterruptMask)` (limpeza exclusiva pelo dono via `CpuInterruptController`)
+- `invalidate_cache_range(&mut self, addr: GuestVAddr, len: ByteLen)` / `clear_cache(&mut self)`
+- `clear_exclusive_state(&mut self)` (limpa reserva LL/SC no context switch, exceção e retomada §9.2)
+
+O ambiente `CpuEnv` (passado como `&mut impl CpuEnv`) é **estritamente não-reentrante**: `SVC` e
+exceções (`BRK`, `Undefined`, `Unsupported`, `MemoryFault`, `InternalFault`) retornam via
+`HaltReason` e nunca reentram no kernel de dentro de um callback JIT. Expõe apenas: `read_code`,
+`read_u8..u128`, `write_u8..u128`, `write_exclusive_u8..u128` (`Result<..., CpuMemoryFault>`),
+`instruction_barrier`, `data_cache_op(DataCacheOp, GuestVAddr) -> Result<(), CpuMemoryFault>`,
+`instruction_cache_op(InstructionCacheOp, GuestVAddr)`, `add_ticks`, `ticks_remaining`,
+`cntpct_el0`, `cntfrq_el0` (`u32`, §14.1 item 5) e `is_read_only_memory` (padrão conservador `false`).
```

---

## 4. Lote 1.0.3 — `viberden-cpu-dynarmic` (ABI C v1 e ilha `unsafe`)

- **Superfície:** `Contrato` (ABI C v1 `include/viberden_dynarmic_v1.h` + tipos/conversões/validações/trampolim/wake em `crates/viberden-cpu-dynarmic/src/{lib.rs, abi.rs, convert.rs, library.rs, trampoline.rs, wake.rs}`, `layer = "unsafe-island"`, dependência única `viberden-types` — **sem `libloading` nem CMake/C++ ainda**; `library.rs` testa a unicidade via vtable injetada/mock, ficando `libloading` + compilação de `dynarmic-base` para a Frente B na Rodada 1).
- **Handshake fechado (`VIBERDEN_DYNARMIC_ABI_VERSION = 1`):** `viberden_dynarmic_abi_info` valida `abi_version`, todos os 6 tamanhos de structs, `image_kind` (`1 = Base`, `2 = Fast`, `3 = Arm64`), `backend_arch` (`1 = x86_64`, `2 = aarch64`), `flags == 0` e `_reserved == 0`.
- **No máximo 1 biblioteca por processo (`PolicyBoundary::Process`):** `ImageRegistry` / `ProcessImageGuard` permite reutilizar a mesma variante entre `Session`s sequenciais e falha fechado (`AnotherImageAlreadyLoaded`) se outra variante for pedida.

### 4.1 Structs `#[repr(C)]` verificados (`const` assert + `static_assert`, align 8, zero padding implícito)
1. **`ViberdenDynarmicAbiInfo` (128 B):** `abi_version (0)`, `struct_size=128 (4)`, `image_kind (8)`, `backend_arch (12)`, `config_struct_size=80 (16)`, `callbacks_struct_size=192 (20)`, `context_struct_size=808 (24)`, `halt_info_struct_size=48 (28)`, `memory_fault_out_struct_size=32 (32)`, `flags=0 (36)`, `supported_jit_off_mask: u64 (40)`, `supported_host_feature_mask: u64 (48)`, `build_id: [u8; 64] (56)`, `_reserved: [u8; 8] (120)`.
2. **`ViberdenCpuContext` (808 B):** `x: [u64; 31] (0)`, `sp (248)`, `pc (256)`, `v: [[u64; 2]; 32] (264, little-endian [lo, hi])`, `tpidr_el0 (776)`, `tpidrro_el0 (784)`, `pstate (792)`, `fpcr (796)`, `fpsr (800)`, `_reserved: u32=0 (804)`.
   - `DynarmicA64::try_context(&self) -> Result<CpuContext, DynarmicAbiError>` é a API falível; `CpuCore::context(&self)` delega sem `panic!`/`unwrap()` usando atômicos interiores (`context_read_failures: AtomicU64`, `pending_internal_fault: AtomicU8` com `0 = None, 1..=3 = InternalFaultKind`, sem `&mut self` nem `UnsafeCell`): em erro, incrementa o contador, loga, arma `BackendError` e retorna `CpuContext::default()`.
3. **`ViberdenMemoryFaultOut` (32 B):** `addr: u64 (0)`, `size: u64 (8)`, `access: u32 (16, 1..=3)`, `kind: u32 (20, 1..=4)`, `_reserved: u64=0 (24)`.
4. **`ViberdenHaltInfo` (48 B):** `kind: u32 (0, 1..=9)`, `opcode: u32 (4)`, `fault_pc: u64 (8)`, `fault_addr: u64 (16)`, `fault_size: u64 (24)`, `memory_access: u32 (32)`, `memory_fault_kind: u32 (36)`, `internal_fault_kind: u32 (40)`, `imm16: u16 (44)`, `_reserved: u16=0 (46)`.
   - Mapeia 1:1 todas as 9 variantes de `HaltReason` (`1=StepComplete`, `2=TicksExhausted`, `3=ExternalInterrupt` sem máscara paralela, `4=Svc`, `5=Breakpoint`, `6=UndefinedInstruction`, `7=UnsupportedInstruction`, `8=MemoryFault`, `9=InternalFault`).
   - **Ponte C++ é dona única** de `CallSVC` (`UserDefined2`), `ExceptionRaised` (`UserDefined3`), rebobinamento `jit->SetPC(pc)` em `Breakpoint`/`Undefined`/`Unsupported`, extração `BRK #imm16 = (opcode >> 5) & 0xFFFF` via `memory_read_code(pc)`, reconsulta de `memory_read_code(pc)` em `NoExecuteFault` (preservando `Unmapped` vs `PermissionDenied` mesmo em bloco cacheado), consumo interno de `CacheInvalidation` e prioridade síncrono > assíncrono.
5. **`ViberdenCpuConfig` (80 B):** `abi_version=1 (0)`, `struct_size=80 (4)`, `cntfrq_el0: u32 (8, !=0)`, `address_space_bits: u32 (12, 12..=48)`, `fastmem_address_space_bits: u32 (16)`, `code_cache_size: u32 (20)`, `processor_id: u32 (24, < processor_count)`, `processor_count: u32 (28, 1..=256)`, `exclusive_monitor: *mut ViberdenExclusiveMonitorHandle (32, !=NULL)`, `fastmem_arena_ptr: *mut c_void (40)`, `fastmem_arena_size: u64 (48)`, `cpu_jit_off_mask: u64 (56)`, `host_feature_mask: u64 (64)`, `enable_cycle_counting: u8 (72)`, `check_halt_on_memory_access: u8 (73)`, `detect_misaligned_vaddr: u8 (74)`, `fastmem_fault_site_mode: u8 (75)`, `config_flags: u32 (76, bits 0..=8)`.
   - **Fastmem fechado:** se `fastmem_arena_ptr == NULL`, exige `fastmem_address_space_bits == 0` e `fastmem_arena_size == 0`; se `fastmem_arena_ptr != NULL`, exige `12 <= fastmem_address_space_bits <= address_space_bits` e `fastmem_arena_size == (1u64 << fastmem_address_space_bits)` (potência de 2 exata); a ponte configura sempre `silently_mirror_fastmem = false`.
   - **`cpu_jit_off_mask` (bits `0..=18` alinhados a `jit_opt_off.h:23-54`) e `host_feature_mask` (bits `0..=10`):** validados contra `abi_info.supported_*_mask`; `viberden_dynarmic_opt_bit_by_name(name) -> i32` resolve nome → bit ou `-1`.
6. **`ViberdenDynarmicCallbacks` (192 B):** `abi_version=1 (0)`, `struct_size=192 (4)` + **23 ponteiros obrigatórios não-nulos** (offsets `8..192`, sem `user_data` fixo e sem `call_svc`/`exception_raised`; são 23 frente aos 24 métodos de `CpuEnv` porque `cntfrq_el0` é entregue uma vez em `ViberdenCpuConfig::cntfrq_el0` e invariante em relação a `CpuEnv::cntfrq_el0()`), todos retornando `uint32_t` (`ViberdenCallbackStatus`: `0=Ok`, `1=Fault`, `2=Panic`): `memory_read_{8,16,32,64,128,code}`, `memory_write_{8,16,32,64,128}`, `memory_write_exclusive_{8,16,32,64,128}`, `is_read_only_memory`, `data_cache_op` (`1..=9`), `instruction_cache_op` (`1..=3`), `isb_raised`, `add_ticks`, `get_ticks_remaining`, `get_cntpct`.
   - `void* call_user_data` é passado por chamada em `viberden_dynarmic_run` / `viberden_dynarmic_step`.
   - Trampolim `extern "C"` sem unwind usa `catch_unwind` → `VIBERDEN_CB_PANIC` → `HaltReason::InternalFault(FfiCallbackPanic)`.

### 4.2 Tabela de 18 símbolos C, `ExclusiveMonitor` compartilhado e `DynarmicWakeState`
- **18 símbolos:** `abi_info`, `opt_bit_by_name`, `monitor_create`, `monitor_destroy`, `monitor_clear`, `monitor_clear_processor`, `create`, `destroy`, `run`, `step`, `halt_execution` (`UserDefined1` apenas), `clear_halt` (`UserDefined1` apenas), `get_context`, `set_context`, `set_tpidrro_el0`, `invalidate_cache_range`, `clear_cache`, `clear_exclusive_state`.
- **`monitor_create(processor_count, out_monitor)`:** falha fechado com `VIBERDEN_STATUS_INVALID_ARGUMENT` se `processor_count == 0` ou exceder a capacidade da imagem carregada (ex.: `MAX_NUM_CPU_CORES = 6` no `dynarmic` do `Vibeden`). **Divisão LL/SC:** `ViberdenExclusiveMonitorHandle` (`Dynarmic::ExclusiveMonitor` em C++) rastreia as reservas `LDXR` por núcleo do `DynarmicA64`, enquanto o CAS atômico na RAM física + coerência `PageLedger`/`CpuWriteLogBank` ocorre em `viberden-host-mem` via `CpuEnv::write_exclusive_*` (compartilhado com `InterpA64`, que mantém sua própria tabela de reservas em Rust puro).
- **`DynarmicWakeState` (`impl InterruptWake` com `fn wake_core(&self, _mask: InterruptMask)`):**
  - `handle: AtomicPtr`, `state: AtomicU64` (`bit 63 = CLOSING_BIT`, `bits 0..62 = in_flight`), `drop_wait: (Mutex<bool>, Condvar)` (só no caminho frio de `Drop`).
  - `wake_core`: CAS `AcqRel` rejeita se `CLOSING_BIT != 0` ou incrementa `in_flight`, lê `handle.load(Acquire)` (garantidamente não-nulo), chama `halt_fn(ptr)` e decrementa `in_flight`; se `(prev & CLOSING_BIT) != 0 && (prev & IN_FLIGHT_MASK) == 1`, adquire `drop_wait.0` (`Mutex<bool>`), marca `true` e chama `Condvar::notify_one()` (evitando *lost wakeup* clássico contra `Drop`, coberto em `loom`).
  - `Drop`: `prev = state.fetch_or(CLOSING_BIT, SeqCst)` → se `(prev & IN_FLIGHT_MASK) != 0`, trava `drop_wait.0` e faz `while !*done { done = cvar.wait(done) }` + `state.load(Acquire)` confirmando `in_flight == 0` → **somente após `in_flight == 0`** zera `handle.store(null_mut(), Release)` e chama `viberden_dynarmic_destroy`.
  - `DynarmicA64` guarda `CpuInterruptController` (dono único). Na entrada de `run()` e `step()`, se `pending_internal_fault` estiver armado (ex.: falha prévia em `CpuCore::context`), devolve imediatamente `HaltReason::InternalFault(...)` sem entrar no JIT; em seguida executa `(C0) pending` (e, **apenas em `run()`**, `ticks_remaining() == 0 → TicksExhausted`) `→ (C1) clear_halt → (C2) recheck pending → (C3) run/step → (C4) retry em ExternalInterrupt espúrio` (alinhado ao Lote 1.0.2; em `step()`, `StepComplete` tem precedência sobre `UserDefined1`).
- **Ordem estrita de destruição na `Session`:** `DynarmicA64` (todos os núcleos em `StoppingProducers`) → `viberden_dynarmic_monitor_destroy` (enforced via `Arc<ExclusiveMonitorInner>`) → `GuestMemory` (`DrainingBackend`/`Stopped`). `viberden-host-mem` não instala VEH/`sigaction` (§6.3 item 4).

---

## 5. Lote 1.0.4 — `viberden-memory-model::guest_access`

- **Superfície:** `Contrato` (`pub` API em `viberden-memory-model`, Camada 1 `#![forbid(unsafe_code)]`, dependências mantidas em `viberden-types` + `viberden-policy`).
- **Arquivos:** `crates/viberden-memory-model/src/{lib.rs, guest_access.rs}`.

### 5.1 `GuestAccessError` e `CoherenceFaultKind`
- `CoherenceFaultKind` (`Copy`, `Eq`, `Hash`, `Display`): `WriteLogFull | UnknownWriter | LedgerError | ReadbackFailed | Other`.
- `GuestAccessError` (`Copy`, `Eq`, `Hash`, `Display`, `Error`, payload ≤ 24 B): `Unmapped { addr, len }`, `PermissionDenied { addr, len }`, `Alignment { addr, required_align }`, `AddressOverflow { addr, len }`, `BufferLengthMismatch { expected, actual }`, `CoherenceFault { addr, len, kind }`.
- Mapeamento determinístico `to_cpu_memory_fault(self, access, fallback_addr, access_size) -> CpuMemoryFault` (`Unmapped`/`AddressOverflow` → `Unmapped`; `PermissionDenied` → `PermissionDenied`; `Alignment` → `Alignment`; `CoherenceFault`/`BufferLengthMismatch` → `HostArenaFault`).
- Escopo: `GuestMemoryAccess` cobre acessos de **dados** (`Read`/`Write`); busca de instruções (`Execute` / `NoExecuteFault`) passa por `CpuEnv::read_code` (Lote 1.0.2).

### 5.2 `KernelZeroKind` e `GuestMemoryAccess` (§7.2)
- `KernelZeroKind` (`Copy`, `Eq`, `Hash`): `OnMap` → `EmulatorWriteKind::KernelZeroOnMap`, `FreeOrUnmap` → `EmulatorWriteKind::KernelFreeOrUnmap` (torna variantes inválidas irrepresentáveis).
- `pub trait GuestMemoryAccess` (consumida via `&mut impl GuestMemoryAccess`, zero `dyn` no caminho quente):
  - `read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError>` (exige `Read`)
  - `write_bytes(&mut self, addr: GuestVAddr, writer: WriterId, src: &[u8]) -> Result<(), GuestAccessError>` (exige `Write`, registra no `PageLedger` + `CpuWriteLogBank` com `writer`)
  - `zero_range(&mut self, addr: GuestVAddr, len: ByteLen, writer: WriterId) -> Result<(), GuestAccessError>` (buffer gravável do guest/HLE, exige `Write`)
  - `kernel_zero_range(&mut self, addr: GuestVAddr, len: ByteLen, writer: WriterId, kind: KernelZeroKind) -> Result<(), GuestAccessError>` (privilegiado do kernel em `svcMapMemory`/`svcUnmapMemory`/`svcSetHeapSize`: **não** exige permissão `Write` do guest — cobre `ReadOnly`/`ReadExecute`/`None` — passando pelo mesmo ponto único de coerência/`PageLedger`/`CpuWriteLogBank`).
- Faixas vazias retornam `Ok(())` sem tocar RAM/ledger/write-log; `addr.checked_add(len).is_none()` retorna `Err(AddressOverflow)`.

### 5.3 `GuestPod` e `GuestPtr<T: GuestPod>` (100% seguro, zero `unsafe`)
- `GuestPod: Copy + Sized`: `const SIZE: usize; const ALIGN: usize;` (alinhamento arquitetural AArch64, não do host §15), `from_le_bytes(&[u8]) -> Result<Self, GuestAccessError>`, `write_le_bytes(self, &mut [u8]) -> Result<(), GuestAccessError>` (rejeita `len != Self::SIZE` com `BufferLengthMismatch`).
- Implementado para `u8/u16/u32/u64/u128`, `i8/i16/i32/i64/i128`, `impl<const N: usize> GuestPod for [u8; N]` (via `try_into()`, sem literal `[0u8; N]`), `[u32; 2/4/8]` e `[u64; 2/4]`.
- `GuestPtr<T: GuestPod>` (`#[repr(transparent)]`, `PhantomData<fn() -> T>`, `Copy`/`Eq`/`Hash`/`Debug`/`Display`/`Send`/`Sync`):
  - **Invariante semiaberta unificada** com `AddressSpace::validate_byte_span` e `PageLedger::validate_byte_range`: `addr.checked_add(ByteLen::new(T::SIZE as u64)).is_some()` (`u64::MAX - T::SIZE + 1` → `Err(AddressOverflow)`).
  - `new(addr)` rejeita nulo (`Unmapped`), desalinhamento ou `T::ALIGN` não-potência-de-2 (`Alignment`) e overflow (`AddressOverflow`); `new_unaligned(addr)` rejeita nulo e overflow. Para `[u8; 0]` (`SIZE == 0`, `ALIGN == 1`), `GuestPtr` segue rejeitando `GuestVAddr::ZERO`, `checked_add` é no-op (`count * 0`) e `read`/`write` delegam fatia vazia (`Ok([])`/`Ok(())`).
  - `addr()`, `is_aligned()`, `checked_add(count: u64)` (checa `count * SIZE`, `addr + offset` e `next + SIZE`; preserva alinhamento quando `T::SIZE % T::ALIGN == 0`), `read(mem)`, `write(mem, writer, value)`.
  - Buffer inline de 64 B via função pura testável `pod_buffer_strategy(size) -> Inline | Heap` (`64 => Inline`, `65 => Heap`, eliminando mutante equivalente no `cargo-mutants`).

---

## 6. Lote 1.0.5 — `viberden-hw-spec::platform`

- **Superfície:** `Contrato` (novo crate `crates/viberden-hw-spec`, Camada 1 `[package.metadata.viberden] layer = "pure"`, `#![forbid(unsafe_code)]`, dependência única `viberden-types`).
- **Módulos:** `pub mod platform;` (implementado no Lote 1.0.5), `pub mod maxwell;` e `pub mod hos_catalog;` (espaços limpos e documentados para a Rodada 1, sem testes artificiais).

### 6.1 Tipos e fatos verificados (`Vibeden` @ `8f45ec86` + `docs/architecture.md` §14.1 item 5)
- `DramLayout` (`Copy`, `Eq`, `Ord`, `Hash`): `Gb4 (4 GiB)`, `Gb6 (6 GiB)`, `Gb8 (8 GiB)`, `Gb12 (12 GiB)` com `ALL` e `const fn total_bytes(self) -> ByteLen`.
- `TickConversionError` (`Copy`, `Eq`, `Hash`, `Display`, `Error`): `ZeroFrequency | Overflow`.
- `PlatformFacts` (`Copy`, `Eq`, `Hash`): `platform: Platform`, `application_cores: u8`, `cntfrq_hz: u32`, `default_dram_layout: DramLayout`, `guest_page_size: ByteLen`, `virtual_address_bits: u8`, com método `const fn default_dram_bytes(self) -> ByteLen { self.default_dram_layout.total_bytes() }` (sem campo redundante que possa divergir).
- Constantes `SWITCH1` e `SWITCH2` + `const fn for_platform(Platform) -> Self`:

| Fato | `Switch1` | `Switch2` | Referências verificadas |
| --- | --- | --- | --- |
| `application_cores` | `4` | `6` | `Vibeden/src/core/hardware_properties.h:22,25`, `svc_info.cpp:195-197`; `architecture.md:369-370` |
| `cntfrq_hz` | `19_200_000` | `31_250_000` | `hardware_properties.h:18`, `guest_clock.h:10-12`, `svc_info.cpp:225-227`; `architecture.md:1804-1811` |
| `default_dram_layout` | `Gb4` (`4 GiB`) | `Gb12` (`12 GiB`) | `k_system_control.cpp:85-99`; `viberden-policy/src/registry.rs:50-60` |
| `application_memory_bytes` | `Gb4: 3285 MiB`, `Gb6: 4916 MiB`, `Gb8: 6547 MiB`, `Gb12: None` | `Gb12: 9809 MiB`, `Gb4/6/8: None` | `k_system_control.cpp:115-142` (falha fechada em combinações inválidas) |
| `guest_page_size` | `4 KiB` (`GUEST_PAGE_SIZE`) | `4 KiB` (`GUEST_PAGE_SIZE`) | `viberden-types/src/addr.rs:15-18`, `svc_info.cpp:40`, `architecture.md` §15 |
| `virtual_address_bits` | `39` | `39` | `k_page_table_base.h:156-160`, `program_metadata.h:21-26`, `k_process.cpp:1220-1227`, `k_address_space_info.cpp:34-39,60-65` |

- **Nota de independência de fontes (§14.1 item 5):** fatos Switch 1 são corroborados por documentação pública independente (Switchbrew/Atmosphère/`libnx`); fatos Switch 2 vêm de `Vibeden` + `Longshot` (citado em `architecture.md`), **não comprovadamente independentes** — registrado explicitamente nos doc-comments de `SWITCH2`.
- **Conversões puras `u128` (zero `arithmetic_side_effects`, zero truncamento silencioso):** `ticks_to_nanos_floor`, `ticks_to_nanos_ceil`, `nanos_to_ticks_floor`, `nanos_to_ticks_ceil` → `Result<u64, TickConversionError>` (`cntfrq_hz == 0` retorna `Err(ZeroFrequency)` nas 4 funções; timers do kernel usam `nanos_to_ticks_ceil` para nunca acordar antes do prazo; limites exatos verificados em `u64::MAX`: Switch 1 `354_177_486_215_223_391`, Switch 2 `576_460_752_303_423_487`).

---

## 7. Lote 1.0.6 — Checagem cruzada, posse exclusiva e abertura dos 5 worktrees da Rodada 1

Após o OK externo neste desenho consolidado, a codificação da Etapa 1.0 respeita o grafo real de compilação em **3 waves**:
- **Wave 1 (em paralelo):** `1.0.1` (`viberden-types::cpu::{context, halt}`) + `1.0.5` (`viberden-hw-spec::platform`).
- **Wave 2 (em paralelo, após 1.0.1):** `1.0.2` (`viberden-types::cpu::{interrupt, core, env}` + `docs/architecture.md` §6.1) + `1.0.4` (`viberden-memory-model::guest_access`, consumindo `CpuMemoryFault` do 1.0.1).
- **Wave 3 (após 1.0.1 + 1.0.2):** `1.0.3` (`viberden-cpu-dynarmic`, implementando `CpuCore`/`InterruptWake`/`trampoline` sobre 1.0.1 + 1.0.2).

Cada lote passa por `fmt` + `clippy` (nos crates Camada 1 `pure` 1.0.1/1.0.2/1.0.4/1.0.5: host, Windows e Android com `-F unsafe_code`; no 1.0.3 `unsafe-island`: host e `x86_64-pc-windows-msvc` com `-D warnings`, já constando em `WINDOWS_BRIDGE_EXCLUDED_CRATES` em `xtask/src/rules.rs:842`) + `cargo test --locked` + `cargo-mutants` (`0 missed, 0 timeout`) + revisão independente de código, e só integra na `dev` após a outra sessão fechar e promover a Fase 0 para `main` (com `cargo xtask check` 6/6 `GREEN`).

Fechada a Etapa 1.0, abrem-se os **5 worktrees paralelos da Rodada 1** com posse exclusiva:
- **Frente A (`feat/phase1-interp-a64`):** `crates/viberden-cpu-interp/` (Camada 1 pura) + vetores dourados de 3ª fonte.
- **Frente B (`feat/phase1-dynarmic-base`):** `crates/viberden-cpu-dynarmic/` (wrapper C++ + `dynarmic-base` `3c88b753` + `cpu-oracle`).
- **Frente C (`feat/phase1-host-mem`):** `crates/viberden-host-mem/` (Camada 2 `unsafe-island`: RAM física, fastmem+serviço, `HostPage`, CAS atômico de `write_exclusive_*`, `impl GuestMemoryAccess`, sem VEH/`sigaction`).
- **Frente D (`feat/phase1-hos`):** `crates/viberden-hos/` (Camada 1 pura: `KPageTable`/loader NRO-NSO-NPDM, objetos/handles, scheduler 1 thread/core, SVCs, CMIF/TIPC, `ServiceGapReport`, casos-semente §14.1).
- **Frente E (`feat/phase1-maxwell`):** `crates/viberden-hw-spec/src/maxwell/` + `crates/viberden-gpu-core/` (GPFIFO/Puller, Macros, Maxwell 2D/3D/DMA, TIC/TSC único, `GpuOp` reais).
- **Integrador F (`feat/phase1-contracts` → `dev`):** `Cargo.toml`, `Cargo.lock`, `xtask` (ligando estágio `spirv-val` antes de `viberden-shader`), `docs/architecture.md`, `docs/status.md`, revisões independentes e integração contínua por lotes curtos.
