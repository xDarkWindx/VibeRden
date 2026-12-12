# Etapa 1.0 — Desenho Consolidado de Contratos da Fase 1 (1.0.1–1.0.6)

Arquivo de passagem descartável da Etapa 1.0 (`git rm` ao encerrar a preparação da Fase 1).
Branch isolada: `feat/phase1-contracts` em `E:\GitRepos\VibeRden-wt\phase1-integ` (rebasada em `origin/dev` `c4d7de9`; `E:\GitRepos\VibeRden` na `dev` intacto).
**Estado:** Onda 1 (`1.0.1` e `1.0.5`) implementada, mutada (`0 missed`) e aprovada por revisores independentes (`0 [B]`); desenhos de `1.0.2`, `1.0.3` e `1.0.4` atualizados para fechar todos os bloqueantes **`[B1]`–`[B9]`** e observações **`[D1]`–`[D7]`** do parecer externo (`docs/tasks/fase1-contratos-parecer.md`, commits `23f1ed0` e `c4d7de9`).

## Sumário

1. [Mapa da Etapa 1.0 e fronteiras de crates](#1-mapa-da-etapa-10-e-fronteiras-de-crates)
2. [Lote 1.0.1 — `viberden-types::cpu::{context, halt}`](#2-lote-101--viberden-typescpucontext-halt)
3. [Lote 1.0.2 — `viberden-types::cpu::{interrupt, core, env}` + `docs/architecture.md` §6.1](#3-lote-102--viberden-typescpuinterrupt-core-env--docsarchitecturemd-61)
4. [Lote 1.0.3 — `viberden-cpu-dynarmic` (ABI C v1 e ilha `unsafe`)](#4-lote-103--viberden-cpu-dynarmic-abi-c-v1-e-ilha-unsafe)
5. [Lote 1.0.4 — `viberden-memory-model::guest_access` (`GuestMemoryAccess`, `GuestPod`, `GuestPtr<T>`)](#5-lote-104--viberden-memory-modelguest_access)
6. [Lote 1.0.5 — `viberden-hw-spec::platform`](#6-lote-105--viberden-hw-specplatform)
7. [Lote 1.0.6 — Checagem cruzada, posse exclusiva e abertura das frentes](#7-lote-106--checagem-cruzada-posse-exclusiva-e-abertura-das-frentes)
8. [Matriz de aceitação — Regressões históricas do Vibeden (`c4d7de9`)](#8-matriz-de-aceitação--regressões-históricas-do-vibeden-c4d7de9)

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
  - **Separação ABI sem perda vs backend executável x64 (`[D1]`):** `CpuContext::{fpcr, fpsr}` preservam todos os 32 bits brutos no round-trip de struct; o backend x64 do `dynarmic` mascara `SetFpcr` em `0x07C8_9F00` e `SetFpsr` em `QC | 0x9F` (`a64_jitstate.cpp:54-61,112-117`), documentado nos doc-comments para orientar o oráculo diferencial.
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
- **Fronteira 1.0.1 → 1.0.3:** `Dynarmic::HaltReason::CacheInvalidation` é consumido internamente em `run()` (e em `step()` só converte em `StepComplete` se uma instrução arquitetural tiver de fato aposentado; caso contrário reitera `step()`); `run()` recusa `StepComplete` e `step()` recusa `TicksExhausted` como `InternalFault(InvalidState)`; parada síncrona tem prioridade sobre `Interrupt`, preservando o bit pendente no `CpuInterruptController`.

---

## 3. Lote 1.0.2 — `viberden-types::cpu::{interrupt, core, env}` + `docs/architecture.md` §6.1

- **Superfície:** `Contrato` (`pub` API em `viberden-types`, Camada 1 `#![forbid(unsafe_code)]`, ~360 LOC + sincronização de `docs/architecture.md` §6.1).
- **Arquivos:** `crates/viberden-types/src/{lib.rs, cpu/{mod.rs, interrupt.rs, core.rs, env.rs}}`, `docs/architecture.md` (§6.1).

### 3.1 `InterruptWake`, `InterruptControlError`, `CpuInterruptController` (dono único) e `CpuInterruptHandle` (produtores) (`[B2]`)
- Separação de capacidades em tempo de compilação e distinção estrita entre **campainhas de borda** (*edge-triggered work doorbells*) e **estados de nível da sessão** (*level-latched*):
  - `pub trait InterruptWake: Send + Sync { fn wake_core(&self, mask: InterruptMask); }` (caminho frio; `InterpA64` usa `None`; `DynarmicA64` injeta hook UAF-free chamando `viberden_dynarmic_halt_execution`).
  - `InterruptControlError::NotEdgeTriggered { invalid_bits: InterruptMask }` (`Copy`, `Eq`, `Hash`, `Display`, `Error`).
  - **Classe 1 — Borda (`EDGE_MASK = IRQ | BREAK_LOOP`):** protocolo obrigatório ***consume-before-drain*** (nunca `fetch_and(!IRQ)` após tratar!): produtor grava trabalho na fonte persistente (`Release`/`SeqCst`) e chama `handle.request(...)`; consumidor chama `CpuCore::take_interrupt(&mut self, mask) -> Result<InterruptMask, InterruptControlError>` (delegado a `CpuInterruptController::take`), que consome atomicamente (`fetch_and(!mask.bits(), SeqCst)`) **antes** de drenar a fonte persistente. Rejeita bits de nível com `Err(NotEdgeTriggered)`. Teste obrigatório determinístico: `A → observação → B → take/drain` preserva `B` visível sem terceiro sinal.
  - **Classe 2 — Nível (`LEVEL_MASK = PAUSE | STOP`):** `STOP` é estritamente monotônico (nenhum método em toda a API limpa `STOP`); `PAUSE` é limpo **somente** pelo `SessionCoordinator` em `resume()` via `CpuInterruptHandle::clear_pause(&self)`.
  - `CpuInterruptController` (**não-`Clone`**, `Send + Sync`, posse exclusiva do backend `CpuCore`): `new`, `handle`, `pending`, `active`, `take(&mut self, mask) -> Result<InterruptMask, InterruptControlError>`.
  - `CpuInterruptHandle` (`Clone + Send + Sync`): `request(&self, mask)` (no-op se vazio; `fetch_or(SeqCst)` **antes** de `wake_core`), `clear_pause(&self)` (somente `PAUSE`, dono `SessionCoordinator`), `pending`, `active`.
  - Isolamento de linha de cache: `Arc<CachePadded<AtomicU32>>` (`viberden_types::CachePadded`, §15).

### 3.2 Protocolo `SeqCst` anti-lost-wakeup, `EXT` espúrio e orçamento (`[D5]`, `[D7]`)
- **Produtor:** `(P1) pending.fetch_or(mask, SeqCst)` → `(P2) wake_core(mask)` → `viberden_dynarmic_halt_execution` (`Atomic::Or` `SeqCst` em `UserDefined1`).
- **Consumidor (`DynarmicA64::run()`):** `(C0) pending` (e `ticks_remaining() == 0 → TicksExhausted`) `→ (C1) ClearHalt(UserDefined1) → (C2) recheck pending → (C3) viberden_dynarmic_run → (C4) retry` se sair apenas por `ExternalInterrupt` com `pending == NONE`.
- **Latência de `PAUSE`/`STOP` e fronteira diferencial (`[D5]`):** com `BlockLinking` + contagem de ciclos (`a64_emit_x64.cpp:147-151,664-686`), a latência máxima de `PAUSE`/`STOP` é limitada por `<= remaining_ticks_in_budget + last_linked_block_instructions` (ex.: saldo 5 + bloco de 4 + bloco encadeado de 4 = até 8 instruções; sem `BlockLinking`, `run()` executa no máximo `current_block_instructions`, e `step()` executa 1 instrução). A comparação diferencial `InterpA64` vs `dynarmic-base` acontece em `step()`, fronteira de bloco ou parada explícita (`Svc`/`Break`), nunca no meio de um bloco quando `budget < block_len`. Teste obrigatório (A/B/D): injetar `PAUSE`/`STOP` em loop ligado e repetir com `budget < block_len`.
- **Consumidor (`DynarmicA64::step()`) e LSE (`[D7]`):** executa `(C0) → (C1) → (C2) → (C3) → (C4)` com precedência de `StepComplete` sobre `UserDefined1`. Ao habilitar LSE (`CAS`/`LDADD`, `load_store_exclusive.cpp:34-45,104-113`), o retry interno quando `write_exclusive_* == Ok(false)` **não** conta como `StepComplete`: um `step()` conclui exatamente 1 instrução arquitetural com 1 atualização, distinto de `B .` que conclui em 1 `step()` com `PC` inalterado. Teste obrigatório (A/B): forçar `write_exclusive` falso→verdadeiro em `CAS`/`LDADD` vs `B .`.

### 3.3 `CpuStateError`, `CpuControlError`, `CpuCore<E>` e `CpuEnv` (estritamente não-reentrante — `[B1]`, `[B2]`, `[B3]`, `[B7]`, `[D4]`, `[R1]`, `[R2]`)
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuStateError {
    InvalidAbiPayload { reserved_bits: u32 },
    BackendFailure { code: i32 },
    InvalidState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuControlError {
    BackendFailure { code: i32 },
    InvalidState,
}

pub trait CpuCore<E: CpuEnv>: Sized {
    fn run(&mut self, env: &mut E) -> HaltReason;
    fn step(&mut self, env: &mut E) -> HaltReason;
    fn context(&self) -> Result<CpuContext, CpuStateError>;
    fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError>;
    fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError>;
    fn interrupt_handle(&self) -> CpuInterruptHandle;
    fn take_interrupt(&mut self, mask: InterruptMask) -> Result<InterruptMask, InterruptControlError>;
    fn invalidate_cache_range(&mut self, addr: GuestVAddr, len: ByteLen) -> Result<(), CpuControlError>; // satura no limite u64
    fn clear_cache(&mut self) -> Result<(), CpuControlError>;
    fn clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError>;
}
```
- **`[B1]` e `[R2]`:** `context`, `set_context` e `set_tpidrro_el0` retornam `Result<..., CpuStateError>` diretamente sem fallback para `CpuContext::default()`; `invalidate_cache_range`, `clear_cache` e `clear_exclusive_state` retornam `Result<(), CpuControlError>` e em erro envenenam permanentemente o núcleo (0 chamadas subsequentes ao backend em `run()`/`step()`).
- **`[R1]` e zero `dyn`:** `CpuCore<E: CpuEnv>: Sized` é não-*dyn-compatible* por construção e elimina `dyn CpuEnv` nos trampolins quentes (§2) e qualquer confusão de tipo em tempo de compilação. Reservas exclusivas (`LDXR`/`STXR`, 8–128 bits) **são preservadas** em `StepComplete`, `TicksExhausted` e `Interrupt` da mesma thread, e **só são limpas** (estado local + monitor físico/write-watch via `env.clear_exclusive()`) em `CLREX`, troca de `KThread`, fronteira síncrona de exceção/`SVC`/`ERET` e restauração de save state (`§9.2`) — fora do JIT, sempre via `core.clear_exclusive_state(env)`.
- `DataCacheOp` (9 variantes alinhadas a `dynarmic/config.h:57-76`) e `InstructionCacheOp` (3 variantes), ambos com `Display`.
- `CpuEnv` (sem `CallSVC` nem `ExceptionRaised` — tudo retorna via `HaltReason`):
  - `read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault>` *(busca especulativa durante tradução JIT **não** antecipa `MemoryFault(Execute)` — `[B7]`)*
  - `read_u8/u16/u32/u64/u128(&mut self, addr: GuestVAddr) -> Result<..., CpuMemoryFault>` (little-endian: `u128` = `[low64, high64]` em `[addr, addr + 8]`)
  - `read_exclusive_u8/u16/u32/u64/u128(&mut self, addr: GuestVAddr) -> Result<..., CpuMemoryFault>` *(`[B3]` + adendo anti-deadlock: reserva por faixa física de 64 B no `PhysicalExclusiveMonitor`; esperas `land-first` da GPU resolvidas fora da trava do monitor com revalidação na reentrada, `docs/architecture.md:442`)*
  - `write_u8/u16/u32/u64/u128(&mut self, addr: GuestVAddr, value: ...) -> Result<(), CpuMemoryFault>`
  - `write_exclusive_u8/u16/u32/u64/u128(&mut self, addr: GuestVAddr, value: ..., expected: ...) -> Result<bool, CpuMemoryFault>` (`Ok(true)`=gravou e invalidou sobreposições físicas, `Ok(false)`=reserva perdida com **0 mutação em RAM/época/log**, `Err`=falta; esperas GPU fora da trava do monitor)
  - `clear_exclusive(&mut self)` *(`[R1]`: desarma reserva física e write-watch do núcleo em `CLREX`, troca de `KThread`, exceção/`SVC`/`ERET` ou restauração §9.2 — **nunca** em `StepComplete`/`TicksExhausted`)*
  - `instruction_barrier(&mut self) {}`
  - `data_cache_op(&mut self, op: DataCacheOp, addr: GuestVAddr) -> Result<(), CpuMemoryFault>` (sem default silencioso; `DC ZVA` alinha `addr & !63` para baixo ao bloco de 64 B `DCZID_EL0`)
  - `instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr)`
  - `add_ticks(&mut self, ticks: u64)`, `ticks_remaining(&self) -> u64`, `cntpct_el0(&self) -> u64`, `cntfrq_el0(&self) -> u32` *(constante de plataforma/sessão validada na entrada de `DynarmicA64::execute_loop` contra `ViberdenCpuConfig::cntfrq_el0: u32`, `[D4]`)*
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
-- `context(&self) -> CpuContext` / `set_context(&mut self, ctx: &CpuContext)`
-- `set_tpidrro_el0(&mut self, val: u64)`
-- `signal_interrupt(&self)` (atômico, chamável de outra thread)
-- `invalidate_cache_range(&mut self, addr: GuestVAddr, size: u64)` / `clear_cache(&mut self)`
+- `context(&self) -> Result<CpuContext, CpuStateError>` / `set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError>`
+- `set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError>`
+- `interrupt_handle(&self) -> CpuInterruptHandle` (produtores: `Clone + Send + Sync`,
+  `Arc<CachePadded<AtomicU32>>` + `Option<Arc<dyn InterruptWake>>` no caminho frio; `STOP`
+  monotônico; `clear_pause` exclusivo do `SessionCoordinator` em `resume()`; `SeqCst` sem
+  *lost wakeup* em ARM64 conforme §5.3 regra 2 e §15) e
+  `take_interrupt(&mut self, mask: InterruptMask) -> Result<InterruptMask, InterruptControlError>`
+  (consume-before-drain apenas para campainhas de borda `IRQ | BREAK_LOOP`)
+- `invalidate_cache_range(&mut self, addr: GuestVAddr, len: ByteLen)` / `clear_cache(&mut self)`
+- `clear_exclusive_state(&mut self)` (limpa reserva LL/SC no context switch, exceção e retomada §9.2)
+
+O ambiente `CpuEnv` (passado como `&mut impl CpuEnv`) é **estritamente não-reentrante**: `SVC` e
+exceções (`BRK`, `Undefined`, `Unsupported`, `MemoryFault`, `InternalFault`) retornam via
+`HaltReason` e nunca reentram no kernel de dentro de um callback JIT. Expõe apenas: `read_code`
+(busca especulativa de tradução não antecipa `MemoryFault(Execute)`), `read_u8..u128`,
+`read_exclusive_u8..u128`, `write_u8..u128`, `write_exclusive_u8..u128` (com esperas `land-first`
+fora da trava do monitor físico), `clear_exclusive`, `instruction_barrier`,
+`data_cache_op(DataCacheOp, GuestVAddr) -> Result<(), CpuMemoryFault>`,
+`instruction_cache_op(InstructionCacheOp, GuestVAddr)`, `add_ticks`, `ticks_remaining`,
+`cntpct_el0`, `cntfrq_el0` (`u32`, §14.1 item 5) e `is_read_only_memory` (padrão conservador `false`).
```

---

## 4. Lote 1.0.3 — `viberden-cpu-dynarmic` (ABI C v1 e ilha `unsafe`)

- **Superfície:** `Contrato` (ABI C v1 `include/viberden_dynarmic_v1.h` + tipos/conversões/validações/trampolim/wake em `crates/viberden-cpu-dynarmic/src/{lib.rs, abi.rs, convert.rs, library.rs, trampoline.rs, wake.rs}`, `layer = "unsafe-island"`, dependência única `viberden-types` — **sem `libloading` nem CMake/C++ ainda**; `library.rs` testa a unicidade via vtable injetada/mock, ficando `libloading` + compilação de `dynarmic-base` para a Frente B na Rodada 1).
- **Handshake fechado (`VIBERDEN_DYNARMIC_ABI_VERSION = 1`):** `viberden_dynarmic_abi_info` valida `abi_version`, todos os 6 tamanhos de structs, `image_kind` (`1 = Base`, `2 = Fast`, `3 = Arm64`), `backend_arch` (`1 = x86_64`, `2 = aarch64`), `flags == 0` e `_reserved == 0`.
- **No máximo 1 biblioteca por processo (`PolicyBoundary::Process`):** `ImageRegistry` / `ProcessImageGuard` permite reutilizar a mesma variante entre `Session`s sequenciais e falha fechado (`AnotherImageAlreadyLoaded`) se outra variante for pedida.

### 4.1 Structs `#[repr(C)]` verificados (`const` assert + `static_assert`, align 8, zero padding implícito)
1. **`ViberdenDynarmicAbiInfo` (128 B):** `abi_version (0)`, `struct_size=128 (4)`, `image_kind (8)`, `backend_arch (12)`, `config_struct_size=80 (16)`, **`callbacks_struct_size=240 (20)`**, `context_struct_size=808 (24)`, `halt_info_struct_size=48 (28)`, `memory_fault_out_struct_size=32 (32)`, `flags=0 (36)`, `supported_jit_off_mask: u64 (40)`, `supported_host_feature_mask: u64 (48)`, `build_id: [u8; 64] (56)`, **`supported_config_flags: u32 (120)`** (`[R5]`), `_reserved: u32=0 (124)`.
2. **`ViberdenCpuContext` (808 B):** `x: [u64; 31] (0)`, `sp (248)`, `pc (256)`, `v: [[u64; 2]; 32] (264, little-endian [lo, hi])`, `tpidr_el0 (776)`, `tpidrro_el0 (784)`, `pstate (792)`, `fpcr (796)`, `fpsr (800)`, `_reserved: u32=0 (804)`.
   - **`[B1]` + `[D1]`:** `CpuCore::{context, set_context, set_tpidrro_el0}` propagam `Result<..., CpuStateError>` diretamente em qualquer erro de ABI ou `_reserved != 0` — **nunca** fazem fallback para `CpuContext::default()`, preservando o último estado válido intacto. Round-trip de struct é sem perda; o mascaramento executável x64 (`SetFpcr` `0x07C89F00`, `SetFpsr` `QC | 0x9F`, `a64_jitstate.cpp:54-61,112-117`) é declarado para o oráculo e testado na biblioteca real pela Frente B.
3. **`ViberdenMemoryFaultOut` (32 B):** `addr: u64 (0)`, `size: u64 (8)`, `access: u32 (16, 1..=3)`, `kind: u32 (20, 1..=4)`, `_reserved: u64=0 (24)`.
4. **`ViberdenHaltInfo` (48 B):** `kind: u32 (0, 1..=9)`, `opcode: u32 (4)`, `fault_pc: u64 (8)`, `fault_addr: u64 (16)`, `fault_size: u64 (24)`, `memory_access: u32 (32)`, `memory_fault_kind: u32 (36)`, `internal_fault_kind: u32 (40)`, `imm16: u16 (44)`, `_reserved: u16=0 (46)`.
   - Mapeia 1:1 todas as 9 variantes de `HaltReason` com **prioridade estrita `InternalFault(FfiCallbackPanic) > InternalFault(*) > MemoryFault > síncrono > Interrupt`** (`[B5]`).
   - **Ponte C++ é dona única** de `CallSVC` (`UserDefined2`), `ExceptionRaised` (`UserDefined3`), rebobinamento `jit->SetPC(pc)` em `Breakpoint`/`Undefined`/`Unsupported`, extração `BRK #imm16 = (opcode >> 5) & 0xFFFF`, consumo interno de `CacheInvalidation`, e **`[B7]` tradução vs execução em `MemoryReadCode`**: em `VIBERDEN_CB_FAULT` (guest `Unmapped`/`PermissionDenied`), a ponte retorna `std::nullopt` **sem** armar `MemoryAbort` para que `a64_translate.cpp:33` emita `Exception::NoExecuteFault` naquele `pc` exato; somente quando a execução atinge `ExceptionRaised(pc, NoExecuteFault)` a ponte reconsulta `memory_read_code(pc)` e entrega `MemoryFault(Execute, Unmapped|PermissionDenied)` (em `VIBERDEN_CB_PANIC`, arma `UserDefined4` fatal imediatamente e retorna `std::nullopt`).
5. **`ViberdenCpuConfig` (80 B):** `abi_version=1 (0)`, `struct_size=80 (4)`, `cntfrq_el0: u32 (8, !=0)`, `address_space_bits: u32 (12, 12..=48)`, `fastmem_address_space_bits: u32 (16)`, `code_cache_size: u32 (20)`, `processor_id: u32 (24, < processor_count)`, `processor_count: u32 (28, 1..=256)`, `exclusive_monitor: *mut ViberdenExclusiveMonitorHandle (32, !=NULL)`, `fastmem_arena_ptr: *mut c_void (40)`, `fastmem_arena_size: u64 (48)`, `cpu_jit_off_mask: u64 (56)`, `host_feature_mask: u64 (64)`, `enable_cycle_counting: u8 (72)`, `check_halt_on_memory_access: u8 (73)`, `detect_misaligned_vaddr: u8 (74)`, `fastmem_fault_site_mode: u8 (75)`, `config_flags: u32 (76)`.
   - **Validações fail-closed (`[B6]`, `[B8]`, `[D2]`, `[R3]`, `[R4]`, `[R5]`):** `viberden_dynarmic_create` exige `config->processor_count == monitor->GetProcessorCount()`, `processor_id < monitor->GetProcessorCount()` (`[D2]`), mesma identidade de imagem `image.image_id() == monitor.image_id()` (`[R4]`, `ImageRegistry::new`/`get_or_register` restritos a `pub(crate)`), rejeita `ALLOW_UNSAFE_OPTIMIZATIONS` em `Base` mesmo quando anunciado em `supported_config_flags` e exige `ENABLE_REGALLOC_BRANCH_GUARD` em `debug`/`Verify` (`[R5]`/`[B6]`), rejeita `(HOOK_DATA_CACHE_OPS && !check_halt_on_memory_access)` (`[B8]`), e exige posse tipada `Arc<dyn FastmemArenaOwner>` em `DynarmicA64::new_with_fastmem` (recusando ponteiro cru em `DynarmicA64::new`, `[R3]`).
6. **`ViberdenDynarmicCallbacks` (240 B):** `abi_version=1 (0)`, `struct_size=240 (4)` + **29 ponteiros obrigatórios não-nulos** (offsets `8..232`, `8 + 29 * 8 = 240 B`), todos retornando `uint32_t` (`ViberdenCallbackStatus`: `0=Ok`, `1=Fault`, `2=Panic`): `memory_read_{8,16,32,64,128,code}`, **`memory_read_exclusive_{8,16,32,64,128}`**, `memory_write_{8,16,32,64,128}`, `memory_write_exclusive_{8,16,32,64,128}`, **`memory_clear_exclusive`**, `is_read_only_memory`, `data_cache_op` (`1..=9`), `instruction_cache_op` (`1..=3`), `isb_raised`, `add_ticks`, `get_ticks_remaining`, `get_cntpct`.
   - **`[B5]`:** trampolim `extern "C"` com `catch_unwind` **zera todos os out-params** em `VIBERDEN_CB_FAULT` e `VIBERDEN_CB_PANIC`; em pânico de callback de memória/DC, a ponte C++ arma **`UserDefined4 | MemoryAbort`** para que `EmitCheckMemoryAbort` aborte o bloco JIT antes de qualquer `STR` subsequente (com prioridade `FfiCallbackPanic > MemoryFault`).
   - **`[B3]` + `[B3 addendum]` + `[R1]`:** `dynarmic-base` **nunca** segura `Dynarmic::ExclusiveMonitor::Lock()` através de callbacks bloqueantes (`emit_x64_memory.cpp.inc:252-255,311-314`, `exclusive_monitor.h:36-44,54-64`, `docs/architecture.md:442`); cargas/escritas exclusivas e `CLREX` delegam diretamente ao `PhysicalExclusiveMonitor` via `memory_read_exclusive_*`, `memory_write_exclusive_*` e `memory_clear_exclusive` (todos monomorfizados sobre `E: CpuEnv`, sem `dyn CpuEnv`), preservando `A64JitState::exclusive_state` em `StepComplete`/`TicksExhausted` e zerando em `CLREX`, troca de `KThread`, exceção/`SVC`/`ERET` e restauração §9.2.

### 4.2 Patch-set obrigatório de corretude de `dynarmic-base` (`Vibeden@3c88b753` — `[B3 addendum]`, `[B6]`, `[B8]`, `[D5]`, `[D7]`)
Ao compilar `dynarmic-base` na Rodada 1 (Frente B), aplicam-se sobre `Vibeden@3c88b753`:
1. **`[B3 addendum]`:** ajustar `emit_x64_memory.cpp.inc:252-255,311-314` (e `CLREX`) para delegar cargas/escritas exclusivas diretamente a `memory_read_exclusive_*` / `memory_write_exclusive_*` / `memory_clear_exclusive` **sem** reter `Dynarmic::ExclusiveMonitor::Lock()` através de callbacks bloqueantes (`docs/architecture.md:442`).
2. **`[B6]`:** cherry-pick `4bcd3ca3` (alocar `ScratchGpr` antes de branches em `EmitFPFixedU64ToSingle` + auditar `EmitVAddrLookup` na integração de tabela de páginas), cherry-pick `97e7c73d` (guarda de `RegAlloc` em debug e `verify-base`, falhando fechado se configurada sem suporte), e máscara `host_feature_mask` em `block_of_code.cpp:79-96` (permitindo forçar caminho sem AVX512F). O conjunto `289b7bc0` / `fast` fica explicitamente para a Fase 2.
3. **`[B8]`:** em `A64EmitX64::EmitA64DataCacheOperationRaised` (`a64_emit_x64.cpp:525-529`), emitir `EmitCheckMemoryAbort(ctx, inst)` (rebobinando `PC` via `inst->GetArg(0)` `LocationDescriptor` e executando `ForceReturnFromRunCode()`), além de checagem de `halt_reason` em `EmitA64InstructionCacheOperationRaised`.
4. **`[D5]` / `[D7]`:** fronteira de orçamento/latência sob `BlockLinking + enable_cycle_counting` (`a64_emit_x64.cpp:147-151,664-686`) e distinção de retry interno LSE `CAS`/`LDADD` vs `B .` sob `Step()` (`block_of_code.cpp:286-291`, `load_store_exclusive.cpp:34-45,104-113`).
5. **Testes obrigatórios na Frente B (JIT real):** `[B5]` `LDR` panic + `STR [sentinela]`; `[B6]` guarda detecta emissor antigo e corrigido empata com `InterpA64` sem AVX512F sob pressão de GPRs (bit 63 = 0 e 1, Windows e Linux); `[B7]` `ADD` em `0x1FFC` + `0x2000` NX/`Unmapped` em cache frio e quente vs 2 passos de `InterpA64` + concessão de `X`/invalidação; `[B8]` `DC ZVA` em RO + `STR [sentinela]` (fault e panic) e sucesso 64 B vs `InterpA64`; `[D5]` loop ligado + `budget < block_len`; `[D7]` LSE retry vs `B .`.

### 4.3 Tabela de 18 símbolos C e `DynarmicWakeState`
- **18 símbolos:** `abi_info`, `opt_bit_by_name`, `monitor_create`, `monitor_destroy`, `monitor_clear`, `monitor_clear_processor`, `create`, `destroy`, `run`, `step`, `halt_execution` (`UserDefined1` apenas), `clear_halt` (`UserDefined1` apenas), `get_context`, `set_context`, `set_tpidrro_el0`, `invalidate_cache_range`, `clear_cache`, `clear_exclusive_state`.
- **`DynarmicWakeState` (`WakeStateCore<StdWakeSync>`, `impl InterruptWake`, `[R6]`):** `handle: AtomicPtr`, `state: AtomicU64` (`bit 63 = CLOSING_BIT`, `bits 0..62 = in_flight`), `drop_wait: (Mutex<bool>, Condvar)` só no caminho frio de `Drop`; zera `handle` somente após `in_flight == 0` — **mesma máquina de estados verificada exaustivamente com 4 modelos `loom::model` (`LoomWakeSync`) em `cargo test`**.
- **Ordem estrita de destruição na `Session`:** `DynarmicA64` (todos os núcleos em `StoppingProducers`) → `viberden_dynarmic_monitor_destroy` (`Arc<ExclusiveMonitorInner>`) → `GuestMemory` (`DrainingBackend`/`Stopped`). `viberden-host-mem` não instala VEH/`sigaction` (§6.3 item 4).

---

## 5. Lote 1.0.4 — `viberden-memory-model::guest_access`

- **Superfície:** `Contrato` (`pub` API em `viberden-memory-model`, Camada 1 `#![forbid(unsafe_code)]`, dependências mantidas em `viberden-types` + `viberden-policy`).
- **Arquivos:** `crates/viberden-memory-model/src/{lib.rs, guest_access.rs}`.

### 5.1 `GuestAccessError` e `CoherenceFaultKind`
- `CoherenceFaultKind` (`Copy`, `Eq`, `Hash`, `Display`): `WriteLogFull | UnknownWriter | LedgerError | ReadbackFailed | Other`.
- `GuestAccessError` (`Copy`, `Eq`, `Hash`, `Display`, `Error`, payload ≤ 24 B): `Unmapped { addr, len }`, `PermissionDenied { addr, len }`, `Alignment { addr, required_align }`, `AddressOverflow { addr, len }`, `BufferLengthMismatch { expected, actual }`, `CoherenceFault { addr, len, kind }`.
- Mapeamento determinístico `to_cpu_memory_fault(self, access, fallback_addr, access_size) -> CpuMemoryFault` (`Unmapped`/`AddressOverflow` → `Unmapped`; `PermissionDenied` → `PermissionDenied`; `Alignment` → `Alignment`; `CoherenceFault`/`BufferLengthMismatch` → `HostArenaFault`).
- Escopo: `GuestMemoryAccess` cobre acessos de **dados** (`Read`/`Write`); busca de instruções (`Execute` / `NoExecuteFault`) passa por `CpuEnv::read_code` (Lote 1.0.2).

### 5.2 `KernelZeroKind`, `GuestMemoryAccess`, `SessionCoherenceGate` e `PhysicalExclusiveMonitor` (§7.2, `[B3]`, `[B4]`, `[B9]`)
- **`KernelZeroKind` (`Copy`, `Eq`, `Hash`, `[B9]`):** `FreshAllocationZero | HeapGrowthZero | ProcessImageBssZero` (todos mapeados para `EmulatorWriteKind::KernelZeroOnMap`). **`svcMapMemory` e `svcUnmapMemory` NUNCA chamam `kernel_zero_range`:** são operações puras de mapeamento/permissão (`MappingEpoch` apenas, 0 bytes zerados, 0 `ContentEpoch`, 0 write-log), pois o destino compartilha o mesmo grupo físico da origem (`Vibeden@8f45ec86:k_page_table_base.cpp:1074-1105,1177-1199`). Frente D (`viberden-hos`) é a única autoridade que decide obrigações reais de zeramento.
- `pub trait GuestMemoryAccess` (consumida via `&mut impl GuestMemoryAccess`, zero `dyn` no caminho quente):
  - `read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError>` (exige `Read`)
  - `write_bytes(&mut self, addr: GuestVAddr, writer: WriterId, src: &[u8]) -> Result<(), GuestAccessError>` (exige `Write`, caminho atômico em 2 fases)
  - `zero_range(&mut self, addr: GuestVAddr, len: ByteLen, writer: WriterId) -> Result<(), GuestAccessError>` (buffer gravável do guest/HLE, exige `Write`)
  - `kernel_zero_range(&mut self, addr: GuestVAddr, len: ByteLen, writer: WriterId, kind: KernelZeroKind) -> Result<(), GuestAccessError>` (privilegiado do kernel em alocações reais novas/crescimento de heap/BSS — **não** exige permissão `Write` do guest, publicado via protocolo `[B4]`).
- **`SessionCoherenceGate` e escrita atômica tudo-ou-nada em 2 fases (`[B4]`):** porta dedicada (nunca mutex de cache GPU do `Back`, sempre solta durante esperas) serializando transições do `PageLedger` com o `Back` (`docs/architecture.md:383-385,415,728-730`). **Fase 1** pré-valida overflow, `MappingEpoch` estável, permissões, `land-first` com revalidação integral, folga de `ContentEpochClock`, registro de `writer` e **pré-reserva todas as `K` vagas** no `CpuWriteLogBank` ANTES de copiar 1 byte (recusando `K > capacity` ou falta de vaga com 0 mutação); **Fase 2** executa commit infalível.
- **`PhysicalExclusiveMonitor` por grânulo físico de 64 B (`[B3]` + adendo anti-deadlock):** mantido na sessão em `viberden-host-mem` e compartilhado por `InterpA64` e `DynarmicA64`. Em `exact`, arma write-watch nas páginas reservadas para que `STR` comum via fastmem sofra trap e invalide; toda escrita (CPU/fastmem, HLE, kernel zero, DMA/readback, VA alias, `STXR`) invalida grânulos sobrepostos indivisivelmente com o commit de `STXR`; `STXR` rejeitado altera 0 RAM/época/log. **Anti-deadlock (`docs/architecture.md:442`):** nunca segura trava do monitor nem `SessionCoherenceGate` durante espera GPU (`land-first`); resolve espera fora de ambas e revalida `MappingEpoch`, produtor e reserva na reentrada.
- Faixas vazias retornam `Ok(())` sem tocar RAM/ledger/write-log; `addr.checked_add(len).is_none()` retorna `Err(AddressOverflow)`.

### 5.3 `GuestPod`, `GuestPtr<T: GuestPod>` e buffer scratch reutilizável (`> 64 B`)
- `GuestPod: Copy + Sized`: `const SIZE: usize; const ALIGN: usize;` (alinhamento arquitetural AArch64, não do host §15), `from_le_bytes(&[u8]) -> Result<Self, GuestAccessError>`, `write_le_bytes(self, &mut [u8]) -> Result<(), GuestAccessError>` (rejeita `len != Self::SIZE` com `BufferLengthMismatch`).
- Implementado para `u8/u16/u32/u64/u128`, `i8/i16/i32/i64/i128`, `impl<const N: usize> GuestPod for [u8; N]`, `[u32; 2/4/8]` e `[u64; 2/4]`.
- `GuestPtr<T: GuestPod>` (`#[repr(transparent)]`, `PhantomData<fn() -> T>`, `Copy`/`Eq`/`Hash`/`Debug`/`Display`/`Send`/`Sync`):
  - **Invariante semiaberta unificada** com `AddressSpace::validate_byte_span` e `PageLedger::validate_byte_range`: `addr.checked_add(ByteLen::new(T::SIZE as u64)).is_some()`.
  - `new(addr)`, `new_unaligned(addr)`, `addr()`, `is_aligned()`, `checked_add(count: u64)`, `read(mem)`, `write(mem, writer, value)`, **`read_with_scratch(mem, scratch: &mut Vec<u8>)`**, **`write_with_scratch(mem, writer, value, scratch: &mut Vec<u8>)`**.
  - **Buffer `> 64 B` por produtor efetivo:** `PodBufferStrategy::{Inline, ScratchOrHeap}` (`<= 64 B` inline; `> 64 B` usa buffer scratch reutilizável por `WriterId`/produtor efetivo — nunca indexando vetor de núcleos com `HleService(id)`, `09563d63`/`7d9a21e3`), restringindo fallback de heap em `read`/`write` a transferências HLE esporádicas com contador (`oversized_pod_heap_allocs`).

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

- **Nota de independência de fontes (§14.1 item 5) e ressalvas `[D3]`:** fatos Switch 1 são corroborados por documentação pública independente (Switchbrew/Atmosphère/`libnx`); fatos Switch 2 vêm de `Vibeden` + `Longshot` (citado em `architecture.md`), **não comprovadamente independentes** — registrado explicitamente nos doc-comments de `SWITCH2`. Documentadas também as ressalvas `[D3]`: 39 bits é o padrão A64 (processos A64 de 36 bits devem ser recusados explicitamente pelo loader) e `6547 MiB` em devkit 8 GiB é escolha de emulador.
- **Conversões puras `u128` e regra de prazo `[D6]`:** `ticks_to_nanos_floor`, `ticks_to_nanos_ceil`, `nanos_to_ticks_floor`, `nanos_to_ticks_ceil` → `Result<u64, TickConversionError>` (`cntfrq_hz == 0` retorna `Err(ZeroFrequency)` nas 4 funções; limites exatos verificados em `u64::MAX`: Switch 1 `354_177_486_215_223_391`, Switch 2 `576_460_752_303_423_487`). O relógio virtual do guest avança em **ticks inteiros de `CNTPCT`** (`now_tick.checked_add(nanos_to_ticks_ceil(delta_ns))`); quando a origem for um timestamp em nanossegundos com fração de tick, o chamador DEVE calcular o prazo absoluto `start_ns.checked_add(delta_ns)` antes de aplicar `nanos_to_ticks_ceil` (nunca `floor(start_ns) + ceil(delta_ns)`, verificado pelo teste `31 ns + 2 ns` a `31,25 MHz`).

---

## 7. Lote 1.0.6 — Checagem cruzada, posse exclusiva e abertura das frentes

A codificação da Etapa 1.0 respeita o grafo real de compilação em **3 waves**:
- **Wave 1 (em paralelo, concluída e aprovada):** `1.0.1` (`viberden-types::cpu::{context, halt}`, `APROVADO` em `73dab29`) + `1.0.5` (`viberden-hw-spec::platform`, `APROVADO` em `ee2d278`/`5411c26`).
- **Wave 2 (em paralelo, após 1.0.1):** `1.0.2` (`viberden-types::cpu::{interrupt, core, env}` + `docs/architecture.md` §6.1, delta `R1`–`R2` em `0ecaed3`/`cc6ae50`) + `1.0.4` (`viberden-memory-model::guest_access`, delta mock/telemetria em `19b20b5`).
- **Wave 3 (após 1.0.1 + 1.0.2):** `1.0.3` (`viberden-cpu-dynarmic`, delta `R1`–`R7` + `loom` em `7d7ba64`) e `1.0.6` (`viberden-session` validação conjunta `R8` em `a3bea1f`).

Cada lote passa por `fmt` + `clippy` (Camada 1 `pure`: host, Windows e Android com `-F unsafe_code`; Camada 2 `unsafe-island`: host e `x86_64-pc-windows-msvc` com `-D warnings`) + `cargo test --locked` + `cargo-mutants` (`0 missed, 0 timeout`) + revisão independente de código, e integra na `dev` (Fase 0 já promovida em `origin/main` `fde51d3`) com `cargo xtask check` 6/6 `GREEN`.

Fechada a Etapa 1.0, abrem-se os **5 worktrees paralelos** com posse exclusiva (Rodada 1 → Degrau 1A `nxdiag`; Rodada 2 → Degrau 1B `amberlith` e 1º jogo):
- **Frente A (`feat/phase1-interp-a64`):** `crates/viberden-cpu-interp/` (Camada 1 pura) + vetores dourados de 3ª fonte; na Rodada 2, correções diferenciais da CPU (`[D5]`, `[D7]`).
- **Frente B (`feat/phase1-dynarmic-base`):** `crates/viberden-cpu-dynarmic/` (wrapper C++ + `dynarmic-base` `3c88b753` com patch-set obrigatório `4bcd3ca3`/`97e7c73d`/`B8` + `cpu-oracle`, cobrindo `[B3]`/`[B5]`–`[B8]`/`[D1]`/`[D5]`/`[D7]`).
- **Frente C (`feat/phase1-host-mem`):** `crates/viberden-host-mem/` (Camada 2 `unsafe-island`: RAM física, fastmem+serviço, `HostPage`, `SessionCoherenceGate`, `PhysicalExclusiveMonitor`, escrita em 2 fases `[B4]`, scratch por produtor efetivo, `impl GuestMemoryAccess`, sem VEH/`sigaction`).
- **Frente D (`feat/phase1-hos`):**
  - *Rodada 1:* `crates/viberden-hos/` (Camada 1 pura: `KPageTable`/loader NRO-NSO-NPDM com separação `[B9]` de `MappingEpoch` vs `ContentEpoch`, objetos/handles, scheduler 1 thread/core, SVCs, CMIF/TIPC, `ServiceGapReport`, casos-semente §14.1).
  - *Rodada 2 (antes do Degrau 1B):* serviços HOS estendidos e **integração de VI (`vi` + fila de buffers de apresentação)**.
- **Frente E (`feat/phase1-maxwell`):**
  - *Rodada 1:* `crates/viberden-hw-spec/src/maxwell/` + `crates/viberden-gpu-core/` (GPFIFO/Puller, Macros, Maxwell 2D/3D/DMA, TIC/TSC único, `GpuOp` reais).
  - *Rodada 2 (antes do Degrau 1B):* **`crates/viberden-shader/`** e **integração real do `Back` Vulkan (`crates/viberden-gpu-vk/`)** substituindo o caminho sintético de `crates/viberden-gpu-core/src/pipeline.rs:57-83,707-729`.
- **Integrador F (`feat/phase1-contracts` → `dev`):** `Cargo.toml`, `Cargo.lock`, `xtask` (ligando estágio `spirv-val` antes de `viberden-shader`), migração de `crates/viberden-session/src/runtime.rs:685-705` para `viberden_hw_spec::PlatformFacts` (`[D4]`), replay/captura `.vrtrace` e validação pré-WSI, `docs/architecture.md`, `docs/status.md`, revisões independentes e integração contínua por lotes curtos.

---

## 8. Matriz de aceitação — Regressões históricas do Vibeden (`c4d7de9`)

Os casos abaixo (hashes curtos do `Vibeden` até `8f45ec86`) são **critérios de aceitação obrigatórios nas frentes reais** conforme cada consumidor entra em uso, reaproveitando `docs/architecture.md:1719-1743` e **sem duplicá-los em mocks da Etapa 1.0**:

- **Memória, concorrência e ciclo de vida:**
  - *C + Back:* suspender operação de 2 segmentos na fence e remapear apenas o segundo; revalidar identidade, época, permissão e produtor da faixa inteira; preservar escrita nova contra pouso antigo; cobrir mapeamento descontínuo e alias (`7c93c0e7`, `6dd9ce3d`, `cef42c45`, `f9d2d0c9`).
  - *C (Windows / página host > 4 KiB):* desmapear o meio de três regiões preservando laterais RO e sem acesso (`f48984e9`), e preservar proteção por subpágina.
  - *C / D:* leituras concorrentes de serviço e do último núcleo com áreas temporárias próprias e fila por produtor efetivo — ID de serviço nunca indexa vetor de núcleos (`09563d63`, `7d9a21e3`); encerramento de sessão publicando `STOP` antes de acordar timer e fechando admissão de novos mapas antes de drenar aceitos e desmontar memória (`52ea15f9`, `526b31b2`).
- **Imagem e ordem de execução (Degrau 1B em diante):**
  - *E → Back:* envio palavra a palavra, rajadas e corte no meio do upload mantendo bytes/ordem/contagem de draws instanciados (`9fca3e8f`, `8dcbeb8d`); ordinal interno fixo preservado em retries; dois escritores sobrepostos no mesmo `WorkSeq` com leitura intermediária (`docs/architecture.md:731-742`).
  - *C / E → Back:* clear DMA com sentinelas, relatório de consulta de 16 B atravessando página, leitura de uniforme no mesmo tick após escrita por alias, timestamp/invalidação (`5982c380`, `577b4656`, `4d29c416`), e consulta de oclusão com clear diferido (`09210ad4`).
  - *Back Vulkan (Frente E Rodada 2):* leitura de cor após escrita estilo Bananza em AMD (blocos 64×64, `10145453`), profundidade apenas carregada sem fins de passe desnecessários (`27d55981`), e sincronização/layout legais (ou recusa explícita em `exact`) para leitura+escrita no mesmo draw.
  - *E + Back:* alternância RT/Zeta dinâmica estilo FE (`45e54ea2`), reemissão de vertex buffer em novo submit (`b8cd8bf5`), `compute → indireto → draw` entre submits (`e901b647`), reinterpretação depth/stencil e atlas atrasado lido vários quadros depois (`b3fa2509`).
  - *Shaders (Frente E Rodada 2 + F):* além de `spirv-val`, checagem estrutural de realimentação do laço CAS e escopo/semântica de barreiras sob contenção com timeout (`7b3e333a`, `96ba6df6`).
  - *VI + Replay (Frente D Rodada 2 + F):* em `exact`, pixels pré-WSI contra valores independentes, tolerâncias declaradas antes do teste, e bissecção do primeiro passe divergente (`docs/architecture.md:1402-1410`).
- **Custo e critérios de promoção:**
  - *Fase 1:* telemetria de alocações, tempo de espera por motivo, cópias, bytes de readback, submissões, fins de passe e despertares por pacote, separando espera necessária de serialização (`2524207d`, `94a99458`), mantendo `exact` como referência.
  - *Fase 2:* pressão de VRAM com remapeamento esparso, atualização de 1 camada e temporários ASTC em voo em GPU de 8 GB (`834736d0`, `8f45ec86`), recompilações ao reabrir jogo (`4bba193f`), avaliação de `dynarmic-fast` incluindo os 4 casos de `289b7bc0`, e promoção de padrão relaxado somente com A/B (N ≥ 3, ruído declarado, cauda e 1% low) em NVIDIA + AMD no Windows (§13.1).
