# Etapa 1.0 — Contratos Compartilhados da Fase 1

Arquivo de passagem descartável da Etapa 1.0 (`git rm` ao encerrar a preparação da Fase 1).
Branch isolada: `feat/phase1-contracts` em `E:\GitRepos\VibeRden-wt\phase1-integ` (base `a09b5ae`).

## Sequência de lotes da Etapa 1.0

- **1.0.1:** `viberden-types::cpu::{context, halt}` — `CpuContext`, `Pstate`, `Fpcr`, `Fpsr`, `InterruptMask`, `ActiveInterrupts`, `CpuMemoryFault`, `HaltReason` *(este desenho)*.
- **1.0.2:** `viberden-types::cpu::{core, env, interrupt}` + sync de `docs/architecture.md` §6.1 (`CpuInterruptHandle` + `InterruptWake`, `CpuCore`, `CpuEnv`).
- **1.0.3:** `viberden-cpu-dynarmic` — ABI C v1 (`include/viberden_dynarmic_v1.h`), tipos `#[repr(C)]`, conversões e validações (sem CMake/C++ ainda).
- **1.0.4:** `viberden-memory-model::guest_access` — contrato coerente `GuestMemoryAccess` + `GuestPod` + `GuestPtr<T>`.
- **1.0.5:** `viberden-hw-spec::platform` — fatos Switch 1/2 (duas fontes) + submódulos `maxwell`/`hos_catalog`.
- **1.0.6:** Checagem cruzada final dos contratos + mapa de posse para abertura dos 5 worktrees.

---

## Desenho — Lote 1.0.1 (`viberden-types::cpu::{context, halt}`)

### Superfície declarada
- **Classe:** `Contrato` (`pub` API em crate da Camada 1 `#![forbid(unsafe_code)]`, `viberden-types`).
- **Arquivos tocados:** `crates/viberden-types/src/lib.rs`, `crates/viberden-types/src/cpu/{mod.rs, context.rs, halt.rs}`.
- **Restrições duras:** zero dependências externas; zero dependências de Dynarmic, HOS ou memória física; zero campos específicos de `x86_64` ou do host (`docs/architecture.md` §15); nenhuma lógica de execução; representações `#[repr(C)]` da ABI C permanecem em `viberden-cpu-dynarmic` (Lote 1.0.3).

### Problema e objetivo
Tanto o interpretador puro (`viberden-cpu-interp`, Camada 1), o JIT (`viberden-cpu-dynarmic`, Camada 2), o kernel/scheduler (`viberden-hos`, Camada 1) quanto o oráculo diferencial (`viberden-cpu-oracle`) precisam compartilhar o mesmo estado arquitetural AArch64 EL0 e a mesma taxonomia fechada de motivos de parada — sem dependência circular, sem mistura acidental entre `PSTATE`/`FPCR`/`FPSR` e sem permitir `HaltReason::Interrupt` vazio.

### Mecanismo e contratos exatos

#### 1. `viberden_types::cpu::context`
- `pub const GPR_COUNT: usize = 31;` (`X0..X30`) e `pub const SIMD_COUNT: usize = 32;` (`V0..V31`).
- `Pstate(u32)` (`#[repr(transparent)]`, `Debug`, `Default`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`):
  - Constantes: `N_BIT = 0x8000_0000`, `Z_BIT = 0x4000_0000`, `C_BIT = 0x2000_0000`, `V_BIT = 0x1000_0000`, `NZCV_MASK = 0xF000_0000`.
  - Métodos `const`: `new(raw: u32)`, `raw(self) -> u32`, `n/z/c/v(self) -> bool`, `nzcv_bits(self) -> u32`, `with_nzcv(self, n: bool, z: bool, c: bool, v: bool) -> Self` (preserva todos os bits fora de `NZCV_MASK`).
- `FpRoundingMode` (`Debug`, `Default`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`): `TieEven` (`0b00`, padrão), `PlusInfinity` (`0b01`), `MinusInfinity` (`0b10`), `Zero` (`0b11`).
- `Fpcr(u32)` (`#[repr(transparent)]`, `Debug`, `Default`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`):
  - Constantes ARMv8: `AHP_BIT = 1 << 26` (`0x0400_0000`), `DN_BIT = 1 << 25` (`0x0200_0000`), `FZ_BIT = 1 << 24` (`0x0100_0000`, `docs/architecture.md` §6.2), `RMODE_MASK = 0x00C0_0000`, `FZ16_BIT = 1 << 19` (`0x0008_0000`, ARMv8.2-FP16).
  - Métodos `const`: `new(raw: u32)`, `raw(self) -> u32`, `ahp/dn/fz/fz16(self) -> bool`, `rounding_mode(self) -> FpRoundingMode`. Preserva todos os bits brutos em `raw()` para o oráculo diferencial.
- `Fpsr(u32)` (`#[repr(transparent)]`, `Debug`, `Default`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`):
  - Constantes ARMv8: `QC_BIT = 1 << 27` (`0x0800_0000`, saturação cumulativa SIMD), `IDC_BIT = 1 << 7` (`0x0000_0080`), `IXC_BIT = 1 << 4` (`0x0000_0010`), `UFC_BIT = 1 << 3` (`0x0000_0008`), `OFC_BIT = 1 << 2` (`0x0000_0004`), `DZC_BIT = 1 << 1` (`0x0000_0002`), `IOC_BIT = 1 << 0` (`0x0000_0001`).
  - Máscaras distintas (`[D1]`): `EXCEPTION_MASK = IDC|IXC|UFC|OFC|DZC|IOC` (`0x0000_009F`, as 6 flags IEEE-754) e `CUMULATIVE_MASK = QC | EXCEPTION_MASK` (`0x0800_009F`).
  - Métodos `const`: `new(raw: u32)`, `raw(self) -> u32`, `qc/idc/ixc/ufc/ofc/dzc/ioc(self) -> bool`, `has_any_exception(self) -> bool` (`EXCEPTION_MASK`), `has_any_cumulative_flag(self) -> bool` (`CUMULATIVE_MASK`), `union_cumulative(self, other: Self) -> Self` (faz OR apenas dos bits em `CUMULATIVE_MASK`, preservando bits reservados de `self`). Preserva todos os bits brutos em `raw()` para comparação de `FPSR` no `viberden-cpu-oracle` (§6.2).
- `CpuContext` (`#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]`):
  - Campos públicos: `x: [u64; GPR_COUNT]`, `sp: u64`, `pc: GuestVAddr`, `pstate: Pstate`, `v: [u128; SIMD_COUNT]` (little-endian: lane 0 = 64 bits baixos, lane 1 = 64 bits altos), `fpcr: Fpcr`, `fpsr: Fpsr`, `tpidr_el0: u64`, `tpidrro_el0: u64`.
  - Acessores checados (sem indexação que possa dar panic): `gpr(&self, index: u8) -> Option<u64>`, `set_gpr(&mut self, index: u8, value: u64) -> bool`, `simd(&self, index: u8) -> Option<u128>`, `set_simd(&mut self, index: u8, value: u128) -> bool`, `simd_u64_pair(&self, index: u8) -> Option<[u64; 2]>`, `set_simd_u64_pair(&mut self, index: u8, pair: [u64; 2]) -> bool`.
  - Helpers puros `const fn`: `u128_to_le_u64_pair(u128) -> [u64; 2]` e `u128_from_le_u64_pair([u64; 2]) -> u128` via desestruturação de `to_le_bytes`/`from_le_bytes` (zero `unsafe`, zero casts truncantes, zero `arithmetic_side_effects`).

#### 2. `viberden_types::cpu::halt`
- `InterruptMask(u32)` (`#[repr(transparent)]`, `Debug`, `Default`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`, `Display`):
  - Bits fechados e donos (`[D2]`):
    - `NONE (0)`: nenhum sinal pendente;
    - `IRQ (1 << 0)`: produtor = kernel/timer/IPI → consumidor = scheduler / loop do núcleo;
    - `PAUSE (1 << 1)`: produtor = `SessionCoordinator` → consumidor = fronteira de pausa observada (§3.1, §9.2);
    - `STOP (1 << 2)`: produtor = `SessionCoordinator` → consumidor = encerramento `StoppingProducers` (§3);
    - `BREAK_LOOP (1 << 3)`: produtor = scheduler/debugger → consumidor = quebra local da fatia de `run()` sem IRQ externo;
    - `ALL_KNOWN (0x0000_000F)`.
  - `from_bits(bits: u32) -> Option<Self>` falha fechado (`None`) para qualquer bit desconhecido (`PRINCIPLES.md`: nada falha em silêncio).
  - `bits(self) -> u32`, `is_empty(self) -> bool`, `contains(self, other: Self) -> bool`, `intersects(self, other: Self) -> bool`, `union(self, other: Self) -> Self`, `difference(self, other: Self) -> Self`.
- `ActiveInterrupts(NonZeroU32)` (`#[repr(transparent)]`, `Debug`, `Clone`, `Copy`, `PartialEq`, `Eq`, `Hash`, `Display`):
  - Subconjunto não-vazio garantido em tempo de compilação de `InterruptMask` (torna `HaltReason::Interrupt` vazio irrepresentável, com nicho `Option<ActiveInterrupts>` de 4 bytes).
  - `new(mask: InterruptMask) -> Option<Self>`, `from_bits(bits: u32) -> Option<Self>`, `mask(self) -> InterruptMask`, `bits(self) -> u32`, `contains(self, other: InterruptMask) -> bool`, `intersects(self, other: InterruptMask) -> bool`.
- `MemoryAccessKind` (`Read | Write | Execute`), `MemoryFaultKind` (`Unmapped | PermissionDenied | Alignment | HostArenaFault`), `CpuMemoryFault { addr: GuestVAddr, size: ByteLen, access: MemoryAccessKind, kind: MemoryFaultKind }` — todos `Copy`, `Eq`, `Hash`, `Display`.
- `InternalFaultKind` (`FfiCallbackPanic | BackendError | InvalidState`) — `Copy`, `Eq`, `Hash`, `Display`.
- `HaltReason` (`#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]`, `Display`):
  - `StepComplete` — `step()` aposentou 1 instrução normalmente.
  - `TicksExhausted` (`[B1]`) — término normal de orçamento determinístico de ciclos/ticks em `run()` (`InterpA64::run()` por quantum, `Dynarmic::A64::Jit::Run()` devolvendo `Dynarmic::HaltReason(0)`, relógio virtual §3.1 e `viberden-cpu-oracle` §6.2). Distinto de `StepComplete` e de `Interrupt(ActiveInterrupts)`.
  - `Interrupt(ActiveInterrupts)` — parada por sinal assíncrono/externo não-vazio.
  - `Svc { imm: u16 }` — `SVC #imm16` (imediato arquitetural de 16 bits). **Convenção de PC:** `context.pc == svc_pc + 4` (próxima instrução, igual a ARMv8 ELR_EL1 / HOS / `dynarmic`).
  - `Breakpoint { pc: GuestVAddr, imm: u16 }` — `BRK #imm16`. **Convenção de PC (`[B2]`):** `context.pc == pc` (endereço da própria instrução `BRK`, até o kernel/debugger avançar; na ponte `dynarmic` do Lote 1.0.3, rebobinar `PC` para `pc` e extrair `imm16 = (opcode >> 5) & 0xFFFF` lendo o código em `pc`, `[D3]`).
  - `UndefinedInstruction { pc: GuestVAddr, opcode: u32 }` — codificação definida pela arquitetura como indefinida/não alocada (§6.2: separada de `UnsupportedInstruction`). **Convenção de PC (`[B2]`):** `context.pc == pc` (endereço da instrução faltosa; a ponte `dynarmic` rebobina `PC` para `pc`, já que `TranslatorVisitor::RaiseException` avança `pc + 4` antes do callback).
  - `UnsupportedInstruction { pc: GuestVAddr, opcode: u32 }` — codificação AArch64 válida ainda não implementada pelo backend (§6.2, lacuna contada). **Convenção de PC (`[B2]`):** `context.pc == pc` (endereço da instrução faltosa; mesma regra de rebobinamento na ponte `dynarmic`).
  - `MemoryFault { pc: GuestVAddr, fault: CpuMemoryFault }` — falta estruturada de memória (§6.3 item 4). **Convenção de PC (`[B2]`):** no modo preciso — obrigatório em `exact`, `verify-base`, `verify-fast`, `InterpA64`, `NoExecuteFault` e `dynarmic` com `check_halt_on_memory_access = true` — vale `context.pc == pc` (endereço da instrução faltosa; igual a `fault.addr` em falta de fetch/NoExecute). Em eventual modo rápido futuro com `check_halt_on_memory_access = false` (proibido em `verify`), `pc` reporta a fronteira do bloco.
  - `InternalFault(InternalFaultKind)` — erro fatal interno de backend/FFI (§6.3 item 2, sem panic cruzando FFI).
- **Regras de fronteira 1.0.1 → 1.0.3 (`[D3]`):**
  - `Dynarmic::HaltReason::CacheInvalidation` (`IC IVAU`/`IC IALLU`) é consumido internamente em `CpuCore::run()` sem virar variante de `HaltReason` (e em `step()` resulta em `StepComplete`).
  - Quando um `Interrupt` assíncrono concorre com parada síncrona (`Svc`, `Breakpoint`, `UndefinedInstruction`, `UnsupportedInstruction`, `MemoryFault`, `InternalFault`), `CpuCore::run()` devolve a parada síncrona preservando o bit pendente no `CpuInterruptHandle` para a próxima fronteira.

### Dono, threads e ciclo de vida
Todos os tipos são valores puros (`Send + Sync`, sem mutabilidade interior, sem ponteiros). A posse do contexto vive na própria Guest CPU Thread; snapshots para controle/oráculo são copiados por valor (`docs/architecture.md` §5.2).

### O que NÃO muda
- Módulos existentes de `viberden-types` (`addr`, `facts`, `handle`, `cache_padded`).
- `Cargo.toml`, `Cargo.lock`, `xtask`, `docs/architecture.md` (atualização de §6.1 entra no Lote 1.0.2 junto com `CpuInterruptHandle`/`CpuCore`/`CpuEnv`).
- Nenhum código de `viberden-gpu-vk` ou `viberden-cli` (falha pré-existente da Fase 0 permanece isolada).

### Verificação e mutação
- `cargo fmt --all -- --check`
- `cargo clippy --all-targets --all-features -p viberden-types -- -D warnings -F unsafe_code` (nativo, `x86_64-pc-windows-msvc` e `aarch64-linux-android`)
- `cargo xtask check --windows-only`
- `cargo test --locked -p viberden-types` (cobrindo todos os bits, preservação de bits reservados/não-NZCV, modos de arredondamento, endianness SIMD `[u64; 2] <-> u128`, índices fora dos limites `31/32/255`, rejeição de bits desconhecidos e zero em `InterruptMask`/`ActiveInterrupts`, layout `const` e `Display`)
- `cargo mutants --no-shuffle --in-diff` sobre o diff de `crates/viberden-types`: exige `caught > 0`, `missed == 0`, `timeout == 0`.

### Pare se
- O revisor de desenho apontar `[B]` que exija alterar `docs/architecture.md` já no 1.0.1 ou redesenhar a divisão 1.0.1/1.0.2.
- O código de produção do lote ultrapassar ~400 LOC.
