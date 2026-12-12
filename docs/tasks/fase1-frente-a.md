# Fase 1 — Frente A (`viberden-cpu-interp`) · Desenho Rodada 1 / Lote `1.1.1a`

Arquivo descartável de desenho da Frente A (`feat/phase1-interp-a64`, base `20ba3d7`).
Subordinado a `PRINCIPLES.md`, `docs/architecture.md` (§2, §5, §6.1, §6.2, §15) e `docs/tasks/fase1.md`.

---

## 1. Classificação de Superfície

- **Classe:** `Contrato` (`docs/roles/orchestrator.md` §1).
- **Crate novo (Camada 1 `pure`):** `crates/viberden-cpu-interp/` com `#![forbid(unsafe_code)]`, dependência única `viberden-types` (zero dependência C/C++, zero `*-sys`, compilável e testável em Linux, Windows e cross-check `x86_64-pc-windows-msvc` / `aarch64-linux-android`).
- **Itens `pub` expostos no Lote `1.1.1a`:**
  - `pub struct InterpA64` (`Debug`, `Default`, `Send`, `Sync` — sem parâmetro de tipo `E` e sem `PhantomData`; implementa `CpuCore<E>` para todo `E: CpuEnv`).
  - `InterpA64::new() -> Self`
  - `InterpA64::with_context(ctx: CpuContext) -> Self`
  - `InterpA64::is_poisoned(&self) -> bool`
  - `impl<E: CpuEnv> CpuCore<E> for InterpA64` (10 métodos do contrato em `crates/viberden-types/src/cpu/core.rs:96-212`).
  - `pub const DCZID_EL0_64B: u64 = 0x0000_0004` (`BS = 4` → `4 << 4 = 64 B`, `DZP = 0` → `DC ZVA` permitido; alinhado com `crates/viberden-types/src/cpu/env.rs:32-33`).
- **Ilhas `unsafe`:** nenhuma (`#![forbid(unsafe_code)]`).
- **Tipos que cruzam thread:** somente `CpuInterruptHandle` (já fechado em `crates/viberden-types/src/cpu/interrupt.rs:144-188`), obtido via `CpuCore::interrupt_handle(&self)` a partir de `CpuInterruptController::new(None)`.

---

## 2. Fatiamento da Rodada 1 (`1.1.1a`–`1.1.1d`)

Cada sub-lote fica em **≤ ~400 LOC de produção** (fora testes e vetores de dados), com **1 efeito por commit** e testes unitários + `cargo-mutants` verdes. O crate entra em `[workspace].members` no `Cargo.toml` raiz pelo Integrador F junto à integração de `1.1.1a` (com > 0 testes reais, atendendo `xtask/src/main.rs:279-291`).

| Sub-lote | Escopo | Módulos adicionados/estendidos | Teto est. prod LOC |
| --- | --- | --- | --- |
| **`1.1.1a`** | Núcleo `InterpA64` (`impl CpuCore<E>`, `[R1]`, `[R2]`, `CpuInterruptController`, máquina de estados `step`/`run`, prioridade de `HaltReason`) + decodificador top-level A64 (`UndefinedInstruction` ≠ `UnsupportedInstruction`) + família **Branches & System** (`B`/`BL`/`BR`/`BLR`/`RET`, `B.cond`/`CBZ`/`CBNZ`/`TBZ`/`TBNZ`, `SVC`, `BRK`, `NOP`/hints, `CLREX`, `ISB`/`DSB`/`DMB`, `MRS`/`MSR` para `TPIDR_EL0`/`TPIDRRO_EL0`/`CNTPCT_EL0`/`CNTFRQ_EL0`/`DCZID_EL0`/`NZCV`) | `lib.rs`, `core.rs`, `decode.rs`, `exec_branch_sys.rs` | ~380 |
| **`1.1.1b`** | **Data Processing — Immediate & Register**: `ADR`/`ADRP`, `ADD`/`ADDS`/`SUB`/`SUBS` (imm, shifted/extended reg), `ADC`/`ADCS`/`SBC`/`SBCS`, lógicas (imm com decodificador de bitmask + shifted reg), `MOVN`/`MOVZ`/`MOVK`, bitfield (`SBFM`/`BFM`/`UBFM`), `EXTR`, `CCMN`/`CCMP`, `CSEL`/`CSINC`/`CSINV`/`CSNEG`, 1/2/3-source (`RBIT`/`REV*`/`CLZ`/`CLS`, `UDIV`/`SDIV`, `LSLV`/`LSRV`/`ASRV`/`RORV`, `MADD`/`MSUB`/`SMADDL`/`SMSUBL`/`SMULH`/`UMADDL`/`UMSUBL`/`UMULH`) | `exec_dp_imm.rs`, `exec_dp_reg.rs` | ~380 |
| **`1.1.1c`** | **Load/Store + LL/SC + LSE + Cache Ops**: single/pair/literal (`LDR*`/`STR*`/`LDP`/`STP`/`LDUR`/`STUR`/`PRFM` como NOP; pre/post/unsigned/reg offset), LL/SC (`LDXR`/`LDAXR`/`STXR`/`STLXR` 8–64b, `LDXP`/`LDAXP`/`STXP`/`STLXP` 64–128b) com reserva local `Option<ExclusiveReservation>` preservada em `StepComplete`/`TicksExhausted`/`Interrupt` e limpa em `CLREX`/`clear_exclusive_state` (`[R1]`), LSE atomics (`CAS*`/`SWP*`/`LDADD*`/`LDCLR*`/`LDEOR*`/`LDSET*`/`LDSMAX*`/`LDSMIN*`/`LDUMAX*`/`LDUMIN*`) respeitando `[D7]` (retry interno em `write_exclusive_* == Ok(false)` não encerra `step()`, distinto de `B .`; checagem de interrupção entre retries evita livelock em `PAUSE`/`STOP`), `DC ZVA`/`DC CVAC`/`CVAU`/`CIVAC` e `IC IVAU` | `exec_ldst.rs`, `exec_atomic.rs` | ~380 |
| **`1.1.1d`** | **Scalar/Vector FP & NEON** (subconjunto exigido por `nxdiag`/`amberlith`: `FMOV`, `FADD`/`FSUB`/`FMUL`/`FDIV`/`FMADD`/`FMSUB`/`FABS`/`FNEG`/`FSQRT`, `FCMP`/`FCCMP`/`FCSEL`, conversões `SCVTF`/`UCVTF`/`FCVT*`, `DUP`/`INS`/`UMOV`/`SMOV`/`LD1`/`ST1`/`ADD`/`SUB`/`AND`/`ORR`/`EOR`/`CNT`/`TBL`/`EXT`) + `MRS`/`MSR` de `FPCR`/`FPSR` + **vetores dourados de 3ª fonte** (dados commitados fora do build) + tabela explícita `not_compared{motivo}` (`FPCR.FZ` §6.2, piso `compared > 0`) | `exec_fp_simd.rs`, `tests/golden_vectors.rs`, `tests/data/a64_golden_v1.txt` | ~380 |

---

## 3. Desenho Detalhado do Lote `1.1.1a`

### 3.1 Layout de Arquivos e Dependências

```text
crates/viberden-cpu-interp/
├── Cargo.toml               # edition/version/license/lints.workspace = true; dep única: viberden-types
└── src/
    ├── lib.rs               # #![forbid(unsafe_code)]; re-exports: InterpA64, DCZID_EL0_64B
    ├── core.rs              # InterpA64, impl<E: CpuEnv> CpuCore<E>, loop run()/step(), helpers de GPR/PC
    ├── decode.rs            # Top-level op0 decoder + DecodedInst (Branches & System) + sign_extend
    └── exec_branch_sys.rs   # Execução de Branches, Exception Gen e System (incl. avaliador cond_holds)
```

`crates/viberden-cpu-interp/Cargo.toml`:
- `[package]`: herda `version`, `edition`, `rust-version`, `license`, `repository` do workspace (`Cargo.toml:18-23`).
- `[dependencies]`: `viberden-types = { path = "../viberden-types" }` (única dependência).
- `[lints] workspace = true` (herda todos os lints `deny` de `Cargo.toml:25-74`: `unwrap_used`, `expect_used`, `panic`, `indexing_slicing`, `arithmetic_side_effects`, `cast_possible_truncation`, `cast_possible_wrap`, `cast_sign_loss`, `allow_attributes`, etc.).

### 3.2 Struct `InterpA64` e Invariantes

```rust
pub struct InterpA64 {
    ctx: CpuContext,
    interrupts: CpuInterruptController,
    poisoned: Option<InternalFaultKind>,
}
```

Invariantes:
1. **`ctx: CpuContext`** (`crates/viberden-types/src/cpu/context.rs:331-365`): dono exclusivo do estado arquitetural EL0 (`x[0..31]`, `sp`, `pc`, `pstate`, `v[0..32]`, `fpcr`, `fpsr`, `tpidr_el0`, `tpidrro_el0`). Leituras/escritas de GPR sempre via `ctx.gpr(idx)` / `ctx.set_gpr(idx, val)` tratando `idx == 31` como `XZR` (leitura `0`, escrita descartada) — zero indexação direta (`indexing_slicing = "deny"`).
2. **`interrupts: CpuInterruptController`** (`crates/viberden-types/src/cpu/interrupt.rs:64-127`): construído com `CpuInterruptController::new(None)` (interpretador puro não precisa de `InterruptWake`, `interrupt.rs:78`). Leituras via `active()` usam `Ordering::SeqCst`.
3. **`poisoned: Option<InternalFaultKind>` (`[R2]`):** inicia `None`. Em operação normal do interpretador puro, `invalidate_cache_range`, `clear_cache` e `clear_exclusive_state` não falham por FFI; porém, se `poisoned.is_some()`:
   - `run()` e `step()` retornam imediatamente `HaltReason::InternalFault(kind)` com **zero** chamadas a `env` e **zero** mutação de `ctx`.
   - `invalidate_cache_range()`, `clear_cache()` e `clear_exclusive_state()` retornam `Err(CpuControlError::InvalidState)`.
   - `context()` continua retornando `Ok(self.ctx.clone())` para permitir diagnóstico post-mortem.
4. **Reserva exclusiva (`[R1]`):**
   - No `1.1.1a` ainda não existem `LDXR`/`STXR` (evitando campos mortos sob `-D warnings`); `CLREX` e `clear_exclusive_state(env)` invocam `env.clear_exclusive()` imediatamente.
   - `StepComplete`, `TicksExhausted` e `Interrupt` **nunca** chamam `env.clear_exclusive()`.
   - `SVC`, `BRK`, `UndefinedInstruction`, `UnsupportedInstruction` e `MemoryFault` **não** chamam `env.clear_exclusive()` implicitamente dentro de `step()`/`run()`: o kernel/chamador invoca `core.clear_exclusive_state(env)` na fronteira de exceção/`SVC` (`crates/viberden-types/src/cpu/core.rs:202-207`), garantindo paridade exata de callbacks `CpuEnv` com `DynarmicA64`.
   - Em `1.1.1c`, o campo `exclusive: Option<ExclusiveReservation>` entra em `InterpA64` para parear reserva local + física em `LDXR`/`STXR`/`LDXP`/`STXP` e ser limpo junto a `env.clear_exclusive()` em `CLREX` e `clear_exclusive_state`.
5. **`set_context` / `set_tpidrro_el0`:** substituem estado sem consumir interrupções pendentes e sem limpar reserva exclusiva (`core.rs:152`). `invalidate_cache_range` e `clear_cache` são no-ops válidos (`Ok(())`) quando não envenenados (`core.rs:178-179, 190`).

### 3.3 Máquina de Estados de `step()` e `run()` e Prioridade de `HaltReason`

Prioridade estrita (verificada nesta ordem exata):

1. **Envenenado (`[R2]`):** `if let Some(kind) = self.poisoned { return HaltReason::InternalFault(kind); }` (0 chamadas em `env`).
2. **Interrupção pendente:** `if let Some(active) = self.interrupts.active() { return HaltReason::Interrupt(active); }` (0 instruções executadas).
3. **Orçamento esgotado (somente `run()`):** `if env.ticks_remaining() == 0 { return HaltReason::TicksExhausted; }` (0 instruções executadas). `step()` **não** checa `ticks_remaining() == 0` — executa exatamente 1 instrução (`core.rs:124-141, 687-701`).
4. **Alinhamento de PC + fetch (`execute_one`):**
   - `let pc = self.ctx.pc;`
   - Se `(pc.get() & 3) != 0`: retorna `HaltReason::MemoryFault { pc, fault: CpuMemoryFault { addr: pc, size: ByteLen::new(4), access: MemoryAccessKind::Execute, kind: MemoryFaultKind::Alignment } }` com `ctx.pc == pc` e sem `env.add_ticks`.
   - `let opcode = match env.read_code(pc) { Ok(op) => op, Err(fault) => return HaltReason::MemoryFault { pc, fault } };` — preserva `ctx.pc == pc`, sem `env.add_ticks`.
5. **Decodificação (`decode::decode_a64(opcode)`):**
   - `DecodeOutcome::Undefined` → retorna `HaltReason::UndefinedInstruction { pc, opcode }` (`ctx.pc == pc`, sem `add_ticks`).
   - `DecodeOutcome::Unsupported` → retorna `HaltReason::UnsupportedInstruction { pc, opcode }` (`ctx.pc == pc`, sem `add_ticks`).
   - `DecodeOutcome::Decoded(inst)` → executa em `exec_branch_sys::execute(self, env, pc, inst)`.
6. **Resultado da execução (`ExecStep`):**
   - `ExecStep::NextPc(next_pc)` → grava `self.ctx.pc = next_pc`, chama `env.add_ticks(1)`.
     - Em `step()` → retorna `HaltReason::StepComplete` (mesmo que uma interrupção tenha chegado durante a instrução; o bit permanece pendente, `core.rs:132-133`).
     - Em `run()` → repete enquanto `env.ticks_remaining() > 0` (rechecando `self.interrupts.active()` antes da próxima instrução); ao atingir `ticks_remaining() == 0`, retorna `HaltReason::TicksExhausted`.
   - `ExecStep::Svc { imm }` → grava `self.ctx.pc = GuestVAddr::new(pc.get().wrapping_add(4))`, chama `env.add_ticks(1)`, retorna `HaltReason::Svc { imm }` (precede qualquer interrupção concorrente).
   - `ExecStep::Breakpoint { imm }` → preserva `self.ctx.pc == pc`, **não** chama `env.add_ticks`, retorna `HaltReason::Breakpoint { pc, imm }` (precede qualquer interrupção concorrente).
   - *(Em `1.1.1c`: `ExecStep::MemoryFault(fault)` → preserva `self.ctx.pc == pc`, sem commits parciais nem `add_ticks`, retorna `HaltReason::MemoryFault { pc, fault }`.)*

### 3.4 Decodificador Top-Level (`UndefinedInstruction` ≠ `UnsupportedInstruction`)

Baseado no mapa de `op0 = (opcode >> 25) & 0xF` do ARMv8-A A64 e no alvo EL0 do Cortex-A78C (`docs/architecture.md` §6.2 linhas 566-572, sem MTE/SVE/SME):

| `op0` (`bits[28:25]`) | Grupo arquitetural A64 | Classificação em `1.1.1a` |
| --- | --- | --- |
| `0b0000` (`0x0`) | Reserved (`UDF`, SME ausente em A78C) | `Undefined` |
| `0b0001`, `0b0011` (`0x1`, `0x3`) | Unallocated | `Undefined` |
| `0b0010` (`0x2`) | SVE (ausente em A78C) | `Undefined` |
| `0b1000`, `0b1001` (`0x8`, `0x9`) | Data Processing — Immediate | Sub-checa `op0_dp = (opcode >> 23) & 7`: `0b011` → `Undefined`; demais → `Unsupported` (implementado em `1.1.1b`) |
| `0b1010`, `0b1011` (`0xA`, `0xB`) | **Branches, Exception Generating & System** | **Decodificado por completo em `1.1.1a`** (tabela abaixo) |
| `0b0100`, `0b0110`, `0b1100`, `0b1110` | Loads & Stores | `Unsupported` (implementado em `1.1.1c`) |
| `0b0101`, `0b1101` | Data Processing — Register | `Unsupported` (implementado em `1.1.1b`) |
| `0b0111`, `0b1111` | Data Processing — Scalar FP & SIMD | `Unsupported` (implementado em `1.1.1d`) |

#### Tabela exata de **Branches, Exception Generating & System** (`1.1.1a`):

| Instrução | Máscara / Padrão | Campos & Semântica |
| --- | --- | --- |
| `B` | `op & 0xFC00_0000 == 0x1400_0000` | `offset = sign_extend(op & 0x03FF_FFFF, 26).wrapping_shl(2)`; `pc = pc.wrapping_add_signed(offset)` |
| `BL` | `op & 0xFC00_0000 == 0x9400_0000` | `X30 = pc.wrapping_add(4)`; `pc = pc.wrapping_add_signed(offset)` |
| `B.cond` | `op & 0xFF00_0010 == 0x5400_0000` | `cond = (op & 0xF) as u8` (`0xE`/`0xF` sempre tomados); `offset = sign_extend((op >> 5) & 0x7_FFFF, 19).wrapping_shl(2)`. Outros `0x54..`/`0x55..` → `Undefined` |
| `CBZ` / `CBNZ` | `op & 0x7E00_0000 == 0x3400_0000` | `sf = (op >> 31) != 0`, `is_nz = ((op >> 24) & 1) != 0`, `rt = op & 0x1F`; `val = if sf { x[rt] } else { u64::from(x[rt] as u32) }` (usando `x[rt] & 0xFFFF_FFFF` sem truncamento); toma desvio se `(val == 0) != is_nz` |
| `TBZ` / `TBNZ` | `op & 0x7E00_0000 == 0x3600_0000` | `bit = (((op >> 31) & 1) << 5) | ((op >> 19) & 0x1F)`, `is_nz = ((op >> 24) & 1) != 0`, `imm14 = sign_extend((op >> 5) & 0x3FFF, 14).wrapping_shl(2)`; toma desvio se `((x[rt].wrapping_shr(bit)) & 1 != 0) == is_nz` |
| `BR` | `op & 0xFFFF_FC1F == 0xD61F_0000` | `rn = (op >> 5) & 0x1F`; `pc = GuestVAddr::new(read_gpr_or_zr(rn))` |
| `BLR` | `op & 0xFFFF_FC1F == 0xD63F_0000` | **Lê `target = read_gpr_or_zr(rn)` antes de gravar `X30`** (essencial para `BLR X30`); `X30 = pc + 4`; `pc = target` |
| `RET` | `op & 0xFFFF_FC1F == 0xD65F_0000` | `rn = (op >> 5) & 0x1F`; `pc = GuestVAddr::new(read_gpr_or_zr(rn))` |
| PAuth `BR*`/`BLR*`/`RETAA`/`RETAB` | Grupo `0xD6xx_xxxx` com `op2 == 0x1F` e `op4` PAuth válidos | `Unsupported` (Cortex-A78C EL0 válido); `ERET`/`DRPS`/reservados → `Undefined` |
| `SVC #imm16` | `op & 0xFFE0_001F == 0xD400_0001` | `imm = ((op >> 5) & 0xFFFF)`; `pc += 4`; `add_ticks(1)`; `HaltReason::Svc { imm }` |
| `BRK #imm16` | `op & 0xFFE0_001F == 0xD420_0000` | `imm = ((op >> 5) & 0xFFFF)`; mantém `pc`; `HaltReason::Breakpoint { pc, imm }` |
| `HLT #imm16` | `op & 0xFFE0_001F == 0xD440_0000` | `Unsupported`; `HVC`/`SMC`/`DCPS*`/outros `0xD4..` → `Undefined` |
| `NOP` / Hints | `op & 0xFFFF_F01F == 0xD503_201F` | `NOP` (`0xD503_201F`), `YIELD`/`WFE`/`WFI`/`SEV`/`SEVL`/`CSDB` e espaço hint arquitetural → no-op (`pc += 4`) |
| `CLREX` | `op & 0xFFFF_F0FF == 0xD503_305F` | `env.clear_exclusive()`, `pc += 4` |
| `DSB` / `DMB` | `op & 0xFFFF_F0FF == 0xD503_309F` / `0xD503_30BF` | No-op em interpretador sequencial, `pc += 4` |
| `ISB` | `op & 0xFFFF_F0FF == 0xD503_30DF` | `env.instruction_barrier()`, `pc += 4` |
| `SYS` cache ops (`DC ZVA`, `DC CVAC/CVAU/CIVAC`, `IC IVAU`) | `op & 0xFFF8_0000 == 0xD508_0000` (CRn=7, op1=3) | `Unsupported` em `1.1.1a` (implementado em `1.1.1c`); demais `SYS` EL1+ → `Undefined` |
| `MRS` / `MSR` | `op & 0xFFD0_0000 == 0xD510_0000` (`L = (op >> 21) & 1`) | Ver tabela de registradores de sistema abaixo |

#### Tabela de `MRS`/`MSR` (`(op0, op1, CRn, CRm, op2)`):

| Registrador | `(op0, op1, CRn, CRm, op2)` | `MRS` (leitura EL0) | `MSR` (escrita EL0) |
| --- | --- | --- | --- |
| `TPIDR_EL0` | `(3, 3, 13, 0, 2)` | `ctx.tpidr_el0` | `ctx.tpidr_el0 = val` |
| `TPIDRRO_EL0` | `(3, 3, 13, 0, 3)` | `ctx.tpidrro_el0` | `Undefined` (RO em EL0) |
| `CNTPCT_EL0` | `(3, 3, 14, 0, 1)` | `env.cntpct_el0()` | `Undefined` (RO em EL0) |
| `CNTFRQ_EL0` | `(3, 3, 14, 0, 0)` | `u64::from(env.cntfrq_el0())` | `Undefined` (RO em EL0) |
| `DCZID_EL0` | `(3, 3, 0, 0, 7)` | `DCZID_EL0_64B` (`0x4`: `BS=4`, `DZP=0`) | `Undefined` (RO em EL0) |
| `NZCV` | `(3, 3, 4, 2, 0)` | `u64::from(ctx.pstate.nzcv_bits())` | Atualiza `N/Z/C/V` a partir dos bits `[31:28]` de `val`, preservando bits fora de `Pstate::NZCV_MASK` |
| `FPCR`, `FPSR`, `CTR_EL0`, `CNTVCT_EL0` | EL0 válidos de `1.1.1d`/Switch | `Unsupported` em `1.1.1a` | `FPCR`/`FPSR`: `Unsupported`; `CTR_EL0`/`CNTVCT_EL0`: `Undefined` |
| Demais sysregs (EL1+ ou desconhecidos) | qualquer outro | `Undefined` | `Undefined` |

### 3.5 Conformidade com Lints do Workspace (`Cargo.toml:25-74`)

- **Zero `as` com truncamento/wrap/sign-loss:** `sign_extend(raw: u32, bits: u32) -> i64` usa `i64::from(raw)` + `wrapping_shl` / `wrapping_shr`; `imm16` usa `u16::try_from((opcode >> 5) & 0xFFFF)` (com fallback inalcançável sem `unwrap`, via `to_le_bytes` ou `u16::from_le_bytes([b0, b1])` de `((opcode >> 5) & 0xFFFF).to_le_bytes()`); máscara de 32 bits em `CBZ`/`CBNZ` usa `val & 0xFFFF_FFFF`.
- **Zero `indexing_slicing`:** acesso a GPR exclusivamente via `CpuContext::gpr`/`set_gpr` com `u8::try_from` ou `to_le_bytes()[0]`.
- **Zero `arithmetic_side_effects`:** todas as somas/deslocamentos de endereço e imediatos usam `wrapping_add`, `wrapping_add_signed`, `wrapping_shl`, `wrapping_shr`.
- **Zero `allow_attributes`:** nenhum `#[allow(...)]` nem `#[expect(...)]` necessário no `1.1.1a`.

---

## 4. Dono, Threads, Travas e Ciclo de Vida

- **Dono único:** cada instância de `InterpA64` pertence exclusivamente a 1 Guest CPU Thread (`docs/architecture.md` §5.2 linha 381), mutada apenas por `&mut self`.
- **Travas:** zero mutexes em `InterpA64`. O único dado compartilhado entre threads é `CpuInterruptHandle` (`Arc<CachePadded<AtomicU32>>` com `Ordering::SeqCst` herdado de `viberden-types`).
- **Ciclo de vida / Drop:** `InterpA64` não detém recursos do SO, memória mapeada nem `InterruptWake`; seu `drop` é trivial e ocorre em `StoppingProducers` (`docs/architecture.md` §3).
- **Erros:** zero `panic!`/`unwrap()` sobre dados do guest; todo opcode inválido/não implementado/falta de fetch/alinhamento retorna `HaltReason` tipado.

---

## 5. Não Muda

- **Nenhum arquivo fora de `crates/viberden-cpu-interp/`** é alterado na branch `feat/phase1-interp-a64` (`Cargo.toml` raiz, `Cargo.lock`, `xtask/`, `crates/viberden-types/`, `docs/architecture.md`, `docs/status.md` permanecem intocados; o Integrador F adiciona o membro ao workspace na integração).
- **Contratos da Etapa 1.0:** `CpuCore`, `CpuEnv`, `CpuContext`, `HaltReason`, `CpuInterruptController`, `CpuInterruptHandle`, `CpuStateError` e `CpuControlError` em `viberden-types::cpu` não sofrem alteração — **zero lacunas de contrato encontradas**.

---

## 6. Testes Unitários, Mutação (`cargo-mutants`) e Aceitação

### 6.1 Testes Unitários do Lote `1.1.1a` (todos via `cargo test -p viberden-cpu-interp`)
1. **Contrato `CpuCore` e prioridades de `HaltReason`:**
   - `run()` com `ticks_remaining() == 0` retorna `TicksExhausted` sem chamar `read_code` nem `add_ticks`.
   - `run()` consome orçamento exato (`N` NOPs → `N` ticks, `pc += 4 * N`, `TicksExhausted`).
   - `step()` executa 1 instrução mesmo com `ticks_remaining() == 0`, retorna `StepComplete` e chama `add_ticks(1)`.
   - Interrupção pendente (`IRQ`, `PAUSE`, `STOP`, `BREAK_LOOP`) barra `step()` e `run()` antes do fetch (`HaltReason::Interrupt`); `take_interrupt` consome borda (`IRQ`/`BREAK_LOOP`) e falha fechado em `PAUSE`/`STOP`.
   - Interrupção disparada concorrentemente durante uma instrução em `step()` retorna `StepComplete` (ou `Svc`/`Breakpoint`/`MemoryFault`) e mantém o bit pendente para a próxima chamada.
   - `read_code` falhando retorna `MemoryFault { pc, fault }` com `ctx.pc == pc` e `0` ticks; PC desalinhado (`pc & 3 != 0`) retorna `MemoryFault(Alignment, Execute)` sem chamar `read_code`.
   - **`[R1]`:** `StepComplete`, `TicksExhausted` e `Interrupt` preservam `env.clear_exclusive_calls == 0`; `CLREX` e `clear_exclusive_state(env)` chamam `env.clear_exclusive()`.
   - **`[R2]`:** núcleo envenenado retorna `HaltReason::InternalFault` em `run()` e `step()` com zero chamadas a `env`, e `Err(CpuControlError::InvalidState)` em `invalidate_cache_range`/`clear_cache`/`clear_exclusive_state`, preservando `context()`.
   - `set_context` e `set_tpidrro_el0` não consomem interrupções nem limpam exclusividade; `invalidate_cache_range` / `clear_cache` retornam `Ok(())`.
2. **Decodificador `Undefined` vs `Unsupported`:**
   - `0x0000_0000` (`UDF #0`), `0x0200_0000` (unallocated), SVE (`0x0400_0000`), `HVC`/`SMC`, `ERET`, `MSR` em `TPIDRRO_EL0`/`CNTPCT_EL0`/`CNTFRQ_EL0`/`DCZID_EL0`, `B.cond` com bit 4 ou bit 24 = 1 → `UndefinedInstruction { pc, opcode }` com `ctx.pc == pc`.
   - `ADD (imm)`, `LDR`, `FADD`, `HLT`, `DC ZVA`, `MRS FPCR` → `UnsupportedInstruction { pc, opcode }` com `ctx.pc == pc`.
3. **Branches & System:**
   - `B` / `BL` com offset positivo, negativo (sign-extension de 26 bits) e zero (`B .` retira 1 instrução e retorna `StepComplete`).
   - `BR` / `BLR` / `RET` (incluindo `BLR X30` provando leitura de `X30` antes da gravação do link, `BR XZR` saltando para `0`, e alvo desalinhado gerando `Alignment` no passo seguinte).
   - `B.cond` cobrindo todas as 16 condições (`EQ`..`NV`, ambos os sentidos tomado/não-tomado, isolando cada flag `N`/`Z`/`C`/`V`).
   - `CBZ` / `CBNZ` em 32-bit (bits superiores `[63:32]` não-zero ignorados) e 64-bit, incluindo `XZR`/`WZR`.
   - `TBZ` / `TBNZ` testando bit 0, bit 31, bit 32 e bit 63 (cobrir `b5=0/1` e `b40`) com offset positivo e negativo.
   - `SVC #imm16` (avança `pc += 4`, `add_ticks(1)`, retorna `Svc { imm }`), `BRK #imm16` (mantém `pc`, `0` ticks, retorna `Breakpoint { pc, imm }`).
   - `NOP`, `YIELD`, `DSB`, `DMB`, `ISB` (verifica chamada a `env.instruction_barrier()`), `CLREX` (verifica chamada a `env.clear_exclusive()`).
   - `MRS`/`MSR` para `TPIDR_EL0`, `TPIDRRO_EL0`, `CNTPCT_EL0`, `CNTFRQ_EL0`, `DCZID_EL0` (`0x4`), `NZCV` (preservando bits não-NZCV de `Pstate`, e `XZR` como destino/origem).

### 6.2 Alvos `cargo-mutants`
- Rodar `cargo mutants -p viberden-cpu-interp` sobre `core.rs`, `decode.rs` e `exec_branch_sys.rs`.
- Alvos críticos a matar: troca de cada condição `cond_holds` (`0..15`), inversão de `is_nz` em `CBZ`/`CBNZ`/`TBZ`/`TBNZ`, truncamento/extensão de sinal em `sign_extend`, ordem leitura/escrita em `BLR X30`, preservação de bits não-NZCV em `MSR NZCV`, checagem de `poisoned`/`interrupts`/`ticks_remaining` em `run`/`step`, distinção `Undefined` vs `Unsupported`, e preservação de exclusividade em `StepComplete`/`TicksExhausted`.

### 6.3 Aceitação (Rodada 1 completa)
- **`1.1.1a`–`1.1.1c`:** micro-fixtures sintéticos A64 (§14.1 item 7) e paridade diferencial 1:1 com `DynarmicA64` no `viberden-cpu-oracle` (Frente B), incluindo `[D5]` e `[D7]`.
- **`1.1.1d`:** vetores dourados de 3ª fonte verdes com `compared > 0` e tabela `not_compared{motivo}` explícita (`FPCR.FZ`), destravando Degrau 1A (`nxdiag`) e Degrau 1B (`amberlith`) em `docs/architecture.md` §1.2.

---

## 7. Pare se / Escalar

- **Pare e escale** se qualquer instrução ou requisito de `1.1.1a`–`1.1.1d` exigir alterar assinatura de `CpuCore`, `CpuEnv`, `CpuContext` ou `HaltReason` em `viberden-types` (quebraria posse exclusiva da Etapa 1.0).
- **Pare e fatie** se o diff de produção de `1.1.1a` ultrapassar ~400 LOC (nesse caso, separar `MRS`/`MSR` para um micro-lote `1.1.1a2`, mantendo o crate compilável e verde).
- **Pare e escale** se `cargo clippy --all-targets --target x86_64-pc-windows-msvc -- -D warnings -F unsafe_code` ou `cargo-mutants` acusar mutante sobrevivente em lógica de decodificação/flags.
