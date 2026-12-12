# Fase 1 — Rodada 2 (R2-C): `hbloader` ABI, `GuestMachine` Puro e `viberden-cli run`/`inspect`

Desenho técnico da Frente **R2-C** para o Degrau 1A (`nxdiag.nro`), subordinado a [`PRINCIPLES.md`](../../PRINCIPLES.md) e [`docs/architecture.md`](../architecture.md) (§2, §3, §5, §6, §14.1, §15).

---

## 1. Escopo e Fronteiras de Camada

A separação estrita de camadas (`xtask` `layer = "pure"` vs `layer = "app"`) é preservada integralmente:

| Camada | Crate / Módulo | Responsabilidade | Restrição |
| --- | --- | --- | --- |
| **Camada 1 (`pure`)** | `crates/viberden-hos/src/homebrew.rs` | `ConfigEntry` (24 B), layout inicial de processo NRO em `KPageTable`/`PublishedPageTable` e `CpuContext` da main thread. | `#![forbid(unsafe_code)]`, zero deps C/OS/Camada 2 |
| **Camada 1 (`pure`)** | `crates/viberden-hos/src/svc_abi.rs` | Marshaler de registradores A64 (`X0..X7` in/out) para todos os `SvcId`, pré-cópia lock-free de RAM do guest, `GuestWordMemory` (`UserWordMemory`) e registro de SVCs ausentes em `ServiceGapReport`. | `#![forbid(unsafe_code)]`, zero `KernelLock` sobre guest RAM |
| **Camada 1 (`pure`)** | `crates/viberden-hos/src/runner.rs` | Loop puro multi-thread `GuestMachine<C, E, P, I>`, troca de contexto, avanço determinístico de ticks, detecção de deadlock e `RunReport`. | `#![forbid(unsafe_code)]`, sem `dyn CpuCore` no caminho quente |
| **Camada 1 (`pure`)** | `crates/viberden-hos/src/{svc.rs,scheduler.rs,user_mutex.rs}` | Extensões mínimas: `SvcResponse::mapping_batch: Option<MappingChangeBatch>`, `SvcEffect::{SessionConnected, SessionClosed}`, `KernelState::{system_tick, advance_ticks}`, `KernelScheduler::next_wake_tick()`, limpar `wait_index = None` ao bloquear em mutex/condvar, `UserWordMemory::load_u32(&mut self)`. | `#![forbid(unsafe_code)]`, compatível com testes R1 |
| **Camada 3 (`app`)** | `crates/viberden-cli/Cargo.toml` | Feature opcional `dynarmic` (`default = ["dynarmic"]`, `dynarmic = ["dep:viberden-cpu-dynarmic"]`) para manter `xtask` Linux→Windows (`--no-default-features`) sem invocar C++/MSVC. | `#![forbid(unsafe_code)]` no binário |
| **Camada 3 (`app`)** | `crates/viberden-cli/src/args.rs` | Parser fail-closed para `run` e `inspect` (além dos existentes `replay` e `build-info`). | `#![forbid(unsafe_code)]` no binário |
| **Camada 3 (`app`)** | `crates/viberden-cli/src/host_sd_fs.rs` | `HostSdFs` implementando `VirtualSdFs` (R2-B), confinado estritamente em `--sd-dir`. | Sem escape por `..` ou symlink |
| **Camada 3 (`app`)** | `crates/viberden-cli/src/run.rs` | Cola Camada 1 (`viberden-hos`, `viberden-cpu-interp`, `viberden-cpu-oracle`, `viberden-session`, `viberden-hw-spec`, `viberden-policy`) + Camada 2 (`viberden-host-mem`, `viberden-cpu-dynarmic`). | Modos `interp`, `dynarmic`, `verify-base` |
| **Camada 3 (`app`)** | `crates/viberden-cli/src/inspect.rs` | `viberden-cli inspect <file>` para `.nro`/`.nso`/`.npdm` cruzando SAC/strings com `hos_catalog` (R2-D) e serviços implementados (R2-B). | Auto-detecção por magic, fail-closed |

**Por que `runner.rs` fica em `viberden-hos` (e não em `viberden-session`)?**
`viberden-session` (`crates/viberden-session/Cargo.toml`) depende apenas de `build-info`, `hw-spec`, `policy` e `types`, mantendo a máquina de estados de ciclo de vida leve e independente do kernel HOS. `homebrew.rs`, `svc_abi.rs` e `runner.rs` operam diretamente sobre `KernelState`, `KPageTable`, `SvcRequest`/`SvcResponse`, `NroImage` e os contratos IPC de R2-A/R2-B; mantê-los em `viberden-hos` evita dependências circulares e mantém 100% das checagens `pure` do `xtask` (`x86_64-pc-windows-msvc` e `aarch64-linux-android`).

---

## 2. `hbloader` `ConfigEntry` ABI (`crates/viberden-hos/src/homebrew.rs`)

### 2.1 Layout `ConfigEntry` (24 bytes, little-endian)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConfigEntry {
    pub key: u32,
    pub flags: u32,
    pub value: [u64; 2],
}
// impl GuestPod for ConfigEntry { const SIZE: usize = 24; const ALIGN: usize = 8; ... }
```

Constantes tipadas em `ConfigEntryKey` (`#[repr(u32)]`) e `ENTRY_FLAG_IS_MANDATORY: u32 = 1`:

| Discriminante | Nome | `value[0]` / `value[1]` | Grau de evidência |
| --- | --- | --- | --- |
| `0` | `EndOfList` | `0`, `0` | `verificado` (`Vibeden/src/core/loader/nro.cpp:198-203,301,315`) |
| `1` | `MainThreadHandle` | `u64::from(main_thread_guest_handle)`, `0` | `verificado` (`Vibeden/src/core/loader/nro.cpp:302,312`, `k_process.cpp:1001-1007`) |
| `2` | `NextLoadPath` | `next_nro_path_va`, `next_argv_va` | `hipótese` (2ª fonte: `libnx/nx/include/switch/runtime/env.h` / `switchbrew.org/wiki/Homebrew_ABI`) |
| `3` | `OverrideHeap` | `heap_base_va`, `heap_size` | `hipótese` (`libnx/nx/include/switch/runtime/env.h`) |
| `5` | `Argv` | `0`, `argv_str_va` (NUL-terminada) | `verificado` (`Vibeden/src/core/loader/nro.cpp:303,314`) |
| `6` | `SyscallAvailableHint` | `mask_0x00_0x3f`, `mask_0x40_0x7f` | `hipótese` (`libnx/nx/include/switch/runtime/env.h`) |
| `7` | `AppletType` | `0` (`Application`), `0` | `verificado` (`Vibeden/src/core/loader/nro.cpp:304-305,313`) |
| `11` | `LastLoadResult` | `result_code`, `0` *(não emitido por padrão)* | `verificado` (`libnx/nx/include/switch/runtime/env.h`, `env.c`) |
| `14` | `RandomSeed` | `seed_lo`, `seed_hi` (determinístico) | `verificado` (`libnx/nx/include/switch/runtime/env.h`, `env.c`) |
| `15` | `UserIdStorage` | `user_id_va`, `0` *(não emitido salvo configurado)* | `verificado` (`libnx/nx/include/switch/runtime/env.h`, `env.c`) |
| `16` | `HosVersion` | `make_hos_version(major, minor, micro)`, **`0` (fixo)** | `verificado` (`libnx/nx/include/switch/runtime/env.h`, `env.c`; `value[1] = 0` garante bit 31 / `"ATMOSPHR"` desligado) |
| `17` | `SyscallAvailableHint2` | `mask_0x80_0xbf`, `0` | `verificado` (`libnx/nx/include/switch/runtime/env.h`, `env.c`) |

*Nota de evidência:* `0`, `1`, `5`, `7` e `sizeof == 0x18` conferidos em `Vibeden/src/core/loader/nro.cpp` + `k_process.cpp`; `11`, `14`, `15`, `16` (`value[1] = 0`) e `17` conferidos contra `libnx/nx/include/switch/runtime/env.h` e `env.c`; `2`, `3` e `6` mantêm grau `hipótese` até validação contra `nxdiag.nro` real.

### 2.2 Setup Inicial de Memória em `KPageTable` e `PublishedPageTable`

Respeitando estritamente `KPageTable::can_contain` (`verificado` em `crates/viberden-hos/src/page_table.rs:640-656`):

1. **`code_region`** (base `HOS_ASLR_START_39 = 0x0800_0000`, tamanho `align_up(nro_total + 0x1000 + config_pages, GUEST_PAGE_SIZE)`):
   - **Segmentos NRO** via `load_nro_into_page_table`: `.text` (`MemoryState::Code`, `READ_EXECUTE`), `.ro` (`MemoryState::Code`, `READ`), `.data + .bss` (`MemoryState::CodeData`, `READ_WRITE`, `.bss` zerado pelo protocolo 3 passos `PendingZero`).
   - **Trampolim de saída** (1 página = `4 KiB`, `MemoryState::Code`, `READ_EXECUTE`) imediatamente após o NRO: grava `[0xD400_00E1, 0xD420_0000]` (`svc #0x07` = `svcExitProcess`, seguido de `brk #0x0` como guarda fail-closed). Elimina a varredura frágil do `.text` de `Vibeden/src/core/loader/nro.cpp:219-230` e funciona para qualquer micro-NRO.
   - **Tabela `ConfigEntry` + `argv`** (`MemoryState::CodeData`, `READ_WRITE`, alinhada a `4 KiB`) imediatamente após o trampolim: tabela `ConfigEntry` (incluindo `MainThreadHandle`, `AppletType`, `Argv`, `SyscallAvailableHint` com bits dos SVCs implementados em `viberden-hos`, `RandomSeed` determinístico, `HosVersion`, `EndOfList`) seguida da string `argv` NUL-terminada (`"homebrew <args>\0"` ou `"homebrew\0"`).
2. **`stack_region`**: pilha principal (`MemoryState::Stack`, `READ_WRITE`, padrão `1 MiB = 0x10_0000`, `stack_top = stack_base + stack_size` alinhado a 16 B) alocada via protocolo 3 passos `PendingZero` (`KernelZeroKind::FreshAllocationZero`).
3. **`kernel_map_region`**: página TLS (`MemoryState::ThreadLocal`, `READ_WRITE`, `4 KiB` por bloco de até 8 slots de `0x200` B) via `PendingZero` (`KernelZeroKind::FreshAllocationZero`):
   - `tls + 0x000..0x100`: buffer IPC de 256 B (zerado);
   - `tls + 0x110`: `u32` com `main_thread_guest_handle` (`verificado` `Vibeden/src/core/hle/kernel/k_process.cpp:1014`);
   - `tls + 0x1F8`: ponteiro `u64` para `ThreadVars` (inicia `0`, preenchido por `libnx` no boot; `hipótese` de `libnx/nx/include/switch/runtime/threadvars.h`).

### 2.3 `CpuContext` Inicial da Main Thread

Verificado em `Vibeden/src/core/hle/kernel/k_process.cpp:991-1007`:
- `pc = nro_result.plan.segments[0].va` (`entry_va`, início de `.text`; `nro_result.plan.base_va` quando `text.file_offset == 0`);
- `sp = stack_top.get()` (alinhado a 16 B);
- `x[0] = config_entries_va.get()`;
- `x[1] = u64::MAX` (`-1`, exigido pelo `switch_crt0.s` do `libnx` para seguir o boot normal em vez do tratador de exceção);
- `x[30] = exit_trampoline_va.get()` (`LR`, para retorno limpo de `main` → `svcExitProcess`);
- `tpidrro_el0 = tls_va.get()`.

O `MainThreadHandle` na tabela `ConfigEntry` recebe o `GuestHandle` real inserido na `KHandleTable` (nunca o pseudo-handle `0xFFFF_8000`, pois o `libnx` fecha ou passa esse handle em SVCs de thread — `verificado` `Vibeden/k_process.cpp:1001-1007`).

---

## 3. Marshaler A64 SVC (`crates/viberden-hos/src/svc_abi.rs`)

### 3.1 Convenção de Registradores A64 (`X0..X7`)

Todas as entradas e saídas abaixo foram **verificadas** contra `Vibeden/src/core/hle/kernel/svc.cpp:1259-1554` (`SvcWrap_*64`), com 2ª fonte independente em `libnx/nx/source/kernel/svc.s` (`hipótese` até conferência em checkout local). `W*` indica leitura/escrita dos 32 bits inferiores (zero-extended para `u64` na escrita).

| Imm | `SvcId` | Entrada (`X0..X5`) | Saída (`X0..X2`) | Acesso a Guest RAM fora de `KernelLock` / Observações |
| --- | --- | --- | --- | --- |
| `0x01` | `SetHeapSize` | `X1=size` | `W0=res, X1=heap_base` | Crescimento: `SvcEffect::HeapGrowthRequired` → `begin_heap_growth` → zero físico → `commit_heap_growth` + `MappingPublisher`. Encolhimento: retorna `SvcResponse::mapping_batch = Some(batch)` → `MappingPublisher` + `invalidate_cache_range`. |
| `0x02` | `SetMemoryPermission` | `X0=addr, X1=size, W2=perm` | `W0=res` | Retorna `mapping_batch = Some(batch)` → `MappingPublisher` + `invalidate_cache_range` na faixa. |
| `0x03` | `SetMemoryAttribute` | `X0=addr, X1=size, W2=mask, W3=val` | `W0=res` | Retorna `mapping_batch = Some(batch)` → `MappingPublisher`. |
| `0x04` | `MapMemory` | `X0=dst, X1=src, X2=size` | `W0=res` | Alias em `stack_region` (0 bytes zerados `[B9]`); retorna `mapping_batch = Some(batch)` → `MappingPublisher`. |
| `0x05` | `UnmapMemory` | `X0=dst, X1=src, X2=size` | `W0=res` | Retorna `mapping_batch = Some(batch)` → `MappingPublisher` + `invalidate_cache_range(dst, size)`. |
| `0x06` | `QueryMemory` | `X0=out_info_ptr, X2=addr` | `W0=res, W1=page_info` | `X1` não é entrada (`svc.cpp:1300-1307`). Grava `MemoryInfo` (40 B, `GuestPod`) em `X0` fora do lock; erro de escrita → `W0=KERNEL_INVALID_POINTER`. |
| `0x07` | `ExitProcess` | — | (encerra) | `SvcEffect::ProcessExited` → encerra `GuestMachine` com `StopReason::ProcessExited`. |
| `0x08` | `CreateThread` | `X1=entry, X2=arg, X3=stack_top, W4=prio, W5=core` | `W0=res, W1=handle` | Aloca slot TLS (`0x200` B em `kernel_map_region`, mapeando nova página 4 KiB via `MappingPublisher` + `FreshAllocationZero` quando necessário), valida `prio` (`0..=63`), cria `ThreadExecState` inicial (`pc=entry`, `sp=stack_top`, `x[0]=arg`, `x[30]=0`, `tpidrro_el0=tls_va`). |
| `0x09` | `StartThread` | `W0=handle` | `W0=res` | Torna thread `Runnable`; dispara re-escalonamento. |
| `0x0A` | `ExitThread` | — | (troca thread) | Marca thread `Terminated`, limpa `active_thread = None`, acorda waiters, força troca de contexto. |
| `0x0B` | `SleepThread` | `X0=timeout_ns (i64)` | *(void)* | Não sobrescreve `X0` (`svc.cpp:1335-1338`). `<= 0` cede quantum; `> 0` bloqueia até `wake_tick` e limpa `active_thread = None`. |
| `0x0C` | `GetThreadPriority` | `W1=handle` | `W0=res, W1=prio` | — |
| `0x0D` | `SetThreadPriority` | `W0=handle, W1=prio` | `W0=res` | Rejeita `prio` fora de `0..=63` com `KERNEL_INVALID_PRIORITY`. |
| `0x0E` | `GetThreadCoreMask` | `W2=handle` | `W0=res, W1=ideal_core, X2=affinity` | — |
| `0x0F` | `SetThreadCoreMask` | `W0=handle, W1=ideal_core(i32), X2=affinity` | `W0=res` | — |
| `0x10` | `GetCurrentProcessorNumber` | — | `W0=core_id` | Sem `ResultCode` (`svc.cpp:1373-1376`). |
| `0x11` | `SignalEvent` | `W0=handle` | `W0=res` | Pode acordar threads em `WaitingSync`. |
| `0x12` | `ClearEvent` | `W0=handle` | `W0=res` | — |
| `0x13` | `MapSharedMemory` | `W0=handle, X1=addr, X2=size, W3=perm` | `W0=res` | Retorna `mapping_batch = Some(batch)` → `MappingPublisher`. |
| `0x14` | `UnmapSharedMemory` | `W0=handle, X1=addr, X2=size` | `W0=res` | Retorna `mapping_batch = Some(batch)` → `MappingPublisher` + `invalidate_cache_range(addr, size)`. |
| `0x15` | `CreateTransferMemory` | `X1=addr, X2=size, W3=perm` | `W0=res, W1=handle` | — |
| `0x16` | `CloseHandle` | `W0=handle` | `W0=res` | Se `SvcEffect::SessionClosed { session }`, invoca `ipc.reclaim_session(kernel, session)` (costura R2-A). |
| `0x17` | `ResetSignal` | `W0=handle` | `W0=res` | — |
| `0x18` | `WaitSynchronization` | `X1=handles_ptr, W2=count(i32), X3=timeout(i64)` | `W0=res, W1=index` | Valida `0 <= count <= MAX_WAIT_HANDLES` (`0x40`); lê `[u32; count]` fora do lock via `hle_memory()` (falha → `KERNEL_INVALID_POINTER`). Bloqueio detectado via `KThread::state == WaitingSync` → marca `pending_writeback = PendingSvcWriteback::WaitSync` e limpa `active_thread = None`; `W0`/`W1` são gravados ao retomar. |
| `0x19` | `CancelSynchronization` | `W0=handle` | `W0=res` | Acorda alvo com `KERNEL_CANCELLED`. |
| `0x1A` | `ArbitrateLock` | `W0=holding, X1=mutex_addr, W2=req_handle` | `W0=res` | Usa `GuestWordMemory` sobre `hle_memory()`; se `KThread::state == WaitingMutex`, marca `pending_writeback = PendingSvcWriteback::ResultOnly` (preservando `X1`!) e limpa `active_thread = None`. |
| `0x1B` | `ArbitrateUnlock` | `X0=mutex_addr` | `W0=res` | Usa `GuestWordMemory` sobre `hle_memory()`; pode acordar próximo waiter. |
| `0x1C` | `WaitProcessWideKeyAtomic` | `X0=mutex_addr, X1=cv_addr, W2=tag, X3=timeout(i64)` | `W0=res` | Usa `GuestWordMemory` sobre `hle_memory()`; se `KThread::state == WaitingCondVar`, marca `pending_writeback = PendingSvcWriteback::ResultOnly` (preservando `X1`!) e limpa `active_thread = None`. |
| `0x1D` | `SignalProcessWideKey` | `X0=cv_addr, W1=count(i32)` | *(void)* | Usa `GuestWordMemory`; não sobrescreve `X0` (`svc.cpp:1468-1472`). |
| `0x1E` | `GetSystemTick` | — | `X0=tick` | Sem `ResultCode` (`svc.cpp:1474-1477`). |
| `0x1F` | `ConnectToNamedPort` | `X1=name_ptr` | `W0=res, W1=handle` | Lê string NUL-terminada (teto `12 B`) fora do lock; erro → `KERNEL_INVALID_POINTER`; sem NUL → `KERNEL_OUT_OF_RANGE`. Em `SvcEffect::SessionConnected { session, port_name }`, chama `ipc.attach_port_session(session, &port_name)`. |
| `0x21` | `SendSyncRequest` | `W0=session_handle` | `W0=res` | Delega para `ipc.execute_sync_request(kernel, caller, tls_va, session, mem)` (ponte lock-free de 3 passos de **R2-A** com rollback atômico de handles e objetos de domínio). |
| `0x24` | `GetProcessId` | `W1=handle` | `W0=res, X1=pid` | — |
| `0x25` | `GetThreadId` | `W1=handle` | `W0=res, X1=tid` | — |
| `0x26` | `Break` | `W0=reason, X1=addr, X2=size` | *(void/halt)* | `SvcEffect::BreakTriggered`; chama `ipc.gaps_mut().mark_last_causal()` e para com `StopReason::GuestBreak`. |
| `0x27` | `OutputDebugString` | `X0=ptr, X1=len` | `W0=res` | Lê `min(len, MAX_DEBUG_STRING_BYTES)` fora do lock (se `len > 0` e leitura falhar → `KERNEL_INVALID_POINTER`). |
| `0x29` | `GetInfo` | `W1=type, W2=handle, X3=sub_id` | `W0=res, X1=val` | — |

### 3.2 `SvcResponse::mapping_batch`, `GuestWordMemory` e SVCs Não Implementados

- **Publicação de mapeamentos (`[B1]`):** `SvcResponse` (`crates/viberden-hos/src/svc.rs`) ganha `pub mapping_batch: Option<MappingChangeBatch>` preenchido nos 7 SVCs de memória (`SetMemoryPermission`, `SetMemoryAttribute`, `MapMemory`, `UnmapMemory`, `MapSharedMemory`, `UnmapSharedMemory` e `SetHeapSize` shrink). Todo `Some(batch)` é publicado fora de `KernelLock` via `MappingPublisher::publish_batch(&batch)` (além de `core.invalidate_cache_range` em unmap/shrink/reprotect executável), garantindo que o `RwLock<PublishedPageTable>` de `HostMemory` nunca fique defasado.
- **`GuestWordMemory<'a, M: GuestMemoryAccess>` (`[B3]`):** atualiza `UserWordMemory::load_u32(&mut self, addr: GuestVAddr) -> Result<u32, ResultCode>` em `crates/viberden-hos/src/user_mutex.rs:32` para permitir chamar `self.mem.read_bytes` diretamente sem `RefCell`. Implementa `UserWordMemory` lendo/escrevendo `u32` little-endian com `WriterId::HleService(0)` (mapeando `GuestAccessError` → `KERNEL_INVALID_POINTER` / `KERNEL_INVALID_ADDRESS`). No runner cooperativo 1-core/lockstep da Camada 1, load+compare+write é indivisível; no multi-core concorrente futuro, Camada 2 injeta CAS físico direto via `HostMemory`.
- **SVCs desconhecidos ou não implementados (`imm > 0xFF` ou `SvcId::from_imm(imm) == None`):** nunca disparam `panic!`. Registram `ServiceGapKind::UnknownSvc` via `ipc.gaps_mut().record_unimplemented_svc(imm)`, contabilizam em `svc_counts` (quando `imm <= 0xFF`) e retornam `ResultCode::KERNEL_NOT_IMPLEMENTED` em `W0` (alinhado com `crates/viberden-hos/src/svc.rs:914`), ou encerram com `StopReason::UnimplementedSvc { imm }` se `RunnerConfig::halt_on_unimplemented_svc` estiver ativo.

---

## 4. Loop Puro Multi-Thread `GuestMachine` (`crates/viberden-hos/src/runner.rs`)

### 4.1 Traits de Fronteira (Zero `dyn` no Caminho Quente)

```rust
pub trait MappingPublisher {
    fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), RunnerError>;
    fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr>;
    fn zero_physical(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: KernelZeroKind,
    ) -> Result<ZeroedPhysicalReceipt, RunnerError>;
    /// Escrita física privilegiada (ignora permissão `Perm_R` do guest e funciona pré-mapa no boot,
    /// ex.: página `0x1000` B de `time` shared memory sob `WriterId::HleService(0)`).
    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), RunnerError>;
}

pub trait GuestRunnerEnv: CpuEnv {
    /// Guard dedicado `WriterId::HleService(0)` (distinto do guard `WriterId::CpuCore(core_id)`
    /// do `CpuEnv`) para TODAS as leituras/escritas de kernel/SVC/IPC TLS/buffers B/C/mutex/time-shmem.
    fn hle_memory(&mut self) -> &mut dyn GuestMemoryAccess;
    fn set_ticks_remaining(&mut self, ticks: u64);
    fn set_cntpct_el0(&mut self, cntpct: u64);
    fn drain_icache_invalidation(&mut self) -> IcacheDrain;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingSvcWriteback {
    None,
    /// `WaitSynchronization`: grava `W0 = wait_result` e `W1 = wait_index`.
    WaitSync,
    /// `ArbitrateLock` / `WaitProcessWideKeyAtomic`: grava SOMENTE `W0 = wait_result`, deixando `X1` intacto.
    ResultOnly,
}
pub trait IpcBridge {
    fn execute_sync_request(
        &mut self,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        tls_va: GuestVAddr,
        session: KernelObjectHandle,
        mem: &mut dyn GuestMemoryAccess,
    ) -> ResultCode;
    fn attach_port_session(&mut self, session: KernelObjectHandle, port_name: &str);
    fn reclaim_session(&mut self, kernel: &mut KernelState, session: KernelObjectHandle);
    fn gaps(&self) -> &ServiceGapReport;
    fn gaps_mut(&mut self) -> &mut ServiceGapReport;
}
```

`GuestMachine<C, E, P, I>` (`C: CpuCore<E>`, `E: GuestRunnerEnv`, `P: MappingPublisher`, `I: IpcBridge` de R2-A) mantém:
- `kernel: KernelState` (com `KernelState::{system_tick, advance_ticks}` e `KernelScheduler::next_wake_tick(&self, objects: &KernelObjectStore) -> Option<u64>`);
- `ipc: I` (**dono único** de `ServiceGapReport` — `GuestMachine` não duplica `gaps`);
- `threads: BTreeMap<KernelObjectHandle, ThreadExecState>` (`ctx: CpuContext`, `tls_va: GuestVAddr`, `pending_writeback: PendingSvcWriteback`, `remaining_quantum: u64`);
- `active_thread: Option<KernelObjectHandle>`, `next_core_cursor: u8` (rodízio determinístico `0..core_count`, preservando a invariante de `docs/architecture.md §5.1`: ≤ 1 thread por núcleo virtual);
- `time_shmem_paddr: Option<GuestPAddr>` (como o `libnx` mapeia a `KSharedMemory` `0x1000` B de `time:*` como `READ`-only no guest, o runner inicializa a página **uma única vez no boot da sessão** via `publisher.write_physical(paddr, &img, WriterId::HleService(0))` com `SessionClock::encode_shared_memory()`, sem refresh periódico por segundo — funcionando pré-mapa, sob `Perm_R`, e espelhando limpo em `HostMemory_A` + `HostMemory_B` no boot de `verify-base`);
- `config: RunnerConfig { quantum_ticks: u64, ticks_per_step: u64 /* padrão 1: 1 inst = 1 tick */, halt_on_unimplemented_svc: bool, single_step: bool }`.

### 4.2 Ciclo de Execução (`run_until_stop(&mut self, max_steps: u64) -> RunReport`)

1. **Pré-checagem de `max_steps` e seleção de thread ativa (`#50 [B]`):**
   - Antes de executar a próxima instrução, se `total_steps >= max_steps` → retorna `StopReason::StepLimitReached`.
   - Consulta `kernel.scheduler().running_thread(core)` em rodízio a partir de `next_core_cursor`.
   - Se nenhuma thread estiver `Running`/`Runnable`:
     - Se `kernel.scheduler().next_wake_tick(kernel.objects())` retornar `Some(deadline)` → salta `system_tick` diretamente para `deadline` (`kernel.set_system_tick`), acorda sleepers/waiters expirados e continua (evita spin infinito em `svcSleepThread`).
     - Caso contrário, se todas as threads terminaram → `StopReason::AllThreadsExited`; se restam threads bloqueadas sem timer → `StopReason::Deadlock { blocked_threads }` + `ipc.gaps_mut().mark_last_causal()`.
2. **Troca de contexto e writeback tipado incondicional (`[B2]`, `#47 [B3]`, `#51 [D63]`):**
   - Se `active_thread != Some(next)`: salva `core.context()?` na thread anterior (se ainda viva) e chama `core.clear_exclusive_state(&mut env)?` (`docs/architecture.md §6.1`, regra 2).
   - **Incondicionalmente** antes de retomar `next` (mesmo quando `active_thread == Some(next)` ou `None` após acordar por timer):
     - `PendingSvcWriteback::WaitSync` → grava `W0 = KThread::wait_result` e `W1 = KThread::wait_index.unwrap_or(u32::MAX)` (`-1` / `0xFFFF_FFFF` em timeout/cancelamento, `verificado` `Vibeden/src/core/hle/kernel/k_synchronization_object.cpp:134,143`), limpa `pending_writeback = None` e recarrega `core.set_context(&next.ctx)?` + `core.set_tpidrro_el0(next.tls_va.get())?`;
     - `PendingSvcWriteback::ResultOnly` → grava **apenas** `W0 = KThread::wait_result` (deixando `X1` intacto!), limpa `pending_writeback = None` e recarrega `core.set_context(&next.ctx)?` + `core.set_tpidrro_el0(next.tls_va.get())?`.
     - Em `crates/viberden-hos/src/scheduler.rs`, `block_on_mutex` e `block_on_condvar` também limpam `thread.wait_index = None` como defesa em profundidade.
   - Se `active_thread != Some(next)` sem writeback pendente, carrega `core.set_context(&next.ctx)?` + `core.set_tpidrro_el0(next.tls_va.get())?` e atualiza `active_thread = Some(next)`.
3. **Execução de quantum e contabilização real de ticks (`#47 [B2]`, `#50 [B]`):**
   - Se `next.remaining_quantum == 0`, recarrega `next.remaining_quantum = config.quantum_ticks`.
   - Define `initial_budget = if single_step { 1 } else { next.remaining_quantum.min(max_steps.saturating_sub(total_steps)) }`; configura `env.set_ticks_remaining(initial_budget)` e `env.set_cntpct_el0(kernel.system_tick())`; chama `core.step(&mut env)` (se `single_step`) ou `core.run(&mut env)`.
   - Calcula os ticks **efetivamente consumidos**: `let executed = initial_budget.saturating_sub(env.ticks_remaining());` (**sem `.max(1)`**, preservando `0` em `BRK`, `MemoryFault`, `UndefinedInstruction` e `UnsupportedInstruction`, onde `InterpA64` debita `0` — `core.rs:224,249`!).
   - Acumula `total_steps = total_steps.saturating_add(executed)`, avança `kernel.advance_ticks(executed.saturating_mul(config.ticks_per_step))` e debita `next.remaining_quantum = next.remaining_quantum.saturating_sub(executed)`.
4. **Dreno de `icache_ops` / write logs:** consome `env.drain_icache_invalidation()` → `core.invalidate_cache_range` ou `core.clear_cache()`.
5. **Despacho obrigatório do `HaltReason` já produzido, rotação e pós-checagem de `max_steps` (`#50 [B]`):**
   - **Sempre** despacha o `HaltReason` retornado no passo 3 antes de checar `max_steps` (assim `Svc(ExitProcess)` completa com `StopReason::ProcessExited` e `total_steps == 1`, e `BRK`/`MemoryFault` retorna `Breakpoint`/`MemoryFault` com PC original e `total_steps == 0` — zero tick fantasma):
     - `Svc { imm }` → `core.clear_exclusive_state(&mut env)?` (`§6.1` regra 3), salva contexto, executa `svc_abi::handle_svc(...)` usando `env.hle_memory()` (publicando `mapping_batch` via `MappingPublisher` + `invalidate_cache_range`, ou roteando `SessionConnected`/`SessionClosed`/`SendSyncRequest` via `IpcBridge`). Se após o SVC a thread saiu de `ThreadState::Running`: limpa `active_thread = None` e atribui `pending_writeback` (`WaitSync` para `WaitingSync`, `ResultOnly` para `WaitingMutex | WaitingCondVar`, `None` para `Sleeping | Terminated`); caso contrário, recarrega `ctx` no `core`.
     - `TicksExhausted` / `StepComplete` → continua execução.
     - `Breakpoint { pc, imm }` / `MemoryFault { pc, fault }` / `UndefinedInstruction { pc, opcode }` / `UnsupportedInstruction { pc, opcode }` / `InternalFault(kind)` → chama `ipc.gaps_mut().mark_last_causal()` (colocando o último gap antes da falha no topo do relatório, `docs/architecture.md §14.1` item 3) e encerra com o `StopReason` correspondente.
     - `Interrupt(active)` → se contém `STOP`, encerra `StopReason::Interrupted`; se `IRQ`/`BREAK_LOOP`, consome via `core.take_interrupt(...)` e re-escalona.
   - Se `next.remaining_quantum == 0`, rotaciona `next_core_cursor` (mesmo através de `HaltReason::Svc`, impedindo starvation em loops apertados de `svcGetSystemTick`).
   - **Pós-checagem somente após o despacho (se ainda executando):** `if total_steps >= max_steps { return StopReason::StepLimitReached; }`.
6. **Saída (`RunReport`):** `stop_reason`, `total_steps`, `total_ticks`, `svc_histogram: BTreeMap<u8, u64>` (somente entradas `> 0`), `debug_strings`, `break_events`, `service_gaps: ServiceGapReport` (clonado de `ipc.gaps()`).

---

## 5. Camada 3: `viberden-cli run` e `viberden-cli inspect`

### 5.1 Novos Subcomandos em `crates/viberden-cli/src/args.rs`

- `viberden-cli run <file.nro> [--cpu interp|dynarmic|verify-base] [--sd-dir <dir>] [--argv <str>] [--max-steps <N>] [--platform switch1|switch2] [--json]`
  - Padrões: `--cpu interp`, `--platform switch1`, `--max-steps 50_000_000`, sem `--sd-dir` (usa `MemorySdFs` vazio em memória).
  - Rejeita flags duplicadas, `--max-steps 0`, caminhos vazios/com `\0`, ou valores desconhecidos de `--cpu`/`--platform` (fail-closed, mesmo padrão de `args.rs`).
- `viberden-cli inspect <file> [--json]`
  - Aceita `.nro`, `.nso` ou `.npdm`, detectando o formato pelos 4 bytes de magic (`NRO0`, `NSO0`, `META`) e nunca apenas pela extensão do arquivo.

### 5.2 `HostSdFs` Confinado (`crates/viberden-cli/src/host_sd_fs.rs`)

Implementa `VirtualSdFs` (costura R2-B) estritamente dentro de `--sd-dir`:
1. Na construção, exige diretório existente e armazena `canonical_root = fs::canonicalize(sd_dir)?` (no Windows, ambos `canonical_root` e o caminho alvo passam por `fs::canonicalize` para manter o prefixo `\\?\` consistente em `starts_with`).
2. Todo caminho vindo do guest passa primeiro pelo **normalizador puro de R2-B** (rejeita `..`, NUL, `\\`, prefixos de drive, comprimento excedente).
3. Antes de qualquer operação `std::fs`, resolve o caminho no host e verifica confinamento:
   - Alvo existente: `fs::canonicalize(&candidate)?.starts_with(&canonical_root)`;
   - Alvo novo (criação/gravação): sobe até o ancestral existente mais próximo, verifica `fs::canonicalize(&ancestor)?.starts_with(&canonical_root)` e verifica via `symlink_metadata` que nenhum componente existente é symlink que escape de `canonical_root`.
4. Qualquer tentativa de escape retorna `Err(ResultCode::FS_PERMISSION_DENIED)` (`ErrorModule::Fs`, `desc = 6400`, `ResultCode` HOS direto sem enum paralelo), nunca acessando arquivos fora de `--sd-dir`.
5. *Ressalvas explícitas:* (a) a verificação por `canonicalize` protege contra path traversal do guest, mas mantém uma janela teórica de TOCTOU contra symlinks modificados concorrentemente por terceiros no host (aceitável para CLI local de desenvolvimento, não é sandbox de host adversário); (b) I/O de SD em `HostSdFs` é síncrono cooperativo e assume arquivos regulares locais dentro de `--sd-dir` (não suporta FIFOs/dispositivos bloqueantes).

### 5.3 Execução, Feature `dynarmic` e `verify-base` (`crates/viberden-cli/src/run.rs`)

- **Feature opcional `dynarmic` (`[B4]`):** `crates/viberden-cli/Cargo.toml` declara `default = ["dynarmic"]` e `dynarmic = ["dep:viberden-cpu-dynarmic"]`. No cross-check Linux→Windows do `xtask`, `viberden-cli` é checado com `--no-default-features` para nunca acionar `viberden-cpu-dynarmic/build.rs` (C++/MSVC) no Linux, mantendo o build nativo com `dynarmic` ativo por padrão. Em builds sem a feature `dynarmic`, `--cpu dynarmic` e `--cpu verify-base` falham fechado com mensagem clara.
- **Cabeçalho obrigatório (`docs/architecture.md §10.2`):** imprime `format_build_info_line()`, `platform`, `cpu_backend`, políticas efetivas resolvidas via `viberden-policy` (zero `std::env::var` fora de `viberden-policy`) e `sd_dir`.
- **Cola Camada 1 + Camada 2 (`#47 [B4]`, `#48 [B2]`):**
  - Cria `SessionLifecycle`, `HostMemory` (com `PublishedPageTable` compartilhada atrás de `RwLock` folha) e registra dois guards distintos: `HostCpuMemoryAdapter` sob `WriterId::CpuCore(core_id)` para a CPU e um guard dedicado `HostMemoryAccessGuard` sob `WriterId::HleService(0)` exposto por `GuestRunnerEnv::hle_memory()` para **todas** as escritas/leituras de kernel/SVC/IPC/mutex/time-shmem (desregistrado limpo no shutdown da sessão).
  - Aloca e zera dois backings físicos de `KSharedMemory` entregues ao `ServiceSet` (R2-B): `0x40000` B para `hid` (`hid_shared_memory_paddr`) e `0x1000` B para `time` (`time_shared_memory_paddr`), inicializando o de `time` **uma única vez no boot da sessão** via `SessionClock::encode_shared_memory()` + `MappingPublisher::write_physical` (`WriterId::HleService(0)` — espelhado no boot em `HostMemory_A` e `HostMemory_B` no `verify-base`, sem refresh por segundo).
  - Instancia `GuestMachine` com `ServiceSet` (`sm:`, `fsp-srv` com `HostSdFs`/`MemorySdFs`, `time:*`, `hid`, etc.).
- **Modo `dynarmic`:** carrega `dynarmic-base` (`LoadedDynarmicImage`) em modo `CoreExecutionMode::Exact` com `check_halt_on_memory_access = 1`, `enable_cycle_counting = 1`, sem `ALLOW_UNSAFE_OPTIMIZATIONS` (`docs/tasks/fase1.md §2`).
- **Modo `verify-base` com kernel único (`#48 [B3]`, `#47 [B5]`, `docs/architecture.md §6.2`):**
  - Roda em ordem total (1 núcleo virtual, `single_step = true`) com **UM único `KernelState` + `IpcRouter` + `ServiceSet` (`HostSdFs`/`MemorySdFs`) autoritativo** dirigindo **DUAS CPUs em lock-step** (`InterpA64` sobre `HostMemory_A` e `DynarmicA64` sobre `HostMemory_B`).
  - Entre SVCs, ambas as CPUs executam o mesmo passo; compara `CpuContext` (`ComparePolicy::x64_verify()`, incluindo `FPCR & FPCR_X64_MASK`, `FPSR & FPSR_X64_MASK`, `Pstate::nzcv_bits()`), `HaltReason`, **e os bytes reais da RAM** sobre a **união das faixas drenadas dos `CpuWriteLog`s** de `HostMemory_A` e `HostMemory_B` (como `write_log.rs:19-28` registra apenas faixas+épocas, a comparação de bytes reais detecta divergências de valor gravado no mesmo endereço!).
  - Em `HaltReason::Svc { imm }`, executa o SVC/IPC **uma única vez** no `KernelState`/`ServiceSet` autoritativo (lendo entradas de `HostMemory_A`, já validada byte-idêntica a `HostMemory_B` — sem duplicar I/O em `--sd-dir`!), e espelha **toda** mutação resultante de mapeamento (`MappingChangeBatch`), zeroing, escritas em RAM (TLS/buffers B/C/mutex/`QueryMemory`/`time` shmem) e registradores identicamente em `HostMemory_A` + `CpuContext_A` **e** `HostMemory_B` + `CpuContext_B`.
  - Na primeira divergência, para imediatamente e emite `DivergenceReport` completo (PC, opcode, registrador ou endereço/bytes RAM divergentes, passo e `compared`/`not_compared`).

### 5.4 Inspeção Estática (`crates/viberden-cli/src/inspect.rs`)

Atende `docs/architecture.md §14.1` item 2:
- **`META` (`.npdm`):** parseia `NpdmMetadata`, exibe `title_id`, `title_name`, `address_space_kind`, `AcidLayout` (`Switch1` vs `Switch2Extended`), prioridade/stack/core da main thread e tabela de `SacEntry` cruzada com `viberden_hw_spec::hos_catalog` (R2-D) + `viberden_hos::services::{ServiceSupportStatus, service_status}` (R2-B), classificando cada serviço em `Implemented | StubOk | Missing | Unknown`.
- **`NRO0` (`.nro`):** parseia `NroImage` (+ `Mod0Header`), exibe segmentos (`.text`, `.ro`, `.data`, `.bss`), `build_id` e faz varredura determinística de strings ASCII em `.rodata` casando contra nomes exatos de `hos_catalog` (marcada no relatório como heurística estática, já que NROs não possuem NPDM).
- **`NSO0` (`.nso`):** parseia `NsoImage`, descomprime `.rodata` via `decompress_lz4_block` (Rust puro) se comprimido, exibe segmentos/hashes e aplica a mesma varredura contra `hos_catalog` + `service_status`.

---

## 6. Costuras entre Frentes, Guardas e Plano de Testes/Mutação

### 6.1 Costuras Explícitas com R2-A, R2-B e R2-D

| Frente | Símbolo / Contrato esperado | Como R2-C consome |
| --- | --- | --- |
| **R2-A** | `IpcBridge` (`execute_sync_request` 3 passos + rollback atômico, `attach_port_session`, `reclaim_session`, `gaps`/`gaps_mut`), `ServiceGapReport` (`record_unimplemented_svc` / `ServiceGapKind::UnknownSvc`, `mark_last_causal`) | `IpcBridge` é dono único de `ServiceGapReport`; `svc_abi.rs` delega `SendSyncRequest`, `SessionConnected`, `SessionClosed` e SVCs desconhecidos; `runner.rs` chama `ipc.gaps_mut().mark_last_causal()` em `Break`/`MemoryFault`/`Deadlock`. |
| **R2-B** | `VirtualSdFs` (retornando `ResultCode`) + normalizador puro de caminhos, `MemorySdFs`, `ServiceSet` (`sm:` + 19 serviços, `time:*` com `SessionClock::encode_shared_memory` em `0x1000` B no boot, `hid` com backing `0x40000` B), `viberden_hos::services::{ServiceSupportStatus, service_status}` | `host_sd_fs.rs` implementa `VirtualSdFs` retornando `ResultCode::FS_PERMISSION_DENIED` (`desc 6400`) em escape; `run.rs` aloca/zera `0x40000` B (`hid`) + `0x1000` B (`time`, gravado uma única vez no boot via `write_physical` sob `WriterId::HleService(0)`), e injeta `HostSdFs`/`MemorySdFs` em `ServiceSet`; `inspect.rs` consulta `service_status` + `ServiceSupportStatus`. |
| **R2-D** | `viberden_hw_spec::hos_catalog`, micro-NROs sintéticos E2E | `inspect.rs` cruza SAC/`.rodata` contra `hos_catalog`; testes E2E rodam micro-NROs de R2-D em `interp`, `dynarmic` e `verify-base`. |

### 6.2 Guardas de Implementação

- **Zero `panic!`/`unwrap`/`expect`/indexing/overflow** em produção; toda aritmética usa `checked_*`/`saturating_*` (`clippy::arithmetic_side_effects = "deny"`).
- **Tetos de leitura da guest RAM:** `MAX_WAIT_HANDLES` (`0x40`), `MAX_PORT_NAME_LEN` (`12`), `MAX_DEBUG_STRING_BYTES` (`4096`), `MAX_ARGV_BYTES` (`4096`).
- **Nenhum `std::env::var` fora de `viberden-policy`** (`viberden-cli` recebe políticas apenas via `read_env_policy()`).

### 6.3 Plano de Testes e Mutação (`cargo-mutants`)

1. **Unitários puros (`viberden-hos`, Camada 1, Linux + Windows):**
   - `homebrew`: serialização byte a byte da tabela `ConfigEntry` (24 B, `GuestPod`), validando **cada `key`** (`0, 1, 5, 6, 7, 14, 16, 17`) e **`value[1] == 0` em `HosVersion` (`16`)**, mapeamento de NRO + trampolim `svcExitProcess` + pilha + TLS + `argv`, conferência de `x0`/`x1 == u64::MAX`/`x30`/`sp`/`tpidrro_el0` e `MainThreadHandle` real (não pseudo-handle).
   - `svc_abi`: cobertura dos 37 `SvcId` verificando índices exatos de registradores (`QueryMemory` `X0`/`X2` → `W0`/`W1` + 40 B em RAM; `CreateThread` `X1..W5` → `W0`/`W1`; `GetCurrentProcessorNumber` e `GetSystemTick` sem `ResultCode`; `SleepThread` e `SignalProcessWideKey` preservando `X0`; `WaitSynchronization` com > `MAX_WAIT_HANDLES` e ponteiro inválido; `ArbitrateLock`/`Unlock` via `GuestWordMemory`; SVC desconhecido gravando em `ServiceGapReport`).
   - `runner`: programa A64 mínimo que retorna de `main` via `LR` (executa trampolim `svcExitProcess`), criação + start + join de 2ª thread (`WaitSynchronization`), `SleepThread` com salto de tick, detecção de deadlock (2 threads bloqueadas sem timer), `Break`/`MemoryFault` marcando causalidade em `ServiceGapReport`, e `clear_exclusive_state` na troca de thread e em `SVC`; **mais regressões obrigatórias:**
     - `#47 [B2]` + `#50 [B]`: (a) loop de `svcGetSystemTick` avançando o relógio e acordando thread em `svcSleepThread`, (b) worker em outro núcleo progredindo durante loop apertado de SVCs, e (c) **3 casos de borda com `max_steps = 1` em AMBOS `run` e `step`**: (1) `svcExitProcess` em `PC=0` → `ProcessExited` com `total_steps == 1`; (2) `BRK` ou `MemoryFault` inicial → `Breakpoint`/`MemoryFault` com PC original e `total_steps == 0` (zero tick fantasma); (3) `NOP` seguido de `SVC` → `StepLimitReached` com `total_steps == 1` e o `SVC` **não** executado;
     - `#47 [B3]` + `#51 [D63]`: regressão com sentinela `X1 = 0xDEAD_BEEF_CAFE_BABE` em `WaitSync(idx=1) -> ArbitrateLock` e em `WaitSync(idx=1) -> WaitProcessWideKeyAtomic` comprovando que `X1` permanece intacto, mais teste de timeout de `WaitSynchronization` comprovando `W1 == 0xFFFF_FFFF`.
2. **Integração Camada 3 (`viberden-cli`):**
   - `args`: parsing válido e rejeição fail-closed de flags duplicadas/inválidas para `run` e `inspect`.
   - `host_sd_fs`: round-trip de leitura/escrita dentro de `--sd-dir`, rejeição de `../escape`, caminhos absolutos, NUL e symlink apontando para fora de `--sd-dir` (`ResultCode::FS_PERMISSION_DENIED`).
   - `HostMemory` + `WriterId::HleService(0)` (`#47 [B4]`): teste real verificando que escritas em TLS, buffers de saída B/C, user-mutex e `time` shared memory (`0x1000` B) pousam na RAM atribuídas a `WriterId::HleService(0)` com zero `WriterMismatch`.
   - `inspect`: `.npdm` Switch 1 e Switch 2 (`ACID` `0x200`/`0x300`), `.nro` e `.nso` (LZ4) sintéticos validando cruzamento com `hos_catalog` + `service_status`.
   - `run` E2E: micro-NRO (R2-D) rodando em `--cpu interp`, `--cpu dynarmic` e `--cpu verify-base`; **`verify-base` + `--sd-dir`** (`micro_nro_nxdiag_sd_export` partindo de SD vazio) validando 0 divergências + exatamente 1 arquivo com bytes esperados + todos os handles fechados; e teste negativo de `verify-base` validando que stores com **valores diferentes no mesmo endereço** disparam divergência reportando PC/endereço/bytes exatos.
3. **Mutação obrigatória (`cargo-mutants` sobre o diff dos arquivos novos):**
   - Meta: **0 mutantes sobreviventes** em `homebrew.rs`, `svc_abi.rs`, `runner.rs`, `host_sd_fs.rs`, `inspect.rs` e `args.rs`.
   - Mutantes críticos que os testes devem matar: troca de índice de registrador (`X0`/`X1`/`X2` em `QueryMemory`, `CreateThread`, `GetInfo`, `GetThreadCoreMask`), troca de discriminante `ConfigEntryKey` (`14`/`16`/`17`) ou `HosVersion.value[1]`, omissão de `x[1] = u64::MAX`, omissão de `clear_exclusive_state`, omissão de `publish_batch` em `mapping_batch = Some(...)`, `PendingSvcWriteback::ResultOnly` sobrescrevendo `X1`, omissão de `advance_ticks`/`max_steps` no retorno de `HaltReason::Svc`, falha em checar `starts_with(&canonical_root)` em `HostSdFs`, e omissão de `mark_last_causal` em `Break`/`MemoryFault`/`Deadlock`.
