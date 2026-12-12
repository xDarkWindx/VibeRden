# Fase 1 — Frente C (`viberden-host-mem`): Desenho do Lote 1 (Rodada 1)

Desenho descartável da Frente C (`feat/phase1-host-mem`, base `20ba3d7`) para revisão pré-código (`docs/roles/orchestrator.md` §2). Subordinado a `PRINCIPLES.md`, `docs/architecture.md` (§2, §3, §5, §6.3 item 4, §7.1–§7.3, §15) e `docs/tasks/fase1.md` (§1, §4).

---

## 1. Classificação de superfície e fronteira do crate

- **Superfície:** `Surface: contract (viberden-host-mem unsafe-island memory and coherence)`
- **Camada:** Camada 2 (`[package.metadata.viberden] layer = "unsafe-island"`), seguindo o padrão de `crates/viberden-cpu-dynarmic/Cargo.toml:18-19`.
- **Dependências (zero crate externo de runtime; zero `viberden-cpu-dynarmic`; zero `viberden-hos`):**
  - `viberden-types`
  - `viberden-policy`
  - `viberden-memory-model`
  - `viberden-hw-spec`
  - `[dev-dependencies]`: `loom = "0.7"` (já em `Cargo.lock`, usado em `crates/viberden-cpu-dynarmic/Cargo.toml:12-13`).
- **Lints do workspace (`Cargo.toml:25-74`):** herda `[lints] workspace = true` (`unsafe_op_in_unsafe_fn = "deny"`, `undocumented_unsafe_blocks = "deny"`, `multiple_unsafe_ops_per_block = "deny"`, `mem_forget = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`, `indexing_slicing = "deny"`, `arithmetic_side_effects = "deny"`, `cast_possible_truncation/wrap/sign_loss = "deny"`).
- **Invariante de SO (`docs/architecture.md:584-591`):** **zero VEH no Windows e zero `sigaction` no Linux/Android**. O único tratador de faltas de código JIT na arena fastmem é o do próprio `dynarmic`.
- **Superfície `pub` e tipos cross-thread (`Send`/`Sync`):**
  - `1.3.1a`: `DeviceMemory` (`Send + Sync`, ilha `unsafe` de alocação/acesso físico), `HostMemoryError`, `HostMemoryConfig`, `HostMemoryCounters`, `AdmissionState`, `GuestPagePerms`, `GuestMappedSegment`, `GuestTranslation`, `GuestAddressTranslator`, `FlatGuestMap`, `LandRequest`, `LandOutcome`, `ProducerLander`, `NoopProducerLander`, `ProducerScratchPool`, `SessionCoherenceGate` (`Send + Sync`), `HostMemory<T, L>` (`Send + Sync` quando `T: Send + Sync`, `L: Send + Sync`), `HostMemoryAccessGuard<'a, T, L>` (`impl GuestMemoryAccess`).
  - `1.3.1b`: `EXCLUSIVE_GRANULE_BYTES` (`64`), `PhysicalExclusiveMonitor` (`Send + Sync`), `ExclusiveReservation`, `ExclusiveCommitHook`, `HostCpuMemoryAdapter<'a, T, L>`.
  - `1.3.1c`: `FastmemArena` (`Send + Sync + Debug + 'static`, ilha `unsafe` de `VirtualAlloc`/`VirtualProtect` e `mmap`/`mprotect`), `HostPageProtectionTable`, `OsVmError`, `probe_host_page_size()`.

---

## 2. Fatiamento da Rodada 1 (`1.3.1a`–`1.3.1c`)

Cada sub-lote tem **1 efeito por commit** e teto **≤ ~400 LOC de produção** (fora testes). `crates/viberden-host-mem` entra em `[workspace].members` pelo Integrador F junto com `1.3.1a` (com testes reais passando; `docs/tasks/fase1.md:10`).

| Sub-lote | Escopo e 1 efeito | LOC prod est. | Módulos novos |
| --- | --- | --- | --- |
| **`1.3.1a`** | Lastro físico `DeviceMemory` + `SessionCoherenceGate` + `AdmissionGate` + `ProducerScratchPool` + `HostMemory` com `impl GuestMemoryAccess` (`[B4]` 2 fases atômicas, `[B9]` `kernel_zero_range`, hook `ProducerLander`) | ~360–400 | `lib.rs`, `error.rs`, `device_memory.rs`, `coherence.rs`, `scratch.rs`, `host_memory.rs` |
| **`1.3.1b`** | `PhysicalExclusiveMonitor` (grânulo físico 64 B, invalidação indivisível na Fase 2, `STXR` falho com 0 mutações, `[B3]` espera `land-first` fora das duas travas com revalidação total) + `HostCpuMemoryAdapter` para `CpuEnv` (`read_code`, `read/write_u8..u128`, `read/write_exclusive_u8..u128`, `clear_exclusive`, `DC ZVA`) | ~310–360 | `exclusive.rs`, `cpu_adapter.rs` (+ hook no commit Fase 2 em `host_memory.rs`) |
| **`1.3.1c`** | `os_vm.rs` (`VirtualAlloc`/`VirtualFree`/`VirtualProtect`/`GetSystemInfo` no Windows; `mmap`/`munmap`/`mprotect`/`sysconf` no Linux/Android; zero VEH/`sigaction`) + `FastmemArena` (capacidade sondada §15, métodos compatíveis com `FastmemArenaOwner` `[R3]`) + `HostPageProtectionTable` (agregação por subpágina > 4 KiB / granularidade 64 KiB Windows, `f48984e9`) | ~320–380 | `os_vm.rs`, `fastmem.rs` |

---

## 3. Desenho detalhado do Lote `1.3.1a`

### 3.1 Layout de módulos (`crates/viberden-host-mem/src/`)

- `lib.rs`: reexports públicos, documentação de camada/invariantes.
- `error.rs`: `HostMemoryError` (erros de construção, alocação, alinhamento, shutdown e conversão para `GuestAccessError`).
- `device_memory.rs`: `DeviceMemory` — única ilha `unsafe` em `1.3.1a`.
- `scratch.rs`: `ProducerScratchPool` — buffers reutilizáveis por `WriterId` efetivo (`09563d63`, `7d9a21e3`).
- `coherence.rs`: `SessionCoherenceGate`, `AdmissionState`, `CoherenceInner`, `HostMemoryCounters`, traits `GuestAddressTranslator` (+ `FlatGuestMap`) e `ProducerLander` (+ `NoopProducerLander`).
- `host_memory.rs`: `HostMemory<T, L>`, `HostMemoryAccessGuard<'a, T, L>` implementando `GuestMemoryAccess` (`crates/viberden-memory-model/src/guest_access.rs:260-302`).

### 3.2 `DeviceMemory` (`src/device_memory.rs` — ilha `unsafe`)

Dimensionado a partir de `PlatformFacts` / `DramLayout` (`crates/viberden-hw-spec/src/platform.rs:21-53, 138-152`), ou tamanho explícito múltiplo de `GUEST_PAGE_SIZE` (`4096`) em testes unitários para evitar alocar 4 GiB por teste:

```rust
enum BackingKind {
    /// `1.3.1a` / testes puros / `InterpA64` sem fastmem: bloco zerado alinhado por página.
    HeapZeroed {
        ptr: NonNull<u8>,
        layout: Layout,
    },
    /// `1.3.1c` (fastmem ativo): seção compartilhada do SO (`CreateFileMappingW` + `MapViewOfFile`
    /// no Windows; `memfd_create` + `mmap(MAP_SHARED)` no Linux/Android) para que a visão de
    /// serviço e `FastmemArena` mapeiem exatamente as mesmas páginas físicas.
    #[cfg(feature = "os-shared-backing")] // reservado para 1.3.1c (ou variante condicional interna)
    SharedOsMapping { /* handle OS + service_view: NonNull<u8> */ },
}

pub struct DeviceMemory {
    backing: BackingKind,
    len: ByteLen,       // sempre > 0 e múltiplo de GUEST_PAGE_SIZE
    align: usize,       // potência de 2 >= GUEST_PAGE_SIZE (sondado ou 4096 em 1.3.1a)
}
```

- **Costura de lastro duplo (`1.3.1a` → `1.3.1c`):** `BackingKind` é privado, preservando a API pública de `DeviceMemory` idêntica entre `1.3.1a` e `1.3.1c`. Em `1.3.1a` apenas `HeapZeroed` existe em produção; em `1.3.1c` entra `SharedOsMapping` (sem quebrar chamadores de `1.3.1a`) para fornecer o duplo mapeamento exigido por `docs/architecture.md:727-728`.
- **Construtores:**
  - `DeviceMemory::from_dram_layout(layout: DramLayout, align: HostPageSize) -> Result<Self, HostMemoryError>`
  - `DeviceMemory::from_platform_default(facts: PlatformFacts, align: HostPageSize) -> Result<Self, HostMemoryError>`
  - `DeviceMemory::new_aligned(len: ByteLen, align: HostPageSize) -> Result<Self, HostMemoryError>` (recusa `len == 0`, não múltiplo de `GUEST_PAGE_SIZE`, ou overflow de `usize`/`Layout`).
- **Acesso físico pela visão de serviço (sempre RW, checado por limites antes de qualquer `unsafe`):**
  - `pub fn len(&self) -> ByteLen` / `pub fn total_guest_pages(&self) -> u64`
  - `pub(crate) fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), HostMemoryError>`
  - `pub(crate) fn write_physical(&self, paddr: GuestPAddr, src: &[u8]) -> Result<(), HostMemoryError>`
  - `pub(crate) fn zero_physical(&self, paddr: GuestPAddr, len: ByteLen) -> Result<(), HostMemoryError>`
  - Nenhum consumidor externo lê/escreve RAM física contornando `SessionCoherenceGate` e `PageLedger` (`docs/architecture.md:727-735`). Para readback landing do `Back`, `HostMemory::commit_readback_landing(...)` expõe o ponto único.
- **Invariantes `unsafe` (`// SAFETY:` obrigatória, 1 op `unsafe` por bloco):**
  1. `alloc_zeroed(layout)`: `layout.size() > 0` e múltiplo de `GUEST_PAGE_SIZE`; retorno nulo falha fechado com `Err(HostMemoryError::AllocationFailed { bytes })` (nunca `handle_alloc_error` nem `panic!`). Garante sessão zerada limpa sem globais mutáveis (`PRINCIPLES.md`).
  2. `dealloc(ptr, layout)` em `Drop`: exatamente o mesmo `Layout` validado na construção; `DeviceMemory` só é dropado após todas as threads produtoras e `DynarmicA64` terem encerrado (`SessionLifecycle::Stopped`, §3).
  3. **Ausência de data race UB sob fastmem (`PRINCIPLES.md` / `docs/architecture.md:148-153`):**
     - Em `1.3.1a` (sem arena fastmem ativa), todo acesso a `DeviceMemory` é serializado por `SessionCoherenceGate`.
     - Em `1.3.1c` (quando `FastmemArena` mapeia as mesmas páginas físicas concorrentemente para threads JIT em páginas `Untracked`/`Quiet`/`Volatile`), acessos não-atômicos (`ptr::copy_nonoverlapping`/`ptr::write_bytes`) sobre memória compartilhada constituiriam *data race* UB em Rust/LLVM. Portanto, `read_physical`, `write_physical` e `zero_physical` já nascem em `1.3.1a` usando operações atômicas `Ordering::Relaxed` (`AtomicU64` no miolo alinhado a 8 B + `AtomicU8` nas bordas desalinhadas, via ponteiro cru sem criar `&mut [u8]` sobre o lastro compartilhado) — leitura atômica relaxada com valor concorrente tolerado explicitamente declarada e documentada no código (`PRINCIPLES.md`), livre de UB de aliasing/data-race tanto em `1.3.1a` quanto em `1.3.1c`.

### 3.3 `SessionCoherenceGate`, `AdmissionState` e `HostMemoryConfig` (`src/coherence.rs`)

- **Nunca usa mutex de cache GPU (`docs/architecture.md:1023`).**
- **Configuração e contadores:**
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  pub struct HostMemoryConfig {
      pub dram_bytes: ByteLen,
      pub host_page_size: HostPageSize,
      pub rewatch: PageRewatchConfig,
      pub read_trap_mode: ReadTrapMode,
      pub write_log_max_writers: usize,
      pub write_log_capacity_per_writer: usize,
      pub max_land_revalidation_retries: u32, // teto fechado anti-livelock (ex.: 64)
  }
  ```
  `HostMemoryConfig::for_platform(facts, layout, host_page_size, ...)` deriva `dram_bytes` de `DramLayout::total_bytes()` e valida via `facts.application_memory_bytes(layout)` (falha fechado se par plataforma/layout for inválido, `crates/viberden-hw-spec/src/platform.rs:170-184`).
- **Portão de admissão de shutdown (`52ea15f9`, `526b31b2`, `docs/tasks/fase1.md:52`):**
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
  pub enum AdmissionState {
      /// Sessão ativa: aceita mapas, leituras e escritas.
      Open,
      /// Shutdown iniciado: recusa novos mapas/escritas (conta em `shutdown_rejected_ops`),
      /// aguardando dreno das operações já aceitas antes da desmontagem.
      Closing,
      /// Todas as operações aceitas drenadas; memória pronta para desmontagem final.
      Drained,
  }
  ```
  - **Empacotamento atômico sem TOCTOU/UAF (`[B1]`):** `(AdmissionState: 2 bits altos, in_flight_ops: 62 bits baixos)` vivem numa **única palavra `AtomicU64`** (`state_and_count`) + `drain_mu: Mutex<()>` + `drain_cv: Condvar` (usados apenas na fronteira de shutdown, nunca no caminho quente do quadro):
    - `try_enter()`: laço CAS (`AcqRel`/`Acquire`) que verifica `state == Open` e incrementa `in_flight_ops` **na mesma operação atômica** (rejeitando `Closing`/`Drained` ou saturação de 62 bits sem janela TOCTOU).
    - `AdmissionGuard::drop()`: `fetch_sub(1, AcqRel)`; somente quando o valor anterior era `(Closing, 1)`, adquire `drain_mu` e chama `drain_cv.notify_all()` (zero lost wakeup).
    - `begin_shutdown()`: laço CAS `Open -> Closing` preservando `in_flight_ops`, recusando imediatamente novas admissões.
    - `drain_and_close()`: trava `drain_mu`, aguarda em `drain_cv` até `(state_and_count.load(Acquire) & COUNT_MASK) == 0`, e executa CAS `Closing -> Drained`.
    - **Obrigatório em §6.2:** teste `loom` cobrindo concorrência `try_enter` × `begin_shutdown` × `AdmissionGuard::drop` × `drain_and_close` (`docs/architecture.md:148-153`).
  - Contrato de encerramento (`52ea15f9`/`526b31b2`): o coordenador publica `STOP`, chama `begin_shutdown()` ainda em `StoppingProducers` (antes de acordar timers e fazer `join` das threads produtoras), e chama `drain_and_close()` antes de desmontar mapas/`FastmemArena`/`DeviceMemory` (§4.2).
- **Estado protegido por `SessionCoherenceGate` (`Mutex<CoherenceState>`):**
  ```rust
  struct CoherenceState {
      ledger: PageLedger,
      write_log: CpuWriteLogBank,
      write_log_capacity_per_writer: usize, // retido para pré-reserva [B4]
      read_trap_mode: ReadTrapMode,
      current_frame_id: Option<FrameId>,    // encaminhado a PageLedger::record_guest_ram_write
      open_producers: BTreeSet<WriterId>,   // garante posse SPSC exclusiva em open_producer_view
      counters: HostMemoryCounters,
  }
  ```
  - `HostMemory::set_current_frame_id(&self, frame_id: Option<FrameId>)` atualiza `current_frame_id` na fronteira de quadro (`BeginFrame`/`EndFrame`).
  - `HostMemoryCounters::oversized_pod_heap_allocs` é mantido por `AtomicU64` em `HostMemory` (e refletido no snapshot de `HostMemoryCounters`) para que `HostMemoryAccessGuard::record_oversized_pod_heap_alloc(&mut self)` (override de `crates/viberden-memory-model/src/guest_access.rs:301`) contabilize sem travar o gate.
  *Nota de compatibilidade Stage 1.0:* `CpuWriteLogBank::queue_capacity_per_writer` é privado em `crates/viberden-memory-model/src/write_log.rs:220`. Como `HostMemory` constrói e detém `CpuWriteLogBank` a partir de `HostMemoryConfig`, guardar `write_log_capacity_per_writer` em `CoherenceState` permite calcular `available = cap.saturating_sub(write_log.queue_len(writer)?)` sob o gate sem alterar nenhum crate da Etapa 1.0.
  - Se o `Mutex` for envenenado por panic de thread alheia, nunca dá `unwrap()`: retorna `Err(GuestAccessError::CoherenceFault { kind: CoherenceFaultKind::Other, .. })` e incrementa `gate_poison_errors`.

### 3.4 Traits de fronteira (despacho estático, zero `dyn` no caminho quente)

1. **`GuestAddressTranslator`** (desacopla `viberden-host-mem` de `viberden-hos::KPageTable` sem ciclo de crates):
   ```rust
   #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
   pub struct GuestPagePerms {
       pub read: bool,
       pub write: bool,
       pub execute: bool,
   }

   #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
   pub struct GuestMappedSegment {
       pub paddr: GuestPAddr,
       pub len: ByteLen,
       pub perms: GuestPagePerms,
   }

   #[derive(Debug, Clone, PartialEq, Eq)]
   pub struct GuestTranslation {
       pub epoch: MappingEpoch,
       pub segments: Vec<GuestMappedSegment>,
   }

   pub trait GuestAddressTranslator {
       fn current_mapping_epoch(&self) -> MappingEpoch;
       fn translate_range(
           &self,
           addr: GuestVAddr,
           len: ByteLen,
           out_segments: &mut Vec<GuestMappedSegment>,
       ) -> Result<MappingEpoch, GuestAccessError>;
   }
   ```
   - `out_segments` é reutilizado por produtor (evita alocação por acesso quando já tem capacidade).
   - `FlatGuestMap` (incluído em `1.3.1a`): tabela simples em `RwLock` (folha) com `MappingEpochClock` compartilhado, suportando mapeamentos descontínuos, buracos não mapeados, aliases físicos e permissões `R/W/X` por página de 4 KiB — usado nos testes de `1.3.1a`–`1.3.1c` até a conexão com `KPageTable` (Frente D).
   - **`[B9]`:** `FlatGuestMap::map_pages` / `unmap_pages` avançam **apenas** `MappingEpoch` (e atualizam `PageLedger::record_mapping_change` se solicitado), **nunca** zeram `DeviceMemory`, **nunca** avançam `ContentEpoch` e **nunca** emitem `WriteLogEntry`.

2. **`ProducerLander`** (gancho para integração com `Back` Vulkan — cobre `7c93c0e7`, `6dd9ce3d`, `cef42c45`, `f9d2d0c9`):
   ```rust
   #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
   pub struct LandRequest {
       pub page: PageIndex,
       pub fence_seq: GpuFenceSeq,
       pub work_seq: WorkSeq,
       pub reason: DecisionReason,
   }

   #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
   pub enum LandOutcome {
       /// Produtor pousou (total ou parcialmente); chamador deve reentrar no gate e revalidar tudo.
       Landed,
       /// Sessão em encerramento; abortar operação sem tentar novamente.
       SessionClosing,
   }

   pub trait ProducerLander {
       /// Chamado ESTRITAMENTE FORA de `SessionCoherenceGate` e `PhysicalExclusiveMonitor`.
       /// Deve esperar `req.fence_seq` (espera nomeada, §5.3) e pousar bytes via
       /// `HostMemory::commit_readback_landing`.
       fn wait_and_land(&self, req: LandRequest) -> Result<LandOutcome, CoherenceFaultKind>;

       /// Gancho para `ReadTrapMode::Verify` (`docs/architecture.md` §7.2): compara bytes lidos
       /// da RAM do guest contra recursos vivos sombra.
       fn verify_shadow_read(&self, _paddr: GuestPAddr, _guest_bytes: &[u8]) -> Result<(), CoherenceFaultKind> {
           Ok(())
       }
   }
   ```
   - `NoopProducerLander`: falha fechado com `Err(CoherenceFaultKind::ReadbackFailed)` se algum `LandRequest` chegar sem backend GPU conectado (nunca finge pouso bem-sucedido — `PRINCIPLES.md`: "nada falha em silêncio").

### 3.5 `ProducerScratchPool` (`src/scratch.rs` — `09563d63`, `7d9a21e3`)

- `WriterId` (`crates/viberden-types/src/facts.rs:56-61`) tem duas variantes: `CpuCore(u8)` e `HleService(u16)`.
- **Regra anti-regressão (`docs/tasks/fase1.md:52`):** `WriterId::HleService(id)` **nunca** indexa vetor de núcleos (`Vec` de `0..application_cores`).
- `ProducerScratchPool` mantém `BTreeMap<WriterId, ProducerScratchSlot>` (com teto `max_writers` igual ao `CpuWriteLogBank` e gauge `high_water_writers`), onde cada `ProducerScratchSlot` contém:
  - `pod_scratch: Vec<u8>` (reutilizável para `GuestPtr::read_with_scratch` / `write_with_scratch` com `T::SIZE > 64`),
  - `segment_scratch: Vec<GuestMappedSegment>` (reutilizável em `translate_range`).
- Em acesso concorrente, `HostMemory::open_producer_view(&self, writer: WriterId) -> Result<HostMemoryAccessGuard<'_, T, L>, HostMemoryError>` verifica sob `SessionCoherenceGate` se `writer` está registrado e **ainda não aberto** (`open_producers: BTreeSet<WriterId>`). Se o mesmo `WriterId` já estiver aberto em outra thread, **falha fechado** com `Err(HostMemoryError::ProducerAlreadyOpen(writer))` (preservando SPSC estrito por produtor; `Drop` da view libera `writer`). Cada view detém seu próprio `ProducerScratchSlot` exclusivo, impedindo que leituras concorrentes de serviço e do último núcleo compartilhem buffer temporário (`09563d63`).

### 3.6 Escrita atômica em 2 fases (`[B4]`) e leitura coerente em `HostMemory`

#### `read_bytes(addr, dst)`
1. Se `dst.is_empty()` → `Ok(())` (sem tocar RAM, gate ou contadores).
2. Checa overflow: `addr.checked_add(ByteLen::new(dst.len() as u64))` → `Err(AddressOverflow)`.
3. Adquire token de admissão (`AdmissionGuard`, rejeita com `CoherenceFault { kind: CoherenceFaultKind::Other }` e incrementa `shutdown_rejected_ops` se `Closing`/`Drained`).
4. **Loop de revalidação** (até `max_land_revalidation_retries`; estourar o teto incrementa `max_revalidation_retries_exceeded` e retorna `Err(GuestAccessError::CoherenceFault { addr, len, kind: CoherenceFaultKind::ReadbackFailed })`):
   - Adquire `SessionCoherenceGate`.
   - Traduz `[addr, addr + len)` via `translator.translate_range(...)` → `(epoch, segments)`.
   - Valida invariantes dos segmentos retornados: todo segmento tem `!seg.len.is_zero()`, a soma `checked_add` dos comprimentos é exatamente `dst.len()` (violação do tradutor → `Err(CoherenceFault { kind: CoherenceFaultKind::Other })`), `perms.read == true` em **todos** os segmentos (falha → `Err(PermissionDenied)` antes de qualquer leitura ou espera) e bounds físicos `paddr + seg.len <= device_mem.len()`.
   - Para cada página de 4 KiB de cada segmento, consulta `ledger.page_snapshot(page)` e executa a função pura `decide_cpu_read(...)` (`crates/viberden-memory-model/src/decision.rs:162-220`):
     - Se retornar `CpuReadAction::WaitAndLandProducer { fence_seq, work_seq }`:
       - **Solta `SessionCoherenceGate`** imediatamente (`drop(gate)`).
       - Incrementa `land_first_retries` e chama `lander.wait_and_land(LandRequest { page, fence_seq, work_seq, reason })`:
         - `Ok(LandOutcome::Landed)` → recomeça o loop do zero (retraduzindo, conferindo `MappingEpoch`, permissões e estado de produtor de **toda** a faixa — cobre `7c93c0e7`/`6dd9ce3d`).
         - `Ok(LandOutcome::SessionClosing)` → incrementa `shutdown_rejected_ops` e retorna `Err(CoherenceFault { addr, len, kind: CoherenceFaultKind::Other })`.
         - `Err(kind)` → propaga `Err(CoherenceFault { addr, len, kind })`.
     - Se retornar `ReadGuestAndVerifyShadow`, marca `needs_shadow_verify = true`.
   - Confirma `translator.current_mapping_epoch() == epoch`; se mudou, repete o loop (incrementa `remap_revalidations`).
   - Todas as páginas estão `GuestAuthoritative`: copia cada segmento de `DeviceMemory::read_physical` para a fatia correspondente de `dst` ainda sob `SessionCoherenceGate` (garantindo visão coerente contra pousos simultâneos).
   - Solta `SessionCoherenceGate`. Se `needs_shadow_verify`, invoca `lander.verify_shadow_read(seg.paddr, &dst[seg_off..seg_off + seg_len])` **por segmento físico mapeado** fora do gate.

#### `write_bytes(addr, writer, src)` / `zero_range(addr, len, writer)` / `kernel_zero_range(addr, len, writer, kind)` (`[B4]`, `[B9]`)
1. Se `len == 0` → `Ok(())` (zero mutação em RAM, `ContentEpoch`, `PageLedger` e `CpuWriteLogBank`).
2. Checa overflow `addr.checked_add(len)` → `Err(AddressOverflow)`.
3. Adquire `AdmissionGuard` (rejeita em `Closing`/`Drained` incrementando `shutdown_rejected_ops`).
4. **Fase 1 — Pré-validação total (zero bytes mutados em qualquer caminho de erro/retry):**
   - Loop (até `max_land_revalidation_retries`; estouro incrementa `max_revalidation_retries_exceeded` e retorna `Err(CoherenceFault { addr, len, kind: CoherenceFaultKind::ReadbackFailed })`):
     1. Adquire `SessionCoherenceGate`.
     2. Traduz `[addr, addr + len)` → `(epoch, segments)` (`K = segments.len()`).
     3. Valida que todo segmento tem `!seg.len.is_zero()`, `sum(seg.len) == len` (`checked_add`), e bounds físicos de todos os `K` segmentos contra `DeviceMemory::len()` e `PageLedger::total_guest_pages()`.
     4. Valida permissões:
        - `write_bytes` / `zero_range`: exige `seg.perms.write == true` em todos os `K` segmentos (`Err(PermissionDenied)`).
        - `kernel_zero_range` (`[B9]`): **não** exige `seg.perms.write` (cobre `RO`, `RX`, `None`), exigindo apenas que a faixa esteja mapeada em `GuestVAddr -> GuestPAddr`.
     5. Valida produtor em todas as páginas de todos os `K` segmentos usando `decide_cpu_write(...)` (`crates/viberden-memory-model/src/decision.rs:335-350`):
        - Se qualquer página retornar `CpuWriteAction::WaitAndLandBeforeWrite { fence_seq, work_seq }`:
          - **Solta `SessionCoherenceGate`**.
          - Incrementa `land_first_retries` e chama `lander.wait_and_land(...)` (`Landed` reinicia Fase 1 do zero revalidando `MappingEpoch`, permissões, bounds e produtores de todos os `K` segmentos; `SessionClosing` conta `shutdown_rejected_ops` e retorna `CoherenceFault { kind: Other }`; `Err(kind)` propaga).
     6. Valida `ContentEpochClock` headroom: `u64::MAX - ledger.current_content_epoch().get() >= K as u64`; se insuficiente → `Err(CoherenceFault { kind: LedgerError })`.
     7. Valida registro de `WriterId` e pré-reserva `K` slots no `CpuWriteLogBank`:
        - `let queued = write_log.queue_len(writer)` → se `UnknownWriter` → `Err(CoherenceFault { kind: UnknownWriter })`.
        - `if cap.saturating_sub(queued) < K` → incrementa `write_log_full_rejections` e retorna `Err(CoherenceFault { kind: WriteLogFull })`.
     8. Reconfere `translator.current_mapping_epoch() == epoch`; se mudou → incrementa `remap_revalidations` e reinicia Fase 1.
     9. **Saída da Fase 1 ainda segurando `SessionCoherenceGate`:** todas as pré-condições estão provadas para os `K` segmentos.
5. **Fase 2 — Commit indivisível (ainda sob `SessionCoherenceGate`, infalível):**
   - Para cada segmento `i` em `0..K`:
     1. Escreve bytes em `DeviceMemory` (`write_physical` ou `zero_physical`).
     2. (Em `1.3.1b`: invalida grânulos de 64 B sobrepostos em `PhysicalExclusiveMonitor` antes de soltar o gate.)
     3. Chama `ledger.record_guest_ram_write(seg.paddr, seg.len, write_kind, state.current_frame_id)`:
        - `write_bytes` / `zero_range`: despacho explícito por `writer` (`crates/viberden-memory-model/src/page_ledger.rs:416-420`):
          - `WriterId::CpuCore(_) => EmulatorWriteKind::CpuTrapWrite`
          - `WriterId::HleService(_) => EmulatorWriteKind::HleServiceWrite`
        - `kernel_zero_range`: `kind.to_emulator_write_kind()` (`EmulatorWriteKind::KernelZeroOnMap`, `crates/viberden-memory-model/src/guest_access.rs:215-221`)
        - Coleta `ProtectionBatch` (em `1.3.1c`, aplica transições de proteção na `FastmemArena` antes de liberar o gate).
     4. Chama `write_log.push(writer, seg.paddr, seg.len, applied.latest_content_epoch)` — garantido `Ok(())` pela pré-reserva da Fase 1.
   - Solta `SessionCoherenceGate` e `AdmissionGuard`.

#### `commit_readback_landing(...)` (ponto único de pouso do `Back` — §7.3, `cef42c45`, `f9d2d0c9`)
- Sob `SessionCoherenceGate`, executa `plan_safe_landing` + cópia validada do buffer staging para `DeviceMemory` + `complete_readback_landing_with` (`crates/viberden-memory-model/src/readback.rs`), invalidando grânulos físicos em `PhysicalExclusiveMonitor` (`1.3.1b`) para os bytes efetivamente pousados e aplicando o `ProtectionBatch` (`1.3.1c`). Nunca sobrescreve sub-faixas cuja `ContentEpoch` avançou pela CPU desde `ticket.guest_content_epoch` (`f9d2d0c9`).

---

## 4. Hierarquia de travas, donos de thread e ciclo de vida (`1.3.1a`–`1.3.1c`)

### 4.1 Ordem total de travas (estritamente acíclica)

```text
1. KernelLock (viberden-hos — ESTRITAMENTE para metadados não-bloqueantes, ex.: apply_mapping_change)
     └─► 2. SessionCoherenceGate (Mutex<CoherenceState> em viberden-host-mem)
              ├─► 3a. GuestAddressTranslator (RwLock folha somente leitura em translate_range)
              ├─► 3b. PhysicalExclusiveMonitor::inner (Mutex folha, 1.3.1b)
              └─► 3c. FastmemArena::prot_lock (Mutex folha de proteções OS, 1.3.1c)
```

- **Regras invioláveis:**
  1. **Nenhuma trava de cache GPU** (`BufferCache`/`TextureCache`) entra nesta hierarquia: a CPU **nunca** trava mutex de cache GPU (`docs/architecture.md:1023`).
  2. **Proibido chamar `GuestMemoryAccess` segurando `KernelLock` (`[B3]`, `docs/architecture.md:442`):** handlers SVC/HLE devem executar `read_bytes`/`write_bytes`/`zero_range`/`kernel_zero_range` **fora** de `KernelLock` (copiando payloads para/do seu `ProducerScratchSlot` antes/depois de tomar `KernelLock`). A aresta `KernelLock -> SessionCoherenceGate` fica restrita exclusivamente a atualizações não-bloqueantes de metadados (ex.: `HostMemory::apply_mapping_change`), que **nunca** invocam `ProducerLander` nem esperam fences GPU.
  3. **Nenhuma trava é mantida durante espera (`docs/architecture.md:442`):** `ProducerLander::wait_and_land` é sempre chamado **fora** de `KernelLock`, `SessionCoherenceGate`, `PhysicalExclusiveMonitor` e `FastmemArena::prot_lock`.
  4. **Folhas não aninham:** `3a`, `3b` e `3c` nunca adquirem umas às outras nem `SessionCoherenceGate` nem `KernelLock`.
  5. **Mutação de tabela de páginas (`map`/`unmap`):** para evitar `AB-BA` com `SessionCoherenceGate -> 3a`, mutações de mapa que precisam atualizar `PageLedger::record_mapping_change` e `FastmemArena` adquirem `SessionCoherenceGate` **antes** do write-lock folha do tradutor (via `HostMemory::apply_mapping_change`, nunca bloqueante).
  6. **Exclusivos (`1.3.1b`):** `read_exclusive_*` e `write_exclusive_*` executam Fase 1 (`land-first` fora de todas as travas) e, na reentrada sob `SessionCoherenceGate`, adquirem `PhysicalExclusiveMonitor::inner` como folha para validar/registrar/comitar reserva e invalidar grânulos de 64 B indivisivelmente. `clear_exclusive()` adquire apenas `PhysicalExclusiveMonitor::inner` (folha, nunca bloqueia em GPU).

### 4.2 Ordem de vida útil e `Drop` (`docs/architecture.md` §3, §6.3 item 5, `52ea15f9`/`526b31b2`)

1. `Running`: `HostMemory` (dono de `DeviceMemory`, `SessionCoherenceGate`, `PhysicalExclusiveMonitor` e `Arc<FastmemArena>`) atende threads CPU, serviços HLE e `Back` GPU.
2. `StoppingProducers`: coordenador publica `STOP` → chama **`HostMemory::begin_shutdown()`** (`Open -> Closing`, fechando admissão de novos mapas/leituras/escritas imediatamente) → acorda timers (`52ea15f9`) → faz `join` das threads CPU/HLE → dropa todos os `DynarmicA64` (que soltam seus `Arc<dyn FastmemArenaOwner>` antes da arena cair; `crates/viberden-cpu-dynarmic/src/lib.rs:364-370`).
3. `StoppingGpu`: `Back` drena `CpuWriteLogBank` e encerra workers.
4. `DrainingBackend`: **`HostMemory::drain_and_close()`** aguarda `in_flight_ops == 0` (`Closing -> Drained`, `526b31b2`) → desarma proteções da `FastmemArena`.
5. `Stopped`: `drop(HostMemory)` → dropa `FastmemArena` (`VirtualFree`/`munmap`) → dropa `DeviceMemory` (`dealloc` / unmap seção compartilhada). Zero estado global sobrevive entre sessões.

---

## 5. Não muda

- Nenhum crate da Etapa 1.0 é alterado: `viberden-types`, `viberden-policy`, `viberden-memory-model`, `viberden-hw-spec`, `viberden-cpu-dynarmic`, `viberden-session`.
- Nenhum arquivo de posse do Integrador F é alterado pela Frente C: `Cargo.toml` raiz, `Cargo.lock`, `xtask/`, `docs/architecture.md`, `docs/status.md`.
- Nenhum tratador de exceção do SO (VEH / `sigaction`) é instalado em `viberden-host-mem`.
- Nenhuma política nova é inventada fora de `viberden-policy`.

---

## 6. Plano de testes, mutação (`cargo-mutants`) e aceitação

### 6.1 Testes unitários por sub-lote (executando código de produção via `cargo test`)

- **`1.3.1a`:**
  1. `device_memory_zeroed_aligned_and_bounds_checked`: construção a partir de `PlatformFacts`/`DramLayout` (validação de erro em par inválido) e `new_aligned`; rejeição de tamanho `0`, desalinhado e out-of-bounds sem `panic!`.
  2. `b4_two_phase_write_atomicity_all_failure_modes`: escrita multi-segmento (`K >= 2`) onde o 2º segmento falha por (a) unmapped, (b) `PermissionDenied` (RO), (c) `WriterId` desconhecido, (d) `CpuWriteLogBank` com apenas `K - 1` slots livres (`WriteLogFull`), (e) `ContentEpochClock` com `< K` de folga (`EpochExhausted`) → prova **0 bytes** alterados no 1º segmento, **0** avanço de `ContentEpoch`, **0** entradas no `CpuWriteLogBank`.
  3. `b4_land_first_releases_gate_and_revalidates_mid_wait_remap` (`7c93c0e7`, `6dd9ce3d`, `cef42c45`, `f9d2d0c9`): escrita e leitura de 2 segmentos com produtor no 2º segmento; durante `wait_and_land` (provando que `SessionCoherenceGate` está solto via `try_lock`), remapeia o 2º segmento para outra página física (e testa também caso de permissão rebaixada para RO e novo produtor na página destino) → revalidação total impede escrever na página antiga ou furar permissão; pouso tardio preserva escrita CPU mais nova (`f9d2d0c9`).
  4. `b9_kernel_zero_range_vs_pure_map_unmap`: `kernel_zero_range` zera página `ReadOnly`/`None`, avança `ContentEpoch` e registra `EmulatorWriteKind::KernelZeroOnMap` + `WriteLogEntry`; `FlatGuestMap::map_pages`/`unmap_pages` avançam só `MappingEpoch` com **0** bytes zerados e **0** `WriteLogEntry`.
  5. `concurrent_hle_service_and_last_cpu_core_scratch_and_queues` (`09563d63`, `7d9a21e3`): threads concorrentes para `CpuCore(3)` (Switch 1) / `CpuCore(5)` (Switch 2) e `HleService(0)`, `HleService(42)` usando `ProducerScratchPool` e `GuestPtr::read_with_scratch`/`write_with_scratch` (`T::SIZE > 64`) — sem colisão de buffer nem indexação de vetor de núcleos.
  6. `shutdown_admission_gate_rejects_new_ops_and_drains_inflight` (`52ea15f9`, `526b31b2`): `begin_shutdown()` bloqueia novas escritas/mapas imediatamente (contadas), enquanto operação já aceita conclui e libera `drain_and_close()`.
  7. `empty_range_and_u64_overflow_contracts`: faixas vazias retornam `Ok(())` sem mutação; `u64::MAX` retorna `AddressOverflow`.
  8. `land_first_retry_exhaustion_noop_lander_and_verify_shadow`: (a) `NoopProducerLander` falha fechado com `CoherenceFaultKind::ReadbackFailed`; (b) esgotar `max_land_revalidation_retries` conta `max_revalidation_retries_exceeded` e retorna `CoherenceFaultKind::ReadbackFailed` sem mutar RAM; (c) `LandOutcome::SessionClosing` conta `shutdown_rejected_ops` e retorna `CoherenceFaultKind::Other`; (d) `ReadTrapMode::Verify` invoca `verify_shadow_read` por segmento físico mapeado **fora** de `SessionCoherenceGate` (provado via `try_lock`).
  9. `open_producer_view_enforces_spsc_and_oversized_pod_counter`: abrir duas views simultâneas para o mesmo `WriterId` falha fechado com `ProducerAlreadyOpen`; `GuestPtr::read` de `T::SIZE > 64` sem scratch incrementa `oversized_pod_heap_allocs`.
- **`1.3.1b`:**
  1. `exclusive_64b_granule_invalidation_across_all_writers`: `LDXR` no core 0 invalidado por escrita normal, HLE, `kernel_zero_range`, alias físico, `commit_readback_landing` e `STXR` do core 1 dentro dos 64 B; escrita em outro grânulo de 64 B preserva reserva.
  2. `stxr_failure_and_fault_mutate_zero_state`: `STXR` com `expected` divergente ou reserva perdida retorna `Ok(false)` com 0 bytes alterados, 0 `ContentEpoch`, 0 `WriteLogEntry`.
  3. `b3_exclusive_land_first_no_deadlock`: `LDXR`/`STXR` em página `Producer` com `wait_and_land` rodando em outra thread que também chama `clear_exclusive` / `commit_readback_landing` → zero deadlock, revalidação completa na reentrada (reserva invalidada por remap ou outro escritor durante espera faz `STXR` retornar `Ok(false)`).
  4. `cpu_adapter_dc_zva_and_read_code`: `DC ZVA` zera 64 B alinhados (`addr & !63`) via `[B4]` e falha em RO sem mutar RAM; `read_code` exige `Execute`.
- **`1.3.1c`:**
  1. `fastmem_arena_os_protect_and_no_veh_sigaction`: reserva/commit/protect RW→RO→NoAccess→RW no SO alvo (Windows + Linux).
  2. `host_page_subpage_aggregation_unmap_middle_of_three` (`f48984e9`): com `HostPageSize` de 16 KiB e 64 KiB, desmapear a região central entre uma subpágina `ReadOnly` e outra `NoAccess` preserva a proteção efetiva mais restritiva (`NoAccess`) e, ao remover `NoAccess`, cai exatamente para `ReadOnly` (nunca `ReadWrite` prematuro).

### 6.2 Alvos obrigatórios de `cargo-mutants` e sanitizers

- **Alvos `cargo-mutants` em `1.3.1a`:**
  - `DeviceMemory::validate_physical_range` (limites `>` vs `>=`, overflow `checked_add`).
  - `HostMemory::write_two_phase` (cada guarda da Fase 1: `len == 0`, `perms.write` vs `kernel_zero_range`, `WaitAndLandBeforeWrite`, `headroom < K`, `available_slots < K`, `MappingEpoch` recheck, limite de retries).
  - `AdmissionGate::try_enter` / `begin_shutdown` (recusa em `Closing`/`Drained`, contagem de `in_flight_ops`).
  - `ProducerScratchPool` (isolamento por `WriterId`, limite `max_writers`).
- **Verificação de memória/concorrência (`docs/architecture.md:148-153`):**
  - `cargo test -p viberden-host-mem` no Windows (host local) + `cargo check --target x86_64-pc-windows-msvc` / Linux quando aplicável.
  - `cargo mutants --package viberden-host-mem` nos arquivos tocados de cada sub-lote (0 mutantes sobreviventes nos alvos acima).
  - `cargo miri test` nos testes puros/alocação atômica de `DeviceMemory`.
  - **Obrigatório (`[B1]`, `docs/architecture.md:148-153`):** modelo `loom` (`loom_admission_gate_no_uaf_or_lost_wake`) exercitando o `AtomicU64` empacotado + `drain_cv` do `AdmissionGate` sob concorrência `try_enter` × `begin_shutdown` × `AdmissionGuard::drop` × `drain_and_close`.

---

## 7. Pare se / Escalar

1. **Lacuna verificada da Etapa 1.0 (impacta `1.3.1c`, NÃO bloqueia `1.3.1a` nem `1.3.1b`):**
   - `pub unsafe trait FastmemArenaOwner` foi definido em `crates/viberden-cpu-dynarmic/src/lib.rs:60`, mas o grafo de dependências da Frente C (`viberden-host-mem`) é `{viberden-types, viberden-policy, viberden-memory-model, viberden-hw-spec}` — sem dependência de `viberden-cpu-dynarmic` (`docs/tasks/fase1.md:16`).
   - **Proposta para decisão do Integrador F antes de `1.3.1c`:** *Opção A (recomendada, mantém Camada 2 desacoplada):* `FastmemArena` em `viberden-host-mem` expõe os métodos inerentes `arena_ptr() -> *mut c_void`, `address_space_bits() -> u32`, `arena_size() -> u64` (`Send + Sync + Debug + 'static`, mesmas invariantes de segurança de `FastmemArenaOwner`), e a camada de composição de sessão (ou um adaptador fino onde ambos os crates se encontram) implementa `unsafe impl FastmemArenaOwner for FastmemArenaAdapter(Arc<FastmemArena>)`. *Alternativa B:* adicionar dependência direta `viberden-cpu-dynarmic` em `viberden-host-mem` (indesejável por acoplar memória à ABI C do Dynarmic).
2. **Observação não-bloqueante da Etapa 1.0 (`1.3.1a`):** `CpuWriteLogBank::queue_capacity_per_writer` (`crates/viberden-memory-model/src/write_log.rs:220`) é privado; resolvido sem tocar Stage 1.0 retendo a capacidade configurada em `CoherenceState`. Escalar somente se um consumidor futuro precisar injetar um `CpuWriteLogBank` pré-construído externamente em `HostMemory`.
3. **Pare e escale se:**
   - Qualquer sub-lote (`1.3.1a`/`1.3.1b`/`1.3.1c`) passar de ~400 LOC de produção → refatiar antes de codar.
   - `KPageTable` (Frente D) exigir travar `KernelLock` dentro de `GuestAddressTranslator::translate_range` → violaria a ordem de travas §4.1 (exige snapshot ou `RwLock` folha separado do `KernelLock`).
   - `1.3.1c` exigir dependência externa (`windows-sys`/`libc`) em `Cargo.lock` em vez de declarações FFI mínimas `extern "system"` / `extern "C"` → depende do Integrador F.
