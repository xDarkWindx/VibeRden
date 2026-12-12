# Fase 1 — Rodada 2 (Desenho R2-A): IPC HOS (CMIF + TIPC), Domínios, `sm:` e `ServiceGapReport`

Desenho de contrato da camada IPC pura em `viberden-hos` rumo ao Degrau 1A (`nxdiag.nro`). Subordinado a [`PRINCIPLES.md`](../../PRINCIPLES.md) e [`docs/architecture.md`](../architecture.md) (§2, §3, §5, §14.1).

**Graus de evidência usados neste documento:**
- `verificado <arquivo:linha>`: conferido diretamente na árvore local (`VibeRden` ou `Vibeden`).
- `hipótese (2ª fonte externa: libnx / Switchbrew)`: fato de ABI HOS conferido por conhecimento da especificação `libnx` (`cmif.h`, `tipc.h`, `hipc.h`) sem cópia local do repositório `libnx` na máquina; deve ser reconfirmado contra `nxdiag.nro` real no bring-up.

---

## 1. Escopo e Fronteira de Camada

Todo o subsistema IPC mora em **Camada 1 pura** (`#![forbid(unsafe_code)]`, zero dependência de SO/I/O/Vulkan/C++) dentro de `crates/viberden-hos/src/ipc/`:

| Arquivo | Responsabilidade |
| --- | --- |
| `ipc/mod.rs` | `IpcBridge`, `IpcRouter`, arenas refcounted (`HandlerId`, `DomainId`), `ServiceHandler`, `ServiceRegistry`, `ServiceCmdMeta`, `ServiceCmdStatus`, `IpcRequest`, `IpcResponse`, `IpcContext`, `OutObject`, despacho `Control` (`0..=4`) e `Close`/`TipcClose`. |
| `ipc/wire.rs` | Parser e builder puros de quadros HIPC/CMIF/TIPC sobre `[u8; 256]` (`IPC_BUFFER_SIZE`), sem `unsafe`, sem `unwrap`/`expect`/`panic`/`indexing_slicing`, aritmética `checked_*`/`saturating_*`. |
| `ipc/domain.rs` | `DomainTable` por domínio (`MAX_DOMAIN_OBJECTS_PER_SESSION = 256`, armazena `Option<HandlerId>`), conversão sessão→domínio, alocação de `DomainObjectId` (`NonZeroU32`), `SendMessage`, `CloseVirtualHandle` e coleta por refcount. |
| `ipc/gap_report.rs` | `ServiceGapReport` (§14.1), deduplicação limitada (`MAX_GAP_ENTRIES = 256`), integração com `viberden_hw_spec::hos_catalog` (costura R2-D), `LogBudget` e marcador de causalidade (`svcBreak`/fault). |
| `ipc/sm.rs` | Serviço `"sm:"` (`nn::sm::detail::IUserInterface`) sobre CMIF e TIPC (`Initialize`/`RegisterClient`, `GetService`, `RegisterService`, `UnregisterService`, `DetachClient`). |

**Hooks mínimos em código existente de `viberden-hos`:**
- `kernel_objects.rs` (`verificado crates/viberden-hos/src/kernel_objects.rs:202-209`): alterar `KClientSession::port_handle` para `Option<KernelObjectHandle>` (sub-interfaces criadas via IPC não nascem de `KClientPort`) e manter `port_name: String` (usado como nome do serviço/porta).
- `svc.rs` (`verificado crates/viberden-hos/src/svc.rs:607-612, 1429-1542`):
  - `register_named_port("sm:", max_sessions)` e `SvcEffect::IpcSendSyncRequest { session, port_name }` **já existem**;
  - adicionar `SvcEffect::SessionConnected { session: KernelObjectHandle, port_name: String }` emitido por `handle_connect_to_named_port` ao criar a `KClientSession`, ligado pela `R2-C` a `IpcBridge::attach_port_session(session, &port_name)`;
  - adicionar `SvcEffect::SessionClosed { session: KernelObjectHandle }` emitido por `handle_close_handle` quando o último handle de `KClientSession` é fechado, ligado a `IpcBridge::reclaim_session(kernel, session)`;
  - adicionar helpers públicos em `KernelState`: `create_ipc_session`, `create_ipc_event`, `create_ipc_shared_memory`, `insert_ipc_handle`, `mark_session_closed`, `process_id`, `system_tick`, e `close_ipc_handles_rollback(&mut self, handles: &[GuestHandle]) -> Vec<KernelObjectHandle>` (fecha apenas handles recém-criados no passo 2 e devolve **todas** as `KClientSession` cujo refcount chegou a `0`).
- `result.rs` (`verificado crates/viberden-hos/src/result.rs:10-33`): `ErrorModule::{Cmif = 10, Hipc = 11, Sm = 21, Tipc = 35}` **já existem**; acrescentar constantes exatas:
  - `HIPC_NOT_SUPPORTED` (`mod = 11, desc = 1`; `verificado Vibeden/src/core/hle/service/ipc_helpers.h:26`),
  - `HIPC_INVALID_MESSAGE` (`mod = 11, desc = 102`; `hipótese (Switchbrew HIPC results)`),
  - `HIPC_DOMAIN_ALREADY_CONVERTED` (`mod = 11, desc = 201`; `hipótese (Switchbrew HIPC domain)`),
  - `SM_INVALID_CLIENT` (`mod = 21, desc = 2`), `SM_ALREADY_REGISTERED` (`mod = 21, desc = 4`), `SM_INVALID_SERVICE_NAME` (`mod = 21, desc = 6`), `SM_NOT_REGISTERED` (`mod = 21, desc = 7`) (`verificado Vibeden/src/core/hle/service/sm/sm.cpp:25-28`).

---

## 2. Wire Format HOS IPC (CMIF + TIPC)

Tamanho fixo do buffer IPC na TLS: `pub const IPC_BUFFER_SIZE: usize = 0x100;` (64 palavras `u32` LE; `verificado Vibeden/src/core/hle/ipc.h:17`; `hipótese (2ª fonte externa: libnx armGetTls() = 0x100 bytes)`).

### 2.1 `CommandHeader` (palavras 0–1, 8 bytes)

Verificado em `Vibeden/src/core/hle/ipc.h:38-88`; 2ª fonte `hipótese (libnx hipc.h HipcMetadata)`:

- **Word 0 (`u32` LE):**
  - `[0..16)` `type`: `CommandType`: `Invalid(0)`, `LegacyRequest(1)`, `Close(2)`, `LegacyControl(3)`, `Request(4)`, `Control(5)`, `RequestWithContext(6)`, `ControlWithContext(7)`, `TipcClose(15)`, `Tipc(u16)` para `raw >= 16` (`tipc_cmd_id = raw - 16`). Valores `8..=14` falham fechado (`WireError::UnknownCommandType`).
  - `[16..20)` `num_buf_x: u8`, `[20..24)` `num_buf_a: u8`, `[24..28)` `num_buf_b: u8`, `[28..32)` `num_buf_w: u8` (`0..=15` cada).
  - **`num_buf_w > 0` falha fechado na Fase 1** (`WireError::UnsupportedDescriptorW` → `ResultCode::HIPC_NOT_SUPPORTED`) e incrementa contador `unsupported_w_descriptors`.
- **Word 1 (`u32` LE):**
  - `[0..10)` `data_words: u16` (palavras `u32` da seção raw);
  - `[10..14)` `c_descriptor_flags`: `BufferCFlags`:
    - `0` → `Disabled` (0 descritores C),
    - `1` → `Inlined` (**rejeitado fail-closed na Fase 1**: `WireError::UnsupportedInlineBufferC` → `ResultCode::HIPC_NOT_SUPPORTED`, incrementa contador `unsupported_inline_c_buffers`),
    - `2` → `Single` (1 descritor C em `buffer_c_offset_word`),
    - `3..=15` → `Multi(flags - 2)` (`1..=13` descritores C em `buffer_c_offset_word`; `verificado Vibeden/src/core/hle/service/hle_ipc.cpp:234-251`);
  - `[14..31)` reservado (ignorado na leitura; escrito `0` na resposta); `[31]` `enable_handle_descriptor: bool`.

### 2.2 `HandleDescriptor` (se `enable_handle_descriptor == true`)

Verificado em `Vibeden/src/core/hle/ipc.h:90-96` e `hle_ipc.cpp:156-176`; 2ª fonte `hipótese (libnx hipc.h)`:

- **Header (1 word):** `[0]` `send_pid: bool`, `[1..5)` `num_copy_handles: u8`, `[5..9)` `num_move_handles: u8`, `[9..32)` reservado.
- Se `send_pid`: 2 words (`u64` LE) reservadas no buffer; no envio o kernel substitui pelo `kernel.process_id()` real do chamador (nunca confiar no valor escrito pelo guest).
- Seguido de `num_copy_handles` × `u32` LE e `num_move_handles` × `u32` LE.

### 2.3 Descritores de Buffer (`X`, `A`, `B`, `W`, `C`) e Separação Alinhado vs Não-Alinhado

Ordem estrita após `HandleDescriptor`: `X` → `A` → `B` → `W` → `raw_data[data_words]` → `C` (`verificado Vibeden/src/core/hle/service/hle_ipc.cpp:178-192, 230-251`).

- **Fast-path sem corpo para `Close` (`2`) e `TipcClose` (`15`):** tanto em `preparse_descriptors` quanto no parse completo, `CommandType::Close (2)` e `CommandType::TipcClose (15)` fazem curto-circuito **antes** de `HandleDescriptor`, descritores de buffer e **antes** do alinhamento de 16 B (`verificado Vibeden/src/core/hle/service/hle_ipc.cpp:150-152`, que precede `:195`). Exigem zero descritores (`num_buf_{x,a,b,w} == 0`, `c_descriptor_flags == Disabled`, `!enable_handle_descriptor`) e `data_words == 0` (falhando fechado com `HIPC_INVALID_MESSAGE` se malformados).
- **Separação explícita de cursores (demais comandos):**
  - `raw_section_unaligned_word`: offset (em words `u32`) imediatamente após os descritores `W`.
  - `buffer_c_offset_word = raw_section_unaligned_word.checked_add(usize::from(data_words))` — obrigatoriamente `<= 64`, e `buffer_c_offset_word.checked_add(c_count * 2) <= Some(64)`.
  - `raw_section_aligned_word`: em **CMIF**, `(raw_section_unaligned_word + 3) & !3` (alinhamento de 16 B a partir do início do TLS); em **TIPC**, igual a `raw_section_unaligned_word`. Obrigatoriamente `raw_section_aligned_word <= buffer_c_offset_word`.
- **`BufferDescriptorX` (2 words = 8 B; `verificado Vibeden/src/core/hle/ipc.h:98-126`):**
  - `w0`: `[0..6)` `counter[0..6]`, `[6..9)` `addr[36..39]`, `[9..12)` `counter[9..12]`, `[12..16)` `addr[32..36]`, `[16..32)` `size` (`u16`). `w1`: `addr[0..32]`.
  - 39-bit `addr = u64::from(w1) | (u64::from((w0 >> 12) & 0xF) << 32) | (u64::from((w0 >> 6) & 0x7) << 36)`.
- **`BufferDescriptorABW` (3 words = 12 B; `verificado Vibeden/src/core/hle/ipc.h:128-152`):**
  - `w0`: `size[0..32]`; `w1`: `addr[0..32]`; `w2`: `[0..2)` `flags`, `[2..5)` `addr[36..39]`, `[24..28)` `size[32..36]`, `[28..32)` `addr[32..36]`.
  - 39-bit `addr = u64::from(w1) | (u64::from((w2 >> 28) & 0xF) << 32) | (u64::from((w2 >> 2) & 0x7) << 36)`; 36-bit `size = u64::from(w0) | (u64::from((w2 >> 24) & 0xF) << 32)`.
- **`BufferDescriptorC` (2 words = 8 B; `verificado Vibeden/src/core/hle/ipc.h:154-172`):**
  - `w0`: `addr[0..32]`; `w1`: `[0..16)` `addr[32..48]`, `[16..32)` `size` (`u16`). Validado contra `HOS_VA_LIMIT_39`.

### 2.4 Enquadramento CMIF vs TIPC

| Aspecto | CMIF (`!is_tipc`) | TIPC (`cmd_type >= 16`) |
| --- | --- | --- |
| Início do cabeçalho/payload | `raw_section_aligned_word` (16 B; `verificado hle_ipc.cpp:193-195`). | `raw_section_unaligned_word` (sem padding; `verificado hle_ipc.cpp:193`, `ipc_helpers.h:102, 315-319`). |
| Domínio | Presente em `Request`/`RequestWithContext` quando sessão é domínio; **ausente** em `Control` (`verificado hle_ipc.cpp:197-205`). | Inexistente em TIPC (`hipótese (libnx tipc.h)`). |
| Cabeçalho de entrada | `CmifInHeader` (16 B): `"SFCI"` (`0x4943_4653` LE), `version: u32`, `cmd_id: u32`, `token: u32` (ausente em `CloseVirtualHandle`; `verificado hle_ipc.cpp:212-227`). | Nenhum; `tipc_cmd_id = u32::from(raw_type - 16)` (`verificado hle_ipc.h:214-217`). |
| Cabeçalho de saída e `data_words` | `CmifOutHeader` (16 B): `"SFCO"` (`0x4F43_4653` LE), `version: 0`, `result: u32`, `token: 0` (`verificado ipc_helpers.h:110-112, 224-228`). `data_words` na resposta inclui o orçamento obrigatório de **4 words (16 B) de padding** (dividido entre pré- e pós-alinhamento) + `DomainOutHeader` (se domínio) + `SFCO` (4 words) + `raw_out` (arredondado para words) + `num_out_objects` (`verificado ipc_helpers.h:64-85`). | Nenhum; `Word 0` é `ResultCode` (`u32` LE), seguido imediatamente de `raw_out` (`data_words = 1 + ceil(raw_out.len() / 4)`; `verificado ipc_helpers.h:66, 81-83, 102`; `hipótese (libnx tipc.h)`). |
| `Close` | `CommandType::Close (2)` — sem corpo. | `CommandType::TipcClose (15)` — sem corpo (`verificado ipc.h:47, 78-86`). |

**`CmifDomainInHeader` (16 B; `verificado Vibeden/src/core/hle/ipc.h:180-207`):**
- `w0`: `[0..8)` `command` (`1 = SendMessage`, `2 = CloseVirtualHandle`), `[8..16)` `input_object_count`, `[16..32)` `data_payload_size` (bytes, inclui `CmifInHeader` + payload). `w1`: `object_id: u32` (1-based; `0` inválido). `w2..w3`: reservado.
- Em `SendMessage`, valida `data_payload_size >= 16` (cabe `CmifInHeader`) e `(raw_section_aligned_word * 4) + 16 + data_payload_size + (input_object_count * 4) <= buffer_c_offset_word * 4`.
- **`CmifDomainOutHeader` (16 B):** `w0 = num_out_objects: u32`, `w1..w3 = 0`; IDs de saída (`num_out_objects` × `u32` LE) seguem `raw_out` (`verificado hle_ipc.cpp:300-310`).

**Comandos `Control` (`Control = 5`, `ControlWithContext = 7`, `LegacyControl = 3`; `verificado Vibeden/src/core/hle/service/sm/sm_controller.cpp:21-125`):**
- `0 = ConvertCurrentObjectToDomain`: falha fechado com `HIPC_DOMAIN_ALREADY_CONVERTED` se já for domínio; cria `DomainId` com `object_id = 1` apontando para o `HandlerId` atual; retorna `SUCCESS` + `u32(1)`.
- `1 = CopyFromCurrentDomain`: recebe `object_id: u32`, consulta `HandlerId` no `DomainTable`, incrementa `refcount` do `HandlerId`, cria nova `KClientSession` (`SessionMode::Plain(handler_id)`) e retorna como `MoveHandle`.
- `2 = CloneCurrentObject` / `4 = CloneCurrentObjectEx`: cria nova `KClientSession` compartilhando o mesmo `SessionMode::Plain(handler_id)` ou `SessionMode::Domain(domain_id)` (incrementando o `refcount` correspondente) e retorna como `MoveHandle`.
- `3 = QueryPointerBufferSize`: retorna `SUCCESS` + `u16` (`handler.pointer_buffer_size()`, padrão `0x500`, teto `u16::MAX`).

**`Close` (`2`) e `TipcClose` (`15`):** após o fast-path sem corpo (§2.3), marcam `KClientSession::closed = true`, executam `reclaim_session(kernel, session)` uma única vez (idempotente se `svcCloseHandle` vier em seguida, sem chamar `on_close` duas vezes), e devolvem `PreparedIpcWriteback { tls_out: None, svc_result: ResultCode::KERNEL_SESSION_CLOSED, .. }` — sem tocar o buffer TLS do guest e mantendo o handle na `KHandleTable` até `svcCloseHandle`.

---

## 3. Arenas Refcounted, Objetos de Domínio e Traits (`R2-B` & `R2-C`)

### 3.1 Arenas Refcounted em `IpcRouter` (Semântica de Posse de `Clone` e `CopyFromCurrentDomain`)

Para evitar aliasing ou `on_close` prematuro em `CloneCurrentObject`/`Ex` e `CopyFromCurrentDomain`, `IpcRouter` possui duas arenas geracionais limitadas (`SlotMap` de `viberden-types`):
- `handlers: SlotMap<HandlerDomain, RefCountedHandler>` (`MAX_IPC_HANDLERS = 1024`), onde `RefCountedHandler { refcount: u32, handler: Box<dyn ServiceHandler> }`, indexada por `HandlerId = Handle<HandlerDomain>`.
- `domains: SlotMap<IpcDomainDomain, RefCountedDomain>` (`MAX_IPC_DOMAINS = 256`), onde `RefCountedDomain { refcount: u32, table: DomainTable }` e `DomainTable` armazena `Vec<Option<HandlerId>>` (`MAX_DOMAIN_OBJECTS_PER_SESSION = 256`, 1-based `DomainObjectId(NonZeroU32)`), indexada por `DomainId = Handle<IpcDomainDomain>`.
- `sessions: BTreeMap<KernelObjectHandle, SessionMode>`, onde `SessionMode::Plain(HandlerId) | SessionMode::Domain(DomainId)`.
- **Regra de coleta única:** decrementar `HandlerId` só invoca `handler.on_close(&mut ctx)` e remove o slot quando `refcount` vai a `0`. Decrementar `DomainId` só percorre `DomainTable` decrementando cada `HandlerId` vivo (e chamando `on_close` nos que zerarem) quando `domains[d].refcount` vai a `0`.

### 3.2 Traits para `R2-B` (`ServiceHandler`, `IpcContext`, `OutObject`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ServiceCmdStatus { Implemented, StubOk, Unimplemented }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServiceCmdMeta {
    pub cmd_id: u32,
    pub name: &'static str,
    pub status: ServiceCmdStatus,
}

pub struct IpcRequest<'a> {
    pub is_tipc: bool,
    pub cmd_id: u32,
    pub caller_pid: Option<u64>,
    pub raw_in: &'a [u8],
    pub buffers_x: &'a [Vec<u8>],
    pub buffers_a: &'a [Vec<u8>],
    pub buffer_b_lens: &'a [usize],
    pub buffer_c_lens: &'a [usize],
    /// Resolvidos pelo dispatcher via `KHandleTable::resolve` antes de chamar o handler
    /// (suporta `PSEUDO_HANDLE_CURRENT_PROCESS = 0xFFFF_8001` usado em `OpenApplicationProxy`;
    /// qualquer handle inválido/obsoleto falha fechado com `KERNEL_INVALID_HANDLE` antes do handler,
    /// preservando a semântica de refcount do kernel).
    pub copy_handles: &'a [ResolvedHandle],
    pub move_handles: &'a [u32],
    pub domain_in_objects: &'a [u32],
}

pub enum OutObject {
    CopyHandle(KernelObjectHandle),
    /// `None` codifica handle nulo (`0`) — obrigatório em erro TIPC de `sm::GetService`.
    MoveHandle(Option<KernelObjectHandle>),
    /// Nova interface HLE: vira `DomainObjectId` em sessão domínio ou nova `KClientSession`.
    Interface(Box<dyn ServiceHandler>),
}

pub struct IpcResponse {
    pub result: ResultCode,
    pub raw_out: Vec<u8>,
    pub out_buffers_b: Vec<(usize, Vec<u8>)>,
    pub out_buffers_c: Vec<(usize, Vec<u8>)>,
    pub out_objects: Vec<OutObject>,
    pub always_move_handles: bool,
}

pub trait ServiceHandler: Send {
    fn service_name(&self) -> &'static str;
    fn interface_name(&self) -> &'static str;
    fn command_table(&self) -> &'static [ServiceCmdMeta];
    fn supports_tipc(&self) -> bool { false }
    fn pointer_buffer_size(&self) -> u16 { 0x500 }
    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse;
    /// Invocado exatamente uma vez quando `HandlerId::refcount` atinge 0
    /// (`CloseVirtualHandle`, `Close`/`TipcClose`, `reclaim_session` ou rollback do passo 3).
    fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {}
}
```

**Métodos exatos de `IpcContext<'_>` (expostos aos serviços `R2-B`):**
- `create_event(&mut self, signaled: bool) -> Result<KernelObjectHandle, ResultCode>`
- `create_shared_memory(&mut self, shm: KSharedMemory) -> Result<KernelObjectHandle, ResultCode>`
- `record_stub_ok(&mut self, interface: &'static str, cmd_id: u32)`
- `record_unimplemented(&mut self, interface: &'static str, cmd_id: u32, req: &IpcRequest<'_>)`
- `system_tick(&self) -> u64`
- `platform(&self) -> PlatformFacts`
- `sd_fs(&mut self) -> &mut dyn VirtualSdFs`
- `hid_shared_memory_paddr(&self) -> Option<GuestPAddr>`
- `time_shared_memory_paddr(&self) -> Option<GuestPAddr>`

**`ServiceRegistry`:** mapa `BTreeMap<String, Box<dyn Fn() -> Box<dyn ServiceHandler> + Send>>` (caminho frio; zero globais mutáveis, todo estado vive sob `Session`, §3).

### 3.3 Trait `IpcBridge` (Costura `R2-A ↔ R2-C`)

```rust
pub trait IpcBridge {
    /// Recebe `hle_mem` vinculado exclusivamente a `WriterId::HleService(0)` — NUNCA o
    /// adaptador da CPU (`HostCpuMemoryAdapter` / `WriterId::CpuCore`).
    fn execute_sync_request(
        &mut self,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        tls_va: GuestVAddr,
        session: KernelObjectHandle,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) -> ResultCode;
    fn attach_port_session(&mut self, session: KernelObjectHandle, port_name: &str);
    fn reclaim_session(&mut self, kernel: &mut KernelState, session: KernelObjectHandle);
    fn gaps(&self) -> &ServiceGapReport;
    fn gaps_mut(&mut self) -> &mut ServiceGapReport;
}
```

`IpcRouter` implementa `IpcBridge` e é o **dono único** de `ServiceGapReport`, expondo também `record_unimplemented_svc(&mut self, imm: u8)` (`ServiceGapKind::UnknownSvc`) e `mark_last_causal(&mut self)` (além de `gaps()`/`gaps_mut()`).

---

## 4. `ServiceGapReport` (`docs/architecture.md §14.1`)

Estrutura pura em `ipc/gap_report.rs`, dona de um mapa deduplicado limitado (`MAX_GAP_ENTRIES = 256`, `overflow_count: u64`):

- **Chave:** `ServiceGapKey { service_name: String, cmd_id: u32, gap_kind: ServiceGapKind }` com `ServiceGapKind::{MissingService, UnimplementedCommand, StubOkCommand, UnknownSvc, UnknownNvdrvIoctl}`.
- **Entrada (`ServiceGapEntry`):**
  - `catalog_name: Option<&'static str>` — consultado em `viberden_hw_spec::hos_catalog` (costura **R2-D**): usa `lookup_command(interface_name, cmd_id)` quando há `ServiceHandler::interface_name()`, e `lookup_service_command(service_name, cmd_id)` quando só o nome do serviço é conhecido (ex.: `MissingService`).
  - `wire_summary: Option<IpcWireSummary>`: `is_tipc`, `raw_bytes_len: u16`, `buf_x/a/b/w/c_count: u8`, `copy_handle_count: u8`, `move_handle_count: u8`, `payload_sample: [u8; 32]`, `payload_sample_len: u8`.
  - `hit_count: u64`, `first_seq: u64`, `last_seq: u64`, `triggered_fault_or_break: bool`.
- **Causalidade e `LogBudget`:** `last_recorded_key: Option<ServiceGapKey>` é marcado por `mark_last_causal()` quando `R2-C` observa `SvcEffect::BreakTriggered(_)`, fault ou saída anormal logo após o gap (e limpo em chamada IPC bem-sucedida). `ranked_entries()` ordena por `triggered_fault_or_break DESC, hit_count DESC, first_seq ASC`. `record(...) -> bool` segue `LogBudget` (primeiras 8 ocorrências, depois potências de 2).

---

## 5. Porta Nomeada `"sm:"` (`nn::sm::detail::IUserInterface`) — CMIF + TIPC

Registrada via `kernel.register_named_port("sm:", 64)` (`verificado Vibeden/src/core/hle/service/sm/sm.cpp:266`). Ao receber `SvcEffect::SessionConnected { session, port_name: "sm:" }`, `IpcRouter::attach_port_session` instancia `SmUserInterface { initialized: false }` para aquela sessão.

**Decodificação de nome de serviço (8 bytes, `u64` LE; `verificado sm.cpp:48-54, 162-171`; 2ª fonte `hipótese (libnx smEncodeName)`):** lê 8 bytes exatos, corta no primeiro `0x00`, exige não vazio, `<= 8` bytes, ASCII imprimível (`0x21..=0x7E`) e bytes `0x00` após o primeiro NUL; caso contrário `SM_INVALID_SERVICE_NAME`.

| `cmd_id` | CMIF | TIPC (`16 + id`) | Semântica e nuances ABI |
| --- | --- | --- | --- |
| `0` | `Initialize` | `RegisterClient` | Exige `caller_pid.is_some()` (`send_pid == true` no `HandleDescriptor`, sem bypass de PID 0); marca `initialized = true`; retorna `SUCCESS`. |
| `1` | `GetService` | `GetService` | Exige `initialized == true` (`SM_INVALID_CLIENT`). Valida nome e consulta `ServiceRegistry`. Ausente: registra `MissingService` no `ServiceGapReport` e retorna `SM_NOT_REGISTERED` (sem deferimento infinito). Presente: cria `KClientSession` + `SessionMode::Plain(handler_id)` e retorna `OutObject::MoveHandle(Some(sess_h))` (`always_move_handles = true`). **Nuance TIPC (`verificado sm.cpp:149-160`):** em TIPC a resposta inclui sempre `OutObject::MoveHandle(None)` (handle `0`) em erro; em CMIF o move handle só vai em sucesso. |
| `2` | `RegisterService` | `RegisterService` | **Ordem distinta (`verificado sm.cpp:206-224`):** CMIF `(name, is_light: u32, max_sessions: u32)`; TIPC `(name, max_sessions: u32, is_light: u32)`. Falha fechado em duplicata (`SM_ALREADY_REGISTERED`). |
| `3` | `UnregisterService` | `UnregisterService` | Valida nome; remove se existir ou retorna `SM_NOT_REGISTERED`. |
| `4` | `DetachClient` | `DetachClient` | Marca `initialized = false`; retorna `SUCCESS`. |

---

## 6. Protocolo Lock-Free de RAM do Guest (Costura `R2-A ↔ R2-C`)

Invariante `[B2]` (`crates/viberden-hos/src/svc.rs:5-7`): **`KernelLock` NUNCA é mantida durante `GuestMemoryAccess`** (`verificado crates/viberden-memory-model/src/guest_access.rs:260-275`). `IpcRouter::execute_sync_request` recebe o guard de memória HLE dedicado (`hle_mem: &mut dyn GuestMemoryAccess`, vinculado a `WriterId::HleService(0)` — **nunca** o `HostCpuMemoryAdapter` da CPU vinculado a `WriterId::CpuCore`) e `tls_va` vindo do `ThreadExecState` da `R2-C`, executando em 3 passos (também expostos como `step1_precopy` / `step2_dispatch` / `step3_writeback_or_rollback`):

1. **Passo 1 — Pré-cópia fora de `KernelLock`:**
   - `KernelState::dispatch_svc(SendSyncRequest)` valida o handle sob `KernelLock`, retorna `SvcEffect::IpcSendSyncRequest { session, port_name }` e solta `KernelLock`.
   - Fora de `KernelLock`, lê 256 B em `tls_va` via `hle_mem.read_bytes(tls_va, &mut tls_in)`, chama `wire::preparse_descriptors(&tls_in)` — com curto-circuito imediato sem corpo para `Close (2)` / `TipcClose (15)` **antes** de alinhamento de 16 B (§2.3); para os demais comandos valida `raw_section_unaligned_word + data_words <= 64`, `num_buf_w == 0`, `c_flags != Inlined`, `MAX_BUFFER_COPY_BYTES` — e copia cada buffer `X` e `A` (`size > 0`) via `hle_mem.read_bytes` (incrementando `ipc_buffer_allocs`). Falha em qualquer leitura retorna `ResultCode::KERNEL_INVALID_ADDRESS` sem readquirir `KernelLock`.
2. **Passo 2 — Despacho puro sob `KernelLock` (zero acesso a RAM do guest):**
   - Adquire `KernelLock`; valida sessão aberta, aplica o mesmo fast-path de `Close`/`TipcClose` ou faz parse completo (CMIF/Domain/Control/TIPC), resolve todos os `copy_handles` via `KHandleTable::resolve` (falhando fechado com `KERNEL_INVALID_HANDLE` antes de chamar o handler), despacha `ServiceHandler`/`Control`/`Close`, e constrói:
     `PreparedIpcWriteback { tls_out: Option<[u8; 256]>, out_buffers_b, out_buffers_c, created_guest_handles: Vec<GuestHandle>, created_domain_objects: Vec<(KernelObjectHandle, DomainObjectId)>, svc_result: ResultCode }`.
   - **Solta `KernelLock`.**
3. **Passo 3 — Escrita fora de `KernelLock` + Rollback completo em falha:**
   - Se `tls_out` for `None` (`Close`/`TipcClose`), retorna `svc_result` (`KERNEL_SESSION_CLOSED`) sem tocar a TLS.
   - Caso contrário, grava `out_buffers_b`, `out_buffers_c` e `tls_out` via `hle_mem.write_bytes(addr, WriterId::HleService(0), &bytes)` (caminho atômico `[B4]`, nunca indexando vetor de núcleos CPU).
   - **Se qualquer `write_bytes` falhar (`GuestAccessError`):** readquire `KernelLock` brevemente para:
     1. chamar `let dead_sessions = kernel.close_ipc_handles_rollback(&created_guest_handles);` e chamar `self.reclaim_session(kernel, s)` para cada `s` em `dead_sessions` (cobrindo múltiplas `KClientSession` criadas na mesma chamada);
     2. para cada `(sess_h, dom_obj_id)` em `created_domain_objects`, remover `dom_obj_id` da `DomainTable` correspondente, decrementar o refcount do `HandlerId` e invocar `handler.on_close(&mut ctx)` + drop se `refcount == 0`;
     3. retornar `ResultCode::KERNEL_INVALID_ADDRESS` em `W0`.

**Delimitação cooperativa da Fase 1 e dívida medida (`PRINCIPLES.md` / §8.5):** na Fase 1 (`nxdiag.nro`), o loop de execução é cooperativo single-threaded; qualquer backend `HostSdFs` baseado em `std::fs` deve ser mantido separado antes de introduzir concorrência multithread de host (sem segurar `KernelLock` durante I/O). `IpcRouter` contabiliza `ipc_buffer_allocs: u64` para medir alocações de `Vec<u8>` em `IpcRequest`/`IpcResponse` e orientar a migração para arena reutilizável e desvirtualização de `dyn GuestMemoryAccess` na Fase 2.

---

## 7. Modos de Falha, Guardas e Plano de Testes / Mutação

### 7.1 Limites Fechados (Fail-Closed)

| Constante | Valor | Comportamento ao exceder |
| --- | --- | --- |
| `IPC_BUFFER_SIZE` | `0x100` (256 B / 64 words) | `WireError::RawDataOutOfBounds` → `HIPC_INVALID_MESSAGE` |
| `MAX_BUFFER_COPY_BYTES` | `16 MiB` / desc (`32 MiB` total) | Rejeita antes de alocar → `KERNEL_OUT_OF_MEMORY` + contador |
| `MAX_IPC_HANDLERS` / `MAX_IPC_DOMAINS` | `1024` / `256` | `KERNEL_OUT_OF_RESOURCE` |
| `MAX_DOMAIN_OBJECTS_PER_SESSION` | `256` | `KERNEL_OUT_OF_RESOURCE` |
| `MAX_GAP_ENTRIES` | `256` | `overflow_count.saturating_add(1)` |
| `DEFAULT_POINTER_BUFFER_SIZE` | `0x500` (teto `u16::MAX`) | Nunca trunca silenciosamente |

### 7.2 Plano de Testes (`cargo test` puro) e Alvos de Mutação (`cargo-mutants`)

1. **Wire format (`ipc/wire.rs`):** reconstrução 39-bit addr / 36-bit size (`X`, `ABW`, `C`); separação `raw_section_unaligned_word` vs `raw_section_aligned_word` em offsets mod 4 ∈ `{0,1,2,3}` (verificando que `buffer_c_offset_word` usa o **não-alinhado**); `BufferCFlags` (`Disabled`, `Single`, `Multi(3..=15)`); rejeição fail-closed + contadores para `num_buf_w > 0` e `BufferCFlags::Inlined (1)`; CMIF `data_words` com 4 words de padding e validação `data_payload_size >= 16` em `SendMessage`; TIPC (`16 + id`, sem `SFCI`/`SFCO`, resultado em word 0); negativos/fuzz (`data_words = 65..=1023`, `CommandType 8..=14`, `SFCI` corrompido) com zero panics.
2. **Arenas refcounted, domínio e ciclo de vida (`ipc/domain.rs`, `ipc/mod.rs`):**
   - `ConvertCurrentObjectToDomain` (`id = 1`; segunda chamada → `HIPC_DOMAIN_ALREADY_CONVERTED`), `SendMessage`, `CloseVirtualHandle` (chama `on_close` quando `refcount == 0`, uso posterior falha fechado), teto `MAX_DOMAIN_OBJECTS_PER_SESSION`;
   - `CloneCurrentObject`/`Ex` + fechamento da sessão original: clone permanece ativo e `on_close` dispara **apenas** quando o último clone fecha;
   - `CopyFromCurrentDomain` + `CloseVirtualHandle` no domínio original: sessão copiada permanece ativa e `on_close` dispara apenas quando ambos fecham;
   - `Close` (`[2, 0]`) e `TipcClose` (`[15, 0]`): curto-circuito sem corpo antes do alinhamento de 16 B, `tls_out == None` (TLS intacta), `svc_result == KERNEL_SESSION_CLOSED`, `on_close` chamado exatamente uma vez e `svcCloseHandle` subsequente idempotente (sem duplo `on_close`); rejeição fail-closed se `[2, 0]`/`[15, 0]` trouxer descritores ou `data_words > 0`;
   - Resolução de `copy_handles` no dispatcher: `PSEUDO_HANDLE_CURRENT_PROCESS` (`0xFFFF_8001`) entregue como `ResolvedHandle::CurrentProcess`, e handle inválido/obsoleto devolvendo `KERNEL_INVALID_HANDLE` antes de invocar o `ServiceHandler`.
3. **`sm:` CMIF e TIPC (`ipc/sm.rs`):** `SessionConnected` anexando `"sm:"`; `Initialize`/`RegisterClient` exigindo `send_pid == true`; `GetService` antes de inicializar (`SM_INVALID_CLIENT`), sucesso CMIF/TIPC, ausente (`SM_NOT_REGISTERED` + `MissingService` + handle `0` em TIPC e sem handle em CMIF); validação estrita de nome 8 B; ordem distinta de `RegisterService` entre CMIF e TIPC.
4. **`ServiceGapReport` (`ipc/gap_report.rs`):** deduplicação, teto `256` + `overflow_count`, consulta `hos_catalog::lookup_command` (por `interface_name`) e `lookup_service_command` (por `service_name`), `record_unimplemented_svc`, `LogBudget` e `mark_last_causal` promovendo ao topo de `ranked_entries()`.
5. **Handoff lock-free (`IpcBridge` / `R2-A ↔ R2-C`):** mock de `GuestMemoryAccess` cobrindo sucesso `A`/`X`/`B`/`C`, falha em leitura `A` (estado do kernel intacto), e falha em escrita `B` ou `tls_out` verificando rollback atômico de **múltiplas `KClientSession`** (`close_ipc_handles_rollback` + `reclaim_session`) **e** de `created_domain_objects` (remoção da `DomainTable` + `on_close` quando `refcount == 0`).
6. **Alvos prioritários de `cargo-mutants`:** máscaras/shifts `X`/`ABW`/`C`, `raw_section_unaligned_word` vs `aligned`, `flags - 2` de `BufferCFlags`, guarda `data_payload_size >= 16`, refcount decrement + `on_close` em `HandlerId`/`DomainId`, rollback de `created_domain_objects` + multi-sessão no passo 3, guarda `send_pid`/`initialized` em `sm:` e ordenação causal de `ServiceGapReport`.
