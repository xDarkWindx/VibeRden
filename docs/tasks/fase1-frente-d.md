# Fase 1 — Frente D (`viberden-hos`): Desenho da Rodada 1 e Lote `1.4.1a`

Arquivo descartável de desenho da Frente D (`feat/phase1-hos`, base `20ba3d7`).
Referências verificadas:
- `docs/tasks/fase1.md:10-17, 52`
- `docs/architecture.md:76-154, 168-226, 267-304, 369-390, 447-458, 637-662, 727-741, 1817-1857, 1900-1910`
- `crates/viberden-types/src/{handle.rs:42-80,164-282, addr.rs:14-433, cpu/mod.rs:15-27}`
- `crates/viberden-memory-model/src/{address_space.rs:31-73,190-226, guest_access.rs:62-302,328-340}`
- `crates/viberden-hw-spec/src/{platform.rs:20-275, hos_catalog.rs:1-4}`
- Referência HOS somente leitura (`Vibeden`): `src/core/hle/result.h:22-259`, `src/core/hle/kernel/svc_results.h:12-44`, `src/core/hle/kernel/svc_types.h:19-65,127-129,485-494,618-630`, `src/core/hle/kernel/k_handle_table.h:31-283`, `src/core/hle/kernel/k_address_space_info.cpp:21-67`, `src/core/hle/kernel/k_page_table_base.h:156-169`, `src/core/hle/kernel/k_page_table_base.cpp:1042-1141`, `src/core/hle/kernel/svc/svc_memory.cpp:114-122`.

---

## 1. Classificação de superfície

- **Classe:** `Contrato` (`docs/roles/orchestrator.md:15-21`).
- **Crate alvo:** `crates/viberden-hos/` — Camada 1 `pure`, `#![forbid(unsafe_code)]`, zero dependências `*-sys`/C/C++ (`docs/architecture.md:101,140`).
- **Dependências do crate (`1.4.1a1`–`1.4.1a2`):** `viberden-types`, `viberden-memory-model`, `viberden-hw-spec` (`viberden-policy` só entra quando consumido por `ServiceGapReport` / `LogBudget` em `1.4.1d`, evitando dependência sem uso).
- **Ilhas `unsafe`:** **zero** (`#![forbid(unsafe_code)]` no `src/lib.rs`).
- **Itens `pub` introduzidos no Lote `1.4.1a`:**
  - `result`: `ErrorModule`, `ResultCode` (com constantes `SUCCESS`, `KERNEL_*` e `from_raw`/`raw`/`module`/`description`/`is_success`/`is_error`).
  - `memory_types`: `AddressSpaceKind`, `MemoryState`, `MemoryPermission`, `MemoryAttribute`, `MemoryInfo` (`impl GuestPod`), `PageInfo` (`impl GuestPod`), `RegionBounds`.
  - `page_table`: `DEFAULT_MAX_VM_REGIONS`, `HOS_ASLR_START_39`, `HOS_VA_LIMIT_39`, `HOS_REGION_ALIGNMENT`, `PageTableConfig`, `PageTableError`, `PageTableStats`, `MapAliasOutcome`, `UnmapAliasOutcome`, `FreshMapOutcome`, `HeapResizeOutcome`, `VaTranslation`, `KPageTable`.
  - `handle_table`: `MAX_HANDLE_TABLE_SIZE`, `PSEUDO_HANDLE_CURRENT_THREAD`, `PSEUDO_HANDLE_CURRENT_PROCESS`, `INVALID_GUEST_HANDLE`, `GuestHandle`, `ResolvedHandle`, `HandleTableError`, `HandleTableStats`, `KHandleTable`.
- **Tipos cross-thread (`Send`/`Sync`):** todos os tipos de valor (`ResultCode`, `MemoryInfo`, `PageInfo`, `MemoryState`, `MemoryPermission`, `MemoryAttribute`, `GuestHandle`, `ResolvedHandle`, `PageTableStats`, `HandleTableStats`) são `Copy + Send + Sync` sem ponteiros crus. `KPageTable` compartilha apenas `MappingEpochClock` (`Arc<AtomicU64>`, já `Clone + Send + Sync` em `address_space.rs:195`). `KHandleTable` e `KPageTable` são `Send` (posse da `Session`) e não usam globais mutáveis nem interior mutability fora dos contadores diagnósticos atômicos.

---

## 2. Fatiamento da Rodada 1 (`1.4.1a1`–`1.4.1d`)

Cada sub-lote fica em **<= ~400 LOC de produção** (fora testes), com **1 efeito por commit**. A entrada de `crates/viberden-hos` em `[workspace].members` no `Cargo.toml` raiz e no `xtask` (`pure_crates`) ocorre na integração de **`1.4.1a1`** (posse exclusiva do Integrador F, já com testes reais para satisfazer `xtask/src/main.rs:279-291`).

| Sub-lote | Escopo (1 efeito lógico) | LOC prod est. | Dependências / Observações |
| --- | --- | --- | --- |
| **`1.4.1a1`** | Fundação `viberden-hos`: `ResultCode`, tipos HOS de memória (`AddressSpaceKind`, `MemoryState`, `MemoryPermission`, `MemoryAttribute`, `MemoryInfo`/`PageInfo` `impl GuestPod`, `RegionBounds`) e `KHandleTable` (32-bit `GuestHandle` ↔ `KernelObjectHandle` / `SlotMap`, capacidade fixa `1..=1024`, pseudo-handles `0xFFFF_8000`/`0xFFFF_8001`). | ~260 | Entra no workspace neste lote com testes unitários + `cargo-mutants`. |
| **`1.4.1a2`** | `KPageTable` e layout 39-bit A64 (recusa fail-closed 36-bit `[D3]` e 32-bit, separação `[B9]` `svcMapMemory`/`svcUnmapMemory` com `MemoryState::Stack` vs `KernelZeroKind`, `query_memory` com vão livre integral §14.1 item 6, `set_memory_permission`/`set_memory_attribute`, `resize_heap`, `translate_va`). | ~340 | Depende de `1.4.1a1`; testes unitários + `cargo-mutants` sobre `page_table.rs`. |
| **`1.4.1b`** | Loader NRO0 / MOD0 (`nxdiag.nro`, `amberlith.nro`) + parser mínimo de cabeçalho NPDM (incluindo ACI0/SAC e offset ACID `0x200` Switch 1 / `0x300` Switch 2) e NSO0 (base para `viberden-cli inspect`) + micro-fixtures sintéticos puros em Rust (§14.1 item 7, sem toolchain C). | ~360 | Usa `KPageTable` + `GuestMemoryAccess` (`KernelZeroKind::ProcessImageBssZero` no `.bss`). |
| **`1.4.1c`** | Objetos de kernel mínimos (`KThread`, `KEvent`, `KTransferMemory`, `KSharedMemory` armazenados em `SlotMap<KernelObjectDomain, KObject>`), escalonador determinístico 1-thread-por-núcleo (`docs/architecture.md:369-374`), arbitração de mutex de usuário (waiter-bit antes do release + handover via CAS, nunca store simples — §14.1 item 6) e SVCs centrais (`SetHeapSize`, `SetMemoryPermission`, `SetMemoryAttribute`, `MapMemory`, `UnmapMemory`, `QueryMemory`, `ExitProcess`, `CreateThread`, `StartThread`, `ExitThread`, `SleepThread`, `ArbitrateLock`, `ArbitrateUnlock`, `WaitSynchronization`, `CloseHandle`, `GetInfo` lendo `PlatformFacts`, `Break`, `OutputDebugString`, `ConnectToNamedPort`, `SendSyncRequest`). | ~400 (fatiar em `1.4.1c1` objetos/scheduler/mutex + `1.4.1c2` despacho de SVCs se passar de 400 LOC) | Handlers recebem `&mut KernelLockedState` por parâmetro, nunca tomam trava própria (`docs/architecture.md:452-454`). |
| **`1.4.1d`** | Parser/writer CMIF e TIPC + `sm:` service manager + tabela declarativa de comandos `(cmd_id, name, Implemented \| StubOk \| Unimplemented)` + `ServiceGapReport` deduplicado com marcador de causalidade em `svcBreak`/fault (§14.1 itens 1, 3) + histograma de SVCs/comandos (§14.1 item 8, §5.3). | ~360 | Popula ou referencia catálogo declarativo em `viberden-hw-spec/src/hos_catalog.rs` (coordenar com Integrador F; Frente E só toca `src/maxwell/`). |

---

## 3. Desenho detalhado dos Lotes `1.4.1a1` e `1.4.1a2`

### 3.1 Layout de módulos (`crates/viberden-hos/`)

```text
crates/viberden-hos/
  Cargo.toml              # deps (1.4.1a1–a2): viberden-types, viberden-memory-model, viberden-hw-spec
  src/
    lib.rs                # #![forbid(unsafe_code)], re-exports explícitos
    result.rs             # [1.4.1a1] ErrorModule, ResultCode (bit-packing [0..9) module, [9..22) desc)
    memory_types.rs       # [1.4.1a1] AddressSpaceKind, MemoryState, MemoryPermission, MemoryAttribute, MemoryInfo, PageInfo, RegionBounds
    handle_table.rs       # [1.4.1a1] GuestHandle, KHandleTable, HandleTableError, HandleTableStats
    page_table.rs         # [1.4.1a2] KPageTable, PageTableConfig, PageTableError, [B9] alias vs fresh map, QueryMemory
```

### 3.2 `result.rs` — Códigos de resultado HOS (`ResultCode`)

Layout verificado em `Vibeden/src/core/hle/result.h:221-255` e `svc_results.h:12-44`:
- `#[repr(transparent)] #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)] pub struct ResultCode(u32);`
- Bits `[0..9)` (`mask = 0x1FF`): `module: u16` (`0..=511`).
- Bits `[9..22)` (`mask = 0x1FFF`): `description: u16` (`0..=8191`).
- Bits `[22..32)`: reservados (`0`).
- `ErrorModule` (`#[repr(u16)]`): `Common = 0`, `Kernel = 1`, `Fs = 2`, `Os = 3`, `Loader = 9`, `Cmif = 10`, `Hipc = 11`, `Sm = 21`, `Tipc = 35`, `Vi = 114`, `Hid = 202` (extensível sem quebrar ABI numérica).
- Construtor verificado: `ResultCode::from_parts(module: u16, description: u16) -> Option<Self>` (rejeita `module > 0x1FF` ou `description > 0x1FFF` sem truncamento silencioso) e `const fn new_kernel(desc: u16) -> Self` para constantes de compilação:
  - `SUCCESS = 0`
  - `KERNEL_OUT_OF_SESSIONS` (1, 7), `KERNEL_INVALID_ARGUMENT` (1, 14), `KERNEL_NOT_IMPLEMENTED` (1, 33), `KERNEL_NO_SYNCHRONIZATION_OBJECT` (1, 57), `KERNEL_TERMINATION_REQUESTED` (1, 59), `KERNEL_INVALID_SIZE` (1, 101), `KERNEL_INVALID_ADDRESS` (1, 102), `KERNEL_OUT_OF_RESOURCE` (1, 103), `KERNEL_OUT_OF_MEMORY` (1, 104), `KERNEL_OUT_OF_HANDLES` (1, 105), `KERNEL_INVALID_CURRENT_MEMORY` (1, 106), `KERNEL_INVALID_NEW_MEMORY_PERMISSION` (1, 108), `KERNEL_INVALID_MEMORY_REGION` (1, 110), `KERNEL_INVALID_PRIORITY` (1, 112), `KERNEL_INVALID_CORE_ID` (1, 113), `KERNEL_INVALID_HANDLE` (1, 114), `KERNEL_INVALID_POINTER` (1, 115), `KERNEL_INVALID_COMBINATION` (1, 116), `KERNEL_TIMED_OUT` (1, 117), `KERNEL_CANCELLED` (1, 118), `KERNEL_OUT_OF_RANGE` (1, 119), `KERNEL_INVALID_ENUM_VALUE` (1, 120), `KERNEL_NOT_FOUND` (1, 121), `KERNEL_BUSY` (1, 122), `KERNEL_SESSION_CLOSED` (1, 123), `KERNEL_INVALID_STATE` (1, 125), `KERNEL_RESERVED_USED` (1, 126), `KERNEL_PORT_CLOSED` (1, 131), `KERNEL_LIMIT_REACHED` (1, 132), `KERNEL_OUT_OF_ADDRESS_SPACE` (1, 259).

### 3.3 `memory_types.rs` — Tipos exatos de memória Horizon

Verificados em `Vibeden/src/core/hle/kernel/svc_types.h:19-65,127-129,485-494,618-630`:

- **`AddressSpaceKind` (`[D3]`):**
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
  pub enum AddressSpaceKind {
      Bit32,              // CreateProcessFlag::AddressSpace32Bit (32-bit, recusado)
      Bit64Deprecated,    // CreateProcessFlag::AddressSpace64BitDeprecated (36-bit A64, recusado [D3])
      Bit32WithoutAlias,  // CreateProcessFlag::AddressSpace32BitWithoutAlias (32-bit, recusado)
      Bit64,              // CreateProcessFlag::AddressSpace64Bit (39-bit A64, único aceito na Fase 1)
  }
  ```
  - `AddressSpaceKind::from_create_process_flags(flags: u32) -> Option<Self>` decodifica `(flags >> 1) & 0x7` e rejeita valores `4..=7` como `None`.
- **`MemoryState` (`#[repr(u32)]`):** todos os 24 valores exatos `Free = 0x00` até `Insecure = 0x17`, com `from_raw(u32) -> Option<Self>` e predicados puros `const fn`: `can_reprotect(self)`, `can_change_attribute(self)`, `can_map_alias_source(self)`.
- **`MemoryPermission` (`#[repr(transparent)] pub struct MemoryPermission(u32)`):**
  - Constantes: `NONE = 0`, `READ = 1 << 0`, `WRITE = 1 << 1`, `EXECUTE = 1 << 2`, `READ_WRITE = READ | WRITE`, `READ_EXECUTE = READ | EXECUTE`, `DONT_CARE = 1 << 28`.
  - Validação HOS W^X: `is_valid_user_reprotect(self) -> bool` aceita apenas `{NONE, READ, READ_WRITE}` (rejeita `WRITE` sem `READ`, rejeita `EXECUTE` em `svcSetMemoryPermission`, rejeita `WRITE | EXECUTE` e bits desconhecidos → `KERNEL_INVALID_NEW_MEMORY_PERMISSION`).
- **`MemoryAttribute` (`#[repr(transparent)] pub struct MemoryAttribute(u32)`):**
  - Constantes: `NONE = 0`, `LOCKED = 1 << 0`, `IPC_LOCKED = 1 << 1`, `DEVICE_SHARED = 1 << 2`, `UNCACHED = 1 << 3`, `PERMISSION_LOCKED = 1 << 4`, `GPU_ACCESSIBLE = 1 << 5`.
  - Helpers `contains`, `with`, `without`, `has_unknown_bits`.
- **`MemoryInfo` + `impl GuestPod`:**
  - Campos: `pub base_address: GuestVAddr`, `pub size: ByteLen`, `pub state_raw: u32`, `pub attribute: MemoryAttribute`, `pub permission: MemoryPermission`, `pub ipc_count: u32`, `pub device_count: u32`.
  - Construtor tipado `MemoryInfo::new(base_address, size, state: MemoryState, attribute, permission, ipc_count, device_count) -> Self` (grava `state_raw = state as u32`) e acessor fail-closed `pub const fn state(self) -> Option<MemoryState>` (`MemoryState::from_raw(self.state_raw)`).
  - `GuestPod`: `SIZE = 40`, `ALIGN = 8` (layout exato AArch64: `u64` + `u64` + 5×`u32` + 4 bytes `padding = 0` em little-endian explícito, sem `transmute`). Armazenar `state_raw: u32` mantém `GuestPod::from_le_bytes` total para qualquer fatia de 40 bytes sem exigir variante nova em `GuestAccessError` nem fallback/pânico, enquanto `info.state()` valida `MemoryState` de forma fail-closed.
- **`PageInfo { pub flags: u32 }` + `impl GuestPod`:** `SIZE = 4`, `ALIGN = 4`.
- **`RegionBounds { pub start: GuestVAddr, pub size: ByteLen }`:** com `end() -> Option<GuestVAddr>`, `contains_addr(GuestVAddr) -> bool`, `contains_range(GuestVAddr, ByteLen) -> bool` usando `checked_add`.

### 3.4 `page_table.rs` — `KPageTable` (39-bit A64, `[D3]`, `[B9]`, `QueryMemory`)

Por que `KPageTable` não reutiliza `viberden_memory_model::AddressSpace<A>` diretamente: `AddressSpace<A>` sela `VirtualAddress` apenas para `GpuVAddr` e `DeviceAddr` (`address_space.rs:31-73`), enquanto `KPageTable` mantém metadados HOS por região (`MemoryState`, `MemoryPermission`, `MemoryAttribute`, `ipc_count`, `device_count`, `original_permission` para `svcMapMemory`/`svcUnmapMemory`, e os 5 sub-espaços HOS), compartilhando o **mesmo `MappingEpochClock`** da sessão (`address_space.rs:195-226`) para preservar o invariante de contador único de época (`docs/architecture.md:654-661`).

#### Constantes e configuração (`PageTableConfig`)
- `HOS_VA_BITS_39 = 39`, `HOS_VA_LIMIT_39 = 1 << 39` (`512 GiB`), `HOS_ASLR_START_39 = 128 MiB`, `HOS_REGION_ALIGNMENT = 2 MiB`, `DEFAULT_MAX_VM_REGIONS = 65_536`.
- `PageTableConfig`:
  - `address_space_kind: AddressSpaceKind`
  - `platform: PlatformFacts` (de `viberden-hw-spec`)
  - `dram_layout: DramLayout` (validado via `platform.application_memory_bytes(dram_layout)` — falha fechado se par inválido)
  - `code_range: RegionBounds` (não-vazio, alinhado a 4 KiB, dentro de `[HOS_ASLR_START_39, HOS_VA_LIMIT_39)`)
  - `max_regions: usize` (padrão `DEFAULT_MAX_VM_REGIONS`, recusa `0`)
- **`KPageTable::new(config, clock: MappingEpochClock) -> Result<Self, PageTableError>`:**
  1. Se `address_space_kind != AddressSpaceKind::Bit64` → retorna `Err(PageTableError::UnsupportedAddressSpace { kind, bits })` (`[D3]`: recusa explícita de 36-bit A64 `Bit64Deprecated` e de 32-bit, zero fallback silencioso para 39-bit).
  2. Resolve `application_memory_limit = config.platform.application_memory_bytes(config.dram_layout)` → falha fechado com `UnsupportedDramLayout` se `None`.
  3. Calcula tamanhos 39-bit conforme `Vibeden/src/core/hle/kernel/k_address_space_info.cpp:34-39, 58-66`:
     - `heap_region_size`: `clamp(align_up(min(dram_bytes, 32 GiB), 1 GiB), 8 GiB, 32 GiB)` (`8 GiB` em 4/6/8 GiB; `12 GiB` em 12 GiB).
     - `alias_region_size`: `min(heap_region_size * 8, 128 GiB)` (`64 GiB` em 4/6/8 GiB; `96 GiB` em 12 GiB).
     - `stack_region_size`: `2 GiB`.
     - `kernel_map_region_size`: `64 GiB`.
  4. Posiciona determinística e disjuntamente `alias_region`, `heap_region`, `stack_region`, `kernel_map_region` dentro de `[HOS_ASLR_START_39, HOS_VA_LIMIT_39)` alinhados a `2 MiB` sem colidir com `code_range`, verificando sobreposição com `checked_add`.
  5. Inicializa `regions: BTreeMap<u64, VmRegion>` vazio (toda a faixa `[0, 512 GiB)` começa implicitamente `Free`), `current_heap_size = ByteLen::ZERO`, `high_water_regions = 0`.

#### Representação interna e coalescência
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VmRegion {
    len: u64,
    paddr: GuestPAddr,
    state: MemoryState,
    permission: MemoryPermission,
    original_permission: MemoryPermission, // preservado enquanto LOCKED por svcMapMemory
    attribute: MemoryAttribute,
    ipc_count: u32,
    device_count: u32,
}
```
- **Invariante 1 (disjunção e alinhamento):** toda entrada em `regions` tem `start` e `len > 0` alinhados a `GUEST_PAGE_SIZE` (4 KiB), `start + len <= address_limit`, `paddr` alinhado a 4 KiB e `paddr + len` sem overflow. Nenhuma entrada com `MemoryState::Free` fica no mapa.
- **Invariante 2 (coalescência interna):** duas entradas adjacentes `[a, b)` e `[b, c)` coalescem no `BTreeMap` se e somente se têm `(state, permission, original_permission, attribute, ipc_count, device_count)` idênticos **E** `a.paddr + a.len == b.paddr` (lastro físico contíguo).
- **Invariante 3 (`query_memory(addr: GuestVAddr) -> (MemoryInfo, PageInfo)` — §14.1 item 6):**
  - Se `addr.get() >= self.address_limit`: devolve `MemoryInfo` com `base_address = GuestVAddr::new(self.address_limit)`, `size = ByteLen::new(0u64.wrapping_sub(self.address_limit))`, `state = MemoryState::Inaccessible`, `attribute = NONE`, `permission = NONE`, `ipc_count = 0`, `device_count = 0` e `PageInfo { flags: 0 }`.
  - Se `addr` cai numa região mapeada `[r_start, r_end)`: expande para a esquerda e para a direita sobre regiões adjacentes no `BTreeMap` que tenham `(state, attribute, permission, ipc_count, device_count)` idênticos (mesmo que `paddr` seja descontínuo, conforme ABI de `svcQueryMemory` do Horizon) e devolve o intervalo coalescido visível ao guest.
  - Se `addr` cai num vão não mapeado: encontra `gap_start = prev_region.end` (ou `0`) e `gap_end = next_region.start` (ou `self.address_limit`), devolvendo `MemoryInfo { base_address: gap_start, size: gap_end - gap_start, state: MemoryState::Free, attribute: NONE, permission: NONE, ipc_count: 0, device_count: 0 }` — **sempre o vão livre contíguo inteiro**, nunca uma única página de 4 KiB.

#### Separação `[B9]` provada em tempo de compilação
  - **Transições puras de mapeamento/permissão (ZERO `GuestMemoryAccess` na assinatura):**
  1. `map_memory_alias(&mut self, dst: GuestVAddr, src: GuestVAddr, size: ByteLen) -> Result<MapAliasOutcome, PageTableError>` (`Vibeden/src/core/hle/kernel/k_page_table_base.cpp:1042-1116`):
     - Valida alinhamento 4 KiB, `size > 0`, `dst` inteiro dentro de `alias_region` e atualmente 100% `Free`, `src` inteiro mapeado (pode cruzar múltiplos `VmRegion`s de mesmo `state` aliasável com `permission == MemoryPermission::READ_WRITE` e `attribute == MemoryAttribute::NONE`).
     - Valida capacidade `projected_len <= max_regions` **antes** de mutar estado (transação atômica).
     - Marca `src` com `attribute |= LOCKED`, `original_permission = permission`, `permission = NONE`, e insere `dst` com **`state = MemoryState::Stack` (`0x0B`)**, `permission = MemoryPermission::READ_WRITE`, `attribute = MemoryAttribute::NONE`, apontando para os **exatos mesmos `GuestPAddr` runs** de `src` (`k_page_table_base.cpp:1112-1115`).
     - Avança **apenas** `self.clock.advance()?`. Devolve `MapAliasOutcome { epoch, zeroed_bytes: ByteLen::ZERO }`.
  2. `unmap_memory_alias(&mut self, dst: GuestVAddr, src: GuestVAddr, size: ByteLen) -> Result<UnmapAliasOutcome, PageTableError>` (`k_page_table_base.cpp:1129-1141`):
     - Valida alinhamento 4 KiB, `size > 0`, `dst` inteiro em `alias_region` com **`state == MemoryState::Stack`** e `attribute == MemoryAttribute::NONE` (recusa `IPC_LOCKED | DEVICE_SHARED | LOCKED` etc.), `src` inteiro com `state.can_map_alias_source()`, `permission == NONE` e `attribute == LOCKED`, e que os runs físicos `(paddr, len)` de `dst` casam **exatamente** com os de `src` (rejeita unmap com `src` errado → `ResultCode::KERNEL_INVALID_MEMORY_REGION`).
     - Remove `dst`, restaura `src.permission = src.original_permission` e limpa `LOCKED`.
     - Avança **apenas** `self.clock.advance()?`. Devolve `UnmapAliasOutcome { epoch, zeroed_bytes: ByteLen::ZERO }`.
  3. `set_memory_permission(&mut self, addr: GuestVAddr, size: ByteLen, perm: MemoryPermission) -> Result<MappingEpoch, PageTableError>`:
     - Valida `perm.is_valid_user_reprotect()`, alinhamento, range mapeado com `state.can_reprotect()` e sem `PERMISSION_LOCKED`/`LOCKED`. Divide/coalesce e avança `MappingEpochClock`.
  4. `set_memory_attribute(&mut self, addr: GuestVAddr, size: ByteLen, mask: MemoryAttribute, value: MemoryAttribute) -> Result<MappingEpoch, PageTableError>` (`Vibeden/src/core/hle/kernel/svc/svc_memory.cpp:114-122`):
     - Valida `(value.raw() & !mask.raw()) == 0`, que `mask` contém apenas bits em `UNCACHED | PERMISSION_LOCKED`, e a regra unidirecional de `PERMISSION_LOCKED` (`(mask & PERMISSION_LOCKED) == (value & PERMISSION_LOCKED)` — só permite ativar, nunca limpar; qualquer violação retorna `KERNEL_INVALID_COMBINATION`). Valida `state.can_change_attribute()`, divide/coalesce e avança `MappingEpochClock`.
- **Obrigações reais de zero (`KernelZeroKind` obrigatório):**
  1. `map_fresh_pages(&mut self, va: GuestVAddr, paddr: GuestPAddr, len: ByteLen, state: MemoryState, perm: MemoryPermission, zero_kind: KernelZeroKind, writer: WriterId, mem: &mut impl GuestMemoryAccess) -> Result<FreshMapOutcome, PageTableError>`:
     - Valida alinhamento, range `Free`, capacidade e não-overflow; aplica mapeamento, avança `MappingEpochClock` e invoca `mem.kernel_zero_range(va, len, writer, zero_kind)`. Se `kernel_zero_range` falhar, **reverte** o mapeamento antes de retornar `Err(PageTableError::GuestAccess(err))` (sem região parcialmente inicializada).
  2. `resize_heap(&mut self, new_size: ByteLen, alloc_paddr: impl FnOnce(ByteLen) -> Option<GuestPAddr>, writer: WriterId, mem: &mut impl GuestMemoryAccess) -> Result<HeapResizeOutcome, PageTableError>`:
     - Valida múltiplo de `2 MiB` (`HOS_REGION_ALIGNMENT`) e `new_size <= heap_region.size` e `new_size <= application_memory_limit` (ou `KERNEL_OUT_OF_MEMORY` / `KERNEL_INVALID_SIZE`).
     - **Crescimento (`new_size > current_heap_size`):** delega a `map_fresh_pages(delta_va, paddr, delta_len, MemoryState::Normal, MemoryPermission::READ_WRITE, KernelZeroKind::HeapGrowthZero, writer, mem)` e só atualiza `current_heap_size = new_size` após `Ok(...)`; se `kernel_zero_range` falhar, tanto `regions` quanto `current_heap_size` permanecem revertidos ao estado anterior (páginas antigas intactas).
     - **Encolhimento (`new_size < current_heap_size`):** exige que toda a cauda a remover esteja `Normal` e sem `LOCKED`/`IPC_LOCKED`/`DEVICE_SHARED`, desmapeia a cauda e avança `MappingEpochClock` sem zerar páginas preservadas.
     - **Igual (`new_size == current_heap_size`):** no-op retornando `Ok` sem avançar `MappingEpoch` nem zerar bytes.
- **Tradução para MMU em software:** `translate_va(&self, addr: GuestVAddr, len: ByteLen) -> Result<Vec<VaTranslation>, PageTableError>` (ou iterador zero-alloc) retornando runs `(paddr, len, permission, epoch)` para consumo futuro pela MMU/loader.
- **Mapeamento de erro → HOS `ResultCode`:** `PageTableError::to_result_code(&self) -> ResultCode` traduz cada variante para o código exato do kernel (`KERNEL_INVALID_ADDRESS`, `KERNEL_INVALID_SIZE`, `KERNEL_INVALID_CURRENT_MEMORY`, `KERNEL_INVALID_NEW_MEMORY_PERMISSION`, `KERNEL_INVALID_MEMORY_REGION`, `KERNEL_OUT_OF_MEMORY`, `KERNEL_OUT_OF_ADDRESS_SPACE`, `KERNEL_INVALID_STATE`).

### 3.5 `handle_table.rs` — `KHandleTable` (32-bit `GuestHandle` ↔ `KernelObjectHandle`)

Verificado contra `Vibeden/src/core/hle/kernel/k_handle_table.h:31-283` e `crates/viberden-types/src/handle.rs:42-80`:

- **Constantes ABI HOS:**
  - `MAX_HANDLE_TABLE_SIZE: u16 = 1024`
  - `INVALID_GUEST_HANDLE: u32 = 0x0000_0000`
  - `PSEUDO_HANDLE_CURRENT_THREAD: u32 = 0xFFFF_8000`
  - `PSEUDO_HANDLE_CURRENT_PROCESS: u32 = 0xFFFF_8001`
  - `MIN_LINEAR_ID: u16 = 1`, `MAX_LINEAR_ID: u16 = 0x7FFF` (15 bits).
- **`GuestHandle` (`#[repr(transparent)] pub struct GuestHandle(u32)`):**
  - `encode(index: u16, linear_id: NonZeroU16) -> Option<Self>`: valida `index < 0x8000` e `linear_id.get() <= 0x7FFF`; empacota `(u32::from(linear_id.get()) << 15) | u32::from(index)` com bits `[30..32) == 0`.
  - `raw(self) -> u32`, `index(self) -> u16`, `linear_id(self) -> u16`, `reserved(self) -> u8`, `is_pseudo_current_thread(self)`, `is_pseudo_current_process(self)`.
- **`ResolvedHandle`:**
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
  pub enum ResolvedHandle {
      CurrentThread,
      CurrentProcess,
      Object(KernelObjectHandle),
  }
  ```
- **Estrutura de `KHandleTable`:**
  - Capacidade fixa por processo `table_size: u16` (`1..=1024`, rejeita `0` ou `> 1024`).
  - `slots: Vec<HandleSlot>` pré-alocado com `table_size` elementos:
    ```rust
    #[derive(Debug, Clone, Copy)]
    struct HandleSlot {
        entry: Option<LiveHandleEntry>, // { linear_id: NonZeroU16, object: KernelObjectHandle }
        last_linear_id: u16,            // evita colisão imediata em close+reopen
    }
    ```
  - `free_list: Vec<u16>` (inicializado em ordem determinística), `next_linear_id: u16` (inicia em `1`), `live_count: u16`, `high_water_live: u16`, `linear_id_wraps: u64`, `capacity_rejections: u64`.
  - Contadores diagnósticos interiores em `AtomicU64` (mesmo padrão de `SlotMap` em `handle.rs:279-280`, para que `resolve(&self)` também conte toda falha sem mutar): `invalid_handle_lookups`, `stale_handle_lookups`, `pseudo_handle_rejections`.
- **Operações e invariantes:**
  - `insert(&mut self, object: KernelObjectHandle) -> Result<GuestHandle, HandleTableError>`:
    - Pop de `free_list` (se vazio → incrementa `capacity_rejections`, retorna `Err(CapacityExhausted)` → `KERNEL_OUT_OF_HANDLES`).
    - Aloca `linear_id` avançando `next_linear_id` (`1..=0x7FFF`, voltando a `1` e incrementando `linear_id_wraps` no wrap). Se coincidir com `slot.last_linear_id`, avança mais 1 (garantindo que um close seguido de insert nunca gera o mesmo `GuestHandle` obsoleto).
    - Grava `LiveHandleEntry { linear_id, object }`, atualiza `live_count` / `high_water_live`.
  - `resolve(&self, raw: u32) -> Result<ResolvedHandle, HandleTableError>`:
    - `PSEUDO_HANDLE_CURRENT_THREAD` → `Ok(ResolvedHandle::CurrentThread)`
    - `PSEUDO_HANDLE_CURRENT_PROCESS` → `Ok(ResolvedHandle::CurrentProcess)`
    - Demais valores → delega a `resolve_without_pseudo(raw).map(ResolvedHandle::Object)`.
  - `resolve_without_pseudo(&self, raw: u32) -> Result<KernelObjectHandle, HandleTableError>`:
    - Se pseudo-handle → conta `pseudo_handle_rejections`, retorna `Err(PseudoHandleNotAllowed { raw })`.
    - Se `raw == 0`, `reserved != 0`, `linear_id == 0`, ou `index >= table_size` → conta `invalid_handle_lookups`, retorna `Err(InvalidFormat / OutOfBounds)`.
    - Se slot vago ou `entry.linear_id != linear_id` → conta `stale_handle_lookups`, retorna `Err(StaleOrVacant)`.
    - Caso contrário → `Ok(entry.object)` (o chamador então resolve `KernelObjectHandle` no `SlotMap<KernelObjectDomain, KObject>` da sessão, mantendo proteção generacional completa de 32 bits sem wrap silencioso).
  - `remove(&mut self, raw: u32) -> Result<KernelObjectHandle, HandleTableError>`:
    - Rejeita pseudo-handles (fechar `CurrentThread`/`CurrentProcess` sempre falha com `KERNEL_INVALID_HANDLE`), valida slot e `linear_id`, limpa `slot.entry`, devolve `index` à `free_list`, decrementa `live_count` e retorna o `KernelObjectHandle` removido.
  - `try_for_each<B, F>(&self, f: F) -> ControlFlow<B>` (`docs/architecture.md:134`): varredura determinística em ordem de índice parando imediatamente em `ControlFlow::Break`.
  - `HandleTableError::to_result_code(&self) -> ResultCode`: `CapacityExhausted` → `KERNEL_OUT_OF_HANDLES`; demais → `KERNEL_INVALID_HANDLE`.

---

## 4. Dono, threads, ordem de travas e ciclo de vida

- **Dono único:** `KPageTable` e `KHandleTable` vivem dentro do `KProcess` / `Kernel` sob posse exclusiva da `Session` (`docs/architecture.md:168-174`). Zero `static`, `OnceLock` ou `thread_local` mutáveis.
- **Trava do kernel (`docs/architecture.md:452-454`):** `KPageTable` e `KHandleTable` **não** possuem `Mutex`/`RwLock` internos. O dono de sessão (`Kernel`, a partir de `1.4.1c`) serializa mutações de processo sob a trava dedicada do kernel e passa `&mut KPageTable` / `&mut KHandleTable` aos handlers de SVC.
- **Ordem de travas (zero deadlock com GPU):** nenhuma operação de `KPageTable` ou `KHandleTable` adquire mutex de cache GPU (`docs/architecture.md:382, 1023`). `MappingEpochClock::advance()` usa apenas `AtomicU64::try_update(AcqRel, Acquire)` (wait-free/lock-free). Em `map_fresh_pages`/`resize_heap`, `mem.kernel_zero_range(...)` entra na fronteira `GuestMemoryAccess` (`SessionCoherenceGate`, §7.2 `[B4]`) **sem** nunca manter trava de GPU.
- **Ciclo de vida e drop:** `KPageTable` e `KHandleTable` são destruídos em `Stopped` (`drop(session)`), após `StoppingProducers` encerrar todas as Guest CPU Threads (`docs/architecture.md:187-195`). Ao abrir nova `Session`, nasce uma nova `KPageTable` + `KHandleTable` zerada.

---

## 5. Política de erro e falhas (fail-closed)

- **Zero `panic!` / `unwrap()` / `expect()` / slice indexing** em código de produção (enforced pelo workspace `[workspace.lints.clippy]` em `Cargo.toml:41-48`).
- **Aritmética verificada:** `clippy::arithmetic_side_effects = "deny"` (`Cargo.toml:64`) — toda aritmética de endereço/tamanho usa `checked_add`/`checked_sub`/`checked_mul` devolvendo `PageTableError::AddressOverflow` ou `ResultCode::KERNEL_INVALID_ADDRESS`, e contadores diagnósticos usam `saturating_add`.
- **Zero falha silenciosa:** todo endereço desalinhado, overflow, permissão `W|X`, `AddressSpaceKind::Bit64Deprecated` (36-bit), capacidade esgotada, handle obsoleto ou pseudo-handle em `remove` retorna `Err(...)` tipado e incrementa o contador correspondente.

---

## 6. Não muda

- Nenhum arquivo em `crates/viberden-types/`, `crates/viberden-policy/`, `crates/viberden-memory-model/`, `crates/viberden-hw-spec/`, `crates/viberden-session/`, `crates/viberden-gpu-core/`, `crates/viberden-gpu-vk/`, `crates/viberden-cpu-dynarmic/` ou `crates/viberden-cli/`.
- `Cargo.toml` raiz, `Cargo.lock`, `xtask/`, `docs/architecture.md` e `docs/status.md` permanecem intocados pela Frente D (integração no workspace é posse exclusiva do Integrador F, `docs/tasks/fase1.md:10`).
- Nenhum contrato da Etapa 1.0 (`MappingEpochClock`, `GuestMemoryAccess`, `KernelZeroKind`, `SlotMap<KernelObjectDomain, T>`, `PlatformFacts`) sofre alteração.

---

## 7. Plano de testes unitários, mutação (`cargo-mutants`) e aceitação

### 7.1 Testes unitários obrigatórios em `1.4.1a` (`cargo test -p viberden-hos`)
1. **`result`:** round-trip `from_parts`/`raw`/`module`/`description`, rejeição de `module >= 512` e `description >= 8192`, `SUCCESS == 0`, verificação de constantes `KERNEL_*` contra valores numéricos HOS (`module | (desc << 9)`).
2. **`memory_types`:** `MemoryInfo` e `PageInfo` round-trip `GuestPod` (`SIZE == 40`, `ALIGN == 8`, padding zeroed, rejeição de slice de tamanho errado), `MemoryInfo::state()` retornando `Some(MemoryState)` para valores válidos e `None` para `state_raw` desconhecido sem pânico, validação W^X de `MemoryPermission::is_valid_user_reprotect`, rejeição de `AddressSpaceKind::from_create_process_flags` para bits `4..=7`.
3. **`page_table` — `[D3]` 36-bit fail-closed:** `KPageTable::new` aceita `Bit64` (39-bit, Switch 1 4/6/8 GiB e Switch 2 12 GiB), recusa `Bit64Deprecated` (36-bit), `Bit32`, `Bit32WithoutAlias`, `max_regions == 0`, `(Switch1, Gb12)` e `(Switch2, Gb4)` sem pânico.
4. **`page_table` — §14.1 item 6 (`QueryMemory` vão livre inteiro):**
   - Tabela vazia → `query_memory(0)` e `query_memory(0x1_0000)` devolvem `[0, 512 GiB)` `Free`.
   - Entre duas regiões mapeadas A e B → `query_memory` no meio devolve `[A.end, B.start)` inteiro (nunca 4 KiB).
   - Duas regiões adjacentes `Normal` `RW` com `paddr` descontínuos → `query_memory` coalesce em um único `MemoryInfo` visível ao guest; mudando `permission` ou `attribute` em uma delas → separa em dois `MemoryInfo`.
   - `query_memory(HOS_VA_LIMIT_39)` e `query_memory(u64::MAX)` → devolve `Inaccessible` `[512 GiB, 2^64)` sem overflow/pânico.
5. **`page_table` — `[B9]` separação estrita (`svcMapMemory`/`svcUnmapMemory` vs `KernelZeroKind`):**
   - Usa um `MockGuestMemory` (implementando `GuestMemoryAccess` e gravando toda chamada a `kernel_zero_range` + contagem de bytes zerados).
   - `map_fresh_pages(..., FreshAllocationZero)` e `resize_heap` (crescimento `HeapGrowthZero`) gravam bytes padrão e comprovam que **somente** páginas recém-mapeadas foram zeradas com o `KernelZeroKind` exato; crescimento de heap preserva bytes já escritos na parte antiga (§14.1 item 6: *"só página recém-mapeada lê zero"*).
   - `map_memory_alias` + `unmap_memory_alias`: avançam `MappingEpochClock`, bloqueiam `src` (`NONE | LOCKED`), expõem o mesmo `paddr` em `dst` com `query_memory(dst).0.state() == Some(MemoryState::Stack)` e `READ_WRITE`, restauram `src` no unmap e comprovam **`zeroed_bytes == 0`** e **0 chamadas** a `kernel_zero_range`.
   - `map_memory_alias` recusa `src` com `permission != READ_WRITE` ou `attribute != NONE`; `unmap_memory_alias` recusa `dst` não-`Stack`, `dst` com `IPC_LOCKED`/`DEVICE_SHARED` ou `src` errado — falha atômica sem mutar `MappingEpoch` nem estado.
   - `map_fresh_pages` e `resize_heap` quando `mem.kernel_zero_range` retorna `Err(CoherenceFault)` → fazem rollback completo de `regions` (e de `current_heap_size` em `resize_heap`).
6. **`page_table` — limites e erros:** desalinhamento, `size == 0`, overflow `va + size`, `set_memory_permission` com `W|X` ou região `LOCKED`, `set_memory_attribute` com `(value & !mask) != 0`, bit desconhecido ou tentativa de limpar `PERMISSION_LOCKED` (`KERNEL_INVALID_COMBINATION`), `max_regions` atingido (contador `capacity_rejections`, estado intacto).
7. **`handle_table`:**
   - Capacidade `0` e `> 1024` rejeitadas; inserção até `table_size` e `table_size + 1` → `CapacityExhausted` (`KERNEL_OUT_OF_HANDLES`) + `capacity_rejections == 1`.
   - Pseudo-handles `0xFFFF_8000` / `0xFFFF_8001`: resolvidos por `resolve`, recusados por `resolve_without_pseudo` e `remove` (contando `pseudo_handle_rejections`).
   - Reuso de slot após `remove`: handle antigo falha com `StaleOrVacant` (contado em `stale_handle_lookups` mesmo via `&self`), handle novo tem `linear_id` distinto.
   - Wrap de `linear_id` em `0x7FFF -> 1`: conta `linear_id_wraps`, nunca emite `linear_id == 0` e pula `slot.last_linear_id` para evitar colisão imediata.
   - Bits reservados `[30..32) != 0`, `raw == 0`, `index >= table_size` → rejeitados sem pânico (`invalid_handle_lookups`).
   - `try_for_each` respeita `ControlFlow::Break`.

### 7.2 Alvos `cargo-mutants` (`1.4.1a`)
- `cargo mutants -p viberden-hos` (zero mutantes sobreviventes e zero mutantes sem match no código tocado, `AGENTS.md` §4):
  - Foco especial em: limites `<`/`<=` de `query_memory` e `RegionBounds`, coalescência de regiões adjacentes, rollback em erro de `kernel_zero_range`, avanço de `MappingEpochClock` em `map_memory_alias`/`unmap_memory_alias`, rejeição de `Bit64Deprecated`, máscara de `linear_id`/bits reservados em `KHandleTable` e pular `last_linear_id` no wrap.

### 7.3 Aceitação futura da Frente D (lotes `1.4.1b`–`1.4.1d`)
- Casos-semente §14.1 item 6 completos em `1.4.1c` (waiter-bit antes do release, handover CAS nunca store simples).
- Cross-check puro `x86_64-pc-windows-msvc` e `aarch64-linux-android` via `xtask` (`docs/architecture.md:1910`).
- Critério de saída do Degrau 1A (`nxdiag.nro`, `docs/architecture.md:30-34`): varredura completa de `svcGetInfo`/`svcQueryMemory` sem divergência.

---

## 8. Pare se / escalar

Pare imediatamente e escale ao Integrador F se ocorrer qualquer um dos itens abaixo:
1. **Gap de contrato da Etapa 1.0:** se `1.4.1a` exigir alteração em `viberden-types`, `viberden-memory-model`, `viberden-hw-spec` ou `viberden-policy` (verificado nesta revisão: **nenhum gap encontrado para `1.4.1a`**; `hos_catalog.rs` só entra em `1.4.1d`).
2. **Estouro de teto do lote:** se `1.4.1a1` ou `1.4.1a2` exceder ~400 LOC de produção, fatiar antes de codar.
3. **Necessidade de `unsafe` ou dependência C:** qualquer dependência que quebre `#![forbid(unsafe_code)]` ou o cross-check puro (`x86_64-pc-windows-msvc` / `aarch64-linux-android`).
4. **Conflito de posse de arquivo:** necessidade de editar `Cargo.toml` raiz, `Cargo.lock`, `xtask/` ou `crates/viberden-hw-spec/src/hos_catalog.rs` sem coordenação explícita com o Integrador F.
