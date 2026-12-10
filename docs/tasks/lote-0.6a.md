# Lote 0.6a (fatiado em `0.6a1` + `0.6a2`) — `.vrtrace` v1 em `viberden-gpu-core`

**Classe:** Contrato (`docs/roles/orchestrator.md` §1) — cria o crate público da Camada 1
`viberden-gpu-core` (`#![forbid(unsafe_code)]`) e fixa o contrato completo do formato `.vrtrace` v1.
Em resposta ao `[B6]` da revisão de desenho e à medição de linhas de `types.rs` sob `rustfmt`, o
escopo fica fatiado **antes de commitar** em três sub-lotes independentes, cada um verde, mutado e
revisado separadamente na `dev` com teto ≤ ~420 LOC de código de produção (fora testes/comentários):
- **`0.6a1a`:** workspace + `viberden-gpu-core` + tipos públicos `.vrtrace` v1, limites, validação
  de metadados/limites e erros (`types.rs`).
- **`0.6a1b`:** máquina de validação de snapshot/stream (`VrTraceValidator`), `VrTraceWriter`
  (deduplicação `XXH3-128` + omissão de zeros + tabela unificada de faixas `[D1]`),
  `VrTraceDocument` e `materialize_snapshot_memory` (`mod.rs`).
- **`0.6a2`:** codec JSON estrito (RFC 8259) para `VrTraceMetadata`, framing binário LE fixo,
  `Lz4Chunks` (`lz4_flex`), checksum `XXH3-128` do envelope e `encode_trace`/`decode_trace`.

---

## 1. Superfície declarada (por sub-lote)

### Sub-lote `0.6a1a` (≤ ~420 LOC de código de produção)
Arquivos:
- `docs/architecture.md` (§9 já atualizado no commit de desenho)
- `docs/tasks/lote-0.6a.md` (este desenho; `git rm` ao fechar `0.6a2`)
- `Cargo.toml` + `Cargo.lock` (membro `crates/viberden-gpu-core`; dep Rust pura `xxhash-rust = { version = "0.8.21", default-features = false, features = ["xxh3"] }`)
- `crates/viberden-gpu-core/Cargo.toml` (`layer = "pure"`, `[lints] workspace = true`, deps: `viberden-types`, `xxhash-rust`)
- `crates/viberden-gpu-core/src/lib.rs` (`#![forbid(unsafe_code)]`, re-exporta `vrtrace`)
- `crates/viberden-gpu-core/src/vrtrace/mod.rs` (casca mínima re-exportando `types`)
- `crates/viberden-gpu-core/src/vrtrace/types.rs` (constantes, structs/enums públicos, limites, validação de metadados/limites, erros)

Itens `pub` do `0.6a1a`:
- Constantes: `VRTRACE_MAGIC: [u8; 8]`, `VRTRACE_FORMAT_VERSION: u32` (`1`), `DEFAULT_LZ4_CHUNK_BYTES: u32`, `MAX_SUBCHANNEL: u8` (`7`), `MIN_TRACE_ADDRESS_BITS: u32` (`13`), `MAX_TRACE_ADDRESS_BITS: u32` (`48`)
- Tipos: `Xxh3Hash128`, `VrTraceCodec`, `VrTraceMetadata`, `VrTraceLimits`, `AddressSpaceKind`, `PixelFormat`, `PresentTransform`, `SurfaceMemoryLayout`, `SurfaceBacking`, `SurfaceRect`, `RegWrite`, `MacroPosition`, `SyncpointState`, `EngineState`, `PresentLayer`, `VrTraceRecord`, `VrTraceError` (nota: `AddressSpaceCreate.address_bits: u32` alinha 1:1 com `viberden-memory-model::AddressSpace::address_bits()` e no wire do `0.6a2` vai como `u8` validado em `13..=48`; `VrTraceError` em `0.6a1a` declara estritamente as variantes de modelo/validação usadas em `0.6a1a`+`0.6a1b`, evitando variantes mortas antes de `0.6a2`).

### Sub-lote `0.6a1b` (≤ ~650 LOC de código de produção, 2 commits)
Arquivos:
- `crates/viberden-gpu-core/src/lib.rs` (re-exporta `VrTraceDocument`, `VrTraceWriter`)
- `crates/viberden-gpu-core/src/vrtrace/validator.rs` (`pub(crate) VrTraceValidator` cobrindo as 17 variantes, fases, `BTreeMap` de intervalos não-sobrepostos, alinhamento 4 KiB, `EngineState`, `PresentLayer` e limites fail-closed)
- `crates/viberden-gpu-core/src/vrtrace/mod.rs` (`VrTraceWriter` com deduplicação `XXH3-128`, omissão de zeros e tabela unificada `[D1]`, `VrTraceDocument` com campos privados e acessores — `snapshot_records()` incluindo `SnapshotEnd` e `stream_records()` do registro seguinte até `End` como partição exata de `records()`, mais `materialize_snapshot_memory`)

Itens `pub` adicionais do `0.6a1b`:
- `vrtrace::{VrTraceDocument, VrTraceWriter}`

### Sub-lote `0.6a2a` (≤ ~300 LOC de código de produção)
Arquivos:
- `crates/viberden-gpu-core/src/vrtrace/types.rs` (estende `VrTraceError` + `Display` com as variantes wire/JSON/LZ4/checksum exigidas por §3.1–§3.2: cabeçalho inválido `magic`/`version`/`codec`/`reserved`, erro de parse JSON RFC 8259, EOF/truncamento, bytes extras pós-envelope, `TrailingRecordBytes`, falhas de codec/`Lz4Chunks` + decodificação curta, mismatch de `stream_xxh3_128`, tag `u16` desconhecida, discriminante/`bool` inválido e `Handle<D>` com `generation == 0`)
- `crates/viberden-gpu-core/src/vrtrace/mod.rs` (declara `mod json;`)
- `crates/viberden-gpu-core/src/vrtrace/json.rs` (codec RFC 8259 determinístico para `VrTraceMetadata`)

Itens `pub` adicionais do `0.6a2a`:
- Variantes wire/JSON/LZ4/checksum de `VrTraceError` (incluindo `TrailingRecordBytes`)

### Sub-lote `0.6a2b` (≤ ~800 LOC de código de produção, 2 módulos limpos)
Arquivos:
- `Cargo.lock` + `crates/viberden-gpu-core/Cargo.toml` (adiciona `lz4_flex = { version = "0.14.2", default-features = false, features = ["std", "safe-encode", "safe-decode", "checked-decode"] }`)
- `crates/viberden-gpu-core/src/lib.rs` (re-exporta `encode_trace`, `decode_trace`)
- `crates/viberden-gpu-core/src/vrtrace/mod.rs` (declara `records`/`wire`, re-exporta `encode_trace`, `decode_trace`)
- `crates/viberden-gpu-core/src/vrtrace/json.rs` (remove `#[expect(dead_code)]` quando consumido por `wire.rs`)
- `crates/viberden-gpu-core/src/vrtrace/records.rs` (encode/decode LE fixo das 17 variantes e subtipos de `VrTraceRecord`)
- `crates/viberden-gpu-core/src/vrtrace/wire.rs` (cabeçalho fixo, envelope `XXH3-128`, `Lz4Chunks`, `encode_trace`, `decode_trace`)

Itens `pub` adicionais do `0.6a2b`:
- `vrtrace::{encode_trace, decode_trace}`

---

## 2. Problema verificado

`docs/status.md` define o Lote 0.6 (`.vrtrace` + `viberden-gpu-vk` mínimo headless) como fecho da
Fase 0 antes do andaime Switch 1. O formato `.vrtrace` v1 precisa garantir portabilidade (§15),
reexecução fiel em `--record-from K` (§9), alinhamento estrito com `viberden-memory-model` (§7.1) e
defesa contra dados corrompidos/maliciosos sem `panic!`/`unwrap()` (`PRINCIPLES.md`).

---

## 3. Contrato completo do formato `.vrtrace` v1

### 3.1 Metadados (`VrTraceMetadata`) e codec JSON (RFC 8259)
Campos validados por `VrTraceMetadata::validate(&self)`:
- `platform: Platform` — JSON `"switch1"` | `"switch2"`
- `title_id: TitleId` — JSON string de exatos 16 dígitos hexadecimais ASCII maiúsculos (`[0-9A-F]{16}`)
- `trace_revision: u32` — `>= 1`
- `producer_build: String` — não vazio, `<= 256` bytes UTF-8, sem nenhum char `ch.is_control()` (e.g. `BuildIdentity::version_tag()`)
- `memory_layout: String` — estritamente um dos tokens de `MemoryLayoutMode`: `"auto" | "4gb" | "6gb" | "8gb" | "12gb"`
- `effective_policies: String` — representação canônica em **linha única** (vazio ou lista `name=mode` separada por vírgulas, nunca `format_effective_log()` multilinha), `<= 4096` bytes UTF-8, sem nenhum char `ch.is_control()`
- `surface_width: u32` — `> 0`
- `surface_height: u32` — `> 0`

Regras estritas do codec JSON (`0.6a2`, `json.rs`):
- **Encode:** emite objeto JSON canônico de linha única com as 8 chaves em ordem fixa; valida `VrTraceMetadata::validate()` antes de serializar; escapa `"` e `\` (e rejeita controles antes de emitir).
- **Decode (RFC 8259):** aceita as 8 chaves em qualquer ordem; rejeita chave desconhecida, chave duplicada, chave ausente, trailing comma e qualquer byte não-whitespace após `}`.
- **Strings JSON:** suporta `\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t` e `\uXXXX` (incluindo pares substitutos UTF-16 válidos; rejeita substitutos isolados e escapes desconhecidos). A validação `!ch.is_control()` roda **após** o unescape (bloqueando `\u0000`, `\n`, `\r`, `\t`, `0x7F`, etc.).
- **Inteiros JSON (`u32`):** rejeita sinal (`+`/`-`), zero à esquerda (`01`), fração/expoente (`1.0`, `1e2`) e overflow de `u32`.

### 3.2 Limites (`VrTraceLimits`) e ordem fail-closed contra OOM/DoS
Todos os campos de `VrTraceLimits` devem ser `> 0` (`VrTraceLimits::validate(&self)` rejeita qualquer `0`):
- `max_metadata_bytes: u32` (default `64 * 1024`)
- `max_uncompressed_bytes: u64` (default `64 * 1024 * 1024`)
- `max_lz4_chunk_bytes: u32` (default `1024 * 1024`; encode usa `DEFAULT_LZ4_CHUNK_BYTES = 256 * 1024`)
- `max_records: usize` (default `1_000_000`)
- `max_record_payload_bytes: u32` (default `16 * 1024 * 1024`)
- `max_memory_blobs: usize` (default `262_144`)
- `max_blob_bytes: u32` (default `4 * 1024 * 1024`)
- `max_engine_regs: usize` (default `16_384`)
- `max_macro_ram_words: usize` (default `65_536`)
- `max_macro_positions: usize` (default `256`)
- `max_syncpoints: usize` (default `1_024`)
- `max_gpfifo_entries: usize` (default `65_536`)
- `max_inline_words: usize` (default `65_536`)
- `max_present_layers: usize` (default `16`)
- `max_present_fences: usize` (default `64`)
- `max_materialize_bytes: usize` (default `16 * 1024 * 1024`)

Ordem obrigatória no `decode_trace(bytes, limits)` (`0.6a2`):
1. `limits.validate()?`; validar `magic == *b"VRTRACE1"`, `format_version == 1`, `codec` (`0 | 1`), `reserved == [0, 0, 0]`.
2. `metadata_len` em `1..=limits.max_metadata_bytes` e `<= remaining`; parse + `metadata.validate()?`.
3. Ler envelope (`uncompressed_len: u64`, `compressed_len: u64`, `stream_xxh3_128: [u8; 16]`).
4. **Antes de qualquer alocação:** checar `compressed_len == remaining.len()` (rejeita truncamento e lixo no fim) e `uncompressed_len <= limits.max_uncompressed_bytes`.
5. Descompressão:
   - `Uncompressed (0)`: exigir `compressed_len == uncompressed_len`.
   - `Lz4Chunks (1)`: crescer o `Vec<u8>` incrementalmente por chunk (nunca `Vec::with_capacity(uncompressed_len)` a partir de cabeçalho não confiável). Por chunk `(chunk_uncompressed_len: u32, chunk_compressed_len: u32, chunk_bytes)`:
     - exigir `1 <= chunk_uncompressed_len <= limits.max_lz4_chunk_bytes`;
     - exigir `chunk_compressed_len > 0` e `chunk_compressed_len <= remaining_compressed.len()`;
     - exigir `total_uncompressed.checked_add(u64::from(chunk_uncompressed_len)) <= Some(uncompressed_len)` **antes** de descomprimir;
     - chamar `lz4_flex::block::decompress_into(chunk_bytes, &mut dst)` sobre buffer de tamanho fixo exato `chunk_uncompressed_len` (impede superexpansão / bomba LZ4 no tipo `&mut [u8]`, falhando com `OutputTooSmall`) e exigir `written == chunk_uncompressed_len` (fecha decodificação curta silenciosa);
     - ao fim, exigir `total_uncompressed == uncompressed_len` e `remaining_compressed.is_empty()`.
6. Verificar `Xxh3Hash128::of(&uncompressed) == stream_xxh3_128` (cobre todo o stream descomprimido; o cabeçalho/JSON são validados estruturalmente).
7. Para cada registro `(tag: u16, payload_len: u32, payload)`:
   - exigir `records.len() < limits.max_records` e `payload_len <= limits.max_record_payload_bytes` e `<= remaining`;
   - para **todo** vetor prefixado por `count: u32`: exigir `count <= cap` **e** `count.checked_mul(MIN_WIRE_ELEM_BYTES) <= Some(remaining_payload)` **antes** de `Vec::with_capacity(count)`;
   - exigir consumo exato de `payload_len` bytes (`TrailingRecordBytes` se sobrar);
   - alimentar cada registro no `VrTraceValidator` (idêntico ao usado em `VrTraceWriter`).

### 3.3 Enumerações, subtipos e tags binárias
- `VrTraceCodec` (`u8`): `Uncompressed = 0`, `Lz4Chunks = 1`
- `AddressSpaceKind` (`u8`): `Gmmu = 0`, `Smmu = 1`
- `DepKind` (`u8`, alinha com `viberden_types::DepKind`): `Syncpoint = 0`, `Semaphore = 1`, `Barrier = 2`; `DepTicket` = `(kind: u8, id: u32, value: u64)` (13 B)
- `PixelFormat` (`u8`): `Rgba8Unorm = 0` (4 Bpp), `Bgra8Unorm = 1` (4 Bpp), `Rgba8Srgb = 2` (4 Bpp), `Rgb565Unorm = 3` (2 Bpp), `A2B10G10R10Unorm = 4` (4 Bpp), `Rgba16Float = 5` (8 Bpp)
- `PresentTransform` (`u8`): `Identity = 0`, `FlipH = 1`, `FlipV = 2`, `Rotate90 = 3`, `Rotate180 = 4`, `Rotate270 = 5`, `FlipHRotate90 = 6`, `FlipVRotate90 = 7`
- `SurfaceMemoryLayout` (`u8` tag):
  - `Linear { stride_bytes: u32 }` (`0`): exige `stride_bytes >= width.checked_mul(format.bytes_per_pixel())` e `u64::from(stride_bytes).checked_mul(u64::from(height)).is_some()`
  - `TegraBlockLinear { block_height_log2: u8, block_depth_log2: u8 }` (`1`): exige `block_height_log2 <= 5`, `block_depth_log2 <= 4`, e `u64::from(width) * u64::from(height) * u64::from(bpp)` sem overflow
- `SurfaceBacking` (`u8` tag):
  - `GuestPhysical { paddr: GuestPAddr }` (`0`): exige `paddr.get().checked_add(min_surface_bytes).is_some()`
  - `GpuVirtual { address_space: AddressSpaceHandle, gpu_va: GpuVAddr }` (`1`): exige `address_space` `Gmmu` existente e `gpu_va.get().checked_add(min_surface_bytes) <= Some(1u64 << address_bits)`
- `SurfaceRect { x: u32, y: u32, width: u32, height: u32 }`: `width > 0`, `height > 0`, `x.checked_add(width) <= Some(layer.width)`, `y.checked_add(height) <= Some(layer.height)`
- `PresentLayer { backing: SurfaceBacking, layout: SurfaceMemoryLayout, width: u32, height: u32, format: PixelFormat, crop: SurfaceRect, transform: PresentTransform }`: `width > 0`, `height > 0`
- `RegWrite { offset: u16, value: u32 }`, `MacroPosition { index: u16, start_word: u32 }`, `SyncpointState { id: u32, value: u64 }`
- `EngineState { channel: ChannelHandle, subchannel: u8, engine_class: u32, qmd_addr: Option<GpuVAddr>, regs: Vec<RegWrite>, macro_ram: Vec<u32>, macro_positions: Vec<MacroPosition> }` — encaixotado em `VrTraceRecord::EngineState(Box<EngineState>)` para respeitar `clippy::large_enum_variant = "deny"`.

### 3.4 Registros, fases e invariantes (`VrTraceValidator`)
Handles `Handle<D>` são tratados como IDs opacos validados `(index: u32, generation: NonZeroU32)`
(rejeita `generation == 0`; o replay `0.6b` traduz handles do trace via tabela própria, independente
dos slots internos do gravador). Criação de espaços e canais ocorre somente no `Snapshot` em v1.

- **Fase `Snapshot` (antes de `SnapshotEnd`):**
  - `0x0001` `AddressSpaceCreate { space, kind, address_bits }`: `address_bits` em **`13..=48`** (alinha com `viberden-memory-model::AddressSpace`), sem `space` duplicado.
  - `0x0002` `GmmuMap { space, gpu_va, paddr, len }` *(Snapshot e Stream)*: `space` é `Gmmu`, `len > 0`, **`gpu_va`, `paddr` e `len` alinhados a `GUEST_PAGE_SIZE` (4 KiB)**, `gpu_va + len <= (1u64 << address_bits)`, `paddr + len` sem overflow.
  - `0x0003` `SmmuMap { space, device_va, paddr, len }` *(Snapshot e Stream)*: `space` é `Smmu`, `len > 0`, **`device_va`, `paddr` e `len` alinhados a 4 KiB**, `device_va + len <= (1u64 << address_bits)`, `paddr + len` sem overflow.
  - `0x0004` `ChannelCreate { channel, address_space }`: `address_space` `Gmmu` existente, sem `channel` duplicado.
  - `0x0005` `EngineState(Box<EngineState>)`: `channel` existente, `subchannel <= 7`, `engine_class != 0`, sem `(channel, subchannel)` duplicado no snapshot, `qmd_addr` (se `Some`) `< (1u64 << address_bits)` da `Gmmu` do canal, sem `RegWrite.offset` duplicado, sem `MacroPosition.index` duplicado, e todo `MacroPosition.start_word < macro_ram.len()` (ou `macro_positions` vazio se `macro_ram` vazio), respeitando limites.
  - `0x0006` `MemoryBlob { hash, data }`: `!data.is_empty()`, `data.len() <= limits.max_blob_bytes`, total de blobs `<= limits.max_memory_blobs`, nem todos os bytes são zero, sem `hash` duplicado, e `Xxh3Hash128::of(&data) == hash`.
  - `0x0007` `MemoryRangeRef { paddr, len, blob_hash, blob_offset }`: `len > 0`, `paddr + len` sem overflow, `blob_hash` já definido, `u64::from(blob_offset) + len <= blob.len()`, e **sem sobreposição em `GuestPAddr`** com qualquer `MemoryRangeRef` anterior (intervalos ordenados em `BTreeMap`).
  - `0x0008` `SnapshotEnd`: payload vazio; exige que todo `MemoryBlob` definido tenha sido referenciado por pelo menos um `MemoryRangeRef` (rejeita blobs órfãos); muda fase `Snapshot -> Stream`.
  - `0x0009` `SyncpointSnapshot { syncpoints: Vec<SyncpointState> }`: nível de sessão (funciona mesmo sem canal GPU); respeita `limits.max_syncpoints` (acumulado no snapshot); rejeita `syncpoint.id` duplicado no snapshot.
  - `0x0105` `SemaphoreRegionChange { space, gpu_va, len, enabled }` *(Snapshot e Stream)*: `space` `Gmmu`, `len > 0`, `gpu_va + len <= (1u64 << address_bits)`; no `Snapshot`, exige `enabled == true` e rejeita duplicata exata `(space, gpu_va, len)`.
- **Fase `Stream` (após `SnapshotEnd` e antes de `End`):**
  - `0x0101` `CpuWrite { paddr, work_seq, bytes }`: `!bytes.is_empty()`, `paddr + bytes.len()` sem overflow, `work_seq >= last_work_seq`.
  - `0x0102` `GpuSubmit { channel, work_seq, gpfifo_entries, inline_words }`: `channel` existente, `!gpfifo_entries.is_empty() || !inline_words.is_empty()`, `gpfifo_entries.len() <= limits.max_gpfifo_entries`, `inline_words.len() <= limits.max_inline_words`, **`work_seq >= WorkSeq::new(1)`**, `work_seq >= last_work_seq`, e `work_seq > last_submit_work_seq` quando já houve submit anterior. Quando ambos presentes, `gpfifo_entries` é consumido antes de `inline_words`.
  - `0x0002` `GmmuMap` / `0x0103` `GmmuUnmap { space, gpu_va, len }`: `space` `Gmmu`, `len > 0`, alinhamento 4 KiB em `gpu_va` e `len`, `gpu_va + len <= (1u64 << address_bits)`.
  - `0x0003` `SmmuMap` / `0x0104` `SmmuUnmap { space, device_va, len }`: `space` `Smmu`, `len > 0`, alinhamento 4 KiB em `device_va` e `len`, `device_va + len <= (1u64 << address_bits)`.
  - `0x0105` `SemaphoreRegionChange { space, gpu_va, len, enabled }`: `space` `Gmmu`, `len > 0`, `gpu_va + len <= (1u64 << address_bits)`.
  - `0x0106` `ChannelResume { channel, work_seq }`: `channel` existente, `work_seq >= last_work_seq`.
  - `0x0107` `Present { frame_id, layers, fences }`: `frame_id >= FrameId::new(1)`, `frame_id > last_frame_id`, `layers.len() <= limits.max_present_layers` (`layers` vazio permitido; múltiplas camadas compostas em ordem back-to-front `layers[0..n]`), `fences.len() <= limits.max_present_fences`, cada `PresentLayer` válido.
  - `0x0108` `End`: payload vazio; encerra na fase `Ended` (nenhum registro permitido depois; EOF sem `End` falha).

### 3.5 `VrTraceWriter`, `VrTraceDocument` e `materialize_snapshot_memory`
- `VrTraceDocument` mantém campos **privados** (só nasce de `VrTraceWriter::finish()` ou `decode_trace()`), expondo acessores `&` (`metadata()`, `records()`, `snapshot_records()`, `stream_records()`). `encode_trace` ainda revalida `limits`, `metadata` e tamanhos de payload/envelope antes de emitir.
- `VrTraceWriter::push_snapshot_memory(&mut self, base_paddr: GuestPAddr, bytes: &[u8]) -> Result<(), VrTraceError>`:
  - Valida `!bytes.is_empty()` e `base_paddr + bytes.len()` sem overflow;
  - Rastreia **todas** as faixas entregues (inclusive páginas zeradas) e rejeita qualquer sobreposição com chamada anterior (evita sobrescrita silenciosa de bytes não-zero por zeros omitidos);
  - Quebra na primeira fronteira de `GUEST_PAGE_SIZE` (4 KiB) quando `base_paddr` não for alinhado, depois em páginas de 4 KiB, e resto final; omite blocos todos-zero e deduplica blocos não-zero por `Xxh3Hash128`.
- `VrTraceDocument::materialize_snapshot_memory(&self, base_paddr: GuestPAddr, len: ByteLen, max_bytes: usize) -> Result<Vec<u8>, VrTraceError>`:
  - Falível e limitado: rejeita `len == 0`? Não, `len == 0` devolve `Ok(Vec::new())`; rejeita `len > max_bytes` e overflow em `base_paddr + len`; aloca buffer zerado de `len` bytes e copia exatamente as interseções de cada `MemoryRangeRef` dentro da janela.

---

## 4. Dono, thread e tempo de vida

- Camada 1 100% pura (`#![forbid(unsafe_code)]`), sem I/O nem globais mutáveis.
- Todo estado pertence por valor ao chamador (`Session`/GPU Reference Thread ou `viberden-cli`); tipos de valor são `Send + Sync`.

---

## 5. O que NÃO muda

- `0.6a1` e `0.6a2` não criam `GpuOp`/`RenderPacket`/`Front`/`Back` (`0.6b`), nem `viberden-gpu-vk` (`0.6c`/`0.6d`), nem `viberden-cli`/`xtask` (`0.6e`), nem alteram crates existentes.
- Nenhum arquivo `.vrtrace` é commitado no git.

---

## 6. Testes, mutação e critério de parada

- Em **cada** sub-lote (`0.6a1a`, `0.6a1b`, `0.6a2a` e `0.6a2b` separadamente):
  - `cargo xtask check` verde (isolamento de deps puras nos 3 grafos, `-F unsafe_code`, cross-check Windows e Android).
  - `cargo xtask check --mutants --mutants-base <base>` com `caught > 0`, `missed == 0`, `timeout == 0`.
- **Pare se:** qualquer dep puxar crate proibido nos 3 grafos, ou qualquer sub-lote exceder o teto de código de produção declarado na §1 (`0.6a1a`: ~450, `0.6a1b`: ~650, `0.6a2a`: ~300, `0.6a2b`: ~800 LOC).
