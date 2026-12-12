# Fase 1 — Rodada 2 (R2-B): Serviços HOS Puros (`viberden-hos::services`)

Desenho de contrato dos serviços HOS da Camada 1 necessários ao **Degrau 1A (`nxdiag.nro`)**, subordinado a [`PRINCIPLES.md`](../../PRINCIPLES.md) e [`docs/architecture.md`](../architecture.md) (§2, §3, §3.1, §14.1, §15).

---

## 1. Escopo, Fronteira de Camada e Posse de Estado

- **Localização:** `crates/viberden-hos/src/services/` (`mod.rs`, `sd_fs.rs`, `fsp_srv.rs`, `set.rs`, `time.rs`, `applet.rs`, `hid.rs`, `stubs.rs`).
- **Camada 1 pura (`#![forbid(unsafe_code)]`):** zero `unsafe`, zero `std::fs`, zero socket de SO, zero `std::time::SystemTime::now()` ou `Instant::now()`, zero globais mutáveis (`static`/`OnceLock`/`thread_local`).
- **Injeção de I/O e tempo (§3.1, §15):** todo acesso ao cartão SD virtual passa pelo trait puro `VirtualSdFs` (injetado na criação da `Session`, análogo a `HostFs` em `crates/viberden-session/src/source.rs:213`); todo tempo passa pelo relógio virtual determinístico da sessão (`SessionClock`), derivado do contador virtual e `PlatformFacts::cntfrq_hz` (§14.1).
- **Posse única:** todo estado de serviços vive dentro de `ServiceSet`, possuído pela `Session` (§3). Ao encerrar a sessão, `drop(session)` zera 100% do estado (arquivos abertos, cursores de diretório, flags de applet, contadores de stub/gap).
- **Códigos de resultado:** estende `crates/viberden-hos/src/result.rs` com módulos faltantes (`Settings = 105`, `Time = 116`, `Am = 128`, `Apm = 148`; verificado `Vibeden/src/core/hle/result.h:64,75,87,107`) e constantes tipadas `FS_*` (`ErrorModule::Fs = 2`). Entradas inválidas do guest nunca geram `panic!`/`unwrap()` — retornam `ResultCode` tipado e incrementam contador.

---

## 2. `VirtualSdFs`, Normalização Única de Caminhos e `MemorySdFs` (`sd_fs.rs`)

### 2.1 Normalizador e Contenção Única (`NormalizedSdPath`)

`MemorySdFs` (Camada 1) e `HostSdFs` (Camada 3 em `viberden-cli`, frente **R2-C**) compartilham obrigatoriamente `NormalizedSdPath::parse(raw: &[u8]) -> Result<NormalizedSdPath, ResultCode>`:

1. **Comprimento e terminador:** `raw` vem do buffer CMIF `0x301` bytes (`FS_MAX_PATH = 0x301`; verificado `Vibeden/src/core/file_sys/fs_directory.h:12`, `fssrv_sf_path.h:11`; 2ª fonte `libnx` `nx/include/switch/services/fs.h: FS_MAX_PATH`). Extrai fatia até o primeiro `\0`; se não houver `\0` ou comprimento útil `> 0x300`, retorna `FS_TOO_LONG_PATH`.
2. **UTF-8 e caracteres proibidos:** rejeita UTF-8 inválido, `\`, caracteres de controle ASCII/Unicode (`char::is_control`), `\u{2028}`/`\u{2029}`, e caracteres proibidos no Win32 (`: < > " | ? *`) → `FS_INVALID_CHARACTER` (alinhado a `validate_logical_filename` em `crates/viberden-session/src/source.rs:93-160`).
3. **Raiz e travessia:** exige prefixo `'/'` (`FS_INVALID_PATH_FORMAT`). Divide por `'/'` (rejeitando segmentos vazios internos como `"//"` após a raiz, exceto `"/"` puro que representa a raiz do SD). Rejeita `.`, `..`, segmentos terminados em `.` ou espaço, e stems reservados Win32 (`CON`, `PRN`, `AUX`, `NUL`, `COM0..9`, `LPT0..9` e sobrescritos `¹²³`, case-insensitive, aplicando `trim_end_matches(' ')` no stem antes do primeiro `'.'`) → `FS_INVALID_PATH`.
4. **Representação:** armazena forma canônica `String` (`"/"` ou `"/a/b/c"`) com método `segments(&self) -> impl Iterator<Item = &str>` para que `HostSdFs` junte segmento a segmento sob `--sd-dir` sem nunca passar string crua do guest para `std::path::Path::join`.

### 2.2 Trait `VirtualSdFs` e `MemorySdFs`

```rust
pub trait VirtualSdFs: fmt::Debug + Send + Sync {
    fn create_file(&mut self, path: &NormalizedSdPath, size: u64) -> Result<(), ResultCode>;
    fn delete_file(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode>;
    fn create_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode>;
    fn delete_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode>;
    fn delete_dir_recursively(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode>;
    fn rename_file(&mut self, old: &NormalizedSdPath, new: &NormalizedSdPath) -> Result<(), ResultCode>;
    fn rename_dir(&mut self, old: &NormalizedSdPath, new: &NormalizedSdPath) -> Result<(), ResultCode>;
    fn entry_type(&self, path: &NormalizedSdPath) -> Result<SdEntryType, ResultCode>;
    fn open_file(&mut self, path: &NormalizedSdPath, mode: SdOpenMode) -> Result<SdFileId, ResultCode>;
    fn close_file(&mut self, id: SdFileId);
    fn read_file(&self, id: SdFileId, offset: u64, dst: &mut [u8]) -> Result<usize, ResultCode>;
    fn write_file(&mut self, id: SdFileId, offset: u64, src: &[u8], flush: bool) -> Result<(), ResultCode>;
    fn flush_file(&mut self, id: SdFileId) -> Result<(), ResultCode>;
    fn set_file_size(&mut self, id: SdFileId, size: u64) -> Result<(), ResultCode>;
    fn get_file_size(&self, id: SdFileId) -> Result<u64, ResultCode>;
    fn list_dir(&self, path: &NormalizedSdPath, mode: SdOpenDirMode) -> Result<Vec<SdDirEntry>, ResultCode>;
    fn free_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode>;
    fn total_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode>;
}
```

- **Limites finitos (§2):** `DEFAULT_MAX_OPEN_FILES = 256`, `DEFAULT_MAX_OPEN_DIRS = 128`, `DEFAULT_MEMORY_SD_CAPACITY_BYTES = 64 * 1024 * 1024` (64 MiB, suficiente para o round-trip de 4 MiB do `nxdiag` com folga e teto explícito). Exceder o teto de arquivos/diretórios abertos retorna sempre `ResultCode::KERNEL_OUT_OF_RESOURCE` (erro unificado, sem alternar com `FS_TARGET_LOCKED`) e incrementa gauge/contador.
- **Delimitação de I/O na Fase 1:** todas as operações de `VirtualSdFs` executam cooperativamente fora de `KernelLock` no fio que invocou `svcSendSyncRequest` (sem pool de threads de I/O assíncrono nem continuações suspensas na Fase 1; a fronteira `VirtualSdFs` preserva o ponto de extensão para I/O interrompível em §3.1).
- **`MemorySdFs`:** usa `BTreeMap<NormalizedSdPath, MemoryNode>` (ordem lexicográfica determinística em `list_dir`) + tabela de arquivos abertos `BTreeMap<SdFileId, OpenFileEntry>`.
- **Semântica de lock e invariantes de árvore:** deletar ou renomear arquivo/diretório com descritor aberto — incluindo qualquer arquivo descendente aberto sob o diretório alvo — retorna `FS_TARGET_LOCKED`; abrir arquivo já aberto com `Write` retorna `FS_TARGET_LOCKED`. Rejeita operações estruturais inválidas sobre a raiz e ciclos: `delete_dir("/")`, `delete_dir_recursively("/")`, `rename_dir("/", ...)` → `FS_INVALID_PATH`; `rename_dir("/a", "/a/b")` (destino descendente da origem) → `FS_INVALID_PATH`. `rename_file`/`rename_dir` rejeita destino existente (`FS_PATH_ALREADY_EXISTS`) e origem ausente (`FS_PATH_NOT_FOUND`). `delete_dir` rejeita diretório não vazio (`FS_TARGET_LOCKED`).
- **Ciclo de vida (`on_close`):** `IFile` e `IDirectory` implementam `ServiceHandler::on_close(&mut self, ctx: &mut IpcContext<'_>)` — `IFile::on_close` chama `ctx.sd_fs().close_file(self.file_id)` e `IDirectory::on_close` decrementa `open_dirs`. Assim `CloseVirtualHandle`, `Close`/`TipcClose`, `reclaim_session` e rollback nunca vazam `SdFileId` nem deixam `FS_TARGET_LOCKED` permanente.

---

## 3. `fsp-srv` (`fsp_srv.rs`)

### 3.1 `IFileSystemProxy` (`fsp-srv`)

| Cmd | Nome | Status | Contrato CMIF / Comportamento | Evidência |
| ---: | --- | --- | --- | --- |
| `1` | `SetCurrentProcess` | `Implemented` | In: `pid` (`send_pid`, `u64`). Registra PID na sessão `fsp-srv`; retorna `SUCCESS`. | verificado `Vibeden/.../fsp_srv.cpp:56,194`; 2ª fonte `libnx` `fs.c` (`fsInitialize`) |
| `18` | `OpenSdCardFileSystem` | `Implemented` | Out: sub-objeto `IFileSystem` ligado ao `VirtualSdFs` da sessão. | verificado `Vibeden/.../fsp_srv.cpp:65`, `fsp_srv.h:57`; 2ª fonte `libnx` `fs.h` (`fsOpenSdCardFileSystem`) |
| `1005` | `GetGlobalAccessLogMode` | `Implemented` | Out: `u32` (`AccessLogMode::None = 0`). | verificado `Vibeden/.../fsp_srv.cpp:165`, `fsp_srv.h:41,108`; 2ª fonte `libnx` `fs.h` |
| `1006` | `OutputAccessLogToSdCard` | `StubOk` | In: Buffer A (`HipcMapAlias`). Conta chamada em `ServiceGapReport`; retorna `SUCCESS`. | verificado `Vibeden/.../fsp_srv.cpp:166`, `fsp_srv.h:109`; 2ª fonte `libnx` `fs.h` |

### 3.2 `IFileSystem`

Todos os comandos de caminho recebem `InLargeData<Path, BufferAttr_HipcPointer>` (Buffer X, `0x301` bytes; verificado `Vibeden/.../fs_i_filesystem.cpp:42-157`).

| Cmd | Nome | Status | Parâmetros CMIF | Evidência |
| ---: | --- | --- | --- | --- |
| `0` | `CreateFile` | `Implemented` | In X: `path[0x301]`; raw (16 B): `option: u32` (`0..4`, aceito 0/1), `pad: u32` (`4..8`), `size: i64` (`8..16`, `< 0` → `FS_INVALID_SIZE`). Exige diretório pai existente (`FS_PATH_NOT_FOUND` se ausente — em SD vazio o caller deve criar `/nxdiag` via `CreateDirectory` antes de criar `/nxdiag/report.json`). | verificado `fs_i_filesystem.cpp:21,42`, `cmif_serialization.h:141-148`; `libnx` `fs.h` (`fsFsCreateFile`) |
| `1` | `DeleteFile` | `Implemented` | In X: `path[0x301]`. | verificado `fs_i_filesystem.cpp:22,49`; `libnx` `fs.h` |
| `2` | `CreateDirectory` | `Implemented` | In X: `path[0x301]`. | verificado `fs_i_filesystem.cpp:23,55`; `libnx` `fs.h` |
| `3` | `DeleteDirectory` | `Implemented` | In X: `path[0x301]`. | verificado `fs_i_filesystem.cpp:24,62`; `libnx` `fs.h` |
| `4` | `DeleteDirectoryRecursively` | `Implemented` | In X: `path[0x301]`. | verificado `fs_i_filesystem.cpp:25,69`; `libnx` `fs.h` |
| `5` | `RenameFile` | `Implemented` | In X[0]: `old[0x301]`, In X[1]: `new[0x301]`. | verificado `fs_i_filesystem.cpp:26,83`; `libnx` `fs.h` |
| `6` | `RenameDirectory` | `Implemented` | In X[0]: `old[0x301]`, In X[1]: `new[0x301]`. | verificado `fs_i_filesystem.cpp:27,91`; `libnx` `fs.h` |
| `7` | `GetEntryType` | `Implemented` | In X: `path[0x301]`; Out raw: `u32` (`Directory = 0`, `File = 1`). | verificado `fs_i_filesystem.cpp:28,126`, `fs_filesystem.h:34-37`; `libnx` `fs.h` |
| `8` | `OpenFile` | `Implemented` | In X: `path[0x301]`, raw `mode: u32` (`Read=1`, `Write=2`, `AllowAppend=4`); Out: `IFile`. | verificado `fs_i_filesystem.cpp:29,99`, `fs_filesystem.h:14-21`; `libnx` `fs.h` |
| `9` | `OpenDirectory` | `Implemented` | In X: `path[0x301]`, raw `mode: u32` (`Directory=1`, `File=2`, `NotRequireFileSize=1<<31`); Out: `IDirectory`. | verificado `fs_i_filesystem.cpp:30,112`, `fs_filesystem.h:24-31`; `libnx` `fs.h` |
| `10` | `Commit` | `Implemented` | No-op bem-sucedido no SD (retorna `SUCCESS`). | verificado `fs_i_filesystem.cpp:31,137`; `libnx` `fs.h` |
| `11` | `GetFreeSpaceSize` | `Implemented` | In X: `path[0x301]`; Out raw: `i64`. | verificado `fs_i_filesystem.cpp:32,143`; `libnx` `fs.h` |
| `12` | `GetTotalSpaceSize` | `Implemented` | In X: `path[0x301]`; Out raw: `i64`. | verificado `fs_i_filesystem.cpp:33,151`; `libnx` `fs.h` |

### 3.3 `IFile` e `IDirectory` + Códigos `ErrorModule::Fs`

- **`IFile`** (verificado `Vibeden/.../fs_i_file.cpp:16-66`; 2ª fonte `libnx` `fs.h`):
  - `Read` (0): raw `option: u32`, pad 4 B, `offset: i64`, `size: i64`; Out B (`HipcMapAlias | AllowsNonSecure`); Out raw `bytes_read: i64`. Valida `OpenMode::Read` (`FS_READ_NOT_PERMITTED`), `offset >= 0` (`FS_INVALID_OFFSET`), `size >= 0` e `size <= out_buf.len()` (`FS_INVALID_SIZE`). Quando `offset > file_size`, retorna `FS_OUT_OF_RANGE` (desc `3005`); quando `offset == file_size`, retorna `Ok(0)` bytes.
  - `Write` (1): raw `option: u32` (`bit 0 = Flush`), pad 4 B, `offset: i64`, `size: i64`; In A (`HipcMapAlias | AllowsNonSecure`). Valida `OpenMode::Write` (`FS_WRITE_NOT_PERMITTED`), `offset >= 0`, `0 <= size <= in_buf.len()`, `checked_add(offset, size)` (`FS_INVALID_SIZE`). Se `offset + size > file_len` e `!mode.contains(AllowAppend)` → `FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND`.
  - `Flush` (2) → `flush_file(id)`.
  - `SetSize` (3): raw `size: i64` (`< 0` → `FS_INVALID_SIZE`; exige `OpenMode::Write`).
  - `GetSize` (4): Out raw `size: i64`.
- **`IDirectory`** (verificado `Vibeden/.../fs_i_directory.cpp:18-37`; 2ª fonte `libnx` `fs.h`):
  - Captura snapshot imutável `Vec<SdDirEntry>` no `OpenDirectory` com cursor `next_idx: usize`.
  - `Read` (0): Out raw `count: i64`, Out B (`HipcMapAlias`) de `DirectoryEntry` (`0x310` bytes cada): `name: [u8; 0x301]`, `pad0: [u8; 3]`, `entry_type: u8` (`0x304`), `pad1: [u8; 3]`, `file_size: i64` (`0x308`). Verificado `Vibeden/src/core/file_sys/fs_directory.h:14-31` e `libnx` `fs.h: FsDirectoryEntry`. Avança `next_idx` com `checked_add`, respeitando `out_buf.len() / 0x310`.
  - `GetEntryCount` (1): Out raw `i64` (número restante `entries.len().saturating_sub(next_idx)`).
- **Constantes `ErrorModule::Fs` (`mod = 2`):**
  - `FS_PATH_NOT_FOUND` (desc `1`), `FS_PATH_ALREADY_EXISTS` (desc `2`), `FS_OUT_OF_RANGE` (desc `3005`), `FS_INVALID_PATH` (desc `6002`), `FS_TOO_LONG_PATH` (desc `6003`), `FS_INVALID_CHARACTER` (desc `6004`), `FS_INVALID_PATH_FORMAT` (desc `6005`), `FS_INVALID_OFFSET` (desc `6061`), `FS_INVALID_SIZE` (desc `6062`), `FS_INVALID_OPEN_MODE` (desc `6072`), `FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND` (desc `6201`), `FS_READ_NOT_PERMITTED` (desc `6202`), `FS_WRITE_NOT_PERMITTED` (desc `6203`), `FS_PERMISSION_DENIED` (desc `6400`) — verificado `Vibeden/src/core/file_sys/errors.h:10-94`.
  - `FS_TARGET_LOCKED` (desc `7`, `2002-0007`, raw `0x0000_0E02`) — referência pública Switch/Atmosphère (`2002-0007`); ausente em `Vibeden/src/core/file_sys/errors.h`.

---

## 4. `set:sys` e `set` (`set.rs`)

- **`set:sys` (`ISystemSettingsServer`):** verificado `Vibeden/src/core/hle/service/set/system_settings_server.cpp:108-186`, `system_settings_server.h:55-111`, `settings_types.h:67-70,436-451,497-500`; 2ª fonte `libnx` `nx/include/switch/services/set.h` (`SetSysFirmwareVersion`, `setsysGetFirmwareVersion*`, `setsysGetColorSetId`, `setsysGetSerialNumber`):
  - `GetFirmwareVersion` (`3`) e `GetFirmwareVersion2` (`4`): Out C (`HipcPointer`, `0x100` bytes). Layout exato `FirmwareVersion` (`0x100` B):
    - `0x00`: `major: u8` (`19`), `0x01`: `minor: u8` (`0`), `0x02`: `micro: u8` (`1`), `0x03`: `pad: u8` (`0`),
    - `0x04`: `revision_major: u8` (`1`), `0x05`: `revision_minor: u8` (**`0` no cmd `3`**, `0`/`1` preservado no cmd `4` — `system_settings_server.cpp:110-112`), `0x06..0x08`: `pad: [u8; 2]`,
    - `0x08..0x28`: `platform: [u8; 0x20]` (`"NX\0..."`),
    - `0x28..0x68`: `version_hash: [u8; 0x40]` (ASCII hex determinístico),
    - `0x68..0x80`: `display_version: [u8; 0x18]` (`"19.0.1\0..."`),
    - `0x80..0x100`: `display_title: [u8; 0x80]` (`"NintendoSDK Firmware for NX 19.0.1-1.0\0..."`).
    - Rejeita buffer C `< 0x100` com `KERNEL_INVALID_SIZE` (ou `CMIF` buffer error).
  - `GetColorSetId` (`23`): Out raw `u32` (`BasicWhite = 0`, `BasicBlack = 1`, padrão `BasicBlack`).
  - `GetSerialNumber` (`68`): Out raw `[u8; 0x18]` (`"XAW10000000000\0..."`).
- **`set` (`ISettingsServer`):** verificado `settings_server.cpp:94-120`, `settings_server.h:28-38`, `settings_types.h:181-202,231-238,259-280`; 2ª fonte `libnx` `set.h` (`setGetLanguageCode`, `setGetAvailableLanguageCodes`, `setGetRegionCode`):
  - `GetLanguageCode` (`0`): Out raw `u64` (`EN_US = 0x0000_0053_552D_6E65`).
  - `GetAvailableLanguageCodes` (`1`): Out raw `i32` count + Out C (`HipcPointer`) de `u64`. Escreve `min(out_buf.len() / 8, 15)` códigos da tabela canônica (teto pré-4.0 `0xF` conforme `settings_server.cpp:19`).
  - `GetRegionCode` (`4`): Out raw `u32` (`SystemRegionCode::Usa = 1`).

---

## 5. `time:u` / `time:s` / `time:a` (`time.rs`)

- **Relógio determinístico (§3.1):** `SessionClock` guarda `base_posix_secs: i64` (padrão `1_735_689_600` = `2025-01-01T00:00:00Z`), `clock_source_id: [u8; 16]` (UUID fixo por sessão) e consome diretamente `ctx.system_tick()` + `ctx.platform().cntfrq_hz` (`19_200_000` Switch 1 / `31_250_000` Switch 2, `PlatformFacts`) — sem trait paralelo desconectado. **Nunca** chama `SystemTime::now()`.
- **Registro de portas:** `time:u` (User — padrão em `libnx`, `glue/glue.cpp:43`), `time:a` (Menu/Admin — `glue/glue.cpp:44`) e `time:s` (System — serviço de sistema, **não** alias de usuário) despacham para `TimeStaticService` preservando suas permissões distintas (`time:u` somente leitura; `time:a` escrita de local/user/timezone; `time:s` permissões de sistema, nunca invertidas).
- **`IStaticService`** (verificado `psc/time/static.cpp:46-54`; 2ª fonte `libnx` `time.h` / `services/time.c`):
  - `0` `GetStandardUserSystemClock` → `ISystemClock`
  - `1` `GetStandardNetworkSystemClock` → `ISystemClock`
  - `2` `GetStandardSteadyClock` → `ISteadyClock`
  - `3` `GetTimeZoneService` → `ITimeZoneService`
  - `4` `GetStandardLocalSystemClock` → `ISystemClock`
  - `20` `GetSharedMemoryNativeHandle` (`Implemented`) → retorna `OutObject::CopyHandle(time_shm_handle)` para `KSharedMemory` real de `0x1000` bytes (`owner_permission = RW`, `user_permission = R`), apoiado em `ctx.time_shared_memory_paddr()`.
- **Memória compartilhada `SharedMemoryStruct` (`0x1000` bytes):** verificado `Vibeden/src/core/hle/service/psc/time/shared_memory.h:24-50`, `service_manager.cpp:95-99`, `common.h:35-55` e `libnx` `source/services/time.c`. Cada campo usa `LockFreeAtomicType<T> { m_counter: u32, pad: u32 (para T alinhado a 8 B), m_value: [T; 2] }`:
  - `0x000`: `steady_time_points` (`SteadyClockTimePoint`, `0x18` B cada) — `m_counter = 1`, `m_value[1] = { time_point: base_time_ns /* 0 ns em ticks=0, equivalente a boot_time = raw_time - ticks_ns */, clock_source_id: SESSION_CLOCK_SOURCE_ID }` (UUID determinístico não nulo).
  - `0x038`: `local_system_clock_contexts` (`SystemClockContext`, `0x20` B cada) e `0x080`: `network_system_clock_contexts` (`SystemClockContext`, `0x20` B cada) — `m_counter = 1`, `m_value[1] = { offset: base_posix_secs /* segundos */, steady_time_point: { time_point: 0 /* s */, clock_source_id: SESSION_CLOCK_SOURCE_ID } }`. O `clock_source_id` **deve** casar com `steady_time_points.clock_source_id` (caso contrário `libnx` falha com `MAKERESULT(116, 102)` / `ResultClockMismatch`).
  - `0x0C8`: `automatic_corrections` (`m_counter: u32`, `m_value: [u8; 2]`, `pad: [u8; 2]`),
  - `0x0D0`: `continuous_adjustment_time_points` (`ContinuousAdjustmentTimePoint`, `0x38` B cada), padding até `0x1000`.
  - **Semântica *boot-once*:** `SessionClock::encode_shared_memory(&self) -> [u8; 0x1000]` (sem `ticks` nem `cntfrq_hz`) é gravado **uma única vez no boot da sessão** via `WriterId::HleService(0)` (e só atualizado se `SetCurrentTime` for implementado no futuro). **Nunca** reescrever a cada segundo virtual, pois `libnx` calcula `offset + (base_time_ns + armTicksToNs(armGetSystemTick())) / 1_000_000_000` diretamente (reescrever contaria `ticks_ns` em dobro).
- **Sub-interfaces:**
  - `ISystemClock::GetCurrentTime` (`0`): Out raw `i64` (`base_posix_secs.checked_add(elapsed_secs)`, verificado `psc/time/system_clock.cpp:22,32`).
  - `ISteadyClock::GetCurrentTimePoint` (`0`): Out raw `SteadyClockTimePoint` (`0x18` bytes: `time_point: i64` segundos monotônicos + `clock_source_id: [u8; 16]`; verificado `psc/time/steady_clock.cpp:23`, `psc/time/common.h:35-44`).
  - `ITimeZoneService::GetDeviceLocationName` (`0`): Out raw `LocationName` (`[u8; 0x24]`, `"UTC\0..."`; verificado `time_zone_service.cpp:25`, `common.h:75-76`).
  - `ITimeZoneService::ToCalendarTimeWithMyRule` (`101`): In raw `posix_time: i64`; Out raw `CalendarTime` (`0x08` B: `year: i16`, `month: i8` `1..=12`, `day: i8` `1..=31`, `hour: i8` `0..=23`, `minute: i8` `0..=59`, `second: i8` `0..=59`, `pad: u8`) + `CalendarAdditionalInfo` (`0x18` B: `day_of_week: i32` `0..=6` onde `0 = domingo`, `day_of_year: i32` `0..=365` zero-based, `name: [u8; 8] ("UTC\0")`, `is_dst: i32 (0)`, `ut_offset: i32 (0)`). Verificado `time_zone_service.cpp:36,139-148`, `common.h:56-73`. Conversão civil UTC pura com aritmética checked (sem dependências externas de fuso); valores fora do intervalo representável em `i16` retornam erro tipado de `ErrorModule::Time`.

---

## 6. `appletOE` / `appletAE` (`applet.rs`)

Verificado em `Vibeden/src/core/hle/service/am/service/` (`application_proxy_service.cpp`, `all_system_applet_proxies_service.cpp`, `application_proxy.cpp`, `common_state_getter.cpp`, `self_controller.cpp`, `window_controller.cpp`, `application_functions.cpp`) e `am_types.h`; 2ª fonte `libnx` `nx/source/services/applet.c` (`appletInitialize`).

- **Entrada:**
  - `appletOE`: `OpenApplicationProxy` (`0`, In `send_pid` + InCopyHandle processo → Out `IApplicationProxy`, `application_proxy_service.cpp:21,30`) e `OpenApplicationProxyWithFlags` (`10`, `flags` 0|2).
  - `appletAE`: `OpenSystemAppletProxy` (`100`), `OpenLibraryAppletProxyOld` (`200`), `OpenLibraryAppletProxy` (`201`) → retornam `IApplicationProxy` compatível (`all_system_applet_proxies_service.cpp:24-27`).
- **`IApplicationProxy`** (`application_proxy.cpp:30-41`):
  - `0` `GetCommonStateGetter`, `1` `GetSelfController`, `2` `GetWindowController`, `3` `GetAudioController`, `4` `GetDisplayController`, `11` `GetLibraryAppletCreator`, `20` `GetApplicationFunctions`, `1000` `GetDebugFunctions`.
- **Comandos mínimos para `libnx` `appletInitialize`:**
  - `ICommonStateGetter`:
    - `0` `GetEventHandle` (`common_state_getter.cpp:25,96`): retorna **OutCopyHandle `KEvent` real** (criado uma vez por sessão na arena do kernel, inicialmente `signaled = false`).
    - `1` `ReceiveMessage` (`common_state_getter.cpp:26,102`): desenfileira mensagem pendente ou retorna `AM_NO_MESSAGES` (`ErrorModule::Am = 128`, desc `3`; verificado `Vibeden/src/core/hle/service/am/am_results.h:14`).
    - `5` `GetOperationMode` (`common_state_getter.cpp:30`, `am_types.h:38-41`): Out `u8` (`Handheld = 0` ou `Docked = 1`, configurável; padrão `Handheld`).
    - `6` `GetPerformanceMode` (`common_state_getter.cpp:31`, `apm_controller.h:45-49`): Out `i32` (`Normal = 0` ou `Boost = 1`).
    - `9` `GetCurrentFocusState` (`common_state_getter.cpp:34`, `am_types.h:31-35`): Out `u8` (`InFocus = 1`).
  - `ISelfController` (`self_controller.cpp:40-42`, `self_controller.h:42-44`):
    - `11` `SetOperationModeChangedNotification` (`bool`), `12` `SetPerformanceModeChangedNotification` (`bool`), `13` `SetFocusHandlingMode` (`notify: bool, background: bool, suspend: bool`) → persistem flags em `AppletState`, retornam `SUCCESS`.
  - `IWindowController` (`window_controller.cpp:22-24,37-59`):
    - `1` `GetAppletResourceUserId` → Out `u64` (`aruid = 1` determinístico da sessão).
    - `10` `AcquireForegroundRights` → `SUCCESS`.
  - `IApplicationFunctions` (`application_functions.cpp:83`, `application_functions.h:51`):
    - `40` `NotifyRunning` → Out `bool` (`true`), marca `running_notified = true`.
  - `IAudioController`, `IDisplayController`, `ILibraryAppletCreator`, `IDebugFunctions`: sub-interfaces válidas com tabelas vazias na R2-B (qualquer comando cai em `Unimplemented` → `ServiceGapReport`).

---

## 7. `hid` (`hid.rs`)

Verificado em `Vibeden/src/core/hle/service/hid/hid_server.cpp:51-110`, `hid_server.h:40-133`, `applet_resource.cpp:19-35`, `Vibeden/src/hid_core/resources/shared_memory_format.h:248`; 2ª fonte `libnx` `hid.c` (`hidInitialize`, `padConfigureInput`).

- **`IHidServer`:**
  - `0` `CreateAppletResource` (`Implemented`): In `aruid: u64` + `send_pid` → Out sub-objeto `IAppletResource`.
  - Comandos **`StubOk` explícitos e contados** (necessários para `padConfigureInput`):
    - `100` `SetSupportedNpadStyleSet` (`u32`, `u64` aruid),
    - `102` `SetSupportedNpadIdType` (`u64` aruid, In X array `u32`),
    - `103` `ActivateNpad` (`u64` aruid),
    - `109` `ActivateNpadWithRevision` (`i32` rev, `u64` aruid),
    - `120` `SetNpadJoyHoldType` (`u64` aruid, `i64` hold_type),
    - `122` `SetNpadJoyAssignmentModeSingleByDefault` (`u32` npad_id, `u64` aruid).
- **`IAppletResource`:**
  - `0` `GetSharedMemoryHandle` (`Implemented`): retorna **OutCopyHandle `KSharedMemory` real** (`HID_SHARED_MEMORY_SIZE = 0x40000` bytes, `owner_permission = RW`, `user_permission = R`), apoiado em região física zerada alocada na inicialização da sessão (costura R2-C).

---

## 8. `apm` Mínimo e Política Declarativa de Stubs/Gaps (`stubs.rs`)

- **`apm`** (verificado `Vibeden/src/core/hle/service/apm/apm_interface.cpp:19-93`, `apm.cpp:21`; 2ª fonte `libnx` `apm.h`):
  - `0` `OpenSession` (`Implemented`) → Out sub-objeto `ISession`.
  - `1` `GetPerformanceMode` (`Implemented`) → Out `i32` (`PerformanceMode::Normal = 0`).
  - `ISession::SetPerformanceConfiguration` (`0`, `Implemented`): In `mode: i32, config: u32` → grava no estado de `apm` da sessão, retorna `SUCCESS`.
  - `ISession::GetPerformanceConfiguration` (`1`, `Implemented`): In `mode: i32` → Out `u32`.
- **Política declarativa de classificação (nunca falha silenciosa, `PRINCIPLES.md` / §14.1):**
  - **`Implemented`:** semântica real implementada; conta no histograma de chamadas.
  - **`StubOk`:** permitido **somente** para comandos sem saída estrutural obrigatória (sem handle, sem buffer de saída preenchido pelo serviço). Todo `StubOk` é registrado/deduplicado no `ServiceGapReport` com contagem e nome do catálogo (`R2-D`).
  - **`Unimplemented`:** retorna `ResultCode::KERNEL_NOT_IMPLEMENTED` (ou `SM_NOT_REGISTERED` em `sm::GetService` quando a porta não está registrada) e registra entrada completa no `ServiceGapReport` (interface, `cmd_id`, nome do `hos_catalog`, layout CMIF, amostra de payload).
- **API pública para `viberden-cli inspect` (`[CB5]`):** `viberden-hos::services` exporta `pub enum ServiceSupportStatus { Implemented, StubOk, Unimplemented, Unknown }` e `pub fn service_status(name: &str) -> ServiceSupportStatus` derivados da mesma tabela declarativa de serviços (nunca tabela duplicada).

| Serviço | Status na R2-B | Destino / Motivo |
| --- | --- | --- |
| `fsp-srv`, `set:sys`, `set`, `time:u`/`time:s`/`time:a`, `appletOE`/`appletAE`, `hid`, `apm` | `Implemented` (+ `StubOk` pontuais listados acima) | Caminho crítico de boot `libnx` + `nxdiag` FS/sistema. |
| `nvdrv`, `nvdrv:a`, `nvdrv:s`, `nvdrv:t` | `Unimplemented` | Frente GPU/NVDRV; abertura e ioctls visíveis no `ServiceGapReport`. |
| `vi:u`, `vi:m`, `vi:s` | `Unimplemented` | Frente D Rodada 2 (`vi` + fila de apresentação). |
| `pl:u`, `spsm`, `bpc`, `pcv`, `clkrst` | `Unimplemented` | `nxdiag` sonda e relata indisponibilidade/erros sem abortar; não fingir handles/clocks falsos. |

---

## 9. Costuras entre Frentes, Guardrails e Plano de Testes / Mutação

### 9.1 Costuras Exatas

- **Com R2-A (`viberden-hos::ipc` / `sm` / `ServiceGapReport`):**
  - `SvcEffect::IpcSendSyncRequest { session, port_name }` (`crates/viberden-hos/src/svc.rs:607-612`) roteia para o despachante de IPC fora de `KernelLock`.
  - Todos os serviços da R2-B implementam o trait canônico `ServiceHandler` definido em R2-A:
    - `fn interface_name(&self) -> &'static str` (nome canônico da interface, ex.: `"IFileSystem"`, `"ISystemClock"`, `"IApplicationProxy"`),
    - `fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse`,
    - `fn on_close(&mut self, ctx: &mut IpcContext<'_>)` (usado por `IFile`/`IDirectory` para liberar `SdFileId` e `open_dirs`).
  - `IpcContext<'_>` fornece: `create_event(signaled) -> Result<KernelObjectHandle, ResultCode>`, `create_shared_memory(KSharedMemory) -> Result<KernelObjectHandle, ResultCode>`, `record_stub_ok(interface, cmd_id)`, `record_unimplemented(interface, cmd_id, req)`, `system_tick() -> u64`, `platform() -> PlatformFacts`, `sd_fs(&mut self) -> &mut dyn VirtualSdFs`, `hid_shared_memory_paddr() -> Option<GuestPAddr>`, `time_shared_memory_paddr() -> Option<GuestPAddr>`. `IpcRequest<'_>` entrega `copy_handles: &[ResolvedHandle]` já resolvidos (distinguindo `CurrentProcess` de handles inválidos).
  - Saídas de objetos/handles usam `OutObject::{CopyHandle(KernelObjectHandle), MoveHandle(Option<KernelObjectHandle>), Interface(Box<dyn ServiceHandler>)}`. O despachante R2-A converte `OutObject::Interface` transparentemente em `KClientSession` (sessão normal) ou `domain_object_id` (sessão de domínio) e materializa `KernelObjectHandle` em `GuestHandle` — nenhum serviço da R2-B duplica lógica de sessão vs domínio.
- **Com R2-C (`viberden-cli` / `HostSdFs` / backing físico de `KSharedMemory`):**
  - `viberden-cli` implementa `HostSdFs: VirtualSdFs` sobre `--sd-dir`, invocando `NormalizedSdPath::parse` em **toda** entrada antes de qualquer chamada `std::fs` e conferindo que nenhum segmento resolve symlink fora de `--sd-dir`.
  - Na criação da `Session`, `viberden-host-mem` reserva e zera as regiões físicas de `0x40000` bytes (`hid`) e `0x1000` bytes (`time`, gravada uma única vez no boot via `SessionClock::encode_shared_memory(&self)` com `WriterId::HleService(0)`) e expõe os `GuestPAddr` via `IpcContext::hid_shared_memory_paddr()` / `time_shared_memory_paddr()` para construção dos `KSharedMemory` (`crates/viberden-hos/src/kernel_objects.rs:177-187`), sem que `viberden-hos` toque memória do host.
- **Com R2-D (`viberden-hw-spec::hos_catalog`):**
  - `ServiceGapReport` consulta `viberden_hw_spec::hos_catalog::lookup_command(interface, cmd_id)` (indexado por `ServiceHandler::interface_name()`) e `lookup_service_command(service, cmd_id)` para nomear todo `StubOk` e `Unimplemented`.
  - Teste unitário verifica que cada `(interface, cmd_id, name)` declarado nas tabelas da R2-B coincide exatamente com o `hos_catalog` (zero deriva manual).

### 9.2 Guardrails e Plano de Testes / Mutação (`cargo test` + `cargo-mutants`)

- **Guardrails de compilação:** `#![forbid(unsafe_code)]`, workspace lints (`unwrap_used`, `expect_used`, `panic`, `indexing_slicing`, `arithmetic_side_effects`, `cast_possible_truncation/wrap/sign_loss` = `deny`), cross-check `x86_64-pc-windows-msvc` e `aarch64-linux-android` verdes.
- **Suíte unitária obrigatória (diretamente sobre `viberden-hos::services`, sem dublês):**
  1. `result` & `sd_fs`: `ErrorModule::Settings == 105`, `Time == 116`, `Am == 128`, `Apm == 148`; matriz de rejeição de path traversal (`..`, `/.`, `/a/../b`, `\`, NUL embutido, sem `/` inicial, `//`, UTF-8 inválido, `> 0x300` bytes, `CON`, `prn.txt`, `COM1 .txt`, `LPT²`, `a:b`, `trailing.`); rejeição de `delete_dir("/")`, `delete_dir_recursively("/")`, `rename_dir("/", ...)` e `rename_dir("/a", "/a/b")`; round-trip de arquivo 4 MiB em `MemorySdFs`; `OpenMode` (`Read`/`Write`/`AllowAppend`), `IFile::Read` (`offset == file_size` → `0`, `offset > file_size` → `FS_OUT_OF_RANGE`), `TargetLocked` em delete/rename de arquivo ou diretório com descendente aberto, `SetSize` truncar/estender com zeros, limites `MAX_OPEN_FILES`/`MAX_OPEN_DIRS`, e ciclo `write -> on_close -> reopen/read -> delete` + `> 256` ciclos abrir/fechar comprovando zero vazamento de `SdFileId`.
  2. `fsp_srv`: despacho CMIF completo `SetCurrentProcess` → `OpenSdCardFileSystem` → `CreateFile` (conferindo `option` em `0..4`, padding `4..8`, `size: i64` em `8..16`)/`OpenFile`/`Write`/`Read`/`GetSize`/`SetSize`/`Flush` → `OpenDirectory`/`GetEntryCount`/`Read` conferindo offsets exatos de `DirectoryEntry` (`0x304`, `0x308`, tamanho `0x310`); `GetGlobalAccessLogMode` + `OutputAccessLogToSdCard` contado; `service_status` cobrindo todas as variantes de `ServiceSupportStatus`.
  3. `set`: `GetFirmwareVersion` (cmd 3 zera `revision_minor`) vs `GetFirmwareVersion2` (cmd 4 preserva `revision_minor`), buffer C curto rejeitado, `GetColorSetId`, `GetSerialNumber`, `GetLanguageCode`, `GetAvailableLanguageCodes` (cap `15` e buffer parcial), `GetRegionCode`.
  4. `time`: determinismo sem relógio do host (avançar ticks virtuais avança `GetCurrentTime` e `GetCurrentTimePoint` conforme `cntfrq_hz` Switch 1 e Switch 2); `GetSharedMemoryNativeHandle` (cmd `20`) devolvendo `KSharedMemory` de `0x1000` B + `SessionClock::encode_shared_memory(&self)` verificando offsets (`0x000`, `0x038`, `0x080`, `0x0C8`, `0x0D0`) e `m_counter == 1`; avançar ticks **sem** reescrever a shmem, aplicar a fórmula do consumidor `libnx` `offset + (base_time_ns + ticks_ns) / 1_000_000_000` e exigir equivalência exata com `ISystemClock::GetCurrentTime` em `t = 0`, `+1 s` e após salto grande de timer (`base_posix + elapsed` 1×, nunca 2×), mais teste negativo garantindo detecção de `clock_source_id` divergente (`MAKERESULT(116, 102)`); `ToCalendarTimeWithMyRule` em epoch `0` (`1970-01-01`), ano bissexto (`2024-02-29`), fim de ano (`2025-12-31T23:59:59Z`) e overflow rejeitado.
  5. `applet`: `appletOE` + `appletAE` → `IApplicationProxy` → `GetEventHandle` (devolve `KEvent` real na tabela de handles), `GetCurrentFocusState == 1`, `GetOperationMode`, `GetPerformanceMode`, `SetFocusHandlingMode`, `GetAppletResourceUserId`, `AcquireForegroundRights`, `NotifyRunning == true`.
  6. `hid` & `apm` & `stubs`: `CreateAppletResource` → `GetSharedMemoryHandle` devolvendo `KSharedMemory` real de `0x40000` bytes; `padConfigureInput` cmds contados como `StubOk`; `apm` `OpenSession` + `SetPerformanceConfiguration`/`GetPerformanceConfiguration`; serviços `Unimplemented` (`nvdrv`, `vi:u`, `pl:u`, `spsm`, `bpc`, `pcv`, `clkrst`) registrados no `ServiceGapReport` com nomes do `hos_catalog`.
- **Mutação (`cargo-mutants`):** rodar `--in-diff` em cada lote de implementação (`sd_fs.rs`, `fsp_srv.rs`, `set.rs`, `time.rs`, `applet.rs`, `hid.rs`, `stubs.rs`); meta de **0 mutantes sobreviventes** e **0 mutantes sem casamento**.
