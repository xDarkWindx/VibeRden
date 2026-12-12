# Fase 1 — Rodada 2 (R2-D): Catálogo HOS (`viberden-hw-spec`), Micro-NRO Sintético e Fechamento de `[D55]`

Desenho da frente **R2-D** do Degrau 1A (`nxdiag.nro`, `docs/architecture.md §1.2, §2, §14.1`).
Escopo 100% **Camada 1 pura** (`#![forbid(unsafe_code)]`, zero dependências C/OS/gráficas, zero `panic!`/`unwrap()` em dados do guest).

---

## 1. Fronteira de Camada e Mapa de Arquivos

| Arquivo | Crate / Camada | Responsabilidade |
| --- | --- | --- |
| `crates/viberden-hw-spec/src/hos_catalog.rs` | `viberden-hw-spec` (Camada 1) | Popula in-place o stub de 4 linhas já exportado em `lib.rs` com tabelas estáticas ordenadas de serviços, interfaces e comandos CMIF/TIPC HOS + lookups sem alocação |
| `crates/viberden-hos/src/loader/nro_fixture.rs` | `viberden-hos` (Camada 1) | Construtor puro de binários `NRO0`+`MOD0` sintéticos + 3 micro-NROs de fumaça E2E (sem toolchain C) |
| `crates/viberden-hos/Cargo.toml` + `src/loader/mod.rs` | `viberden-hos` (Camada 1) | Feature opcional `test-fixtures = []` expondo `nro_fixture` sob `#[cfg(any(test, feature = "test-fixtures"))]` |
| `crates/viberden-cpu-interp/src/softfloat.rs` + `exec_fp_simd.rs` | `viberden-cpu-interp` (Camada 1) | `[D55]`: propagação de `Fpsr::IOC_BIT` em `sNaN` para `FRINT*` (`S`/`D`, `DN=0/1`) |
| `crates/viberden-cpu-oracle/src/harness.rs` | `viberden-cpu-oracle` (Camada 1) | `[D55]`: documentação explícita em `DEFAULT_NOT_COMPARED` dos bits cumulativos de `FPSR` |

### Decisão de visibilidade do `nro_fixture` (sem duplicação e sem poluir binário de produção)
- Em `crates/viberden-hos/Cargo.toml`: adicionar `[features] test-fixtures = []` (desligada por padrão).
- Em `crates/viberden-hos/src/loader/mod.rs`: `#[cfg(any(test, feature = "test-fixtures"))] pub mod nro_fixture;`.
- Consumidores (`viberden-cli`, `viberden-cpu-dynarmic`) ativam `viberden-hos = { path = "../viberden-hos", features = ["test-fixtures"] }` **apenas em `[dev-dependencies]`**.
- Resultado: testes unitários de `viberden-hos` e testes de integração de `viberden-cli`/`viberden-cpu-dynarmic` compartilham um único construtor, enquanto o binário de produção (`viberden-cli` release) não compila nenhum código de fixture.

---

## 2. Catálogo Declarativo HOS (`viberden-hw-spec::hos_catalog`)

### 2.1 Tipos e API (zero alocação em heap)
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CommandCatalogEntry {
    pub cmd_id: u32,
    pub name: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterfaceCatalogEntry {
    pub interface: &'static str,
    pub commands: &'static [CommandCatalogEntry],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ServiceCatalogEntry {
    pub name: &'static str,
    pub root_interface: &'static str,
    pub tipc_interface: Option<&'static str>,
}
```

- `pub const SERVICES: &[ServiceCatalogEntry]` — estritamente ordenado por `name` (ordem lexicográfica ASCII/UTF-8).
- `pub const INTERFACES: &[InterfaceCatalogEntry]` — estritamente ordenado por `interface`; cada `commands` estritamente ordenado por `cmd_id`.
- `pub fn lookup_service(name: &str) -> Option<&'static ServiceCatalogEntry>`: `SERVICES.binary_search_by_key(&name, |e| e.name).ok().and_then(|i| SERVICES.get(i))`.
- `pub fn lookup_command(interface: &str, cmd_id: u32) -> Option<&'static str>`: API canônica por nome de interface (`binary_search_by_key` em `INTERFACES` seguido de `binary_search_by_key` em `commands`), consumida por `R2-A` e `R2-B`.
- `pub fn lookup_service_command(service: &str, cmd_id: u32) -> Option<&'static str>`: atalho canônico `lookup_service(service).and_then(|s| lookup_command(s.root_interface, cmd_id))` para consultas por nome de serviço raiz (`R2-A`/`R2-B`).
- Zero `Vec`/`String`/`HashMap`, zero indexação direta (`slice::get` em todo acesso, respeitando `clippy::indexing_slicing = "deny"`).

### 2.2 Cobertura de Serviços, Interfaces e Fontes Verificadas

Graus de evidência:
- **Fonte 1 (primária):** `verificado arquivo:linha` em `E:\GitRepos\Vibeden\src\core\hle\service\`.
- **Fonte 2 (independente):** cabeçalhos/implementações `libnx` (`switch/services/*.h`, `source/services/*.c`) — marcados como `hipótese` onde não há checkout local de `libnx` montado neste workspace (a conferir na implementação se `libnx` for montado).

| Serviço (`SERVICES`) | Interface(s) (`INTERFACES`) | Comandos-chave (ID → nome) | Fonte 1 (`Vibeden`, verificado) | Fonte 2 (`libnx`, hipótese) |
| --- | --- | --- | --- | --- |
| `sm:` | `sm::IUserInterface` (CMIF), `sm::IUserInterface::tipc` (TIPC) | `0: Initialize`, `1: GetService`, `2: RegisterService`, `3: UnregisterService`, `4: DetachClient`, `65000..65006, 65100..65101: Atmosphere*` | `sm/sm.cpp:270-301` | `source/services/sm.c` (`smInitialize`, `smGetService`) |
| `fsp-srv` | `fsp-srv::IFileSystemProxy`, `fsp-srv::IFileSystem`, `fsp-srv::IFile`, `fsp-srv::IDirectory` | Proxy: `1/210: SetCurrentProcess`, `18: OpenSdCardFileSystem`, `51: OpenSaveDataFileSystem`, `200: OpenDataStorageByCurrentProcess`, `1005: GetGlobalAccessLogMode`, `1006: OutputAccessLogToSdCard`; FS: `0: CreateFile`, `1: DeleteFile`, `2: CreateDirectory`, `7: GetEntryType`, `8: OpenFile`, `9: OpenDirectory`, `10: Commit`, `11: GetFreeSpaceSize`, `12: GetTotalSpaceSize`; File: `0: Read`, `1: Write`, `2: Flush`, `3: SetSize`, `4: GetSize`; Dir: `0: Read`, `1: GetEntryCount` | `filesystem/fsp/fsp_srv.cpp:54-166`, `fs_i_filesystem.cpp:20-39`, `fs_i_file.cpp:16-26`, `fs_i_directory.cpp:18-22` | `source/services/fs.c` (`fsOpenSdCardFileSystem`, `fsFsCreateFile`, `fsFileWrite`) |
| `set` | `set::ISettingsServer` | `0: GetLanguageCode`, `1: GetAvailableLanguageCodes`, `2: MakeLanguageCode`, `3: GetAvailableLanguageCodeCount`, `4: GetRegionCode`, `11: GetDeviceNickName` | `set/settings_server.cpp:94-111` | `source/services/set.c` (`setGetLanguageCode`, `setGetRegionCode`) |
| `set:sys` | `set:sys::ISystemSettingsServer` | `0: SetLanguageCode`, `3: GetFirmwareVersion`, `4: GetFirmwareVersion2`, `13: GetExternalSteadyClockSourceId`, `15: GetUserSystemClockContext`, `23: GetColorSetId`, `37: GetSettingsItemValueSize`, `38: GetSettingsItemValue`, `68: GetSerialNumber` | `set/system_settings_server.cpp:120-186` | `source/services/set.c` (`setsysGetFirmwareVersion`, `setsysGetSerialNumber`) |
| `time:u`, `time:s`, `time:a` | `time::IStaticService`, `time::ISystemClock`, `time::ISteadyClock`, `time::ITimeZoneService` | Static: `0: GetStandardUserSystemClock`, `1: GetStandardNetworkSystemClock`, `2: GetStandardSteadyClock`, `3: GetTimeZoneService`, `4: GetStandardLocalSystemClock`, **`20: GetSharedMemoryNativeHandle`** (obrigatório p/ `libnx timeInitialize`), `400: GetClockSnapshot`; SysClk: `0: GetCurrentTime`, `2: GetSystemClockContext`; Steady: `0: GetCurrentTimePoint`, `100: GetRtcValue`; TZ: `0: GetDeviceLocationName`, `100: ToCalendarTime`, `101: ToCalendarTimeWithMyRule`, `201: ToPosixTime` | `psc/time/static.cpp:46-69,126`, `system_clock.cpp:21-29`, `steady_clock.cpp:22-32`, `time_zone_service.cpp:24-41` | `source/services/time.c` (`timeInitialize`, `timeGetCurrentTime`, `timeToCalendarTimeWithMyRule`) |
| `appletOE`, `appletAE` | `appletOE::IApplicationProxyService`, `appletAE::IAllSystemAppletProxiesService`, `am::IApplicationProxy`, `am::ICommonStateGetter`, `am::ISelfController`, `am::IWindowController`, `am::IAudioController`, `am::IDisplayController`, `am::ILibraryAppletCreator`, `am::IApplicationFunctions`, `am::IDebugFunctions` | ProxySvc (`appletOE`): `0: OpenApplicationProxy`, `10: OpenApplicationProxyWithFlags`; AllSys (`appletAE`): `100: OpenSystemAppletProxy`, `200: OpenLibraryAppletProxyOld`, `201: OpenLibraryAppletProxy`; Proxy: `0..4, 10, 11, 20, 40, 60, 1000`; CommonState: `0: GetEventHandle`, `1: ReceiveMessage`, `5: GetOperationMode`, `6: GetPerformanceMode`, `9: GetCurrentFocusState`; SelfCtrl: `0: Exit`, `1: LockExit`, `11: SetOperationModeChangedNotification`, `12: SetPerformanceModeChangedNotification`, `13: SetFocusHandlingMode`, `16: SetOutOfFocusSuspendingEnabled`, `40: CreateManagedDisplayLayer`; WindowCtrl: `1: GetAppletResourceUserId`, `10: AcquireForegroundRights`; AppFn: `1: PopLaunchParameter`, `40: NotifyRunning` | `am/service/application_proxy_service.cpp:20-25`, `all_system_applet_proxies_service.cpp:23-38`, `application_proxy.cpp:29-45`, `common_state_getter.cpp:24-45`, `self_controller.cpp:32-51`, `window_controller.cpp:20-26`, `audio_controller.cpp:15`, `display_controller.cpp:18`, `library_applet_creator.cpp:173`, `application_functions.cpp:57-83`, `debug_functions.cpp:14` | `source/services/applet.c` (`appletInitialize`, `appletGetOperationMode`, `appletNotifyRunning`) |
| `hid` | `hid::IHidServer`, `hid::IAppletResource` | HidServer: `0: CreateAppletResource`, `1: ActivateDebugPad`, `11: ActivateTouchScreen`, `21: ActivateMouse`, `31: ActivateKeyboard`, `51: ActivateXpad`, `60..84: *SixAxisSensor*`, `100: SetSupportedNpadStyleSet`, `102: SetSupportedNpadIdType`, `103: ActivateNpad`, `109: ActivateNpadWithRevision`, `120: SetNpadJoyHoldType`, `122: SetNpadJoyAssignmentModeSingleByDefault`; AppletRes: `0: GetSharedMemoryHandle` | `hid/hid_server.cpp:51-109`, `hid/applet_resource.cpp:19-20` | `source/services/hid.c` (`hidInitialize`, `hidCreateAppletResource`, `hidActivateNpad`) |
| `apm` | `apm::IManager`, `apm::ISession` | Manager: `0: OpenSession`, `1: GetPerformanceMode`, `6: IsCpuOverclockEnabled`; Session: `0: SetPerformanceConfiguration`, `1: GetPerformanceConfiguration`, `2: SetCpuOverclockEnabled` | `apm/apm_interface.cpp:19-24`, `70-75` | `source/services/apm.c` (`apmInitialize`, `apmSetPerformanceConfiguration`) |
| `nvdrv`, `nvdrv:a`, `nvdrv:s`, `nvdrv:t` | `nvdrv::INvDrvServices` | `0: Open`, `1: Ioctl`, `2: Close`, `3: Initialize`, `4: QueryEvent`, `5: MapSharedMem`, `6: GetStatus`, `8: SetAruid`, `9: DumpGraphicsMemoryInfo`, `11: Ioctl2`, `12: Ioctl3`, `13: SetGraphicsFirmwareMemoryMarginEnabled` | `nvdrv/nvdrv.cpp:112-115`, `nvdrv/nvdrv_interface.cpp:276-293` | `source/services/nv.c` (`nvInitialize`, `nvOpen`, `nvIoctl`) |
| `vi:u`, `vi:m`, `vi:s` | `vi::IApplicationRootService`, `vi::IManagerRootService`, `vi::ISystemRootService`, `vi::IApplicationDisplayService` | Root: `vi:u`→`0`, `vi:s`→`1`, `vi:m`→`2` (`GetDisplayService`); Display: `100: GetRelayService`, `101: GetSystemDisplayService`, `102: GetManagerDisplayService`, `1000: ListDisplays`, `1010: OpenDisplay`, `1011: OpenDefaultDisplay`, `1020: CloseDisplay`, `1102: GetDisplayResolution`, `2020: OpenLayer`, `2021: CloseLayer`, `2030: CreateStrayLayer`, `5202: GetDisplayVsyncEvent` | `vi/application_root_service.cpp:20-24`, `manager_root_service.cpp:21-29`, `system_root_service.cpp:19-23`, `application_display_service.cpp:25-51` | `source/services/vi.c` (`viInitialize`, `viOpenDisplay`, `viOpenLayer`) |
| `pl:u`, `spsm`, `bpc`, `pcv`, `clkrst` | `pl::ISharedFontManager`, `spsm::IPowerStateInterface`, `bpc::IBoardPowerControlManager`, `pcv::IPcvService`, `clkrst::IClkrstManager` | Registrados em `SERVICES`/`INTERFACES` com seus comandos base de `Vibeden` para cobertura 1:1 com a varredura de `nxdiag.nro` e `R2-B` | `ns/ns.cpp:98`, `omm/omm.cpp:21`, `omm/power_state_interface.cpp:12`, `bpc/bpc.cpp:17,120`, `pcv/pcv.cpp:18,174,177` | `source/services/{pl,spsm,bpc,pcv,clkrst}.c` |

*Nota de completude:* cada tabela inclui todos os comandos listados nas respectivas `FunctionInfo` de `Vibeden` acima (não só o subconjunto ilustrativo da coluna resumo), mantendo invariantes de ordenação e unicidade garantidos por teste unitário.

---

## 3. Construtor de Micro-NRO Sintético (`viberden-hos::loader::nro_fixture`)

Alinhado a `docs/architecture.md §14.1` item 7: micro-fixtures puros em Rust (zero toolchain C), estritamente para testes de regressão E2E de loader + kernel + serviços + CPU (`InterpA64` e `DynarmicA64`), sem duplicar `nxdiag`/`amberlith`.

### 3.1 Layout Binário Produzido (`NRO0` + `MOD0`)
- Passa por `NroImage::parse` (`crates/viberden-hos/src/loader/nro.rs:149`) e `load_nro_into_page_table` (`nro.rs:336`) de forma idêntica a um `.nro` real do Switch:
  - `0x00..0x04`: instrução A64 `B +entry_offset` (`0x1400_0027` quando `MOD0` está em `0x80` e código inicia em `0x9C`; `0x1400_0020` quando `MOD0` está ausente e código inicia em `0x80`).
  - `0x04..0x08`: `mod_offset` (`0x80` por padrão quando `include_mod0 = true`, ou `0`).
  - `0x10..0x80`: cabeçalho `NRO0` (`magic = b"NRO0"`, `size` alinhado a `0x1000`, descritores `.text`, `.ro`, `.data`, `bss_size` alinhado a `0x1000`, `build_id` determinístico de 32 bytes em `0x40..0x60`).
  - `0x80..0x9C` (quando `include_mod0 = true`): cabeçalho `MOD0` válido (`magic = b"MOD0"`, `dynamic_offset`, `bss_start_offset`, `bss_end_offset` relativos a `mod_offset`, com `bss_end >= bss_start` e `eh_frame_hdr_end >= start`).
  - `.text` (`[0x0000..text_size)`): cabeçalho + `MOD0` + instruções A64 codificadas em little-endian, preenchido com `0` até múltiplo de `GUEST_PAGE_SIZE` (`0x1000`).
  - `.rodata` (opcional, alinhado a `0x1000`): strings/constantes (ex.: `"ok"`, `"sm:"`, `"fsp-srv"`, `"/nxdiag/report.json"`, payload JSON).
  - `.data` (opcional, alinhado a `0x1000`) + `.bss` (`bss_size`, zerado pelo protocolo 3-step `PendingZero`).
- API pública do módulo (sob `cfg(any(test, feature = "test-fixtures"))`):
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  pub struct SyntheticNroSpec<'a> {
      pub text_insns: &'a [u32],
      pub rodata: &'a [u8],
      pub data: &'a [u8],
      pub bss_size: u32,
      pub include_mod0: bool,
      pub build_id: [u8; 32],
  }

  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  pub struct SyntheticNroLayout {
      pub entry_offset: u32,    // 0x9C (com MOD0) ou 0x80 (sem MOD0)
      pub text_size: u32,       // alinhado a GUEST_PAGE_SIZE
      pub rodata_offset: u32,   // offset VA/arquivo de .rodata
      pub data_offset: u32,     // offset VA/arquivo de .data
      pub bss_offset: u32,      // offset VA de .bss
      pub total_file_size: u32, // tamanho total do binário NRO0
  }

  pub fn compute_synthetic_nro_layout(spec: &SyntheticNroSpec<'_>) -> Result<SyntheticNroLayout, LoaderError>;
  pub fn build_synthetic_nro(spec: &SyntheticNroSpec<'_>) -> Result<(Vec<u8>, SyntheticNroLayout), LoaderError>;
  ```
- Toda aritmética de layout usa `checked_add`/`checked_mul`/alinhamento explícito com `GUEST_PAGE_SIZE`, retornando `Err(LoaderError::...)` em overflow, `text_insns.is_empty()` (`EmptySegment`) ou `bss_size` desalinhado (`Misaligned`), sem `unwrap()`.
- Helpers enxutos de codificação A64 (`enc_movz`, `enc_movk`, `enc_adr`, `enc_add_imm`, `enc_sub_imm`, `enc_ldr_u64`, `enc_str_u64`, `enc_ldr_u32`, `enc_str_u32`, `enc_ldaxr_u32`, `enc_stlxr_u32`, `enc_svc`, `enc_b`, `enc_cbz`, `enc_cbnz`, `enc_mrs_tpidrro`, `enc_ret`) privados ou `pub(crate)` dentro de `nro_fixture.rs` (`enc_ldaxr_u32`/`enc_stlxr_u32` implementam o loop LL/SC de CAS do mutex ARMv8.0 sem depender de LSE).
- Os 3 micro-NROs são expostos como funções puras falíveis (`pub fn micro_nro_sysinfo_debug() -> Result<(Vec<u8>, SyntheticNroLayout), LoaderError>`, `pub fn micro_nro_nxdiag_sd_export() -> Result<(Vec<u8>, SyntheticNroLayout), LoaderError>`, `pub fn micro_nro_multithread_mutex() -> Result<(Vec<u8>, SyntheticNroLayout), LoaderError>`), mantendo `nro_fixture.rs` 100% livre de `unwrap`/`expect`/`panic`/fallback silencioso sob `cargo clippy --all-targets --all-features -p viberden-hos -- -D warnings -F unsafe_code`, junto das constantes determinísticas (`MICRO_NRO_EXPORT_PATH = "/nxdiag/report.json"`, `MICRO_NRO_EXPORT_PAYLOAD`, `MICRO_NRO_MUTEX_ITERATIONS`).

### 3.2 Os 3 Micro-NROs de Fumaça E2E

| Fixture | Fluxo A64 + SVCs/IPC exercitados | Asserções E2E | Backends |
| --- | --- | --- | --- |
| **`micro_nro_sysinfo_debug`** | `svcGetInfo(TotalMemorySize = 6, current_process, 0)` (`SVC 0x29`) → salva resultado em `.bss` → `svcQueryMemory(&mem_info, &page_info, code_va)` (`SVC 0x06`) → `svcOutputDebugString("ok", 2)` (`SVC 0x27`) → `svcExitProcess()` (`SVC 0x07`) | `TotalMemorySize` bate com `PlatformFacts::SWITCH1`, `MemoryInfo.state == Code` e `perm == READ_EXECUTE`, log de debug contém `"ok"`, término limpo `Exited` | `InterpA64` + `DynarmicA64` |
| **`micro_nro_nxdiag_sd_export`** | `svcConnectToNamedPort("sm:")` (`SVC 0x1F`) → monta CMIF `Initialize` (`cmd 0`, `send_pid`) + `svcSendSyncRequest` (`SVC 0x21`) → `GetService("fsp-srv")` (`cmd 1`) → `fsp-srv::SetCurrentProcess` (`cmd 1`, `send_pid`) → `OpenSdCardFileSystem` (`cmd 18`) → **`IFileSystem::CreateDirectory("/nxdiag")` (`cmd 2`)** → `IFileSystem::CreateFile("/nxdiag/report.json", size, 0)` (`cmd 0`) → `OpenFile("/nxdiag/report.json", Write\|Append)` (`cmd 8`) → `IFile::Write(0, json_bytes)` (`cmd 1`) → `IFile::Flush()` (`cmd 2`) → `svcCloseHandle` (`SVC 0x16`) em **todos** os handles abertos (`file`, `fs`, `fsp-srv`, `sm:`) → `svcExitProcess()` (`SVC 0x07`) | Partindo de um **SD 100% vazio**: cada IPC retorna `ResultCode::SUCCESS`; `MemorySdFs` (e o teste E2E `--sd-dir` em disco) contém exatamente 1 arquivo `/nxdiag/report.json` com bytes exatos do payload; todos os handles / `SdFileId` fechados (`open_files == 0`, 0 handles vazados); execução dual-CPU em **kernel único** (`verify-base`: `InterpA64` + `DynarmicA64`) com **0 divergências** | `InterpA64` **e** `DynarmicA64` (kernel único `verify-base` + `--sd-dir`) |
| **`micro_nro_multithread_mutex`** | Thread principal grava estado inicial em `.bss`, chama `svcCreateThread(worker_pc, arg, stack_top, prio, core)` (`SVC 0x08`) + `svcStartThread` (`SVC 0x09`); ambas disputam mutex em `.bss` usando CAS + `svcArbitrateLock` (`SVC 0x1A`) / `svcArbitrateUnlock` (`SVC 0x1B`) para incrementar contador compartilhado N vezes; principal aguarda término da worker com `svcWaitSynchronization(&worker_handle, 1, timeout)` (`SVC 0x18`), confere soma final na RAM compartilhada e chama `svcExitProcess()` (`SVC 0x07`) | Soma final == `2 * N` sem perda de incremento; `svcWaitSynchronization` retorna índice `0`; worker encerra via `svcExitThread` (`SVC 0x0A`) | `InterpA64` + `DynarmicA64` |

---

## 4. Fechamento de `[D55]` (`claudao-viberden #44` — `FPSR.IOC` em `FRINT*` `sNaN` e `DEFAULT_NOT_COMPARED`)

### 4.1 Diagnóstico Verificado no Código
- Em `crates/viberden-cpu-interp/src/softfloat.rs:1275-1322`, `frint_f32`, `frint_f64`, `frint_exact_f32` e `frint_exact_f64` chamam `process_nan_1_f32` / `process_nan_1_f64` (`softfloat.rs:250-260`) para quietar NaNs, mas **não** sinalizam `Invalid Operation` quando o operando é `sNaN` (`is_snan_f32`/`is_snan_f64`, `softfloat.rs:197-199, 225-227`).
- Em `crates/viberden-cpu-interp/src/exec_fp_simd.rs:664-727`, `execute_fp1` acumula apenas `Fpsr::IXC_BIT` (`exec_fp_simd.rs:722-725`) em `Fp1Op::RintX`, deixando `Fpsr::IOC_BIT` (`0x0000_0001`, `crates/viberden-types/src/cpu/context.rs:205`) zerado em `sNaN`.
- Em `DynarmicA64`, `FRINT*` em `sNaN` seta `FPSR.IOC = 1`, causando divergência sob `ComparePolicy::x64_verify()` nos repros exatos do `#44`: `0x7F8A_F89C` (`f32` `sNaN`) e `0x7FF3_1006_AFDF_0BB7` (`f64` `sNaN`).

### 4.2 Decisão: Opção A vs Opção B
- **Opção A (Escolhida):**
  1. Em `softfloat.rs`, unificar `frint_f32`/`frint_exact_f32` e `frint_f64`/`frint_exact_f64` em `frint_f32(bits: u32, mode: FrintMode, dn: bool, exact: bool) -> FrintResult<u32>` e `frint_f64(bits: u64, mode: FrintMode, dn: bool, exact: bool) -> FrintResult<u64>`, onde `pub(crate) struct FrintResult<T> { pub(crate) bits: T, pub(crate) ixc: bool, pub(crate) ioc: bool }` (elimina caminhos NaN duplicados, evita campos mortos e mantém `cargo-mutants` com 0 sobreviventes):
     - Se `is_nan_f32(bits)` / `is_nan_f64(bits)`: `bits = quiet_nan_*(bits, dn)`, `ixc = false`, `ioc = is_snan_*(bits)` (tanto para `DN=0` quanto `DN=1`, conforme ARMv8-A `FPRoundInt` → `FPProcessNaNs` → `FPProcessException(FPExc_InvalidOp)`). Para `qNaN`, `ioc = false` e `ixc = false`.
     - Caso contrário: `ioc = false`, `ixc = exact && (rounded != bits)`.
  2. Em `exec_fp_simd.rs` (`execute_fp1`, linhas 664-727), acumular `Fpsr::IOC_BIT` quando `res.ioc` e `Fpsr::IXC_BIT` quando `res.ixc` via OR bit-a-bit (`ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | bits_to_set)`) em todas as variantes `Fp1Op::Rint{N,P,M,Z,A,X,I}` (`S` e `D`, passando `exact = matches!(op, Fp1Op::RintX)`).
  3. Em `crates/viberden-cpu-oracle/src/harness.rs:33-58` (`DEFAULT_NOT_COMPARED`), adicionar entrada explícita esclarecendo que `ComparePolicy::x64_verify()` mantém `FPSR_X64_MASK` (`0x0800_009F`) ativo por padrão, que testes de ops FP não-`FRINT` estreitam `fpsr_mask` via opt-in, e registrando **dono** (`Frente A — viberden-cpu-interp`) e **marco de validade** (`Fase 1 — antes do Degrau 1B / amberlith`, cobrado por teste conforme `AGENTS.md §4`):
     ```rust
     NotComparedEntry {
         field: "FPSR[7,4:0] (opt-in narrowing on non-FRINT FP ops)",
         reason: "ComparePolicy::x64_verify() keeps FPSR_X64_MASK enabled by default (covering QC, FRINTX IXC, and FRINT* sNaN IOC); tests exercising non-FRINT FP ops (FADD/FSUB/FMUL/FDIV/FMADD/FSQRT/FCVT) narrow fpsr_mask explicitly via opt-in until InterpA64 accumulates their IEEE-754 flags ([D55], owner: Frente A / viberden-cpu-interp, expiry: Fase 1 before Degrau 1B / amberlith)",
     },
     ```
- **Opção B (Rejeitada):** excluir `FPSR.IOC` em `DEFAULT_NOT_COMPARED` sem atualizar `InterpA64`. Rejeitada porque mascara divergência real em `FRINT*` que custa ~25 LOC para corrigir com fidelidade arquitetural completa.

---

## 5. Costuras Entre Frentes (R2-A / R2-B / R2-C)

- **Com `R2-A` (`IPC` / `sm:` / `ServiceGapReport`):** `ServiceGapReport` consulta `viberden_hw_spec::hos_catalog::{lookup_service, lookup_command, lookup_service_command}` para resolver nomes de serviços/comandos desconhecidos sem alocação e sem tabela duplicada em `viberden-hos`.
- **Com `R2-B` (serviços `fsp-srv`, `set:sys`, `set`, `time`, `appletOE`/`appletAE`, `hid`, `apm`, `nvdrv`, `vi`):** nomes de serviço, nomes de interface e `cmd_id`s coincidem 1:1 com `hos_catalog`. As tabelas declarativas de `R2-B` validam em teste unitário que todo `(interface, cmd_id)` implementado existe em `hos_catalog::lookup_command`.
- **Com `R2-C` (`hbloader` ABI, `GuestMachine`, `viberden-cli run`/`inspect`):**
  - `viberden-cli inspect` usa `hos_catalog::lookup_service` para classificar entradas SAC do NPDM (conhecido vs desconhecido, interface raiz).
  - Testes de integração em `viberden-cli` e `viberden-cpu-dynarmic` consomem `viberden_hos::loader::nro_fixture` (via feature `test-fixtures` em `[dev-dependencies]`) para executar os 3 micro-NROs em `InterpA64` e `DynarmicA64` (`verify-base`).

---

## 6. Guardrails, Plano de Testes e Mutação (`cargo-mutants`)

### Guardrails obrigatórios
- `#![forbid(unsafe_code)]` em todos os crates tocados.
- Lints do workspace (`Cargo.toml:45-78`): zero `unwrap`/`expect`/`panic`/`indexing_slicing`/`arithmetic_side_effects`/`cast_possible_truncation`/`cast_possible_wrap`/`cast_sign_loss`/`allow_attributes` em código de produção.
- Cross-check obrigatório: `cargo check --target x86_64-pc-windows-msvc` e `cargo check --target aarch64-linux-android` nos crates puros.

### Plano de testes (todos sobre o componente real de produção, zero leitura de `.rs`)
1. **`viberden-hw-spec::hos_catalog`:**
   - Integridade estrutural: `SERVICES` e `INTERFACES` estritamente ordenados, zero duplicatas de nome ou `cmd_id`, zero strings vazias, todo `root_interface`/`tipc_interface` resolve em `INTERFACES`.
   - Lookups positivos e negativos (`sm:`, `fsp-srv`, `set:sys`, `time:u`, `appletOE`, `hid`, `apm`, `nvdrv`, `vi:u`, sub-interfaces `IFileSystem`/`IFile`/`IDirectory`/`ISystemClock`/`ICommonStateGetter`, TIPC `sm::IUserInterface::tipc`, nome ausente, `cmd_id` ausente).
2. **`viberden-hos::loader::nro_fixture`:**
   - Round-trip `build_synthetic_nro` → `NroImage::parse` → `plan_nro_load` → `load_nro_into_page_table` (com e sem `MOD0`, com e sem `.ro`/`.data`/`.bss`).
   - Rejeição fail-closed de entradas inválidas (ex.: `bss_size` desalinhado ou `text_insns` vazio).
   - Execução dos 3 micro-NROs (`micro_nro_sysinfo_debug`, `micro_nro_nxdiag_sd_export` partindo de SD 100% vazio com `CreateDirectory("/nxdiag")` + `open_files == 0`, `micro_nro_multithread_mutex`) em `InterpA64` e, para `micro_nro_nxdiag_sd_export`, no teste E2E dual-CPU em **kernel único** (`verify-base`: `InterpA64` + `DynarmicA64`) + `--sd-dir` (0 divergências, 1 arquivo em disco com bytes exatos, todos os handles fechados) após integração com `R2-A`/`R2-B`/`R2-C`.
3. **`[D55]` (`viberden-cpu-interp` + `viberden-cpu-oracle`):**
   - `softfloat.rs`: `0x7F8A_F89C` (`f32` `sNaN`) e `0x7FF3_1006_AFDF_0BB7` (`f64` `sNaN`) retornam `ioc == true`, `ixc == false` e quiet NaN correto em `DN=0` e `DN=1`; `qNaN` e finitos retornam `ioc == false`.
   - `exec_fp_simd.rs`: atualizar `scalar_frintx_nans_fpsr_cumulative_and_non_ixc_siblings` (`exec_fp_simd.rs:1669`) para validar `Fpsr::IOC_BIT` em `sNaN` e `0` em `qNaN` em todos os `FRINT{N,P,M,Z,A,X,I}` (`S`/`D`), mais preservação cumulativa (`QC | IOC` permanece ligado em chamada subsequente, matando mutante `|` → `^`).
   - `viberden-cpu-oracle` / `verify_base_oracle`: teste diferencial `InterpA64` vs `DynarmicA64` em `FRINTX`/`FRINTN` sobre `0x7F8A_F89C` e `0x7FF3_1006_AFDF_0BB7` sob `ComparePolicy::x64_verify()` padrão (0 divergências).
4. **Mutação (`cargo-mutants`):** rodar `cargo mutants --no-shuffle --in-diff target/r2-d.diff -o target/mutants-r2-d` com meta **0 mutantes sobreviventes** no código de produção tocado (`hos_catalog.rs`, `softfloat.rs`, `exec_fp_simd.rs`).
