# Fase 1 — Frente B (`viberden-cpu-dynarmic` + `dynarmic-base` + `viberden-cpu-oracle`) — Desenho da Rodada 1 (Lote 1)

Desenho descartável de contrato da **Frente B** (`feat/phase1-dynarmic-base`, base `20ba3d7`) para os sub-lotes **`1.2.1a`** e **`1.2.1b`**, com fatiamento completo da Rodada 1 (`1.2.1a`–`1.2.1c`). Subordinado a [`PRINCIPLES.md`](../../PRINCIPLES.md), [`docs/architecture.md`](../architecture.md) (§2, §5, §6.1–§6.3, §13, §15) e [`docs/tasks/fase1.md`](fase1.md) (§1–§3).

---

## 1. Classificação de Superfície

- **Classe:** **Contrato** (`docs/roles/orchestrator.md:15-18`).
- **Motivo:**
  1. Altera itens `pub` em `crates/viberden-cpu-dynarmic/src/library.rs` (`DynarmicLoadError`, novos métodos de carga em `ImageRegistry`, helper de metadados do compilador C++).
  2. Introduz nova ilha `unsafe` de carregamento dinâmico de bibliotecas compartilhadas do SO dividida em núcleo OS-agnóstico (`crates/viberden-cpu-dynarmic/src/os_loader.rs`) + cascas FFI finas por SO (`os_loader_win.rs`: `LoadLibraryExW`/`GetProcAddress`/`FreeLibrary`; `os_loader_unix.rs`: `dlopen`/`dlsym`/`dlclose`/`dlerror`) e tipo `Send + Sync` armazenado em `static PROCESS_IMAGE_REGISTRY`.
  3. Implementa o lado C++20 da **ABI C v1** (`crates/viberden-cpu-dynarmic/include/viberden_dynarmic_v1.h`, 18 símbolos exportados + 29 callbacks) primeiro em smoke library (`1.2.1a`) e depois sobre `dynarmic-base` (`Vibeden@3c88b753` + patch-set obrigatório, `1.2.1b`).
- **Trailer de commit obrigatório:** `Surface: contract (viberden-cpu-dynarmic FFI loader and C++20 bridge)`.

---

## 2. Fatiamento da Rodada 1 (`1.2.1a`–`1.2.1c`, 1 efeito por commit, ≤ ~400 LOC produção/lote)

| Sub-lote | Escopo e efeito único | Produção estimada (Rust / C++ bridge) | Dependências externas / integração |
| --- | --- | --- | --- |
| **`1.2.1a`** | Loader dinâmico OS-nativo (`os_loader.rs` + `os_loader_{win,unix}.rs` + `library.rs`) + smoke shared library C++20 (`viberden_dynarmic_smoke`) + `build.rs` com CMake, `rerun-if-changed` e metadados de compilador C++ | ~230 LOC Rust (`os_loader*.rs`, delta `library.rs`, `build.rs`) + ~130 LOC C++20 (`viberden_dynarmic_smoke.cpp` + `CMakeLists.txt`) | **Zero** novas deps Rust (`Cargo.lock` intacto); roda em `cargo xtask check` (Windows MSVC e Linux nuvem); Integrador F adiciona `os_loader_{win,unix}.rs` ao `.cargo/mutants.toml` |
| **`1.2.1b`** | Vendorização de `dynarmic-base` (`Vibeden@3c88b753`) + patch-set obrigatório de corretude (§3 de `fase1.md`) + ponte real `dynarmic_bridge.cpp` compilada como `viberden_dynarmic_base.{dll,so}` + provas R5 no JIT real | Commit 1: vendorização pura de `dynarmic-base` (código upstream de terceiros) + deps mínimas C++; Commit 2: patch-set obrigatório (`[B3 addendum]`, `[B6]`, `[B8]`, `[D5]`/`[D7]`, ~180 LOC C++ delta); Commit 3: `dynarmic_bridge.cpp` + `CMakeLists.txt` + wiring `build.rs` (~360 LOC C++20 + ~40 LOC Rust) | Sem tocar `Cargo.toml` raiz / `Cargo.lock` / `xtask`; `viberden_dynarmic_base` compilado sob o mesmo CMake de `1.2.1a` |
| **`1.2.1c`** | Harness diferencial `viberden-cpu-oracle` (`DynarmicA64` vs `InterpA64` em `verify-base`: `X0..X30`, `SP`, `PC`, `PSTATE`, `V0..V31`, `FPCR`/`FPSR` com máscara x64 `[D1]` declarada e escritas em RAM) + bateria completa de regressões no JIT real (`[B5]`, `[B6]`, `[B7]`, `[B8]`, `[D1]`, `[D5]`, `[D7]`, provas R5) | ~350 LOC Rust (`viberden-cpu-oracle`) + testes de regressão | Depende de `viberden-cpu-interp` (Frente A) na `dev`; entrada do novo crate `crates/viberden-cpu-oracle/` no `[workspace] members` feita pelo Integrador F (`docs/tasks/fase1.md:10`) |

---

## 3. Desenho Detalhado — Sub-lote `1.2.1a` (Loader Dinâmico OS-Nativo + Smoke C++20)

### 3.1 Escolha de implementação: OS-nativo (`LoadLibraryExW` / `dlopen`) vs `libloading`

**Decisão:** FFI OS-nativo direto em `crates/viberden-cpu-dynarmic/src/os_loader.rs` (sem `libloading`).
- **Justificativa:**
  1. **Zero mudança em `Cargo.toml` raiz e `Cargo.lock`** (posse exclusiva do Integrador F, `docs/tasks/fase1.md:10`), evitando arrastar `windows-targets`/`cfg-if` para o grafo.
  2. **Isolamento de símbolos explícito:** no Unix, `dlopen(path, RTLD_NOW | RTLD_LOCAL)` resolve todos os símbolos na carga (fail-closed) e impede colisão de símbolos C++ globais (`RTLD_LOCAL`); no Windows, `LoadLibraryExW(wide, null, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` sobre caminho **estritamente absoluto** evita sequestro de ordem de busca de DLL e UB de caminho relativo (`[D1]`).
  3. **Superfície `unsafe` mínima (~90 LOC por SO)**, totalmente auditável, com 1 operação `unsafe` por bloco (`clippy::multiple_unsafe_ops_per_block = "deny"`, `Cargo.toml:53`) e zero `std::mem::forget` (`clippy::mem_forget = "deny"`, `Cargo.toml:54`).

### 3.2 Layout de arquivos de `1.2.1a`

```text
crates/viberden-cpu-dynarmic/
├── build.rs                                  # Invoca CMake para smoke (1.2.1a) e base (1.2.1b), emite rerun-if-changed e CXX metadata
├── include/viberden_dynarmic_v1.h            # [NÃO MUDA] Header normativo C ABI v1 (verificado 1:1 com abi.rs)
├── bridge/
│   ├── CMakeLists.txt                        # Alvos C++20: viberden_dynarmic_smoke (1.2.1a); viberden_dynarmic_base (1.2.1b)
│   └── smoke/
│       └── viberden_dynarmic_smoke.cpp       # Implementação mínima C++20 dos 18 símbolos (sem dynarmic), valida static_asserts do .h
└── src/
    ├── lib.rs                                # Re-exporta `cxx_compiler_info()` e `smoke_library_path()` (cfg(test)) / `base_library_path()`
    ├── library.rs                            # Estende DynarmicLoadError + RegisteredImage { image, _library } + load_from_path()
    ├── os_loader.rs                          # [NOVO] Lógica OS-agnóstica: validação de caminho, tabela de 18 símbolos, SymbolResolver + montagem da vtable
    ├── os_loader_win.rs                      # [NOVO] Casca FFI fina Windows (LoadLibraryExW / GetProcAddress / FreeLibrary)
    └── os_loader_unix.rs                     # [NOVO] Casca FFI fina Unix (dlopen / dlsym / dlclose / dlerror sob DLERROR_LOCK)
```

### 3.3 Tipos, assinaturas e erros (`library.rs` + `os_loader.rs`)

1. **`DynarmicLoadError` (`library.rs:23-52`):** remove `Copy` (mantém `Debug, Clone, PartialEq, Eq, Hash`, zero consumidores externos fora do crate) e adiciona 3 variantes fail-closed:
   ```rust
   pub enum DynarmicLoadError {
       // ... variantes existentes preservadas (AnotherImageAlreadyLoaded, AbiInfoFailed,
       // Validation, InvalidProcessorCount, MonitorCreateFailed, MonitorNullHandle, RegistryPoisoned)
       /// Supplied library path is empty, non-absolute where required, or contains interior NUL.
       InvalidLibraryPath { reason: &'static str },
       /// OS dynamic loader (`LoadLibraryExW` / `dlopen`) failed to open the shared library.
       LibraryOpenFailed { detail: String },
       /// One of the 18 mandatory C ABI v1 symbols was missing or null in the shared library.
       MissingSymbol { symbol: &'static str, detail: String },
   }
   ```
2. **`os_loader.rs` (OS-agnóstico, 100% testado/mutado em ambos os SOs) + `os_loader_{win,unix}.rs` (cascas FFI finas, `[B1]`):**
   - `os_loader.rs` concentra toda a lógica pura/portável:
     - `validate_library_path(path: &Path) -> Result<(), DynarmicLoadError>`: recusa caminho vazio, **não-absoluto** (`!path.is_absolute()`, `[D1]`), ou com byte NUL interno (`InvalidLibraryPath`).
     - Trait `pub(crate) trait SymbolResolver { fn resolve_raw(&self, name: &'static CStr) -> Result<NonNull<c_void>, DynarmicLoadError>; }` + função `resolve_vtable<R: SymbolResolver>(resolver: &R) -> Result<ViberdenDynarmicVtable, DynarmicLoadError>` que resolve os **18 símbolos** de `viberden_dynarmic_v1.h:274-305` em ordem fixa, falhando fechado com `MissingSymbol { symbol, detail }` no primeiro ausente ou nulo, convertendo cada `NonNull<c_void>` via `transmute_copy` após `const { assert!(size_of::<F>() == size_of::<*const c_void>()) }`.
     - Por viver em `os_loader.rs` sem `#[cfg(windows)]`/`#[cfg(unix)]`, `cargo-mutants` muta e mata 100% dos mutantes tanto no Windows quanto no Linux (usando `SymbolResolver` falso em testes unitários + `OsLibraryHandle` real sobre `viberden_dynarmic_smoke`).
   - `os_loader_win.rs` (`#[cfg(windows)]`) e `os_loader_unix.rs` (`#[cfg(unix)]`) contêm apenas o wrapper fino `OsLibraryHandle(NonNull<c_void>)` (`unsafe impl Send + Sync`):
     - Windows (`os_loader_win.rs`): codifica UTF-16 + NUL, chama `LoadLibraryExW(wide, null, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` (garantido absoluto por `validate_library_path`), lê `GetLastError()` em erro, `GetProcAddress` em `resolve_raw`, `FreeLibrary` em `Drop`.
     - Unix (`os_loader_unix.rs`): converte para `CString`, serializa **tanto `dlopen` quanto `dlsym`** junto com `dlerror()` sob `static DLERROR_LOCK: Mutex<()>` (`[D2]`, pois `dlerror()` não é thread-safe em POSIX: limpa `dlerror()` antes de `dlsym` e lê `dlerror()` sob a mesma trava), `RTLD_NOW | RTLD_LOCAL` em `dlopen`, `dlclose` em `Drop`.
     - Exclusão de mutação cross-OS (`[B1]`): exatamente como `win32_headless.rs` em `.cargo/mutants.toml:2-8`, o Integrador F adiciona `crates/viberden-cpu-dynarmic/src/os_loader_win.rs` e `crates/viberden-cpu-dynarmic/src/os_loader_unix.rs` em `.cargo/mutants.toml` (mantendo zero lógica não-trivial nessas cascas).
3. **Tempo de vida da biblioteca e garantia de não-descarregamento (zero `mem::forget`):**
   - `ImageRegistry` passa a armazenar `slot: Mutex<Option<RegisteredImage>>`, onde:
     ```rust
     struct RegisteredImage {
         image: LoadedDynarmicImage,
         _library: Option<OsLibraryHandle>,
     }
     ```
   - **Caminho de produção (`process_image_registry()`):** `PROCESS_IMAGE_REGISTRY` é `static` (`library.rs:239`). Em Rust, `static`s nunca executam `Drop`. Logo, após registro bem-sucedido, `_library: Some(OsLibraryHandle)` permanece vivo por toda a vida do processo — **nunca** é descarregado enquanto existir qualquer `LoadedDynarmicImage`, `ExclusiveMonitor`, `DynarmicA64`, `DynarmicWakeState`, ou tratador global `sigaction` / `RtlAddFunctionTable` do `dynarmic`, sem violar `clippy::mem_forget = "deny"`.
   - **Caminho de erro no handshake:** se `resolve_vtable()`, `abi_info()` ou `validate_abi_info()` falhar dentro de `load_from_path`, `OsLibraryHandle` sai de escopo **antes** de gravar em `*guard` e executa `Drop` (`FreeLibrary`/`dlclose`) imediatamente — seguro porque nenhum monitor/core/sinal foi criado (`abi_info` é metadado puro) e o registro permanece vazio (`None`).
   - **Testes unitários com `ImageRegistry::new()` (`pub(crate)`):** permitido **exclusivamente** para mocks in-process e para `viberden_dynarmic_smoke` em `1.2.1a` (que não instala tratadores de sinal/exceção), garantindo por escopo lexical que qualquer `ExclusiveMonitor`/`DynarmicA64` dropa antes do `ImageRegistry` local. **Proibido** em testes de `1.2.1b`/`1.2.1c` que carreguem `viberden_dynarmic_base` (`[D3]`): esses testes devem usar `process_image_registry()` para que a imagem real com `sigaction`/`RtlAddFunctionTable` nunca seja descarregada.
4. **Nova API `pub` em `ImageRegistry` (`library.rs`):**
   ```rust
   impl ImageRegistry {
       /// Loads and validates a shared library at `path` for `requested` under
       /// `PolicyBoundary::Process`, reusing the already-loaded image if `requested` matches.
       pub fn load_from_path(
           &self,
           requested: DynarmicImageKind,
           path: &Path,
       ) -> Result<LoadedDynarmicImage, DynarmicLoadError>
   }
   ```
   - Reutiliza exatamente o fluxo fail-closed de `get_or_register` (trava `self.slot` uma vez; se já há imagem do mesmo `kind`, retorna `Ok(existing.image)` sem reabrir a DLL/SO; se `kind` difere, retorna `AnotherImageAlreadyLoaded` sem abrir `path`).
   - Helper de metadados em `lib.rs`:
     - `pub const fn bridge_cxx_compiler() -> &'static str` (retorna `env!("VIBERDEN_DYNARMIC_CXX_COMPILER")` emitido pelo `build.rs`, para o cabeçalho fixo do log de `docs/architecture.md:137,1588,1731`).
     - Em `1.2.1a` (`#[cfg(test)]`): `pub(crate) fn smoke_library_path() -> &'static Path` (via `env!("VIBERDEN_DYNARMIC_SMOKE_LIB")`).
     - Em `1.2.1b`: `pub fn default_base_library_path() -> Option<&'static Path>` (via `option_env!("VIBERDEN_DYNARMIC_BASE_LIB")`).

### 3.4 Contrato do `build.rs` + CMake + Smoke Library (`1.2.1a`)

- **`bridge/smoke/viberden_dynarmic_smoke.cpp`:**
  - Inclui `viberden_dynarmic_v1.h` sob C++20 (validando todos os `VIBERDEN_STATIC_ASSERT` de tamanho/alinhamento/offset no compilador C++ real do host!).
  - Exporta os **18 símbolos** (`__declspec(dllexport)` no Windows, `__attribute__((visibility("default")))` no Unix) com `VIBERDEN_IMAGE_BASE`, `VIBERDEN_ARCH_X86_64`, `build_id` contendo compiler ID + versão, `supported_config_flags = VIBERDEN_CFG_ALL_KNOWN`, e stubs funcionais mínimos para `monitor_create/destroy/clear/clear_processor`, `create/destroy/run/step/halt/clear_halt/get_context/set_context/set_tpidrro_el0/invalidate_cache_range/clear_cache/clear_exclusive_state` e `opt_bit_by_name`.
  - Também compila uma 2ª biblioteca minúscula opcional de teste negativo (ou variante com 1 símbolo omitido via macro `-DVIBERDEN_SMOKE_OMIT_CLEAR_CACHE`) para testar `DynarmicLoadError::MissingSymbol` de verdade contra o loader do SO!
- **`build.rs` (zero novas crates de build; invoca `cmake` via `std::process::Command`):**
  - Declara `cargo:rerun-if-changed=include/viberden_dynarmic_v1.h`, `bridge/CMakeLists.txt`, `bridge/smoke/viberden_dynarmic_smoke.cpp` (e em `1.2.1b`, `bridge/dynarmic_bridge.cpp` + arquivos C++ do `dynarmic-base`).
  - Configura e compila em `$OUT_DIR/cmake-build` (isolado por `target/` de worktree — nunca escreve na árvore fonte). Em geradores multi-config no Windows MSVC (`[D5]`), passa `--config <Debug|Release>` ao `cmake --build` e fixa `CMAKE_RUNTIME_OUTPUT_DIRECTORY_<CONFIG>` / `CMAKE_LIBRARY_OUTPUT_DIRECTORY_<CONFIG>` no `CMakeLists.txt` (ou lê o caminho real via arquivo gerado `$OUT_DIR/artifact_paths.txt` com `$<TARGET_FILE:...>`), garantindo caminho determinístico em geradores single-config (Ninja/Unix Makefiles) e multi-config (Visual Studio).
  - Extrai `CMAKE_CXX_COMPILER_ID` + `CMAKE_CXX_COMPILER_VERSION` via arquivo gerado em `$OUT_DIR/cxx_compiler.txt` e exporta `cargo:rustc-env=VIBERDEN_DYNARMIC_CXX_COMPILER=...`.
  - Exporta `cargo:rustc-env=VIBERDEN_DYNARMIC_SMOKE_LIB=<caminho absoluto da DLL/SO>` e `VIBERDEN_DYNARMIC_SMOKE_BROKEN_LIB=<caminho>`.
  - **Preservação do `cargo xtask check` e lints de workspace (`[B1]`, `[D5]`):** `xtask/src/rules.rs:844-852` já exclui `viberden-cpu-dynarmic` do cross-check `--target x86_64-pc-windows-msvc` rodando no Linux (`WINDOWS_BRIDGE_EXCLUDED_CRATES`), e `xtask/src/main.rs:403-422` imprime `bridge: windows not checked here` no Linux e `bridge: native Windows build checked in workspace` no Windows. Em ambos os hosts nativos, `cmake` compila a biblioteca nativa correspondente (`.dll` com MSVC no Windows; `.so` com GCC/Clang no Linux). O `build.rs` mantém apenas orquestração linear sem helpers mutáveis não testados (`cargo-mutants` não falha em `build.rs`), usa `ExitCode` + erro estruturado (zero `unwrap()`/`panic!`), e aplica `#[expect(..., reason = "...")]` explícito para `clippy::print_stdout` (protocolo `cargo:`) e `clippy::disallowed_methods` (leitura de `OUT_DIR`/`CARGO_MANIFEST_DIR`/`PROFILE`).

---

## 4. Desenho Detalhado — Sub-lote `1.2.1b` (`dynarmic-base` + Patch-set + `dynarmic_bridge.cpp`)

### 4.1 Vendorização de `dynarmic-base` (`Vibeden@3c88b753`) e dependências C++

- **Origem exata:** `Vibeden@3c88b753:src/dynarmic/` (árvore pré-`5531e8c5`, `docs/architecture.md:524`, `docs/tasks/fase1.md:35`).
- **Localização:** `crates/viberden-cpu-dynarmic/third_party/dynarmic-base/` (mantendo licença `GPL-3.0-or-later` / `0BSD` nos headers originais).
- **Dependências C++ verificadas em `Vibeden@3c88b753:src/dynarmic/CMakeLists.txt`:**
  - `mcl`: já embutido em `src/dynarmic/mcl/` (`a64_jitstate.cpp:11`).
  - `xbyak` (header-only, BSD-3), `fmt` (MIT) e headers `Boost` usados pelo `dynarmic` (`boost/icl`, etc.): CMake busca via `find_package(... QUIET)` primeiro ou usa subconjunto header-only / bundled em `third_party/` (sem `FetchContent` com rede durante `cargo test` para não quebrar builds offline na nuvem nem no Windows).
  - Opções CMake fixas para `viberden_dynarmic_base`: `DYNARMIC_TESTS=OFF`, `DYNARMIC_USE_LLVM=OFF`, `DYNARMIC_INSTALL=OFF`, `DYNARMIC_ENABLE_CPU_FEATURE_DETECTION=ON`, C++20 (`/EHsc /GR-` no MSVC; `-fno-rtti` no GCC/Clang), `CMAKE_CXX_VISIBILITY_PRESET=hidden` para que **apenas** os 18 símbolos `extern "C"` de `viberden_dynarmic_v1.h` sejam exportados.

### 4.2 Patch-set obrigatório de corretude (`docs/tasks/fase1.md` §3)

Aplicado em commit isolado sobre a árvore vendorizada de `Vibeden@3c88b753`:

1. **`[B3 addendum]` — Delegação lock-free de exclusivas + `expected` por núcleo (`emit_x64_memory.cpp.inc:252-255,311-314`, `CLREX`, `interface/A64/config.h`, `[B2]`):**
   - Adiciona em `Dynarmic::A64::UserCallbacks`:
     - `MemoryReadExclusive{8,16,32,64,128}(VAddr)` (padrão delegando a `MemoryRead*` para compatibilidade interna);
     - `MemoryWriteExclusive{8,16,32,64,128}` recebendo `(VAddr, value)` sem `expected` do `global_monitor` (ou sobrecarregando o caminho direto sem `DoExclusiveOperation`, onde a ponte fornece o `expected` gravado pelo próprio núcleo);
     - `MemoryClearExclusive()` (padrão no-op).
   - Em `EmitExclusiveReadMemory` (`emit_x64_memory.cpp.inc:252-255`), `EmitExclusiveWriteMemory` (`:311-314`) e `EmitClearExclusive`: delega diretamente a `conf.callbacks->MemoryReadExclusive*` / `MemoryWriteExclusive*` / `MemoryClearExclusive` **sem** invocar `global_monitor->ReadAndMark` / `DoExclusiveOperation` (eliminando retenção de `Dynarmic::ExclusiveMonitor::Lock()` através de callbacks bloqueantes `land-first`, `docs/architecture.md:442,500`), mantendo `A64JitState::exclusive_state` sincronizado e emitindo `EmitCheckMemoryAbort(ctx, inst)` logo após cada chamada exclusiva.
   - **Armazenamento lock-free de `expected` por núcleo (`[B2]`):** `ViberdenDynarmicHandle` guarda `std::uint64_t exclusive_expected[2]{0, 0}` + `bool exclusive_armed = false` (acessados exclusivamente pela thread dona do núcleo, zero trava):
     - `MemoryReadExclusive{8,16,32,64,128}`: em `VIBERDEN_CB_OK`, salva o valor lido em `exclusive_expected` e seta `exclusive_armed = true`; em `VIBERDEN_CB_FAULT`/`VIBERDEN_CB_PANIC`, limpa `exclusive_armed = false` e zera `exclusive_expected`.
     - `MemoryWriteExclusive{8,16,32,64,128}`: se `!exclusive_armed`, retorna `false` imediatamente sem chamar Rust; caso contrário, consome `exclusive_expected` como argumento `expected` da callback C ABI `cb.memory_write_exclusive_*` e limpa `exclusive_armed = false` + `exclusive_expected = {0, 0}`.
     - `MemoryClearExclusive()` e `viberden_dynarmic_clear_exclusive_state()`: limpam `exclusive_armed = false`, `exclusive_expected = {0, 0}` e `jit->ClearExclusiveState()` (`A64JitState::exclusive_state = 0`).
2. **`[B6]` — RegAlloc + guarda de branch + `host_feature_mask`:**
   - Cherry-pick `Vibeden@4bcd3ca3` (`emit_x64_floating_point.cpp`: alocar `ScratchGpr` antes de branches em `EmitFPFixedU64ToSingle`; `emit_x64_memory.h`: auditoria/correção de `EmitVAddrLookup`).
   - Cherry-pick `Vibeden@97e7c73d` (`a64_emit_x64.cpp`, `block_of_code.h`, `reg_alloc.cpp`): guarda de alocação/realocação com branch aberto em `BlockOfCode`, controlada por `UserConfig::enable_regalloc_branch_guard` (mapeado de `VIBERDEN_CFG_ENABLE_REGALLOC_BRANCH_GUARD`) em vez de `getenv("FRITCHII_JIT_VERIFY")`. Em violação da guarda (`[D6]`), lança exceção C++ dedicada (`Dynarmic::RegAllocBranchGuardError`, **nunca** `ASSERT`/`std::abort`) capturada pelo bloco `try { ... } catch (...)` da ponte como `VIBERDEN_HALT_INTERNAL_FAULT` (`BACKEND_ERROR`), permitindo que o teste negativo de `[B6]` rode limpo sob `cargo test` sem abortar o processo; anuncia `VIBERDEN_CFG_ENABLE_REGALLOC_BRANCH_GUARD` em `abi_info.supported_config_flags`.
   - `host_feature_mask` em `block_of_code.cpp:79-96` e `UserConfig::host_feature_mask`: aplica `effective_features = detected_features & ~conf.host_feature_mask` (onde cada bit corresponde à tabela fixa de `HostFeature`: SSSE3, SSE41, SSE42, AVX, AVX2, AVX512F, ..., FMA, etc.), reportando `supported_host_feature_mask` em `ViberdenDynarmicAbiInfo`. Permite forçar caminho sem AVX512F e sem FMA em teste.
3. **`[B8]` — Faltas precisas em `DC ZVA` e `IC` (`a64_emit_x64.cpp:525-529`):**
   - Em `A64EmitX64::EmitA64DataCacheOperationRaised`: após `EmitCall` para `DataCacheOperationRaised`, emite `EmitCheckMemoryAbort(ctx, inst)` (rebobinando `PC` via `inst->GetArg(0)` `LocationDescriptor` e chamando `ForceReturnFromRunCode()` quando `HaltReason::MemoryAbort` ou `UserDefined4` estiver armado).
   - Em `A64EmitX64::EmitA64InstructionCacheOperationRaised`: após `EmitCall`, testa `halt_reason` (capturando `UserDefined4` em panic de callback) e chama `ForceReturnFromRunCode()`.
4. **`[D5]` / `[D7]` — Orçamento determinístico e `Step()` em LSE:**
   - `[D5]`: revisar `a64_emit_x64.cpp:147-151,664-686` garantindo que `BlockLinking + enable_cycle_counting` honra o limite `remaining_ticks_in_budget + last_linked_block_instructions` (`docs/architecture.md:469-472`) e não mascara `HaltReason::UserDefined1..4`.
   - `[D7]`: revisar `block_of_code.cpp:286-291` e `load_store_exclusive.cpp:34-45,104-113` garantindo distinção entre retry interno de LSE (`CAS`/`LDADD`) e auto-branch `B .` sob `Jit::Step()`.

### 4.3 Arquitetura da ponte C++20 (`bridge/dynarmic_bridge.cpp`)

#### Estruturas opacas e posse

```cpp
struct ViberdenExclusiveMonitorHandle {
    std::uint32_t processor_count;
    Dynarmic::ExclusiveMonitor monitor;
};

struct PendingHaltRecord {
    bool active = false;
    bool needs_post_run_pc = false; // [B3]: true para MemoryAbort (PC rebobinado só após retorno do JIT)
    std::uint8_t priority = 0;      // Espelha convert.rs:449-461 (6..1)
    ViberdenHaltInfo info{};        // Sempre zerado antes de preencher; _reserved == 0
};

struct ViberdenDynarmicHandle final : Dynarmic::A64::UserCallbacks {
    ViberdenDynarmicCallbacks cb{};
    std::uint64_t tpidr_el0 = 0;
    std::uint64_t tpidrro_el0 = 0;
    std::uint64_t exclusive_expected[2]{0, 0}; // [B2]: valor lido em LDXR/LDXP, consumido em STXR/STXP
    bool exclusive_armed = false;              // [B2]: sincronizado com A64JitState::exclusive_state
    void* active_user_data = nullptr;          // Válido APENAS durante run()/step()
    bool executing = false;                    // Rejeita reentrância com VIBERDEN_STATUS_REENTRANT_EXECUTION
    PendingHaltRecord pending_halt{};          // Reseta no início de cada run()/step()
    std::unique_ptr<Dynarmic::A64::Jit> jit;
};
```

#### Mapeamento de `HaltReason` interno do `dynarmic` (`halt_reason.h:12-23`) e precedência estrita (`[B5]`, `[B7]`, `[B8]`)

| Bit `Dynarmic::HaltReason` | Dono / produtor | Significado na ponte C++ | Prioridade (`convert.rs:449-461`) |
| --- | --- | --- | --- |
| `UserDefined4` (`0x0800_0000`) | Qualquer callback retornando `VIBERDEN_CB_PANIC` (ou `std::exception` C++ capturada) | `VIBERDEN_HALT_INTERNAL_FAULT` (`FFI_CALLBACK_PANIC` ou `BACKEND_ERROR`) | **6** (panic) / **5** (backend) |
| `MemoryAbort` (`0x0000_0004`) | Callbacks `MemoryRead*` / `MemoryWrite*` / `MemoryReadExclusive*` / `MemoryWriteExclusive*` / `DataCacheOperationRaised` retornando `VIBERDEN_CB_FAULT` | `VIBERDEN_HALT_MEMORY_FAULT` (`fault_pc` preenchido **pós-retorno** via `jit->GetPC()`, `[B3]`, + `out_fault`) | **4** |
| `UserDefined3` (`0x0400_0000`) | `ExceptionRaised(pc, ...)` (`NoExecuteFault`, `Breakpoint`, `UnallocatedEncoding`, `ReservedValue`, `UnpredictableInstruction`) | `MEMORY_FAULT` (`Execute`), `BREAKPOINT`, `UNDEFINED_INSTRUCTION` ou `UNSUPPORTED_INSTRUCTION` (`fault_pc = pc`, `[B3]`/`[B4]`) | **4** (`NoExecuteFault`) / **3** (demais) |
| `UserDefined2` (`0x0200_0000`) | `CallSVC(swi)` | `VIBERDEN_HALT_SVC` (`imm16 = swi & 0xFFFF`, demais campos 0) | **3** |
| `Step` (`0x0000_0001`) / ticks == 0 | `Jit::Step()` / `Jit::Run()` sem pendência síncrona | `VIBERDEN_HALT_STEP_COMPLETE` / `VIBERDEN_HALT_TICKS_EXHAUSTED` | **2** |
| `UserDefined1` (`0x0100_0000`) | `viberden_dynarmic_halt_execution` (outra thread) | `VIBERDEN_HALT_EXTERNAL_INTERRUPT` (todos os campos extras 0) | **1** |

- **Regra de latch (`record_halt`):** só sobrescreve `pending_halt` se `!pending_halt.active || new_priority > pending_halt.priority` (empate preserva o primeiro evento).
- **`MemoryReadCode(VAddr vaddr)` (`[B7]`, `[B4]`):**
  - Invoca `cb.memory_read_code(active_user_data, vaddr, &opcode, &fault)`.
  - Se `VIBERDEN_CB_OK`: retorna `std::optional<uint32_t>{opcode}`.
  - Se `VIBERDEN_CB_FAULT`: **NÃO** chama `jit->HaltExecution(MemoryAbort)` especulativamente durante tradução de bloco! Apenas retorna `std::nullopt` (sem armazenar cache `last_code_fault` sujeito a ficar obsoleto).
  - Se `VIBERDEN_CB_PANIC`: chama `record_halt(INTERNAL_FAULT, FFI_CALLBACK_PANIC)` + `jit->HaltExecution(UserDefined4)` e retorna `std::nullopt`.
- **`ExceptionRaised(VAddr pc, Dynarmic::A64::Exception exception)` (`[B3]`, `[B4]`, `[D4]`):**
  - Usa o parâmetro `pc` diretamente como `fault_pc` (não `jit->GetPC()`).
  - **`NoExecuteFault` (`[B4b]`, `[B7]`):** re-consulta `cb.memory_read_code(active_user_data, pc, &opcode, &fault)` no ponto real não-especulativo de execução:
    - Se `VIBERDEN_CB_FAULT`: `record_halt(VIBERDEN_HALT_MEMORY_FAULT, fault_pc = pc, fault)` + `jit->HaltExecution(UserDefined3)` — garante `MemoryFaultKind` exato e atualizado (`Unmapped` vs `PermissionDenied`) mesmo em cache quente, sem fallback silencioso.
    - Se `VIBERDEN_CB_PANIC`: `record_halt(INTERNAL_FAULT, FFI_CALLBACK_PANIC)` (prioridade 6) + `jit->HaltExecution(UserDefined4)`.
    - Se `VIBERDEN_CB_OK` (invariante violada: bloco tinha `NoExecuteFault` mas a página virou executável sem `invalidate_cache_range`): `record_halt(INTERNAL_FAULT, INVALID_STATE)` (prioridade 5) + `jit->HaltExecution(UserDefined4)` — falha fechado, nunca inventa `PermissionDenied`.
  - **`Breakpoint` / `UnallocatedEncoding` / `ReservedValue` / `UnpredictableInstruction` (`[B4a]`):** lê a palavra de 32 bits em `pc` via `cb.memory_read_code(active_user_data, pc, &opcode, &fault)`:
    - Se `VIBERDEN_CB_PANIC`: propaga `INTERNAL_FAULT(FFI_CALLBACK_PANIC)` (prioridade 6) + `UserDefined4`.
    - Se `VIBERDEN_CB_FAULT`: propaga `MEMORY_FAULT` (prioridade 4) + `UserDefined3`.
    - Se `VIBERDEN_CB_OK`: para `Breakpoint`, extrai `imm16 = static_cast<uint16_t>((opcode >> 5) & 0xFFFFu)` (`opcode = 0` em `ViberdenHaltInfo`, `convert.rs:389-396`) e sinaliza `VIBERDEN_HALT_BREAKPOINT`; para `UnallocatedEncoding` / `ReservedValue` / `UnpredictableInstruction`, grava `opcode` e sinaliza `VIBERDEN_HALT_UNDEFINED_INSTRUCTION` (ou `UNSUPPORTED_INSTRUCTION` conforme classificação), + `jit->HaltExecution(UserDefined3)`.
  - **5 hints arquiteturais (`WaitForInterrupt`, `WaitForEvent`, `SendEvent`, `SendEventLocal`, `Yield`, `[D4]`):** quando `VIBERDEN_CFG_HOOK_HINT_INSTRUCTIONS == 0` o `dynarmic` não invoca `ExceptionRaised` (NOP nativo); se habilitado na Fase 1, a ponte trata os 5 enumeradores como no-op arquitetural explícito sem levantar `UserDefined3` nem erro interno (evitando `unreachable`/falha silenciosa).
- **`MemoryRead*` / `MemoryWrite*` / `MemoryReadExclusive*` / `MemoryWriteExclusive*` / `DataCacheOperationRaised` (`[B3]`, `[B5]`, `[B8]`):**
  - Se `VIBERDEN_CB_FAULT`: `record_halt(MEMORY_FAULT, needs_post_run_pc = true, out_fault)` + `jit->HaltExecution(HaltReason::MemoryAbort)`. Com `check_halt_on_memory_access = true`, `EmitCheckMemoryAbort` rebobina `PC` via `inst->GetArg(0)` **após** o callback retornar ao código JIT e sai imediatamente antes de qualquer `STR [sentinela]` subsequente.
  - Se `VIBERDEN_CB_PANIC`: `record_halt(INTERNAL_FAULT, FFI_CALLBACK_PANIC)` + `jit->HaltExecution(HaltReason::MemoryAbort | HaltReason::UserDefined4)` — usando `MemoryAbort` junto para forçar retorno imediato do bloco via `EmitCheckMemoryAbort` (evitando execução de `STR [sentinela]` após panic de callback, `[B5]`/`[B8]`).
- **`viberden_dynarmic_run` / `viberden_dynarmic_step` (`[B3]`):**
  - Valida ponteiros não-nulos (`VIBERDEN_STATUS_NULL_POINTER`), checa `if (handle->executing) return VIBERDEN_STATUS_REENTRANT_EXECUTION;`, limpa `pending_halt` e `UserDefined2 | UserDefined3 | UserDefined4 | MemoryAbort | Step` (nunca limpa `UserDefined1` aqui — quem limpa `UserDefined1` é `viberden_dynarmic_clear_halt` no passo C1 de `lib.rs:316` para preservar anti-lost-wakeup!).
  - Envolve `jit->Run()` / `jit->Step()` em `try { ... } catch (...)` para impedir qualquer exceção C++ (incluindo `Dynarmic::RegAllocBranchGuardError`, `[D6]`) de cruzar a fronteira `extern "C"`: exceção C++ durante `Run`/`Step` grava `VIBERDEN_HALT_INTERNAL_FAULT` (`BACKEND_ERROR`) em `*out_halt` e retorna `VIBERDEN_STATUS_OK` (ou `VIBERDEN_STATUS_INTERNAL_ERROR` se o estado do `Jit` ficou irrecuperável).
  - **Preenchimento preciso de `fault_pc` pós-retorno (`[B3]`):** ao retornar de `jit->Run()` / `jit->Step()`, se `pending_halt.active && pending_halt.needs_post_run_pc`, lê `pending_halt.info.fault_pc = handle->jit->GetPC()` (que já foi rebobinado por `EmitCheckMemoryAbort` para o `PC` exato da instrução faltante, não o início do bloco!).
  - Zera `*out_halt` (`std::memset(out_halt, 0, sizeof(*out_halt))`) e preenche estritamente os campos permitidos pelo `kind` (`convert.rs:368-441` rejeita qualquer campo extra não-zero!).
- **Validação duplicada fail-closed na criação (`viberden_dynarmic_create`):**
  - Valida `abi_version`, `struct_size`, `processor_count == monitor->processor_count`, `processor_id < processor_count` (e cast seguro para `uint8_t`), `config_flags` (recusando bits desconhecidos, `ALLOW_UNSAFE_OPTIMIZATIONS` em `Base`, `HOOK_DATA_CACHE_OPS` com `check_halt_on_memory_access == 0`, `FASTMEM_EXCLUSIVE_ACCESS` com `fastmem_arena_ptr == nullptr`), e `callbacks` (todos os 29 ponteiros não-nulos).
- **Contexto (`get_context` / `set_context` / `set_tpidrro_el0`):**
  - Mapeia `x[0..31]`, `sp`, `pc`, `v[0..32]`, `pstate`, `fpcr`, `fpsr`, `tpidr_el0`, `tpidrro_el0`, zerando `_reserved = 0`.
  - Documentação explícita de `[D1]` (verificada em `Vibeden@3c88b753:src/dynarmic/src/dynarmic/backend/x64/a64_jitstate.cpp:47,111-125`): no backend x64 do `dynarmic`, `SetFpcr` aplica `FPCR_MASK = 0x07C8_9F00` e `SetFpsr`/`GetFpsr` preservam `0x0800_009F` (`QC` bit 27 + `IDC|IXC|UFC|OFC|DZC|IOC` bits `7,4..0`).

---

## 5. Modelo de Threads, Travas, Lifetime e Erros

- **Posse e threads (`docs/architecture.md` §5.2, §6.3):**
  - `PROCESS_IMAGE_REGISTRY` (`library.rs:239`): `static`, protegido por `Mutex<Option<RegisteredImage>>` acessado **somente** na criação/abertura de sessão (caminho frio). Ordem de trava: `ImageRegistry::slot` → (no Unix) `DLERROR_LOCK`; nunca adquire outra trava.
  - `ExclusiveMonitor` (`Arc<ExclusiveMonitorInner>`): `Send + Sync`, compartilhado entre núcleos da sessão; `monitor_clear*` é thread-safe; `monitor_destroy` roda apenas no `Drop` final.
  - `DynarmicA64<E>` (`lib.rs:145`): `Send + !Sync`, pertence exclusivamente à thread do núcleo virtual; somente `DynarmicWakeState::wake_core` (`viberden_dynarmic_halt_execution`) cruza threads.
- **Ordem estrita de destruição (sem UAF):**
  1. `DynarmicA64::drop` (`lib.rs:365-369`) chama `wake_state.close_and_destroy()` (drena todas as chamadas `halt_execution` em voo via `CLOSING_BIT` + `in_flight` antes de chamar `viberden_dynarmic_destroy`).
  2. Campos `_monitor: Arc<ExclusiveMonitorInner>` e `_fastmem_arena: Option<Arc<dyn FastmemArenaOwner>>` dropam estritamente **depois** de `viberden_dynarmic_destroy`.
  3. `OsLibraryHandle` dentro de `static PROCESS_IMAGE_REGISTRY` **nunca** é descarregado em processo vivo.
- **Falhas:** zero `panic!`/`unwrap()`/`expect()` sobre dados do guest ou retornos C ABI; todo erro retorna `Result` tipado (`DynarmicLoadError`, `DynarmicCoreError`, `CpuStateError`, `CpuControlError`) ou `HaltReason::InternalFault(...)`.

---

## 6. Não muda

- `Cargo.toml` raiz, `Cargo.lock`, `xtask/`, `docs/architecture.md`, `docs/status.md` (posse exclusiva do Integrador F).
- `crates/viberden-cpu-dynarmic/include/viberden_dynarmic_v1.h` (ABI C v1 congelada na Etapa 1.0: 6 structs, 18 símbolos, 29 callbacks).
- `crates/viberden-cpu-dynarmic/src/abi.rs`, `src/convert.rs`, `src/trampoline.rs`, `src/wake.rs` (contratos e validações R5 da Etapa 1.0 já verificados completos — nenhuma lacuna encontrada!).
- `crates/viberden-types/src/cpu.rs` (`CpuCore<E>`, `CpuEnv`, `HaltReason`, `CpuContext`).
- `crates/viberden-cpu-dynarmic/src/lib.rs`: `DynarmicA64<E>` mantém todas as assinaturas `pub` existentes intactas (apenas novos re-exports de metadados/paths).

---

## 7. Testes Unitários, Mutação (`cargo-mutants`) e Aceite

### 7.1 Testes unitários e mutação de `1.2.1a`
- **Carregamento real da smoke library (`viberden_dynarmic_smoke`):**
  - `load_from_path` carrega a `.dll`/`.so` real compilada pelo `build.rs`, executa `viberden_dynarmic_abi_info`, valida todos os 6 tamanhos de struct + `image_kind` + `supported_config_flags`, e reutiliza idempotentemente na 2ª chamada (mesmo `image_id`).
  - Recusa variante conflitante (`DynarmicImageKind::Fast` após `Base`) com `AnotherImageAlreadyLoaded`.
  - Recusa caminho vazio / não-absoluto (`[D1]`) / com NUL (`InvalidLibraryPath`) e arquivo inexistente (`LibraryOpenFailed`), mantendo o registry vazio (`loaded() == None`).
  - Recusa biblioteca com símbolo ausente (`viberden_dynarmic_smoke_broken` sem `viberden_dynarmic_clear_cache`) com `MissingSymbol { symbol: "viberden_dynarmic_clear_cache", .. }`, descarregando a lib e mantendo o registry vazio.
  - Round-trip real `ExclusiveMonitor::new` + `DynarmicA64::new` + `run()`/`step()`/`context()`/`set_context()`/`invalidate_cache_range()` sobre a smoke library via FFI real.
  - `bridge_cxx_compiler()` retorna string não-vazia contendo ID e versão do compilador C++.
- **Alvos `cargo-mutants` (`1.2.1a`, `[B1]`):**
  - `os_loader.rs`: validação de caminho (vazio, não-absoluto `[D1]`, NUL interno) e `resolve_vtable<R: SymbolResolver>` (resolução de cada um dos 18 símbolos via resolver falso + `viberden_dynarmic_smoke`; qualquer mutação que devolve erro ou pula símbolo/checagem é morta em Windows e Linux).
  - `library.rs`: ramos de `load_from_path` (cache hit mesmo `kind`, mismatch `kind`, rollback em erro de `abi_info`/`validate_abi_info`).
  - `os_loader_win.rs` / `os_loader_unix.rs`: cascas FFI finas excluídas em `.cargo/mutants.toml` pelo Integrador F (mesmo padrão de `win32_headless.rs` em `.cargo/mutants.toml:2-8`). `build.rs` não contém lógica mutável não testada.

### 7.2 Testes e provas obrigatórias no JIT real (`1.2.1b` + `1.2.1c`, `docs/tasks/fase1.md` §2–§3)
- *Regra de carga (`[D3]`):* todos os testes de `1.2.1b`/`1.2.1c` que carregam `viberden_dynarmic_base` usam exclusivamente `process_image_registry()` (nunca `ImageRegistry::new()`), garantindo que a imagem real com `sigaction`/`RtlAddFunctionTable` nunca seja descarregada.
1. **Smoke de execução AArch64 real (`1.2.1b`):** `ADD`/`SUB`/`LDR`/`STR`/`SVC #imm16`/`BRK #imm16` (validando `imm16` extraído via `[B4a]`)/undefined opcode (validando `opcode` e `fault_pc`)/`B` em `viberden_dynarmic_base`, validando `get_context`/`set_context` e `V0..V31`.
2. **Provas R5 no JIT real (`docs/tasks/fase1.md:27-29`):**
   - `Exact`/`Verify` recusam `check_halt_on_memory_access == 0`, `enable_cycle_counting == 0` e `FASTMEM_EXCLUSIVE_ACCESS`; todos os modos recusam `FASTMEM_EXCLUSIVE_ACCESS` com `fastmem_arena_ptr == NULL`.
   - Faltas precisas em `LDR`/`STR` (PC exato pós-`EmitCheckMemoryAbort` no meio de um bloco multi-instrução `[B3]`, e `STR [sentinela]` não executa).
   - Orçamento determinístico de ciclos (`ticks_remaining` exato com `enable_cycle_counting == 1`).
   - Exclusivas `LDXR`/`STXR`/`LDXP`/`STXP`/`CLREX` sobre **valores de memória não-nulos** (`[B2]`, `[B3 addendum]`): testa `STXR`/`STXP` com `expected` casando (commit = `0`), com `expected` divergente após escrita concorrente simulada (falha = `1`), e após `CLREX` / `clear_exclusive_state` (falha = `1`), sem deadlock.
3. **Regressões obrigatórias no JIT real (`docs/tasks/fase1.md:41`, `1.2.1b` / `1.2.1c`):**
   - **`[B5]`:** `LDR` provocando panic de callback + `STR [sentinela]` → retorna `InternalFault(FfiCallbackPanic)` e `sentinela` permanece intocada.
   - **`[B6]`:** guarda `ENABLE_REGALLOC_BRANCH_GUARD` dispara em emissor com branch aberto; emissor corrigido (`4bcd3ca3`) empata com `InterpA64` com `host_feature_mask` desligando AVX512F sob pressão de GPRs (bit 63 = 0 e 1, Windows e Linux).
   - **`[B7]`:** `ADD` em `0x1FFC` + `0x2000` NX/`Unmapped` em cache frio e quente empata com 2 passos de `InterpA64` + concessão de permissão `X` + `invalidate_cache_range`.
   - **`[B8]`:** `DC ZVA` em página RO + `STR [sentinela]` (tanto `MemoryFault` quanto `FfiCallbackPanic` não escrevem `sentinela`) e sucesso de zeragem de 64 B empatando com `InterpA64`.
   - **`[D5]`:** loop com `BlockLinking` + `budget < block_len` respeitando teto de latência.
   - **`[D7]`:** distinção entre retry interno LSE `CAS`/`LDADD` vs `B .` sob `Step()`.
   - **`[D1]`:** mascaramento executável x64 de `FPCR` (`0x07C8_9F00`) e `FPSR` (`0x0800_009F`).

---

## 8. Pare se / Escalar

1. **Lacuna na ABI C v1 (`viberden_dynarmic_v1.h`):** se qualquer patch do `dynarmic-base` (`[B3 addendum]`, `[B6]`, `[B8]`, `[D5]`, `[D7]`) exigir campo/símbolo novo não presente na ABI v1 — **PARE** e escale para atualização formal de `viberden_dynarmic_v1.h` + `abi.rs` (até esta revisão, **nenhuma** lacuna foi encontrada).
2. **Dependência C++ externa sem solução offline:** se `Boost`/`xbyak`/`fmt` exigirem rede durante `cargo test` ou quebrarem o build MSVC no Windows ou GCC/Clang no Linux — **PARE** e feche a estratégia de vendorização mínima com o Integrador F antes de codar `1.2.1b`.
3. **`cargo xtask check` quebrado:** se `build.rs` disparar compilação C++ durante `--target x86_64-pc-windows-msvc` no Linux ou falhar em `--mutants` — **PARE** e corrija o isolamento antes de avançar.
4. **Falta de `viberden-cpu-interp` na `dev` ao iniciar `1.2.1c`:** `1.2.1a` e `1.2.1b` são 100% independentes da Frente A; se `viberden-cpu-interp` ainda não estiver na `dev` ao finalizar `1.2.1b`, integrar `1.2.1a` + `1.2.1b` primeiro e aguardar Frente A para `1.2.1c`.
