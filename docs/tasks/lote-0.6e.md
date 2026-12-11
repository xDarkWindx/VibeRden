# Lote 0.6e (fatiado em `0.6e1` + `0.6e2`) — `viberden-cli` (`replay`) e estágio `[6/6] replay` no `cargo xtask check`

**Classe:** Contrato (`docs/roles/orchestrator.md` §1) — liga o estágio `[6/6] replay` headless
(`.vrtrace` + `VK_LAYER_KHRONOS_validation` + round-trip `--record-from 2`) no comando único de
verde `cargo xtask check` e introduz o crate CLI da Camada 3 (`viberden-cli`, `layer = "app"`,
`#![forbid(unsafe_code)]`) com `viberden-cli replay` (`docs/tools.md` §4).

Fatiado **antes de codar** em dois sub-lotes independentes, verdes, mutados e revisados na `dev`,
cada um bem abaixo do teto `≤ ~400` LOC só-código de produção (`docs/roles/orchestrator.md` §3) e
sem aliases `type Res<T>` em assinaturas `Result<..., String>`:
- **`0.6e1`** (`≤ ~160` LOC produção, fora testes): parser/validador puro fail-closed
  `parse_replay_stage_output` em `xtask/src/rules.rs` + gancho do estágio `[6/6] replay` em
  `xtask/src/main.rs` (com diretório único `target/xtask-replay-<pid>`, `TempDirGuard`,
  `.env_remove("VIBERDEN_POLICY")` e verificação `summary.txt == stdout`; quando `!has_cli` mantém
  a linha pendente de status até `0.6e2` entrar).
- **`0.6e2`** (`≤ 600` LOC produção autorizados, fora testes — binário coeso `#![forbid(unsafe_code)]`
  que precisa entrar completo porque `xtask` `[6/6] replay` exercita o comando integral assim que
  `viberden-cli` aparece no workspace): novo crate `crates/viberden-cli` (`args.rs`, `replay.rs`,
  `main.rs`, `Cargo.toml`) + registro em `Cargo.toml`/`Cargo.lock` (acionando imediatamente `[6/6] replay`
  real no `cargo xtask check` sobre llvmpipe + Validation Layers!).

---

## 1. Superfície declarada (por sub-lote)

### Sub-lote `0.6e1` (`≤ ~160` LOC produção, fora testes)
Arquivos:
- `docs/tasks/lote-0.6e.md` (este desenho; `git rm` ao encerrar `0.6e2`)
- `xtask/src/rules.rs` (`ReplayStageSummary` + `parse_replay_stage_output` + testes unitários exaustivos)
- `xtask/src/main.rs` (`TempDirGuard`, `run_replay_stage` acionado quando `has_cli == true`, estágios `[1/6]`–`[6/6]`, mantendo o tripwire `has_shader` intacto)

### Sub-lote `0.6e2` (`≤ 600` LOC produção autorizados, fora testes)
Arquivos:
- `Cargo.toml` + `Cargo.lock` (adiciona `"crates/viberden-cli"` em `[workspace].members`; zero dependências externas novas)
- `crates/viberden-cli/Cargo.toml` (`layer = "app"`, `[lints] workspace = true`, deps somente do workspace: `viberden-build-info`, `viberden-gpu-core`, `viberden-gpu-vk`, `viberden-policy`, `viberden-types`)
- `crates/viberden-cli/src/main.rs` (`#![forbid(unsafe_code)]`, `fn main()` + `pub(crate) fn run_cli(...)`)
- `crates/viberden-cli/src/args.rs` (`pub(crate)` — parser puro fail-closed de `viberden-cli`)
- `crates/viberden-cli/src/replay.rs` (`pub(crate)` — streaming frame-a-frame `O(W × H)`, leitura limitada, checagem canônica anti-colisão, política injetada, verificação de round-trip e formatação determinística)
- `crates/viberden-cli/tests/cli_entrypoint.rs` (teste de integração em subprocesso hermético cobrindo `fn main()` via `CARGO_BIN_EXE_viberden-cli`)

Superfície de contrato CLI (`viberden-cli`, binário sem biblioteca pública — módulos internos usam `pub(crate)` para cumprir `unreachable_pub = "warn"`):
- `viberden-cli -h` / `viberden-cli --help` / `viberden-cli help` / `viberden-cli replay --help` / `viberden-cli replay -h`
- `viberden-cli replay (<trace.vrtrace> | --synthetic-clear-quad) --out <dir> [--frames N] [--width W] [--height H] [--validation] [--record <out.vrtrace>] [--record-from K]`

---

## 2. Problema verificado

Os sub-lotes `0.6a`–`0.6d` entregaram `.vrtrace` v1, `TraceReplaySession`, `RecordFromConfig` e
`VkHeadlessRenderer` no llvmpipe com Validation Layers, mas:
1. Ainda não existe o executável `viberden-cli replay` (`docs/tools.md` §4) para rodar traces
   `.vrtrace` ou sintéticos, emitir o bloco fixo de build/políticas/dispositivo/hashes em pico de
   memória `O(W × H)` (1 quadro), e validar round-trip `--record` / `--record-from K` relendo o
   arquivo gravado em disco.
2. `xtask/src/main.rs:509-514` ainda imprime `replay: viberden-cli not yet present` e falha se
   `viberden-cli` for adicionado sem ligar o estágio de replay headless no `cargo xtask check`.

---

## 3. Mecanismo e contratos

### 3.1 Estágio `[6/6] replay` no `xtask` (`0.6e1`)
- **`xtask/src/rules.rs`:**
  - `pub(crate) struct ReplayStageSummary { pub(crate) device_name: String, pub(crate) frames: u64, pub(crate) round_trip_compared: u64 }`.
  - `pub(crate) fn parse_replay_stage_output(stdout: &str, min_frames: u64, expected_from_frame: u64, min_compared: u64) -> Result<ReplayStageSummary, String>`:
    - Rejeita saída vazia e itera linha a linha com **gramática estrita + whitelist explícita** (qualquer linha não reconhecida falha fechado!):
      1. Exatamente 1 linha `"VibeRden build=..."` (bloco fixo de build presente e não-vazio).
      2. Exatamente 1 linha `"[Policy] effective:..."`.
      3. Exatamente 1 linha `"vulkan: "`:
         - Deve iniciar com `vulkan: device="`;
         - Lê o literal entre aspas respeitando escapes (`\\`, `\"`, `\n`, `\r`), rejeitando
           escape desconhecido, string não fechada ou `device_name` vazio;
         - Após a aspa de fechamento, exige espaço + exatamente 5 pares `chave=valor` separados por
           um único espaço (sem tokens sobrando):
           `driver=<non-empty>`, `software=<true|false>`, `validation=true`,
           `validation_errors=0`, `validation_warnings=<u64>`.
      4. Exatamente 1 linha `"frames: <N>"` (`N >= min_frames`, `N > 0`).
      5. Exatamente `N` linhas `"frame=<id> extent=<w>x<h> fence=<seq> xxh3=<hex32>"`:
         - `id: u64 > 0` estritamente crescente (`id > prev_id`),
         - `w: u32 > 0`, `h: u32 > 0`,
         - `seq: u64 > 0` estritamente crescente (`seq > prev_seq`),
         - `hex32` com exatamente 32 dígitos hexadecimais minúsculos (`0-9a-f`).
      6. Exatamente 1 linha `"round_trip: status=ok from_frame=<K> compared=<M>"`:
         - `K == expected_from_frame`, `K >= 1`, `K <= N`,
         - `M >= min_compared`,
         - `M == N.saturating_sub(K).saturating_add(1)` (garante que **todos** os quadros de `K` até `N` foram comparados!).
      7. Linhas opcionais permitidas na whitelist: `"quirk: "`, `"validation_warning: "`,
         `"[Policy] mitigation: "`, `"[Policy] safe_downgrade: "` (qualquer outra linha não-vazia →
         `Err("unexpected replay output line: ...")`).
- **`xtask/src/main.rs`:**
  - `TempDirGuard(PathBuf)`: cria/usa diretório único por processo
    `root.join("target").join(format!("xtask-replay-{}", std::process::id()))`, limpa antes de
    começar (ignorando apenas `io::ErrorKind::NotFound`, falhando em qualquer outro erro de I/O) e
    remove no `Drop` (mesmo em erro — nunca deixa `.vrtrace` residual).
  - Numeração em `run_check`: `[1/6] hygiene`, `[2/6] fmt`, `[3/6] clippy`, `[4/6] test`,
    `[5/6] cross-check`, `[6/6] replay`.
  - Quando `has_cli == false` (`0.6e1`): imprime
    `[6/6] replay: viberden-cli not yet present (headless .vrtrace replay pending)` e segue verde.
  - Quando `has_cli == true` (`0.6e2`): `run_replay_stage(&root, &cargo)`:
    - Invoca `cargo run --locked -p viberden-cli -- replay --synthetic-clear-quad --frames 3 --width 64 --height 64 --validation --record <tmp>/recorded.vrtrace --record-from 2 --out <tmp>/out`
      com **`.env_remove("VIBERDEN_POLICY")`** (hermético contra env do shell!).
    - Exige exit `0`, valida `stdout` com `parse_replay_stage_output(&stdout, 3, 2, 2)?`.
    - Antes do cleanup RAII, verifica: `<tmp>/out/summary.txt` existe e tem conteúdo idêntico a
      `stdout`, `<tmp>/out/hashes.txt` existe e é não-vazio, `<tmp>/recorded.vrtrace` existe e é
      não-vazio.
    - Imprime `      replay ok: device="<name>", validation=true, frames=3, round_trip=ok compared=2`.
  - Mantém `--windows-only` (early-return no cross-check Windows dos crates puros) e o tripwire
    fail-closed de `viberden-shader` intactos.

### 3.2 `crates/viberden-cli/src/args.rs` (`0.6e2`, puro, zero I/O)
- `pub(crate) enum CliCommand { Help, Replay(ReplayArgs) }`.
- `pub(crate) enum TraceInput { File(PathBuf), SyntheticClearQuad { frames: NonZeroU32, width: NonZeroU32, height: NonZeroU32 } }`.
- `pub(crate) struct RecordArgs { pub(crate) out_trace: PathBuf, pub(crate) from_frame: NonZeroU64 }`.
- `pub(crate) struct ReplayArgs { pub(crate) input: TraceInput, pub(crate) out_dir: PathBuf, pub(crate) frame_limit: Option<NonZeroU32>, pub(crate) validation: bool, pub(crate) record: Option<RecordArgs> }`.
- Constantes: `DEFAULT_SYNTHETIC_FRAMES = 3`, `DEFAULT_SYNTHETIC_WIDTH = 64`,
  `DEFAULT_SYNTHETIC_HEIGHT = 64`, `MAX_SYNTHETIC_FRAMES = 64`.
- Regras fail-closed em `pub(crate) fn parse_args(args: &[String]) -> Result<CliCommand, String>`:
  - `-h` / `--help` / `help`: aceitos apenas sem argumentos extras (paridade com `xtask/src/rules.rs`); `replay -h` / `replay --help` retornam `Ok(CliCommand::Help)`.
  - Validação de valores de caminho:
    - `--out <dir>` e `--record <file>`: rejeita vazio, contendo `\0`, **ou iniciado por `'-'`**
      (impede que `--out --validation` engula `--validation` e desabilite Validation Layers em silêncio!).
    - `<trace.vrtrace>` posicional: rejeita vazio, contendo `\0`, ou iniciado por `'-'` (qualquer
      token iniciado por `'-'` não reconhecido é erro de flag desconhecida).
  - Exige exatamente 1 fonte (`<trace.vrtrace>` OU `--synthetic-clear-quad`) e `--out <dir>` obrigatório.
  - Rejeita flags duplicadas (`--out`, `--frames`, `--width`, `--height`, `--record`, `--record-from`,
    `--synthetic-clear-quad`, `--validation`).
  - `--width W` e `--height H`: exigem `--synthetic-clear-quad` e `1 <= dim <= MAX_TARGET_DIMENSION` (`4096`).
  - `--frames N` (`NonZeroU32`): com `--synthetic-clear-quad`, exige `1..=MAX_SYNTHETIC_FRAMES`;
    com `<trace.vrtrace>`, define `frame_limit = Some(N)` e é **proibido** junto com `--record`.
  - `--record-from K` (`NonZeroU64`): exige `--record` (default `K = 1` se `--record` sem
    `--record-from`); com `--synthetic-clear-quad`, exige `K <= frames`.

### 3.3 `crates/viberden-cli/src/replay.rs` (`0.6e2`, `#![forbid(unsafe_code)]`)
- **Tipos enxutos (pico `O(W × H)` — ZERO retenção acumulada de `rgba_bytes`!):**
  - `pub(crate) struct FrameDigest { pub(crate) frame_id: FrameId, pub(crate) width: u32, pub(crate) height: u32, pub(crate) fence_seq: GpuFenceSeq, pub(crate) pixel_hash: Xxh3Hash128 }`.
  - `pub(crate) struct RenderRunDigest { pub(crate) device_name: String, pub(crate) driver_version: DriverVersion, pub(crate) is_software_renderer: bool, pub(crate) validation_enabled: bool, pub(crate) quirk_logs: Vec<String>, pub(crate) frames: Vec<FrameDigest>, pub(crate) validation_report: ValidationReport }`.
- **Renderização streaming quadro a quadro (`render_outcome_digests`):**
  - Cria `VkHeadlessContext::new(&VkHeadlessConfig { require_validation, extra_instance_extensions: Vec::new(), extra_device_extensions: Vec::new() })` e `VkHeadlessRenderer::new(ctx)`.
  - Lê metadados (`device_name`, `driver_version`, `is_software_renderer`, `validation_enabled`,
    `quirk_logs`) via `renderer.context()` antes de `finish()`.
  - Itera `for frame in &outcome.frames` chamando `renderer.render_frame_packets(&frame.packets)?`:
    - Valida `rendered.frame_id == frame.frame_id` (falha fechado em divergência);
    - Extrai `FrameDigest` (`frame_id`, `width`, `height`, `fence_seq`, `pixel_hash`) e **descarta `rendered.rgba_bytes` imediatamente** ao fim de cada iteração!
  - Chama `let validation_report = renderer.finish()?;` (capturando qualquer leak/erro de teardown).
- **Leitura limitada e guardas de caminho:**
  - `max_trace_file_bytes(limits: &VrTraceLimits) -> u64`:
    `limits.max_uncompressed_bytes.saturating_add(u64::from(limits.max_metadata_bytes)).saturating_add(1_048_576)`.
  - `read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String>`:
    `File::open(path)?.take(max_bytes.saturating_add(1))`, falha fechado se `buf.len() > max_bytes`.
  - `parent_dir_to_create(path: &Path) -> Option<&Path>`: devolve `Some(p)` apenas quando
    `path.parent()` existe e `!p.as_os_str().is_empty()`.
  - `canonicalize_for_collision(path: &Path) -> Result<PathBuf, String>`: se `path` existir, usa
    `fs::canonicalize(path)`; senão canonicaliza o pai existente (ou `env::current_dir()` quando o
    pai for vazio/relativo) + `file_name` (ou caminho resolvido quando o pai ainda será criado).
  - `check_record_path_collisions(rec_path: &Path, input_file: Option<&Path>, out_dir: &Path) -> Result<(), String>`:
    antes de gravar `rec_path`, rejeita colisão canônica de `rec_path` contra `input_file` (se
    `File`), `out_dir`, `out_dir.join("summary.txt")` e `out_dir.join("hashes.txt")`!
- **Política, merge de validação, verificação de round-trip e formatação:**
  - `resolve_cli_policy(env_result: Result<Option<String>, PolicyProblem>) -> Result<PolicySet, String>`:
    rejeita `Err(problem)` ou qualquer `PolicyProblem` com `ProblemSeverity::Error`.
  - `merge_validation_reports(a: &ValidationReport, b: &ValidationReport) -> ValidationReport`:
    soma `error_count`/`warning_count` via `saturating_add` e concatena `messages` (limitado a 64).
  - `verify_round_trip_hashes(a_frames: &[FrameDigest], b_frames: &[FrameDigest], from_frame: NonZeroU64) -> Result<usize, String>`:
    usa `saturating_sub(1)` / `saturating_add`, exige `start < a_frames.len()`, `b_frames.len() == expected.len()` (`> 0`), `fa.width == fb.width && fa.height == fb.height` e `fa.pixel_hash == fb.pixel_hash` (reportando ordinal `from_frame + offset` e hashes na 1ª divergência).
  - `format_replay_report(build: &BuildIdentity, policies: &PolicySet, run: &RenderRunDigest, round_trip: Option<(NonZeroU64, usize)>) -> String`:
    - `build.format_header_line()`
    - `policies.format_effective_log()`
    - `vulkan: device="<escaped>" driver=<driver_version> software=<bool> validation=<bool> validation_errors=<n> validation_warnings=<n>`
    - `quirk: <sanitized>` para cada item de `run.quirk_logs`
    - `validation_warning: <sanitized>` para cada mensagem em `run.validation_report.messages` quando `warning_count > 0`
    - `frames: <count>`
    - `frame=<id.get()> extent=<w>x<h> fence=<seq.get()> xxh3=<hash>` para cada quadro
    - Se round-trip: `round_trip: status=ok from_frame=<K> compared=<M>`.
  - `format_hashes_file(frames: &[FrameDigest]) -> String`: `<id.get()> <w>x<h> <hash>\n` por quadro.
- **`run_replay(args: &ReplayArgs, env_policy: Result<Option<String>, PolicyProblem>) -> Result<String, String>`:**
  1. `policies = resolve_cli_policy(env_policy)?`.
  2. Se `record = Some(rec)`: cria `out_dir` e valida `check_record_path_collisions` antes de gravar
     (ou valida antes de tocar o disco para evitar sobrescrever arquivo de entrada!).
  3. Carrega/gera `doc_a`, roda `TraceReplaySession::new(ReplayLimits::default())` (`replay_document`
     ou `replay_document_from` com `producer_build: CURRENT.version_tag()`), aplica `frame_limit`
     (falhando fechado se `limit > frames.len()`), exige `!outcome_a.frames.is_empty()`.
  4. `run_a = render_outcome_digests(&outcome_a, args.validation)?`.
  5. Se `record = Some(rec)`: codifica `recorded_trace` em `VrTraceCodec::Lz4Chunks`, valida
     `check_record_path_collisions`, cria `parent_dir_to_create(&rec.out_trace)`, grava
     `rec.out_trace`, relê via `read_bounded_file` → `decode_trace` → `TraceReplaySession` →
     `run_b = render_outcome_digests(&outcome_b, args.validation)?`, faz
     `verify_round_trip_hashes(&run_a.frames, &run_b.frames, rec.from_frame)?` e consolida
     `run_a.validation_report = merge_validation_reports(&run_a.validation_report, &run_b.validation_report)`.
  6. Cria `args.out_dir`, grava `summary.txt` e `hashes.txt`, e retorna o texto de `summary.txt`.

### 3.4 `crates/viberden-cli/src/main.rs` (`0.6e2`, `#![forbid(unsafe_code)]`)
- `pub(crate) fn run_cli(args: &[String], env_policy: Result<Option<String>, PolicyProblem>, out: &mut dyn Write, err: &mut dyn Write) -> ExitCode`:
  - Em `Help`, escreve `usage()` em `out` (se escrita falhar → `FAILURE`, senão `SUCCESS`).
  - Em `Replay`, executa `run_replay(&replay_args, env_policy)`, escreve relatório em `out` (se escrita falhar → `FAILURE`).
  - Em qualquer erro, escreve diagnóstico em `err` e retorna `ExitCode::FAILURE`.
- `fn main() -> ExitCode`: coleta `env::args().skip(1)`, chama `viberden_policy::read_env_policy()` e
  delega a `run_cli` com `io::stdout().lock()` e `io::stderr().lock()`.

---

## 4. Dono, thread e tempo de vida

- `viberden-cli` roda em 1 thread principal (dona exclusiva de `VkHeadlessContext` /
  `VkHeadlessRenderer`), chamando `finish()` em `A` e em `B` antes de encerrar.
- Diretórios temporários de `xtask` (`target/xtask-replay-<pid>`) e dos testes de `viberden-cli`
  (`std::env::temp_dir().join(format!("viberden-cli-test-{pid}-{seq}"))`) possuem guardas RAII
  removendo tudo no `Drop`.

---

## 5. O que NÃO muda

- Não altera nenhum crate da Camada 1 (`build-info`, `types`, `policy`, `session`, `control`,
  `memory-model`, `gpu-core`) nem `viberden-gpu-vk` (Camada 2).
- Não implementa subcomandos futuros (`inspect`, `shader`, `bench`, `cpu-oracle`, `control`).
- Não commita nenhum arquivo `.vrtrace` nem log no repositório git.

---

## 6. Testes, mutação e critério de parada

- Em **cada** sub-lote (`0.6e1` e `0.6e2` separadamente):
  - `cargo xtask check` verde (`0 failed, 0 ignored`; em `0.6e2` executando `[6/6] replay` real no
    llvmpipe com Validation Layers e round-trip `--record-from 2`!),
  - `cargo xtask check --windows-only` verde,
  - em `0.6e2`: `cargo check --target x86_64-pc-windows-msvc -p viberden-cli` verde,
  - `cargo xtask check --mutants --mutants-base <base>` com `caught > 0`, `missed == 0`, `timeout == 0`.
- Testes obrigatórios **`0.6e1`** (`xtask/src/rules.rs`):
  - Saída válida completa com `device_name` contendo espaços/parênteses (`"llvmpipe (LLVM 20.1.8, 256 bits)"`) e linhas opcionais (`quirk: `, `validation_warning: `, `[Policy] mitigation: `, `[Policy] safe_downgrade: `);
  - Escape válido de `\"` / `\\` em `device_name`, e tentativa de injeção `device="\" validation=true validation_errors=0"` com `validation=false` real rejeitada!;
  - Rejeição de: build header ausente/duplicado, `[Policy] effective:` ausente, `vulkan:` ausente/malformado/com tokens sobrando/`device=""`/`software=maybe`/`validation=false`/`validation_errors=1`, linha desconhecida fora da whitelist, `frames: 0` ou `< min_frames`, contagem de linhas `frame=` divergente, `frame=0`, `frame_id` ou `fence` não-monotônicos, `xxh3` curto/maiúsculo/não-hex, `round_trip` ausente/`from_frame` errado/`compared < min_compared`/`compared != frames - from_frame + 1`.
- Testes obrigatórios **`0.6e2`** (`crates/viberden-cli`, com temp dirs únicos `pid` + `AtomicU64` + RAII):
  - `args::tests`: `-h`, `--help`, `help`, `replay --help`, rejeição de args após `help`/`--help`; `--synthetic-clear-quad` (defaults e overrides), `<file.vrtrace>`, `--validation`, `--record`, `--record-from`; rejeição de `--out --validation` / `--record --validation` (valor iniciado por `'-'`), caminho vazio/`\0`, flags desconhecidas/duplicadas, 0 ou 2 inputs, `--width`/`--height` com arquivo, `--frames` + `--record` com arquivo, `--record-from` sem `--record`, `K > frames`, bounds `0` / `> 4096` / `> 64`.
  - `replay::tests`: `verify_round_trip_hashes` (`from_frame = 1`, `from_frame = 2`, `> len`, len divergente, dimensão divergente, hash divergente); `format_replay_report` (escapes em `device_name`, `quirk_logs`, `validation_warning`) e `format_hashes_file`; `resolve_cli_policy` (`Ok(None)`, válida, `Err(PolicyProblem)`, política inválida); `merge_validation_reports` (`warning_count > 0` em `A` e `B`); `parent_dir_to_create` (`"b.vrtrace"` → `None`, `"dir/b.vrtrace"` → `Some("dir")`); `read_bounded_file` (`<`, `==`, `> max_bytes`); `check_record_path_collisions` (`./A.vrtrace` colidindo com `A.vrtrace`, `out/summary.txt`, `out/hashes.txt`, `out`);
  - End-to-end no llvmpipe + `VK_LAYER_KHRONOS_validation` via `run_cli` (hermético com `env_policy = Ok(None)`):
    1. `--synthetic-clear-quad --frames 3 --width 64 --height 64 --validation --record <tmp>/b.vrtrace --record-from 2 --out <tmp>/out` → `SUCCESS`, `summary.txt == stdout`, `hashes.txt`, `b.vrtrace`, `round_trip: status=ok from_frame=2 compared=2`;
    2. Replay de `<tmp>/b.vrtrace` do disco → `SUCCESS`, `frames: 2`, hashes idênticos aos quadros 2 e 3;
    3. `--frames 2` (exato `N == len`) e `--frames 1` (truncamento) em `<tmp>/b.vrtrace` → `SUCCESS`; `--frames 3` (`> len`) → `FAILURE`;
    4. Trace válido com 0 quadros (`SnapshotEnd` + `End`) → `FAILURE`; arquivo `.vrtrace` corrompido → `FAILURE`;
    5. Falha de escrita em `out` em `run_cli` → `FAILURE` (não engole erro de I/O).
- **Pare se:** `0.6e1` ultrapassar `200` LOC produção ou `0.6e2` ultrapassar `600` LOC produção (fora `#[cfg(test)]`), qualquer `.vrtrace` vazar para o working tree, ou qualquer mutante sobreviver.
