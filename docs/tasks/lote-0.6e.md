# Lote 0.6e — `viberden-cli` (`replay`) e estágio de replay headless no `cargo xtask check`

**Classe:** Contrato (`docs/roles/orchestrator.md` §1) — introduz o crate CLI da Camada 3
(`viberden-cli`, `layer = "app"`, `#![forbid(unsafe_code)]`) com o contrato de linha de comando
`viberden-cli replay` (`docs/tools.md` §4) e liga o estágio de replay headless `.vrtrace` +
`VK_LAYER_KHRONOS_validation` + round-trip `--record-from 2` no comando único de verde
`cargo xtask check` (`xtask/src/rules.rs` + `xtask/src/main.rs`), substituindo o tripwire
fail-closed atual em `xtask/src/main.rs:509-513`.

Teto de tamanho: **`≤ ~390` LOC só-código de produção** (fora `#[cfg(test)]`, teto duro `420` LOC
conforme `docs/roles/orchestrator.md` §3 — se estourar antes de commitar, parar e reportar). Sem
aliases `type Res<T>` em assinaturas `Result<..., String>` (garantindo mutantes viáveis no
`cargo-mutants`).

---

## 1. Superfície declarada

Arquivos tocados/criados:
- `docs/tasks/lote-0.6e.md` (este desenho; `git rm` ao encerrar `0.6e`)
- `Cargo.toml` + `Cargo.lock` (adiciona `"crates/viberden-cli"` em `[workspace].members`; zero dependências externas novas)
- `crates/viberden-cli/Cargo.toml` (`layer = "app"`, `[lints] workspace = true`, deps somente do workspace: `viberden-build-info`, `viberden-gpu-core`, `viberden-gpu-vk`, `viberden-policy`, `viberden-types`)
- `crates/viberden-cli/src/main.rs` (`#![forbid(unsafe_code)]`, entrada CLI fina + `run_cli` testável)
- `crates/viberden-cli/src/args.rs` (parser puro fail-closed de `viberden-cli replay` e `--help`)
- `crates/viberden-cli/src/replay.rs` (execução de replay/round-trip, leitura limitada de arquivo, resolução de políticas, verificação pura de hashes `Xxh3Hash128` e formatação determinística do relatório)
- `xtask/src/rules.rs` (parser/validador puro `ReplayStageSummary` + `parse_replay_stage_output`)
- `xtask/src/main.rs` (execução do estágio `[6/6] replay` via `viberden-cli` sobre diretório temporário sob `target/xtask-replay` com limpeza garantida em sucesso e erro)

Superfície de contrato CLI (`viberden-cli`, binário sem biblioteca pública):
- `viberden-cli --help` / `viberden-cli help`
- `viberden-cli replay (<trace.vrtrace> | --synthetic-clear-quad) --out <dir> [--frames N] [--width W] [--height H] [--validation] [--record <out.vrtrace>] [--record-from K]`

---

## 2. Problema verificado

Os sub-lotes `0.6a`–`0.6d` entregaram `.vrtrace` v1, `TraceReplaySession`, `RecordFromConfig` e
`VkHeadlessRenderer` no llvmpipe com Validation Layers, mas:
1. Ainda não existe o executável `viberden-cli replay` especificado em `docs/tools.md` §4 para
   executar traces `.vrtrace` ou sintéticos, emitir o bloco fixo de build/políticas/dispositivo/hashes
   e validar o round-trip `--record` / `--record-from K` a partir do arquivo gravado em disco.
2. `xtask/src/main.rs:509-514` ainda imprime `replay: viberden-cli not yet present` e bloqueia
   qualquer inclusão de `viberden-cli` no workspace até que o estágio real de replay headless com
   Validation Layers e round-trip esteja ligado ao comando único de verde `cargo xtask check`.

---

## 3. Mecanismo e contratos

### 3.1 `crates/viberden-cli/src/args.rs` (puro, zero I/O)
- `CliCommand`: `Help` | `Replay(ReplayArgs)`.
- `TraceInput`:
  - `File(PathBuf)`
  - `SyntheticClearQuad { frames: NonZeroU32, width: NonZeroU32, height: NonZeroU32 }`
- `RecordArgs`: `{ out_trace: PathBuf, from_frame: NonZeroU64 }`.
- `ReplayArgs`: `{ input: TraceInput, out_dir: PathBuf, frame_limit: Option<NonZeroU32>, validation: bool, record: Option<RecordArgs> }`.
- Limites e guardas fail-closed em `parse_args(args: &[String]) -> Result<CliCommand, String>`:
  - Constantes: `DEFAULT_SYNTHETIC_FRAMES = 3`, `DEFAULT_SYNTHETIC_WIDTH = 64`,
    `DEFAULT_SYNTHETIC_HEIGHT = 64`, `MAX_SYNTHETIC_FRAMES = 64`.
  - Exige exatamente 1 fonte (`<trace.vrtrace>` posicional **ou** `--synthetic-clear-quad`).
  - `--out <dir>` obrigatório, não-vazio e sem `\0`; rejeita flags repetidas (`--out`, `--frames`,
    `--width`, `--height`, `--record`, `--record-from`, `--synthetic-clear-quad`, `--validation`).
  - `--width W` e `--height H`: exigem `--synthetic-clear-quad` e `1 <= dim <= MAX_TARGET_DIMENSION`
    (`4096`); rejeitados se usados com `<trace.vrtrace>`.
  - `--frames N` (`NonZeroU32`):
    - Com `--synthetic-clear-quad`: define `frames` (`1..=MAX_SYNTHETIC_FRAMES`);
    - Com `<trace.vrtrace>`: define `frame_limit = Some(N)`, **proibido** junto com `--record`
      (pois `--record` regrava até o fim do trace — evita discrepância silenciosa entre quadros
      renderizados de `A` e regravados em `B`).
  - `--record <out.vrtrace>`: não-vazio, sem `\0`; quando input é `File(in_path)`, rejeita se
    `out_trace == in_path` (evita sobrescrever o trace de entrada).
  - `--record-from K` (`NonZeroU64`, ordinal 1-based): exige `--record` (default `K = 1` quando
    `--record` é passado sem `--record-from`); com `--synthetic-clear-quad`, exige `K <= frames`.
  - Rejeita qualquer flag desconhecida ou argumento posicional excedente.

### 3.2 `crates/viberden-cli/src/replay.rs` (`#![forbid(unsafe_code)]`)
- **Leitura limitada anti-OOM/TOCTOU:**
  - `max_trace_file_bytes(limits: &VrTraceLimits) -> u64`:
    `limits.max_uncompressed_bytes + u64::from(limits.max_metadata_bytes) + 1_048_576` (com
    `saturating_add`).
  - `read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String>`: abre `File::open`
    e lê via `Read::take(max_bytes.saturating_add(1))`, falhando fechado se `buf.len() > max_bytes`.
- **Política efetiva (sem `std::env::var` fora de `viberden-policy`):**
  - `resolve_cli_policy(env_raw: Option<&str>) -> Result<PolicySet, String>`: chama
    `PolicySet::resolve(&[], env_raw)` e falha fechado se existir qualquer `PolicyProblem` com
    `ProblemSeverity::Error`. Em `run_replay`, lê `viberden_policy::read_env_policy()` e passa o
    valor para `resolve_cli_policy`.
- **Verificação pura de round-trip:**
  - `verify_round_trip_hashes(a_frames: &[RenderedFrame], b_frames: &[RenderedFrame], from_frame: NonZeroU64) -> Result<usize, String>`:
    - Calcula índice 0-based `start = usize::try_from(from_frame.get() - 1)`; exige
      `start < a_frames.len()` e `expected = a_frames.get(start..)` não-vazio.
    - Exige `b_frames.len() == expected.len()`.
    - Para cada par `(offset, (fa, fb))`: exige `fa.width == fb.width && fa.height == fb.height` e
      `fa.pixel_hash == fb.pixel_hash`, falhando fechado com ordinal exato (`from_frame + offset`) e
      hashes `A` vs `B` na primeira divergência!
    - Retorna `Ok(expected.len())`.
- **Formatação estruturada determinística:**
  - `format_replay_report(build: &BuildIdentity, policies: &PolicySet, summary: &HeadlessRenderSummary, validation_report: &ValidationReport, round_trip: Option<(NonZeroU64, usize)>) -> String`:
    1. `build.format_header_line()` (bloco fixo de build: `VibeRden build=...`).
    2. `policies.format_effective_log()` (`[Policy] effective:...`).
    3. `vulkan: device="<escaped_name>" driver=<driver_version> software=<bool> validation=<bool> validation_errors=<n> validation_warnings=<n>`
       (com escape de `\`/`"`/`\n`/`\r` em `device_name` — impede injeção de linha no log).
    4. `quirk: <line>` para cada entrada em `summary.quirk_logs` (sanitizada contra `\r`/`\n`).
    5. `frames: <count>`.
    6. Para cada quadro: `frame=<frame_id> extent=<w>x<h> fence=<fence_seq> xxh3=<pixel_hash>`.
    7. Se round-trip executado: `round_trip: status=ok from_frame=<K> compared=<M>`.
  - `format_hashes_file(frames: &[RenderedFrame]) -> String`: `<frame_id> <w>x<h> <pixel_hash>\n` por quadro.
- **Execução `run_replay(args: &ReplayArgs) -> Result<String, String>`:**
  1. Resolve política (`read_env_policy` → `resolve_cli_policy`).
  2. Carrega `doc_a`: `build_synthetic_clear_quad_trace(frames, width, height)` OU
     `read_bounded_file(path, max_trace_file_bytes(&limits))` → `decode_trace(&bytes, &limits)`.
  3. Reexecuta `doc_a` em `TraceReplaySession::new(ReplayLimits::default())`:
     - Com `record = Some(rec)`: `replay_document_from(&doc_a, &RecordFromConfig { from_frame: rec.from_frame, producer_build: CURRENT.version_tag() })`.
     - Com `record = None`: `replay_document(&doc_a)`; se `frame_limit = Some(n)`, exige
       `n <= outcome_a.frames.len()` e trunca `outcome_a.frames` para `n`.
     - Exige `!outcome_a.frames.is_empty()`.
  4. Renderiza `outcome_a` em `VkHeadlessContext::new(&VkHeadlessConfig { require_validation: args.validation, .. })`
     → `VkHeadlessRenderer::new` → `render_replay_outcome(&outcome_a)` → `val_a = renderer.finish()?`
     (falha fechado se `require_validation == true` e layer ausente, ou se qualquer erro de
     validação/leak ocorrer durante renderização ou teardown!).
  5. Se `record = Some(rec)`:
     - Extrai `recorded_doc = outcome_a.recorded_trace.ok_or(...)`, codifica via
       `encode_trace(&recorded_doc, VrTraceCodec::Lz4Chunks, &limits)`, cria diretório pai de
       `rec.out_trace` (se não-vazio) e grava o arquivo `.vrtrace` em disco.
     - Relê o arquivo gravado do disco (`read_bounded_file` → `decode_trace`), executa
       `TraceReplaySession::new(ReplayLimits::default()).replay_document(&doc_b)`, renderiza num
       **novo** `VkHeadlessContext` + `VkHeadlessRenderer` zerado com o mesmo `require_validation`,
       chama `val_b = renderer_b.finish()?` (agregando `val_b.warning_count` no `ValidationReport`
       consolidado; `error_count > 0` já falha fechado em `finish()?`), e executa
       `compared = verify_round_trip_hashes(&summary_a.frames, &summary_b.frames, rec.from_frame)?`.
  6. Cria `args.out_dir` (`create_dir_all`), grava `summary.txt` e `hashes.txt`, e retorna o texto
     de `summary.txt` para escrita em `stdout`.

### 3.3 `crates/viberden-cli/src/main.rs` (`#![forbid(unsafe_code)]`)
- `run_cli(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> ExitCode`: despacha
  `parse_args` (`Help` imprime `usage()` e retorna `SUCCESS`; `Replay` chama `run_replay`, escreve
  relatório em `out` e retorna `SUCCESS`; qualquer erro escreve diagnóstico em `err` e retorna
  `FAILURE`).
- `fn main() -> ExitCode`: coleta `std::env::args().skip(1)` e chama `run_cli` com `stdout().lock()`
  e `stderr().lock()` (zero `print_stdout`/`print_stderr` e zero `#[expect]` necessários!).

### 3.4 Integração no `xtask` (`xtask/src/rules.rs` + `xtask/src/main.rs`)
- **`xtask/src/rules.rs`:**
  - `pub(crate) struct ReplayStageSummary { pub(crate) device_name: String, pub(crate) frames: u64, pub(crate) round_trip_compared: u64 }`.
  - `pub(crate) fn parse_replay_stage_output(stdout: &str, min_frames: u64, expected_from_frame: u64, min_compared: u64) -> Result<ReplayStageSummary, String>`:
    - Exige:
      1. Linha iniciando com `"VibeRden build="` (bloco fixo de build presente),
      2. Linha iniciando com `"[Policy] effective:"` (política efetiva logada),
      3. Linha `"vulkan: "` contendo `device="<non-empty>"`, `validation=true` e `validation_errors=0` (rejeita se device vazio, validação desligada ou erros != 0),
      4. Linha `"frames: <N>"` com `N >= min_frames`,
      5. Exatamente `N` linhas `"frame=<id> extent=<w>x<h> fence=<seq> xxh3=<32 hex lowercase>"` (com `w > 0`, `h > 0`, `seq > 0` e 32 dígitos hex válidos),
      6. Linha `"round_trip: status=ok from_frame=<K> compared=<M>"` com `K == expected_from_frame` e `M >= min_compared`.
    - Rejeita se qualquer linha obrigatória estiver ausente, duplicada ou malformada.
- **`xtask/src/main.rs`:**
  - Atualiza passos de `run_check` para `[1/6]`–`[6/6]`:
    - `[6/6] replay: running headless .vrtrace round-trip with Validation Layers...`
    - Guard RAII `TempDirGuard(PathBuf)` sobre `root.join("target").join("xtask-replay")` que remove
      o diretório antes de começar e no `Drop` (mesmo em erro — nunca deixa `.vrtrace` no disco!).
    - Invoca `cargo run --locked -p viberden-cli -- replay --synthetic-clear-quad --frames 3 --width 64 --height 64 --validation --record <tmp>/recorded.vrtrace --record-from 2 --out <tmp>/out`
      capturando `(ok, stdout, stderr)`.
    - Exige `ok == true`, valida `stdout` via `parse_replay_stage_output(&stdout, 3, 2, 2)?`,
      confirma existência e tamanho `> 0` de `<tmp>/out/summary.txt`, `<tmp>/out/hashes.txt` e
      `<tmp>/recorded.vrtrace` antes do cleanup RAII, e imprime:
      `replay: ok (device="<name>", validation=true, frames=3, round_trip=ok compared=2)`.
  - Remove o stub fail-closed de `viberden-cli` em `emit_stage_statuses` (mantendo o tripwire de
    `viberden-shader` intacto!).
  - `--windows-only` mantém o contrato atual (early-return no cross-check Windows dos crates puros).

---

## 4. Dono, thread e tempo de vida

- `viberden-cli` executa sequencialmente em 1 thread principal (dona exclusiva de
  `VkHeadlessContext` e `VkHeadlessRenderer`), chamando `finish()` antes de encerrar.
- Diretório temporário do `xtask` vive exclusivamente sob `target/xtask-replay` (ignorado pelo git)
  e é removido no `Drop` de `TempDirGuard`.

---

## 5. O que NÃO muda

- Não altera nenhum crate da Camada 1 (`build-info`, `types`, `policy`, `session`, `control`,
  `memory-model`, `gpu-core`) nem `viberden-gpu-vk` (Camada 2).
- Não implementa subcomandos futuros (`inspect`, `shader`, `bench`, `cpu-oracle`, `control`), que
  pertencem às Fases 1–2.
- Não commita nenhum arquivo `.vrtrace` nem log no repositório git.

---

## 6. Testes, mutação e critério de parada

- Testes obrigatórios:
  - `crates/viberden-cli`:
    - `args::tests`: todos os caminhos válidos (`--help`, `help`, `--synthetic-clear-quad` com defaults e overrides, `<file.vrtrace>`, `--validation`, `--record`, `--record-from`) e fail-closed (sem subcomando, subcomando desconhecido, sem input, dois inputs, sem `--out`, flag duplicada, `--width`/`--height` com arquivo, `--frames` com `--record` em arquivo, `--record-from` sem `--record`, `K > frames`, `width`/`height` `0` ou `> 4096`, `frames` `0` ou `> 64`, `out_trace == input_file`, caminho vazio ou com `\0`).
    - `replay::tests`:
      - `verify_round_trip_hashes`: match exato (`from_frame = 1` e `from_frame = 2`), `from_frame > a.len()`, contagem divergente `b.len() != expected.len()`, dimensão divergente, hash divergente (reportando ordinal exato);
      - `format_replay_report` (incluindo escape de caracteres de controle/aspas em `device_name` e `quirk_logs`) e `format_hashes_file`;
      - `resolve_cli_policy` (None, política válida, política inválida fail-closed);
      - `read_bounded_file` (arquivo dentro do limite, exatamente no limite, 1 byte acima do limite);
      - End-to-end real no llvmpipe + `VK_LAYER_KHRONOS_validation` via `run_cli`:
        1. `replay --synthetic-clear-quad --frames 3 --width 64 --height 64 --validation --record <tmp>/b.vrtrace --record-from 2 --out <tmp>/out` → `ExitCode::SUCCESS`, `summary.txt`, `hashes.txt` e `b.vrtrace` gravados e validados, `round_trip: status=ok from_frame=2 compared=2`;
        2. Replay subsequente lendo o arquivo `<tmp>/b.vrtrace` do disco (`replay <tmp>/b.vrtrace --validation --out <tmp>/out2`) → `ExitCode::SUCCESS`, `frames: 2`, hashes idênticos aos quadros 2 e 3 da execução anterior!
        3. Replay de arquivo com `--frames 1` (truncamento válido) e `--frames 99` (fail-closed `ExitCode::FAILURE`).
        4. Teste de detecção de corrupção (arquivo `.vrtrace` corrompido retorna `ExitCode::FAILURE`).
  - `xtask/src/rules.rs`:
    - `parse_replay_stage_output`: saída válida completa, falta de build header, falta de `[Policy] effective:`, `validation=false`, `validation_errors=1`, `device=""`, `frames < min_frames`, número de linhas `frame=` diferente de `frames`, `xxh3` malformado/curto, `round_trip` ausente ou `from_frame` errado ou `compared < min_compared`, linhas duplicadas.
- Verificação verde obrigatória:
  - `cargo xtask check` (executando `[1/6]`–`[6/6]` inclusive o replay headless real no llvmpipe com Validation Layers e round-trip `--record-from 2`, saindo `0`, 0 falhas, 0 ignorados, working tree limpo sem `.vrtrace` residual!).
  - `cargo xtask check --windows-only` (verde).
  - `cargo check --target x86_64-pc-windows-msvc -p viberden-cli` (verde).
  - `cargo xtask check --mutants --mutants-base <base>` com `caught > 0`, `missed == 0`, `timeout == 0`.
- **Pare se:** produção líquida de `0.6e` (fora `#[cfg(test)]`) ultrapassar `420` LOC só-código, qualquer arquivo `.vrtrace` vazar para fora de `target/` / `temp_dir()`, ou qualquer mutante sobreviver.
