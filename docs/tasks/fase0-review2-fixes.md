# Correções da revisão `e5a80ad..bc35bfd` (Fase 0)

Arquivo de passagem descartável (sobrescrever no lugar; `git rm` ao fechar). Escopo: 141 commits
revisados em `bc35bfd` com as lentes correção, imagem e desempenho. Grau entre parênteses. Cada
correção de código entra com teste que falha sem ela (mutação no código tocado). Ordem sugerida:
B → imagem → contrato → desempenho.

## [B] Bloqueantes (fecham antes da porta para `main`)

- **B1 `memory-model` — pouso velho sobrescreve bytes novos de outro dono.** `readback.rs:318-328`
  (`plan_page_slice`) e `:521` comparam e gravam `ticket.source_work_seq` em vez do `WorkSeq` da
  extensão que pousa (verificado + probe medido; `1e0ede8`, `2a80723`). Desenho corrigido em §7.3
  regra 1. Teste: buffer A `ws5` + imagem B aliasada `ws7`, os dois tickets com `source=7`, nas
  duas ordens de pouso.

- **B2 `gpu-vk` — present maior que a área inicializada.** Clear com `BeginRenderPass` 8×8 e
  `Present` 16×16 é aceito: 192 de 256 pixels indefinidos, Validation Layers sem erro (medido no
  llvmpipe; `cmd_ops.rs:287-318`, `headless.rs:375-389,423-439`). A transição de layout satisfaz a
  guarda mesmo com conteúdo parcial. Fechar: inicialização integral no primeiro uso, ou rastrear a
  região definida e recusar `LOAD`/`Present` que a excedam; testar 8×8→16×16 e o controle integral.
- **B3 `build-info`/`cli` — otimização confirmada diferente da aplicada.**
  `cargo rustc --release -p viberden-cli -- -C opt-level=0` loga `opt=3`, `binary_confirmed=true`,
  `benchmark_clean=true` (medido): `build.rs:31-66` lê `OPT_LEVEL`/`CARGO_ENCODED_RUSTFLAGS`, mas os
  argumentos finais de `cargo rustc --` vão direto ao compilador (`build-info/lib.rs:135-194,292-317`).
  Fechar: vincular a confirmação aos argumentos efetivos ou invalidar o benchmark; testar esse
  binário e um release convencional de controle.

B2 e B3 vêm da revisão paralela `0530b45` (arquivo `revisao-diffs-bc35bfd.md`, consolidado aqui);
os controles positivos dela (staging curto preserva `Landing`, `StalePlan` após detach, `Unclean`
com `remaining_armed=1`, recusa de `CpuWrite` em cache e de `gpu_threading=split`) passaram.

## Imagem

- **I1** `present_filter` resolve `bilinear` mas o blit roda `NEAREST` (`gpu-vk/cmd_ops.rs:416`
  vs `policy/registry.rs:270`; verificado; `38131ce`). O log tem de dizer o que rodou.
- **I2** Hash da imagem apresentada: o readback copia a origem, não a swapchain; blit, filtro e
  ordem R/B nunca são conferidos (lido). É o teste que pega I1.
- **I3** Vertex buffer aliasando imagem escrita pela GPU lê bytes pré-render e devolve `Ok`
  (`gpu-core/replay/mod.rs:615-622`; medido). Falhar fechado como no `CpuWrite`.
- **I4** `frame_signature` (`record_from.rs:208-221`) ignora alvo de pass/present: trace que
  apresenta a imagem errada passa no round-trip (lido).
- **I5** Ligar sync validation (`VkValidationFeaturesEXT`) no replay/testes: hoje dá
  `SYNC-HAZARD-WRITE-AFTER-WRITE` em `vkCmdCopyImageToBuffer` por falta de barreira antes da
  escrita do buffer de readback (`cmd_ops.rs:434-446`; medido).
- **I6** Swapchain só aceita `R8G8B8A8_UNORM` sem exigir `SRGB_NONLINEAR`; NVIDIA/Windows costuma
  expor só BGRA8 (hipótese — conferir no PC).

## Contrato

- **C1** `PassTracker` decide e é descartado (`let _ = evaluate_*`, `replay/mod.rs:595,656`;
  verificado): pass novo por draw com contadores em 0 (medido, 16.000 begins). O teste em
  `mod.rs:1069` trava a incoerência. Back deve consumir os attachments de `GpuOp`.
- **C2** Quirk `nvidia_pre_535_disable_gpl` (`gpu-vk/device_policy.rs:385-391`; `d9aff8b`) cita
  evidência inexistente: o "535" do `architecture.md` é **número de linha** de uma citação do
  Longshot (`architecture.md:523-535`), não versão de driver (verificado). Apagar ou trazer evidência.
- **C3** Ponto quiescente forjável: `active_frame_boundary` só é limpo por transição de superfície,
  então `FrameBoundary(last_frame_id())` passa no meio do quadro seguinte; `IdleOrPaused` aceita o
  pedido de pausa, não a quiescência observada (`session/runtime.rs:697,744`; verificado + probe).
  `resume_by_user` também preserva a fronteira: prova guardada antes da pausa vale depois da
  retomada (medido em `0530b45`). Definir quando a fronteira termina e testar a recusa.
- **C4** Saúde não monotônica: `health_mut()` (`runtime.rs:436`), `verify_stats_mut()` e
  `VerifyStats::reset` público zeram `svc_breaks`/`mismatches` e devolvem `benchmark_valid=true`
  (verificado + probe).
- **C5** `Runtime::process_policies_mut()` ainda devolve `&mut PolicySet` irrestrito
  (`runtime.rs:264`; verificado) — contradiz §3.
- **C6** Esperas sem nome no caminho do quadro (§5.3): fallback `vkQueueWaitIdle` em
  `wait_in_flight` sem contador (`gpu-vk/headless.rs:95-108`; verificado), `queue_wait_idle` em
  resize (`swapchain.rs:271`) e `try_destroy` (`:158`).
- **C7** Backpressure de present fora do tipo: `close_present` sem `GpuFenceSeq`,
  `free_present_slots: 1` fixo (`gpu-core/pipeline.rs:253-263`; lido) — §8.4.
- **C8** `memory-model`: `unregister_producer_owner` descarta extensões não pousadas sem contador
  (`page_ledger.rs:1469`); `watch_write_span` sem `check_current(&AddressSpace)` (`:1205`, §7.1);
  token único por página vs extensões por geração pode repetir a read-trap para sempre
  (`readback.rs:695`; hipótese de livelock).
- **C9** Replay sem teto total: 9 KB LZ4 → 223 MB residentes (medido); `ReplayLimits` só limita
  pacotes por quadro (`replay/mod.rs:762`). Teto total ou streaming para o Recorder.

## Desempenho (medido em release, 5 rodadas, salvo indicação)

- **P1** Ledger O(páginas × extensões do dono): re-marcar RT de 8 MiB 274 µs; pouso de 2048 páginas
  1,7 ms (9,6 ms com 500 extensões); `plan_unproduced_upload_ranges` 6 µs com 1000 extensões.
  Causas em `page_ledger.rs:2217,1297,2138,1562,1618,1737`.
- **P2** Alocação por draw: `GpuOp` 152 B com 4 `Vec` não lidos (~8–9 alocações/draw, lido);
  staging por draw e readback por present no gpu-vk (22 avisos `small-allocation` em 9 quadros).
- **P3** Menores: quadro síncrono com acquire `u64::MAX`; pipeline sem `VkPipelineCache` no
  quadro; recursos em `BTreeMap`; `PassTracker` com 4 `BTreeSet`; `Present` em `Box`; LZ4 copia
  duas vezes; `publish_telemetry` aloca por quadro sem gate (hipótese); modos tipados comparam
  string a cada chamada (`registry.rs:695-711`).

## Menores e processo

- `-O` logado como `opt=2` (rustc trata como 3; `build-info/lib.rs:228`; medido); escape do
  cabeçalho ignora tab/ESC/U+2028; `set_quiescent` re-promove política rebaixada sem aviso;
  `PassTracker` aceita attachment escrito sem vínculo; `landed_work_seq` nunca podado; faixas
  sobrepostas no ticket aceitas.
- 5 mutantes sobreviventes em `page_would_keep_producer_after_work` (`page_ledger.rs:1598-1610`,
  sem chamador de produção): apagar ou testar.
- Teste do `viberden-cli` quebra sem ICD Vulkan em vez de recusar com erro de ambiente; o ambiente
  da nuvem precisa de `mesa-vulkan-drivers` + `vulkan-validationlayers`.
- `docs/architecture.md` acumulou nomes de símbolo e complexidades de implementação (ex.:
  `validate_ticket_tokens` em `O(R log R + T)`) que envelhecem (`AGENTS.md` §5): podar para regra
  e contrato.
