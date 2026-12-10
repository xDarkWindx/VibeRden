# Correções da revisão dos Lotes 0.1–0.5 (passagem entre sessões)

Arquivo descartável (`AGENTS.md` §2): sobrescrever no lugar e `git rm` quando o último item fechar.

**Origem:** revisão commit a commit de `4519872..f10dc1d` (27 commits) em 2026-12-10, com quatro
revisores independentes por crate. Os testes descartáveis deles ficaram fora do repositório e não
sobrevivem à sessão: cada cenário abaixo está descrito para virar teste de regressão.

**Grau:** `verificado` = li a linha citada no `dev` em `f10dc1d`; `medido` = reproduzido por teste
ou mutação do revisor; `relato` = só leitura do revisor, a conferir antes de corrigir.

**Estado de partida:** `cargo xtask check` verde (122 testes, 13 suítes). Mutação: `session` +
`control` 0 sobreviventes; `types` + `policy` 1 sobrevivente (item 8).

**Ordem:** o item 1 é contrato e já tem o desenho corrigido em `docs/architecture.md` §7.1–§7.3
nesta mesma entrega; o código segue o desenho. Os demais são locais, um efeito por commit, cada um
com teste que falha sem a correção.

---

## [B] 1. `viberden-memory-model`: produtor da GPU por dono e faixa (contrato, §7.2/§7.3)

Desenho: §7.2 (`ProducerExtent`, `landed_work_seq`, `watch`/`unwatch`/`rearm`, regras 3–4) e §7.3
(regras 1–4 do pouso seguro). Quatro sintomas, uma raiz (página guarda contagem, não dono+faixa):

| Sintoma | Onde | Grau | Cenário que vira teste |
| --- | --- | --- | --- |
| Desarmar zera a contagem do domínio | `page_ledger.rs:1094` (`59a8fcf`) | verificado + medido | A e B escrevem metades da mesma página no mesmo domínio; B pousa e desarma → página sai de `Producer`, metade de A lê velho; `unregister_producer_owner(A)` dá `RefCountUnderflow` |
| Pouso "superado" descarta os bytes da página inteira | `readback.rs:284` (`81d78cc`) | verificado + medido | Buffer A `[0,0x100)` seq 5, buffer B `[0x800,0x900)` seq 7, mesma página; A pousa primeiro → `landed=0`, `skipped_superseded=256`; B pousa e libera a página; bytes de A nunca chegam |
| Regra 1 só vale com `active_count > 0` | `readback.rs:284`; teste que fixa o defeito em `readback.rs:1103` (`4a676da`) | verificado + medido | Mesma página marcada seq 5 (R1) e seq 7 (R2); R2 pousa primeiro e desarma; R1 pousa 4096 B por cima dos de seq 7 |
| Rearmar só existe como "novo dono" | `page_ledger.rs:910-947`, incremento `:933`; único caminho `Quiet`→`Armed` em `:938` | verificado + medido | 3 reenvios com `arm_write_watch` + 1 `unarm` → `watch_buffers=3`, página `Armed`/`ReadOnly` para sempre |

Junto (mesmo lote, mesma raiz de "pouso"):
- [M] Token de página fora das faixas do ticket é ignorado em silêncio (`readback.rs:422`,
  `continue`) — verificado + medido. Vira erro tipado (§7.3 regra 3).
- [M] Guarda de época em `DeviceDirty`/`ReadbackInFlight`/`HostStaged` pede reenvio do recurso
  inteiro quando a época do guest sobe por pouso, por cima de bytes ainda não pousados
  (`decision.rs:430`, `6e7cbb7`) — relato. §7.3 regra 4.
- [N] Página `Producer` sem fence devolve espera em `GpuFenceSeq::ZERO` (`decision.rs:145`, `:302`)
  — relato. Inconsistência deve ser erro, não espera nula.

## [M] 2. `MappingEpoch` por espaço de endereço (§7.1)

`ValidatedSpan::check_current` recebe época solta (`address_space.rs:771-781`, `44ecda9`); todo
`AddressSpace` nasce em `MappingEpoch::ZERO` (`:279`, `:299`). Span de A na época 1 passa contra
`b.epoch()==1` depois que A remapeou; espaço recriado no mesmo índice ressuscita span velho
(medido). Plano `mapping_epoch` do ledger mistura épocas de espaços diferentes
(`page_ledger.rs:1219-1231`) — medido. Desenho: contador único da sessão + revalidação contra o
próprio `AddressSpace`.

## [B] 3. `viberden-session`: `verify_mismatches` em dois contadores

`GuestHealth::verify_mismatches` (`health.rs:28`) e `VerifyStats::mismatches`
(`runtime.rs:405`, `verify_stats_mut`) nunca se sincronizam; log de encerramento (`runtime.rs:603`),
`is_healthy()` e `benchmark_valid` leem a cópia que não sobe — verificado + medido. Um dono só,
o outro derivado.

## [M] 4. `viberden-session`: donos e monotonicidade

- Contadores de saúde são campos `pub` (`health.rs:18-29`) e `health_mut()` os entrega
  (`runtime.rs:376`): dá para baixar `svc_breaks` — verificado. Campos privados + `record_*`.
- `Runtime` deriva `Clone` (`runtime.rs:195`): dois donos de processo emitem `session-1` —
  verificado + medido. Tirar `Clone`.
- `Session` em `Running` largada sem `Drop` que acuse (não há `impl Drop`) — verificado. Violação
  contada e logada (§3: drop só a partir de `Stopped`).
- "Superfície ligada" em dois donos: `SurfaceController.active` (`viberden-control/src/surface.rs:161-165`)
  e `Session.surface_attached` (`runtime.rs:303`) — relato.
- [N] Retry por CAS de `1e196bc` (Idle→Running contra shutdown) sem teste; revertido, a suíte
  continua verde — relato.
- [N] `SessionDiscard::DetachedPresents` documentado só para `discard` mas contado também em
  `pause` (`lifecycle.rs:167`, `runtime.rs:510`) — relato.

## [M] 5. `viberden-control`: limites e gate do `read_mem`

Todos relato do revisor (medidos por ele num programa de teste; não reconferidos aqui).
- Gate de `read_mem` é `bool` do chamador conferido só ao enfileirar (`protocol.rs:435-439`,
  `549-557`), sem `SessionId`: `[LoadTitle(B), ReadMem]` lê a sessão B com a permissão da A.
  Pedido carrega `SessionId` e é reconferido na thread dona ao aplicar.
- Fila limita contagem, não tamanho (`protocol.rs:214-242`, `435-455`): `RejectShaders` com 10 M
  hashes e nome de 50 MB aceitos pela ponte in-process. Limite de bytes por pedido no `enqueue`.
- `TraceStart.output_label` aceita caminho cru (`../../../../etc/x`); `HostFs` só lê `TitleSource`
  e `SessionConfig` não recebe `HostFs` nem raízes de armazenamento (`source.rs:78-91`,
  `runtime.rs:178-192`). §15: todo I/O de host pelo `HostFs` entregue na criação.
- [N] `TitleProfile::parse` recusa BOM UTF-8 (`profile.rs:75-77`); `unregister_client` satura em
  chamada desbalanceada (`protocol.rs:418`).

## [M] 6. `viberden-policy`: projeção de modos e origem

- Modo comparado por string: `viberden-session/src/runtime.rs:489` faz
  `mode_name(PolicyId::DetachedSurface) == "pause"` — verificado. Renomear o modo desliga a pausa
  sem erro. Tokens de modo como constantes/enum derivados da declaração (§10.1).
- `set_quiescent` aceita qualquer origem (`registry.rs:571-605`): `frame_gen=dlss_g(default)` no
  log — relato + medido. Só `EnvOrCli`/`TitleProfile` ou origem de runtime própria.
- Validação de fronteira (`spec.rs:608-675`) deixa requisito de política `Session` sobre alvo
  `Quiescent` (ou `Process` sobre `Session`) rebaixar fora da fronteira — relato; nenhuma entrada
  atual dispara. Recusar `owner.boundary < target.boundary`.
- [N] "keeping first value" quando o primeiro valor era inválido (`registry.rs:805`, `:881`).

## [N] 7. `viberden-types`: lookup que não conta

`SlotMap::get(&self)` devolve `StaleHandle` sem contar (`handle.rs:366`) — relato + medido. §4.3
agora exige contagem em todo lookup (contador interior).

## [M] 8. Mutante sobrevivente e aritmética sem lint

- `experiments.rs:86` (`/` → `%` em `CalendarDate::today_utc`) sobrevive — verificado (linha) +
  medido (mutação do revisor). O teste só confere `2024 <= hoje <= 2100`. Extrair
  `from_unix_secs(u64)` puro e testar com segundos fixos. O painel dizia 0 sobreviventes.
- Workspace sem `clippy::arithmetic_side_effects` e release sem `overflow-checks`
  (`Cargo.toml`) — verificado. Regra nova em `docs/architecture.md` §2.

## Processo (sem código)

- Commits de correção com 3–5 efeitos (`b622be4`, `1e196bc`, `56936c5`, `6e7cbb7`, `4054563`)
  contra "1 efeito por commit"; commits de 2.400–2.550 linhas (`2235cb9`, `59a8fcf`, `81d78cc`)
  — o Lote 0.5 passou na revisão independente com o item 1 aberto. Nos próximos lotes de
  contrato, teto de `docs/roles/orchestrator.md` §3 (1 mudança de contrato ou ~400 linhas).
