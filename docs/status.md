# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-14 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Waves 1–18 integradas)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); Rodada 2 Waves 1–17 + Deltas aprovadas por unanimidade (`0 [B]`, Wave 17 Delta-1 fechada em `#181`/`#182`); Wave 18 + Delta-1 (`6337073`..`6f9d664`, 13 commits de código, `1684` testes em `37` suítes, `cargo xtask check` 7/7 GREEN + Android clippy + `--no-default-features` clippy + `spirv-val` + 13 golden fixtures em `TRANSLATOR_REVISION = 8`, revisão interna `APROVADO 0 [B], 0 [D]`) integrada na `dev` aguardando fechamento externo (`#183`):**
- **Wave 18A — Maxwell 3D `fixed` (`6aad68a`, `85d599b`, `ceec4fb`, `beb87f6`, `6826e1a`, `6ea337d`, `d34de7e`):** `POINT_SIZE`, `PointSize`/`PointCoord` com propagação de `POINT_SPRITE.origin` (`Top` vs `Bottom`), `largePoints` cobrindo fixo `!= 1.0` e VS programável `AST 0x6C` (fechando `#184 [B1]`), `RASTERIZE_ENABLE` discard e `DEPTH_BOUNDS` — no `amberlith` na RTX 5060 Ti: `fixed` **`16 pass / 10 fail`** (`PointSize` 1/3/4/8 e `Origin::Bottom` `(16, 239)`/`(239, 16)` confirmados; `clear 7/7`, `format 64/64`, `raster 10/10`, `intmath 48/48`, `blend 13/13`, `depth 31/31`).
- **Wave 18B + Delta-1 — Serviços comerciais HOS (`97b267f`, `e7fc6f3`, `29455a1`, `097a4f2`, `a4b7126`, `abacb65`, `6f9d664`):** `bsd:u`/`bsd:s` offline determinístico (§3.2, `Poll` com escrita de `pollfd`/`POLLNVAL`, `OfflineSockOpts` com `SetSockOpt`/`GetSockOpt` persistidos fechando `#184 [B2]`/`[B3]`) + `hid` vibração `200..=206` com validação e estado persistido (fechando `#184 [B4]`) — **`Into the Breach`** atravessou a inicialização HOS (**65.405.519 passos, 302 IPCs, `break_events=0`**) até o primeiro GPFIFO submit comercial real de Maxwell.
Próximo marco: **Wave 19 (em paralelo em 5 worktrees isoladas — porte de 3D em blocos/famílias, entrada Xbox-como-Pro-Controller + teclado e tradução direta de serviços HOS isolados):**
- **Wave 19A (`front-e-gpu`):** bloco completo de estado fixed-function + output-merger Maxwell 3D (alpha-test, viewport swizzle/`DepthMode`, polygon mode/offset, primitive restart, logic-op, `omap_depth`/`omap_sample_mask`).
- **Wave 19B (`front-c-host-mem`):** bloco completo de Upload/I2M (`UploadState`/`KeplerMemory` `0xA140`), DMA (`0xB0B5`), Query/Report e MME/GPFIFO (avançando `Into the Breach` e sondando `.nsp`s leves).
- **Wave 19C (`front-d2-services`):** núcleo HID Pro Controller (`Fullkey` + teclado SHM `0x3800` + comandos `hid` de estado) + polling nativo XInput (controle Xbox simulando Pro Controller) no CLI + `VRFR`/`VRIN`/`VRKB` + porte direto de `nifm:u`/`nifm:s` e `friend:u`.
- **Wave 19D (`front-a-interp`):** tradução direta para Rust (Camada 1) dos serviços isolados de áudio (`audout:u`, `audren:u`, `audctl`).
- **GUI (`front-gui`):** rebase sobre a Wave 18 + suporte de primeira classe a controle Xbox (XInput simulando Pro Controller) e teclado remapeável com aba `Controles` nos Ajustes.

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro` → 1B `amberlith.nro` → 1C jogo comercial)** | **Wave 18 (`6337073`..`6ea337d`, `1679` testes, `268/0` mutantes, revisão interna `0 [B]`) aguardando fechamento externo** | Integrar Wave 19A–19D após aprovação externa da Wave 18 |
| **2** | **Validação física AMD (Windows)** | **Aberto (paralelo, não bloqueia Fase 1 em `exact`). Lacuna conhecida (`#158 D-Δ14-1`): Z24 (`0x14`/`0x16`) usa `VK_FORMAT_D24_UNORM_S8_UINT` nativo e falha fechado (`maxwell3d_zeta_d24_unsupported_on_device`) em GPUs sem `D24_UNORM_S8_UINT` (hipótese AMD RDNA)** | Rodar `tools/windows/viberden.ps1 gate -Gpu amd` quando houver GPU AMD disponível; antes do gate AMD / promoção Fase 2, fechar Z24 sem D24 nativo (D32 + quantização `FragDepth` 24-bit no shader, persistência f32 no host sem volta quantizada, ou política relaxada explícita com contador) |
| **3** | **Fase 2 — Switch 2 (NX2)** | **Após critério de saída da Fase 1** | Famílias não-gráficas de `amberlith-ounce` (NPDM `0x300`, 12 GB, serviços NX2) → Pokopia → Ocarina → FE → Bananza; re-medição de otimizações adiadas (P1–P3, consolidação de pousos, residência/caches) apenas sobre traces representativos (§13.1). *Refs `Vibeden` (8 GB VRAM / `dynarmic-fast`): `8f45ec86` (`GC_V2` ASTC/ImagePool), `77d67f89` (present lazy), `eab623bb` (`EDEN_SIMULATE_VRAM_MIB` + VMA 64 MiB), `5531e8c5` (Fritchii v6.5 JIT).* |

**Decisões em aberto:**

| # | Ponto | Estado | Decisão pendente |
| --- | --- | --- | --- |
| **D4** | Onde rodam os traces reais (§9, §13) | **Aberta (não bloqueia Fase 1)** | Fechar antes do primeiro trace comercial (fim da Fase 1 / Pokopia): armazenamento privado acessível às sessões na nuvem vs runner na máquina Windows do usuário, mais teto para itens aguardando validação no alvo. |
| **D5** | Lastro de buffer do guest na GPU (§8.5) | **Aberta (não bloqueia Fase 1)** | Manter a cópia no consumo como referência. Medir custo por draw no primeiro trace pesado. Só testar espelho ou importação se houver ganho plausível e prova de estabilidade até a última leitura (§8.5 e §9). |

---

## 2. Critério de saída do andaime Switch 1 (porta para Switch 2)

O Switch 1 existe **exclusivamente como andaime de bring-up** (oráculo de hardware aberto). Fora
de escopo nesta fase: A32, desempenho em Switch 1 e compatibilidade ampla de Switch 1.

- [x] `GGLinnk/nxdiag` (`nxdiag export`) gerando `report.json` limpo (33.951 B, 7/7 categorias em
      `dynarmic`: `Storage` 14/14 good, `GPU` 9/10 good, `System Info` 19 good; `verify-base`
      17.233 instruções sem divergência até `InterpA64::UnsupportedInstruction(0x6ebea7de)`).
- [ ] `scarletnx/amberlith` (NRO Switch 1 / `deko3d`) passando (`cpu`, `kernel`, `display`,
      `service`, `graphics`, `blit2d`) com conferência diferencial `InterpA64` vs `dynarmic-base`
      (`verify-base`). *Refs de consulta em `Vibeden` (Degrau 1B / `dynarmic-base`): `e6822ae5` (MaxwellDMA linhas pitched invertidas e slices de volume), `bb3f4cc8` (TCS/PRET/tess/ClipDistance), `e7749e51` (NEON `SQRSHL/UQRSHL/SQDMLAL/SQDMLSL/SQDMULL/SQRSHRN`), `4853bb58` (`SDIV32/0`, SM4 ptr, `SQSHLU`, `FRINT`/`FRSQRTE` IXC, `MRS CNTVCT/DAIF`), `02886061` (`VK_FORMAT_R64_UINT`/`R64_SINT`).*
- [ ] 1 jogo 64-bit simples de Switch 1 abrindo com imagem certa no modo `exact` (Windows + Vulkan).
- [ ] Captura e replay determinístico (`.vrtrace`) funcionando com round-trip validado
      (`replay --record --record-from N` com hashes idênticos).

Fechando os itens acima → **Switch 2 (NX2) vira alvo de primeira classe**: famílias não-gráficas de
`amberlith-ounce` (NPDM `0x300` + 12 GB + serviços NX2) → Pokopia → Ocarina → FE → Bananza.

---

## 3. Âncoras de desempenho (Fase 2 — Switch 2)

Orçamento (definido em `PRINCIPLES.md`): por cena de referência (cauda + `1% low` + quadro), com
âncora fixa e orçamento por item e acumulado.

Incluir uma placa física de **8 GB** na validação de [residência](architecture.md#742-residência-e-descarte)
da Fase 2. Medir carga, cena e retorno com a mesma qualidade pelo [critério de aceite](architecture.md#131-aceite-de-caches-e-custo-do-quadro).
A escolha de alocador, pool e estratégia de coleta fica aberta até os traces reais.

| Jogo | Cena de referência | Âncora | Meta inicial |
| --- | --- | --- | --- |
| **Pokopia** (`0400A3A01EE4C000`) | Cena leve (primeiro alvo NX2) | A fixar após abrir em `exact` | 60 FPS estáveis, imagem certa |
| **Ocarina** (`0400486024DEC000`) | Embaixo da sacada | A fixar após abrir em `exact` | ~16,7 ms (60 FPS), `>40 ms/min` ~0 |
| **FE** (`04007EF01F8AE000`) | Praça | A fixar após abrir em `exact` | `1% low` ≥ 25 FPS, imagem certa |
| **Bananza** (`040074A01BF12000`) | Caverna | A fixar após abrir em `exact` | `1% low` ≥ 25 FPS, imagem certa |

---

## 4. Becos sem saída (máx. 20 linhas — podar antes de acrescentar)

| Ideia tentada | Por que não serviu |
| --- | --- |
| `sokdak/NX-MemTest` como suíte da Fase 1 | Só repete ~6 instruções triviais (NEON load/store + XOR/shift/mul 64-bit), pula `svcGetInfo`, sem GPU/DMA e sem CLI; `nxdiag` + `amberlith` + `viberden-cpu-oracle` cobrem muito mais |
