# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-23 · branch `dev` (pós-Wave 29; Waves 1–29 + Delta-1/2 + A32 + GUI integradas; `cargo xtask check` GREEN em `c2e0627` no Linux com llvmpipe: `2867` testes em 52 suítes; GREEN também no Windows com a RX 9070 XT, código de `fa8ebc23`: `3073` testes em 52 suítes, com tela virtual ParsecVDD)

---

## 1. Marco atual e fila

**Marco atual (Wave 29 integrada, `cargo xtask check` GREEN: `2867` testes em 52 suítes, `61/61` `viberden-shader` `spirv-val` + golden corpus):**
- **Base Switch 1 madura (Waves 1–27 + Delta-1/2 + A32 + GUI, unanimidade AMD + NVIDIA em `f57597f`, `#325`/`#327`/`#329`/`#330`, `0 [B]`):**
  - CPU A64 + A32 (`Interp` + `dynarmic-base` + `verify-base`), `viberden-shader` (`TRANSLATOR_REVISION 42`, `spirv-val` + corpus golden), `VkMaxwell3dSink` + `VkKeplerComputeSink` + `VkFermi2dSink` + `PresentPassExecutor` (filtros `nearest|bilinear|bicubic|lanczos|gaussian|scaleforce|fsr1` e AA `none|fxaa|smaa`), `VkPipelineCache` privado em disco, `TextureDecodeCache` + ASTC 2D LDR puro em Rust, VIC/NVDEC contratos + compositor VIC, `.vrtrace` round-trip validado, SaveData persistente, `NSP`/`XCI`/`--update`/`--mod-dir` e GUI nativa (`viberden-theme` + `viberden-gui` + `viberden.ps1 gui`).
- **Bring-up comercial Switch 1 + diagnósticos e caminhos (`03e2ba5..e835a65`):**
  - DRAM comercial 4–12 GiB via `DramLayout` para `Nsp`/`Xci`/`Exefs` (`6568ce3`).
  - Cabeçalho `[Host]` (OS, CPU, núcleos, RAM, GPU/driver/API/VRAM, caminhos de exe/ROM/update/RomFS) + `[Stop]` gravado e descarregado **antes** do teardown de GPU/memória + `[Crash]`/`[Process]`/`[Panic]` garantidos no `.log` único (`03e2ba5`, `84f750a`, `d7f62a6`, `bb4a045..007e6c3`).
  - Teardown `fastmem` em `HostMemory::drain_and_close` sem custo quadrático (range-scan em `BTreeMap` + desmapeamento por faixa contígua: saída do *Broforce* caiu de `>400 s` para `0,9 s`).
  - HOS desbloqueado no bring-up inicial: 17 comandos `ICommonStateGetter` (incl. `cmd 900` / `0x384`, `9e4ec78`) e 10 serviços de telemetria (`ectx:aw/w/r`, `erpt:c/r`, `prepo:a/a2/u/m/s`, `8731789`).
  - Fonte única de diretórios GUI ↔ CLI em `viberden-session::paths` (`VIBERDEN_USER_DIR` → `<exe>/user` portátil → `%APPDATA%\VibeRden`, migração retrocompatível de `.cfg`, caminhos resolvidos reais no lugar de `(padrão)` e `.set_directory(...)` nos pickers, `e715c2a..e835a65`).
- **Em andamento / fila imediata:**
  - **Bring-up comercial Switch 1 ao vivo:**
    - *Capcom Arcade 2nd Stadium*: passou de `DRAM pool`, `appletOE cmd=0x384` e `ectx:aw` (`101,5 M` passos); aguarda próximo `.log` pós-`e835a65`.
    - *Broforce* (`010060A00B53C000`): sai em `0,9 s` no `quit` com `[Stop]`/`[Health]`/`[Exit]`; executa `~239 M` passos com `submits_ok=1`, `draws_3d=0`, `vi_queued=0`, `0` faults e `0` `svc_break` — causa de não apresentar o 1º quadro em investigação (alinhar posse com `claudao-viberden`).
  - **Wave 28A (Joy-Cons / 8 jogadores / TouchScreen / SixAxis):** `28A1` + `28A2` (`ef9d4cb`, `--controller` na CLI + seletor Controles na GUI) integradas na `dev`.
  - **Wave 29 (Porte Vibeden → VibeRden: SVCs + Serviços HOS + Shaders Maxwell, `#340`/`#346`/`#348`):**
    - 15 SVCs Switch 1 + 8 `InfoType` (`GetThreadContext3` ao vivo, `Map/UnmapPhysicalMemory` por buracos + NPDM `system_resource_size`, `WaitForAddress`/`SignalToAddress` com fila dedicada, `AliasRegionExtraSize = 28`).
    - 13 novos serviços HOS (`ro`, `ptm`, `mm`, `fatal:u`/`p`, `spl`, `ngc`, `mii`, `nfp`/`nfc`, `bcat`, `caps`, `ldn`, `olsc`, `hwopus` com TOC RFC 6716) + 10 serviços expandidos (`fsp-srv`, `acc`, `set`, `time`, `aoc`, `pl`, `nvdrv`, `applet`, `hid`, `audio`/`audin:u`) = 97 serviços e 127 tabelas em `hos_catalog`.
    - `viberden-shader`: 40 opcodes Switch 1 (FP64→FP32, `TMML`, `AL2P`, `PIXLD`, `CSET`/`CSETP`, `SURED`, `VMAD`/`VMNMX`/`VSETP`, `DEPBAR`, `CAL`), `NaN`/`NUM`, sub-32-bit, `compute_local_size` do QMD, `y_negate` de `window_origin`, `INC`/`DEC` CAS e `ColorArray2DMs`.
  - **Switch 2 adiantado (RX 9070 XT, `dynarmic`):**
    - *Ocarina* (`0400486024DEC000`): `40` aberturas seguidas sem trava (antes, cerca de 1 em 4) e mais `10/10` na build final, `13/13` e `5/5` carregamentos do save, mundo igual à referência da NVIDIA e HUD estável. Falta velocidade no mundo.
    - `amberlith-ounce-1.31.0` (`quick`, sem `nvn2`, que exige o NVN em alto nível): `1046` passam, `11` falham, `0` quebram. Falham `ldn` (6) e um caso cada de tamanho de save, foto de perfil e `mii`, mais dois que contam com o contador a 19,2 MHz do Switch 1 (`cntfrq_el0` e a data de um arquivo novo).
    - Opcodes Ampere sem tradução (param com erro claro): `double`, atômicos em memória compartilhada, formas *bindless* de textura e imagem, `ULDCG`, `AL2P` e `UBRA`, entre outros.
    - Lacunas conhecidas, sem travamento nem corrupção observados: contador de pixels não acorda quem espera pelo valor dele (o canal só relê de tempos em tempos); limite de invocações por grupo de malha não conferido (o de grupos é); sobreposição RT/ZETA conferida pela faixa inteira; a primeira escrita numa janela de SSBO guardada só para leitura não junta as vizinhas (custa pousos).
  - **Pendências abertas para próximo lote:** `#348 [D1]` (`LDC.IS` declara 18 UBOs e `fetch_stage_cbufs` ainda rejeita slot vazio com `maxwell3d_missing_cbuf`), `#348 [D2]` (preencher `demote_to_helper_invocation`, `dual_source_blend`, `vertex_input_types`, `uint`/`sint`/`sampled_buffer_tex_mask` em `viberden-gpu-vk`), `#330 [D1]`, `#325 [D1]`/`[D2]`, `#323 [D2]/[D3]/[D4]/[D6]/[D7]`, `#304 [D1]/[D2]` e `D-A32W1-1`.

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Bring-up comercial Switch 1 (`amberlith` + catálogo Switch 1)** | **Ativo pós-Wave 29** (97 serviços HOS, 53 SVCs, 40 novos opcodes Maxwell) | Validar `amberlith-1.31.0.nro`, destravar jogos Switch 1 e fechar `#348 [D1]` (`LDC.IS` slots vazios) + `#348 [D2]` (`gpu-vk` shader config) |
| **2** | **Porta física AMD + NVIDIA e promoção `dev` → `main`** | **PASS nos dois fabricantes (`f57597f`, `380/380` NVIDIA RTX 5060 Ti `610.88` + `382/382` AMD RX 9070 XT `26.11.2`)** | Fechar lote de deixas (`#330 [D1]` etc.) e manter porta AMD + NVIDIA verde antes de promover `dev` → `main` |
| **3** | **Fase 2 — Switch 2 (NX2)** | **Após critério de saída da Fase 1** | Famílias não-gráficas de `amberlith-ounce` (NPDM `0x300`, 12 GB, serviços NX2) → Pokopia → Ocarina → FE → Bananza; re-medição de otimizações adiadas (P1–P3, consolidação de pousos, residência/caches) apenas sobre traces representativos (§13.1). *Refs `Vibeden` (8 GB VRAM / `dynarmic-fast`): `8f45ec86`, `77d67f89`, `eab623bb`, `5531e8c5`.* |

**Decisões em aberto:**

| # | Ponto | Estado | Decisão pendente |
| --- | --- | --- | --- |
| **D4** | Onde rodam os traces reais (§9, §13) | **Aberta (não bloqueia Fase 1)** | Fechar antes do primeiro trace comercial (fim da Fase 1 / Pokopia): armazenamento privado acessível às sessões na nuvem vs runner na máquina Windows do usuário, mais teto para itens aguardando validação no alvo. |
| **D5** | Lastro de buffer do guest na GPU (§8.5) | **Aberta (não bloqueia Fase 1)** | Manter a cópia no consumo como referência. Medir custo por draw no primeiro trace pesado. Só testar espelho ou importação se houver ganho plausível e prova de estabilidade até a última leitura (§8.5 e §9). |
| **D6** | Ritmo de iteração no bring-up de jogos | **Aberta** | Alinhar com o usuário: continuar direto na `dev` (otimizado com worktree quente + `cargo-mutants` filtrado) ou iterar bring-up rápido numa branch `exp/bringup` (`AGENTS.md` §4) promovendo em lotes revisados para a `dev`. |

---

## 2. Escopo e marcos da Fase 1 (Switch 1 completo → porta para Switch 2)

O **Switch 1 (64-bit e A32)** é **plataforma de primeira classe** do VibeRden (não apenas andaime):
a Fase 1 entrega os blocos coerentes completos de Maxwell/GPU, serviços HOS, A32 e `.vrtrace` para
rodar um catálogo amplo de jogos Switch 1 antes de iniciar a Fase 2 (Switch 2 / NX2) sobre essa
mesma base compartilhada.

- [x] `GGLinnk/nxdiag` (`nxdiag export`) gerando `report.json` limpo (33.951 B, 7/7 categorias em
      `dynarmic`: `Storage` 14/14 good, `GPU` 9/10 good, `System Info` 19 good; `verify-base` sem
      divergência).
- [ ] `scarletnx/amberlith` (NRO Switch 1 / `deko3d`) passando (`cpu`, `kernel`, `display`,
      `service`, `graphics`, `blit2d`) com conferência diferencial `InterpA64` vs `dynarmic-base`
      (`verify-base`). *(AMD RX 9070 XT já passou `1.052/1.052`, `lod 14/14` em `graphics`; revalidar suíte completa após Waves 25–27.)*
- [ ] Blocos coerentes completos de Maxwell/GPU/HOS + suporte **A32** rodando catálogo amplo de
      jogos Switch 1 com imagem certa em modo `exact` (Windows + Vulkan).
- [x] Captura e replay determinístico (`.vrtrace`) funcionando com round-trip validado
      (`replay --record --record-from N` com hashes `XXH3-128` idênticos e 0 erros de Validation Layers na RX 9070 XT; captura ao vivo com `trace_capture_drops`).

Fechando os itens acima → **Fase 2 (Switch 2 / NX2)** sobre a base madura compartilhada: famílias
não-gráficas de `amberlith-ounce` (NPDM `0x300` + 12 GB + serviços NX2) → Pokopia → Ocarina → FE →
Bananza.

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
| **Ocarina** (`0400486024DEC000`) | Embaixo da sacada, pelo save | Mundo: imagem certa, `0,3–2,3 FPS`. Cutscene inicial: `44,0–44,7 FPS`, contra `~48–51` do Vibeden ([medidas](tasks/vibeden-parity.md)) | ~16,7 ms (60 FPS), `>40 ms/min` ~0 |
| **FE** (`04007EF01F8AE000`) | Praça | `26,5–27,5 FPS` (era `33,7–34,4` em `bd5eb8bd`, antes das correções de imagem; [causa](tasks/vibeden-parity.md)), contra `60,2` do Vibeden, os dois com o mod de 60 FPS e sem LTO | `1% low` ≥ 25 FPS, imagem certa; `72 FPS` (20% acima do Vibeden) |
| **Bananza** (`040074A01BF12000`) | Caverna | A fixar após abrir em `exact` | `1% low` ≥ 25 FPS, imagem certa |

---

## 4. Becos sem saída (máx. 20 linhas — podar antes de acrescentar)

| Ideia tentada | Por que não serviu |
| --- | --- |
| `sokdak/NX-MemTest` como suíte da Fase 1 | Só repete ~6 instruções triviais (NEON load/store + XOR/shift/mul 64-bit), pula `svcGetInfo`, sem GPU/DMA e sem CLI; `nxdiag` + `amberlith` + `viberden-cpu-oracle` cobrem muito mais |
| Botões extras na UI (`"Copiar Log"`) ou `.console.log` separado para contornar log incompleto | Mascara sintoma e polui a UI; a causa raiz foi corrigida no único `.log` (`[Host]` + `[Stop]` pré-teardown + `[Crash]` + `[Process]` + `[Panic]`) |
| Criar worktree fria do zero por micro-lote + `cargo-mutants` sem filtro em `viberden-cli` | Paga ~12 min de recompilação C++20 do `dynarmic` + ~10 min rodando todos os 194 testes por mutante; reaproveitar worktree quente e filtrar testes (`--no-default-features` quando `dynarmic` não muda) |
| Tirar a espera do `Front` no acquire de semáforo (conferir no `Back`) | Teto medido na Praça: `32,96` contra `32,03 FPS` (1 par), dentro do ruído; o custo está na CPU do `Back`, não na espera |
| Expandir macros de compute no `Front` para anotar releases de QMD | `32,03` contra `31,89 FPS`: os QMDs reais trazem dependente e release `ADD`, que a anotação não cobria, e o teto da linha acima não paga o contrato extra |
| Uma `Condvar` por núcleo do guest e thread de prazos com precisão de µs | As esperas do núcleo 0 caem de 58 mil para 18 mil, mas o FPS não sobe (levemente menor nos pares); os prazos atrasados em `~1 ms` também não limitam a Praça |
| Cache L1 de cbuf de `256` para `2048` posições | Os erros por conflito são baratos: `Back` em `23,6` contra `23,1 ms/f` |
| LTO para fechar a distância | Excluído por decisão do usuário: o Vibeden de referência também é sem LTO |
