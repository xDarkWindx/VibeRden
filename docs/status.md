# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-29 · `dev`: `cargo xtask check` GREEN no Windows com a RX 9070 XT em `654da080`: `3947` testes em
`65` suítes. Ainda não rodaram neste lote: a porta NVIDIA e a biblioteca de Switch 1 inteira.
A campanha de desempenho do Switch 2 e os experimentos dela estão todos na `dev`; o que cada um ainda deve está em
[tasks/switch2-60fps.md](tasks/switch2-60fps.md).

---

## 1. Marco atual e fila

**Marco atual:** Fire Emblem e Ocarina (Switch 2) rodam com imagem certa e estão na fila de desempenho.

- **Base Switch 1 madura (Waves 1–29):** CPU A64 + A32 (`Interp`, `dynarmic-base`, `dynarmic-fast`, oráculos nas duas
  bibliotecas), `viberden-shader` (`TRANSLATOR_REVISION 51`), 3D + compute + 2D + apresentação em Vulkan, VIC/NVDEC com
  vídeo, HOS com 97 serviços, `.vrtrace`, saves, atualizações, DLC, mods, cheats, perfis por jogo e GUI.
- **Biblioteca comercial Switch 1 (RX 9070 XT):** rodada em partes em 23 e 24/12, antes deste lote. A rodada inteira no código
  atual está pendente.
- **`amberlith` 1.31.0** (`quick`, `dynarmic`, políticas padrão, medido antes das últimas correções de coerência): CPU e kernel `928` passam, `0` falham; gráficos `1600` passam, `88`
  falham (`1569`/`118` antes do lote), e a suíte termina em `svcBreak` na cópia temporizada; arquivos, áudio, vídeo, rede e
  *framework* `923` passam, `48` falham, as mesmas de antes. A suíte `queue`, que tinha regredido, passa `5/5`.
- **Imagens que usam a mesma memória** (architecture §7.4.3 e §7.4.4) eram a causa dos jogos abaixo de 10 FPS. A troca dentro
  da placa vive na política `image_alias=gpu`.
- **O padrão do jogador é o conjunto rápido** (`FAST_PRESET`, architecture §10.1), por decisão do usuário em 2026-12-28. Medido
  só na RX 9070 XT. Devem: a rodada na NVIDIA e a biblioteca inteira com as fotos olhadas.
- **Caches conferidos contra escritas no meio da conferência** (architecture §7.2): `racing_bus.rs` publica cada escrita um
  passo por vez dentro das chamadas de constantes, vértices, janelas, heap, descritores, texturas e programas.
- **Travas e threads:** `cargo xtask stress` (tools.md §1.2) passa no check (26 casos em release). Antes deste lote passou também com 40% do processador ocupado, nos três motores e como
  Switch 2.

- **Save states** (architecture §9.2; tools.md §7): salvam e voltam iguais em FE, Ocarina e 14 jogos de Switch 1. RX 9070 XT,
  `first_frame_latency_ms` (sem contar a abertura do arquivo do jogo), `N=2`: FE `4,6–5,2 s` (era `9,2`), Ocarina `5,6–5,9 s` (era `9,1`), Switch 1 `1,3–1,8 s`
  (`N=1`, quatro jogos). O jogo fica parado `1,4 s` (FE), `1,9 s` (Ocarina) e `0,4–0,5 s` (Switch 1) para salvar. Falta: 32 bits,
  carga no mesmo processo e a rodada na NVIDIA. No Android (`nce`, OnePlus 7, `N=1`) 7 jogos voltam iguais: carga `0,2–1,1 s`, e
  guardar leva `2,8–9,4 s` até o fim do arquivo (`71 MB` a `1 GB`); o app ainda não tem botão para isso.

**Falta para jogos específicos:**

- *Eiyuden Chronicle* pede a atualização do jogo. *New Super Mario Bros. U* cai sem o firmware (ponteiro nulo em
  `pc=0x1218578`). *Capcom Arcade 2nd Stadium* tem duas texturas *bindless* cujo índice o tradutor não rastreia.
- *Switch Sports*: o vídeo é copiado por cima de uma profundidade desenhada (~26 esperas de 14 ms por segundo). Caminhos:
  escrever só os bytes da cópia em `MaxwellBackExecutor::write_dma_operand`, ou um gancho no `Maxwell3dDrawSink` com
  `image_alias=gpu`.
- *Enter the Gungeon*: sprites espalhados ou repetidos, causa não investigada. *Into the Breach*: tela preta por alvo de cor
  vazio no meio da lista; `06cab5d1` passou a aceitar esses alvos, e o jogo não foi visto de novo depois disso.
- Vídeo em HEVC e MPEG-4 Parte 2 (NVDEC do Switch 1): falta recompilar o FFmpeg fixado com os dois.
- *Fire Emblem*: disco vermelho no painel "Commoner", nunca conferido com a referência. O QMD v3.0 devolve `0` para a parte
  alta da memória local (`decode_qmd_v3_0_fields`), sem contador: conferir com o cabeçalho da NVIDIA.
- *Little Nightmares*: a janela de 64 KiB da constante 1 cai em cima do mapa de sombras; só some com conversão na placa.

**Teste devido:** `resolve_global_ssbo_addr` (`frontend/ampere/lower_mem.rs`), que acha a base de um buffer global no Switch 2, tem
`28` mutantes vivos de `38` (medido em `6b5248a4`): faltam casos em que a base vem de registrador comum, de `UR` e de `RZ`.

**Esperas que ainda sobram:** draws indiretos lidos na CPU (*Rune Factory Guardians*, 27 por segundo; *Switch Sports*, 60 por
segundo); imagem recusada pelo casador de *storage* quando outra superfície suja a cobre; primeira escrita de uma imagem por
compute espera o worker; textura do banco com só parte dos níveis desenhados mostra zero no resto; trava do kernel segurada
por até `2,8 ms` em `nvhost-nvdec`/`nvhost-vic`.

**Fila de desempenho do Switch 2** (mundo salvo do Ocarina, 5800X3D + RX 9070 XT, padrão do jogador, com os mesmos mods do Vibeden,
isto é, `Max Resolution` ligado: `~27 FPS`, quadro de `~37 ms`). O quadro é a thread `Dados` (`~28 ms`, `1 ms` dela vale `~0,8 ms` de
quadro) somada à parte do próprio jogo, que só começa o quadro seguinte depois do anterior. Cortar as esperas uma a uma não chega a
60 FPS: sem nenhuma, `Dados` ainda teria `~23 ms`. Números, amostragem e método em [tasks/switch2-60fps.md](tasks/switch2-60fps.md).

0. **Preparar draws fora da thread `Dados`**, como já se faz com as constantes (`constants_ahead`, `+1,3 FPS`). Falta o desenho para
   buffers em que a placa escreve, que não se conferem pela RAM.
1. Reuso da memória dos alvos de desenho: das `~53` passagens de imagem por quadro, dois terços já não copiam nada
   (`in_place_trims`). Falta o terço que ainda converte, e medir de novo a placa, que gastava `16,6 ms` por quadro contra `~7,8` do
   Vibeden antes disso.
2. `Dados`, em % da amostragem: draws `30`, compute `20` (janelas de buffer `11`, registro do que ele escreve `7`), relatórios `9`,
   constantes inline `5`, parado `17`. Proteção de página e trava de coerência aparecem nos três primeiros.
3. Memória de vídeo: `10,6` → `8,4 GB` sem imagens de enchimento nos passes sem cor ou sem profundidade. Sobram `1,2 GB` de imagens à
   espera de reuso.
4. Depois do carregamento: `~11 s` até 20 FPS. Os núcleos do guest esperam a trava do kernel `17–24%` do tempo, segurada enquanto um
   envio espera a fila ou a placa.
5. `list_indirect` (listas de comandos escritas pela placa, architecture §5): os caules brancos eram um contador que o guest
   zerava e a placa não via, corrigido em `806626d7` (architecture §7.2). Sozinha é neutra; com `gpu_pointer_read=known` (o
   endereço de buffer lido por último vale enquanto a placa deve a tabela) rende `+1,3 FPS`. Falta uma rodada longa olhando
   as folhas que sumiam e voltavam.

**Próximas ideias para o Switch 1 (hipóteses):** submissões de Host1x fora da trava do kernel;
conversor de vídeo dividido entre threads (`4,6 ms` por quadro Full HD).

**Switch 2 adiantado (RX 9070 XT):**

- *Ocarina* (`0400486024DEC000`): `40` aberturas seguidas sem trava, save carrega, mundo igual à referência e HUD estável.
- `amberlith-ounce-1.31.0` (`quick`, sem `nvn2`, que exige o NVN em alto nível): gráficos `860` passam,
  `0` falham; CPU e kernel `927` passam, `1` falha (`cntfrq_el0`); tela e serviços `987` passam, `1` falha (data de arquivo).
- Opcodes Ampere sem tradução (param com erro claro): `double`, atômicos em memória compartilhada, formas *bindless* de textura
  e imagem, `ULDCG`, `AL2P` e `UBRA`, entre outros. O predicado de `BAR` é ignorado (`ampere/lower_mem.rs`).
- Lacunas conhecidas, sem travamento nem corrupção observados: contador de pixels não acorda quem espera pelo valor dele (o canal
  só relê de tempos em tempos); limite de invocações por grupo de malha não conferido (o de grupos é); sobreposição RT/ZETA
  conferida pela faixa inteira; o primeiro erro do Vulkan sai no log sem o detalhe (`maxwell_3d_sink/handles.rs`).

**Pendências abertas para o próximo lote:** `#348 [D1]` (`LDC.IS` declara 18 UBOs e `fetch_stage_cbufs` ainda rejeita slot vazio
com `maxwell3d_missing_cbuf`), `#348 [D2]` (preencher `demote_to_helper_invocation`, `dual_source_blend`, `vertex_input_types`,
`uint`/`sint`/`sampled_buffer_tex_mask` em `viberden-gpu-vk`), `#330 [D1]`, `#325 [D1]`/`[D2]`,
`#323 [D2]/[D3]/[D4]/[D6]/[D7]`, `#304 [D1]/[D2]` e `D-A32W1-1`.

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Ocarina e FE a 60 FPS** | **Ativo** (seção 3) | Fila de desempenho acima, um corte por vez, medido em turnos |
| **2** | **Porta física AMD + NVIDIA e promoção `dev` → `main`** | **PASS nos dois fabricantes (`f57597f`, `380/380` NVIDIA RTX 5060 Ti `610.88` + `382/382` AMD RX 9070 XT `26.11.2`)** | Fechar lote de deixas (`#330 [D1]` etc.) e manter porta AMD + NVIDIA verde antes de promover `dev` → `main` |
| **3** | **Bring-up comercial Switch 1 e Switch 2** | Biblioteca de Switch 1 rodada em partes; NX2 com FE e Ocarina | Lacunas por jogo acima, `#348 [D1]`/`[D2]`, depois Pokopia e Bananza |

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
| **Ocarina** (`0400486024DEC000`) | Mundo salvo, parado | `23,8 FPS` em `d7f25008` (`N=2`: `23,87/23,72`; `1% low` `16,5–16,8`) com as políticas relaxadas de [tasks/switch2-60fps.md](tasks/switch2-60fps.md) (`20,6` só com `ungated_inline_writes=on`, `19,4` sem), `gpu_threading=split`, `image_alias=gpu`, `gpu_front_back=on`, `gpu_data_image=on`, `list_indirect=on` e os mods do Vibeden (`Max Resolution` ligado), contra `59,4` do Vibeden na mesma máquina; os `25,1 FPS` anteriores eram com `Max Resolution` desligado só no VibeRden. Imagem certa | ~16,7 ms (60 FPS), `>40 ms/min` ~0 |
| **FE** (`04007EF01F8AE000`) | Praça | `43,8 FPS` (uma rodada) com as mesmas políticas (era `26,5–27,5`; [régua por thread](tasks/switch2-60fps.md)), contra `60,2` do Vibeden, os dois com o mod de 60 FPS e sem LTO | `1% low` ≥ 25 FPS, imagem certa; 60 FPS |
| **Bananza** (`040074A01BF12000`) | Caverna | A fixar após abrir em `exact` | `1% low` ≥ 25 FPS, imagem certa |

---

## 4. Becos sem saída (máx. 20 linhas — podar antes de acrescentar)

| Ideia tentada | Por que não serviu |
| --- | --- |
| Sobras de imagem em superfícies de até 64 linhas (Ocarina, `19,9` para `23,3 FPS`) | O ganho era um buffer que o jogo escreve e lê e que ficava com 4 bytes; com o tamanho declarado, o limite não rende nada |
| `sokdak/NX-MemTest` como suíte da Fase 1 | Só repete ~6 instruções triviais (NEON load/store + XOR/shift/mul 64-bit), pula `svcGetInfo`, sem GPU/DMA e sem CLI; `nxdiag` + `amberlith` + `viberden-cpu-oracle` cobrem muito mais |
| Botões extras na UI (`"Copiar Log"`) ou `.console.log` separado para contornar log incompleto | Mascara sintoma e polui a UI; a causa raiz foi corrigida no único `.log` (`[Host]` + `[Stop]` pré-teardown + `[Crash]` + `[Process]` + `[Panic]`) |
| Criar worktree fria do zero por micro-lote + `cargo-mutants` sem filtro em `viberden-cli` | Paga ~12 min de recompilação C++20 do `dynarmic` + ~10 min rodando todos os 194 testes por mutante; reaproveitar worktree quente e filtrar testes (`--no-default-features` quando `dynarmic` não muda) |
| Tirar a espera do `Front` no acquire de semáforo (conferir no `Back`) | Teto medido na Praça: `32,96` contra `32,03 FPS` (1 par), dentro do ruído; o custo está na CPU do `Back`, não na espera |
| Expandir macros de compute no `Front` para anotar releases de QMD | `32,03` contra `31,89 FPS`: os QMDs reais trazem dependente e release `ADD`, que a anotação não cobria, e o teto da linha acima não paga o contrato extra |
| Uma `Condvar` por núcleo do guest e thread de prazos com precisão de µs | As esperas do núcleo 0 caem de 58 mil para 18 mil, mas o FPS não sobe (levemente menor nos pares); os prazos atrasados em `~1 ms` também não limitam a Praça |
| Cache L1 de cbuf de `256` para `2048` posições | Os erros por conflito são baratos: `Back` em `23,6` contra `23,1 ms/f` |
| LTO para fechar a distância | Excluído por decisão do usuário: o Vibeden de referência também é sem LTO |
| `exp:hos_fast_yield` (pulo sem trava de `SleepThread(0/-1)` e `GetCurrentProcessorNumber`) | Perdeu nos dois pares do A/B (`20,75/21,64` vs `19,47/21,12 FPS`, `-0,90 FPS`); pular `1,8M` travas baixou `ent` em `~7,2s`, mas elevou `svc` (`+5,2–6,5s`) e `irq` (`+1,3–1,5s`), mantendo a espera total empatada em `~115s` |
| Ocarina: tirar do `Front` os limites de capacidade (runs inline `256`, overlays de QMD `32`, releases `256`) | Medido sem o yield do host: `24,66/24,36/24,50` contra `25,39/25,32 FPS`; o `Front` não é a parede enquanto o `Data` ocupa o quadro |
| Ocarina: largar o que sobra das imagens antigas numa passagem (como o Vibeden faz, sem cópia nem pouso) | `13,5` contra `20,5 FPS` (1 rodada): as texturas passam a achar os bytes parte na RAM e parte na placa (`texture (mostly_in_memory)` 461 pousos, `target (memory_is_owed)` 259); aqui tudo depende de ficar na placa |
| Ocarina: leitura do guest pelo caminho lento sem tomar o gate de coerência | `20,76/19,67/20,97` contra `20,44/20,57/19,89 FPS` (alternado, `N=3`) com `112 M` de leituras fora do gate: na cena parada o guest espera o pipeline de qualquer jeito. Voltou em `e3e04617` pelo carregamento, não pelo FPS |
| Ocarina: excluir o padding block-linear só das marcas de "desenhado" | `5%` mais lento e os pousos não mudam: quem prende a página é a sobra de `HandOver::plan`, que herda o padding |
| Ocarina: mexer nas threads (guest em `8` ou `12` núcleos lógicos, threads da GPU soltas ou juntando `Front` e `Image`, girar em vez de dormir na trava do kernel) | `22,8` e `18,6` contra `23,2 FPS`; `-0,95` e `-0,73 FPS`; neutro, e `16,9 FPS` girando sempre. O guest prepara e desenha em série e não rende com mais núcleos |
| Ocarina: juntar numa operação só os métodos de compute seguidos | `13,9/12,7` contra `22,8 FPS` |
| Ocarina: contagem de oclusão sem `PRECISE`; não esvaziar a fila cedo quando o guest vai ler (`history-natural`) | `21,75/21,86` contra `21,4–22,0 FPS` (nada); `-1,30 FPS`, porque os pousos atrasam |
| Save state menor: guardar páginas iguais uma vez só; Zstandard nível 1 | `3–5%` e `14–16%` menor, este com metade da velocidade: quase tudo no arquivo são texturas, que já vêm compactadas |
| Cinco atalhos de cache M11–M13 (`1de6a5ea`, `e4ce802b`, `6f9d1a3f`, `63bb9d9f`, `38ce2d7d`, 639 linhas) | A/B `N=3` + aquecimento neutro no Ocarina (`21,41` com vs `21,61 FPS` sem; `Back` `38,0` vs `38,1 ms/f`, `+0,29%`); revertidos em `b41e1c09` |
