# Revisão consolidada da Fase 0 até `7e74647`

Arquivo de passagem descartável (sobrescrever no lugar; `git rm` ao fechar). Escopo: 141 commits
revisados em `bc35bfd` com as lentes correção, imagem e desempenho. Grau entre parênteses. Cada
correção de código entra com teste que falha sem ela (mutação no código tocado). Ordem sugerida:
B → imagem → contrato → desempenho.

## Desenho para implementação na dev

**Estado na `dev`:** Blocos 1 e 2 implementados na `dev` (`209ac9c`..`3f65126` + `5b97c38`..`4ea15a1`:
B1 completo com `(WorkSeq, op_ordinal)`, B2–B4, I1–I6, C1–C9, P4, alinhamento de
`async_pipeline_compile` a §8.6.1, correção de portabilidade do teste de SyncVal, verificação de
cache-hit antes da validação interna de sobreposição, correções da revisão final independente e
todos os itens menores) com testes de regressão, `cargo-mutants` (0 sobreviventes e 0 timeouts no
código tocado), `SYNCHRONIZATION_VALIDATION` no llvmpipe e `cargo xtask check` verde.
- **Medição de P4 (`medido`, Linux debug `viberden-cli`, `wait4` `ru_maxrss`, 3 pares alternados,
  traces sintéticos LZ4 64×64):** `--frames 1` materializou exatamente **8 pacotes / 672 B** tanto
  em `1f.vrtrace` (565 B, 12 registros) quanto em `30000f.vrtrace` (1.671.833 B, 90.009 registros),
  com mesmo hash `xxh3=df6a9a437179ba2c72e82595cdeb75b3`. Mediana de RSS do CLI: **70.768 KiB
  (69,11 MiB)** [70.628–71.300] vs **75.836 KiB (74,06 MiB)** [75.584–76.196] → delta **+4,95 MiB
  (+7,2%)** (caiu de +28,1 MiB / +54% em `7e74647`). Parcela residual do documento decodificado sem
  Vulkan (descartado antes do `vkCreateInstance`): 10,12 MiB vs 25,96 MiB (+15,84 MiB).
- **Pendente antes do `git rm` deste arquivo e da promoção `dev` → `main`:** validação em GPU física
  Windows (NVIDIA + AMD). **P1–P3** permanecem adiados até traces representativos reais.

**Recorte para a revisão de caches** ([§7.4](../architecture.md#74-buffers-texturas-e-views-sobre-os-mesmos-bytes)
e [§13.1](../architecture.md#131-aceite-de-caches-e-custo-do-quadro)).

- **Agora.** B1/C8 preservam os bytes de cada produtor. B4/I3 recusam aliases sem suporte
  antes de alterar o estado, inclusive duas VAs com apenas uma página física comum. Em C1
  revisar a sequência efetiva de pacotes e o conteúdo lido por cada draw.
- **Com o primeiro consumidor.** Testar views, bancos, descritores e aposentadoria na
  implementação direta. Manter a compilação assíncrona desligada até alinhar a política
  de `graphics` a §8.6.1. Não adicionar pool, espelho ou novas threads para fechar C1.
- **Com trace real.** Comparar custos de validação, cópia e espera separadamente. Registrar
  a primeira divergência entre referência e candidato. Só decidir D5 se a entrada reproduzir
  a ordem dos acessos. Os logs antigos com `svcBreak` servem para escolher casos de teste.

### 1. B1 e C8 — decidir por extensão, concluir por ticket (§7.2–7.3)

- O corte da captura inclui o ordinal quando houver mais de uma operação no submit.
  Manter a posição completa de §7.3 na extensão e no token. O ledger gera fatias contendo
  intervalo físico, deslocamento no staging e referência ao `ProducerArmToken` correspondente.
  O token já contém página, dono, geração, trabalho e fence. Permitir várias gerações na
  mesma página e várias fatias por token. Indexar por página e geração dentro do dono.
  Recusar intervalos físicos sobrepostos, lacunas na cobertura pedida, tokens duplicados,
  estranhos ou não usados, overflow e trabalho posterior ao teto. Dividir pedidos com
  buracos em faixas produzidas. Validar a cobertura capturada antes de qualquer mutação.
- No pouso, exigir conclusão da fence de cópia e dependência dos produtores capturados.
  Intersectar cada fatia com as extensões ainda vivas da mesma identidade. Uma geração
  substituída conta como inativa. Comparar produtores e pousos mais novos com o trabalho
  da extensão, subtrair escritas CPU posteriores e preservar os offsets originais.
  Transportar a posição da extensão em `LandingCopy` e gravá-la em `landed_work_seq`.
  Só juntar cópias com mesma origem e posição, contíguas no destino e no staging.
- Preparar o desarme por token sobre as fatias capturadas ainda correspondentes, inclusive
  bytes superados por escritor mais novo. Desarmar só após cópia bem-sucedida. Pré-validar
  todos os limites e a transição antes da cópia. Em erro, preservar a possibilidade de
  retry. Calcular a proteção final da página uma vez considerando todos os donos restantes.
  Uma nova leitura deve resolver bytes, aguardar uma fence identificada ou devolver erro.
- C8 restante em separado. Revalidar o mapeamento em `watch_write_span` antes de alterar
  o ledger. Recusar remoção de dono com bytes vivos no caminho exato. Se houver descarte
  autorizado em recuperação, registrar motivo, dono e bytes descartados.
- **Aceite.** B1 nas duas ordens de pouso e com sobreposição parcial. Repetir com
  buffer A em `(7,1)` e imagem B em `(7,2)`, mesmo corte e mesma fence. B vence apenas
  na interseção. Recusar empate ambíguo sem mutação e testar corte entre A e B. Duas gerações disjuntas da
  mesma página, rearme entre emissão e pouso, CPU no meio da fatia, staging curto seguido
  de retry e segunda leitura sem repetição da mesma trap. Testar remapeamento e remoção.

### 2. B3 — confirmar o executável em build controlado (§10)

- Usar `xtask` para compilar o CLI com um wrapper final do `rustc`. O wrapper observa os
  argumentos da invocação do binário, repassa-os intactos e fornece os dados ao próprio
  processo de compilação via ambiente lido por `option_env!` no binário. Conservar o
  `build.rs` para metadados declarados. Não usar seus flags como prova do comando final.
- Isolar artefatos controlados dos avulsos, limpar dados de confirmação herdados e exigir
  uma invocação observada para o binário desta execução. Usar diretório de saída novo
  para cada verificação controlada do CLI, sem recompilar o próprio xtask recursivamente.
  Recusar cadeia de wrappers não observável. Conferir
  pacote, alvo, perfil, revisão, árvore limpa para benchmark e `cfg!(debug_assertions)`.
  Resolver flags em ordem, inclusive `-O` como 3 e formas de `-C` e `--codegen`. Argumento
  indireto ou ambíguo que impeça a prova invalida a confirmação. Sanitizar o log.
- Build avulso continua executável com `binary_confirmed=false`, `benchmark_clean=false`
  e otimização efetiva desconhecida quando só há a declaração do Cargo. Build confirmado
  exige ainda release limpo, opt 2 ou 3 e assertions desligadas para benchmark. Manter
  a validade da sessão separada. O estágio 6 de `xtask check` deve executar o CLI controlado
  em debug e preservar a exigência de confirmação em `parse_replay_stage_output`.
- **Aceite.** Testar executáveis reais de release avulso e controlado, o comando de B3,
  overrides conflitantes, debug controlado, árvore suja e alternância controlado → avulso
  sem limpeza manual. Só o release confirmado que satisfaz todos os critérios é elegível.

### 3. B2, B4 e Imagem — definir a origem e verificar o destino (§8.4 e §9)

1. **B4/I3.** Validar o lastro físico da imagem antes de criar o handle. Ordenar uma
   cópia dos intervalos para detectar interseções internas sem mudar a ordem virtual.
   Antes de ler vértices da RAM, traduzir toda a faixa e recusar interseção com imagens
   produzidas pela GPU, inclusive clear pendente. Preservar aliases válidos da GMMU.
2. **B2.** Exigir clear integral no primeiro uso. Recusar clear parcial inicial, LOAD ou
   present indefinido antes de emitir comandos para o alvo. Após inicialização integral
   permitir operações parciais que preservem o restante. Manter estado provisório durante
   a gravação, publicar após submit bem-sucedido e descartar no aborto anterior ao submit.
   Uma imagem recriada começa indefinida. Testar também falha de submit e retry.
3. **I1/I6.** Separar RGBA8 do guest do par negociado da superfície. Preferir RGBA8 UNORM,
   depois BGRA8 UNORM, ambos com SRGB_NONLINEAR. Exigir uso e recursos de formato para a
   operação selecionada. Transportar o filtro efetivo por valor. Bilinear usa LINEAR,
   nearest usa NEAREST. Liberar nearest no CLI só com suporte completo e ajuste de §9.
   Recusar modos não suportados. Cópia direta apenas com formato e tamanho iguais.
   Mudança de canais exige conversão por blit. Em escala de recorte, isolar o recorte antes
   do filtro linear para não amostrar texels externos.
4. **I2/I5.** Usar imagem intermediária do tamanho e formato negociados, com TRANSFER_DST
   e TRANSFER_SRC. Após escala/conversão, sincronizar escrita → leitura de transferência.
   Dela saem uma cópia idêntica para a swapchain e outra para staging. Assim basta
   TRANSFER_DST na superfície. Sincronizar reutilização do buffer antes da escrita e
   escrita → leitura host antes de mapear após a fence. Executar sync validation explicitamente
   com `VkValidationFeaturesEXT` na suíte Vulkan e falhar se a validação pedida faltar.
   Investigar a primeira operação conflitante do diagnóstico I5 antes de escolher barreiras.
5. **I2/I4.** Hash XXH3-128 sobre linhas compactas RGBA8 na ordem final, sem padding,
   normalizando BGRA em CPU. Comparar também largura e altura finais. Identificar no log
   que a referência é a saída pré-WSI. Ela não verifica o compositor. Na assinatura pura,
   preservar a relação entre alvos de pass e present por identidade canônica independente
   da numeração local, incluindo crop, transformação e extensão. Se necessário, reconstruir
   a identidade a partir do lastro físico no teste, inclusive para alvos criados antes de K.

**Aceite.** Usar dois alvos, borda externa de cor distinta, canais R/B assimétricos e escala
com amostras fora dos empates. Comparar contra pixels calculados independentemente, com
tolerância explícita de até 1 unidade por canal para interpolação e igualdade na cópia.
Exigir hashes idênticos no round-trip da mesma configuração. Inverter o alvo deve falhar.
Cobrir resize, formato único BGRA, par de cor inválido e superfície só TRANSFER_DST.
Registrar separadamente o que foi negociado em teste puro e executado em driver real.

### 4. C1 e C7 — separar pacotes, submissão e liberação (§8.1 e §8.4)

- **C1.** O Back traduz os acessos de `GpuOp`, valida que cada escrita de attachment está
  vinculada e usa a decisão do tracker para emitir os limites de pass. Inicialmente,
  fechar explicitamente por transferência quando um upload for obrigatório. Reutilizar
  a versão já enviada somente com mesmo lastro, conteúdo e recurso válidos. Nesse caso,
  manter o pass compatível aberto. Contar a causa real de cada fechamento uma única vez.
  Preservar a ordem e nunca mover upload sobre escrita observável. Testar dois draws com
  dados iguais, alteração entre draws, mudança de alvo e realimentação. Conferir sequência
  de pacotes, contadores e pixels. Nenhum upload dentro do pass.
  Para o quad sintético, conferir a identidade do buffer de destino, offset, tamanho,
  segmentos físicos validados e bytes exatos do último upload ainda vigente. A chave
  de alocação `(espaço, VA, capacidade)` sozinha não autoriza reuso. Começar com o
  último upload no lote, sem guardar outra cópia dos bytes do pacote. Perder a prova
  força novo upload após validar a leitura. Descartar a prova no aborto e ao fim do lote.
  - Dois draws idênticos e compatíveis devem produzir um upload, um pass e dois draws.
    Em novo command buffer, verificar os binds do primeiro draw.
  - Entre submits do guest no mesmo quadro, alterar bytes na mesma VA e repetir com
    remapeamento para outra página. Exigir nova preparação e verificar os pixels de ambos
    os draws em regiões distintas. Testar também upload menor seguido de leitura maior.
- **C7.** O replay puro emite intenção de present. Mover a posse dos slots para a execução,
  onde há fences reais. Em `exact`, começar com um slot por política síncrona. Reservar
  antes do submit, obter o número livre após reserva e vincular slot, geração, quadro e
  fence ao sucesso do submit. Remover a constante do pacote pré-gravado. Fechar o ciclo
  do guest só com prova de conclusão da leitura daquele slot. Antes do submit, abortar
  devolve a reserva. Depois dele, erro de present mantém a retenção até conclusão ou
  recuperação explícita. Testar fila cheia, fence anterior, geração vencida e dupla liberação.

### 5. C3–C5 — concentrar a alteração na sessão (§3 e §10)

- Enfileirar pedidos de política no controle. Só o dono da sessão aplica o lote dentro de
  uma chamada de escopo limitado na fronteira, antes de admitir o próximo quadro. Guardar
  a capacidade em tipo privado emprestado, sem Clone nem construção por FrameId. O fim da
  chamada encerra a autorização. Revalidar o estado ao aplicar e invalidar em retomada,
  troca de superfície ou encerramento. Não reativar automaticamente política rebaixada.
- Separar pausa solicitada de pausa observada. Bloquear novas admissões e aguardar os
  reconhecimentos dos produtores ativos e o fim do trabalho afetado pela mudança. No modo
  síncrono, confirmar no retorno ao dono sem operação ativa. Idle real também admite o lote.
  Testar pedido antes do reconhecimento, retomada, troca de sessão e fronteira vencida.
- C4/C5 em commits próprios. Expor eventos de saúde e estatísticas monotônicas, snapshots
  somente leitura e comandos de política validados. Remover acesso mutável irrestrito e
  reset público. Verificar que uma sessão invalidada permanece assim até seu encerramento
  e que a próxima inicia limpa.

### 6. C6 — esperar a condição correta (§5.3)

A timeline do submit permite reciclar staging e liberar a origem do guest. A apresentação
WSI tem vida própria. No quadro, aguardar apenas a fence necessária. Em timeout ou erro
reter recursos e propagar o resultado, sem fallback silencioso para fila ociosa. Em resize,
aposentar a swapchain antiga com seus semáforos até prova de conclusão da apresentação
(por exemplo, present fence de swapchain maintenance quando disponível). Sem essa extensão,
usar a prova de reapresentação segura quando a primeira imagem apresentada na sucessora
for readquirida com acquire concluído na mesma fila, mantendo a cadeia de aposentadas até lá.
Limitar a retenção e devolver erro explícito se não houver progresso. Em falha de present
sem prova, conservar recursos para recuperação. Dreno global só nas fronteiras de §5.3,
com motivo e contador. Testar resize consecutivo, timeout, erro após submit, device lost
e encerramento com pendências. Conferir ausência de espera global no caminho do quadro.

### 7. C9 e P4 — limitar materialização antes de mudar o codec (§9)

- Nesta fase manter o documento decodificado sob `VrTraceLimits`. Verificar checksum,
  estrutura, referências e fim do arquivo inteiro. Contar presents válidos e rejeitar
  N acima do total antes de renderizar. Para `--frames N`, produzir pacotes só até o N-ésimo
  present. Declarar no relatório quantos quadros foram executados. A validação estrutural
  do restante não implica execução semântica. Preservar a incompatibilidade com `--record`.
- Acrescentar a `ReplayLimits` tetos configuráveis e não nulos de pacotes acumulados e
  bytes materializados. Como ponto de partida para o sintético, 262 144 pacotes e 64 MiB
  de materialização por replay. São limites de proteção propostos, sem promessa sobre RSS.
  Somar com aritmética verificada antes de reservar, ler ou clonar. Cobrir pacotes, uploads,
  metadados por quadro e cópias do gravador. Liberar o resultado A após extrair os digests e
  o trace necessário para B. Reportar limite, solicitado e quadro. Nunca truncar em silêncio.
- **Aceite.** Limite exato e limite + 1 em ambos os eixos, inclusive muitos quadros pequenos,
  um upload grande, recorte gravado e sufixo corrompido após N. Repetir P4 com os mesmos
  arquivos, comparar hash e contar pacotes gerados. O prefixo de um quadro deve gerar o
  mesmo número de pacotes nos dois casos. Medir a parcela residual do documento antes de
  propor streaming do codec.

**Fechamento.** Cada correção passa por teste de regressão no componente real, mutação
aplicável, revisão do diff e `cargo xtask check`. Atualizar contratos permanentes em
`architecture.md` junto da implementação. Em C2, retirar o quirk sem evidência se a fonte
não for demonstrada. Tratar os itens menores independentes depois das dependências acima.

## Alcance e evidências

Em `7e74647`, o código continua igual ao de `bc35bfd`. O `cargo xtask check` passou com
401 testes em 19 suítes, sem casos ignorados. O replay sintético no Linux com llvmpipe
(LLVM 19.1.7) e validação Vulkan gerou três quadros e comparou dois a partir do segundo.
A compilação cruzada cobriu sete crates puros para Windows e Android e três adicionais para
Windows. Ainda falta conferir a saída final em GPU física NVIDIA e AMD no Windows.
Os testes adicionais de B2, B4, I2 e P4 foram executados fora da suíte.

- Auditoria `07830b6` sobre `29e158f` — o teste dependente de permissões foi substituído
  (`af92d62`), o cross-check Windows ampliado (`335446d`) e as dependências Linux documentadas
  (`2345cf5`). A execução local exigiu Mesa, Validation Layers e `spirv-val`.
- Auditoria `197676d` e revisão `0530b45` — manter os controles positivos abaixo. A recusa de
  `LOAD` na imagem nova (`7921d13`) ainda deixa B2 aberto após um clear parcial. O cabeçalho
  passou a considerar flags do Cargo (`a0bf95d`, `1b6c072`), mas B3 persiste com argumentos
  finais do compilador. A invalidação por troca de superfície (`4d56c69`) cobre parte de C3.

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
  Repetido em `7e74647` pela API de pacotes com clear vermelho. O readback devolveu 64 pixels
  vermelhos no caso parcial e 256 no controle integral. Ambos passaram na validação Vulkan.
- **B3 `build-info`/`cli` — otimização confirmada diferente da aplicada.**
  `cargo rustc --release -p viberden-cli -- -C opt-level=0` loga `opt=3`, `binary_confirmed=true`,
  `benchmark_clean=true` (medido): `build.rs:31-66` lê `OPT_LEVEL`/`CARGO_ENCODED_RUSTFLAGS`, mas os
  argumentos finais de `cargo rustc --` vão direto ao compilador (`build-info/lib.rs:135-194,292-317`).
  Fechar: vincular a confirmação aos argumentos efetivos ou invalidar o benchmark; testar esse
  binário e um release convencional de controle.

- **B4 `gpu-core` — duas regiões da mesma imagem usam os mesmos bytes físicos.**
  Em `replay/ram.rs:214-235`, a tradução preserva segmentos repetidos. Em
  `replay/mod.rs:300-318`, a comparação procura sobreposição com outras imagens cadastradas.
  Medido em `7e74647` com um quadro sintético RGBA8 linear de 64×32. Dividir o mapeamento
  do alvo em duas páginas virtuais de 4 KiB e apontar ambas para o endereço físico `0x10000`.
  Cada linha ocupa 256 bytes, então as linhas 0–15 e 16–31 representam os mesmos bytes.
  O replay aceitou **512 pares de pixels diferentes** entre as metades, com zero erros Vulkan.
  O hash foi idêntico ao do controle com páginas físicas distintas (`0x10000` e `0x11000`).
  Para fechar, recusar a sobreposição interna antes de criar a imagem enquanto não houver
  suporte coerente. Testar a recusa e preservar os controles com páginas contíguas e
  descontínuas sem sobreposição. Manter válido o aliasing geral da GMMU.

B2 e B3 vêm da revisão paralela `0530b45` (arquivo `revisao-diffs-bc35bfd.md`, consolidado aqui);
os controles positivos dela (staging curto preserva `Landing`, `StalePlan` após detach, `Unclean`
com `remaining_armed=1`, recusa de `CpuWrite` em cache e de `gpu_threading=split`) passaram.

## Imagem

- **I1** `present_filter` resolve `bilinear` mas o blit roda `NEAREST` (`gpu-vk/cmd_ops.rs:416`
  vs `policy/registry.rs:270`; verificado; `38131ce`). O log tem de dizer o que rodou.
- **I2** Hash da imagem apresentada: o readback copia a origem, não a swapchain; blit, filtro e
  ordem R/B nunca são conferidos (lido). Em `7e74647`, o mesmo clear integral
  16×16 apresentado em 16×16 e 32×32 retornou o mesmo hash e dimensão 16×16 nos dois casos
  (`cmd_ops.rs:421-430`, `headless.rs:626-635`). Para fechar, validar o destino após a escala
  com um padrão assimétrico de cores e bordas que diferencie os filtros de I1. Conferir
  dimensões, canais e pixels contra uma referência independente do replay.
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

- **P4** `--frames 1` em arquivo limita a renderização depois de preparar todos os quadros
  (`cli/src/replay.rs:612-621`, `gpu-core/src/replay/mod.rs:221-263`). Complementa C9.
  Em `7e74647`, Linux debug, três execuções alternadas por arquivo sintético LZ4 de 64×64,
  o pico de RSS do processo medido por `wait4` teve mediana de 52,0 MiB (53 088–53 276 KiB)
  com um quadro e 80,1 MiB (81 976–82 096 KiB) com 30 000 quadros. Mesmo hash do primeiro
  quadro, aumento de 54% no pico total, incluindo decodificação e Vulkan. Para fechar,
  limitar a geração de pacotes ao prefixo solicitado, preservar a validação de integridade do
  arquivo e o erro por limite acima do total. Repetir a comparação. Essa medida de memória
  não permite estimar FPS.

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
