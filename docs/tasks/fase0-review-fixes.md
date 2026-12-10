# Revisão do histórico até o fechamento da Fase 0.5

Foram revisados os 73 commits alcançáveis em `595df90` na `dev`, incluindo as correções posteriores aos primeiros achados. `main` aponta para `d0429b1` e a terceira branch remota, para `720fd3e`. Ambos já estão no histórico revisado.

## Achados em aberto

1. **[P1] Readback parcial libera bytes ainda produzidos pela GPU.** Em `595df90`, um teste isolado baixou 128 bytes de uma extensão de 256 e encontrou zero bytes pendentes no ledger. `2a80723` planeja a cópia por faixa, mas o desarme continua removendo a parte da extensão da mesma geração contida em toda a página. O desarme precisa se limitar às faixas resolvidas pelo ticket. [Chamada](https://github.com/xDarkWindx/VibeRden/blob/595df90/crates/viberden-memory-model/src/readback.rs#L469) · [Ledger](https://github.com/xDarkWindx/VibeRden/blob/595df90/crates/viberden-memory-model/src/page_ledger.rs#L1208)
2. **[P1] A decisão de acesso pela CPU pode esperar pela fence anterior ao readback.** O teste isolado com `Landing(9)` e fence do produtor `5` retornou espera pela `5`. A decisão de escrita faz a mesma seleção. `2a80723` endureceu a validação de metadados e manteve essa escolha. [Leitura](https://github.com/xDarkWindx/VibeRden/blob/595df90/crates/viberden-memory-model/src/decision.rs#L178) · [Escrita](https://github.com/xDarkWindx/VibeRden/blob/595df90/crates/viberden-memory-model/src/decision.rs#L348)
3. **[P3] A guarda do `xtask` deixa testes filtrados fora da contagem.** `27dd553` passou a rejeitar `ignored`. O parser segue sem ler `filtered out`. A execução padrão observada registrou zero testes filtrados. [Parser](https://github.com/xDarkWindx/VibeRden/blob/595df90/xtask/src/rules.rs#L447)

## Verificação

- Em `595df90`, `cargo xtask check` passou no Linux com Rust 1.100.0, 158 testes, formatação, Clippy e cross-check de seis crates para Windows e Android. Os dois testes isolados de coerência falharam e voltaram a falhar na reexecução.
- Nas revisões com workspace, foi executado `cargo test --workspace --locked`. Quatro revisões falharam. `56936c5` corrigiu o teste de pausa introduzido em `1e196bc`; `6e7cbb7` corrigiu o lockfile nas três revisões do modelo de memória. A tabela registra o resultado de cada revisão.
- Mutação, execução em hardware e Vulkan ficaram fora desta verificação. Resultados externos citados na documentação foram lidos como evidência declarada pelo projeto.

## Parecer por commit

A coluna Testes indica casos aprovados com o lockfile versionado. Os commits anteriores ao workspace estão marcados com —.

| Commit | Testes | Parecer |
| --- | ---: | --- |
| `ebced89` | — | README inicial. |
| `1db3b6c` | — | Princípios e instruções para agentes coerentes entre si. |
| `2881fd6` | — | Define modo `exact`, posse de estado e escada de bring-up. A base do JIT mudaria na revisão. |
| `b29116b` | — | Explicita proteção de páginas, ordenação e cobertura do oráculo. D1–D3 seguem para decisão. |
| `720fd3e` | — | Exige casos executados e abre D4 sobre onde rodar traces reais. |
| `8b0bd0a` | — | Fecha D1–D3 e adia otimizações até haver traces. A variante do JIT usada pelo `verify` ainda fica ambígua. |
| `7d9c8ca` | — | Consolida fluxo de branches, mutação e medição. |
| `4a1f024` | — | Quatro links apontam para `docs/tools.md` antes de o arquivo existir. |
| `057e302` | — | Cria o guia e resolve os links. `git show --check` sinaliza uma linha em branco extra no fim da arquitetura. |
| `1ead066` | — | Acrescenta bindless, watchdog e oráculo de ISA. Encoding e semântica ficam explícitos em `d230f7a`. |
| `d230f7a` | — | Define um decisor de fastmem, reserva interfaces Android e registra pendências. |
| `ee8c22d` | — | Distingue `verify-base` de `verify-fast`, resolve duplicações e mantém D4 aberta. |
| `a668a2e` | — | Registra nxdiag e amberlith como critérios futuros e delimita o subconjunto NX2. |
| `d0429b1` | — | Registra o descarte de NX-MemTest e fecha o marco de desenho. |
| `4ac39f0` | 4 | Fixa Rust, licença e identidade do build. |
| `f10a02f` | 4 | Registra flags e debug assertions. Falha de Git marca o build como sujo. |
| `0c4dae7` | 13 | Cria `cargo xtask check`. A guarda inicial aceita testes ignorados. |
| `0e49039` | 13 | Registra a fundação do workspace. |
| `175ad53` | 13 | Marca os números do Vibeden como provenientes de build sujo. D5 depende de trace. |
| `4519872` | 13 | Alinha o transporte do controle e reserva interfaces de shaders em background e apresentação. |
| `27dd553` | 13 | Rejeita `ignored`. `filtered out` segue fora da guarda. |
| `885ab11` | 13 | Registra as extensões de ISA efetivas. |
| `f648860` | 13 | Separa `present_filter` das políticas temporais e deixa o payload variável fora do pacote fixo. |
| `e35abec` | 22 | Distingue endereços, unidades e fatos, com cobertura de conversões e aritmética serial. |
| `70664df` | 26 | Limita a arena e aposenta gerações. `get` ainda deixa de contar falhas. |
| `b622be4` | 26 | Cobre o avanço serial sem wrap e mantém `Option<Handle<D>>` em oito bytes no alvo verificado. |
| `6934f6e` | 26 | Registra a entrega de tipos. |
| `1c2eb02` | 32 | Adiciona orçamento de logs e expiração UTC. O mutante de data é tratado em `da340a3`. |
| `2235cb9` | 43 | Implementa políticas. A reaplicação de override de processo após downgrade ainda falha. |
| `a4107d9` | 44 | Corrige a reaplicação, rejeita duplicatas e alinha a telemetria. |
| `606a269` | 44 | Registra a entrega de políticas. |
| `2dcfe74` | 44 | Declara a política `detached_surface` como `Quiescent`. |
| `1764bae` | 54 | Introduz ciclo de vida e telemetria. Divergências de `verify` ainda têm dois contadores. |
| `2bea1fc` | 66 | Introduz fila, perfis, entrada e superfície. Os limites de payload e o vínculo à sessão vêm depois. |
| `61e0286` | 66 | Distingue `12gb` explícito do fallback `auto` no Switch 1. |
| `1e196bc` | Falha | O teste de status ainda espera `paused=false` sem superfície. |
| `56936c5` | 70 | Corrige o cenário de pausa, valida overflow e melhora o parser de perfis. |
| `5d8bff2` | 70 | Registra o fechamento de sessão e controle. |
| `44ecda9` | Lockfile | Introduz espaços de endereço e spans validados. Com lockfile regenerado, 79 testes passam. |
| `59a8fcf` | Lockfile | Acrescenta o ledger e proteção de página. O desarme ainda atua por domínio na página. Com lockfile regenerado, 92 passam. |
| `81d78cc` | Lockfile | Adiciona readback e decisões de coerência. Introduz o achado da fence. Com lockfile regenerado, 107 passam. |
| `6e7cbb7` | 108 | Corrige o lockfile. A guarda de época ainda pode pedir upload integral para um produtor ativo. |
| `4a676da` | 116 | Cobre limites e readback antigo que tentava pousar depois de um mais novo. |
| `85041b5` | 118 | Torna `ContentEpoch` monotônico na sessão, inclusive para páginas antes intocadas. |
| `4054563` | 122 | Fortalece bounds, contadores e estado dos produtores irmãos. Persistem lacunas de granularidade. |
| `f10dc1d` | 122 | Registra o fim do lote 0.5 antes de a revisão de coerência reabri-lo. |
| `e5a80ad` | 122 | Registra as lacunas e exige extents por dono, pouso por faixa e época de mapeamento da sessão. |
| `c171728` | 122 | Conta referências vencidas e índices fora do limite também no lookup imutável. |
| `da340a3` | 122 | Testa a conversão de segundos Unix com entradas fixas. |
| `8ffc477` | 123 | Usa enums para os modos de memória, superfície e read trap. |
| `bfece18` | 123 | Rejeita origem `Default` na alteração quiescente e introduz `RuntimeControl`. |
| `61cbb47` | 125 | Valida dependências capazes de rebaixar políticas fora da fronteira permitida. |
| `488b859` | 126 | Corrige o diagnóstico de duplicata quando a primeira entrada era inválida. |
| `afdb9f2` | 126 | Consolida divergências em `VerifyStats` e encapsula contadores de saúde. |
| `9231119` | 127 | Retira `Clone` de `Runtime` e registra descarte antes de `Stopped`. |
| `d4aafc9` | 128 | Cobre a corrida entre início e shutdown e esclarece a contagem de presents descartados. |
| `31aa46c` | 129 | Unifica a posse de superfície na sessão e injeta `HostFs` com as raízes. |
| `f4dff5f` | 130 | Vincula `ReadMem` ao `SessionId` e habilita a rechecagem na thread dona. |
| `64d89da` | 131 | Limita payload e valida o rótulo de trace. |
| `da3b7e0` | 133 | Aceita BOM UTF-8 e sinaliza desligamento de cliente desbalanceado. |
| `de07b4e` | 135 | Compartilha o relógio de mapeamento e rejeita spans de outro espaço ou geração. |
| `6b4183d` | 136 | Separa registrar, remover e rearmar write watch, corrigindo a inflação de contagens. |
| `1e0ede8` | 140 | Preserva produtores irmãos. O desarme ainda subtrai a página inteira para a geração do token. |
| `2a80723` | 147 | Aplica regras por byte ao plano de cópia. Readback parcial e fence anterior seguem em aberto. |
| `d7dbf03` | 147 | Ativa `clippy::arithmetic_side_effects` e explicita as operações aritméticas tocadas. |
| `6b1b6b4` | 148 | Cobre formatação e requisitos entre políticas da mesma fronteira. |
| `205e36f` | 149 | Cobre a fronteira de tamanho de payload no enfileiramento. |
| `6ebd4a5` | 150 | Cobre teto de logs de descarte e o limite do nome lógico de arquivo. |
| `45fe618` | 150 | Compartilha consulta de extents entre upload e readback. |
| `075f542` | 158 | Cobre múltiplas faixas e esgotamento de época. Falta o readback parcial dentro da mesma extensão. |
| `93390bf` | 158 | Preserva o resultado de recorte ao delegar a filtragem ao merge. O custo da mudança ficou sem medição. |
| `01ef708` | 158 | Fortalece o teste de adjacência armando a página vizinha primeiro. |
| `595df90` | 158 | Fecha a tarefa anterior no painel. O check integral passa e os dois casos isolados continuam falhando. |
