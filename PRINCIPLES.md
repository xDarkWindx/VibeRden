# Princípios e regras do projeto

## Ordem de construção
- Um backend, uma plataforma e poucos jogos de referência até rodar.
- O caminho de referência (simples, síncrono, na mesma thread, coerência exata) vem primeiro e
  nunca é apagado: vira o modo `exact` e o oráculo do `verify`. Na CPU/JIT, o interpretador ou
  backend sem otimizações vira o oráculo diferencial.
- Captura e replay determinístico (snapshot inicial + comandos + escritas/mapeamentos da CPU +
  presents) antes do primeiro jogo pesado.
- Contratos se desenham contra traces reais. Antes do trace, fixe só o barato e difícil de
  retroajustar: ciclo de sessão sem globais mutáveis, fatos separados por tipo, dono por thread,
  handles com geração e tabela de políticas.

## Verdade, estado e ciclo de vida
- O guest é a verdade. Objeto do host é cache descartável ou produtor declarado com caminho de
  devolução (descarte de produtor só sob mitigação declarada com alarme).
- Um fato, um tipo/número: bytes, mapeamento, geração de view/descritor, trabalho processado,
  dependência satisfeita, conclusão física, publicação, vida na GPU, descarte/invalidação com
  motivo e visibilidade host/device nunca compartilham a mesma "versão".
- Um dono por fato, numa thread só. Outras threads leem publicação ou snapshot, nunca o cache.
- Referência que cruza thread ou sobrevive ao tick é `(domínio, índice, geração)` ou valor
  copiado, nunca ponteiro para estado mutável da dona.
- Resultado guardado vale pelo que leu (conteúdo ou geração), não por notificação que pode faltar.
- Decidir é puro e devolve motivo; preparar/sincronizar estado é idempotente (emissão de draw,
  dispatch, query ou marcação de escrita não se repete).
- Todo estado de sessão vive sob um único dono de sessão e zera limpo ao abrir nova partida.

## Ordem, threads e apresentação
- Modelo de threads escrito antes do código: quem escreve o quê e como cada dado cruza.
- No caminho do quadro, toda espera nomeia a condição (posição, fence, publicação). Dreno global
  só existe em fronteiras de ciclo de vida (shutdown, reset, recuperação, captura).
- A ordem é a do guest. Dependência declarada serve para barreira mínima e preservar render
  passes, não para reordenar comandos.
- Apresentação e vídeo mantêm backpressure: nada liberado ao guest pode deixá-lo sobrescrever
  memória que o emulador ainda vai ler.

## Fronteiras de código (e Rust)
- Regras de validade, coerência, tradução e políticas moram em crates/módulos puros que compilam
  e testam sem API gráfica, driver ou janela (`#![forbid(unsafe_code)]` em Rust).
- `unsafe` fica confinado a ilhas explícitas (memória/fastmem, JIT, FFI gráfica/OS, SIMD), cada
  bloco com invariante `// SAFETY:`. Dados do guest nunca disparam `panic!`/`unwrap()`.
- Sem despacho virtual nem alocação inesperada no caminho quente; sem RHI até existir um segundo
  backend real.
- Zero `if` por jogo. Casar por identidade só como substituto equivalente com queda no caminho
  geral. Ajuste por título só como perfil de dados visível e editável pelo jogador.
- Toda escolha duradoura vive numa tabela única de políticas, com modo exato selecionável, modo
  efetivo no log, contador e `verify`. Mudança automática só para o lado seguro.

## Desempenho
- Meta numérica por cena de referência (cauda + `1% low` + quadro), com âncora fixa e orçamento
  por item e acumulado.
- Teto medido antes de arquitetar; experimento barato e descartável pula harnesses/mutação até
  provar ganho real; só é promovido o que deu resultado ou o que, sendo exato e sem piorar a cena,
  habilita uma mudança nomeada.
- O caminho rápido nasce derivado do exato e conferido por `verify`. Onde colidem, entra política.
- Dados contíguos e arenas onde medido. Contadores de falha/mitigação sempre ligados; medição de
  caminho quente atrás de guarda barata e medida; diagnóstico declara a própria interferência.
- Shaders e pipelines com chave por conteúdo e revisão explícita, compilados fora do caminho do
  quadro.

## Contra erros difíceis de rastrear
- Nada falha em silêncio: não implementado, opção inválida ou descarte vira erro, contador ou log.
- Comportamento definido pelo hardware/HOS real vs. lacuna do emulador:
  - Quando o guest envia estado sujo, fora de faixa ou omisso que o Switch real tolera e define
    (ex.: buffer/descritor OOB que lê `0` ou textura nula, cbuf não ligado ou curto, `±inf` em
    viewport, draw com `0` vértices/índices, clear rect maior que o alvo, atributo residual não
    lido pelo VS, `linked_tsc` com `sampler_pool.limit = 0`, RT/depth de dimensões diferentes,
    código de erro recuperável HOS), **emule exatamente a semântica real do hardware/HOS** (ler `0`,
    clampar, no-op, textura nula, `ResultCode` recuperável) — nunca invente aborto mais rígido
    que o Switch real (some contador de diagnóstico quando útil — exposto no resumo da sessão
    quando existir — sem derrubar o jogo).
  - *Fail-closed* explícito no log aplica-se a **feature realmente não implementada no emulador**
    (opcode Maxwell desconhecido, modo/formato Vulkan ausente, comando IPC com efeito real sem
    contrato).
- Defender no ponto de consumo: contagens, offsets e tamanhos vindos do guest/GPU são validados
  antes de alterar estado compartilhado ou submeter à GPU para impedir UB, `panic!`, overflow ou
  violação de contrato/VUID no host — não para rejeitar estado sujo válido no Tegra/HOS.
- Nada funciona por acaso: UB nunca é aceito; leitura atômica relaxada com valor velho tolerado é
  declarada e documentada no código.
- Todo teste novo de código promovido falha sem a correção, confirmado por mutação.
- Toda afirmação tem grau: verificado (`arquivo:linha`), medido (rodadas e ruído) ou hipótese.
- O log diz o que rodou: commit, configuração efetiva e chaves ativas.
- Todo defeito achado em jogo deixa um caso de regressão que roda sem o jogo.
- Defeito visual começa pela primeira divergência contra uma referência, antes de qualquer hipótese.

## Processo
- Prioridade: abrir o jogo → imagem e som certos → velocidade → defeito deduzido → limpeza.
- No choque (após a fundação): imagem certa > velocidade > exatidão > forma.
- Um doc de arquitetura, um de estado vivo; histórico fica no git. Decisão registra evidência e o
  que a derrubaria.
- Chave temporária tem destino: vira política ou é apagada após a medida.
