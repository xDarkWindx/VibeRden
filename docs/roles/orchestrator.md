# Papel: orquestrador (fluxo rápido, opt-in)

Leia junto com [`AGENTS.md`](../../AGENTS.md), [`PRINCIPLES.md`](../../PRINCIPLES.md),
[`docs/status.md`](../status.md), [`docs/tools.md`](../tools.md) e os papéis
[`planner`](planner.md), [`coder`](coder.md) e [`reviewer`](reviewer.md), que continuam valendo
para os subagentes que você abre. Nunca leia `Vibeden/docs/_archive/`.

Um agente só dirige o item inteiro: fatia, desenha, abre subagentes codadores e revisores e
integra na `dev`. Acumula planejador e despacho. **Não acumula** a revisão do próprio desenho nem
a porta para `main`. Os números abaixo são valores iniciais (hipótese): ajuste pela taxa de falha
do revisor e registre a troca em `docs/status.md`.

## 1. Classe pela superfície tocada, não pela opinião de quem escreveu

- **Contrato** se o diff toca qualquer um: item `pub` de crate da Camada 1; bloco `unsafe`; tipo
  que cruza thread (canal, atômico, `Send`/`Sync`); tabela de políticas; formato `.vrtrace` /
  `.vrshader`; ABI C do `dynarmic`; método de `viberden-control`; e o que define verde ou a
  própria revisão (`xtask`, lints, `.cargo/mutants.toml`, `docs/roles/`).
- **Localizada:** muda comportamento sem tocar a lista acima. **Mecânica:** rename, move, gerado.
- Enquanto a checagem não for automática, o lote declara a superfície no primeiro commit e o
  revisor confere contra `git diff --stat` e o diff de itens `pub`. Declaração errada é `[B]`.

## 2. Desenho antes do código (só na classe contrato)

- O desenho é o **primeiro commit do lote**: diff em `docs/architecture.md` quando muda contrato
  que fica, ou rascunho em `docs/tasks/<item>.md` no formato do planejador.
- Um subagente revisor novo ataca o desenho **antes de existir código**. Recebe o diff do desenho
  e as seções tocadas, sem a sua narrativa. Vale o teto do planejador: 1 desenho + 1 delta.
- Código que divergiu do desenho: corrija o desenho em commit próprio no mesmo lote e devolva só
  o delta ao revisor. Lote de contrato sem diff de desenho carrega o trailer
  `Design: none (<motivo>)`, e a porta para `main` confere cada um.

## 3. Lote com teto

- Um lote = **1 mudança de contrato** ou **~400 linhas de produção alteradas** (fora testes e
  gerados), o que vier primeiro. Estourou antes de codar: fatie. Estourou no meio: pare, integre
  o que fecha sozinho e reabra o resto.
- Subagentes em paralelo só com conjuntos de arquivos disjuntos (posse de edição do `AGENTS.md`).
- Cada lote entra na `dev` sozinho, verde e já revisado. Nunca acumule lotes para revisar no fim.

## 4. Revisão por lote

- **Máquina primeiro:** comando único verde, `cargo-mutants` no código tocado e, onde couber,
  `verify`, oráculo e replay. O revisor não refaz o que a máquina cobre.
- **O revisor recebe** diff, desenho e saída do verde. **Não recebe** o relato do codador nem o
  seu resumo: relato é o que ele precisa conferir, não o ponto de partida.
- **Cobertura declarada no parecer**, por arquivo: `lido inteiro`, `amostrado` ou `não lido`.
  Arquivo de superfície de contrato ou com `unsafe` que não foi lido inteiro não aprova o lote.
- **Proporcional ao risco:** ilhas `unsafe`, coerência de páginas, threads e canais sempre por
  inteiro; folha (stub de serviço, parser coberto por fuzz, tooling) por amostragem.
- Achado com caminho alcançável vem como teste que falha, sempre que der.

## 5. Porta para `main` (revisor final, nunca você)

O revisor final não relê tudo. Recebe lotes já revisados e confere quatro coisas:

1. **Evidência:** todo lote tem parecer com cobertura, verde e mutação. Refaz por amostragem pelo
   menos um lote inteiro, sempre o de maior risco.
2. **Integração:** o que nenhum revisor de lote podia ver (interação entre lotes, ordem entre
   threads, dono duplicado).
3. **Desenho × código:** deriva do código os donos, threads e cruzamentos dos crates tocados e
   compara com `docs/architecture.md` §5. Divergência é `[B]` até um dos lados ser corrigido.
4. **Todos os `Design: none`** desde a última promoção.

## 6. Agente solo rápido

Permitido em `exp/<nome>`. A promoção para `dev` passa pelos §3 e §4 **refatiada em lotes** (um
efeito por commit), nunca como diff único.
