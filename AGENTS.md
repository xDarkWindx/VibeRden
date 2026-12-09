# AGENTS.md — regras para agentes no VibeRden

**Leitura obrigatória antes de qualquer ação:** leia [`PRINCIPLES.md`](PRINCIPLES.md) na íntegra.
Todo agente, em toda tarefa (planejamento, desenho, implementação, revisão ou depuração), deve
seguir rigorosamente os princípios e regras definidos em `PRINCIPLES.md`.

## Contexto e fontes de referência

- **Projeto:** `VibeRden` — emulador novo escrito do zero.
- **Fonte de referência primária:** `Vibeden` (`xDarkWindx/Vibeden`).
- **Fontes de referência secundárias:** `xLichx` (`xDarkWindx/xLichx`), `xFritchx`
  (`xDarkWindx/xFritchx`) e outros forks/emuladores de referência quando necessário.
- **Como usar as fontes:** consulte-as para entender hardware, protocolos, formatos, contratos e
  comportamento esperado em jogos. Não copie dívida técnica nem viole `PRINCIPLES.md` ao projetar
  ou implementar no `VibeRden`. Ao consultar `Vibeden`, respeite a proibição de ler
  `docs/_archive/` salvo pedido explícito do usuário.

## Documentos vivos e branches

- **Documentos vivos:** [`docs/architecture.md`](docs/architecture.md) (desenho e contratos) e
  [`docs/status.md`](docs/status.md) (fila, decisões e marcos).
- **Branches:** integração diária em `dev` (`git fetch origin dev`); `main` recebe `dev` por
  `--ff-only` em marcos validados ou a pedido do usuário. Experimentos vivem em branch própria.
