# Fase 1 — Handoff de Bring-Up Switch 1

Arquivo descartável único de passagem da Fase 1 (sobrescrever no lugar; `git rm` ao encerrar a Fase 1).
Estado geral em [`docs/status.md`](../status.md) e receitas operacionais em [`docs/tools.md`](../tools.md).

---

## 1. Estado exato do repositório e worktrees

- **`origin/dev`:** `e835a65` (verde em `cargo xtask check`: `2299` testes em 42 suítes; `clippy --no-default-features` limpo). Contém Waves 1–27 + Delta-1/2 + GUI + telemetria `ectx`/`erpt`/`prepo` + `[Host]` + `fix/log-stop-reason` + `work/session-paths`.
- **`main`:** `d5f069c` (não atualizar sem pedido explícito do usuário).
- **`dev` local (`E:\GitRepos\VibeRden`):** 3 commits da **Wave 28A1** (HID Joy-Cons 8p + TouchScreen + SixAxis, `APROVADO 0 [B]`, `224/224` mutantes) rebased sobre `origin/dev`. **Nunca** dar push direto da `dev` local enquanto `28A2` não fechar; faça push apenas de branches explícitas (`work/<lote>:dev`).
- **Worktree quente reutilizável:** `E:\Temp\wt-fix-log-stop-reason` (detached em `origin/dev`, `target/` com `dynarmic` C++20 já compilado). Ao iniciar novo lote, dê `git checkout -B work/<lote> origin/dev` dentro dela para economizar ~12 min de compilação a frio.

---

## 2. Ambiente do PC quarto e scripts locais

- **Máquina:** Windows x64, AMD Ryzen 7 5800X3D (8c/16t), 48 GB RAM, AMD Radeon RX 9070 XT (`driver 26.11.2 LLPC`).
- **Variáveis padrão (PowerShell 5.1):**
  ```powershell
  $env:TMP = 'E:\Temp\tmp'; $env:TEMP = 'E:\Temp\tmp'
  $env:MSBUILDDISABLENODEREUSE = '1'
  $env:VK_LOADER_DRIVERS_SELECT = '*amd*'
  ```
- **Agent Mail:** identidade `agy-viberden-quarto` no projeto `E:\GitRepos\VibeRden`; revisores/pares externos `claudao-viberden` (PC sala, NVIDIA RTX 5060 Ti `610.88`) e `codex-viberden`. Última mensagem lida e confirmada: **`#334`** (todos os watchers/daemons encerrados em 2026-12-15).
- **Helpers locais fora do git** (credenciais lidas de `~/.gemini/config/mcp_config.json` e `~/.config/mcp-agent-mail/agy-viberden-quarto.token` — zero segredos no repositório):
  - `parsec_vdd_keepalive.ps1` (ativar só quando for rodar testes Vulkan live/`replay` sem monitor físico)
  - `mail_watch.mjs` (`--after-id 334 --interval-sec 15 --timeout-sec 7200`)
  - `mail_client.mjs` (`inbox` / `tool send_message`)
  - `ack_mail.mjs` (`<message_id>`)
  - Ver detalhes operacionais em [`docs/tools.md`](../tools.md) §9.

---

## 3. Próximos passos ao retomar

1. **Reativar coordenação:** checar `mail_client.mjs inbox`, confirmar qualquer mensagem `> #334` com `ack_mail.mjs` e subir `mail_watch.mjs --after-id <ultimo_id>` em background. Subir `parsec_vdd_keepalive.ps1 -DurationSeconds 14400` apenas se for rodar testes Vulkan/swapchain com monitor desligado.
2. **Alinhar ritmo com o usuário (`D6`):** confirmar se o bring-up rápido de jogos segue direto na `dev` (usando worktree quente + `cargo-mutants` filtrado) ou numa branch `exp/bringup` com promoção em lotes revisados para a `dev`.
3. **Bring-up comercial Switch 1 (causa raiz, zero `if` por jogo):**
   - *Capcom Arcade 2nd Stadium*: aguardar próximo `.log` pós-`e835a65` (já passou de `DRAM pool`, `appletOE cmd=0x384` e `ectx:aw`).
   - *Broforce* (`010060A00B53C000`): já sai em `0,9 s` com `[Stop]`/`[Health]`/`[Exit]`, executando `~239 M` passos e `submits_ok=1`, mas com `draws_3d=0` e `vi_queued=0` (`#334`). Alinhar com `claudao-viberden` quem investiga a causa raiz antes de abrir edição.
4. **Wave 28A2 (Joy-Cons CLI + GUI):** conectar `--controller` na CLI e a aba Controles na GUI sobre a `28A1` (já pronta na `dev` local), revisar e integrar na `origin/dev`.
5. **Lote de deixas e fechamento da Fase 1:** fechar `#330 [D1]` (hang intermitente ~1/18 em `headless::tests` swapchain paralelo na NVIDIA), `#325 [D1]`/`[D2]`, `#323 [D2]/[D3]/[D4]/[D6]/[D7]` e `#304 [D1]/[D2]`; revalidar `amberlith` + porta AMD/NVIDIA antes de promover `dev` → `main`.
