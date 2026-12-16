# W31 — dar tela nos cinco jogos (handoff)

Arquivo descartável: `git rm` ao encerrar. Base: `origin/dev` `5a08ff2`. Esta branch (`wip/…`) é uma
cópia de segurança: commits grandes, **sem revisão e sem a rodada de testes final**. Não integrar na
`dev` como está.

## Pedido
Corrigir até Dead Cells, Kirby's Dream Buffet, Enter the Gungeon, Capcom Arcade 2nd Stadium e Broforce
darem imagem, portando do `Vibeden` o que faltar; enviar em branch remota separada; só testes parciais,
logo antes de enviar; rodar em modo relaxado (`VIBERDEN_POLICY=gpu_residency=resident`).

## Estado (medido, uma rodada de 70–150 s por jogo, última em 16/12/2026)
| Jogo | Imagem |
|---|---|
| Dead Cells | entra na fase ("Prisoners' Quarters") |
| Enter the Gungeon | título e além |
| Broforce | logos e título, com **blocos magenta/verde errados**; nenhum erro de GPU no log |
| Capcom Arcade 2nd | arte do título, aviso de saúde e logo CAPCOM, sem fantasmas |
| Kirby | passa do carregamento; cena quase toda preta, só bandeirinhas, e **lentíssima** |

Os testes parciais têm resultado em "Testes", abaixo.

## Em andamento (onde parei)
**Kirby lento na cena:** 361 quadros em 100 s e 368 em 150 s, ou seja, ~7 quadros nos últimos 50 s.
A tentativa de perfil travou e não gerou dado; a causa é desconhecida. Próximo passo: `sample_profile.py`
com um build atual (`CARGO_PROFILE_RELEASE_DEBUG=1`), amostrando depois dos 60 s.

## Falta
1. **Kirby:** `kepler_compute_storage_image_dim` (36 falhas; `fetch_compute_storage_images` só aceita
   `Dim2D`), `maxwell3d_invalid_tic` (12), e o decodificador de vídeo (nvdec/vic, ioctl `0xc0400001`).
2. **Capcom:**
   - compute em `0x0410`: tabela dinâmica de texturas. Handle = `c4[0xB800 + idx*64 + 0x3C] & 0xFFFFF`
     OR sampler em `c2[0x568]`, até 288 entradas. Os bancos diferem, então `pack_handle_pair` não serve.
     Ideia: array de descritores no SPIR-V com índice dinâmico, uma imagem por handle único, textura nula
     para entrada inválida, teto de 1024 (`DESCRIPTOR_MAX_COUNT` do `Vibeden`).
   - fragment em `0x0290` e `0x0030` (`LDG`): ponteiro global vindo de `MOV` de cbuf sob predicado (P0).
3. **Broforce:** achar a primeira divergência dos blocos magenta/verde.
4. `JMX` e `BRX` em compute/geometria/tesselação ainda não têm tabela de saltos anexada
   (`attach_stage_jump_tables` cobre só vertex e fragment).
5. Desenho só de profundidade no modo `exact` é recusado (`maxwell3d_draw_depth_only_exact`); só o modo
   residente foi feito. Amostrar stencil também é recusado (`maxwell3d_tic_stencil_sampling`).
6. Testes novos com prova por sonda para tudo desta branch; atualizar os antigos que esperam os erros que
   deixaram de existir (CC/rounding, BRX, formatos de zeta, `vs_input_missing…`, rejeição do submit inteiro).
7. `clippy` nos crates tocados, um efeito por commit, ferramentas em `docs/tools.md`, remover este arquivo
   e enviar como `work/w31-first-frame`.
8. Agent Mail: revisões #386/#387 (Lote 3C-2) e #389 (`origin/work/config-unbounded`) **não feitas**.
   O 3C-2 mexe nos mesmos trechos (`maxwell_3d_sink.rs`, `maxwell_3d.rs`, `resident_surfaces.rs`): haverá
   conflito com esta branch.

## Testes
Rodada final (16/12/2026): build release ok e `fmt` aplicado. `viberden-hos` (568), `viberden-hw-spec` e
`viberden-host-mem` passam. `viberden-gpu-core` tem 1 falha e `viberden-shader` tem 14. Muitos nomes
indicam testes que esperam recusas que esta branch removeu, mas **nenhuma falha foi analisada**: confira
uma a uma antes de mudar asserção (atenção a `verify_ssbo_hi_reg_…` e `draw_snapshot_propagates_…`).
Não rodados: `viberden-gpu-vk`, `viberden-cli`, `clippy`, `cargo xtask check`. Depois da última limpeza
do código, nenhum jogo foi rodado de novo.

Falhas:
- `frontend::maxwell::cfg::tests::general_cfg_fails_closed_on_invalid_convergence_targets_flags_and_limits`
- `frontend::maxwell::lower::tests::exit_and_kil_flow_test_semantics`
- `frontend::maxwell::lower::tests::fp_rounding_ftz_fmz_cc_fail_closed`
- `frontend::maxwell::lower::tests::unmodeled_bits_fail_closed_and_fsetp_preserves_ordered_vs_unordered`
- `frontend::maxwell::lower::tests::unreachable_dead_bra_pad_after_terminators_is_ignored_while_reachable_fails_closed`
- `frontend::maxwell::lower_fp_ext::tests::fadd32i_fmul32i_ffma32i_variants_and_fail_closed`
- `frontend::maxwell::lower_fp_ext::tests::fset_variants_flags_and_fail_closed`
- `frontend::maxwell::lower_mem::tests::verify_ssbo_hi_reg_iadd_requires_proven_zero_other_operand`
- `frontend::maxwell::lower_stage2::tests::stage2_fail_closed_guards_reject_unmodeled_flags`
- `frontend::maxwell::lower_stage2::tests::stage2_iscadd_iadd32i_lop32i_variants_and_flags`
- `lower_rejects_unsupported_stages_and_unmodeled_flags`
- `maxwell::exec_3d::tests::draw_snapshot_propagates_cull_front_face_stencil_and_color_mask_common`
- `spirv_val_validates_exit_kil_flow_test_and_stage_io_rules`
- `spirv_val_validates_fragment_interpolation_decorations_and_fp_modifier_guards`
- `stage2_rejects_unmodeled_modes_and_direct_emit_lists_entrypoint_vars`

## O que mudou e por quê
- **hos:** relatório do guest no log (`guest_report.rs`), `GetInfo` 20, rotação de prioridade a cada
  10 ms, áudio no ritmo do relógio do guest, usuário pré-selecionado, `InverseDisplay` na fila de
  buffers, leitura de storage até 128 MiB.
- **cpu/host-mem:** atômicos do guest dentro do JIT no modo relaxado (Gungeon: 14 G passos de 65 s para
  26 s), sem `VirtualProtect` por `LDXR` com um só executor, cache de código de 512 MiB.
- **gpu-vk:** busca só os vértices usados; índices de 8 bits; `DirtySurfaceIndex` publica as faixas
  físicas sujas, então uma escrita da GPU fora delas não acorda a thread Vulkan (Capcom ~2× mais passos).
- **gpu-core:** QMD 1.7, upload inline pela classe compute, draw/clear sem zeta.
- **shader:** condition codes (LOP, IADD, ISCADD, FADD/FMUL/FFMA) e flow tests, S2R 28/30/31,
  arredondamento aceito como a referência, `IADD.CC`+`IADD.X` em endereço global, `reg_origin.rs`.
- **cli:** motivo de quadro não exibido no log; janela lenta pula quadros em vez de derrubar a conexão;
  conversão de quadro por linha; poll de controle a cada 2 ms.

- **gpu-vk (última etapa):** operação de GPU que falha perde só a si mesma (`skip_failed`), contada e com
  benchmark inválido; tabela completa de formatos de vértice; atributo sem stream lê `(0,0,0,1)`; desenho
  só de profundidade; zeta `Z16`/`X8Z24`/`V8Z24`; textura `Z24S8`/`S8Z24` pela metade de profundidade;
  textura 2D vista como array e o inverso, tipo incompatível vira textura nula; clear e stencil ignoram a
  metade que o buffer não tem.
- **shader (última etapa):** `jump_table.rs` (BRX: a tabela lida do cbuf entra na chave do shader), handle
  de textura formado por duas palavras do mesmo banco (`handle_word_offsets`).
- **hos (última etapa):** a resposta do `dequeue` atrasa até o buffer sair da tela, no ritmo da tela.

## Ferramentas
- `tools/windows/run_games.py`: roda vários jogos, captura PNGs, gera `sheet.png` e resume os erros.
- `tools/windows/sample_profile.py`: onde a CPU gasta tempo, com símbolos
  (`CARGO_PROFILE_RELEASE_DEBUG=1`).

## Hipóteses já descartadas
- Cache de código do JIT cheio / recompilação em laço: 6 M de instruções distintas compiladas uma vez.
- `gpu_residency=exact` como causa da lentidão do Capcom: mesmo tempo nos dois modos.
- Limite conhecido: todos os núcleos do guest rodam numa thread do host.
