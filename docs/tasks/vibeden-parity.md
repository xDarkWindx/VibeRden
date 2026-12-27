# Referência Vibeden — Fire Emblem: Fortune's Weave (`04007EF01F8AE000`)

Documento vivo de referência gráfica e de desempenho da branch `perf/vibeden-parity` (`git rm` ao encerrar a campanha, conforme `AGENTS.md §2`). Artefatos brutos (logs, CSV, `.etl`, pilhas HTML e PNGs 1080p) ficam **fora do git** em `E:\Temp\perf-parity\vibeden-ref\`.

## 1. Ambiente e configuração capturada

- **Host:** Windows 11 26H2 (`26300.10251`), AMD Ryzen 7 5800X3D (8C/16T), 48 GiB RAM, AMD Radeon RX 9070 XT (16 GiB VRAM, driver `26.11.2` / `2.0.416`, Vulkan `1.4.359`).
- **Build Vibeden de referência:** `vibeden.exe` `dev-bbee42460b-dev` (Release MSVC 1952, DebugInfo Embedded / `vibeden.pdb`, PGO OFF).
- **ROM e save:** `FW-update-131072.nup` (`04007EF01F8AE000`), mesmo save na Praça (`Location Dagsion`, `3/6 Tue 7:21`), mod `60 FPS` ativo (IPS em `main`).
- **Configuração efetiva do Vibeden:** `gpu_accuracy=Low`, `resolution_setup=Res1X`, `use_vsync=Immediate`, `use_asynchronous_shaders=true`, `async_presentation=true`, `accelerate_astc=Gpu`, `astc_recompression=Uncompressed`, `force_max_clock=true`, `scaling_filter=ScaleForce`, `anti_aliasing=Smaa`, `max_anisotropy=X16`, `memory_layout_mode=Memory_12Gb`, cache de shaders aquecido (`780` registros na Captura 1, `929` na Captura 2).
- **Políticas L4 efetivas relevantes (`[Policy] effective`, todas `default`):** `render_thread=on`, `gpu_thread_placement=pin` (`front=0xc`, `back=0x30`, `render=0xc0`, `guest=0xff03`), `native_read_back=trap-early`, `native_acquire_fences=idle`, `acquire_equal=latched`, `acquire_answer=noted`, `gpu_written_lists=indirect`, `held_write_answer=mirror`, `cpu_write_buffer_notice=self`, `cpu_write_texture_notice=map`, `guest_read_protection=owner`, `uniform_keep_reuse=pool`, `posted_blit=on`, `posted_buffer_ops=on`, `posted_fence=on`, `handle_table_read=staged`, `read_landing=batch`, `vk_pipeline_cache=auto` (driver AMD), `inline_upload_defer=caches`.

---

## 2. Captura 1 — Logs no nível `medio` + Screenshots 1080p

- **Comando:** `vibeden.ps1 run -Profile medio -Game FW-update-131072.nup -DebugServer` (`EDEN_BACK_THREAD_STATS=2`), rota automatizada Título → Continue → Praça + 40 s parado.
- **Saídas locais:** `E:\Temp\perf-parity\vibeden-ref\capture1-medio\` (`20261220-092907_Main_medio_bbee424.txt`, `.info`, `.frametimes1.csv`, `title.png`, `plaza.png`, `plaza_end.png`).

### Métricas medidas (`perf_report.py`)

| Cena / Janela | Quadros | FPS médio | Frame médio | Mediana | p95 | `>40 ms/min` | `1% low` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Título** (janela `#3`, `15..19 s`) | 237 | **59,0 FPS** | 16,9 ms | 16,6 ms | — | — | 22,6 FPS |
| **Praça trecho automático** (`27,6..115,6 s`, inclui compilação de 95 PSOs) | 4.711 | **53,5 FPS** | 18,7 ms | — | — | 31/min (46) | 11,3 FPS |
| **Praça estacionária** (`64..116 s`, 13 relatórios, pós-compilação) | 3.084 | **59,33 FPS** | **16,9 ms** | **16,4 ms** | **20,6 ms** | **0/min (0)** | **44,8 FPS** |

### Orçamento de threads e contadores na Praça estacionária (`64..116 s` / Relatório `#24`)

- **Draws por quadro:** **3.737** (`2` lent em `GPUBack`, **3.736** postados para `GPURender` — **99,95%** descarregados da Back thread).
- **Coalescência de instâncias (`Draw ends D4`):** `660.882` instâncias/s absorvidas no front (`33.579` deferred draws/s = **20,68 instâncias/draw**).
- **Back busy por draw (lent + posted, inclui compute/macros/esperas):** **4,07 µs/draw** (sd `0,6%`).
- **Compute:** `12.102` dispatches/s (~`204/quadro`), consumindo apenas **`7,4%`** da `GPUBack` (~`1,25 ms/quadro`).
- **VRAM:** `9.351 MiB` estáveis de `15.419 MiB` (`texture cache = 9.350 MiB`, `3` imagens criadas/deletadas por segundo).
- **Threads (mais ocupada de cada grupo, `%` da janela e trabalho por quadro):**
  - `Game CPU`: `69,9%` (**11,8 ms/f**)
  - `GPU Front`: `63,9%` + `0,0%` spin (**10,8 ms/f**) — `0` split drains/s (`0 µs/s`); `114.304` publishes/s (`169,6` words/publish)
  - `GPU Back`: `87,8%` + `4,7%` spin (**14,8 ms/f**) — **gargalo final da cena**
  - `GPU Render`: `52,9%` + `30,2%` spin (**8,9 ms/f** de trabalho real)
  - `Vulkan Worker`: `48,0%` (**8,1 ms/f**)
  - `GPU Fence`: `0,7%` (**0,1 ms/f**)
- **Spans de draw (% do tempo de parede no Relatório `#24`):**
  - Em **`E` (`GPUBack`)**: `stage buffers 15,0%`, `buffers 9,9%`, `compute 7,4%`, `post entry 6,7%`, `capture handles 3,2%`, `lock wait 2,1%`, `storage bind 1,6%`, `clear 0,9%`, `composite 0,6%`, `setup 0,6%`, `post configure 0,5%`, `bind stage 0,3%`, `inline upload 0,2%`.
  - Em **`R` (`GPURender`)**: `push images 14,1%`, `post configure 9,2%`, `tail 6,8%`, `resolve 6,4%`, `handles 5,4%`, `desc record 2,5%`, `setup 2,2%`, `post entry 1,9%`, `query prepare 0,7%`, `lock wait 0,4%`, `desc compare 0,3%`.
- **Taxas de acerto dos caminhos rápidos (Relatório `#24`):**
  - `NativeMacroHle`: **94,5%** hits (`236,2M` hits vs `13,85M` unmatched).
  - `CbEqualSkip`: **56,5%** das escritas de CB puladas como idênticas (`237,4 MiB` economizados).
  - `UniformKeep` pool: `38,44M` same-tick hits + `731k` cross-tick hits; `NativeRootTables`: `1,50M` hits vs `214` misses (**99,99%**).
  - `GeometryBindMemo`: **85,8%** bindings mantidos (`376,6k/s` vs `62,5k/s`); **99,74%** buffer syncs pulados (`588,2k/s` vs `1,56k/s`); **99,57%** storage syncs pulados (`170,1k/s` vs `730/s`).
  - `QMD inline`: **91,2%** (`22,55k/s` vs `2,19k/s`).
  - `OnCPUWrite` cache locks: `2,64M/s` slow writes filtrados por `StoreMemo` + `self`/`map` para apenas **`9.484/s`** locks em `123` páginas distintas (`5,98 ms/s` = **0,1 ms/f**).

---

## 3. Captura 2 — WPR separada (perfil `play`, sem overhead de stats)

- **Execução:** `vibeden.ps1 run -Profile play -Game FW-update-131072.nup -DebugServer` (sem `EDEN_BACK_THREAD_STATS`), 15 s de estabilização na Praça (`59,04 FPS` pré-WPR) → `\WPR-Start` (`wpr -start CPU -filemode`) → 20 s parado → `\WPR-Stop`.
- **Saídas locais:** `E:\Temp\perf-parity\vibeden-ref\capture2-wpr\` (`vibeden_fe_plaza.etl` de `817 MiB`, `25,75 s`, `1.361` quadros / `~53,13 FPS` sob rastreio de kernel, `etl_ledger_per_{sec,frame}.txt`, `xperf_profile_by_thread.txt`, `stack_*.html`, `wpr_threads_summary.txt`, `plaza_post_wpr.png`).

### `etl_ledger.py` — CPU e cadeia de espera por quadro (`1.368` quadros em `25,75 s`)

| Thread | CPU % | CPU/quadro | Espera/quadro | Esperas/q | Principal despertador (`ms/q`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `GPUBack` (`3628`) | **86,3%** | **16,25 ms** | 2,57 ms | 3,3 | `GPU` (`2,50 ms`, quase toda enquanto `GPU` espera `CPUCore_3`: `2,37 ms`); `GPURender` só `0,01 ms` |
| `GPURender` (`29748`) | **76,2%** | **14,34 ms** | 4,48 ms | 2,4 | `GPUBack` (`4,48 ms`, 100% alimentado pelo ring de `GPUBack`) |
| `CPUCore_0` (`29800`) | **72,9%** | **13,73 ms** | 5,05 ms | 67,2 | Kernel/guest scheduler |
| `GPU` Front (`10312`) | **64,1%** | **12,06 ms** | 6,75 ms | 3,5 | `CPUCore_3` (`2,86 ms`), `GPUBack` (`2,79 ms`), `VSyncThread` (`0,61 ms`), `CPUCore_0` (`0,46 ms`) |
| `VulkanWorker` (`9280`) | **50,7%** | **9,55 ms** | 9,25 ms | 96,0 | Fila de comandos Vulkan / driver AMD |
| `CPUCore_1..4` | 32–35% | 6,1–6,6 ms | — | — | `CPUCore_5`: `12,6%` (`2,37 ms`); `HostTiming`: `26,2%` (`4,94 ms`) |
| `VulkanPresent` / `GPUFence` | 1,4% / 1,1% | 0,27 / 0,20 ms | ~18,6 ms | 1,6 / 7,1 | Desacoplados fora do caminho crítico |

### Perfil amostrado simbolizado (`xperf -symbols`, `vibeden.pdb`)

- **Por módulo no processo `vibeden.exe`:** `vibeden.exe` **46,1%**, JIT guest (`Unknown` em `CPUCore_*`) **26,8%**, `ntoskrnl.exe` **11,3%**, `amdvlk64.dll` **7,8%**, `vcruntime140.dll` (`memcpy`) **3,7%**, `ntdll.dll` **1,7%**, `amdkmdag.sys` **1,0%**.
- **Top funções por thread (`xperf -a stack -event Profile`):**
  - **`GPUBack` (`86,3%`):** `BackLoopImpl` (`99,8%` inc / `7,2%` self) → `Maxwell3D::CallMethod` (`69,9%`) → `DrawManager::ProcessDraw` (`52,9%`) → `RasterizerVulkan::TryPostDraw` (`51,7%` inc / `3,5%` self) → `GraphicsPipeline::ConfigureEHalf` (`16,9%`) → `BufferCache::BindHostStageBuffers` (`15,6%`) / `BindHostGraphicsUniformBuffers` (`10,7%`, self `BindGraphicsUniformBuffer 2,3%`, `RenderView::Pack 1,9%`, `BindHostGraphicsUniformBuffer 1,9%`, `ApplyQuietMacroWrites 1,6%`, `ViewFeed::FillStages 1,6%`).
  - **`GPU` Front (`64,1%`):** `DmaPusher::ProcessCommandsImpl` (`83,8%` inc / `7,7%` self) → `Maxwell3D::FrontRunMacro` (`46,8%` inc / `6,2%` self), `FrontCallMultiMethod` (`39,6%`), `FrontWrite` (`34,3%` inc / `16,8%` self), `DmaPusher::CallMethod` (`31,3%` inc / `6,5%` self), `FrontRunOnBack` (`4,6%` self), `GpuSplit::BatchWrite/Reserve/Commit` (`11,2%` self somados).
  - **`GPURender` (`76,2%`):** `RasterizerVulkan::PlayDraw` (`76,0%` inc / `1,9%` self) → `GraphicsPipeline::ConfigureSplitImpl` (`54,6%` em duas instâncias) → `PushImageDescriptors` (`20,1%`); spin/wait `WaitForPacket` + `MonitorWaitU64Change` (`18,0%` self); `vcruntime140.dll` memcpy (`15,1%` self); `TextureCache::PrepareImage` (`2,7%` self), `DescriptorTable::ReadIfChanged` (`1,9%` self), `UpdateVertexInput` (`1,6%` self), `VertexBuffersExt` (`1,5%` self).
  - **`VulkanWorker` (`50,7%`):** `Scheduler::WorkerThread` (`97,4%`) → `GraphicsPipeline::ConfigureDraw` lambda (`40,8%` inc), `DrawDirect` lambda (`15,4%` inc), driver `amdvlk64.dll` (~`30%+` inc / top 6 funções self exclusivas = `25,8%`).
  - **`CPUCore_0` (`72,9%`):** código JIT guest `71,5%` self (`82,9%` inc), `Kernel::Svc::Call` `8,1%` inc, `Memory::Impl::Write` `6,7%` inc (`HandleRasterizerWriteFast` `0,9%` self, `GPUDirtyMemoryManager::CollectOne` `0,6%` self).

---

## 4. Comparação direta: VibeRden (`b6de58f` → `91535a1`) vs. Vibeden (`bbee42460b`) na Praça

| Dimensão | VibeRden `b6de58f` (início) | VibeRden `91535a1` (pré-P16, `multicore`) | Vibeden `bbee42460b` (`Low` + `render_thread=on`) | Gap atual |
| --- | --- | --- | --- | --- |
| **FPS estacionário na Praça (limpo)** | `11,1 FPS` (~`88 ms/f`) | **`23,69 FPS`** (`42,21 ms/f`; `21,74 FPS` com profiler ON) | **`59,33 FPS`** (`16,9 ms/f`, `1% low 44,8 FPS`) | **2,50×** (`-25,3 ms/f`) |
| **Arquitetura de threads GPU** | 2 threads (`Puller` + `VulkanWorker`) | 2 threads (`Puller` duty **`94,1%`**, `vk_wait = 0,0 ms`) + `VulkanWorker` | 4 estágios paralelos (`Front` ∥ `Back` ∥ `Render` ∥ `Worker`) | `Front` e `Back` ainda serializam no `Puller` (`~11,5 + ~21,5 ms`) |
| **Custo de Front (`3f`, pushbuffer + MME)** | ~`16,5 ms/f` | **`4,16–4,29 µs/draw`** (~`11,5 ms/f` limpo) | `10,8 ms/f` em thread própria | Quase empatado; precisa sair do caminho serial do `Back` (P16) |
| **Custo de Back 3D + Compute + 2D (`3o+cp+2d`)** | ~`44,5 ms/f` (`36,0` 3D + `8,5` cp) | **`8,89 µs/draw`** (`7,03` 3o + `1,52` cp + `0,34` 2d; ~`21–22 ms/f` limpo) | `14,8 ms/f` em `GPUBack` (`4,07 µs/draw`) | **Atingiu a janela de disparo `20–23 ms` do P16** |
| **Texturas no Back (`vk.tex`)** | `2,45 µs/draw` (`7dce975`) | **`0,73 µs/draw`** (`-70,3%`, `pr_h/d = 0,93`) | `~1,0 µs/draw` distribuído em `Back` + `Render` | `StageTexBankMemo` resolvido para texturas >64 páginas |
| **Lado Vulkan (`VulkanWorker`)** | ~`18,5 ms/f` CPU | **`4,61 µs/draw`** (~`12,5–14,5 ms/f` paralelo; `55%` core) | `8,9 ms` (`GPURender`) + `8,1 ms` (`VulkanWorker`) = `17,0 ms` | Já paralelo; só vira teto perto de `50–60 FPS` |
| **Paridade visual (Praça)** | Divergências de céu/árvores | **100% validada** (`plaza_f1424.png` = `vibeden_plaza.png`, `0` mismatches) | Oráculo | **0 divergências** |

---

## 5. Referência gráfica — Divergências visuais reais (Praça, `Tue 7:21–7:23`)

Comparação visual direta entre `capture1-medio/plaza.png` (Vibeden, `Tue 7:21`) e `m12d3b_plaza/plaza_f1420.png` (VibeRden `b6de58f`, `Tue 7:23`) no mesmo ângulo de câmera e mesmo ponto do save:

1. **Iluminação global / exposição / céu muito escuros no VibeRden (RESOLVIDO):**
   - *Sintoma original:* queda exata de `22,25x` (`+4,49 EV`, `EV100 = 18,89` vs `14,40` no Vibeden) no target de auto-exposição `3x1 R16_FLOAT` (`VR eid 38851` vs `VB eid 12636`).
   - *Causas raiz (todas no frontend Ampere do `viberden-shader`):*
     1. Falta de particionamento Wave64 (`subgroup_size > 32`, RX 9070 XT) em `S2R SR_LANEID`, `REDUX`, `R2UR`, `MATCH`, `SHFL` (+ `clamp`/`seg_mask`/`in_range`), `ISBERD`, `MOVM` e `LDSM` (`lower_io.rs`, `lower_mem.rs`), fazendo o histograma `cs_38572` perder metade das warps (`12800` vs `25600`) e corrompendo reduções de warp.
     2. `ISETP.EX` / `UISETP.EX` (`lower_int.rs`) ignorava o bit `.EX` (bit 72) e o predicado da palavra baixa (bits 68..71), quebrando todas as comparações inteiras de 64 bits dos percentis no redutor `cs_38572`/`cs_38851`.
     3. `IMAD.HI` (`0x027`) somava apenas `c_lo` em vez do operando 64-bit `c_lo:c_hi` com carry da palavra baixa + carry-out, e `IMAD.WIDE` (`0x025`/`0x0A5`) descartava o predicado de carry-out (`bits(81, 3)`), corrompendo a divisão inteira 64-bit por Newton-Raphson do redutor `cs_38851`.
2. **Árvores e faixas ausentes na Praça no VibeRden (RESOLVIDO):**
   - *Sintoma original:* todas as 6 árvores do primeiro plano e faixas entre colunas sumiam (174 draws do G-Buffer com `firstInstance > 0`, ex. `VR eid 33943` vs `VB eid 10873`, deslocadas de `w=14.9..45.5` para `w=153..161`).
   - *Causa raiz:* `SysVal::InstanceIndex` (`ALD 0x2F8`) emitia `BuiltIn InstanceIndex` puro em vez de `BuiltIn InstanceIndex - BuiltIn BaseInstance` (`emit_io.rs`, `emit.rs`, `ops.rs`, `types.rs`), somando `firstInstance` em dobro com o `base_instance` de `CB0`; habilitado `VkPhysicalDeviceVulkan11Features::shader_draw_parameters` em `context.rs`.
3. **Validação pós-correção e pré-P16 (paridade visual 100% em `exact` e `fast`):**
   - `vfix3_exact_plaza` (`exact`, `dynarmic`), `vfix3_fast_plaza` (`fast`, `dynarmic-fast`) e `p15_visual_plaza` (`91535a1`, `fast` + `cpu_threading=multicore`, `plaza_f1424.png` + `title.png`): exposição diurna, céu azul, sombras, 6 árvores de primeiro plano, faixas e HUD idênticos ao oráculo Vibeden; `svc_breaks=0`, `gpu_device_errors=0`, `ssbo_alias_rejects=0`, `verify_mismatches=0`.
   - Regressão Switch 1 (Maxwell): Broforce 200f (`exact`, `dynarmic`) `EXIT=0`, `0` erros/mismatches; `dk_probe.nro` (`4,14M` draws) e `amberlith-1.31.0.nro` validados em `91535a1`.

---

## 6. Evolução Pré-P16 (`7dce975` → `91535a1`) e Homebrews

### Rodada P15 na Praça do FE (`cpu_threading=multicore`, `--perf-preset fast`, `--cpu dynarmic-fast`)

| Marco | Commit | Mudança principal | FPS (profiler ON) | Métrica-chave |
| --- | --- | --- | ---: | --- |
| P15c | `7dce975` | Handle reads em pilha + snapshots ordenados | `18,51` | `vk.tex = 2,45`, `duty = 84,6%`, `vk_wait = 143 ms` |
| P15d-1 | `3abfd1b` | Restaura `DirtySsboIndex` em erro de readback | — | Correção de coerência |
| P15d-2 | `0e4ec4b` | Recicla `Arc` de `CbufReadCache` e `LastDrawPreambleCache` | `19,15` | `RtlSizeHeap 4,0% → 2,9%` |
| P15d-3 | `b20f61a` | `GeometryBindMemo`, `stream_attr_ends`, O(1) geom epochs | `19,0+` | `vk.gm 0,767 → 0,689 µs/draw` |
| P15e-1 | `a39ede0` | Desacopla `StageTexBankMemo` do teto de 64 pág. e RTs limpos | `19,91` | `vk.tex 2,05 → 1,17 µs/draw (-43%)` |
| P15g | `6965b6a` | Aterrissagem assíncrona de SSBO (`EndSubmitEagerLand`) | `20,32–20,66` | `Puller duty 84,6% → 94,4%`, `vk_wait → 0,0 ms` |
| P15e-2 | `2e550ef` | Cooldown por página quente de SSBO (`page_rewatch=learned`) | `21,84` | `cb_protected 574k → 274k (-52%)`, `cb_marked 405 → 111` |
| P15f | `dc2b8f2` | Lote `PendingCbufWrite` (64 runs) + `LazyFlushMacroBus` + batch inline | `20,85`* | `cb_protected → 244k (-11%)`, `3f 4,18 → 4,15 µs/draw` |
| P15e-3 | `91535a1` | `StageTexBankMemo` revalida >64 pág. via `content_stamps` + `tex_armed` | **`21,74`** | **`vk.tex → 0,73 µs/draw (-70%)`**, **`3o → 7,03 µs/draw`**, `pr_h/d → 0,93` |
| **Limpo** | **`91535a1`** | **Sem `--stats perf` e sem `sample_profile.py` (241 quadros)** | **`23,69 FPS`** | **`42,21 ms/f`**, `svc_breaks=0`, `verify_mismatches=0` |

*\*Na corrida P15f, uma variação de alocação multicore colocou textura >64 páginas na mesma região de 2 MiB que um CB dinâmico (`vk.tex = 1,50`), o que revelou exatamente o defeito corrigido de raiz em P15e-3.*
*(Experimentos descartados sem ganho, não commitados: `P15d-3b` com `RegionEpochs::Many(Arc)` + `recent_arenas` regrediu `vk.gm` de `0,764 → 0,808 µs/draw` por refcount atômico e scan linear.)*

### Homebrews em `91535a1`

- **`dk_probe.nro`** (`4.140.000` draws, `37,26M` palavras de CB, `fast`): **`8,40 s`** total / **`7,86 s`** `gpfifo` = **`1,900 µs/draw`** (**`526,4k draws/s`**, `-19,2%` vs `p14b` `2,352 µs/draw` e **`5,8×`** vs baseline `11,03 µs/draw`); em `10.000 draws/quadro`, `isolated cpu+gpu frame = 16,66 ms` (**60 FPS cravados**), `vk_wait = 0,4 ms`, `0` erros/mismatches.
- **`amberlith-1.31.0.nro`** (Switch 1 Maxwell, 46 suítes, `fast`): **zero regressões** (contagens idênticas à baseline `amberlith_sw1` em todas as 46 suítes: `21.901` submits, `67.400` draws, `9.072` DMAs, `130` computes); `gpfifo` caiu de `7.655,6 ms → 5.699,6 ms` (**`-25,5%`**), `wwait` caiu de `588,8 ms → 7,7 ms` (**`-98,7%`**) e `vk_land` de `3.922,1 ms → 3.269,3 ms` (**`-16,6%`**).

### Marco P15h — Compatibilidade e Validação Multijogo Pré-P16 (`2c19655..d37179a`)

Correções de causa raiz entregues antes do P16 (zero `if` por jogo, zero *quickfix*):
- **P15h-1..3 (`2c19655..fe76dc0`):** commit de uploads de texturas residentes antes de falhas de validação + reset em erro do worker (`2c19655`), `ISET.CC`/`ISET.X`/`ISETP.X` 64-bit (`ec215c7`), e topologias `TriangleFan`/`Polygon`/`Quads`/`QuadStrip`/`LineLoop` (`fe76dc0`).
- **GUI Performance Lab oculto (`bfdbc89`):** aba secreta na GUI (`Ctrl+Shift+P` ou 5 cliques em `"Emulação, Chaves e Debug Server"`) para habilitar `dynarmic-fast`, preset `fast`, `cpu_threading=multicore` e demais políticas não-default sem poluir o fluxo padrão.
- **Defaults Maxwell, display VI e HOS (`ec7b120..a7cc013`, `7bfa2dd`, `48027b0`, `4ed12fd`):** defaults power-on de color mask/depth func/viewport (`ec7b120`), alpha opaco no scanout VI e screenshots (`94cf7da`), `ldr:ro` `LoadModule`/`UnloadModule` com mapeamento `AliasCode` (`df665b6`), arquivos de sistema `NgWord1`/`NgWord2` em `fsp-srv` cmd 202 (`a7cc013`), `nim:eca`/`ntc` offline (`7bfa2dd`), fallback CAS por hardware para exclusives fastmem no `dynarmic` + `host-mem` (`48027b0`) e fallback para `SessionCoherenceGate` em churn de epoch de leitura (`4ed12fd`).
- **Shader Maxwell (`946c9df`, `4c12671`, `954b190`, `3b080b5`, `6e32c56`, `10f8301`):** `DenormFlushToZero 32` nativo para shaders FTZ (`946c9df`), `NMin`/`NMax` para `FMin`/`FMax`/`.SAT` (`4c12671`), estruturação de CFGs redutíveis preservando barreiras em fluxo uniforme (`954b190`), larguras inteiras 64-bit/F64 e CC em `I2F`/`F2F`/`F2I` (`3b080b5`), `IPA` de `Layer`/`ViewportIndex`/`PrimitiveId` em fragment (`6e32c56`), e decorações SPIR-V `TransformFeedback`/`Xfb` (`10f8301`).
- **Vulkan / Maxwell 3D & Compute (`18ed0a2`, `add0969`, `1305d70`, `9bd936a`, `2a8dc38`, `62bfecd`, `c9536e6`, `8caad40`, `79932ed..85b37f9`, `8c4618a..faf4b2b`, `b40fc0e`, `d37179a`):**
  - TIC não mapeado como textura nula (`18ed0a2`), validação de páginas armadas RO / fronteira de submit sob fastmem (`add0969`), despejo de texturas residentes vinculadas + contabilização VRAM GPU-ASTC (`1305d70`), `VK_EXT_depth_bias_control` em D24 emulado + fallback `EarlyZPreserved` (`9bd936a`, `2a8dc38`), ordenação de updates SSBO/geom antes de checagens falíveis e proteção contra auto-evicção (`62bfecd`, `c9536e6`).
  - Estágios opcionais `TCS`/`TES`/`GS` ponta a ponta (`8caad40`), TIC esparso com zero-fill (`79932ed`), `Buffer1D` storage texel buffer e coords não-normalizadas em compute (`e86902b`, `66e79b8`), `tile_width_in_gobs != 0` (`40a1530`), `Texture1DBuffer` via `UNIFORM_TEXEL_BUFFER` (`4408a7f`), redução Min/Max em TSC (`7e6aafe`), 54 formatos `MaxwellRtFormat` no Fermi2D (`931f0bf`), `CLEAR_SURFACE` por camada para arrays 2D e volumes 3D (`2661e5b`), MRT esparso via anexos nulos (`06cab5d`), draws sem fragment shader (`ac5442f`), `shaderOutputViewportIndex`/`Layer` (`88bcc73`), amostragem de stencil (`00c41a3`) e elisão de slots RT não graváveis por `fragment_store_mask` (`85b37f9`).
  - **Transform Feedback (stream-out) Maxwell 3D completo (`8c4618a`, `10f8301`, `33acc7a`, `faf4b2b`):** captura dos registradores `TRANSFORM_FEEDBACK_*`/`STREAM_OUT_LAYOUT`, extensão `VK_EXT_transform_feedback`, execução em `execute_resident_draw_inner`/`execute_draw_fused` e write-back para a RAM do guest (desbloqueou 100% da renderização de personagens 3D skinned em *Pokémon Legends: Z-A*).
  - **Restauração de desempenho pós-P15h (`b40fc0e`, `d37179a`):** classificação exata de `is_volume` por `TILE_MODE.dim_control` + clear assíncrono em `block_depth_log2 == 0` (`b40fc0e`), eliminação de alocações `Arc::from([])` por draw em `CbufReadCache` e elevação do limiar de RO-arming de CBs (`>= 4096 B`, `>= 120` submits limpos + latch `arm_blocked`, `d37179a`).

Validação final pré-P16 em `faf4b2b..d37179a` (`--cpu dynarmic-fast --perf-preset fast --policy cpu_threading=multicore`, RX 9070 XT, `svc_breaks=0`, `unmapped_faults=0`, `oom_alloc_failures=0`, `gpu_device_errors=0`, `verify_mismatches=0` em todos os 11 títulos):

| Jogo | Frames / Draws validados | Saúde (`breaks`/`faults`/`gpu_err`/`mism`) | Visual / estado validado |
| --- | --- | :---: | --- |
| **Fire Emblem: Fortune's Weave** (Praça, headless limpo) | `1.465` f / `1,89M` draws (`22,47 FPS` c/ SMB em paralelo; `12,97 µs/draw`, `rej=cap:12`, `sub-flush=0`) | `0 / 0 / 0 / 0` | Paridade visual 100% (`plaza_f1384.png` = oráculo Vibeden); `dk_probe.nro` em `8,45 s` |
| **Pokémon Legends: Z-A** | `920` f / `145.986` draws (`pkmn_za_v5c`) | `0 / 0 / 0 / 0` | Personagem 3D skinned perfeito (Appearance, Confirm, Hair Color, Looks) via Transform Feedback |
| **Dragon Quest XI S + v1.0.4** | `244` f / `1.353` draws (título/prólogo 3D validado em `d91c1a4`) | `0 / 0 / 0 / 0` | Boot, loading e cena 3D limpos |
| **Ori and the Blind Forest DE** | `224` f / `1.722` draws | `0 / 0 / 0 / 0` | Loading com espírito central idêntico ao Vibeden; `TCS`/`TES`/`GS` resolvido |
| **Kirby's Dream Buffet** | `512` f / `2.186` draws (`multicore`); `820` f / `36k` draws (Title/UI recheck `d37179a`) | `0 / 0 / 0 / 0` | Tela título/UI `nw::lyt` nítida sem UBO obsoleto (`hub_f650.png`); vídeo de abertura segue escuro até `nvhost-nvdec` |
| **Shovel Knight Dig** | `720` f / `7.662` draws | `0 / 0 / 0 / 0` | Tela título com céu azul-escuro idêntico ao Vibeden (`94cf7da`) |
| **Rune Factory 3 Special** | `817` f / `16.395` draws | `0 / 0 / 0 / 0` | Intro e transição limpas (`ldr:ro` + `NgWord1/2` resolveram `svc_break 1-33`) |
| **Sonic Mania** | `701` f / `701` draws | `0 / 0 / 0 / 0` | Logo/intro nítidos (`ec7b120` resolveu tela vermelha) |
| **Enter the Gungeon** | `16` f / `111` draws | `0 / 0 / 0 / 0` | `0` erros de `depth_bias` D24 (`9bd936a`, `2a8dc38`) e VRAM controlada (`1305d70`) |
| **Dead Cells** | `328` f / `17.049` draws | `0 / 0 / 0 / 0` | Tela título perfeita |
| **Broforce** | `432` f / `1.444` draws | `0 / 0 / 0 / 0` | Intro/título pixel-art nítido |

---

## 7. Estudo de Dependências e Contrato do P16 (`GPUFront ∥ GPUBack`)

Com `GPUBack` (`3o + cp + 2d`) já em **`~21–22 ms/f`** (limpo) e `GPUFront` (`3f + fe`) em **`~11,5 ms/f`**, o critério de entrada no P16 (`20–23 ms` no Back) foi atingido. Antes da implementação, o contrato abaixo fixa fronteiras, posse e dependências medidas na Praça (`~2.653 draws/f`, `178,6 computes/f`, `50,1 clears/f`, `16,7 blits2d/f`, `20.834 cb_u words/f`, `73,5 i2m/f`, `5,8 submits/f`):

1. **Posse do estado Maxwell (`GPUFront`) vs. recursos (`GPUBack`):**
   - `GPUFront` (`MaxwellChannelExecutor`: `Puller`, `Maxwell3dEngine`, `Fermi2dEngine`, `MaxwellComputeEngine` regs, `TuringMmeSharedContext`) é dono exclusivo dos registradores, Data RAM de MME64 e decodificação de pushbuffer.
   - `GPUBack` (`VkMaxwell3dSink`, `TextureDecodeCache`, `GeomBufferCache`, `SsboContentCache`, `CbufReadCache`, `DirtySurfaceIndex`, `DirtySsboIndex`, `HostMemoryGuard` writer) é dono exclusivo de caches, coerência e resolução de recursos. `VulkanWorker` nunca lê caches nem RAM do guest.
2. **Pacotes `FrontOp` no anel SPSC `Front → Back` (por valor, reciclando alocações):**
   - `Draw { state: Box<Maxwell3dDrawState>, kind, state_epoch }` (reciclado via free-list SPSC `Back → Front`, aproveitando `draw_state_pool` já existente em `engine_3d.rs:4554`; passo seguinte opcional: separar parte estática em `Arc<DrawStaticState>` quando `draw_state_gen` não muda).
   - `ClearSurface`, `Blit2d`, `ComputeQmd { qmd_va, inline_qmd, ... }`, `InlineCbufBatch { runs, bytes }` (buffer `Vec<u8>` reciclado), `I2mUpload`, `DmaCopy`, `DmaClear`, `Barrier`, `SemaphoreRelease` / `QueryReport`, `SyncpointIncrement`, `SubmitEnd`, `SyncBarrier { work_seq, reply }`.
3. **Ordem das escritas inline (`cb_u` = 20,8k words/f, ~83 KiB/f):**
   - **`GPUFront` não escreve `PendingCbufWrite` direto em `HostMemory`**, pois sobrescreveria CBs de draws ainda na fila `Front → Back`.
   - `GPUFront` envia `InlineCbufBatch` no próprio anel SPSC `Front → Back` (~`5 MB/s` a 60 FPS); `GPUBack` executa `write_gpu_batch` na ordem exata do stream imediatamente antes do draw seguinte. Elimina race de `write_epoch`/`HostMemory::lock_gate()` entre `Front` e `Back`.
4. **Proteção contra sobrescrita pela CPU do guest:**
   - Todo `SyncpointIncrement`, `SemaphoreRelease`, `DmaQueryReport`, `SemaphoreReport` e `record_async_submit_outcome` só é publicado ao guest CPU quando processado pelo **`GPUBack`** (após os draws/computes anteriores terem capturado/protegido seus dados). Assim a CPU do guest nunca reusa um buffer antes do `Back` consumi-lo.
5. **Dependências de memória produzida pela GPU e macros que leem RAM (pontos de sincronização `Front → Back`):**
   - **`ConditionalRender` (`engine_3d.rs:3033`) e MME64 DMA `op 7` (`mme_turing.rs:1493`):** únicos pontos no motor 3D que chamam `bus.read_gpu`. `Front` consulta lock-free a bbox/ranges de `pending_gpu_writes` + `DirtySsboIndex` + `DirtySurfaceIndex`; só espera `Back` (`up_to: WorkSeq`) se houver sobreposição. Caso contrário, lê direto sem sincronizar.
   - **`SemaphoreAction::Acquire` (`exec.rs:1759, 2023, 2595`):** se o valor já satisfizer em RAM e não houver `SemaphoreRelease` pendente em voo para o mesmo endereço, passa sem stall; se pendente, sincroniza `up_to: WorkSeq` ou estaciona (`ParkedWork`).
   - **`ComputeDispatch` (`178,6/f`):** `Front` envia apenas o `qmd_va` (ou QMD inline) para `GPUBack` ler e decodificar, evitando 100% dos stalls de QMD escrito por compute anterior no `Front`.
   - **`PullerMsg::Drain` / `wait_and_land`:** pós-P15g, o SSBO quente da Praça aterrissa assincronamente na aposentadoria da fence (`read_lands ≈ 0/f` em steady-state).
   - **Teto de sobreposição esperado em steady-state na Praça:** `0` a `<1` stall `Front → Back` por quadro; tempo de quadro limitado por `max(Front ~11,5 ms, Back ~21,5 ms, Worker ~14,5 ms) + fila/ociosidade` ≈ **`22–26 ms/f` (~`35–42 FPS`)** na primeira entrega do P16.
6. **Comparação determinística `exact` vs. `split`:**
   - `gpu_threading=exact` mantém a execução síncrona na mesma thread (chamada direta do mesmo consumidor `Back`, zero fila) como oráculo inalterado.
   - `gpu_threading=split` liga o anel SPSC `Front → Back` entre exatamente o mesmo produtor e o mesmo consumidor; validação obrigatória por replay de `.vrtrace` (`exact` vs. `split`, incluindo atrasos artificiais no consumidor para testar ordem de efeitos, `docs/architecture.md §5`), `verify_mismatches=0` e paridade visual na Praça.

---

## 8. Rodada pós-P16: alvo, medidas e gargalo atual (`85346907`)

- **Alvo:** 20% acima do Vibeden na Praça. O teto real do Vibeden, sem limitador e com o mod `60 FPS`, é **`60,2 FPS`**; logo **`≥ 72 FPS`** (`13,9 ms/f` em **cada** thread). Nos dois emuladores: mod `60 FPS` ligado, sem LTO, SSE2 genérico (`MSVC /O2` e `release` padrão do cargo).
- **Como medir:** Praça headless com `--policy gpu_front_back=on` (a política padrão roda tudo no `viberden-gpu-puller`; medida sem ela não vale para o P16). O ruído do FPS entre rodadas é de `±5%`: para ganho pequeno, comparar CPU por thread e por quadro (`GetThreadTimes`).
- **Medidas exploratórias (árvore `-dirty`, não servem como A/B de promoção):**

| Praça | Vibeden | VibeRden `85346907` |
| --- | ---: | ---: |
| Mod `60 FPS` | `60,2 FPS` | **`32,0 FPS`** (8 rodadas, `30,3–33,6`) |
| Mod `120 FPS` (cópia local) | `55,3 FPS` | `33,5 FPS` (1 rodada) |
| Back | `14,8 ms/f` | `23–27 ms/f` |
| Render + VulkanWorker | `17,0 ms/f` em 2 threads | `~19 ms/f` em 1 thread |
| Front | `10,8 ms/f` | `10,5–13 ms/f` |
| Núcleo 0 do guest | `11,8 ms/f` | `17–20 ms/f` |

- O mod não limita nenhum dos dois: com `120`, a `GPUBack` do Vibeden fica `87–88%` ocupada e o quadro não encurta.
- **Gargalo:** o `Back` custa `~1,8×` o do Vibeden, com perfil espalhado. Blocos maiores: draws `~59%` (cbufs `~16%`, com `~450` comparações por submit de bytes que não mudaram) e **compute `~20%` (`~5 ms/f` para `~200` dispatches, contra `~1,25 ms/f` no Vibeden)**, a maior desproporção. O caminho já tem os atalhos óbvios; o que sobra é remarcar páginas e comparar bytes de SSBO. Baratear só o `Back` não basta (§9).
- **Testado e descartado (nada commitado):** ver `docs/status.md` §4.

---

## 9. Dividir o `Back`: teto medido e plano

Contrato: `docs/architecture.md` §5.4. Teto medido **antes** de implementar, com um binário descartável
que só **acrescenta** espera ocupada por draw em um estágio (`1,5` ou `3 µs`), na Praça com o mod `60 FPS`.
Uma rodada por dose de `12 s`, árvore suja: exploratório, ruído de `±5%`.

| Dose | Back | VulkanWorker | Quadro | Quadro − estágio mais lento |
| --- | ---: | ---: | ---: | ---: |
| Nenhuma (3 rodadas) | `23,5 ms` | `18,3 ms` | `31,1 ms` | `7,7 ms` |
| Back `+1,5 µs` | `28,1` | `18,6` | `34,8` | `6,7` |
| Back `+3 µs` | `32,9` | `20,5` | `40,7` | `7,8` |
| Worker `+1,5 µs` (2 rodadas) | `24,7` | `22,8` | `34,4` | `9,6` |
| Worker `+3 µs` | `23,2` | `28,0` | `35,4` | `7,4` |
| Os dois `+1,5 µs` | `28,2` | `24,7` | `36,9` | `8,7` |

- **O `Back` está no caminho crítico quase 1 para 1** (`+9,4 ms` de CPU deram `+9,6 ms` no quadro).
- **Regra prática: quadro ≈ estágio mais lento + `~8 ms`.** Na captura WPR, uma vez por quadro `Front`,
  `Back` e `VulkanWorker` ficam parados juntos por `~5 ms`, enquanto o núcleo 0 do guest roda quase
  sozinho até o próximo envio. No Vibeden, a espera equivalente do `Back` é `~2,6 ms` (§3).
  *Hipótese:* o jogo só começa essa parte depois que o quadro anterior termina na GPU emulada.
- **Não medido:** o peso do núcleo 0 (a dose aplicada nele não surtiu efeito).

**O que a divisão rende sozinha** (hipótese, pela regra acima): `Dados` `~13–14,5 ms` e `Imagens`
`~9–10,5 ms`, pela repartição do perfil do `Back`. O limite passa a ser a `VulkanWorker`
(`~18–19 ms`), e o quadro vai a **`~26–27 ms`, ou `37–38 FPS`**. É ganho real, mas **não chega a `72`**.
`Back` + `VulkanWorker` somam `~42 ms/f`; nem três threads perfeitas caberiam em `13,9 ms`, muito menos
com a janela serial de `~5 ms`. O alvo exige também cortar custo total e encurtar essa janela.

| Etapa | Mudança | Porta para seguir |
| --- | --- | --- |
| **0. Contar dependências** | Contadores por quadro no `Back` atual: leituras de dados sobre imagem suja, leituras de imagem sobre SSBO sujo, bytes e faixas de `I2M` e cbuf inline sobre páginas de textura | Esperas previstas entre estágios `< 5/f`. Indício a favor: só `86` pousos em toda a rodada de `~65 s` |
| **1. Aliviar a `VulkanWorker`** | Tirar dela a comparação e a entrega dos SSBOs lidos de volta (`~2,6 ms/f`), sob a mesma guarda por `WorkSeq` | `VulkanWorker` `≤ 16 ms/f`. Independente da divisão e com risco menor |
| **2. Separar sem thread** | Partir `VkMaxwell3dSink` em `Dados` e `Imagens`, chamados em sequência | Mesmos pixels e custo do `Back` dentro de `+3%`. Sem isso, a divisão não começa |
| **3. Ligar a fila** | `ImageOp`, diário e esperas de §5.4, atrás de chave experimental com validade | A/B conforme `AGENTS.md` §4 em commit limpo: quadro `≤ 27 ms`. Sem ganho, a chave sai e fica só a etapa 2, se ainda valer por si |
| **4. Janela serial** | Descobrir o que o núcleo 0 espera antes do primeiro envio do quadro | Medida que confirme ou derrube a hipótese acima |

**O que derruba este desenho:** esperas `Dados → Imagens` frequentes na etapa 0; `Dados` acima de
`15 ms/f` na etapa 2 (nesse caso, a geometria pode passar para `Imagens` antes de desistir); ou cortes de
custo que levem o `Back` sozinho a `~19 ms/f`, o que daria o mesmo quadro sem contrato novo.

---

## 10. Ocarina (`04004860224DEC000`), homebrews e confiança nas medidas (tabela: `fa8ebc23`; homebrews: `1441d5c1`)

AMD RX 9070 XT, build controlada limpa, `--stats medium`, sem captura de quadros. Referência de velocidade:
Vibeden `e6822ae5` na mesma máquina, que tem artefatos no mundo. Referência de imagem do mundo: Vibeden em
NVIDIA.

| Cena | VibeRden | Vibeden | Grau |
| --- | --- | --- | --- |
| Cutscene inicial, sem apertar nada | **`44,0 / 44,7 / 44,0 FPS`** (antes: `8,6`) | `~48–51` | medido, 3 rodadas de `40 s`, `benchmark_valid=true` |
| Menu de carregar | `~58` (antes: `~5`) | — | medido, 1 rodada |
| Mundo do save | `0,3–2,3 FPS`, imagem certa, `gpu_device_errors=0` | `~57`, com artefatos | medido, 1 rodada com captura (`benchmark_valid=false`); a velocidade fica para a próxima rodada |
| FE, Praça (controle) | `27,5 / 26,5 / 26,6` (`bd5eb8bd`: `33,7 / 33,9 / 34,4`) | `60,2` | medido, 3 rodadas de `20 s`, `benchmark_valid=true` |

- **Causa dos `8,6 FPS`:** cinco janelas de `16 MiB` sobrepostas do mesmo SSBO, cada uma com seu buffer;
  gravar em uma obrigava a ler as outras de volta (`~5` esperas de GPU por quadro). Corrigido em `81c75d20`.
- **Gargalo atual da cutscene:** espera em série pela GPU (motor 3D `~67%`, todas as threads de CPU
  `< 26%`). Próximo custo visível: texturas do compute (`cp_ms tex`), `~2,5 ms` por quadro.
- **O FE perdeu `~7 FPS` com as correções de imagem** (bissecção de `bd5eb8bd` até aqui, medido). Uma parte era defeito
  e foi corrigida: relatório escrito direto numa página com contagem pendente parava a CPU (`7,5` mil pousos em
  `20 s`, `23,5 FPS`). O resto continua: `+3–4 ms` de CPU por quadro no `Back`, somados entre as correções (o maior
  passo é `fa74c811`, a cópia da janela de SSBO na CPU), e a CPU do guest que lê a página de relatórios do quadro atual
  (`~1.500` pousos, contra `~770`). Sem as queries de oclusão o FPS fica dentro do ruído: elas não são o custo.
- **Imagem:** cutscene, menu e mundo conferem a olho com a referência, também com a câmera em movimento.
- **Núcleos do PC:** com 8 núcleos físicos, 3 ficam para a GPU e as 6 CPUs do guest dividem 5
  (`HostThreadPlacement`). Efeito no FPS não medido.
- **Travas:** `40` aberturas seguidas e `13` carregamentos do save sem trava, e mais `10` e `5` na build final. A abertura prendia por duas causas: a
  thread do guest perdia o núcleo com uma trava de espera ativa na mão (`5f63b45b`), e o valor de um semáforo era
  sobrescrito antes de o canal estacionado olhar (`e4bfa456`).
- **Aberto em `81c75d20`:** a primeira escrita numa janela já guardada só para leitura não junta as vizinhas.

**Homebrews.** Rodavam com `128 MiB` de memória, e o OpenGL não iniciava (`1441d5c1`). O `argv` padrão também não
aponta para o arquivo, e o `romfsInit` falha: ver `--argv` em [`tools.md`](../tools.md).

| Homebrew | Resultado | Serve de benchmark? |
| --- | --- | --- |
| `Furmark-NX`, Furmark | `600 FPS`, o teto de `--speed-limit 1000`; imagem certa | Só como teste de fumaça |
| `Furmark-NX`, PathTracing | tela lisa: `2D blit source rect empty or exceeds surface bounds` | Não, defeito aberto |
| `dk_probe` | `0,053–0,065 µs` por draw na CPU do guest; `10.000` draws em `~21 ms` por quadro | Sim, para custo por draw |
| `TegraBurn`, Bandwidth | CPU ok; **os números de GPU são falsos**: `1285` dispatches recusados (`LD`/`ST` genéricos, que o Vibeden também não traduz) | Só a parte de CPU |
| `amberlith-1.31.0` | `724` casos, `0` falhas, até o corte em `75 s` | É conformidade, não FPS |

**As medidas são confiáveis** (medido): FPS do log, do relógio externo e do CSV concordam; a soma das threads é igual ao
total do processo; por thread, o tempo de CPU difere do contador de ciclos em até `~3` pontos. `--stats perf` baixa o
FE de `~32` para `27,2 FPS`: serve para repartir custo, nunca para comparar FPS.
