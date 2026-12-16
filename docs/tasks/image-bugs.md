# Image bugs of the remaining title-screen games (handoff)

Captures: `python -I tools/windows/run_games.py --cli <abs viberden-cli.exe> --keys <prod.keys> --out <dir> ...`;
RenderDoc: run the CLI with `ENABLE_VULKAN_RENDERDOC_CAPTURE=1 --control-pipe \\.\pipe\<name>`, then
`tools/renderdoc/rdc.py capture|actions|draw|history|script`.

## Broforce (`010060A00B53C000`, update v131072) — in progress
- Menu draws flat magenta/green/white rectangles; no GPU error counters (`null_texture_bindings=0`).
- RenderDoc (frame target 3083, 1920x1080): draw eid 92 (~48 quads) outputs constant `(1,0,1,1)` and
  writes depth, so the background draw 106 fails the depth test behind it.
- Its guest fragment shader (`fs_6caeadf73defd3c8`, 144 bytes) is `MOV32I R0=1.0; MOV R1=RZ; R2=R3=1.0; EXIT`:
  the translation is right; the game itself chose Unity's magenta error shader (hypothesis: a shader the
  player rejected as unsupported, or a missing shader asset, since a real Switch shows the proper menu).
- Ruled out: TIC swizzle mapping, blend/colour-mask decode, the logo atlas (2048² RGBA reads correctly).
- Next: find why Unity picks the error shader (device caps reported by nvdrv
  `GET_CHARACTERISTICS` `nvdrv.rs:4611`, file reads that fail, shader asset loading).

## Enter the Gungeon — not started
Sprites scattered or tiled.

## Into the Breach — not started
Black screen, ~285k `maxwell3d_draw_missing_rt`: sparse MRT (a None slot, e.g. RT_CONTROL=0x82) is
rejected in `maxwell_3d_sink.rs` (~8345). Hardware writes nothing to unbound slots: use null colour
attachments (`VK_NULL_HANDLE` view in dynamic rendering, `UNDEFINED` format in the pipeline).
