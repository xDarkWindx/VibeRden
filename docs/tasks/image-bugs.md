# Image bugs of the remaining title-screen games (handoff)

Captures: `python -I tools/windows/run_games.py --gui <abs viberden-gui.exe> --out <dir> "name=<library-entry-path>"`;
RenderDoc: launch the GUI with `ENABLE_VULKAN_RENDERDOC_CAPTURE=1`, `--run <entry> --run-log <log>` and use the printed pipe with
`tools/renderdoc/rdc.py capture|actions|draw|history|script`.

## Broforce (`010060A00B53C000`) — resolved
- Root cause: `fsp-srv` allows single `IStorage::Read`/`IFile::Read` transfers up to `MAX_STORAGE_READ_BYTES` (128 MiB),
  but `IpcRouter`'s `collect_out_buffers_b` (`crates/viberden-hos/src/ipc/mod.rs`) silently truncated every `B` output
  buffer at `MAX_BUFFER_COPY_BYTES_PER_DESC` (16 MiB) while returning `SUCCESS`. Broforce's 40–120 MiB Unity
  AssetBundles were silently truncated at 16 MiB (`Failed to decompress data for the AssetBundle 'Memory'`), causing
  missing textures/shaders (`Hidden/InternalErrorShader` magenta panels) and `NullReferenceException`s in `MainMenu`.
- Fix: `collect_out_buffers_b` now caps only to the guest descriptor's declared `desc.size`; `resolve_draw_depth_bias`
  (`crates/viberden-gpu-vk/src/maxwell_3d_sink.rs`) also treats zero-factor polygon offset (`constant == 0 && slope == 0`,
  incl. `-0.0`) as `DepthBiasMode::Disabled` so AMD emulated-D24 GPUs don't reject no-op Unity draws.
- Verified visually on AMD RX 9070 XT: clean `BROFORCE` title screen, `START`/`OPTIONS` menu, `gpu_device_errors=0`.

## Enter the Gungeon — not started
Sprites scattered or tiled.

## Into the Breach — not started
Black screen, ~285k `maxwell3d_draw_missing_rt`: sparse MRT (a None slot, e.g. RT_CONTROL=0x82) is
rejected in `maxwell_3d_sink.rs` (~8345). Hardware writes nothing to unbound slots: use null colour
attachments (`VK_NULL_HANDLE` view in dynamic rendering, `UNDEFINED` format in the pipeline).
