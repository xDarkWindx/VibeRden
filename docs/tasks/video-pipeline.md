# Video pipeline (NVDEC / VIC / NX2 native video codec) — design

Handoff file for the video work. Delete it (`git rm`) once the contract lives in
`docs/architecture.md` and the first codec runs end to end.

## Synchronous reference on the bring-up branch

The CLI injects the decoder at boot. Check the effective backend in the log under
`[Video]`. TIPC submit, output and release run in IPC step 3 outside the kernel lock.
The synthetic tests cover TIPC through guest NV12 writes and syncpoint wake, and the
decoder tests cover AV1 independently. A commercial movie has yet to validate this.
IPC step 3 resumes queued output on client syncpoint completion. The asynchronous
worker and Switch 1 NVDEC remain open. The worker lifecycle below is the target for that next step.

## Why a design first

The Vibeden history shows the same lifecycle bugs fixed one codec and one game at a time. All of
these were checked in `Vibeden` git:

- **FE temple (AV1 2560x1440 loop):** `21064159` (Flush for AV1), `db1bbf87` (Start after
  Flush), `e75ce0c2` (re-releasing an idle image minted fences that were never reached), `141643e8`
  (stale frames and EOS of the previous movie leaked into the next).
- **Bananza tutorial panel (H.264 loop):** `1207e2b7`, `1c27552a` (complete fences on Stop),
  `8a5a9c61` (drop H.264 work on Flush), `e8674d5d` (EOS on the last real picture, not a 0x0 one),
  `d03d95df` (env switch `EDEN_NX2_VDEC_EOS_RELEASE_NOW`), `24b29c84`. It never loops reliably
  (`794858d3`).
- **Ocarina opening:** AV1 decode cost (`c960d20e` worker, `dd31b32b` parallel convert/swizzle,
  `1f9ee8ce` dav1d, `a942db1c` async FFmpeg) plus an unrelated shader stall (`fec27411`/`f58d2737`).

Two shipped decisions are not carried over:

- `native_video_decoder.cpp:786-803` sleeps on the IPC thread up to 100 ms waiting for a release
  fence, then writes the image anyway (overwrite while the GPU may still read it, and a stall).
- `native_video_decoder.cpp:826-836` makes the release-after-EOS semantics depend on an env var.

## Contract

One `VideoSession` per decoder object, owned by one thread; IPC handlers only enqueue and read
published state.

- **Generation:** every Start after Configure/Flush/Stop bumps `generation`. Inputs, decoded
  frames and EOS markers carry it; anything older than the current generation is dropped and
  counted (`stale_frames_discarded`), never published.
- **States:** `Configured -> Running -> {Flushed, Draining -> Ended, Stopped} -> Finalized`; Start
  is valid from `Configured`, `Flushed` and `Ended`. Every transition states what happens to
  queued inputs, decoded frames, owned images and outstanding fences.
- **Image ownership:** each output image is `Free | Decoding | Published(fence) | GuestOwned`.
  Releasing an image that is already free is idempotent and returns the fence it already has
  (no new syncpoint increment).
- **Fences:** a fence is minted only when a real completion path exists (a frame that will be
  written, or an immediate completion). Stop, Flush and Finalize complete or retire every
  outstanding fence. No timeout ever turns into "write anyway"; waiting for the guest's release
  fence is a named wait on the worker, never a sleep on the IPC thread.
- **EOS:** EOS is attached to the last real picture. What a release after EOS completes to is
  fixed from a trace of a looping movie (Bananza panel, Ocarina opening) before coding it; no
  env switch.
- **Backpressure:** bounded input and output queues; decode runs ahead into free images only;
  results publish without waiting for another IPC call from the guest.

## Layers

- `viberden-video-core` (layer 1, `forbid(unsafe_code)`): sessions, generations, state machine,
  image pool, fences, queues, telemetry, and the per-codec bitstream adapters (Tegra NVDEC
  picture info -> Annex B / OBU, reference tracking). Tested with synthetic streams, no decoder.
- `viberden-video-dec` (layer 2, already reserved in `architecture.md`): the FFI decoder behind
  one closed enum; send-packet / receive-frame semantics (0..n frames per packet), NV12 out,
  buffers reused in steady state.
- Two front ends sharing the core: Switch 1 Host1x NVDEC + VIC (`nvdrv.rs`, today with
  `NullNvdecMemory` and the decoded frame dropped), Switch 2 `INativeVideoCodec`
  (`graphics_supervisor.rs`, today `IVideoCodec` stubs).

Codecs: H.264, VP9, H.265, VP8, MPEG-4 (Switch 1 NVDEC) and AV1 (Switch 2 native codec, FE and
Ocarina movies).

## Regression cases (synthetic, no game in code)

Flush -> Start loop on AV1; movie switch with decode in flight; repeated release of one image;
H.264 1000-loop with two images; release after EOS with no new packets; last frame carries EOS
with real dimensions; full input queue resubmission; Stop during async decode; late frames of
the previous generation; 1440p60 AV1 with per-stage timing (decode, convert, swizzle, publish).

## Decoder backend (decided)

FFmpeg 9.0.2 static (libavcodec + libdav1d) behind `viberden-video-dec`, selected with
`VIBERDEN_FFMPEG_DIR` (`docs/tools.md` §8). The pinned build lacks HEVC and MPEG-4 Part 2; a
rebuild with them is needed before Switch 1 NVDEC titles that use those codecs.
