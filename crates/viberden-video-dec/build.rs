//! Links the static `FFmpeg` build named by `VIBERDEN_FFMPEG_DIR` (`include/` and `lib/` with
//! `avcodec` and `avutil`, libdav1d inside `avcodec`) and compiles the C bridge against its
//! headers. Without the variable the crate builds with no backend and every open fails with
//! `DecoderError::BackendUnavailable`, so headless and cloud builds stay plain `cargo`.

use std::env;
use std::path::PathBuf;

#[expect(
    clippy::disallowed_methods,
    reason = "Cargo build scripts receive their configuration and target cfg via std::env"
)]
fn main() {
    println!("cargo:rustc-check-cfg=cfg(viberden_ffmpeg)");
    println!("cargo:rerun-if-env-changed=VIBERDEN_FFMPEG_DIR");
    println!("cargo:rerun-if-changed=bridge/video_dec_bridge.c");
    println!("cargo:rerun-if-changed=bridge/video_dec_bridge.h");
    println!("cargo:rerun-if-changed=bridge/opus_dec_bridge.c");
    println!("cargo:rerun-if-changed=bridge/opus_dec_bridge.h");
    let Some(dir) = env::var_os("VIBERDEN_FFMPEG_DIR")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
    else {
        println!("cargo:rustc-env=VIBERDEN_VIDEO_DEC_BACKEND=none");
        println!(
            "cargo:warning=built without a video decoder: movies in games stay grey or black; set VIBERDEN_FFMPEG_DIR"
        );
        return;
    };
    let include = dir.join("include");
    let lib = dir.join("lib");
    cc::Build::new()
        .file("bridge/video_dec_bridge.c")
        .file("bridge/opus_dec_bridge.c")
        .include("bridge")
        .include(&include)
        .warnings(true)
        .compile("viberden_video_dec_bridge");
    println!("cargo:rustc-link-search=native={}", lib.display());
    // avcodec's Opus decoder resamples through swresample.
    for name in ["avcodec", "swresample", "avutil"] {
        println!("cargo:rustc-link-lib=static={name}");
    }
    if env::var("CARGO_CFG_WINDOWS").is_ok() {
        // libavutil's random seed uses BCryptGenRandom; the DXVA2 hwcontext compiled into
        // avutil/avcodec references user32 and ole32 even when it is never used.
        for name in ["bcrypt", "user32", "ole32"] {
            println!("cargo:rustc-link-lib={name}");
        }
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("android") {
        // Builds for Android carry the decoders of the system too (libmediandk, and libandroid for
        // the window they draw to), even when they are never used.
        for name in ["mediandk", "android"] {
            println!("cargo:rustc-link-lib={name}");
        }
    }
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        // The prebuilt FFmpeg objects ask for the static CRT (libcmt) while Rust links the
        // dynamic one; bind everything to msvcrt so one CRT (one heap, one errno) is used.
        println!("cargo:rustc-link-arg=/NODEFAULTLIB:libcmt");
    }
    println!("cargo:rustc-cfg=viberden_ffmpeg");
    println!("cargo:rustc-env=VIBERDEN_VIDEO_DEC_BACKEND=ffmpeg");
}
