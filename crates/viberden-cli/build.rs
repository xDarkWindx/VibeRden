#![forbid(unsafe_code)]

//! Captures the profile and flags of this binary for its `BuildIdentity`.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

const OBSERVED_BLOCK: &str = "\
    viberden_build_info::ControlledBuildObservation {\n\
        protocol_version: option_env!(\"VIBERDEN_OBSERVED_CTRL_VERSION\"),\n\
        pkg_name: option_env!(\"VIBERDEN_OBSERVED_PKG\"),\n\
        crate_name: option_env!(\"VIBERDEN_OBSERVED_CRATE\"),\n\
        profile: option_env!(\"VIBERDEN_OBSERVED_PROFILE\"),\n\
        target: option_env!(\"VIBERDEN_OBSERVED_TARGET\"),\n\
        host_target: option_env!(\"VIBERDEN_OBSERVED_HOST_TARGET\"),\n\
        git_sha: option_env!(\"VIBERDEN_OBSERVED_GIT_SHA\"),\n\
        git_dirty: option_env!(\"VIBERDEN_OBSERVED_GIT_DIRTY\"),\n\
        rustc_version: option_env!(\"VIBERDEN_OBSERVED_RUSTC_VERSION\"),\n\
        nonce: option_env!(\"VIBERDEN_OBSERVED_NONCE\"),\n\
        rustc_argv: option_env!(\"VIBERDEN_OBSERVED_RUSTC_ARGV\"),\n\
    },\n\
)\n";

#[expect(
    clippy::disallowed_methods,
    reason = "Cargo passes build script metadata through environment variables"
)]
fn cargo_env(key: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| String::from("unknown"))
}

#[expect(
    clippy::disallowed_methods,
    reason = "Cargo exposes compiler flags and cfg predicates to build scripts via env vars"
)]
fn cargo_env_opt(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

#[expect(
    clippy::disallowed_methods,
    reason = "Cargo sets CARGO_CFG_DEBUG_ASSERTIONS iff debug_assertions is enabled for the target"
)]
fn cargo_env_present(key: &str) -> bool {
    std::env::var_os(key).is_some()
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // The host can run the code of the guest itself (`viberden-cpu-nce`).
    println!("cargo::rustc-check-cfg=cfg(guest_nce)");
    if cargo_env("CARGO_CFG_TARGET_ARCH") == "aarch64"
        && matches!(cargo_env("CARGO_CFG_TARGET_OS").as_str(), "linux" | "android")
    {
        println!("cargo::rustc-cfg=guest_nce");
    }

    let pkg_name = cargo_env("CARGO_PKG_NAME");
    let profile = cargo_env("PROFILE");
    let opt_level = cargo_env("OPT_LEVEL");
    let target = cargo_env("TARGET");
    let target_features = cargo_env_opt("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let debug_assertions = if cargo_env_present("CARGO_CFG_DEBUG_ASSERTIONS") {
        "true"
    } else {
        "false"
    };
    let rustflags: Vec<String> = cargo_env_opt("CARGO_ENCODED_RUSTFLAGS").map_or_default(|raw| {
        raw.split('\x1f')
            .filter(|part| !part.is_empty())
            .map(str::to_owned)
            .collect()
    });

    let mut generated = String::new();
    let _ = writeln!(
        generated,
        "viberden_build_info::BuildIdentity::from_binary_env("
    );
    let _ = writeln!(generated, "    &viberden_build_info::CURRENT,");
    let _ = writeln!(generated, "    viberden_build_info::DeclaredBinaryEnv {{");
    let _ = writeln!(generated, "        script_pkg_name: Some({pkg_name:?}),");
    let _ = writeln!(
        generated,
        "        crate_pkg_name: env!(\"CARGO_PKG_NAME\"),"
    );
    let _ = writeln!(generated, "        crate_name: env!(\"CARGO_CRATE_NAME\"),");
    let _ = writeln!(generated, "        profile: Some({profile:?}),");
    let _ = writeln!(generated, "        opt_level: Some({opt_level:?}),");
    let _ = writeln!(generated, "        target: Some({target:?}),");
    let _ = writeln!(
        generated,
        "        target_features: Some({target_features:?}),"
    );
    let _ = writeln!(generated, "        rustflags: Some(&{rustflags:?}),");
    let _ = writeln!(
        generated,
        "        build_script_debug_assertions: Some({debug_assertions:?}),"
    );
    let _ = writeln!(
        generated,
        "        cfg_debug_assertions: cfg!(debug_assertions),"
    );
    let _ = writeln!(generated, "    }},");
    generated.push_str(OBSERVED_BLOCK);

    let out_dir = PathBuf::from(cargo_env("OUT_DIR"));
    let dest = out_dir.join("viberden_binary_build_info.rs");
    let unchanged = fs::read_to_string(&dest).is_ok_and(|existing| existing == generated);
    if !unchanged && let Err(err) = fs::write(&dest, generated) {
        println!("cargo::error=failed to write {}: {err}", dest.display());
    }
}
