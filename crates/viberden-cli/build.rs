#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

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
    let _ = writeln!(generated, "    Some({pkg_name:?}),");
    let _ = writeln!(generated, "    env!(\"CARGO_PKG_NAME\"),");
    let _ = writeln!(generated, "    Some({profile:?}),");
    let _ = writeln!(generated, "    Some({opt_level:?}),");
    let _ = writeln!(generated, "    Some({target:?}),");
    let _ = writeln!(generated, "    Some({target_features:?}),");
    let _ = writeln!(generated, "    Some(&{rustflags:?}),");
    let _ = writeln!(generated, "    Some({debug_assertions:?}),");
    let _ = writeln!(generated, "    cfg!(debug_assertions),");
    let _ = writeln!(generated, ")");

    let out_dir = PathBuf::from(cargo_env("OUT_DIR"));
    let dest = out_dir.join("viberden_binary_build_info.rs");
    let unchanged = fs::read_to_string(&dest).is_ok_and(|existing| existing == generated);
    if !unchanged && let Err(err) = fs::write(&dest, generated) {
        println!("cargo::error=failed to write {}: {err}", dest.display());
    }
}
