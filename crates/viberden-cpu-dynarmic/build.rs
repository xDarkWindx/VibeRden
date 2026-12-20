//! Build script compiling the C++20 Dynarmic C ABI v1 smoke shared libraries via `CMake`
//! strictly inside `OUT_DIR` and exporting compiler/artifact metadata via `cargo:rustc-env`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

fn emit_rerun_tree(dir: &Path, rel_prefix: &str) -> io::Result<()> {
    println!("cargo:rerun-if-changed={rel_prefix}");
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        entries.push(entry?);
    }
    entries.sort_by_key(fs::DirEntry::file_name);

    for entry in entries {
        let name = entry.file_name();
        let child_rel = format!("{rel_prefix}/{}", name.to_string_lossy());
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            emit_rerun_tree(&entry.path(), &child_rel)?;
        } else if file_type.is_file() {
            println!("cargo:rerun-if-changed={child_rel}");
        }
    }
    Ok(())
}

fn emit_rerun_directives(manifest_dir: &Path) -> io::Result<()> {
    println!("cargo:rerun-if-changed=include/viberden_dynarmic_v1.h");
    println!("cargo:rerun-if-changed=bridge/CMakeLists.txt");
    println!("cargo:rerun-if-changed=bridge/smoke/viberden_dynarmic_smoke.cpp");
    println!("cargo:rerun-if-changed=bridge/dynarmic_bridge.cpp");
    println!("cargo:rerun-if-changed=bridge/compat");
    emit_rerun_tree(
        &manifest_dir.join("third_party/dynarmic-base"),
        "third_party/dynarmic-base",
    )?;
    emit_rerun_tree(
        &manifest_dir.join("third_party/dynarmic-fast"),
        "third_party/dynarmic-fast",
    )?;
    println!("cargo:rerun-if-changed=third_party/xbyak");
    println!("cargo:rerun-if-changed=third_party/fmt");
    Ok(())
}

#[expect(
    clippy::print_stderr,
    reason = "Cargo build script reports configuration and CMake failure diagnostics to stderr"
)]
#[expect(
    clippy::disallowed_methods,
    reason = "Cargo build scripts receive OUT_DIR, CARGO_MANIFEST_DIR, and PROFILE via std::env"
)]
fn main() -> ExitCode {
    let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR").map(PathBuf::from) else {
        eprintln!("viberden-cpu-dynarmic build.rs: missing CARGO_MANIFEST_DIR");
        return ExitCode::FAILURE;
    };
    if let Err(err) = emit_rerun_directives(&manifest_dir) {
        eprintln!("viberden-cpu-dynarmic build.rs: failed to walk vendored sources: {err}");
        return ExitCode::FAILURE;
    }
    let Ok(out_dir) = std::env::var("OUT_DIR").map(PathBuf::from) else {
        eprintln!("viberden-cpu-dynarmic build.rs: missing OUT_DIR");
        return ExitCode::FAILURE;
    };
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| String::from("debug"));
    let cmake_config = if profile == "release" {
        "Release"
    } else {
        "Debug"
    };

    let source_dir = manifest_dir.join("bridge");
    let build_dir = out_dir.join("cmake-build");

    let configure_ok = Command::new("cmake")
        .args(["-S"])
        .arg(&source_dir)
        .args(["-B"])
        .arg(&build_dir)
        .arg(format!("-DCMAKE_BUILD_TYPE={cmake_config}"))
        .status()
        .is_ok_and(|s| s.success());
    if !configure_ok {
        eprintln!("viberden-cpu-dynarmic build.rs: cmake configure failed");
        return ExitCode::FAILURE;
    }

    let build_ok = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .args([
            "--config",
            cmake_config,
            "--parallel",
            "--target",
            "viberden_dynarmic_smoke",
            "viberden_dynarmic_smoke_broken",
            "viberden_dynarmic_base",
            "viberden_dynarmic_fast",
        ])
        .status()
        .is_ok_and(|s| s.success());
    if !build_ok {
        eprintln!("viberden-cpu-dynarmic build.rs: cmake build failed");
        return ExitCode::FAILURE;
    }

    let Ok(compiler_raw) = fs::read_to_string(build_dir.join("cxx_compiler.txt")) else {
        eprintln!("viberden-cpu-dynarmic build.rs: failed to read cxx_compiler.txt");
        return ExitCode::FAILURE;
    };
    let compiler = compiler_raw.trim();
    if compiler.is_empty() {
        eprintln!("viberden-cpu-dynarmic build.rs: cxx_compiler.txt was empty");
        return ExitCode::FAILURE;
    }

    let artifacts_file = build_dir.join(format!("artifact_paths_{cmake_config}.txt"));
    let Ok(artifacts_raw) = fs::read_to_string(&artifacts_file) else {
        eprintln!(
            "viberden-cpu-dynarmic build.rs: failed to read {}",
            artifacts_file.display()
        );
        return ExitCode::FAILURE;
    };

    let mut smoke_path: Option<&str> = None;
    let mut broken_path: Option<&str> = None;
    let mut base_path: Option<&str> = None;
    let mut fast_path: Option<&str> = None;
    for line in artifacts_raw.lines() {
        if let Some(val) = line.strip_prefix("SMOKE=") {
            smoke_path = Some(val.trim());
        } else if let Some(val) = line.strip_prefix("SMOKE_BROKEN=") {
            broken_path = Some(val.trim());
        } else if let Some(val) = line.strip_prefix("BASE=") {
            base_path = Some(val.trim());
        } else if let Some(val) = line.strip_prefix("FAST=") {
            fast_path = Some(val.trim());
        }
    }

    let (Some(smoke), Some(broken), Some(base), Some(fast)) =
        (smoke_path, broken_path, base_path, fast_path)
    else {
        eprintln!(
            "viberden-cpu-dynarmic build.rs: missing SMOKE, SMOKE_BROKEN, BASE, or FAST entries"
        );
        return ExitCode::FAILURE;
    };
    if !PathBuf::from(smoke).is_file()
        || !PathBuf::from(broken).is_file()
        || !PathBuf::from(base).is_file()
        || !PathBuf::from(fast).is_file()
    {
        eprintln!("viberden-cpu-dynarmic build.rs: built bridge artifacts not found on disk");
        return ExitCode::FAILURE;
    }

    println!("cargo:rustc-env=VIBERDEN_DYNARMIC_CXX_COMPILER={compiler}");
    println!("cargo:rustc-env=VIBERDEN_DYNARMIC_SMOKE_LIB={smoke}");
    println!("cargo:rustc-env=VIBERDEN_DYNARMIC_SMOKE_BROKEN_LIB={broken}");
    println!("cargo:rustc-env=VIBERDEN_DYNARMIC_BASE_LIB={base}");
    println!("cargo:rustc-env=VIBERDEN_DYNARMIC_FAST_LIB={fast}");
    ExitCode::SUCCESS
}
