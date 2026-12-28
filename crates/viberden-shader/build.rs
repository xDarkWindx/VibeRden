#![forbid(unsafe_code)]

//! Names the translator by its own source, for whoever keeps what it made.
//!
//! A number that somebody has to remember to raise lets a changed translator go on with the
//! shaders of the old one.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

fn sources_in(dir: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            sources_in(&path, found)?;
        } else if path.extension().is_some_and(|kind| kind == "rs") {
            found.push(path);
        }
    }
    Ok(())
}

#[expect(
    clippy::disallowed_methods,
    reason = "Cargo names the folder of a build script through the environment"
)]
fn out_dir() -> io::Result<PathBuf> {
    std::env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::other("cargo sets OUT_DIR"))
}

/// `hash` as a number of a source file.
fn literal(hash: u64) -> String {
    let digits = format!("{hash:016x}");
    let groups: Vec<&str> = digits
        .as_bytes()
        .chunks(4)
        .filter_map(|group| std::str::from_utf8(group).ok())
        .collect();
    format!("0x{}", groups.join("_"))
}

/// FNV-1a, 64 bits.
fn add(hash: &mut u64, bytes: impl Iterator<Item = u8>) {
    for byte in bytes {
        *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=src");
    let mut sources = Vec::new();
    sources_in(Path::new("src"), &mut sources)?;
    let mut named: Vec<(String, PathBuf)> = sources
        .into_iter()
        .map(|path| (path.to_string_lossy().replace('\\', "/"), path))
        .collect();
    named.sort();
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for (name, path) in named {
        add(&mut hash, name.bytes());
        // A checkout may end its lines either way.
        add(
            &mut hash,
            fs::read(path)?.into_iter().filter(|&b| b != b'\r'),
        );
    }
    fs::write(out_dir()?.join("translator_sources.rs"), literal(hash))
}
