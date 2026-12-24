//! `cargo xtask stress`: builds the guest stress program and runs it in the CLI.
//!
//! The program (`tools/guest-stress`) is plain Rust for `aarch64-linux-android`, a target that the
//! check needs anyway, linked with the `rust-lld` of the toolchain and packed as a homebrew file.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command as ProcessCommand, Stdio};
use std::time::{Duration, Instant};

use crate::controlled_build::clear_confirmation_env;
use crate::rules::StressOptions;
use crate::{ANDROID_TARGET, run_capture};

/// All cores of the guest at once, as games are played.
const POLICY: &str = "cpu_threading=multicore,cpu_accuracy=fast,cpu_cold_code=interpret";
/// A guest that froze ends its own run; this is for an emulator that did.
const LIMIT: Duration = Duration::from_secs(240);

/// Stops a program that this run started.
struct Stopped(Child);

impl Drop for Stopped {
    fn drop(&mut self) {
        // It may have ended by itself.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Where Cargo builds, relative to the root unless it is absolute.
#[expect(
    clippy::disallowed_methods,
    reason = "the task runner builds where Cargo was told to build"
)]
fn target_dir() -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| "target".into(), PathBuf::from)
}

/// Runs the stress program in `cli` and returns how many of its tests passed.
pub(crate) fn run_stress(root: &Path, cli: &Path, opts: &StressOptions) -> Result<u64, String> {
    let dir = root.join(target_dir()).join("guest-stress");
    fs::create_dir_all(&dir).map_err(|err| format!("failed to create {}: {err}", dir.display()))?;
    let program = build_guest(root, &dir)?;
    let user = dir.join("user");
    fs::create_dir_all(&user)
        .map_err(|err| format!("failed to create {}: {err}", user.display()))?;
    let _load = match opts.load {
        0 => None,
        percent => Some(start_load(root, &dir, percent)?),
    };

    let output = dir.join("out.json");
    let errors = dir.join("err.txt");
    let file = |path: &Path| {
        fs::File::create(path).map_err(|err| format!("failed to create {}: {err}", path.display()))
    };
    // The interpreter runs one core after the other.
    let policy = if opts.cpu == "interp" { "" } else { POLICY };
    let mut cmd = ProcessCommand::new(cli);
    cmd.arg("run")
        .arg(&program)
        .args(["--argv", &opts.guest_args, "--cpu", &opts.cpu])
        .args(["--no-config", "--audio", "null", "--json", "--log-file"])
        .arg(dir.join("run.log"))
        .current_dir(&dir)
        .env("VIBERDEN_USER_DIR", &user)
        .env("VIBERDEN_POLICY", policy)
        .stdin(Stdio::null())
        .stdout(file(&output)?)
        .stderr(file(&errors)?);
    clear_confirmation_env(&mut cmd);
    let child = cmd
        .spawn()
        .map_err(|err| format!("failed to launch `{}`: {err}", cli.display()))?;
    let mut child = Stopped(child);
    let start = Instant::now();
    let status = loop {
        match child.0.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if start.elapsed() < LIMIT => std::thread::sleep(Duration::from_millis(50)),
            Ok(None) => break None,
            Err(err) => return Err(format!("lost the emulator: {err}")),
        }
    };
    let text = |path: &Path| {
        fs::read(path).map_or_else(
            |err| format!("({}: {err})", path.display()),
            |bytes| String::from_utf8_lossy(&bytes).into_owned(),
        )
    };
    let Some(status) = status else {
        let limit = LIMIT.as_secs();
        return Err(format!(
            "the emulator did not end in {limit} s; {}",
            dir.display()
        ));
    };
    let report = text(&output);
    let lines = guest_lines(&report);
    let passed = passed_tests(&lines).filter(|_| status.success());
    passed.ok_or_else(|| {
        let errors = text(&errors);
        format!("{status}\n{}\n{errors}", lines.join("\n"))
    })
}

/// Keeps other programs' share of the PC busy for as long as the run may last.
fn start_load(root: &Path, dir: &Path, percent: u8) -> Result<Stopped, String> {
    let source = root.join("tools/guest-stress/cpu_load.rs");
    let program = dir.join(format!("cpu_load{}", std::env::consts::EXE_SUFFIX));
    let (source, out) = (source.to_string_lossy(), program.to_string_lossy());
    let args = ["--edition", "2024", "-O", "-o", &out, &source];
    capture("rustc", &args, root)?;
    let seconds = LIMIT.as_secs().to_string();
    ProcessCommand::new(&program)
        .args([&percent.to_string(), &seconds])
        .stdout(Stdio::null())
        .spawn()
        .map(Stopped)
        .map_err(|err| format!("failed to launch `{}`: {err}", program.display()))
}

fn capture(program: &str, args: &[&str], root: &Path) -> Result<String, String> {
    match run_capture(program, args, root)? {
        (true, stdout, _) => Ok(stdout),
        (false, _, stderr) => Err(format!("`{program}` failed:\n{stderr}")),
    }
}

fn build_guest(root: &Path, dir: &Path) -> Result<PathBuf, String> {
    let source = root.join("tools/guest-stress/src/main.rs");
    let script = root.join("tools/guest-stress/guest.ld");
    let object = dir.join("stress.o");
    let elf = dir.join("stress.elf");
    let (source, script) = (source.to_string_lossy(), script.to_string_lossy());
    let (object, elf_name) = (object.to_string_lossy(), elf.to_string_lossy());

    let emit = format!("--emit=obj={object}");
    let mut args = vec!["--edition", "2024", "--target", ANDROID_TARGET, &emit];
    args.extend(["--crate-type", "lib", "--crate-name", "guest_stress"]);
    for option in [
        "opt-level=2",
        "panic=abort",
        "relocation-model=pic",
        "codegen-units=1",
    ] {
        args.extend(["-C", option]);
    }
    args.push(&source);
    capture("rustc", &args, root)?;

    let sysroot = capture("rustc", &["--print", "sysroot"], root)?;
    let libraries = Path::new(sysroot.trim()).join("lib/rustlib");
    let host = capture("rustc", &["--print", "host-tuple"], root)?;
    let linker = libraries
        .join(host.trim())
        .join("bin")
        .join(format!("rust-lld{}", std::env::consts::EXE_SUFFIX));
    let guest = libraries.join(ANDROID_TARGET).join("lib");
    let core = find_library(&guest, "libcore-")?;
    let builtins = find_library(&guest, "libcompiler_builtins-")?;
    let args = [
        "-flavor",
        "gnu",
        "-pie",
        "--no-dynamic-linker",
        "-z",
        "norelro",
        "-z",
        "max-page-size=4096",
        "--gc-sections",
        "-T",
        &script,
        "-o",
        &elf_name,
        &object,
        &core,
        &builtins,
    ];
    capture(&linker.to_string_lossy(), &args, root)?;

    let bytes = fs::read(&elf).map_err(|err| format!("failed to read {elf_name}: {err}"))?;
    let program = dir.join("stress.nro");
    let nro = homebrew_file(&bytes).ok_or("the linker left something else than three segments")?;
    fs::write(&program, nro)
        .map_err(|err| format!("failed to write {}: {err}", program.display()))?;
    Ok(program)
}

fn find_library(dir: &Path, prefix: &str) -> Result<String, String> {
    let is_wanted = |path: &PathBuf| {
        let name = path.file_name().map(|name| name.to_string_lossy());
        name.is_some_and(|name| name.starts_with(prefix) && name.ends_with(".rlib"))
    };
    fs::read_dir(dir)
        .map_err(|err| {
            format!(
                "{} (rustup target add {ANDROID_TARGET}): {err}",
                dir.display()
            )
        })?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .find(is_wanted)
        .map(|path| path.to_string_lossy().into_owned())
        .ok_or_else(|| format!("no {prefix}*.rlib in {}", dir.display()))
}

/// The three segments of `elf` one after the other, with the header that the loader wants in the
/// room that `guest.ld` leaves at the start.
fn homebrew_file(elf: &[u8]) -> Option<Vec<u8>> {
    const HEADER_LEN: usize = 56;
    const LOAD: u64 = 1;
    let read = |at: usize, len: usize| {
        let bytes = elf.get(at..at.checked_add(len)?)?;
        let value = bytes
            .iter()
            .rev()
            .fold(0_u64, |sum, &b| sum << 8 | u64::from(b));
        Some(value)
    };
    let index = |at: usize| usize::try_from(read(at, 8)?).ok();
    let round_up = |at: usize| at.checked_next_multiple_of(0x1000);

    let mut segments = Vec::new();
    for number in 0..usize::try_from(read(56, 2)?).ok()? {
        let header = index(32)?.checked_add(number.checked_mul(HEADER_LEN)?)?;
        if read(header, 4)? == LOAD {
            let field = |at: usize| index(header.checked_add(at)?);
            segments.push((field(16)?, field(8)?, field(32)?, field(40)?));
        }
    }
    let [code, constants, data] = segments[..] else {
        return None;
    };
    let end = round_up(data.0.checked_add(data.2)?)?;
    let zeroed = round_up(data.0.checked_add(data.3)?)?.checked_sub(end)?;
    let mut out = vec![0; end];
    for (at, offset, len, _) in [code, constants, data] {
        let from = elf.get(offset..offset.checked_add(len)?)?;
        out.get_mut(at..at.checked_add(len)?)?.copy_from_slice(from);
    }
    let mut write = |at: usize, value: usize| {
        let bytes = u32::try_from(value).ok()?.to_le_bytes();
        out.get_mut(at..at.checked_add(4)?)?.copy_from_slice(&bytes);
        Some(())
    };
    write(0, 0x1400_0000 | index(24)? >> 2)?;
    write(0x10, usize::try_from(u32::from_le_bytes(*b"NRO0")).ok()?)?;
    write(0x18, end)?;
    write(0x20, code.0)?;
    write(0x24, constants.0)?;
    write(0x28, constants.0)?;
    write(0x2C, data.0.checked_sub(constants.0)?)?;
    write(0x30, data.0)?;
    write(0x34, end.checked_sub(data.0)?)?;
    write(0x38, zeroed)?;
    Some(out)
}

/// What the guest said, out of the report of the CLI.
fn guest_lines(report: &str) -> Vec<&str> {
    let lines = report.split('"').filter(|text| text.starts_with("stress "));
    lines.collect()
}

/// `None` unless the program came to its end without a failure.
fn passed_tests(lines: &[&str]) -> Option<u64> {
    let result = lines.last()?.strip_prefix("stress result passed=")?;
    let passed = result.strip_suffix(" failed=0")?.parse().ok()?;
    (passed > 0).then_some(passed)
}

#[cfg(test)]
mod tests {
    use super::{guest_lines, homebrew_file, passed_tests};

    /// An ELF file with an entry and `(address, bytes, length in memory)` for each segment.
    fn elf(entry: u64, segments: &[(u64, &[u8], u64)]) -> Vec<u8> {
        let put = |to: &mut Vec<u8>, values: &[u64]| {
            to.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        };
        let count = segments.len() as u64;
        let mut file = Vec::new();
        put(&mut file, &[0, 0, 0, entry, 64, 0, 0, count]);
        let mut offset = 56_u64.saturating_mul(count).saturating_add(64);
        for &(address, bytes, len) in segments {
            let file_len = bytes.len() as u64;
            put(&mut file, &[1, offset, address, 0, file_len, len, 0]);
            offset = offset.saturating_add(file_len);
        }
        file.extend(segments.iter().flat_map(|segment| segment.1));
        file
    }

    #[test]
    fn the_segments_of_a_program_become_a_homebrew_file() {
        let code = [0xAA; 0x90];
        let segments: [(u64, &[u8], u64); 3] = [
            (0, &code, 0x90),
            (0x1000, &[0xBB; 3], 3),
            (0x3000, &[0xCC; 5], 0x2001),
        ];
        let nro = homebrew_file(&elf(0x84, &segments)).unwrap();
        let word = |at: usize| u32::from_le_bytes(nro[at..at + 4].try_into().unwrap());
        assert_eq!(nro.len(), 0x4000);
        assert_eq!(word(0), 0x1400_0021);
        assert_eq!(&nro[0x10..0x14], b"NRO0");
        assert_eq!(word(0x18), 0x4000);
        let table: Vec<u32> = (0x20..0x3C).step_by(4).map(word).collect();
        assert_eq!(table, [0, 0x1000, 0x1000, 0x2000, 0x3000, 0x1000, 0x2000]);
        assert_eq!((nro[0x8F], nro[0x90]), (0xAA, 0));
        assert_eq!(nro[0x1000..0x1004], [0xBB, 0xBB, 0xBB, 0]);
        assert_eq!(nro[0x3000..0x3006], [0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0]);

        assert_eq!(homebrew_file(&elf(0x84, &segments[..2])), None);
        assert_eq!(homebrew_file(&elf(0x84, &segments)[..300]), None);
        assert_eq!(homebrew_file(&[]), None);
    }

    #[test]
    fn only_a_run_that_came_to_its_end_without_a_failure_counts() {
        let report =
            |lines: &[&str]| format!(r#"{{"debug_strings":["{}"]}}"#, lines.join(r#"",""#));
        let count = |lines: &[&str]| passed_tests(&guest_lines(&report(lines)));
        assert_eq!(
            count(&["stress locks ok", "stress result passed=23 failed=0"]),
            Some(23)
        );
        assert_eq!(count(&["stress result passed=22 failed=1"]), None);
        assert_eq!(count(&["stress result passed=0 failed=0"]), None);
        assert_eq!(count(&["stress locks ok"]), None);
        assert_eq!(
            count(&["stress result passed=2 failed=0", "stress panic: x"]),
            None
        );
        assert_eq!(count(&[]), None);
    }
}
