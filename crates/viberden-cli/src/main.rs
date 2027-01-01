#![deny(unsafe_code)]

//! Command-line frontend (`viberden-cli`, Layer 3) for deterministic headless `.vrtrace` replay,
//! guest execution, static inspection, and local control-plane debugging.

mod args;
#[cfg(any(feature = "dynarmic", guest_nce))]
mod code_list;
mod control_server;
mod firmware;
mod frame_stream;
mod frame_trace;
mod gamepad;
mod host_clock;
mod host_crash;
mod host_romfs;
pub(crate) mod host_sd_fs;
mod inspect;
mod library_scan;
mod mods;
mod nup_romfs;
mod present_places;
mod replay;
mod run;
mod save_state;
mod screenshot_png;
mod session_log;
mod shader_cmd;
mod submit_gate;
mod title_profile;
mod unmapped_access;
mod user_config;
mod window_report;

use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use viberden_policy::{PolicyProblem, read_env_policy};

use args::{CliCommand, parse_args, usage};
use replay::{format_build_info_line, run_replay};

#[global_allocator]
static MEMORY: viberden_alloc::ByThread = viberden_alloc::ByThread;

#[cfg(test)]
pub(crate) fn run_cli(
    args: &[String],
    env_policy: Result<Option<String>, PolicyProblem>,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> ExitCode {
    run_cli_with_config(
        args,
        env_policy,
        &user_config::PersistedUserConfig::default(),
        false,
        out,
        err,
    )
}

pub(crate) fn run_cli_with_config(
    args: &[String],
    env_policy: Result<Option<String>, PolicyProblem>,
    persisted: &user_config::PersistedUserConfig,
    has_env_stats: bool,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> ExitCode {
    let outcome = match parse_args(args) {
        Ok(CliCommand::Help) => Ok((String::from(usage()), ExitCode::SUCCESS)),
        Ok(CliCommand::BuildInfo) => Ok((format_build_info_line(), ExitCode::SUCCESS)),
        Ok(CliCommand::Replay(replay_args)) => {
            run_replay(&replay_args, env_policy).map(|s| (s, ExitCode::SUCCESS))
        }
        Ok(CliCommand::Run(mut run_args)) => {
            let effective_policy = user_config::apply_persisted_config_to_run(
                &mut run_args,
                env_policy,
                persisted,
                has_env_stats,
            );
            if !run_args.no_config {
                for note in &run_args.log.config_notes {
                    let _ = writeln!(err, "viberden-cli: warning: {note}");
                }
            }
            let log_file = run_args.log.log_file.as_deref();
            let mut prior = log_file.map(session_log::PriorLog::capture);
            let first = (run_args.log.load_state.as_deref())
                .map_or_else(|| Ok(Default::default()), save_state::first_program);
            // The player chose this driver. Without it the game would run and show nothing.
            #[cfg(target_os = "android")]
            let first = first.and_then(|first| {
                viberden_gpu_vk::check_driver_file()
                    .map(|()| first)
                    .map_err(|err| err.to_string())
            });
            let res = first
                .and_then(|first| {
                    run::run_programs(
                        first,
                        |program| {
                            if let (Some(path), Some(prior)) = (log_file, &mut prior) {
                                prior.start_program(path);
                            }
                            run::run_nro(&run_args, effective_policy.clone(), program)
                        },
                        |report| {
                            let _ = out.write_all(report.as_bytes());
                        },
                    )
                })
                .map(|o| (o.text, o.exit_code));
            if let (Err(msg), Some(path), Some(prior)) = (&res, log_file, &prior)
                && let Err(log_err) =
                    session_log::record_run_failure(path, prior, &format_build_info_line(), msg)
            {
                let _ = writeln!(err, "viberden-cli: {log_err}");
            }
            res
        }
        Ok(CliCommand::Inspect(inspect_args)) => {
            inspect::run_inspect(&inspect_args, out).map(|()| (String::new(), ExitCode::SUCCESS))
        }
        Ok(CliCommand::LibraryScan(scan_args)) => {
            library_scan::run_library_scan(&scan_args, io::stdin().lock(), err)
                .map(|()| (String::new(), ExitCode::SUCCESS))
        }
        Ok(CliCommand::ControlSchema) => {
            let mut s = viberden_control::wire::schema_json();
            s.push('\n');
            Ok((s, ExitCode::SUCCESS))
        }
        Ok(CliCommand::ShaderCompile(shader_args)) => {
            shader_cmd::run_shader_compile(&shader_args, out)
                .map(|()| (String::new(), ExitCode::SUCCESS))
        }
        Ok(CliCommand::ShaderSweep(sweep_args)) => shader_cmd::run_shader_sweep(&sweep_args, out)
            .map(|()| (String::new(), ExitCode::SUCCESS)),
        Err(msg) => Err(msg),
    };
    let wrote = outcome.and_then(|(s, code)| {
        out.write_all(s.as_bytes())
            .map(|()| code)
            .map_err(|e| format!("failed to write output: {e}"))
    });
    match wrote {
        Ok(code) => code,
        Err(msg) => {
            let _ = writeln!(err, "viberden-cli: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    // Not locked: this thread lives as long as the session, and any other thread that writes to a
    // stream that it holds, a panic included, would wait until the game is closed.
    let (mut stdout, mut stderr) = (io::stdout(), io::stderr());
    let mut cli_args = Vec::new();
    for raw in env::args_os().skip(1) {
        match raw.into_string() {
            Ok(s) => cli_args.push(s),
            Err(bad) => {
                let _ = writeln!(
                    stderr,
                    "viberden-cli: non-UTF-8 CLI argument `{}`",
                    bad.to_string_lossy()
                );
                return ExitCode::FAILURE;
            }
        }
    }
    install_panic_log_hook(&cli_args);
    #[cfg(target_arch = "aarch64")]
    if let Some(rounds) = viberden_aes_arm::rounds()
        && !viberden_hos::container::crypto::use_host_aes(rounds)
    {
        let _ = writeln!(stderr, "viberden-cli: the AES of this processor is wrong; not used");
    }
    #[cfg(target_os = "android")]
    if let Some(file) = user_config::vulkan_driver_file() {
        viberden_gpu_vk::set_driver_file(&file);
    }
    if let Err(msg) = frame_trace::arm_from_env() {
        let _ = writeln!(stderr, "viberden-cli: {msg}");
        return ExitCode::FAILURE;
    }
    let persisted = if cli_args.first().is_some_and(|s| s == "run")
        && cli_args.get(1).is_some_and(|s| s == "--config-stdin")
    {
        cli_args.remove(1);
        match user_config::read_launch_config(
            io::stdin().lock(),
            &user_config::resolve_host_user_dirs(),
        ) {
            Ok(cfg) => cfg,
            Err(err) => {
                let _ = writeln!(stderr, "viberden-cli: invalid launcher config: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        user_config::load_host_persisted_config()
    };
    let has_env_stats = viberden_policy::read_env_stats().is_ok_and(|s| s.is_enabled());
    let code = run_cli_with_config(
        &cli_args,
        read_env_policy(),
        &persisted,
        has_env_stats,
        &mut stdout,
        &mut stderr,
    );
    // The main thread hands over what it recorded here: nothing promises that its thread-local
    // values are dropped when the process ends. What is not on disk by now never will be.
    viberden_frame_trace::finish();
    if let Some(line) = frame_trace::word_exit(
        viberden_frame_trace::stats(),
        viberden_frame_trace::first_write_error(),
    ) {
        let _ = writeln!(stderr, "viberden-cli: {line}");
    }
    code
}

/// Extracts the `--log-file <path>` or `--log-file=<path>` argument from raw CLI arguments.
fn extract_log_file_arg(cli_args: &[String]) -> Option<PathBuf> {
    let mut iter = cli_args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--log-file" {
            return iter.next().filter(|v| !v.is_empty()).map(PathBuf::from);
        }
        if let Some(val) = arg.strip_prefix("--log-file=")
            && !val.is_empty()
        {
            return Some(PathBuf::from(val));
        }
    }
    None
}

/// Mirrors panics from any thread into `--log-file` before running the default stderr hook.
fn install_panic_log_hook(cli_args: &[String]) {
    let Some(path) = extract_log_file_arg(cli_args) else {
        return;
    };
    host_crash::install(path.clone());
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        session_log::append_panic_line(&path, &info.to_string());
        default_hook(info);
    }));
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs;
    use std::io::{self, Write};
    use std::path::PathBuf;
    use std::process::ExitCode;
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_gpu_core::{
        VrTraceCodec, VrTraceLimits, VrTraceMetadata, VrTraceRecord, VrTraceWriter, encode_trace,
    };
    use viberden_policy::{PolicyProblem, ProblemSeverity};
    use viberden_types::{Platform, TitleId};

    use super::run_cli;

    static E2E_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = E2E_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "viberden-cli-test-{}-{seq}-{label}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("broken pipe"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn s_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn run_cli_handles_help_write_failures_and_policy_errors() {
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            run_cli(&s_args(&["--help"]), Ok(None), &mut out, &mut err),
            ExitCode::SUCCESS
        );
        assert!(
            String::from_utf8(out)
                .unwrap()
                .contains("viberden-cli replay")
        );
        assert_eq!(err, b"");

        let mut info_out = Vec::new();
        assert_eq!(
            run_cli(&s_args(&["build-info"]), Ok(None), &mut info_out, &mut err),
            ExitCode::SUCCESS
        );
        let info_str = String::from_utf8(info_out).unwrap();
        assert!(info_str.starts_with("VibeRden build="));
        assert!(info_str.contains("opt=unknown"));
        assert!(info_str.contains("binary_confirmed=false benchmark_clean=false\n"));
        assert_eq!(err, b"");

        let mut schema_out = Vec::new();
        assert_eq!(
            run_cli(
                &s_args(&["control", "--schema"]),
                Ok(None),
                &mut schema_out,
                &mut err
            ),
            ExitCode::SUCCESS
        );
        let schema_str = String::from_utf8(schema_out).unwrap();
        assert!(schema_str.contains("\"methods\"") && schema_str.ends_with('\n'));
        assert_eq!(err, b"");

        let mut fail_out = FailingWriter;
        assert_eq!(
            run_cli(&s_args(&["--help"]), Ok(None), &mut fail_out, &mut err),
            ExitCode::FAILURE
        );
        assert_ne!(err, b"");

        err.clear();
        let mut out2 = Vec::new();
        assert_eq!(
            run_cli(&s_args(&["bad-cmd"]), Ok(None), &mut out2, &mut err),
            ExitCode::FAILURE
        );
        assert_ne!(err, b"");

        err.clear();
        let tmp = TempDir::new("policy_err");
        let out_dir = tmp.0.join("out");
        let policy_err = Err(PolicyProblem {
            severity: ProblemSeverity::Error,
            policy: String::from("VIBERDEN_POLICY"),
            message: String::from("invalid UTF-8"),
        });
        let args = s_args(&[
            "replay",
            "--synthetic-clear-quad",
            "--out",
            &out_dir.to_string_lossy(),
        ]);
        assert_eq!(
            run_cli(&args, policy_err, &mut out2, &mut err),
            ExitCode::FAILURE
        );
        assert_ne!(err, b"");
        assert!(!out_dir.exists());

        // `run` and `inspect` fail closed on missing files and invalid `--sd-dir`.
        err.clear();
        assert_eq!(
            run_cli(
                &s_args(&["run", "nxdiag.nro", "--sd-dir", &tmp.0.to_string_lossy()]),
                Ok(None),
                &mut out2,
                &mut err
            ),
            ExitCode::FAILURE
        );
        assert!(String::from_utf8_lossy(&err).contains("failed to open NRO"));

        err.clear();
        assert_eq!(
            run_cli(
                &s_args(&[
                    "run",
                    "nxdiag.nro",
                    "--sd-dir",
                    &tmp.0.join("missing-sd").to_string_lossy()
                ]),
                Ok(None),
                &mut out2,
                &mut err
            ),
            ExitCode::FAILURE
        );
        assert!(String::from_utf8_lossy(&err).contains("invalid `--sd-dir`"));

        err.clear();
        assert_eq!(
            run_cli(
                &s_args(&["inspect", "nxdiag.nro", "--json"]),
                Ok(None),
                &mut out2,
                &mut err
            ),
            ExitCode::FAILURE
        );
        assert!(String::from_utf8_lossy(&err).contains("failed to read"));
    }

    fn extract_hashes(report: &str) -> Vec<String> {
        report
            .lines()
            .filter_map(|l| l.split("xxh3=").nth(1))
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn run_cli_headless_llvmpipe_synthetic_round_trip_and_file_limits() {
        let tmp = TempDir::new("e2e_ok");
        let rec_b = tmp.0.join("nested").join("b.vrtrace");
        let out_a = tmp.0.join("out_a");
        let (mut stdout_a, mut stderr_a) = (Vec::new(), Vec::new());
        let args_a = s_args(&[
            "replay",
            "--synthetic-clear-quad",
            "--frames",
            "3",
            "--width",
            "64",
            "--height",
            "64",
            "--validation",
            "--record",
            &rec_b.to_string_lossy(),
            "--record-from",
            "2",
            "--out",
            &out_a.to_string_lossy(),
        ]);
        assert_eq!(
            run_cli(&args_a, Ok(None), &mut stdout_a, &mut stderr_a),
            ExitCode::SUCCESS,
            "stderr: {}",
            String::from_utf8_lossy(&stderr_a)
        );
        let text_a = String::from_utf8(stdout_a).unwrap();
        assert_eq!(
            fs::read_to_string(out_a.join("summary.txt")).unwrap(),
            text_a
        );
        assert_ne!(
            fs::read_to_string(out_a.join("hashes.txt")).unwrap().trim(),
            ""
        );
        assert!(fs::metadata(&rec_b).unwrap().len() > 0);
        for dir in [&out_a, rec_b.parent().unwrap()] {
            let leftovers = fs::read_dir(dir)
                .unwrap()
                .filter_map(Result::ok)
                .filter(|e| e.file_name().to_string_lossy().contains(".viberden-tmp-"))
                .count();
            assert_eq!(leftovers, 0);
        }
        assert!(text_a.contains("frames: 3\n"));
        assert!(text_a.contains("validation=true validation_errors=0 "));
        assert!(text_a.contains("round_trip: status=ok from_frame=2 compared=2\n"));
        let hashes_a = extract_hashes(&text_a);
        assert_eq!(hashes_a.len(), 3);

        let out_b = tmp.0.join("out_b");
        let (mut stdout_b, mut stderr_b) = (Vec::new(), Vec::new());
        let args_b = s_args(&[
            "replay",
            &rec_b.to_string_lossy(),
            "--validation",
            "--out",
            &out_b.to_string_lossy(),
        ]);
        assert_eq!(
            run_cli(&args_b, Ok(None), &mut stdout_b, &mut stderr_b),
            ExitCode::SUCCESS
        );
        let text_b = String::from_utf8(stdout_b).unwrap();
        assert!(text_b.contains("frames: 2\n"));
        assert_eq!(extract_hashes(&text_b), hashes_a[1..]);

        for (limit, expected_code, expected_frames) in [
            ("2", ExitCode::SUCCESS, Some("frames: 2\n")),
            ("1", ExitCode::SUCCESS, Some("frames: 1\n")),
            ("3", ExitCode::FAILURE, None),
        ] {
            let out_lim = tmp.0.join(format!("out_lim_{limit}"));
            let (mut so, mut se) = (Vec::new(), Vec::new());
            let args_lim = s_args(&[
                "replay",
                &rec_b.to_string_lossy(),
                "--frames",
                limit,
                "--out",
                &out_lim.to_string_lossy(),
            ]);
            assert_eq!(
                run_cli(&args_lim, Ok(None), &mut so, &mut se),
                expected_code
            );
            if let Some(needle) = expected_frames {
                assert!(String::from_utf8(so).unwrap().contains(needle));
            } else {
                assert!(!out_lim.exists());
            }
        }
    }

    #[test]
    fn run_cli_rejects_zero_frame_corrupt_colliding_and_unwritable_outputs() {
        let tmp = TempDir::new("e2e_err");
        let empty_trace = tmp.0.join("empty.vrtrace");
        let meta = VrTraceMetadata {
            trace_revision: 1,
            producer_build: String::from("test"),
            platform: Platform::Switch1,
            title_id: TitleId::new(0),
            memory_layout: String::from("4gb"),
            effective_policies: String::new(),
            surface_width: 64,
            surface_height: 64,
        };
        let mut writer = VrTraceWriter::new(meta, VrTraceLimits::default()).unwrap();
        writer.push_record(VrTraceRecord::SnapshotEnd).unwrap();
        writer.push_record(VrTraceRecord::End).unwrap();
        let empty_doc = writer.finish().unwrap();
        let empty_bytes = encode_trace(
            &empty_doc,
            VrTraceCodec::Lz4Chunks,
            &VrTraceLimits::default(),
        )
        .unwrap();
        fs::write(&empty_trace, empty_bytes).unwrap();

        let corrupt_trace = tmp.0.join("corrupt.vrtrace");
        fs::write(&corrupt_trace, b"not a vrtrace").unwrap();

        for (trace_path, tag) in [(&empty_trace, "empty"), (&corrupt_trace, "corrupt")] {
            let out_bad = tmp.0.join(format!("out_{tag}"));
            let (mut so, mut se) = (Vec::new(), Vec::new());
            let args_bad = s_args(&[
                "replay",
                &trace_path.to_string_lossy(),
                "--out",
                &out_bad.to_string_lossy(),
            ]);
            assert_eq!(
                run_cli(&args_bad, Ok(None), &mut so, &mut se),
                ExitCode::FAILURE
            );
            assert!(!out_bad.exists());
        }

        let collide_out = tmp.0.join("out_collide");
        let (mut so, mut se) = (Vec::new(), Vec::new());
        let args_col = s_args(&[
            "replay",
            &empty_trace.to_string_lossy(),
            "--record",
            &empty_trace.to_string_lossy(),
            "--out",
            &collide_out.to_string_lossy(),
        ]);
        assert_eq!(
            run_cli(&args_col, Ok(None), &mut so, &mut se),
            ExitCode::FAILURE
        );
        assert!(!collide_out.exists());

        let out_fail = tmp.0.join("out_fail_write");
        let (mut fail_out, mut se) = (FailingWriter, Vec::new());
        let args_fw = s_args(&[
            "replay",
            "--synthetic-clear-quad",
            "--frames",
            "1",
            "--out",
            &out_fail.to_string_lossy(),
        ]);
        assert_eq!(
            run_cli(&args_fw, Ok(None), &mut fail_out, &mut se),
            ExitCode::FAILURE
        );
        assert_ne!(se, b"");
    }

    #[test]
    fn run_cli_preserves_input_bytes_on_output_collisions_without_record() {
        let tmp = TempDir::new("collide_intact");
        let doc = viberden_gpu_core::build_synthetic_clear_quad_trace(1, 32, 32).unwrap();
        let orig_bytes =
            encode_trace(&doc, VrTraceCodec::Lz4Chunks, &VrTraceLimits::default()).unwrap();

        // Direct collisions: input == out/summary.txt and input == out/hashes.txt WITHOUT --record.
        for name in ["summary.txt", "hashes.txt"] {
            let out_dir = tmp.0.join(format!("direct_{name}"));
            fs::create_dir_all(&out_dir).unwrap();
            let input = out_dir.join(name);
            fs::write(&input, &orig_bytes).unwrap();
            let (mut so, mut se) = (Vec::new(), Vec::new());
            let args = s_args(&[
                "replay",
                &input.to_string_lossy(),
                "--out",
                &out_dir.to_string_lossy(),
            ]);
            assert_eq!(
                run_cli(&args, Ok(None), &mut so, &mut se),
                ExitCode::FAILURE
            );
            assert!(String::from_utf8_lossy(&se).contains("path collision"));
            assert_eq!(fs::read(&input).unwrap(), orig_bytes);
        }

        // Symlink and hard-link collisions without --record (and hard-link with --record).
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let input = tmp.0.join("src.vrtrace");
            fs::write(&input, &orig_bytes).unwrap();
            for (kind, name) in [
                ("sym", "summary.txt"),
                ("sym", "hashes.txt"),
                ("hl", "summary.txt"),
                ("hl", "hashes.txt"),
            ] {
                let out_dir = tmp.0.join(format!("{kind}_{name}"));
                fs::create_dir_all(&out_dir).unwrap();
                let dst = out_dir.join(name);
                if kind == "sym" {
                    symlink(&input, &dst).unwrap();
                } else {
                    fs::hard_link(&input, &dst).unwrap();
                }
                let (mut so, mut se) = (Vec::new(), Vec::new());
                let args = s_args(&[
                    "replay",
                    &input.to_string_lossy(),
                    "--out",
                    &out_dir.to_string_lossy(),
                ]);
                assert_eq!(
                    run_cli(&args, Ok(None), &mut so, &mut se),
                    ExitCode::FAILURE
                );
                assert_eq!(fs::read(&input).unwrap(), orig_bytes);
            }

            let hl_rec = tmp.0.join("hl_rec.vrtrace");
            fs::hard_link(&input, &hl_rec).unwrap();
            let out_rec = tmp.0.join("out_hl_rec");
            let (mut so, mut se) = (Vec::new(), Vec::new());
            let args = s_args(&[
                "replay",
                &input.to_string_lossy(),
                "--record",
                &hl_rec.to_string_lossy(),
                "--out",
                &out_rec.to_string_lossy(),
            ]);
            assert_eq!(
                run_cli(&args, Ok(None), &mut so, &mut se),
                ExitCode::FAILURE
            );
            assert!(!out_rec.exists());
            assert_eq!(fs::read(&input).unwrap(), orig_bytes);
        }
    }

    #[test]
    fn extract_log_file_arg_and_run_cli_startup_failure_recording() {
        assert_eq!(
            super::extract_log_file_arg(&s_args(&["run", "game.nsp", "--log-file", "out.log"])),
            Some(PathBuf::from("out.log"))
        );
        assert_eq!(
            super::extract_log_file_arg(&s_args(&["run", "game.nsp", "--log-file=eq.log"])),
            Some(PathBuf::from("eq.log"))
        );
        assert_eq!(
            super::extract_log_file_arg(&s_args(&["run", "game.nsp", "--log-file="])),
            None
        );
        assert_eq!(
            super::extract_log_file_arg(&s_args(&["run", "game.nsp", "--log-file"])),
            None
        );
        assert_eq!(
            super::extract_log_file_arg(&s_args(&["run", "game.nsp"])),
            None
        );

        let tmp = TempDir::new("startup_fail_log");
        let log_path = tmp.0.join("early_fail.log");
        let (mut so, mut se) = (Vec::new(), Vec::new());
        let args = s_args(&[
            "run",
            &tmp.0.join("missing.nsp").to_string_lossy(),
            "--log-file",
            &log_path.to_string_lossy(),
        ]);
        assert_eq!(
            run_cli(&args, Ok(None), &mut so, &mut se),
            ExitCode::FAILURE
        );
        let log_txt = fs::read_to_string(&log_path).unwrap();
        assert!(
            log_txt.contains("[Stop] reason=failed_to_start"),
            "log={log_txt}"
        );
        assert!(log_txt.contains("[Exit] status=unclean"), "log={log_txt}");

        // Refusing to overwrite a non-session-log file surfaces the error on stderr without clobbering.
        let foreign = tmp.0.join("foreign.bin");
        fs::write(&foreign, b"PFS0keep").unwrap();
        let (mut so2, mut se2) = (Vec::new(), Vec::new());
        let args2 = s_args(&[
            "run",
            &tmp.0.join("missing.nsp").to_string_lossy(),
            "--log-file",
            &foreign.to_string_lossy(),
        ]);
        assert_eq!(
            run_cli(&args2, Ok(None), &mut so2, &mut se2),
            ExitCode::FAILURE
        );
        assert_eq!(fs::read(&foreign).unwrap(), b"PFS0keep");
        let se2_txt = String::from_utf8(se2).unwrap();
        assert!(se2_txt.contains("not a session log"), "stderr={se2_txt}");
    }

    #[test]
    fn run_cli_with_config_emits_config_warnings_unless_no_config() {
        let tmp = TempDir::new("cfg_warnings");
        let dirs = viberden_session::UserDataDirs::resolve(&viberden_session::UserDataEnv {
            viberden_user_dir: Some(tmp.0.as_os_str()),
            is_windows: cfg!(windows),
            ..viberden_session::UserDataEnv::default()
        });
        fs::create_dir_all(dirs.config_dir()).unwrap();
        fs::write(dirs.gui_config_file(), "bad_line_no_equals\n").unwrap();
        let persisted = super::user_config::load_persisted_config_from_dirs(&dirs, None);
        assert_eq!(persisted.warnings.len(), 1);

        let missing = tmp.0.join("missing.nro").to_string_lossy().into_owned();
        let (mut so, mut se) = (Vec::new(), Vec::new());
        assert_eq!(
            super::run_cli_with_config(
                &s_args(&["run", &missing]),
                Ok(None),
                &persisted,
                false,
                &mut so,
                &mut se
            ),
            ExitCode::FAILURE
        );
        let se_txt = String::from_utf8(se).unwrap();
        assert!(
            se_txt.contains("warning: invalid config"),
            "stderr={se_txt}"
        );

        let (mut out_nc, mut err_nc) = (Vec::new(), Vec::new());
        assert_eq!(
            super::run_cli_with_config(
                &s_args(&["run", &missing, "--no-config"]),
                Ok(None),
                &persisted,
                false,
                &mut out_nc,
                &mut err_nc
            ),
            ExitCode::FAILURE
        );
        let err_nc_txt = String::from_utf8(err_nc).unwrap();
        assert!(
            !err_nc_txt.contains("warning: invalid config"),
            "stderr={err_nc_txt}"
        );
    }
}
