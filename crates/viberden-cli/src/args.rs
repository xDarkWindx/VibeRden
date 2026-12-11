//! Pure fail-closed CLI argument parser for `viberden-cli`.

use std::num::{NonZeroU32, NonZeroU64};
use std::path::PathBuf;
use std::slice;
use std::str::FromStr;

use viberden_gpu_core::MAX_TARGET_DIMENSION;

pub(crate) const DEFAULT_SYNTHETIC_FRAMES: u32 = 3;
pub(crate) const DEFAULT_SYNTHETIC_WIDTH: u32 = 64;
pub(crate) const DEFAULT_SYNTHETIC_HEIGHT: u32 = 64;
pub(crate) const MAX_SYNTHETIC_FRAMES: u32 = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CliCommand {
    Help,
    BuildInfo,
    Replay(ReplayArgs),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TraceInput {
    File(PathBuf),
    SyntheticClearQuad {
        frames: NonZeroU32,
        width: NonZeroU32,
        height: NonZeroU32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RecordArgs {
    pub(crate) out_trace: PathBuf,
    pub(crate) from_frame: NonZeroU64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReplayArgs {
    pub(crate) input: TraceInput,
    pub(crate) out_dir: PathBuf,
    pub(crate) frame_limit: Option<NonZeroU32>,
    pub(crate) validation: bool,
    pub(crate) record: Option<RecordArgs>,
}

pub(crate) const fn usage() -> &'static str {
    "Usage:\n  \
     viberden-cli replay (<trace.vrtrace> | --synthetic-clear-quad) --out <dir> \\\n    \
     [--frames N] [--width W] [--height H] [--validation] \\\n    \
     [--record <out.vrtrace>] [--record-from K]\n  \
     viberden-cli build-info\n  \
     viberden-cli --help\n"
}

const fn nz32(v: u32) -> NonZeroU32 {
    NonZeroU32::MIN.saturating_add(v.saturating_sub(1))
}

fn next_arg<'a>(it: &mut slice::Iter<'a, String>, flag: &str) -> Result<&'a str, String> {
    it.next()
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for `{flag}`"))
}

fn set_once<T>(slot: &mut Option<T>, val: T, flag: &str) -> Result<(), String> {
    if slot.replace(val).is_some() {
        return Err(format!("duplicate `{flag}`"));
    }
    Ok(())
}

fn set_bool(slot: &mut bool, flag: &str) -> Result<(), String> {
    if *slot {
        return Err(format!("duplicate `{flag}`"));
    }
    *slot = true;
    Ok(())
}

fn parse_path(raw: &str, label: &str) -> Result<PathBuf, String> {
    if raw.is_empty() || raw.contains('\0') || raw.starts_with('-') {
        return Err(format!("invalid path for `{label}`: `{raw}`"));
    }
    Ok(PathBuf::from(raw))
}

fn parse_num<T: FromStr>(raw: &str, flag: &str) -> Result<T, String> {
    raw.parse()
        .map_err(|_| format!("invalid `{flag}`: `{raw}`"))
}

fn parse_dim(raw: &str, flag: &str) -> Result<NonZeroU32, String> {
    let v: NonZeroU32 = parse_num(raw, flag)?;
    if v.get() > MAX_TARGET_DIMENSION {
        return Err(format!("`{flag}` exceeds {MAX_TARGET_DIMENSION}"));
    }
    Ok(v)
}

pub(crate) fn parse_args(args: &[String]) -> Result<CliCommand, String> {
    let Some((first, rest)) = args.split_first() else {
        return Err(format!("missing subcommand.\n\n{}", usage()));
    };
    match first.as_str() {
        "-h" | "--help" | "help" => {
            return rest
                .is_empty()
                .then_some(CliCommand::Help)
                .ok_or_else(|| format!("unexpected arguments after `{first}`"));
        }
        "build-info" | "--version" | "-V" => {
            return rest
                .is_empty()
                .then_some(CliCommand::BuildInfo)
                .ok_or_else(|| format!("unexpected arguments after `{first}`"));
        }
        "replay" => {}
        other => return Err(format!("unknown subcommand `{other}`")),
    }
    if let [only] = rest
        && matches!(only.as_str(), "-h" | "--help")
    {
        return Ok(CliCommand::Help);
    }

    let (mut synthetic, mut validation) = (false, false);
    let (mut file, mut out, mut rec) = (None, None, None);
    let (mut frames, mut width, mut height, mut from) = (None, None, None, None);
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--synthetic-clear-quad" => set_bool(&mut synthetic, arg)?,
            "--validation" => set_bool(&mut validation, arg)?,
            "--out" => set_once(&mut out, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--record" => set_once(&mut rec, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--record-from" => set_once(&mut from, parse_num(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--frames" => set_once(&mut frames, parse_num(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--width" => set_once(&mut width, parse_dim(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--height" => set_once(&mut height, parse_dim(next_arg(&mut it, arg)?, arg)?, arg)?,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}`")),
            pos => set_once(&mut file, parse_path(pos, "<trace>")?, "<trace>")?,
        }
    }

    let out_dir = out.ok_or_else(|| String::from("missing required `--out <dir>`"))?;
    if from.is_some() && rec.is_none() {
        return Err(String::from("`--record-from` requires `--record`"));
    }
    let record = rec.map(|out_trace| RecordArgs {
        out_trace,
        from_frame: from.unwrap_or(NonZeroU64::MIN),
    });
    let (input, frame_limit) = match (synthetic, file) {
        (true, None) => {
            let f = frames.unwrap_or(nz32(DEFAULT_SYNTHETIC_FRAMES));
            if f.get() > MAX_SYNTHETIC_FRAMES {
                return Err(format!("`--frames` exceeds {MAX_SYNTHETIC_FRAMES}"));
            }
            if let Some(r) = &record
                && r.from_frame.get() > u64::from(f.get())
            {
                return Err(String::from("`--record-from` exceeds synthetic `--frames`"));
            }
            (
                TraceInput::SyntheticClearQuad {
                    frames: f,
                    width: width.unwrap_or(nz32(DEFAULT_SYNTHETIC_WIDTH)),
                    height: height.unwrap_or(nz32(DEFAULT_SYNTHETIC_HEIGHT)),
                },
                None,
            )
        }
        (false, Some(path)) => {
            if width.is_some() || height.is_some() {
                return Err(String::from("`--width`/`--height` require synthetic mode"));
            }
            if frames.is_some() && record.is_some() {
                return Err(String::from(
                    "`--frames` conflicts with `--record` on files",
                ));
            }
            (TraceInput::File(path), frames)
        }
        _ => {
            return Err(String::from(
                "specify `<trace>` or `--synthetic-clear-quad`",
            ));
        }
    };
    Ok(CliCommand::Replay(ReplayArgs {
        input,
        out_dir,
        frame_limit,
        validation,
        record,
    }))
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};
    use std::path::PathBuf;

    use viberden_gpu_core::MAX_TARGET_DIMENSION;

    use super::{
        CliCommand, DEFAULT_SYNTHETIC_FRAMES, DEFAULT_SYNTHETIC_HEIGHT, DEFAULT_SYNTHETIC_WIDTH,
        MAX_SYNTHETIC_FRAMES, RecordArgs, ReplayArgs, TraceInput, parse_args, usage,
    };

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn help_forms_and_extra_argument_rejection() {
        assert!(usage().contains("viberden-cli replay"));
        assert!(usage().ends_with('\n'));
        for help in [
            &["-h"][..],
            &["--help"],
            &["help"],
            &["replay", "-h"],
            &["replay", "--help"],
        ] {
            assert_eq!(parse_args(&args(help)), Ok(CliCommand::Help));
        }
        for info in [&["build-info"][..], &["--version"], &["-V"]] {
            assert_eq!(parse_args(&args(info)), Ok(CliCommand::BuildInfo));
        }
        for bad in [
            &[][..],
            &["unknown"],
            &["help", "extra"],
            &["--help", "extra"],
            &["-h", "extra"],
            &["build-info", "extra"],
            &["--version", "extra"],
            &["-V", "extra"],
            &["replay", "--help", "extra"],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn synthetic_defaults_overrides_and_file_replay_modes() {
        let syn_default =
            parse_args(&args(&["replay", "--synthetic-clear-quad", "--out", "out"])).unwrap();
        assert_eq!(
            syn_default,
            CliCommand::Replay(ReplayArgs {
                input: TraceInput::SyntheticClearQuad {
                    frames: NonZeroU32::new(DEFAULT_SYNTHETIC_FRAMES).unwrap(),
                    width: NonZeroU32::new(DEFAULT_SYNTHETIC_WIDTH).unwrap(),
                    height: NonZeroU32::new(DEFAULT_SYNTHETIC_HEIGHT).unwrap(),
                },
                out_dir: PathBuf::from("out"),
                frame_limit: None,
                validation: false,
                record: None,
            })
        );

        let syn_max = parse_args(&args(&[
            "replay",
            "--synthetic-clear-quad",
            "--frames",
            &MAX_SYNTHETIC_FRAMES.to_string(),
            "--width",
            &MAX_TARGET_DIMENSION.to_string(),
            "--height",
            &MAX_TARGET_DIMENSION.to_string(),
            "--validation",
            "--record",
            "b.vrtrace",
            "--record-from",
            &MAX_SYNTHETIC_FRAMES.to_string(),
            "--out",
            "out_dir",
        ]))
        .unwrap();
        assert_eq!(
            syn_max,
            CliCommand::Replay(ReplayArgs {
                input: TraceInput::SyntheticClearQuad {
                    frames: NonZeroU32::new(MAX_SYNTHETIC_FRAMES).unwrap(),
                    width: NonZeroU32::new(MAX_TARGET_DIMENSION).unwrap(),
                    height: NonZeroU32::new(MAX_TARGET_DIMENSION).unwrap(),
                },
                out_dir: PathBuf::from("out_dir"),
                frame_limit: None,
                validation: true,
                record: Some(RecordArgs {
                    out_trace: PathBuf::from("b.vrtrace"),
                    from_frame: NonZeroU64::new(u64::from(MAX_SYNTHETIC_FRAMES)).unwrap(),
                }),
            })
        );

        let file_limit = parse_args(&args(&[
            "replay",
            "a.vrtrace",
            "--frames",
            "100",
            "--out",
            "out",
        ]))
        .unwrap();
        assert_eq!(
            file_limit,
            CliCommand::Replay(ReplayArgs {
                input: TraceInput::File(PathBuf::from("a.vrtrace")),
                out_dir: PathBuf::from("out"),
                frame_limit: Some(NonZeroU32::new(100).unwrap()),
                validation: false,
                record: None,
            })
        );

        let file_rec = parse_args(&args(&[
            "replay",
            "a.vrtrace",
            "--record",
            "b.vrtrace",
            "--out",
            "out",
        ]))
        .unwrap();
        assert_eq!(
            file_rec,
            CliCommand::Replay(ReplayArgs {
                input: TraceInput::File(PathBuf::from("a.vrtrace")),
                out_dir: PathBuf::from("out"),
                frame_limit: None,
                validation: false,
                record: Some(RecordArgs {
                    out_trace: PathBuf::from("b.vrtrace"),
                    from_frame: NonZeroU64::new(1).unwrap(),
                }),
            })
        );
    }

    fn assert_bad_cases(cases: &[&[&str]]) {
        for &case in cases {
            assert!(parse_args(&args(case)).is_err(), "expected err: {case:?}");
        }
    }

    #[test]
    fn rejects_flag_swallowing_bad_paths_and_missing_or_duplicate_flags() {
        let unk_err = parse_args(&args(&[
            "replay",
            "--synthetic-clear-quad",
            "--unknown",
            "--out",
            "out",
        ]))
        .unwrap_err();
        assert!(unk_err.contains("unknown flag"), "got: {unk_err}");
        assert_bad_cases(&[
            &["replay", "--out", "out"],
            &["replay", "--synthetic-clear-quad"],
            &[
                "replay",
                "--synthetic-clear-quad",
                "a.vrtrace",
                "--out",
                "out",
            ],
            &["replay", "a.vrtrace", "b.vrtrace", "--out", "out"],
            &["replay", "--synthetic-clear-quad", "--out", "--validation"],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "--validation",
                "--out",
                "out",
            ],
            &["replay", "--synthetic-clear-quad", "--out", ""],
            &["replay", "--synthetic-clear-quad", "--out", "bad\0dir"],
            &["replay", "", "--out", "out"],
            &["replay", "bad\0.vrtrace", "--out", "out"],
            &["replay", "--synthetic-clear-quad", "--out"],
            &["replay", "--synthetic-clear-quad", "--record"],
            &["replay", "--synthetic-clear-quad", "--record-from"],
            &["replay", "--synthetic-clear-quad", "--frames"],
            &["replay", "--synthetic-clear-quad", "--width"],
            &["replay", "--synthetic-clear-quad", "--height"],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--unknown",
                "--out",
                "out",
            ],
        ]);
    }

    #[test]
    fn rejects_duplicate_flags() {
        assert_bad_cases(&[
            &[
                "replay",
                "--synthetic-clear-quad",
                "--synthetic-clear-quad",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--validation",
                "--validation",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--out",
                "a",
                "--out",
                "b",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--frames",
                "2",
                "--frames",
                "3",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--width",
                "64",
                "--width",
                "64",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--height",
                "64",
                "--height",
                "64",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "a",
                "--record",
                "b",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "a",
                "--record-from",
                "1",
                "--record-from",
                "2",
                "--out",
                "out",
            ],
        ]);
    }

    #[test]
    fn rejects_invalid_cross_flag_combinations_and_numeric_bounds() {
        assert_bad_cases(&[
            &["replay", "a.vrtrace", "--width", "64", "--out", "out"],
            &["replay", "a.vrtrace", "--height", "64", "--out", "out"],
            &[
                "replay",
                "a.vrtrace",
                "--frames",
                "2",
                "--record",
                "b.vrtrace",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record-from",
                "2",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "b.vrtrace",
                "--record-from",
                "4",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "b.vrtrace",
                "--record-from",
                "0",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--frames",
                "0",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--frames",
                "65",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--width",
                "0",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--width",
                "4097",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--height",
                "0",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--height",
                "4097",
                "--out",
                "out",
            ],
        ]);
    }
}
