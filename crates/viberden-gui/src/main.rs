#![deny(unsafe_code)]

//! Minimal, friendly, zero-bloat native Windows GUI for VibeRden powered by Vibeden v1 themes.

mod app;
mod assets;
mod bar_menus;
mod clock;
mod emuamp_view;
mod flex;
mod game_props;
mod game_view;
mod gamepad;
mod library;
mod metadata;
mod nine_slice;
mod overlay_view;
mod package_scan;
mod playtime;
mod process_usage;
mod runner;
mod settings_page;
mod settings_ui;
mod skin;
mod standard_view;
mod state_bar;
mod states;
mod themed_view;
mod win32_viewport;

use std::io::{self, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;

use eframe::egui;

fn main() -> ExitCode {
    let launch = match parse_launch() {
        Ok(launch) => launch,
        Err(err) => {
            let _ = writeln!(io::stderr().lock(), "viberden-gui: {err}");
            return ExitCode::FAILURE;
        }
    };
    let title = format!("VibeRden ({})", viberden_build_info::CURRENT.version_tag());
    if launch.is_some() {
        let _ = writeln!(
            io::stdout().lock(),
            "[GUI] build={}",
            viberden_build_info::CURRENT.version_tag()
        );
    }
    let mut viewport = egui::ViewportBuilder::default()
        .with_title(title)
        .with_inner_size([1160.0, 740.0])
        .with_min_inner_size([820.0, 520.0]);
    if std::env::var_os("VIBERDEN_GUI_HIDDEN").is_some_and(|v| !v.is_empty() && v != "0") {
        viewport = viewport
            .with_position([-4000.0, 0.0])
            .with_active(false)
            .with_taskbar(false);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..eframe::NativeOptions::default()
    };

    match eframe::run_native(
        "VibeRden",
        options,
        Box::new(move |cc| {
            let mut app = app::VibeRdenApp::new(cc);
            if let Some((game, options)) = launch {
                app.queue_library_launch(&game, options)?;
            }
            Ok(Box::new(app))
        }),
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let mut stderr = io::stderr().lock();
            let _ = writeln!(stderr, "viberden-gui: failed to launch window: {err}");
            ExitCode::FAILURE
        }
    }
}

struct RunOptions {
    log: PathBuf,
    overrides: Vec<std::ffi::OsString>,
}

fn parse_launch() -> Result<Option<(PathBuf, Option<RunOptions>)>, &'static str> {
    let mut args = std::env::args_os().skip(1);
    let Some(run) = args.next() else {
        return Ok(None);
    };
    let usage =
        "usage: viberden-gui [--run <library-entry-path> [--run-log <path> [-- <run options>...]]]";
    if run != "--run" {
        return Err(usage);
    }
    let game = PathBuf::from(args.next().ok_or(usage)?);
    let log = match args.next() {
        None => None,
        Some(flag) if flag == "--run-log" => {
            let log = PathBuf::from(args.next().ok_or(usage)?);
            if args.next().is_some_and(|s| s != "--") {
                return Err(usage);
            }
            let overrides: Vec<_> = args.collect();
            if overrides.iter().any(|s| s == "--no-config") {
                return Err("library runs require the player's configuration");
            }
            Some(RunOptions { log, overrides })
        }
        Some(_) => return Err(usage),
    };
    Ok(Some((game, log)))
}
