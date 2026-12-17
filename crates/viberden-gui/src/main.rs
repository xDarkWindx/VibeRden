#![deny(unsafe_code)]

//! Minimal, friendly, zero-bloat native Windows GUI for VibeRden powered by Vibeden v1 themes.

mod app;
mod assets;
mod emuamp_view;
mod game_props;
mod gamepad;
mod library;
mod metadata;
mod nine_slice;
mod overlay_view;
mod runner;
mod settings_ui;
mod standard_view;
mod win32_viewport;

use std::io::{self, Write as _};
use std::process::ExitCode;

use eframe::egui;

fn main() -> ExitCode {
    let title = format!("VibeRden ({})", viberden_build_info::CURRENT.version_tag());
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(title)
            .with_inner_size([1160.0, 740.0])
            .with_min_inner_size([820.0, 520.0]),
        ..eframe::NativeOptions::default()
    };

    match eframe::run_native(
        "VibeRden",
        options,
        Box::new(|cc| Ok(Box::new(app::VibeRdenApp::new(cc)))),
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let mut stderr = io::stderr().lock();
            let _ = writeln!(stderr, "viberden-gui: failed to launch window: {err}");
            ExitCode::FAILURE
        }
    }
}
