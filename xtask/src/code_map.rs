//! Code map (`cargo xtask map`): crate, module and the first sentence of each file's `//!` docs.
//!
//! Generated from the sources on every run, so there is no index to keep up to date. Kept free
//! of filesystem I/O like [`crate::rules`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// One Rust file of a crate; `path` is relative to the crate directory, with `/` separators.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SourceFile {
    pub(crate) path: String,
    pub(crate) summary: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CrateSources {
    pub(crate) name: String,
    pub(crate) dir: String,
    pub(crate) files: Vec<SourceFile>,
}

/// First sentence of the file-level `//!` docs, or `None` when the file has none.
pub(crate) fn module_summary(source: &str) -> Option<String> {
    let paragraph = source
        .lines()
        .skip_while(|line| !line.starts_with("//!"))
        .map_while(|line| line.strip_prefix("//!"))
        .map(str::trim)
        .skip_while(|text| text.is_empty())
        .take_while(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    // Intra-doc links only add noise outside rustdoc.
    let paragraph = paragraph.replace("[`", "`").replace("`]", "`");
    if paragraph.is_empty() {
        return None;
    }
    Some(first_sentence(&paragraph).to_owned())
}

/// Ends at a period before a capital, so `e.g. x`, `main.rs` and `1.3` do not cut the sentence.
fn first_sentence(text: &str) -> &str {
    text.match_indices(". ")
        .find_map(|(at, _)| {
            let (sentence, rest) = text.split_at_checked(at.saturating_add(1))?;
            let next = rest.trim_start().chars().next()?;
            (next.is_uppercase() || matches!(next, '`' | '(' | '[')).then_some(sentence)
        })
        .unwrap_or(text)
}

/// Repository paths of the files without `//!` docs, which the map could not describe.
pub(crate) fn undocumented_files(crates: &[CrateSources]) -> Vec<String> {
    crates
        .iter()
        .flat_map(|krate| {
            krate
                .files
                .iter()
                .filter(|file| file.summary.is_none())
                .map(|file| format!("{}/{}", krate.dir, file.path))
        })
        .collect()
}

/// Path of the module inside its crate; empty for the crate root (`lib.rs`).
fn module_path(file_path: &str) -> Vec<&str> {
    let path = file_path.strip_prefix("src/").unwrap_or(file_path);
    let path = path.strip_suffix(".rs").unwrap_or(path);
    if path == "lib" {
        return Vec::new();
    }
    let mut segments: Vec<&str> = path.split('/').collect();
    if segments.last() == Some(&"mod") {
        segments.pop();
    }
    segments
}

fn crate_modules(krate: &CrateSources) -> BTreeMap<Vec<&str>, Option<&str>> {
    let has_lib = krate.files.iter().any(|file| file.path == "src/lib.rs");
    let mut modules = BTreeMap::from([(Vec::new(), None)]);
    for file in &krate.files {
        let mut path = module_path(&file.path);
        if !has_lib && file.path == "src/main.rs" {
            path.clear();
        }
        let mut parent = path.clone();
        while parent.pop().is_some() {
            modules.entry(parent.clone()).or_insert(None);
        }
        let summary = modules.entry(path).or_insert(None);
        *summary = summary.or(file.summary.as_deref());
    }
    modules
}

/// Modules that contain `needle` in their path or summary, plus the parents that locate them.
fn select_modules<'a>(
    crate_name: &str,
    modules: &BTreeMap<Vec<&'a str>, Option<&'a str>>,
    needle: &str,
) -> BTreeSet<Vec<&'a str>> {
    let mut shown = BTreeSet::new();
    for (path, summary) in modules {
        let full_path = format!("{crate_name}/{}", path.join("/")).to_lowercase();
        let in_summary = summary.is_some_and(|text| text.to_lowercase().contains(needle));
        if full_path.contains(needle) || in_summary {
            let mut path = path.clone();
            shown.insert(path.clone());
            while path.pop().is_some() {
                shown.insert(path.clone());
            }
        }
    }
    shown
}

/// Renders the tree. `filter` is a crate name (`viberden-` optional) or any text found in a
/// module path or summary.
pub(crate) fn render_map(crates: &[CrateSources], filter: Option<&str>) -> Result<String, String> {
    let needle = filter.unwrap_or_default().to_lowercase();
    let is_named = |krate: &CrateSources| {
        krate.name == needle || krate.name.strip_prefix("viberden-") == Some(needle.as_str())
    };
    let whole_crate = crates.iter().find(|krate| is_named(krate));

    let mut out = String::new();
    for krate in crates {
        if whole_crate.is_some_and(|named| named.name != krate.name) {
            continue;
        }
        let modules = crate_modules(krate);
        let shown = if whole_crate.is_some() {
            modules.keys().cloned().collect()
        } else {
            select_modules(&krate.name, &modules, &needle)
        };
        render_crate(&mut out, krate, &modules, &shown);
    }
    if out.is_empty() {
        return Err(format!("no crate or module matches `{needle}`"));
    }
    Ok(out)
}

fn render_crate(
    out: &mut String,
    krate: &CrateSources,
    modules: &BTreeMap<Vec<&str>, Option<&str>>,
    shown: &BTreeSet<Vec<&str>>,
) {
    let rows: Vec<(String, &str)> = modules
        .iter()
        .filter(|(path, _)| shown.contains(*path))
        .map(|(path, summary)| {
            let label = path.last().map_or_else(
                || format!("{} ({})", krate.name, krate.dir),
                |name| {
                    let is_parent = modules
                        .keys()
                        .any(|other| other.len() > path.len() && other.starts_with(path));
                    let slash = if is_parent { "/" } else { "" };
                    format!("{}{name}{slash}", "  ".repeat(path.len()))
                },
            );
            (label, summary.unwrap_or_default())
        })
        .collect();
    // The crate line is much longer than the module names, so it does not set the column.
    let width = rows
        .iter()
        .skip(1)
        .map(|(label, _)| label.len())
        .max()
        .unwrap_or(0);
    if !rows.is_empty() && !out.is_empty() {
        out.push('\n');
    }
    for (label, summary) in rows {
        let line = format!("{label:width$}  {summary}");
        // Writing to a `String` cannot fail.
        let _ = writeln!(out, "{}", line.trim_end());
    }
}

#[cfg(test)]
mod tests {
    use super::{CrateSources, SourceFile, module_summary, render_map, undocumented_files};

    fn krate(name: &str, files: &[(&str, Option<&str>)]) -> CrateSources {
        CrateSources {
            name: name.to_owned(),
            dir: format!("crates/{name}"),
            files: files
                .iter()
                .map(|(path, summary)| SourceFile {
                    path: (*path).to_owned(),
                    summary: summary.map(str::to_owned),
                })
                .collect(),
        }
    }

    fn sample() -> Vec<CrateSources> {
        vec![
            krate(
                "viberden-gpu-vk",
                &[
                    ("build.rs", Some("Build script.")),
                    ("src/lib.rs", Some("Vulkan backend.")),
                    ("src/main.rs", Some("Helper binary.")),
                    ("src/sink.rs", Some("Draw sink.")),
                    ("src/sink/clear.rs", Some("Depth clears.")),
                    ("src/sink/tests/mod.rs", Some("Sink tests.")),
                    ("src/sink_state.rs", Some("Fixed state.")),
                    ("tests/smoke.rs", Some("Opens a device.")),
                ],
            ),
            krate(
                "viberden-gui",
                &[
                    ("src/main.rs", Some("Launcher that draws with gpu-vk.")),
                    ("src/theme.rs", Some("Colours.")),
                ],
            ),
        ]
    }

    #[test]
    fn module_summary_takes_the_first_sentence_of_the_file_docs() {
        let source = "#![forbid(unsafe_code)]\n// License.\n\n//!\n//! Reads [`Tic`] headers, e.g. from\n//! `main.rs` on Vulkan 1.3. Second sentence.\n//!\n//! Next paragraph.\nuse x;\n";
        assert_eq!(
            module_summary(source).as_deref(),
            Some("Reads `Tic` headers, e.g. from `main.rs` on Vulkan 1.3.")
        );
        for (source, expected) in [
            ("//! No period\nfn a() {}\n//! Later.\n", "No period"),
            ("//! One. `two` starts code.", "One."),
            ("//! One. (Aside.)", "One."),
            ("//! One. [Link](x).", "One."),
        ] {
            assert_eq!(module_summary(source).as_deref(), Some(expected));
        }
    }

    #[test]
    fn module_summary_ignores_files_without_file_level_docs() {
        for source in [
            "",
            "//!\n//!\nfn a() {}\n",
            "/// Item docs.\nfn a() {}\n",
            "mod inner {\n    //! Inner module docs.\n}\n",
        ] {
            assert_eq!(module_summary(source), None);
        }
    }

    #[test]
    fn undocumented_files_reports_repository_paths() {
        let crates = [krate(
            "viberden-hos",
            &[
                ("src/lib.rs", Some("Kernel.")),
                ("src/ipc/wire.rs", None),
                ("build.rs", None),
            ],
        )];
        assert_eq!(
            undocumented_files(&crates),
            [
                "crates/viberden-hos/src/ipc/wire.rs",
                "crates/viberden-hos/build.rs"
            ]
        );
        assert_eq!(undocumented_files(&sample()), Vec::<String>::new());
    }

    #[test]
    fn render_map_prints_every_crate_as_a_tree() {
        let expected = "\
viberden-gpu-vk (crates/viberden-gpu-vk)  Vulkan backend.
  build       Build script.
  main        Helper binary.
  sink/       Draw sink.
    clear     Depth clears.
    tests     Sink tests.
  sink_state  Fixed state.
  tests/
    smoke     Opens a device.

viberden-gui (crates/viberden-gui)  Launcher that draws with gpu-vk.
  theme  Colours.
";
        assert_eq!(render_map(&sample(), None).as_deref(), Ok(expected));
    }

    #[test]
    fn render_map_filters_by_crate_path_or_summary() {
        let crates = sample();
        // An exact crate name wins over the other crate that only mentions it.
        for name in ["gpu-vk", "viberden-gpu-vk"] {
            let map = render_map(&crates, Some(name)).unwrap();
            assert!(map.contains("  sink_state  Fixed state.\n"));
            assert!(!map.contains("viberden-gui"));
        }
        // A match in the summary keeps the parents that locate it, and nothing else.
        assert_eq!(
            render_map(&crates, Some("DEPTH")).as_deref(),
            Ok("\
viberden-gpu-vk (crates/viberden-gpu-vk)  Vulkan backend.
  sink/    Draw sink.
    clear  Depth clears.
")
        );
        // A match in the path brings the modules below it.
        let by_path = render_map(&crates, Some("gpu-vk/sink/")).unwrap();
        assert!(by_path.contains("    clear  Depth clears.\n    tests  Sink tests.\n"));
        assert!(!by_path.contains("sink_state"));
        assert!(render_map(&crates, Some("nothing-like-this")).is_err());
    }
}
