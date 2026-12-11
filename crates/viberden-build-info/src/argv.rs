//! Pure, `#![forbid(unsafe_code)]`, `const`-capable parser and log sanitizer for final `rustc`
//! argv captured by the controlled `xtask` wrapper (`docs/architecture.md` §10.2).

use std::fmt::Write as _;

/// ASCII Unit Separator (`0x1f`) joining exact `rustc` argv tokens in `VIBERDEN_OBSERVED_RUSTC_ARGV`.
pub const ARGV_SEPARATOR: char = '\x1f';

/// Parsed summary of a final `rustc` command-line invocation observed by the controlled wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ObservedArgvScan<'a> {
    pub(crate) opt_level: &'static str,
    pub(crate) debug_assertions: bool,
    pub(crate) crate_name: Option<&'a str>,
    pub(crate) crate_type_bin_only: bool,
    pub(crate) target: Option<&'a str>,
    pub(crate) input_count: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExpectOperand {
    None,
    Codegen,
    Cfg,
    CrateName,
    CrateType,
    Target,
    SkipOther,
}

pub(crate) const fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    let mut ab = a;
    let mut bb = b;
    while let ([a0, a_rest @ ..], [b0, b_rest @ ..]) = (ab, bb) {
        if *a0 != *b0 {
            return false;
        }
        ab = a_rest;
        bb = b_rest;
    }
    ab.is_empty() && bb.is_empty()
}

pub(crate) const fn str_eq(a: &str, b: &str) -> bool {
    bytes_eq(a.as_bytes(), b.as_bytes())
}

const fn strip_prefix_bytes<'a>(haystack: &'a [u8], prefix: &[u8]) -> Option<&'a [u8]> {
    let mut h = haystack;
    let mut p = prefix;
    while let ([p0, p_rest @ ..], [h0, h_rest @ ..]) = (p, h) {
        if *p0 != *h0 {
            return None;
        }
        p = p_rest;
        h = h_rest;
    }
    if p.is_empty() { Some(h) } else { None }
}

const fn split_once_byte(bytes: &[u8], delim: u8) -> Option<(&[u8], &[u8])> {
    let mut scan = bytes;
    let mut idx = 0usize;
    while let Some((&b, tail)) = scan.split_first() {
        if b == delim {
            let Some((head, rest_with_delim)) = bytes.split_at_checked(idx) else {
                return None;
            };
            let Some((_, after)) = rest_with_delim.split_first() else {
                return None;
            };
            return Some((head, after));
        }
        idx = idx.saturating_add(1);
        scan = tail;
    }
    None
}

const fn next_delim_token(cursor: Option<&[u8]>, delim: u8) -> Option<(&[u8], Option<&[u8]>)> {
    let Some(bytes) = cursor else {
        return None;
    };
    match split_once_byte(bytes, delim) {
        Some((tok, rest)) => Some((tok, Some(rest))),
        None => Some((bytes, None)),
    }
}

const fn contains_byte(bytes: &[u8], needle: u8) -> bool {
    let mut scan = bytes;
    while let Some((&b, tail)) = scan.split_first() {
        if b == needle {
            return true;
        }
        scan = tail;
    }
    false
}

const fn parse_valid_opt_level(val: &[u8]) -> Option<&'static str> {
    match val {
        b"0" => Some("0"),
        b"1" => Some("1"),
        b"2" => Some("2"),
        b"3" => Some("3"),
        b"s" => Some("s"),
        b"z" => Some("z"),
        _ => None,
    }
}

const fn parse_rustc_bool(val: &[u8]) -> Option<bool> {
    match val {
        b"y" | b"yes" | b"on" | b"true" => Some(true),
        b"n" | b"no" | b"off" | b"false" => Some(false),
        _ => None,
    }
}

/// Compares a `-C`/`--codegen` option key against a canonical hyphenated name, treating `-` and `_`
/// equivalently just as `rustc` does.
const fn codegen_key_eq(key: &[u8], canonical: &[u8]) -> bool {
    if key.len() != canonical.len() {
        return false;
    }
    let mut a = key;
    let mut b = canonical;
    while let ([a0, a_rest @ ..], [b0, b_rest @ ..]) = (a, b) {
        let norm_a = if *a0 == b'_' { b'-' } else { *a0 };
        if norm_a != *b0 {
            return false;
        }
        a = a_rest;
        b = b_rest;
    }
    true
}

const fn codegen_key_in(key: &[u8], names: &[&[u8]]) -> bool {
    let mut rest = names;
    while let Some((&canonical, tail)) = rest.split_first() {
        if codegen_key_eq(key, canonical) {
            return true;
        }
        rest = tail;
    }
    false
}

const AMBIGUOUS_CODEGEN_KEYS: &[&[u8]] = &[
    b"help",
    b"llvm-args",
    b"passes",
    b"no-prepopulate-passes",
    b"no-vectorize-loops",
    b"no-vectorize-slp",
    b"instrument-coverage",
    b"profile-generate",
    b"profile-use",
    b"profile-sample-use",
];

const fn is_ambiguous_codegen_key(key: &[u8]) -> bool {
    codegen_key_in(key, AMBIGUOUS_CODEGEN_KEYS)
}

const fn parse_codegen_opt(
    arg: &[u8],
    opt_level: &mut &'static str,
    codegen_dbg: &mut Option<bool>,
) -> bool {
    let (key, val_opt) = match split_once_byte(arg, b'=') {
        Some((k, v)) => (k, Some(v)),
        None => (arg, None),
    };
    if key.is_empty() {
        return false;
    }
    if codegen_key_eq(key, b"opt-level") {
        let Some(raw) = val_opt else {
            return false;
        };
        let Some(level) = parse_valid_opt_level(raw) else {
            return false;
        };
        *opt_level = level;
        return true;
    }
    if codegen_key_eq(key, b"debug-assertions") {
        match val_opt {
            None => {
                *codegen_dbg = Some(true);
                return true;
            }
            Some(raw) => {
                let Some(enabled) = parse_rustc_bool(raw) else {
                    return false;
                };
                *codegen_dbg = Some(enabled);
                return true;
            }
        }
    }
    !is_ambiguous_codegen_key(key)
}

const fn record_unique_str<'a>(slot: &mut Option<&'a str>, raw: &'a [u8]) -> bool {
    if raw.is_empty() {
        return false;
    }
    let Ok(val) = core::str::from_utf8(raw) else {
        return false;
    };
    match *slot {
        None => {
            *slot = Some(val);
            true
        }
        Some(prev) => str_eq(prev, val),
    }
}

const fn parse_crate_types(raw: &[u8], saw_bin: &mut bool, saw_non_bin: &mut bool) -> bool {
    if raw.is_empty() {
        return false;
    }
    let mut cursor = Some(raw);
    while let Some((part, next)) = next_delim_token(cursor, b',') {
        if part.is_empty() {
            return false;
        }
        if bytes_eq(part, b"bin") {
            *saw_bin = true;
        } else {
            *saw_non_bin = true;
        }
        cursor = next;
    }
    true
}

const fn is_two_token_other_flag(tok: &[u8]) -> bool {
    matches!(
        tok,
        b"--check-cfg"
            | b"-L"
            | b"-l"
            | b"--edition"
            | b"--emit"
            | b"-o"
            | b"--out-dir"
            | b"-A"
            | b"--allow"
            | b"-W"
            | b"--warn"
            | b"--force-warn"
            | b"-D"
            | b"--deny"
            | b"-F"
            | b"--forbid"
            | b"--cap-lints"
            | b"--extern"
            | b"--sysroot"
            | b"--error-format"
            | b"--json"
            | b"--color"
            | b"--diagnostic-width"
            | b"--remap-path-prefix"
            | b"--remap-path-scope"
    )
}

const fn is_inline_other_flag(tok: &[u8]) -> bool {
    const LONG_PREFIXES: &[&[u8]] = &[
        b"--check-cfg=",
        b"--edition=",
        b"--emit=",
        b"--out-dir=",
        b"--allow=",
        b"--warn=",
        b"--force-warn=",
        b"--deny=",
        b"--forbid=",
        b"--cap-lints=",
        b"--extern=",
        b"--sysroot=",
        b"--error-format=",
        b"--json=",
        b"--color=",
        b"--diagnostic-width=",
        b"--remap-path-prefix=",
        b"--remap-path-scope=",
    ];
    let mut scan = LONG_PREFIXES;
    while let Some((&prefix, tail)) = scan.split_first() {
        if strip_prefix_bytes(tok, prefix).is_some() {
            return true;
        }
        scan = tail;
    }
    if let [b'-', short, _, ..] = tok {
        return matches!(short, b'L' | b'l' | b'o' | b'A' | b'W' | b'D' | b'F');
    }
    false
}

#[derive(Clone, Copy)]
struct ScanState<'a> {
    opt_level: &'static str,
    codegen_dbg: Option<bool>,
    cfg_dbg: bool,
    crate_name: Option<&'a str>,
    saw_bin: bool,
    saw_non_bin: bool,
    target: Option<&'a str>,
    input_count: usize,
}

const fn apply_expected_operand<'a>(
    expect: ExpectOperand,
    tok: &'a [u8],
    st: &mut ScanState<'a>,
) -> bool {
    match expect {
        ExpectOperand::Codegen => parse_codegen_opt(tok, &mut st.opt_level, &mut st.codegen_dbg),
        ExpectOperand::Cfg => {
            if bytes_eq(tok, b"debug_assertions") {
                st.cfg_dbg = true;
            }
            true
        }
        ExpectOperand::CrateName => record_unique_str(&mut st.crate_name, tok),
        ExpectOperand::CrateType => parse_crate_types(tok, &mut st.saw_bin, &mut st.saw_non_bin),
        ExpectOperand::Target => record_unique_str(&mut st.target, tok),
        ExpectOperand::SkipOther => true,
        ExpectOperand::None => false,
    }
}

/// Parses an exact `\x1f`-delimited final `rustc` argv sequence in order (`rustc` semantics:
/// default `opt-level=0`, `-O` = `3`, last `-C`/`--codegen` wins, sticky `--cfg debug_assertions`).
///
/// Returns `None` on any indirect (`@rsp`), unknown, dangling, malformed, or ambiguous argument.
pub(crate) const fn scan_observed_rustc_argv(argv: &str) -> Option<ObservedArgvScan<'_>> {
    if argv.is_empty() {
        return None;
    }
    let mut st = ScanState {
        opt_level: "0",
        codegen_dbg: None,
        cfg_dbg: false,
        crate_name: None,
        saw_bin: false,
        saw_non_bin: false,
        target: None,
        input_count: 0,
    };
    let mut expect = ExpectOperand::None;
    let mut after_double_dash = false;

    let mut cursor = Some(argv.as_bytes());
    while let Some((tok, next)) = next_delim_token(cursor, ARGV_SEPARATOR as u8) {
        cursor = next;
        // `rustc` expands `@path` response files anywhere in argv before option parsing.
        if matches!(tok.first(), Some(b'@')) || contains_byte(tok, 0) {
            return None;
        }
        if !matches!(expect, ExpectOperand::None) {
            let mode = expect;
            expect = ExpectOperand::None;
            if !apply_expected_operand(mode, tok, &mut st) {
                return None;
            }
            continue;
        }
        if tok.is_empty() {
            return None;
        }
        if after_double_dash {
            st.input_count = st.input_count.saturating_add(1);
            continue;
        }
        if bytes_eq(tok, b"--") {
            after_double_dash = true;
        } else if bytes_eq(tok, b"-O") {
            st.opt_level = "3";
        } else if matches!(tok, b"-g" | b"-v" | b"--verbose") {
            // Valid single-token flags that do not alter optimization or debug_assertions.
        } else if matches!(tok, b"-C" | b"--codegen") {
            expect = ExpectOperand::Codegen;
        } else if bytes_eq(tok, b"--cfg") {
            expect = ExpectOperand::Cfg;
        } else if bytes_eq(tok, b"--crate-name") {
            expect = ExpectOperand::CrateName;
        } else if bytes_eq(tok, b"--crate-type") {
            expect = ExpectOperand::CrateType;
        } else if bytes_eq(tok, b"--target") {
            expect = ExpectOperand::Target;
        } else if is_two_token_other_flag(tok) {
            expect = ExpectOperand::SkipOther;
        } else if let Some(rest) = match strip_prefix_bytes(tok, b"--codegen=") {
            Some(r) => Some(r),
            None => strip_prefix_bytes(tok, b"-C"),
        } {
            if !parse_codegen_opt(rest, &mut st.opt_level, &mut st.codegen_dbg) {
                return None;
            }
        } else if let Some(rest) = strip_prefix_bytes(tok, b"--cfg=") {
            if bytes_eq(rest, b"debug_assertions") {
                st.cfg_dbg = true;
            }
        } else if let Some(rest) = strip_prefix_bytes(tok, b"--crate-name=") {
            if !record_unique_str(&mut st.crate_name, rest) {
                return None;
            }
        } else if let Some(rest) = strip_prefix_bytes(tok, b"--crate-type=") {
            if !parse_crate_types(rest, &mut st.saw_bin, &mut st.saw_non_bin) {
                return None;
            }
        } else if let Some(rest) = strip_prefix_bytes(tok, b"--target=") {
            if !record_unique_str(&mut st.target, rest) {
                return None;
            }
        } else if is_inline_other_flag(tok) {
            // Known single-token inline flag that does not alter optimization or debug_assertions.
        } else if matches!(tok.first(), Some(b'-')) {
            // Unknown, bundled (e.g. `-gO`), unstable (`-Z`), or non-binary (`--test`, `--print`) flag.
            return None;
        } else {
            st.input_count = st.input_count.saturating_add(1);
        }
    }

    if !matches!(expect, ExpectOperand::None) {
        return None;
    }

    let default_dbg = str_eq(st.opt_level, "0");
    let debug_assertions = st.cfg_dbg
        || match st.codegen_dbg {
            Some(explicit) => explicit,
            None => default_dbg,
        };

    Some(ObservedArgvScan {
        opt_level: st.opt_level,
        debug_assertions,
        crate_name: st.crate_name,
        crate_type_bin_only: st.saw_bin && !st.saw_non_bin,
        target: st.target,
        input_count: st.input_count,
    })
}

/// Validates declared `rustflags` overrides for synthetic struct literals without observed argv.
pub(crate) fn resolve_declared_opt_level<'a>(base: &'a str, rustflags: &[&'a str]) -> &'a str {
    let mut effective = base;
    let mut expect_codegen_arg = false;
    let mut skip_next_arg = false;
    for &token in rustflags {
        if token.starts_with('@') {
            return "unknown";
        }
        if skip_next_arg {
            skip_next_arg = false;
            continue;
        }
        if expect_codegen_arg {
            expect_codegen_arg = false;
            if let Some(level) = strip_opt_level_arg(token) {
                effective = parse_valid_opt_level(level.as_bytes()).unwrap_or("unknown");
            }
            continue;
        }
        if matches!(token, "-C" | "--codegen") {
            expect_codegen_arg = true;
        } else if token == "--cfg"
            || token == "--crate-name"
            || token == "--crate-type"
            || token == "--target"
            || is_two_token_other_flag(token.as_bytes())
        {
            skip_next_arg = true;
        } else if token == "-O" {
            effective = "3";
        } else if let Some(c_arg) = strip_codegen_inline(token)
            && let Some(level) = strip_opt_level_arg(c_arg)
        {
            effective = parse_valid_opt_level(level.as_bytes()).unwrap_or("unknown");
        }
    }
    if expect_codegen_arg {
        return "unknown";
    }
    effective
}

pub(crate) fn resolve_declared_debug_assertions(rustflags: &[&str]) -> bool {
    let mut cfg_enabled = false;
    let mut codegen_override: Option<bool> = None;
    let mut expect_codegen_arg = false;
    let mut expect_cfg_arg = false;
    let mut skip_next_arg = false;
    for &token in rustflags {
        if skip_next_arg {
            skip_next_arg = false;
            continue;
        }
        if expect_codegen_arg {
            expect_codegen_arg = false;
            if let Some(enabled) = parse_debug_assertions_c_arg(token) {
                codegen_override = Some(enabled);
            }
            continue;
        }
        if expect_cfg_arg {
            expect_cfg_arg = false;
            if token == "debug_assertions" {
                cfg_enabled = true;
            }
            continue;
        }
        if matches!(token, "-C" | "--codegen") {
            expect_codegen_arg = true;
        } else if token == "--cfg" {
            expect_cfg_arg = true;
        } else if token == "--crate-name"
            || token == "--crate-type"
            || token == "--target"
            || is_two_token_other_flag(token.as_bytes())
        {
            skip_next_arg = true;
        } else if let Some(c_arg) = strip_codegen_inline(token) {
            if let Some(enabled) = parse_debug_assertions_c_arg(c_arg) {
                codegen_override = Some(enabled);
            }
        } else if token.strip_prefix("--cfg=") == Some("debug_assertions") {
            cfg_enabled = true;
        }
    }
    cfg_enabled || codegen_override.unwrap_or(false)
}

fn strip_codegen_inline(token: &str) -> Option<&str> {
    token
        .strip_prefix("--codegen=")
        .or_else(|| token.strip_prefix("-C"))
}

fn strip_opt_level_arg(arg: &str) -> Option<&str> {
    arg.strip_prefix("opt-level=")
        .or_else(|| arg.strip_prefix("opt_level="))
}

fn parse_debug_assertions_c_arg(arg: &str) -> Option<bool> {
    if matches!(arg, "debug-assertions" | "debug_assertions") {
        return Some(true);
    }
    let val = arg
        .strip_prefix("debug-assertions=")
        .or_else(|| arg.strip_prefix("debug_assertions="))?;
    Some(!matches!(val, "n" | "no" | "off" | "false"))
}

fn redact_remap_value(raw: &str) -> String {
    match raw.rsplit_once('=') {
        Some((_, dst)) => format!("<redacted>={dst}"),
        None => String::from("<redacted>"),
    }
}

const OMITTED_CODEGEN_KEYS: &[&[u8]] = &[b"metadata", b"extra-filename", b"incremental"];

const REDACTED_CODEGEN_KEYS: &[&[u8]] = &[
    b"linker",
    b"link-arg",
    b"link-args",
    b"profile-generate",
    b"profile-use",
    b"profile-sample-use",
];

fn sanitize_codegen_for_log(c_arg: &str) -> Option<String> {
    let (key, val_opt) = match c_arg.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (c_arg, None),
    };
    if codegen_key_in(key.as_bytes(), OMITTED_CODEGEN_KEYS) {
        return None;
    }
    if codegen_key_in(key.as_bytes(), REDACTED_CODEGEN_KEYS) {
        return Some(match val_opt {
            Some(_) => format!("{key}=<redacted>"),
            None => key.to_owned(),
        });
    }
    Some(c_arg.to_owned())
}

/// Extracts and sanitizes observable flags from a `\x1f`-delimited final `rustc` argv for the
/// single-line build header, dropping Cargo's internal path/hash/lint plumbing and redacting
/// path-bearing arguments.
pub(crate) fn sanitize_observed_argv_for_log(argv: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut expect = ExpectOperand::None;
    let mut expect_remap = false;
    let mut after_double_dash = false;

    for token in argv.split(ARGV_SEPARATOR) {
        if token.starts_with('@') {
            parts.push(String::from("@<redacted>"));
            expect = ExpectOperand::None;
            expect_remap = false;
            continue;
        }
        if expect_remap {
            expect_remap = false;
            parts.push(format!("--remap-path-prefix {}", redact_remap_value(token)));
            continue;
        }
        match expect {
            ExpectOperand::Codegen => {
                expect = ExpectOperand::None;
                if let Some(sanitized) = sanitize_codegen_for_log(token) {
                    parts.push(format!("-C {sanitized}"));
                }
                continue;
            }
            ExpectOperand::Cfg => {
                expect = ExpectOperand::None;
                parts.push(format!("--cfg {token}"));
                continue;
            }
            ExpectOperand::CrateName
            | ExpectOperand::CrateType
            | ExpectOperand::Target
            | ExpectOperand::SkipOther => {
                expect = ExpectOperand::None;
                continue;
            }
            ExpectOperand::None => {}
        }

        if after_double_dash {
            continue;
        }
        if token == "--" {
            after_double_dash = true;
        } else if token == "-O" {
            parts.push(String::from("-O"));
        } else if matches!(token, "-C" | "--codegen") {
            expect = ExpectOperand::Codegen;
        } else if token == "--cfg" {
            expect = ExpectOperand::Cfg;
        } else if token == "--remap-path-prefix" {
            expect_remap = true;
        } else if let Some(rest) = token.strip_prefix("--remap-path-prefix=") {
            parts.push(format!("--remap-path-prefix={}", redact_remap_value(rest)));
        } else if matches!(token, "--crate-name" | "--crate-type" | "--target")
            || is_two_token_other_flag(token.as_bytes())
        {
            expect = ExpectOperand::SkipOther;
        } else if let Some(c_arg) = strip_codegen_inline(token) {
            if let Some(sanitized) = sanitize_codegen_for_log(c_arg) {
                parts.push(format!("-C {sanitized}"));
            }
        } else if token.starts_with("--cfg=") {
            parts.push(token.to_owned());
        } else if matches!(token, "-g" | "-v" | "--verbose")
            || token.starts_with("--crate-name=")
            || token.starts_with("--crate-type=")
            || token.starts_with("--target=")
            || is_inline_other_flag(token.as_bytes())
            || !token.starts_with('-')
        {
            // Omit internal Cargo plumbing and input source file path from the header summary.
        } else {
            parts.push(token.to_owned());
        }
    }

    parts.join(" ")
}

/// Sanitizes declared `CARGO_ENCODED_RUSTFLAGS` tokens for the build header line.
pub(crate) fn sanitize_rustflags_for_log(args: &[&str]) -> String {
    if args.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let mut redact_next = false;

    for (idx, &token) in args.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        if redact_next {
            redact_next = false;
            out.push_str(&redact_remap_value(token));
            continue;
        }
        if token == "--remap-path-prefix" {
            out.push_str(token);
            redact_next = true;
            continue;
        }
        if let Some(rest) = token.strip_prefix("--remap-path-prefix=") {
            out.push_str("--remap-path-prefix=");
            out.push_str(&redact_remap_value(rest));
            continue;
        }
        out.push_str(token);
    }

    out
}

/// Escapes quotes, backslashes, tabs, newlines, all Unicode control characters (including ESC/NUL),
/// and Unicode line/paragraph separators (`U+2028`, `U+2029`) for single-line quoted log fields.
pub(crate) fn escape_log_quoted(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') => {
                let _ = write!(out, "\\u{{{:x}}}", u32::from(c));
            }
            _ => out.push(ch),
        }
    }
    out
}

/// Sanitizes unquoted header tokens so injected whitespace, quotes, or control characters cannot
/// split or spoof `key=value` fields on the single-line build header.
pub(crate) fn sanitize_unquoted_token(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_whitespace()
            || ch.is_control()
            || matches!(ch, '"' | '\\' | '\u{2028}' | '\u{2029}')
        {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    out
}
