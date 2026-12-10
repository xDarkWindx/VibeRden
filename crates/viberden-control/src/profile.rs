//! User-visible, human-editable per-title profile format (`docs/architecture.md` §10.1, §11.1).
//!
//! Per-title settings live strictly as transparent text data files edited by the player or UI,
//! never as hardcoded `if (title_id == ...)` branches inside emulator code (`PRINCIPLES.md`).

use std::collections::BTreeSet;
use std::fmt;
use std::fmt::Write as _;

use viberden_types::TitleId;

/// Maximum number of policy override entries allowed inside one [`TitleProfile`].
pub const MAX_PROFILE_POLICY_ENTRIES: usize = 128;

/// Parsed per-title profile data ready to pass into `viberden-session` / `viberden-policy`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TitleProfile {
    /// 64-bit HOS title / program ID this profile targets.
    pub title_id: TitleId,
    /// Optional human-readable title name for display in UI/logs.
    pub title_name: Option<String>,
    /// Ordered `(policy_name, mode_name)` overrides declared under `[policies]`.
    pub policies: Vec<(String, String)>,
}

/// Non-silent parse error with 1-based line number for malformed profile files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileParseError {
    /// 1-based line number (`0` for whole-file errors such as missing `title_id`).
    pub line: usize,
    /// Human-readable error explanation.
    pub message: String,
}

impl fmt::Display for ProfileParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(f, "title profile error: {}", self.message)
        } else {
            write!(f, "title profile line {}: {}", self.line, self.message)
        }
    }
}

impl std::error::Error for ProfileParseError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProfileSection {
    Header,
    Policies,
}

impl TitleProfile {
    /// Validates in-memory fields before serialization or session handoff.
    pub fn validate(&self) -> Result<(), ProfileParseError> {
        if let Some(name) = &self.title_name {
            validate_title_name(name, 0)?;
        }
        if self.policies.len() > MAX_PROFILE_POLICY_ENTRIES {
            return Err(ProfileParseError {
                line: 0,
                message: format!(
                    "policy entry count {} exceeds limit {MAX_PROFILE_POLICY_ENTRIES}",
                    self.policies.len()
                ),
            });
        }
        let mut seen_keys = BTreeSet::new();
        for (k, v) in &self.policies {
            if !is_valid_policy_token(k) || !is_valid_policy_token(v) {
                return Err(ProfileParseError {
                    line: 0,
                    message: format!("invalid policy entry `{k} = {v}`"),
                });
            }
            if !seen_keys.insert(k.as_str()) {
                return Err(ProfileParseError {
                    line: 0,
                    message: format!("duplicate policy key `{k}`"),
                });
            }
        }
        Ok(())
    }

    /// Parses a human-editable `key = value` profile text with `#` comments and `[policies]` section.
    ///
    /// Never fails silently: malformed lines, unknown headers/sections, invalid hex `title_id`,
    /// empty keys/values, invalid escapes/tokens, duplicate headers/sections/keys, policy cap overflow,
    /// or missing `title_id` all return [`ProfileParseError`].
    pub fn parse(text: &str) -> Result<Self, ProfileParseError> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut section = ProfileSection::Header;
        let mut seen_policies_section = false;
        let mut title_id: Option<TitleId> = None;
        let mut title_name: Option<String> = None;
        let mut policies: Vec<(String, String)> = Vec::new();
        let mut seen_policy_keys = BTreeSet::new();

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx.saturating_add(1);
            let trimmed = strip_comment_outside_quotes(raw_line).trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(section_name) = trimmed
                .strip_prefix('[')
                .and_then(|rest| rest.strip_suffix(']'))
            {
                match section_name.trim() {
                    "policies" => {
                        if seen_policies_section {
                            return Err(ProfileParseError {
                                line: line_no,
                                message: String::from("duplicate `[policies]` section"),
                            });
                        }
                        seen_policies_section = true;
                        section = ProfileSection::Policies;
                    }
                    other => {
                        return Err(ProfileParseError {
                            line: line_no,
                            message: format!("unknown section `[{other}]` (expected `[policies]`)"),
                        });
                    }
                }
                continue;
            }

            let Some((raw_key, raw_val)) = trimmed.split_once('=') else {
                return Err(ProfileParseError {
                    line: line_no,
                    message: String::from("expected `key = value`"),
                });
            };
            let key = raw_key.trim();
            let value = raw_val.trim();
            if key.is_empty() || value.is_empty() {
                return Err(ProfileParseError {
                    line: line_no,
                    message: String::from("empty key or value"),
                });
            }

            match section {
                ProfileSection::Header => {
                    parse_header_pair(key, value, line_no, &mut title_id, &mut title_name)?;
                }
                ProfileSection::Policies => {
                    parse_policy_pair(key, value, line_no, &mut seen_policy_keys, &mut policies)?;
                }
            }
        }

        let Some(title_id) = title_id else {
            return Err(ProfileParseError {
                line: 0,
                message: String::from("missing required `title_id`"),
            });
        };

        Ok(Self {
            title_id,
            title_name,
            policies,
        })
    }

    /// Serializes this profile into a deterministic, round-trip-safe human-editable text format.
    ///
    /// Quotes and escapes `title_name` whenever it contains `#`, `"`, `\`, newlines, tabs, or
    /// leading/trailing whitespace so NACP metadata can never truncate or inject `[policies]` lines.
    pub fn serialize(&self) -> Result<String, ProfileParseError> {
        self.validate()?;
        let mut out = String::new();
        let _ = writeln!(out, "title_id = {}", self.title_id);
        if let Some(name) = &self.title_name {
            if needs_quoting(name) {
                let escaped = escape_quoted(name);
                let _ = writeln!(out, "title_name = \"{escaped}\"");
            } else {
                let _ = writeln!(out, "title_name = {name}");
            }
        }
        if !self.policies.is_empty() {
            out.push_str("\n[policies]\n");
            for (k, v) in &self.policies {
                let _ = writeln!(out, "{k} = {v}");
            }
        }
        Ok(out)
    }
}

fn parse_header_pair(
    key: &str,
    value: &str,
    line_no: usize,
    title_id: &mut Option<TitleId>,
    title_name: &mut Option<String>,
) -> Result<(), ProfileParseError> {
    match key {
        "title_id" => {
            if title_id.is_some() {
                return Err(ProfileParseError {
                    line: line_no,
                    message: String::from("duplicate `title_id`"),
                });
            }
            let parsed = parse_hex_title_id(value).ok_or_else(|| ProfileParseError {
                line: line_no,
                message: format!("invalid hex `title_id` value `{value}`"),
            })?;
            *title_id = Some(parsed);
        }
        "title_name" => {
            if title_name.is_some() {
                return Err(ProfileParseError {
                    line: line_no,
                    message: String::from("duplicate `title_name`"),
                });
            }
            *title_name = Some(parse_title_name(value, line_no)?);
        }
        other => {
            return Err(ProfileParseError {
                line: line_no,
                message: format!(
                    "unknown header key `{other}` (put policy overrides under `[policies]`)"
                ),
            });
        }
    }
    Ok(())
}

fn parse_policy_pair<'a>(
    key: &'a str,
    value: &str,
    line_no: usize,
    seen_policy_keys: &mut BTreeSet<&'a str>,
    policies: &mut Vec<(String, String)>,
) -> Result<(), ProfileParseError> {
    if !is_valid_policy_token(key) || !is_valid_policy_token(value) {
        return Err(ProfileParseError {
            line: line_no,
            message: format!("invalid policy key or value `{key} = {value}`"),
        });
    }
    if !seen_policy_keys.insert(key) {
        return Err(ProfileParseError {
            line: line_no,
            message: format!("duplicate policy key `{key}`"),
        });
    }
    if policies.len() >= MAX_PROFILE_POLICY_ENTRIES {
        return Err(ProfileParseError {
            line: line_no,
            message: format!("policy entry count exceeds limit {MAX_PROFILE_POLICY_ENTRIES}"),
        });
    }
    policies.push((String::from(key), String::from(value)));
    Ok(())
}

fn validate_title_name(name: &str, line: usize) -> Result<(), ProfileParseError> {
    if name.trim().is_empty() {
        return Err(ProfileParseError {
            line,
            message: String::from("`title_name` cannot be empty or whitespace-only"),
        });
    }
    if name.chars().any(|c| {
        (c.is_control() && !matches!(c, '\n' | '\r' | '\t')) || matches!(c, '\u{2028}' | '\u{2029}')
    }) {
        return Err(ProfileParseError {
            line,
            message: String::from(
                "`title_name` contains unsupported control or separator characters",
            ),
        });
    }
    Ok(())
}

fn is_valid_policy_token(token: &str) -> bool {
    !token.is_empty()
        && token
            .bytes()
            .all(|b| b.is_ascii_graphic() && !matches!(b, b'=' | b'#' | b'"' | b'\\' | b'[' | b']'))
}

fn needs_quoting(value: &str) -> bool {
    value != value.trim()
        || value
            .chars()
            .any(|c| matches!(c, '#' | '"' | '\\' | '\n' | '\r' | '\t'))
}

fn escape_quoted(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn strip_comment_outside_quotes(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, byte) in line.bytes().enumerate() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_quotes = false;
            }
        } else if byte == b'"' {
            in_quotes = true;
        } else if byte == b'#' {
            return line.get(..idx).unwrap_or(line);
        }
    }
    line
}

fn parse_title_name(raw: &str, line: usize) -> Result<String, ProfileParseError> {
    if let Some(rest) = raw.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.chars();
        let mut closed = false;
        while let Some(ch) = chars.next() {
            if ch == '"' {
                closed = true;
                break;
            }
            if ch == '\\' {
                let Some(esc) = chars.next() else {
                    return Err(ProfileParseError {
                        line,
                        message: String::from("unterminated escape sequence in `title_name`"),
                    });
                };
                match esc {
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => {
                        return Err(ProfileParseError {
                            line,
                            message: format!("unknown escape `\\{other}` in `title_name`"),
                        });
                    }
                }
            } else {
                out.push(ch);
            }
        }
        if !closed {
            return Err(ProfileParseError {
                line,
                message: String::from("unterminated quoted `title_name`"),
            });
        }
        if !chars.as_str().is_empty() {
            return Err(ProfileParseError {
                line,
                message: String::from("unexpected trailing characters after quoted `title_name`"),
            });
        }
        validate_title_name(&out, line)?;
        Ok(out)
    } else {
        if raw.contains('"') {
            return Err(ProfileParseError {
                line,
                message: String::from("unquoted `title_name` cannot contain `\"`"),
            });
        }
        validate_title_name(raw, line)?;
        Ok(String::from(raw))
    }
}

fn parse_hex_title_id(raw: &str) -> Option<TitleId> {
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok().map(TitleId::new)
}

#[cfg(test)]
mod tests {
    use viberden_types::TitleId;

    use super::{ProfileParseError, TitleProfile};

    #[test]
    fn title_profile_parses_and_round_trips_deterministically() {
        let input = "\
# Pokopia user profile
title_id = 0x0400A3A01EE4C000 # trailing comment
title_name = Pokopia

[policies]
memory_layout = 12gb
present_filter = lanczos # spatial filter
";
        let parsed = TitleProfile::parse(input).unwrap();
        assert_eq!(parsed.title_id, TitleId::new(0x0400_A3A0_1EE4_C000));
        assert_eq!(parsed.title_name.as_deref(), Some("Pokopia"));
        assert_eq!(
            parsed.policies,
            vec![
                (String::from("memory_layout"), String::from("12gb")),
                (String::from("present_filter"), String::from("lanczos")),
            ]
        );

        let serialized = parsed.serialize().unwrap();
        assert_eq!(
            serialized,
            "title_id = 0400A3A01EE4C000\ntitle_name = Pokopia\n\n[policies]\nmemory_layout = 12gb\npresent_filter = lanczos\n"
        );
        assert_eq!(TitleProfile::parse(&serialized).unwrap(), parsed);

        // Minimal profile without title_name or policies round-trips cleanly.
        let minimal = TitleProfile::parse("title_id = 0X0100000000001000\n").unwrap();
        assert_eq!(minimal.title_id, TitleId::new(0x0100_0000_0000_1000));
        assert_eq!(minimal.title_name, None);
        assert_eq!(minimal.policies, Vec::new());
        assert_eq!(
            minimal.serialize().unwrap(),
            "title_id = 0100000000001000\n"
        );
    }

    #[test]
    fn title_profile_quotes_special_names_and_blocks_injection() {
        let tricky_names = [
            "Tokyo Mirage Sessions #FE",
            "#DRIVE",
            "Game\n[policies]\ngpu_threading = split",
            "Line1\r\n\t\"Quoted\"\\Slash",
            " padded title ",
        ];
        for name in tricky_names {
            let profile = TitleProfile {
                title_id: TitleId::new(0x0100_0000_0000_1234),
                title_name: Some(String::from(name)),
                policies: vec![(String::from("present_filter"), String::from("fsr1"))],
            };
            let text = profile.serialize().unwrap();
            // Serialized output must contain only the real `[policies]` section line (no injected line).
            assert_eq!(
                text.lines().filter(|l| l.trim() == "[policies]").count(),
                1,
                "serialized: {text}"
            );
            let reparsed = TitleProfile::parse(&text).unwrap();
            assert_eq!(reparsed, profile);
        }

        // Trailing comment after a quoted title_name containing `#` and `\"` is still stripped.
        let with_comment = "title_id = 0100000000001234\ntitle_name = \"Tokyo #FE \\\"Encore\\\"\" # real comment\n";
        let parsed = TitleProfile::parse(with_comment).unwrap();
        assert_eq!(parsed.title_name.as_deref(), Some("Tokyo #FE \"Encore\""));

        // Empty title_name, unsupported control chars, and bad policy tokens fail serialize() cleanly.
        let empty_name = TitleProfile {
            title_id: TitleId::new(1),
            title_name: Some(String::new()),
            policies: vec![],
        };
        assert_eq!(empty_name.serialize().unwrap_err().line, 0);

        let nul_name = TitleProfile {
            title_id: TitleId::new(1),
            title_name: Some(String::from("bad\0name")),
            policies: vec![],
        };
        assert_eq!(nul_name.serialize().unwrap_err().line, 0);

        for (bad_k, bad_v) in [
            ("bad=key", "val"),
            ("key", "bad#val"),
            ("key", "bad\nval"),
            ("key", "bad val"),
        ] {
            let bad_policy = TitleProfile {
                title_id: TitleId::new(1),
                title_name: None,
                policies: vec![(String::from(bad_k), String::from(bad_v))],
            };
            assert_eq!(bad_policy.serialize().unwrap_err().line, 0);
        }
    }

    #[test]
    fn title_profile_rejects_malformed_and_missing_fields_with_line_numbers() {
        let missing = TitleProfile::parse("# only comment\n").unwrap_err();
        assert_eq!(missing.line, 0);
        assert_eq!(
            missing.to_string(),
            "title profile error: missing required `title_id`"
        );

        let cases: [(&str, usize, &str); 16] = [
            (
                "[unknown]\ntitle_id = 0400A3A01EE4C000",
                1,
                "unknown section",
            ),
            ("not_a_pair", 1, "expected `key = value`"),
            ("= value", 1, "empty key or value"),
            ("title_id =", 1, "empty key or value"),
            ("title_id = 1234", 1, "invalid hex `title_id`"),
            ("title_id = ZZZZZZZZZZZZZZZZ", 1, "invalid hex `title_id`"),
            ("title_id = +0400A3A01EE4C00", 1, "invalid hex `title_id`"),
            (
                "title_id = 0400A3A01EE4C000\ntitle_id = 0400A3A01EE4C000",
                2,
                "duplicate `title_id`",
            ),
            (
                "title_id = 0400A3A01EE4C000\ntitle_name = A\ntitle_name = B",
                3,
                "duplicate `title_name`",
            ),
            (
                "title_id = 0400A3A01EE4C000\nmemory_layout = 12gb",
                2,
                "unknown header key",
            ),
            (
                "title_id = 0400A3A01EE4C000\ntitle_name = \"\"",
                2,
                "cannot be empty",
            ),
            (
                "title_id = 0400A3A01EE4C000\ntitle_name = \"unterminated",
                2,
                "unterminated quoted",
            ),
            (
                "title_id = 0400A3A01EE4C000\ntitle_name = \"bad\\x\"",
                2,
                "unknown escape",
            ),
            (
                "title_id = 0400A3A01EE4C000\ntitle_name = \"ok\" junk",
                2,
                "trailing characters",
            ),
            (
                "title_id = 0400A3A01EE4C000\ntitle_name = mid\"quote",
                2,
                "unquoted `title_name`",
            ),
            (
                "title_id = 0400A3A01EE4C000\n[policies]\nmemory_layout = 12gb = extra",
                3,
                "invalid policy key or value",
            ),
        ];

        for (input, expected_line, expected_msg) in cases {
            let err: ProfileParseError = TitleProfile::parse(input).unwrap_err();
            assert_eq!(err.line, expected_line, "input: {input}");
            assert!(
                err.message.contains(expected_msg),
                "expected `{expected_msg}`, got `{}`",
                err.message
            );
            assert!(err.to_string().contains(&format!("line {expected_line}:")));
        }

        // Unterminated trailing backslash inside quoted title_name.
        let bad_esc =
            TitleProfile::parse("title_id = 0400A3A01EE4C000\ntitle_name = \"abc\\").unwrap_err();
        assert_eq!(bad_esc.line, 2);
        assert!(bad_esc.message.contains("unterminated escape"));
    }

    #[test]
    fn parse_accepts_utf8_bom_prefixed_profile() {
        let input = "\u{feff}title_id = 0400A3A01EE4C000\r\ntitle_name = \"Pokopia\"\r\n[policies]\r\nmemory_layout = 12gb\r\n";
        let parsed = TitleProfile::parse(input).unwrap();
        assert_eq!(parsed.title_id, TitleId::new(0x0400_A3A0_1EE4_C000));
        assert_eq!(parsed.title_name.as_deref(), Some("Pokopia"));
        assert_eq!(
            parsed.policies,
            vec![(String::from("memory_layout"), String::from("12gb"))]
        );
    }

    #[test]
    fn title_profile_rejects_blank_line_sep_duplicate_policies_and_cap() {
        use std::fmt::Write as _;

        for bad_name in ["   ", "\t\n", "Bad\u{2028}Title", "Bad\u{2029}Title"] {
            let mem_prof = TitleProfile {
                title_id: TitleId::new(1),
                title_name: Some(String::from(bad_name)),
                policies: vec![],
            };
            assert_eq!(mem_prof.validate().unwrap_err().line, 0);
            let escaped = bad_name.replace('\t', "\\t").replace('\n', "\\n");
            let text = format!("title_id = 0400A3A01EE4C000\ntitle_name = \"{escaped}\"");
            assert!(TitleProfile::parse(&text).is_err());
        }

        let dup_section = TitleProfile::parse(
            "title_id = 0400A3A01EE4C000\n[policies]\nframe_gen = off\n[policies]\n",
        )
        .unwrap_err();
        assert_eq!(dup_section.line, 4);
        assert!(dup_section.message.contains("duplicate `[policies]`"));

        let dup_key = TitleProfile::parse(
            "title_id = 0400A3A01EE4C000\n[policies]\nframe_gen = off\nframe_gen = dlss_g\n",
        )
        .unwrap_err();
        assert_eq!(dup_key.line, 4);
        assert!(dup_key.message.contains("duplicate policy key"));
        let dup_mem = TitleProfile {
            title_id: TitleId::new(1),
            title_name: None,
            policies: vec![
                (String::from("frame_gen"), String::from("off")),
                (String::from("frame_gen"), String::from("dlss_g")),
            ],
        };
        assert!(
            dup_mem
                .validate()
                .unwrap_err()
                .message
                .contains("duplicate")
        );

        // Exact cap passes; cap + 1 fails cleanly in both parse() and validate().
        let exact_entries: Vec<(String, String)> = (0..super::MAX_PROFILE_POLICY_ENTRIES)
            .map(|i| (format!("k{i}"), String::from("v")))
            .collect();
        let exact_prof = TitleProfile {
            title_id: TitleId::new(1),
            title_name: None,
            policies: exact_entries.clone(),
        };
        let exact_text = exact_prof.serialize().unwrap();
        assert_eq!(TitleProfile::parse(&exact_text).unwrap(), exact_prof);

        let mut over_entries = exact_entries;
        over_entries.push((String::from("k_extra"), String::from("v")));
        let over_prof = TitleProfile {
            title_id: TitleId::new(1),
            title_name: None,
            policies: over_entries,
        };
        assert!(
            over_prof
                .validate()
                .unwrap_err()
                .message
                .contains("exceeds")
        );
        let mut over_text = String::from("title_id = 0400A3A01EE4C000\n[policies]\n");
        for (k, v) in &over_prof.policies {
            let _ = writeln!(over_text, "{k} = {v}");
        }
        assert_eq!(
            TitleProfile::parse(&over_text).unwrap_err().line,
            super::MAX_PROFILE_POLICY_ENTRIES.saturating_add(3)
        );

        let err: &dyn std::error::Error = &dup_section;
        assert!(err.to_string().contains("line 4:"));
    }
}
