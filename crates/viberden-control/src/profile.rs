//! User-visible, human-editable per-title profile format (`docs/architecture.md` §10.1, §11.1).
//!
//! Per-title settings live strictly as transparent text data files edited by the player or UI,
//! never as hardcoded `if (title_id == ...)` branches inside emulator code (`PRINCIPLES.md`).

use std::fmt;
use std::fmt::Write as _;

use viberden_types::TitleId;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProfileSection {
    Header,
    Policies,
}

impl TitleProfile {
    /// Parses a human-editable `key = value` profile text with `#` comments and `[policies]` section.
    ///
    /// Never fails silently: malformed lines, unknown headers/sections, invalid hex `title_id`,
    /// empty keys/values, duplicate `title_id`, or missing `title_id` all return [`ProfileParseError`].
    pub fn parse(text: &str) -> Result<Self, ProfileParseError> {
        let mut section = ProfileSection::Header;
        let mut title_id: Option<TitleId> = None;
        let mut title_name: Option<String> = None;
        let mut policies: Vec<(String, String)> = Vec::new();

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = strip_comment(raw_line).trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(section_name) = trimmed
                .strip_prefix('[')
                .and_then(|rest| rest.strip_suffix(']'))
            {
                match section_name.trim() {
                    "policies" => section = ProfileSection::Policies,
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
                ProfileSection::Header => match key {
                    "title_id" => {
                        if title_id.is_some() {
                            return Err(ProfileParseError {
                                line: line_no,
                                message: String::from("duplicate `title_id`"),
                            });
                        }
                        let parsed =
                            parse_hex_title_id(value).ok_or_else(|| ProfileParseError {
                                line: line_no,
                                message: format!("invalid hex `title_id` value `{value}`"),
                            })?;
                        title_id = Some(parsed);
                    }
                    "title_name" => {
                        if title_name.is_some() {
                            return Err(ProfileParseError {
                                line: line_no,
                                message: String::from("duplicate `title_name`"),
                            });
                        }
                        title_name = Some(String::from(value));
                    }
                    other => {
                        return Err(ProfileParseError {
                            line: line_no,
                            message: format!(
                                "unknown header key `{other}` (put policy overrides under `[policies]`)"
                            ),
                        });
                    }
                },
                ProfileSection::Policies => {
                    policies.push((String::from(key), String::from(value)));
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

    /// Serializes this profile into a deterministic human-editable text representation.
    #[must_use]
    pub fn serialize(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "title_id = {}", self.title_id);
        if let Some(name) = &self.title_name {
            let _ = writeln!(out, "title_name = {name}");
        }
        if !self.policies.is_empty() {
            out.push_str("\n[policies]\n");
            for (k, v) in &self.policies {
                let _ = writeln!(out, "{k} = {v}");
            }
        }
        out
    }
}

fn strip_comment(line: &str) -> &str {
    match line.split_once('#') {
        Some((before, _)) => before,
        None => line,
    }
}

fn parse_hex_title_id(raw: &str) -> Option<TitleId> {
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    if hex.len() != 16 {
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

        let serialized = parsed.serialize();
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
        assert_eq!(minimal.serialize(), "title_id = 0100000000001000\n");
    }

    #[test]
    fn title_profile_rejects_malformed_and_missing_fields_with_line_numbers() {
        let missing = TitleProfile::parse("# only comment\n").unwrap_err();
        assert_eq!(missing.line, 0);
        assert_eq!(
            missing.to_string(),
            "title profile error: missing required `title_id`"
        );

        let cases: [(&str, usize, &str); 9] = [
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
    }
}
