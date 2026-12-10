//! Deterministic RFC 8259 JSON codec for [`super::types::VrTraceMetadata`].

use std::fmt::Write;

use viberden_types::{Platform, TitleId};

use super::types::{VrTraceError as E, VrTraceMetadata};

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            _ => out.push(ch),
        }
    }
    out.push('"');
}

/// Serializes validated [`VrTraceMetadata`] into a canonical single-line RFC 8259 JSON object.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "consumed by vrtrace::wire in the next commit")
)]
pub(crate) fn encode_metadata(meta: &VrTraceMetadata) -> Result<Vec<u8>, E> {
    meta.validate()?;
    let plat = match meta.platform {
        Platform::Switch1 => "switch1",
        Platform::Switch2 => "switch2",
    };
    let mut out = String::with_capacity(192);
    let _ = write!(
        out,
        "{{\"platform\":\"{plat}\",\"title_id\":\"{}\",\"trace_revision\":{},\"producer_build\":",
        meta.title_id, meta.trace_revision
    );
    push_json_str(&mut out, &meta.producer_build);
    out.push_str(",\"memory_layout\":");
    push_json_str(&mut out, &meta.memory_layout);
    out.push_str(",\"effective_policies\":");
    push_json_str(&mut out, &meta.effective_policies);
    let _ = write!(
        out,
        ",\"surface_width\":{},\"surface_height\":{}}}",
        meta.surface_width, meta.surface_height
    );
    Ok(out.into_bytes())
}

/// Parses and validates [`VrTraceMetadata`] from strict RFC 8259 UTF-8 JSON bytes.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "consumed by vrtrace::wire in the next commit")
)]
pub(crate) fn decode_metadata(bytes: &[u8]) -> Result<VrTraceMetadata, E> {
    let _ = std::str::from_utf8(bytes).map_err(|_| E::InvalidJson("invalid utf-8"))?;
    let mut p = Parser { bytes, pos: 0 };
    p.skip_ws();
    p.expect_byte(b'{', "expected '{'")?;
    p.skip_ws();

    let mut platform = None;
    let mut title_id = None;
    let mut trace_revision = None;
    let mut producer_build = None;
    let mut memory_layout = None;
    let mut effective_policies = None;
    let mut surface_width = None;
    let mut surface_height = None;

    loop {
        let key = p.parse_string()?;
        p.skip_ws();
        p.expect_byte(b':', "expected ':'")?;
        p.skip_ws();
        match key.as_str() {
            "platform" => set_once(&mut platform, parse_platform(&p.parse_string()?)?)?,
            "title_id" => set_once(&mut title_id, parse_title_id(&p.parse_string()?)?)?,
            "trace_revision" => set_once(&mut trace_revision, p.parse_u32()?)?,
            "producer_build" => set_once(&mut producer_build, p.parse_string()?)?,
            "memory_layout" => set_once(&mut memory_layout, p.parse_string()?)?,
            "effective_policies" => set_once(&mut effective_policies, p.parse_string()?)?,
            "surface_width" => set_once(&mut surface_width, p.parse_u32()?)?,
            "surface_height" => set_once(&mut surface_height, p.parse_u32()?)?,
            _ => return Err(E::InvalidJson("unknown key")),
        }
        p.skip_ws();
        match p.next_byte() {
            Some(b',') => p.skip_ws(),
            Some(b'}') => break,
            _ => return Err(E::InvalidJson("expected ',' or '}'")),
        }
    }
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(E::InvalidJson("trailing non-whitespace after '}'"));
    }

    let missing = E::InvalidJson("missing required key");
    let meta = VrTraceMetadata {
        platform: platform.ok_or(missing.clone())?,
        title_id: title_id.ok_or(missing.clone())?,
        trace_revision: trace_revision.ok_or(missing.clone())?,
        producer_build: producer_build.ok_or(missing.clone())?,
        memory_layout: memory_layout.ok_or(missing.clone())?,
        effective_policies: effective_policies.ok_or(missing.clone())?,
        surface_width: surface_width.ok_or(missing.clone())?,
        surface_height: surface_height.ok_or(missing)?,
    };
    meta.validate()?;
    Ok(meta)
}

fn set_once<T>(slot: &mut Option<T>, val: T) -> Result<(), E> {
    if slot.is_some() {
        return Err(E::InvalidJson("duplicate key"));
    }
    *slot = Some(val);
    Ok(())
}

fn parse_platform(s: &str) -> Result<Platform, E> {
    match s {
        "switch1" => Ok(Platform::Switch1),
        "switch2" => Ok(Platform::Switch2),
        _ => Err(E::InvalidJson("invalid platform")),
    }
}

fn parse_title_id(s: &str) -> Result<TitleId, E> {
    let valid = s.len() == 16
        && s.bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'A'..=b'F'));
    if !valid {
        return Err(E::InvalidJson("title_id must be 16 uppercase hex digits"));
    }
    let raw = u64::from_str_radix(s, 16).map_err(|_| E::InvalidJson("invalid title_id hex"))?;
    Ok(TitleId::new(raw))
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos = self.pos.saturating_add(1);
        Some(b)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos = self.pos.saturating_add(1);
        }
    }

    fn expect_byte(&mut self, expected: u8, msg: &'static str) -> Result<(), E> {
        if self.next_byte() != Some(expected) {
            return Err(E::InvalidJson(msg));
        }
        Ok(())
    }

    fn parse_u32(&mut self) -> Result<u32, E> {
        let first = self
            .next_byte()
            .filter(u8::is_ascii_digit)
            .ok_or(E::InvalidJson("expected unsigned integer"))?;
        if first == b'0' && self.peek().is_some_and(|b| b.is_ascii_digit()) {
            return Err(E::InvalidJson("leading zero in integer"));
        }
        let mut val = u32::from(first.saturating_sub(b'0'));
        while let Some(d) = self.peek().filter(u8::is_ascii_digit) {
            self.pos = self.pos.saturating_add(1);
            let digit = u32::from(d.saturating_sub(b'0'));
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit))
                .ok_or(E::InvalidJson("u32 integer overflow"))?;
        }
        Ok(val)
    }

    fn parse_hex4(&mut self) -> Result<u16, E> {
        let mut acc: u16 = 0;
        for _ in 0..4 {
            let b = self
                .next_byte()
                .ok_or(E::InvalidJson("truncated \\uXXXX escape"))?;
            let nib: u16 = match b {
                b'0'..=b'9' => u16::from(b.saturating_sub(b'0')),
                b'a'..=b'f' => u16::from(b.saturating_sub(b'a')).saturating_add(10),
                b'A'..=b'F' => u16::from(b.saturating_sub(b'A')).saturating_add(10),
                _ => return Err(E::InvalidJson("invalid hex in \\uXXXX")),
            };
            acc = acc.wrapping_mul(16).wrapping_add(nib);
        }
        Ok(acc)
    }

    fn parse_string(&mut self) -> Result<String, E> {
        self.expect_byte(b'"', "expected '\"'")?;
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos = self.pos.saturating_add(1);
            }
            if let Some(chunk) = self.bytes.get(start..self.pos)
                && let Ok(s) = std::str::from_utf8(chunk)
            {
                out.push_str(s);
            }
            match self.next_byte() {
                Some(b'"') => return Ok(out),
                Some(b'\\') => out.push(self.parse_escape()?),
                Some(_) => return Err(E::InvalidJson("unescaped control char in string")),
                None => return Err(E::InvalidJson("unterminated string")),
            }
        }
    }

    fn parse_escape(&mut self) -> Result<char, E> {
        match self.next_byte() {
            Some(b'"') => Ok('"'),
            Some(b'\\') => Ok('\\'),
            Some(b'/') => Ok('/'),
            Some(b'b') => Ok('\u{0008}'),
            Some(b'f') => Ok('\u{000C}'),
            Some(b'n') => Ok('\n'),
            Some(b'r') => Ok('\r'),
            Some(b't') => Ok('\t'),
            Some(b'u') => self.parse_unicode_escape(),
            _ => Err(E::InvalidJson("invalid escape sequence")),
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, E> {
        let u1 = self.parse_hex4()?;
        if (0xD800..=0xDBFF).contains(&u1) {
            self.expect_byte(b'\\', "lone high surrogate")?;
            self.expect_byte(b'u', "lone high surrogate")?;
            let u2 = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&u2) {
                return Err(E::InvalidJson("invalid low surrogate"));
            }
            let hi = u32::from(u1.saturating_sub(0xD800)).saturating_mul(1024);
            let lo = u32::from(u2.saturating_sub(0xDC00));
            let cp = 0x10000_u32.saturating_add(hi).saturating_add(lo);
            char::from_u32(cp).ok_or(E::InvalidJson("invalid surrogate scalar"))
        } else if (0xDC00..=0xDFFF).contains(&u1) {
            Err(E::InvalidJson("lone low surrogate"))
        } else {
            char::from_u32(u32::from(u1)).ok_or(E::InvalidJson("invalid unicode scalar"))
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::{Platform, TitleId};

    use super::{decode_metadata, encode_metadata};
    use crate::vrtrace::{VrTraceError, VrTraceMetadata};

    fn sample(platform: Platform) -> VrTraceMetadata {
        VrTraceMetadata {
            platform,
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            trace_revision: 3,
            producer_build: String::from(r#"0.1.0+397c875 "dev"\ok"#),
            memory_layout: String::from("12gb"),
            effective_policies: String::from("memory_layout=12gb,read_trap=exact"),
            surface_width: 1920,
            surface_height: 1080,
        }
    }

    #[test]
    fn encode_and_decode_round_trip_canonical_and_reordered_keys() {
        for plat in [Platform::Switch1, Platform::Switch2] {
            let meta = sample(plat);
            let encoded = encode_metadata(&meta).unwrap();
            let text = std::str::from_utf8(&encoded).unwrap();
            assert!(!text.contains('\n'));
            assert!(text.starts_with("{\"platform\":"));
            assert!(text.contains(r#"\"dev\"\\ok"#));
            assert_eq!(decode_metadata(&encoded), Ok(meta));
        }

        // Reordered keys + RFC 8259 whitespace + valid escapes + UTF-8 + surrogate pairs.
        let json = b" \t\r\n{\n\
            \"surface_height\" : 720 ,\r\n\
            \"surface_width\": 1280,\n\
            \"effective_policies\": \"\",\n\
            \"memory_layout\": \"auto\",\n\
            \"producer_build\": \"v1\\/2\\\"\\\\ \xC3\xA9 \\u0041\\u00e9\\uD7FF\\uE000\\uD800\\uDC00\\uD83D\\uDE00\\uDBFF\\uDFFF\",\n\
            \"trace_revision\": 4294967295,\n\
            \"title_id\": \"000000000000000F\",\n\
            \"platform\": \"switch1\"\n\
        } \t\n";
        let decoded = decode_metadata(json).unwrap();
        assert_eq!(decoded.platform, Platform::Switch1);
        assert_eq!(decoded.title_id, TitleId::new(0xF));
        assert_eq!(decoded.trace_revision, u32::MAX);
        assert_eq!(
            decoded.producer_build,
            "v1/2\"\\ \u{00E9} A\u{00E9}\u{D7FF}\u{E000}\u{10000}\u{1F600}\u{10FFFF}"
        );
        assert_eq!(decoded.memory_layout, "auto");
        assert_eq!(decoded.effective_policies, "");
        assert_eq!(decoded.surface_width, 1280);
        assert_eq!(decoded.surface_height, 720);

        // Encode rejects invalid metadata before emitting.
        let mut bad = sample(Platform::Switch2);
        bad.trace_revision = 0;
        assert!(matches!(
            encode_metadata(&bad),
            Err(VrTraceError::InvalidMetadata("trace_revision", _))
        ));
    }

    #[test]
    fn decode_rejects_structural_key_number_and_trailing_errors() {
        let valid = std::str::from_utf8(&encode_metadata(&sample(Platform::Switch2)).unwrap())
            .unwrap()
            .to_owned();

        // Non-UTF-8, empty object, trailing comma, trailing garbage, missing colon, unknown key, duplicate key.
        assert!(matches!(
            decode_metadata(&[0xFF, 0xFE]),
            Err(VrTraceError::InvalidJson(_))
        ));
        let bad_cases: &[&str] = &[
            "{}",
            &format!("{valid}x"),
            &valid.replace('}', ",}"),
            &valid.replace("\"platform\":", "\"platform\" "),
            &valid.replace("\"platform\"", "\"extra\":1,\"platform\""),
            &valid.replace(
                "\"surface_height\":1080}",
                "\"surface_height\":1080,\"surface_height\":1080}",
            ),
            // Missing key (drop surface_height).
            &valid.replace(",\"surface_height\":1080}", "}"),
            // Invalid platform and title_id (lowercase, wrong len, non-hex).
            &valid.replace("\"switch2\"", "\"switch3\""),
            &valid.replace("0400A3A01EE4C000", "0400a3a01ee4c000"),
            &valid.replace("0400A3A01EE4C000", "0400A3A01EE4C00"),
            &valid.replace("0400A3A01EE4C000", "0400A3A01EE4C00G"),
            // Invalid u32: sign, leading zero, fraction, exponent, overflow, non-digit.
            &valid.replace("\"trace_revision\":3", "\"trace_revision\":+3"),
            &valid.replace("\"trace_revision\":3", "\"trace_revision\":-3"),
            &valid.replace("\"trace_revision\":3", "\"trace_revision\":03"),
            &valid.replace("\"trace_revision\":3", "\"trace_revision\":3.0"),
            &valid.replace("\"trace_revision\":3", "\"trace_revision\":3e1"),
            &valid.replace("\"trace_revision\":3", "\"trace_revision\":4294967296"),
            &valid.replace("\"trace_revision\":3", "\"trace_revision\":\"3\""),
            // Missing opening quote or brace, unterminated string.
            "[]",
            "{\"platform\":\"switch2",
            // Unescaped control char inside string.
            &valid.replace("0.1.0", "0.\x010"),
        ];
        for raw in bad_cases {
            assert!(
                matches!(
                    decode_metadata(raw.as_bytes()),
                    Err(VrTraceError::InvalidJson(_))
                ),
                "expected InvalidJson for {raw:?}"
            );
        }

        // Bare 0 parses as u32=0 and fails validate() with InvalidMetadata (proves 0 without trailing digit works).
        let zero_rev = valid.replace("\"trace_revision\":3", "\"trace_revision\":0");
        assert!(matches!(
            decode_metadata(zero_rev.as_bytes()),
            Err(VrTraceError::InvalidMetadata("trace_revision", _))
        ));
    }

    #[test]
    fn decode_handles_control_escapes_post_unescape_and_rejects_bad_surrogates() {
        let base = std::str::from_utf8(&encode_metadata(&sample(Platform::Switch2)).unwrap())
            .unwrap()
            .to_owned();

        // Every JSON control escape unescapes cleanly and is then rejected by metadata.validate().
        for esc in [r"\b", r"\f", r"\n", r"\r", r"\t", r"\u0000", r"\u007F"] {
            let injected = base.replace("0.1.0", &format!("0.{esc}0"));
            assert!(
                matches!(
                    decode_metadata(injected.as_bytes()),
                    Err(VrTraceError::InvalidMetadata("producer_build", _))
                ),
                "expected InvalidMetadata after unescape for {esc}"
            );
        }

        // Invalid escapes, truncated/bad \uXXXX, lone high/low surrogates.
        for bad_esc in [
            r"\x",
            r"\a",
            r"\u123",
            r"\u123G",
            r"\uD800",
            r"\uD800a",
            r"\uD800\n",
            r"\uD800\u0041",
            r"\uD800\uD800",
            r"\uDC00",
            r"\uDFFF",
        ] {
            let injected = base.replace("0.1.0", &format!("0.{bad_esc}z"));
            assert!(
                matches!(
                    decode_metadata(injected.as_bytes()),
                    Err(VrTraceError::InvalidJson(_))
                ),
                "expected InvalidJson for {bad_esc}"
            );
        }
        assert!(matches!(
            decode_metadata(br#"{"platform":"\u12"#),
            Err(VrTraceError::InvalidJson(_))
        ));
    }
}
