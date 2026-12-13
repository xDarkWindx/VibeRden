//! Pure, bounded RFC 8259 JSON parser (`THEMES.md §1`: max 1 MiB, max nesting 64).

use std::fmt;

/// Maximum JSON manifest size in bytes (`1 MiB`).
pub const MAX_JSON_BYTES: usize = 1_048_576;

/// Maximum JSON container nesting depth (`64`).
pub const MAX_JSON_DEPTH: usize = 64;

/// Parsed JSON value preserving object key order.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<Self>),
    /// JSON object storing `(key, value)` pairs in declaration order.
    Object(Vec<(String, Self)>),
}

impl JsonValue {
    /// Returns the inner string slice if this value is a string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the inner bool if this value is a bool.
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the inner finite `f64` if this value is a number.
    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns an exact non-negative integer if this number has no fractional part.
    #[must_use]
    pub fn as_u32(&self) -> Option<u32> {
        let n = self.as_f64()?;
        if !n.is_finite() || n.fract() != 0.0 || n < 0.0 {
            return None;
        }
        format!("{n:.0}").parse::<u32>().ok()
    }

    /// Returns the inner slice if this value is an array.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns the inner entries if this value is an object.
    #[must_use]
    pub fn as_object(&self) -> Option<&[(String, Self)]> {
        match self {
            Self::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }
}

/// Error produced by [`parse_json`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonError {
    /// Input exceeded [`MAX_JSON_BYTES`].
    InputTooLarge {
        /// Actual byte length.
        len: usize,
    },
    /// Container nesting exceeded [`MAX_JSON_DEPTH`].
    MaxDepthExceeded,
    /// Unexpected end of input.
    UnexpectedEof,
    /// Unexpected byte or syntax error at byte offset.
    Syntax {
        /// Byte offset where the error was detected.
        offset: usize,
        /// Short diagnostic message.
        message: &'static str,
    },
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge { len } => {
                write!(f, "JSON input too large ({len} > {MAX_JSON_BYTES} bytes)")
            }
            Self::MaxDepthExceeded => {
                write!(f, "JSON nesting exceeded {MAX_JSON_DEPTH} levels")
            }
            Self::UnexpectedEof => f.write_str("unexpected end of JSON input"),
            Self::Syntax { offset, message } => {
                write!(f, "JSON syntax error at byte {offset}: {message}")
            }
        }
    }
}

impl std::error::Error for JsonError {}

/// Parses a UTF-8 JSON document under [`MAX_JSON_BYTES`] and [`MAX_JSON_DEPTH`].
pub fn parse_json(input: &str) -> Result<JsonValue, JsonError> {
    if input.len() > MAX_JSON_BYTES {
        return Err(JsonError::InputTooLarge { len: input.len() });
    }
    let mut parser = Parser {
        src: input,
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("trailing characters after JSON value"));
    }
    Ok(value)
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl Parser<'_> {
    const fn err(&self, message: &'static str) -> JsonError {
        JsonError::Syntax {
            offset: self.pos,
            message,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Result<u8, JsonError> {
        let b = self.peek().ok_or(JsonError::UnexpectedEof)?;
        self.pos = self.pos.saturating_add(1);
        Ok(b)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos = self.pos.saturating_add(1);
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, JsonError> {
        self.skip_ws();
        let b = self.peek().ok_or(JsonError::UnexpectedEof)?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.expect_literal(b"true").map(|()| JsonValue::Bool(true)),
            b'f' => self
                .expect_literal(b"false")
                .map(|()| JsonValue::Bool(false)),
            b'n' => self.expect_literal(b"null").map(|()| JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonValue::Number),
            _ => Err(self.err("unexpected token")),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), JsonError> {
        for &expected in lit {
            let actual = self.bump()?;
            if actual != expected {
                return Err(self.err("invalid literal"));
            }
        }
        Ok(())
    }

    fn enter_container(&mut self) -> Result<(), JsonError> {
        let next = self.depth.saturating_add(1);
        if next > MAX_JSON_DEPTH {
            return Err(JsonError::MaxDepthExceeded);
        }
        self.depth = next;
        Ok(())
    }

    fn exit_container(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_array(&mut self) -> Result<JsonValue, JsonError> {
        self.enter_container()?;
        let _ = self.bump()?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            let _ = self.bump()?;
            self.exit_container();
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bump()? {
                b',' => {}
                b']' => break,
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
        self.exit_container();
        Ok(JsonValue::Array(items))
    }

    fn parse_object(&mut self) -> Result<JsonValue, JsonError> {
        self.enter_container()?;
        let _ = self.bump()?;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            let _ = self.bump()?;
            self.exit_container();
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump()? != b':' {
                return Err(self.err("expected ':' after object key"));
            }
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.bump()? {
                b',' => {}
                b'}' => break,
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
        self.exit_container();
        Ok(JsonValue::Object(entries))
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        if self.bump()? != b'"' {
            return Err(self.err("expected '\"'"));
        }
        let mut out = String::new();
        loop {
            let start = self.pos;
            let b = self.bump()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => self.parse_escape(&mut out)?,
                0x00..=0x1f => return Err(self.err("unescaped control character in string")),
                _ => {
                    // `self.src` is already valid UTF-8, so slicing at a char boundary is O(1).
                    let rest = self
                        .src
                        .get(start..)
                        .ok_or_else(|| self.err("invalid UTF-8 boundary in string"))?;
                    let ch = rest.chars().next().ok_or(JsonError::UnexpectedEof)?;
                    self.pos = start.saturating_add(ch.len_utf8());
                    out.push(ch);
                }
            }
        }
    }

    fn parse_escape(&mut self, out: &mut String) -> Result<(), JsonError> {
        let esc = self.bump()?;
        match esc {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{0008}'),
            b'f' => out.push('\u{000C}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let code = self.parse_hex4()?;
                let ch = if (0xD800..=0xDBFF).contains(&code) {
                    if self.bump()? != b'\\' || self.bump()? != b'u' {
                        return Err(self.err("missing low surrogate escape"));
                    }
                    let low = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(self.err("invalid low surrogate"));
                    }
                    let hi_bits = u32::from(code.wrapping_sub(0xD800)).wrapping_mul(1024);
                    let lo_bits = u32::from(low.wrapping_sub(0xDC00));
                    let scalar = 0x1_0000u32.wrapping_add(hi_bits.wrapping_add(lo_bits));
                    char::from_u32(scalar).ok_or_else(|| self.err("invalid surrogate pair"))?
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    return Err(self.err("unpaired low surrogate"));
                } else {
                    char::from_u32(u32::from(code))
                        .ok_or_else(|| self.err("invalid unicode scalar"))?
                };
                out.push(ch);
            }
            _ => return Err(self.err("invalid escape sequence")),
        }
        Ok(())
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let mut acc = 0u16;
        for _ in 0..4 {
            let b = self.bump()?;
            let digit = match b {
                b'0'..=b'9' => u16::from(b.wrapping_sub(b'0')),
                b'a'..=b'f' => u16::from(b.wrapping_sub(b'a').wrapping_add(10)),
                b'A'..=b'F' => u16::from(b.wrapping_sub(b'A').wrapping_add(10)),
                _ => return Err(self.err("invalid hex digit in \\u escape")),
            };
            acc = acc.wrapping_mul(16).wrapping_add(digit);
        }
        Ok(acc)
    }

    fn parse_number(&mut self) -> Result<f64, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos = self.pos.saturating_add(1);
        }
        match self.peek() {
            Some(b'0') => {
                self.pos = self.pos.saturating_add(1);
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos = self.pos.saturating_add(1);
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        if self.peek() == Some(b'.') {
            self.pos = self.pos.saturating_add(1);
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos = self.pos.saturating_add(1);
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos = self.pos.saturating_add(1);
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos = self.pos.saturating_add(1);
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos = self.pos.saturating_add(1);
            }
        }
        let slice = self
            .bytes
            .get(start..self.pos)
            .and_then(|s| std::str::from_utf8(s).ok())
            .ok_or_else(|| self.err("invalid number slice"))?;
        let val = slice
            .parse::<f64>()
            .map_err(|_| self.err("number out of range"))?;
        if !val.is_finite() {
            return Err(self.err("non-finite number"));
        }
        Ok(val)
    }
}
