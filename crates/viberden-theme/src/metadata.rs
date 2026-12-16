//! Pure Vibeden-compatible `library-metadata/<16HEX>/metadata.json` parser and merger.

use std::fmt;

use crate::json::parse_json;

/// Maximum `metadata.json` file size (`16 KiB`, matching Vibeden `library_metadata.cpp`).
pub const MAX_METADATA_BYTES: usize = 16 * 1024;

const MAX_PLAYERS_CHARS: usize = 32;

/// Error returned when a `metadata.json` file is oversized or malformed JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetadataError {
    /// Input exceeded [`MAX_METADATA_BYTES`].
    InputTooLarge {
        /// Actual byte length.
        len: usize,
    },
    /// Malformed JSON syntax.
    InvalidJson(String),
    /// Root JSON value was not an object.
    ExpectedObject,
}

impl fmt::Display for MetadataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge { len } => {
                write!(
                    f,
                    "metadata.json too large ({len} > {MAX_METADATA_BYTES} bytes)"
                )
            }
            Self::InvalidJson(msg) => write!(f, "invalid metadata JSON: {msg}"),
            Self::ExpectedObject => f.write_str("metadata.json root must be a JSON object"),
        }
    }
}

impl std::error::Error for MetadataError {}

/// Per-title metadata loaded from Vibeden `metadata.json` or embedded headers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LibraryMetadata {
    /// Display title override.
    pub title: Option<String>,
    /// Game synopsis / description.
    pub description: Option<String>,
    /// Developer name.
    pub developer: Option<String>,
    /// Publisher name.
    pub publisher: Option<String>,
    /// Genre label.
    pub genre: Option<String>,
    /// Release date (`YYYY`, `YYYY-MM`, or `YYYY-MM-DD`).
    pub release_date: Option<String>,
    /// Player count label (at most 32 chars).
    pub players: Option<String>,
    /// Normalized rating (`0.0..=1.0`).
    pub rating: Option<f64>,
}

impl LibraryMetadata {
    /// Merges `self` (higher priority, e.g. manual `metadata.json`) over `fallback`
    /// (e.g. `scraped/metadata.json` or embedded `.nro` NACP).
    #[must_use]
    pub fn merge_over(&self, fallback: &Self) -> Self {
        Self {
            title: self.title.clone().or_else(|| fallback.title.clone()),
            description: self
                .description
                .clone()
                .or_else(|| fallback.description.clone()),
            developer: self
                .developer
                .clone()
                .or_else(|| fallback.developer.clone()),
            publisher: self
                .publisher
                .clone()
                .or_else(|| fallback.publisher.clone()),
            genre: self.genre.clone().or_else(|| fallback.genre.clone()),
            release_date: self
                .release_date
                .clone()
                .or_else(|| fallback.release_date.clone()),
            players: self.players.clone().or_else(|| fallback.players.clone()),
            rating: self.rating.or(fallback.rating),
        }
    }
}

impl LibraryMetadata {
    /// Serializes the set fields as a Vibeden-compatible `metadata.json` object.
    #[must_use]
    pub fn to_json(&self) -> String {
        let fields = [
            ("title", self.title.as_deref()),
            ("description", self.description.as_deref()),
            ("developer", self.developer.as_deref()),
            ("publisher", self.publisher.as_deref()),
            ("genre", self.genre.as_deref()),
            ("releaseDate", self.release_date.as_deref()),
            ("players", self.players.as_deref()),
        ];
        let mut parts: Vec<String> = fields
            .iter()
            .filter_map(|(k, v)| v.map(|v| format!("  \"{k}\": {}", json_string(v))))
            .collect();
        if let Some(r) = self.rating {
            parts.push(format!("  \"rating\": {r}"));
        }
        if parts.is_empty() {
            return String::from("{}\n");
        }
        format!("{{\n{}\n}}\n", parts.join(",\n"))
    }
}

fn json_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().saturating_add(2));
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Parses a Vibeden `metadata.json` document (max 16 KiB, fail-closed on malformed JSON).
///
/// Unknown keys (such as scraper `"source"` maps) are gracefully ignored, matching Vibeden's
/// `library_metadata.cpp`.
pub fn parse_library_metadata(raw: &str) -> Result<LibraryMetadata, MetadataError> {
    if raw.len() > MAX_METADATA_BYTES {
        return Err(MetadataError::InputTooLarge { len: raw.len() });
    }
    let val = parse_json(raw).map_err(|e| MetadataError::InvalidJson(e.to_string()))?;
    let obj = val.as_object().ok_or(MetadataError::ExpectedObject)?;

    let mut meta = LibraryMetadata::default();
    for (k, v) in obj {
        match k.as_str() {
            "title" => meta.title = opt_trimmed_str(v),
            "description" => meta.description = opt_trimmed_str(v),
            "developer" => meta.developer = opt_trimmed_str(v),
            "publisher" => meta.publisher = opt_trimmed_str(v),
            "genre" => meta.genre = opt_trimmed_str(v),
            "releaseDate" => {
                if let Some(s) = opt_trimmed_str(v)
                    && is_valid_release_date(&s)
                {
                    meta.release_date = Some(s);
                }
            }
            "players" => {
                if let Some(s) = opt_trimmed_str(v)
                    && s.chars().count() <= MAX_PLAYERS_CHARS
                {
                    meta.players = Some(s);
                }
            }
            "rating" => {
                if let Some(r) = v.as_f64()
                    && (0.0..=1.0).contains(&r)
                {
                    meta.rating = Some(r);
                }
            }
            // Ignore `"source"`, `"icon"`, and any unknown scraper metadata keys gracefully.
            _ => {}
        }
    }
    Ok(meta)
}

fn opt_trimmed_str(val: &crate::json::JsonValue) -> Option<String> {
    let s = val.as_str()?.trim();
    (!s.is_empty()).then(|| s.to_owned())
}

fn is_valid_release_date(raw: &str) -> bool {
    let parts: Vec<&str> = raw.split('-').collect();
    match parts.as_slice() {
        [y] => y.len() == 4 && y.bytes().all(|b| b.is_ascii_digit()),
        [y, m] => {
            y.len() == 4
                && y.bytes().all(|b| b.is_ascii_digit())
                && m.len() == 2
                && m.parse::<u8>().is_ok_and(|mm| (1..=12).contains(&mm))
        }
        [y, m, d] => {
            y.len() == 4
                && y.bytes().all(|b| b.is_ascii_digit())
                && m.len() == 2
                && m.parse::<u8>().is_ok_and(|mm| (1..=12).contains(&mm))
                && d.len() == 2
                && d.parse::<u8>().is_ok_and(|dd| (1..=31).contains(&dd))
        }
        _ => false,
    }
}
