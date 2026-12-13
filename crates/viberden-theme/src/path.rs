//! Safe relative package path validation (`THEMES.md §5`).

use std::fmt;

/// Error returned when a theme asset path escapes the package folder or uses forbidden syntax.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathError {
    /// Path was empty or whitespace-padded.
    Empty,
    /// Path contained a URL scheme, drive letter, or colon.
    ForbiddenColonOrScheme,
    /// Path was absolute (started with `/`).
    AbsolutePath,
    /// Path contained a Windows backslash `\`.
    Backslash,
    /// Path contained a NUL byte or control character.
    ControlChar,
    /// Path contained an empty, `.`, or `..` segment.
    TraversalOrEmptySegment,
    /// Missing required `package:` prefix.
    MissingPackagePrefix,
}

impl fmt::Display for PathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::Empty => "asset path cannot be empty",
            Self::ForbiddenColonOrScheme => "asset path cannot contain URLs or drive letters",
            Self::AbsolutePath => "asset path must be relative",
            Self::Backslash => "asset path must use forward slashes",
            Self::ControlChar => "asset path contains control characters",
            Self::TraversalOrEmptySegment => {
                "asset path cannot contain '.', '..', or empty segments"
            }
            Self::MissingPackagePrefix => "expected `package:<relative-path>` reference",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for PathError {}

/// Validates a bare relative path inside a theme package (`THEMES.md §5`).
pub fn validate_relative_path(raw: &str) -> Result<&str, PathError> {
    if raw.is_empty() || raw.trim() != raw {
        return Err(PathError::Empty);
    }
    if raw.starts_with('/') {
        return Err(PathError::AbsolutePath);
    }
    if raw.contains('\\') {
        return Err(PathError::Backslash);
    }
    if raw.contains(':') {
        return Err(PathError::ForbiddenColonOrScheme);
    }
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(PathError::ControlChar);
    }
    for segment in raw.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(PathError::TraversalOrEmptySegment);
        }
    }
    Ok(raw)
}

/// Parses and validates a `package:<relative-path>` reference.
pub fn parse_package_ref(raw: &str) -> Result<&str, PathError> {
    let rest = raw
        .strip_prefix("package:")
        .ok_or(PathError::MissingPackagePrefix)?;
    validate_relative_path(rest)
}

/// Validates a theme or node identifier (`a-z`, `0-9`, `-`, nonempty).
#[must_use]
pub fn is_valid_id(raw: &str) -> bool {
    !raw.is_empty()
        && raw
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'-'))
}
