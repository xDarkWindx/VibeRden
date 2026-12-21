//! Index the CLI's `library-scan` leaves for the launcher: what each package file turned out to be.

use viberden_types::Platform;

/// One scanned `.nsp`/`.xci`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PackageIndexEntry {
    /// Host path of the package.
    pub path: String,
    /// File size when scanned; another size means the file changed.
    pub size: u64,
    /// Title ID in 16 hexadecimal digits; `None` when the package could not be read.
    pub title_id: Option<String>,
    /// Platform of the program.
    pub platform: Option<Platform>,
    /// Display version.
    pub version: Option<String>,
}

impl PackageIndexEntry {
    /// File name of the index inside the scan folder.
    pub const FILE_NAME: &'static str = "index.tsv";

    /// Reads an index. A malformed line is dropped: its package is simply scanned again.
    #[must_use]
    pub fn parse_index(text: &str) -> Vec<Self> {
        text.lines().filter_map(Self::parse_line).collect()
    }

    fn parse_line(line: &str) -> Option<Self> {
        let mut fields = line.splitn(5, '\t');
        let size = fields.next()?.parse().ok()?;
        let title_id = fields.next()?;
        let platform = match fields.next()? {
            "switch1" => Some(Platform::Switch1),
            "switch2" => Some(Platform::Switch2),
            "" => None,
            _ => return None,
        };
        let version = fields.next()?;
        let path = fields.next().filter(|p| !p.is_empty())?;
        let valid_id = title_id.len() == 16 && title_id.bytes().all(|b| b.is_ascii_hexdigit());
        if !title_id.is_empty() && !valid_id {
            return None;
        }
        let text = |s: &str| (!s.is_empty()).then(|| s.to_owned());
        Some(Self {
            path: path.to_owned(),
            size,
            title_id: text(title_id),
            platform,
            version: text(version),
        })
    }

    /// Writes an index, one tab-separated line per package with the path last.
    #[must_use]
    pub fn format_index(entries: &[Self]) -> String {
        let mut out = String::new();
        for e in entries {
            let platform = match e.platform {
                Some(Platform::Switch1) => "switch1",
                Some(Platform::Switch2) => "switch2",
                None => "",
            };
            let fields = [
                &e.size.to_string(),
                e.title_id.as_deref().unwrap_or(""),
                platform,
                e.version.as_deref().unwrap_or(""),
                &e.path,
            ];
            out.push_str(&fields.join("\t"));
            out.push('\n');
        }
        out
    }
}
