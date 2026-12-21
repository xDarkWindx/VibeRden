//! Reader for the subset of Qt style sheets (`.qss`) a theme package can carry (`style.sheet`).
//!
//! The same package drives Vibeden (Qt) and VibeRden (egui). Selectors keep their Qt meaning: views
//! describe what they draw as a path of Qt-like elements and get back the box the sheet gives it.
//! Properties and selectors without an equivalent are listed in [`StyleSheet::unsupported`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::iter::Peekable;
use std::path::Path;
use std::str::Chars;

use crate::color::Rgba;
use crate::model::{GradientDirection, GradientSpec, ThemeError, ThemeStyle};
use crate::path::validate_relative_path;

/// Largest accepted sheet (`1 MiB`).
pub const MAX_SHEET_BYTES: usize = 1024 * 1024;

/// One widget in the path from the window down to what is drawn.
#[derive(Debug, Clone, Copy, Default)]
pub struct SheetElement<'a> {
    /// Qt class and its bases, e.g. `["QToolButton", "QAbstractButton"]`; `QWidget` always matches.
    pub types: &'a [&'a str],
    /// Object name (`#id`).
    pub id: &'a str,
    /// Properties (`[name="value"]`).
    pub attrs: &'a [(&'a str, &'a str)],
    /// Active pseudo-states (`hover`, `pressed`, `checked`, `disabled`, `focus`, ...).
    pub states: &'a [&'a str],
}

/// Background paint.
#[derive(Debug, Clone, PartialEq)]
pub enum SheetFill {
    /// Plain color.
    Solid(Rgba),
    /// Linear gradient along one axis.
    Gradient(GradientSpec),
}

/// Box properties a sheet gives one element; `None` means the sheet does not say.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BoxStyle {
    /// Background paint.
    pub background: Option<SheetFill>,
    /// Text color.
    pub color: Option<Rgba>,
    /// Border width.
    pub border_width: Option<f32>,
    /// Border color.
    pub border_color: Option<Rgba>,
    /// Corner radius.
    pub radius: Option<f32>,
    /// Padding `[top, right, bottom, left]`.
    pub padding: [Option<f32>; 4],
    /// Margin `[top, right, bottom, left]`.
    pub margin: [Option<f32>; 4],
    /// Fixed or minimum content width.
    pub min_width: Option<f32>,
    /// Maximum content width.
    pub max_width: Option<f32>,
    /// Fixed or minimum content height.
    pub min_height: Option<f32>,
    /// Maximum content height.
    pub max_height: Option<f32>,
    /// Font family name.
    pub font_family: Option<String>,
    /// Font size in pixels.
    pub font_size: Option<f32>,
    /// Font weight (`100..=900`).
    pub font_weight: Option<u16>,
    /// Icon side in pixels.
    pub icon_size: Option<f32>,
    /// Package-relative image; empty for `none`.
    pub image: Option<String>,
}

impl BoxStyle {
    fn merge(&mut self, over: &Self) {
        fn set<T: Clone>(slot: &mut Option<T>, over: Option<&T>) {
            if let Some(v) = over {
                *slot = Some(v.clone());
            }
        }
        set(&mut self.background, over.background.as_ref());
        set(&mut self.color, over.color.as_ref());
        set(&mut self.border_width, over.border_width.as_ref());
        set(&mut self.border_color, over.border_color.as_ref());
        set(&mut self.radius, over.radius.as_ref());
        for (slot, v) in self.padding.iter_mut().zip(&over.padding) {
            set(slot, v.as_ref());
        }
        for (slot, v) in self.margin.iter_mut().zip(&over.margin) {
            set(slot, v.as_ref());
        }
        set(&mut self.min_width, over.min_width.as_ref());
        set(&mut self.max_width, over.max_width.as_ref());
        set(&mut self.min_height, over.min_height.as_ref());
        set(&mut self.max_height, over.max_height.as_ref());
        set(&mut self.font_family, over.font_family.as_ref());
        set(&mut self.font_size, over.font_size.as_ref());
        set(&mut self.font_weight, over.font_weight.as_ref());
        set(&mut self.icon_size, over.icon_size.as_ref());
        set(&mut self.image, over.image.as_ref());
    }

    /// Applies one declaration; `false` when there is no equivalent for it.
    fn declare(&mut self, property: &str, value: &str) -> bool {
        match property {
            "background" | "background-color" => {
                let fill = parse_fill(value);
                let known = fill.is_some();
                self.background = fill.or_else(|| self.background.take());
                known
            }
            "color" => store(&mut self.color, parse_color(value)),
            "border" => self.declare_border(value),
            "border-width" => store(&mut self.border_width, parse_px(value)),
            "border-color" => store(&mut self.border_color, parse_color(value)),
            "border-radius" => store(&mut self.radius, parse_px(value)),
            "padding" => store_sides(&mut self.padding, value),
            "margin" => store_sides(&mut self.margin, value),
            "width" => {
                store(&mut self.min_width, parse_px(value))
                    && store(&mut self.max_width, parse_px(value))
            }
            "height" => {
                store(&mut self.min_height, parse_px(value))
                    && store(&mut self.max_height, parse_px(value))
            }
            "min-width" => store(&mut self.min_width, parse_px(value)),
            "max-width" => store(&mut self.max_width, parse_px(value)),
            "min-height" => store(&mut self.min_height, parse_px(value)),
            "max-height" => store(&mut self.max_height, parse_px(value)),
            "font-family" => {
                let first = value.split(',').next().unwrap_or(value);
                let name = first.trim().trim_matches(['"', '\'']);
                store(
                    &mut self.font_family,
                    (!name.is_empty()).then(|| name.to_owned()),
                )
            }
            "font-size" => store(&mut self.font_size, parse_px(value)),
            "font-weight" => store(
                &mut self.font_weight,
                match value {
                    "normal" => Some(400),
                    "bold" => Some(700),
                    other => other.parse().ok(),
                },
            ),
            "qproperty-iconSize" => store(
                &mut self.icon_size,
                value.split_whitespace().next().and_then(parse_px),
            ),
            "image" => store(
                &mut self.image,
                if value == "none" {
                    Some(String::new())
                } else {
                    parse_url(value)
                },
            ),
            _ => self.declare_side(property, value),
        }
    }

    fn declare_border(&mut self, value: &str) -> bool {
        if value == "none" {
            self.border_width = Some(0.0);
            return true;
        }
        let mut known = true;
        for word in split_outside_parens(value, char::is_whitespace) {
            if let Some(px) = parse_px(word) {
                self.border_width = Some(px);
            } else if let Some(c) = parse_color(word) {
                self.border_color = Some(c);
            } else if word != "solid" {
                known = false;
            }
        }
        known
    }

    fn declare_side(&mut self, property: &str, value: &str) -> bool {
        let (sides, side) = if let Some(side) = property.strip_prefix("padding-") {
            (&mut self.padding, side)
        } else if let Some(side) = property.strip_prefix("margin-") {
            (&mut self.margin, side)
        } else {
            return false;
        };
        let [top, right, bottom, left] = sides;
        let slot = match side {
            "top" => top,
            "right" => right,
            "bottom" => bottom,
            "left" => left,
            _ => return false,
        };
        store(slot, parse_px(value))
    }
}

fn store<T>(slot: &mut Option<T>, value: Option<T>) -> bool {
    let known = value.is_some();
    if known {
        *slot = value;
    }
    known
}

fn store_sides(sides: &mut [Option<f32>; 4], value: &str) -> bool {
    let parsed: Option<Vec<f32>> = value.split_whitespace().map(parse_px).collect();
    let expanded = match parsed.as_deref() {
        Some(&[all]) => [all; 4],
        Some(&[v, h]) => [v, h, v, h],
        Some(&[t, h, b]) => [t, h, b, h],
        Some(&[t, r, b, l]) => [t, r, b, l],
        _ => return false,
    };
    *sides = expanded.map(Some);
    true
}

fn parse_px(value: &str) -> Option<f32> {
    let (number, scale) = if let Some(n) = value.strip_suffix("px") {
        (n, 1.0)
    } else if let Some(n) = value.strip_suffix("pt") {
        (n, 96.0 / 72.0)
    } else if value == "0" {
        (value, 1.0)
    } else {
        return None;
    };
    number
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|n| n.is_finite())
        .map(|n| n * scale)
}

/// Reads a color as Qt does: eight hexadecimal digits are `#AARRGGBB`.
fn parse_color(value: &str) -> Option<Rgba> {
    if value == "transparent" || value == "none" {
        return Some(Rgba::new(0, 0, 0, 0));
    }
    if value.starts_with('#') {
        let c = Rgba::parse_hex(value).ok()?;
        return Some(if value.len() == 9 {
            Rgba::new(c.g, c.b, c.a, c.r)
        } else {
            c
        });
    }
    let args = value
        .strip_prefix("rgba(")
        .or_else(|| value.strip_prefix("rgb("))?
        .strip_suffix(')')?;
    let parts: Option<Vec<u8>> = args.split(',').map(|p| p.trim().parse().ok()).collect();
    match parts.as_deref() {
        Some(&[r, g, b]) => Some(Rgba::rgb(r, g, b)),
        Some(&[r, g, b, a]) => Some(Rgba::new(r, g, b, a)),
        _ => None,
    }
}

fn parse_url(value: &str) -> Option<String> {
    let inner = value.strip_prefix("url(")?.strip_suffix(')')?;
    let rel = inner.trim().trim_matches(['"', '\'']);
    validate_relative_path(rel).ok().map(str::to_owned)
}

fn parse_fill(value: &str) -> Option<SheetFill> {
    let Some(args) = value
        .strip_prefix("qlineargradient(")
        .and_then(|v| v.strip_suffix(')'))
    else {
        return parse_color(value).map(SheetFill::Solid);
    };
    let mut ends = [0.0f32; 4];
    let mut stops = Vec::new();
    for arg in split_outside_parens(args, |c| c == ',') {
        let (key, val) = arg.trim().split_once(':')?;
        let val = val.trim();
        if key == "stop" {
            let (at, color) = val.split_once(char::is_whitespace)?;
            stops.push((at.parse().ok()?, parse_color(color.trim())?));
            continue;
        }
        let [x1, y1, x2, y2] = &mut ends;
        let slot = match key {
            "x1" => x1,
            "y1" => y1,
            "x2" => x2,
            "y2" => y2,
            _ => return None,
        };
        *slot = val.parse().ok()?;
    }
    let [x1, y1, x2, y2] = ends;
    let direction = if (y2 - y1).abs() > (x2 - x1).abs() {
        GradientDirection::Vertical
    } else {
        GradientDirection::Horizontal
    };
    (!stops.is_empty()).then_some(SheetFill::Gradient(GradientSpec { stops, direction }))
}

fn split_outside_parens(text: &str, is_separator: impl Fn(char) -> bool) -> Vec<&str> {
    let mut depth = 0u32;
    text.split(move |c| {
        match c {
            '(' => depth = depth.saturating_add(1),
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        depth == 0 && is_separator(c)
    })
    .filter(|part| !part.trim().is_empty())
    .collect()
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Compound {
    type_name: Option<String>,
    id: Option<String>,
    attrs: Vec<(String, String)>,
    /// `(negated, state)`.
    states: Vec<(bool, String)>,
    /// Whether the compound to the left must be the direct parent.
    child_of_previous: bool,
    seen: bool,
}

impl Compound {
    fn matches(&self, el: &SheetElement<'_>) -> bool {
        self.type_name
            .as_deref()
            .is_none_or(|t| t == "QWidget" || el.types.contains(&t))
            && self.id.as_deref().is_none_or(|id| id == el.id)
            && self
                .attrs
                .iter()
                .all(|(k, v)| el.attrs.contains(&(k.as_str(), v.as_str())))
            && self
                .states
                .iter()
                .all(|(negated, s)| el.states.contains(&s.as_str()) != *negated)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Selector {
    compounds: Vec<Compound>,
    subcontrol: Option<String>,
    /// `(ids, attributes and states, types)`.
    specificity: (usize, usize, usize),
}

fn path_matches(compounds: &[Compound], path: &[SheetElement<'_>]) -> bool {
    let (Some((last, outer)), Some((el, parents))) = (compounds.split_last(), path.split_last())
    else {
        return false;
    };
    if !last.matches(el) {
        return false;
    }
    if outer.is_empty() {
        return true;
    }
    if last.child_of_previous {
        return path_matches(outer, parents);
    }
    (1..=parents.len())
        .filter_map(|n| parents.get(..n))
        .any(|prefix| path_matches(outer, prefix))
}

fn read_name(chars: &mut Peekable<Chars<'_>>) -> String {
    let mut name = String::new();
    while let Some(c) = chars.next_if(|c| c.is_alphanumeric() || matches!(c, '_' | '-')) {
        name.push(c);
    }
    name
}

fn parse_selector(text: &str) -> Option<Selector> {
    let mut chars = text.trim().chars().peekable();
    let mut compounds: Vec<Compound> = Vec::new();
    let mut current = Compound::default();
    let mut subcontrol = None;
    while let Some(&c) = chars.peek() {
        if c.is_alphanumeric() || c == '_' {
            current.type_name = Some(read_name(&mut chars));
            current.seen = true;
            continue;
        }
        chars.next();
        match c {
            '*' => {}
            '>' => {
                if current.seen {
                    compounds.push(std::mem::take(&mut current));
                }
                current.child_of_previous = true;
                continue;
            }
            c if c.is_whitespace() => {
                if current.seen {
                    compounds.push(std::mem::take(&mut current));
                }
                continue;
            }
            '#' => current.id = Some(read_name(&mut chars)),
            '[' => {
                let mut body = String::new();
                loop {
                    match chars.next()? {
                        ']' => break,
                        ch => body.push(ch),
                    }
                }
                let (name, value) = body.split_once('=')?;
                let value = value.trim().trim_matches('"');
                current
                    .attrs
                    .push((name.trim().to_owned(), value.to_owned()));
            }
            ':' if chars.next_if_eq(&':').is_some() => subcontrol = Some(read_name(&mut chars)),
            ':' => {
                let negated = chars.next_if_eq(&'!').is_some();
                current.states.push((negated, read_name(&mut chars)));
            }
            _ => return None,
        }
        current.seen = true;
    }
    if current.seen {
        compounds.push(current);
    }
    let specificity = compounds.iter().fold(
        (0usize, 0usize, usize::from(subcontrol.is_some())),
        |(ids, props, types), c| {
            (
                ids.saturating_add(usize::from(c.id.is_some())),
                props
                    .saturating_add(c.attrs.len())
                    .saturating_add(c.states.len()),
                types.saturating_add(usize::from(c.type_name.is_some())),
            )
        },
    );
    (!compounds.is_empty()).then_some(Selector {
        compounds,
        subcontrol,
        specificity,
    })
}

#[derive(Debug, Clone, PartialEq)]
struct Rule {
    selector: Selector,
    style: BoxStyle,
}

/// Parsed style sheet, ordered so later rules win.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StyleSheet {
    rules: Vec<Rule>,
    /// Selectors and properties of the sheet that have no equivalent here.
    pub unsupported: BTreeSet<String>,
}

impl StyleSheet {
    /// Box of the innermost element of `path` (outermost first), or of one of its subcontrols.
    #[must_use]
    pub fn resolve(&self, path: &[SheetElement<'_>], subcontrol: Option<&str>) -> BoxStyle {
        let mut out = BoxStyle::default();
        for rule in &self.rules {
            if rule.selector.subcontrol.as_deref() == subcontrol
                && path_matches(&rule.selector.compounds, path)
            {
                out.merge(&rule.style);
            }
        }
        out
    }
}

/// Parses a `.qss` text, replacing each `@name@` with its color in `tokens`.
pub fn parse_sheet(text: &str, tokens: &BTreeMap<String, Rgba>) -> Result<StyleSheet, ThemeError> {
    if text.len() > MAX_SHEET_BYTES {
        return Err(ThemeError::new("sheet", "style sheet exceeds 1 MiB"));
    }
    let plain = strip_comments(text)?;
    let mut sheet = StyleSheet::default();
    let mut rest = plain.as_str();
    while let Some((selectors, after)) = rest.split_once('{') {
        let (body, tail) = after.split_once('}').ok_or_else(|| {
            ThemeError::new("sheet", format!("unclosed rule `{}`", selectors.trim()))
        })?;
        rest = tail;
        let mut style = BoxStyle::default();
        for decl in body.split(';').map(str::trim).filter(|d| !d.is_empty()) {
            let (property, value) = decl.split_once(':').ok_or_else(|| {
                ThemeError::new("sheet", format!("expected `property: value`, got `{decl}`"))
            })?;
            let value = replace_tokens(value.trim(), tokens)?;
            if !style.declare(property.trim(), &value) {
                sheet.unsupported.insert(property.trim().to_owned());
            }
        }
        for raw in selectors.split(',') {
            match parse_selector(raw) {
                Some(selector) => sheet.rules.push(Rule {
                    selector,
                    style: style.clone(),
                }),
                None => {
                    sheet.unsupported.insert(raw.trim().to_owned());
                }
            }
        }
    }
    if !rest.trim().is_empty() {
        return Err(ThemeError::new(
            "sheet",
            format!("unexpected text `{}`", rest.trim()),
        ));
    }
    // Stable: rules of equal specificity keep the order of the file.
    sheet.rules.sort_by_key(|r| r.selector.specificity);
    Ok(sheet)
}

fn strip_comments(text: &str) -> Result<String, ThemeError> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((before, after)) = rest.split_once("/*") {
        out.push_str(before);
        out.push(' ');
        rest = after
            .split_once("*/")
            .ok_or_else(|| ThemeError::new("sheet", "unclosed comment"))?
            .1;
    }
    out.push_str(rest);
    Ok(out)
}

fn replace_tokens(value: &str, tokens: &BTreeMap<String, Rgba>) -> Result<String, ThemeError> {
    let mut out = String::with_capacity(value.len());
    for (idx, part) in value.split('@').enumerate() {
        if idx & 1 == 0 {
            out.push_str(part);
            continue;
        }
        let c = tokens
            .get(part)
            .ok_or_else(|| ThemeError::new("sheet", format!("unknown token `@{part}@`")))?;
        let _ = write!(out, "rgba({}, {}, {}, {})", c.r, c.g, c.b, c.a);
    }
    Ok(out)
}

/// Loads the sheet `style` names from the package folder `root`, if it names one.
pub fn load_style_sheet(root: &Path, style: &ThemeStyle) -> Result<Option<StyleSheet>, ThemeError> {
    let Some(rel) = &style.sheet else {
        return Ok(None);
    };
    let text = fs::read_to_string(root.join(rel))
        .map_err(|e| ThemeError::new(rel.clone(), format!("cannot read style sheet: {e}")))?;
    parse_sheet(&text, &style.sheet_tokens)
        .map(Some)
        .map_err(|e| ThemeError::new(rel.clone(), e.to_string()))
}
