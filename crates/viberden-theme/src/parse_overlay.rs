//! Vibeden v1 `overlay` layer parser and validator (`THEMES.md §8`).

use std::collections::BTreeSet;

use crate::color::Rgba;
use crate::json::JsonValue;
use crate::model::{
    GraphPosition, OverlayAnchor, OverlayBlock, OverlayBorder, OverlayGlow, OverlayLayer,
    OverlayOptionChoice, OverlayOptionGroup, OverlayOverride, OverlayStyle, ThemeError,
};
use crate::parse::{parse_u8_range, parse_u16_range, require_object, require_str};

pub(crate) fn parse_overlay_layer(val: &JsonValue, path: &str) -> Result<OverlayLayer, ThemeError> {
    let obj = require_object(val, path)?;
    let mut blocks: Option<Vec<OverlayBlock>> = None;
    let mut columns: u8 = 1;
    let mut graph_position = GraphPosition::Inline;
    let mut anchor = OverlayAnchor::TopLeft;
    let mut margin: u16 = 10;
    let mut scale: f64 = 1.0;
    let mut font: Option<String> = None;
    let mut style = OverlayStyle::default();
    let mut variants = Vec::new();
    let mut options = Vec::new();

    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "blocks" => blocks = Some(parse_overlay_blocks(v, &fp)?),
            "columns" => columns = parse_u8_range(v, 1, 2, &fp)?,
            "graphPosition" => graph_position = parse_graph_position(v, &fp)?,
            "anchor" => anchor = parse_overlay_anchor(v, &fp)?,
            "margin" => margin = parse_u16_range(v, 0, 256, &fp)?,
            "scale" => scale = parse_overlay_scale(v, &fp)?,
            "font" => font = Some(parse_nonempty_font_family(v, &fp)?),
            "style" => style = parse_overlay_style(v, &fp)?,
            "variants" => variants = parse_overlay_variants(v, &fp)?,
            "options" => options = parse_overlay_options(v, &fp)?,
            _ => return Err(ThemeError::new(fp, format!("unknown overlay key `{k}`"))),
        }
    }

    let blocks = blocks
        .ok_or_else(|| ThemeError::new(format!("{path}.blocks"), "missing required `blocks`"))?;
    Ok(OverlayLayer {
        blocks,
        columns,
        graph_position,
        anchor,
        margin,
        scale,
        font,
        style,
        variants,
        options,
    })
}

fn parse_overlay_blocks(val: &JsonValue, path: &str) -> Result<Vec<OverlayBlock>, ThemeError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ThemeError::new(path, "expected array of block names"))?;
    if arr.is_empty() {
        return Err(ThemeError::new(path, "`blocks` cannot be empty"));
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let ip = format!("{path}[{idx}]");
        let name = require_str(item, &ip)?;
        let block = match name {
            "header" => OverlayBlock::Header,
            "fps" => OverlayBlock::Fps,
            "frametime" => OverlayBlock::Frametime,
            "graph" => OverlayBlock::Graph,
            "threads" => OverlayBlock::Threads,
            "tail" => OverlayBlock::Tail,
            "settling" => OverlayBlock::Settling,
            "shaders" => OverlayBlock::Shaders,
            "vram" => OverlayBlock::Vram,
            "policies" => OverlayBlock::Policies,
            "stats" => OverlayBlock::Stats,
            "ram" => OverlayBlock::Ram,
            "ramFree" => OverlayBlock::RamFree,
            "cpu" => OverlayBlock::Cpu,
            "vramFree" => OverlayBlock::VramFree,
            other => {
                return Err(ThemeError::new(
                    ip,
                    format!("unknown overlay block `{other}`"),
                ));
            }
        };
        if !seen.insert(name) {
            return Err(ThemeError::new(
                ip,
                format!("duplicate overlay block `{name}`"),
            ));
        }
        out.push(block);
    }
    Ok(out)
}

fn parse_graph_position(val: &JsonValue, path: &str) -> Result<GraphPosition, ThemeError> {
    match require_str(val, path)? {
        "inline" => Ok(GraphPosition::Inline),
        "left" => Ok(GraphPosition::Left),
        "right" => Ok(GraphPosition::Right),
        other => Err(ThemeError::new(
            path,
            format!("unknown graphPosition `{other}`"),
        )),
    }
}

fn parse_overlay_anchor(val: &JsonValue, path: &str) -> Result<OverlayAnchor, ThemeError> {
    match require_str(val, path)? {
        "topLeft" => Ok(OverlayAnchor::TopLeft),
        "top" => Ok(OverlayAnchor::Top),
        "topRight" => Ok(OverlayAnchor::TopRight),
        "left" => Ok(OverlayAnchor::Left),
        "right" => Ok(OverlayAnchor::Right),
        "bottomLeft" => Ok(OverlayAnchor::BottomLeft),
        "bottom" => Ok(OverlayAnchor::Bottom),
        "bottomRight" => Ok(OverlayAnchor::BottomRight),
        other => Err(ThemeError::new(path, format!("unknown anchor `{other}`"))),
    }
}

fn parse_overlay_scale(val: &JsonValue, path: &str) -> Result<f64, ThemeError> {
    let n = val
        .as_f64()
        .ok_or_else(|| ThemeError::new(path, "expected number for `scale`"))?;
    Ok(n.clamp(0.5, 2.0))
}

fn parse_nonempty_font_family(val: &JsonValue, path: &str) -> Result<String, ThemeError> {
    let s = require_str(val, path)?;
    if s.trim().is_empty() || s.contains('/') || s.contains('\\') {
        return Err(ThemeError::new(
            path,
            "overlay `font` must be a non-empty family name (not a file path)",
        ));
    }
    Ok(s.to_owned())
}

fn parse_hex_color(val: &JsonValue, path: &str) -> Result<Rgba, ThemeError> {
    let s = require_str(val, path)?;
    Rgba::parse_hex(s).map_err(|e| ThemeError::new(path, e.to_string()))
}

fn parse_overlay_style(val: &JsonValue, path: &str) -> Result<OverlayStyle, ThemeError> {
    let obj = require_object(val, path)?;
    let mut style = OverlayStyle::default();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "background" => style.background = Some(parse_hex_color(v, &fp)?),
            "border" => style.border = Some(parse_overlay_border(v, &fp)?),
            "radius" => style.radius = Some(parse_u8_range(v, 0, 32, &fp)?),
            "padding" => style.padding = Some(parse_u8_range(v, 0, 32, &fp)?),
            "gap" => style.gap = Some(parse_u8_range(v, 0, 32, &fp)?),
            "glow" => style.glow = Some(parse_overlay_glow(v, &fp)?),
            "text" => style.text = Some(parse_hex_color(v, &fp)?),
            "label" => style.label = Some(parse_hex_color(v, &fp)?),
            "graph" => style.graph = Some(parse_hex_color(v, &fp)?),
            "fps" => style.fps = Some(parse_hex_color(v, &fp)?),
            "frametime" => style.frametime = Some(parse_hex_color(v, &fp)?),
            "good" => style.good = Some(parse_hex_color(v, &fp)?),
            "warn" => style.warn = Some(parse_hex_color(v, &fp)?),
            "bad" => style.bad = Some(parse_hex_color(v, &fp)?),
            _ => {
                return Err(ThemeError::new(
                    fp,
                    format!("unknown overlay style key `{k}`"),
                ));
            }
        }
    }
    Ok(style)
}

fn parse_overlay_border(val: &JsonValue, path: &str) -> Result<OverlayBorder, ThemeError> {
    let obj = require_object(val, path)?;
    let mut color = None;
    let mut width = 1u8;
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "color" => color = Some(parse_hex_color(v, &fp)?),
            "width" => width = parse_u8_range(v, 0, 8, &fp)?,
            _ => return Err(ThemeError::new(fp, format!("unknown border key `{k}`"))),
        }
    }
    let color = color.ok_or_else(|| ThemeError::new(path, "border requires `color`"))?;
    Ok(OverlayBorder { color, width })
}

fn parse_overlay_glow(val: &JsonValue, path: &str) -> Result<OverlayGlow, ThemeError> {
    let obj = require_object(val, path)?;
    let mut color = None;
    let mut radius = 0u8;
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "color" => color = Some(parse_hex_color(v, &fp)?),
            "radius" => radius = parse_u8_range(v, 0, 32, &fp)?,
            _ => return Err(ThemeError::new(fp, format!("unknown glow key `{k}`"))),
        }
    }
    let color = color.ok_or_else(|| ThemeError::new(path, "glow requires `color`"))?;
    Ok(OverlayGlow { color, radius })
}

fn parse_overlay_override(
    val: &JsonValue,
    path: &str,
    allow_name: bool,
) -> Result<(Option<String>, OverlayOverride), ThemeError> {
    let obj = require_object(val, path)?;
    let mut name = None;
    let mut ov = OverlayOverride::default();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "name" if allow_name => name = Some(require_str(v, &fp)?.to_owned()),
            "blocks" => ov.blocks = Some(parse_overlay_blocks(v, &fp)?),
            "columns" => ov.columns = Some(parse_u8_range(v, 1, 2, &fp)?),
            "graphPosition" => ov.graph_position = Some(parse_graph_position(v, &fp)?),
            "anchor" => ov.anchor = Some(parse_overlay_anchor(v, &fp)?),
            "margin" => ov.margin = Some(parse_u16_range(v, 0, 256, &fp)?),
            "scale" => ov.scale = Some(parse_overlay_scale(v, &fp)?),
            "font" => ov.font = Some(parse_nonempty_font_family(v, &fp)?),
            "style" => ov.style = Some(parse_overlay_style(v, &fp)?),
            _ => {
                return Err(ThemeError::new(
                    fp,
                    format!("unknown overlay override key `{k}`"),
                ));
            }
        }
    }
    Ok((name, ov))
}

fn parse_overlay_variants(
    val: &JsonValue,
    path: &str,
) -> Result<Vec<(String, OverlayOverride)>, ThemeError> {
    let obj = require_object(val, path)?;
    if obj.len() > 16 {
        return Err(ThemeError::new(path, "at most 16 overlay variants allowed"));
    }
    let mut out = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        let (_, ov) = parse_overlay_override(v, &fp, false)?;
        out.push((k.clone(), ov));
    }
    Ok(out)
}

fn parse_overlay_options(
    val: &JsonValue,
    path: &str,
) -> Result<Vec<OverlayOptionGroup>, ThemeError> {
    let obj = require_object(val, path)?;
    if obj.len() > 16 {
        return Err(ThemeError::new(path, "at most 16 option groups allowed"));
    }
    let mut groups = Vec::with_capacity(obj.len());
    for (gid, gval) in obj {
        let gp = format!("{path}.{gid}");
        let gobj = require_object(gval, &gp)?;
        let mut name = gid.clone();
        let mut default = None;
        let mut choices = Vec::new();
        for (k, v) in gobj {
            let fp = format!("{gp}.{k}");
            match k.as_str() {
                "name" => require_str(v, &fp)?.clone_into(&mut name),
                "default" => default = Some(require_str(v, &fp)?.to_owned()),
                "choices" => {
                    let cobj = require_object(v, &fp)?;
                    if cobj.is_empty() || cobj.len() > 16 {
                        return Err(ThemeError::new(fp, "choices must have 1 to 16 entries"));
                    }
                    for (cid, cval) in cobj {
                        let cp = format!("{fp}.{cid}");
                        let (cname, overrides) = parse_overlay_override(cval, &cp, true)?;
                        choices.push(OverlayOptionChoice {
                            id: cid.clone(),
                            name: cname.unwrap_or_else(|| cid.clone()),
                            overrides,
                        });
                    }
                }
                _ => {
                    return Err(ThemeError::new(
                        fp,
                        format!("unknown option group key `{k}`"),
                    ));
                }
            }
        }
        let default = match default {
            Some(d) => {
                if !choices.iter().any(|c| c.id == d) {
                    return Err(ThemeError::new(
                        format!("{gp}.default"),
                        format!("default choice `{d}` not found"),
                    ));
                }
                d
            }
            None => choices
                .first()
                .ok_or_else(|| ThemeError::new(gp.clone(), "option group missing `choices`"))?
                .id
                .clone(),
        };
        groups.push(OverlayOptionGroup {
            id: gid.clone(),
            name,
            default,
            choices,
        });
    }
    Ok(groups)
}
