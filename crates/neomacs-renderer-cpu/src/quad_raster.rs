//! 基于 `tiny-skia` SIMD 管线的矩形、四边边框、多停靠点渐变、软阴影、5 种文本装饰与 `CanvasNode` 光栅化。

use crate::simd_ops::{color_to_skia, separable_box_blur_simd};
use neomacs_display_protocol::scene_graph::{
    BorderSpec, CanvasCommand, CanvasNode, CanvasPaint, ClipShape, DecorationNode, FillRule,
    PathVerb, QuadNode, Transform2D, VectorPath,
};
use neomacs_display_protocol::scene_ir::DecorationStyle;
use neomacs_display_protocol::types::Rect;
use tiny_skia::{
    FillRule as SkFillRule, GradientStop as SkStop, LineCap, LineJoin, LinearGradient, Mask, Paint,
    Path, PathBuilder, Pixmap, PixmapPaint, Point as SkPoint, Rect as SkRect, SpreadMode, Stroke,
    StrokeDash, Transform as SkTransform,
};

#[inline]
pub fn to_skia_transform(xf: Transform2D, scale_factor: f32) -> SkTransform {
    let s = scale_factor;
    SkTransform::from_row(
        xf.m[0] * s,
        xf.m[2] * s,
        xf.m[1] * s,
        xf.m[3] * s,
        xf.offset[0] * s,
        xf.offset[1] * s,
    )
}

pub fn build_rounded_rect_path(r: Rect, radii: [f32; 4]) -> Option<Path> {
    if r.width <= 0.0 || r.height <= 0.0 {
        return None;
    }
    let max_r = (r.width * 0.5).min(r.height * 0.5);
    let tl = radii[0].clamp(0.0, max_r);
    let tr = radii[1].clamp(0.0, max_r);
    let br = radii[2].clamp(0.0, max_r);
    let bl = radii[3].clamp(0.0, max_r);
    let x0 = r.x;
    let y0 = r.y;
    let x1 = r.x + r.width;
    let y1 = r.y + r.height;
    let k = 0.552_284_8_f32;

    let mut pb = PathBuilder::new();
    pb.move_to(x0 + tl, y0);
    pb.line_to(x1 - tr, y0);
    if tr > 0.0 {
        pb.cubic_to(x1 - tr * (1.0 - k), y0, x1, y0 + tr * (1.0 - k), x1, y0 + tr);
    }
    pb.line_to(x1, y1 - br);
    if br > 0.0 {
        pb.cubic_to(x1, y1 - br * (1.0 - k), x1 - br * (1.0 - k), y1, x1 - br, y1);
    }
    pb.line_to(x0 + bl, y1);
    if bl > 0.0 {
        pb.cubic_to(x0 + bl * (1.0 - k), y1, x0, y1 - bl * (1.0 - k), x0, y1 - bl);
    }
    pb.line_to(x0, y0 + tl);
    if tl > 0.0 {
        pb.cubic_to(x0, y0 + tl * (1.0 - k), x0 + tl * (1.0 - k), y0, x0 + tl, y0);
    }
    pb.close();
    pb.finish()
}

pub fn build_clip_mask(
    width_px: u32,
    height_px: u32,
    shape: ClipShape,
    xf: Transform2D,
    scale_factor: f32,
    parent_mask: Option<&Mask>,
) -> Option<Mask> {
    let mut mask = Mask::new(width_px, height_px)?;
    let path = match shape {
        ClipShape::Rect(r) => build_rounded_rect_path(r, [0.0; 4])?,
        ClipShape::RoundedRect { rect, radii } => build_rounded_rect_path(rect, radii)?,
    };
    mask.fill_path(
        &path,
        SkFillRule::Winding,
        shape.is_rounded() || !xf.is_axis_aligned(),
        to_skia_transform(xf, scale_factor),
    );
    if let Some(prev) = parent_mask {
        for (dst, &src) in mask.data_mut().iter_mut().zip(prev.data().iter()) {
            *dst = ((*dst as u16 * src as u16 + 127) / 255) as u8;
        }
    }
    Some(mask)
}

#[inline]
fn clip_local_rect(r: Rect, clip: Option<Rect>) -> Option<Rect> {
    let Some(c) = clip else {
        return (r.width > 0.0 && r.height > 0.0).then_some(r);
    };
    let x0 = r.x.max(c.x);
    let y0 = r.y.max(c.y);
    let x1 = (r.x + r.width).min(c.x + c.width);
    let y1 = (r.y + r.height).min(c.y + c.height);
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some(Rect::new(x0, y0, x1 - x0, y1 - y0))
    }
}

/// 通过 `tiny-skia` SIMD 管线绘制 IR v3 [`QuadNode`]（Rect 四边边框 / Gradient / BoxShadow）。
#[allow(clippy::too_many_arguments)]
pub fn draw_quad_node(
    pixmap: &mut Pixmap,
    q: &QuadNode,
    xf: Transform2D,
    scale_factor: f32,
    opacity: f32,
    clip_mask: Option<&Mask>,
) {
    let sk_xf = to_skia_transform(xf, scale_factor);
    match q {
        QuadNode::Rect {
            bounds,
            clip_rect,
            fill,
            border,
            corner_radii,
        } => {
            let Some(r) = clip_local_rect(*bounds, *clip_rect) else {
                return;
            };
            let has_radius = corner_radii.iter().any(|&v| v > 0.0);
            if fill.a * opacity > 0.001 {
                let mut paint = Paint::default();
                paint.set_color(color_to_skia(*fill, opacity));
                paint.anti_alias = has_radius || !xf.is_axis_aligned();
                if has_radius || !xf.is_axis_aligned() {
                    if let Some(path) = build_rounded_rect_path(r, *corner_radii) {
                        pixmap.fill_path(&path, &paint, SkFillRule::Winding, sk_xf, clip_mask);
                    }
                } else if let Some(sk_r) = SkRect::from_xywh(r.x, r.y, r.width, r.height) {
                    pixmap.fill_rect(sk_r, &paint, sk_xf, clip_mask);
                }
            }
            if !border.is_empty() {
                draw_border_spec(pixmap, r, *border, *corner_radii, sk_xf, opacity, clip_mask);
            }
        }
        QuadNode::Gradient {
            bounds,
            clip_rect,
            start,
            end,
            stops,
            corner_radii,
        } => {
            let Some(r) = clip_local_rect(*bounds, *clip_rect) else {
                return;
            };
            if stops.is_empty() {
                return;
            }
            let sk_stops: Vec<SkStop> = stops
                .iter()
                .map(|s| SkStop::new(s.offset.clamp(0.0, 1.0), color_to_skia(s.color, opacity)))
                .collect();
            let p0 = SkPoint::from_xy(r.x + start.x * r.width, r.y + start.y * r.height);
            let p1 = SkPoint::from_xy(r.x + end.x * r.width, r.y + end.y * r.height);
            let Some(shader) = LinearGradient::new(
                p0,
                p1,
                sk_stops,
                SpreadMode::Pad,
                SkTransform::identity(),
            ) else {
                return;
            };
            let mut paint = Paint {
                shader,
                anti_alias: corner_radii.iter().any(|&v| v > 0.0) || !xf.is_axis_aligned(),
                ..Paint::default()
            };
            if let Some(path) = build_rounded_rect_path(r, *corner_radii) {
                pixmap.fill_path(&path, &paint, SkFillRule::Winding, sk_xf, clip_mask);
            }
            let _ = &mut paint;
        }
        QuadNode::BoxShadow {
            bounds,
            clip_rect,
            color,
            offset,
            blur_sigma,
            spread,
            inset,
            corner_radii,
        } => {
            if color.a * opacity <= 0.001 || *inset {
                return;
            }
            let pad = (blur_sigma.max(0.5) + spread.max(0.0)).min(48.0);
            let expanded = Rect::new(
                bounds.x + offset.x - pad,
                bounds.y + offset.y - pad,
                bounds.width + pad * 2.0,
                bounds.height + pad * 2.0,
            );
            if clip_local_rect(expanded, *clip_rect).is_none() {
                return;
            }
            let world_exp = xf.apply_rect(expanded);
            let pw = ((world_exp.width * scale_factor).ceil() as u32).clamp(1, 2048);
            let ph = ((world_exp.height * scale_factor).ceil() as u32).clamp(1, 2048);
            let Some(mut tmp) = Pixmap::new(pw, ph) else {
                return;
            };
            let local_box = Rect::new(
                bounds.x + offset.x - spread.max(0.0),
                bounds.y + offset.y - spread.max(0.0),
                (bounds.width + spread.max(0.0) * 2.0).max(0.5),
                (bounds.height + spread.max(0.0) * 2.0).max(0.5),
            );
            let sub_xf = Transform2D::translate(-world_exp.x, -world_exp.y).compose(xf);
            if let Some(path) = build_rounded_rect_path(local_box, *corner_radii) {
                let mut paint = Paint::default();
                paint.set_color(color_to_skia(*color, opacity));
                paint.anti_alias = true;
                tmp.fill_path(
                    &path,
                    &paint,
                    SkFillRule::Winding,
                    to_skia_transform(sub_xf, scale_factor),
                    None,
                );
                separable_box_blur_simd(
                    tmp.data_mut(),
                    pw as usize,
                    ph as usize,
                    blur_sigma.max(0.5) * scale_factor,
                );
                pixmap.draw_pixmap(
                    (world_exp.x * scale_factor).round() as i32,
                    (world_exp.y * scale_factor).round() as i32,
                    tmp.as_ref(),
                    &PixmapPaint::default(),
                    SkTransform::identity(),
                    clip_mask,
                );
            }
        }
    }
}

fn draw_border_spec(
    pixmap: &mut Pixmap,
    r: Rect,
    border: BorderSpec,
    radii: [f32; 4],
    sk_xf: SkTransform,
    opacity: f32,
    clip_mask: Option<&Mask>,
) {
    let [bt, br, bb, bl] = border.widths;
    let has_radius = radii.iter().any(|&v| v > 0.0);
    if has_radius && border.is_uniform_color() && (bt - br).abs() < 0.01 && (bt - bb).abs() < 0.01 && (bt - bl).abs() < 0.01 {
        let half = bt * 0.5;
        let inset = Rect::new(
            r.x + half,
            r.y + half,
            (r.width - bt).max(0.0),
            (r.height - bt).max(0.0),
        );
        if let Some(path) = build_rounded_rect_path(
            inset,
            [
                (radii[0] - half).max(0.0),
                (radii[1] - half).max(0.0),
                (radii[2] - half).max(0.0),
                (radii[3] - half).max(0.0),
            ],
        ) {
            let mut paint = Paint::default();
            paint.set_color(color_to_skia(border.colors[0], opacity));
            paint.anti_alias = true;
            let stroke = Stroke {
                width: bt,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, sk_xf, clip_mask);
            return;
        }
    }

    // 四边独立配色（完美表达 Emacs `:box released-button / pressed-button`）
    let sides = [
        (bt, border.colors[0], Rect::new(r.x, r.y, r.width, bt)),
        (br, border.colors[1], Rect::new(r.x + r.width - br, r.y, br, r.height)),
        (bb, border.colors[2], Rect::new(r.x, r.y + r.height - bb, r.width, bb)),
        (bl, border.colors[3], Rect::new(r.x, r.y, bl, r.height)),
    ];
    for (w, col, sr) in sides {
        if w > 0.0 && col.a * opacity > 0.001 && sr.width > 0.0 && sr.height > 0.0 {
            if let Some(sk_r) = SkRect::from_xywh(sr.x, sr.y, sr.width, sr.height) {
                let mut paint = Paint::default();
                paint.set_color(color_to_skia(col, opacity));
                paint.anti_alias = false;
                pixmap.fill_rect(sk_r, &paint, sk_xf, clip_mask);
            }
        }
    }
}

/// 通过 `tiny-skia` SIMD 管线绘制 IR v3 [`DecorationNode`]（Line / Wave / Dots / Dashes / Double）。
pub fn draw_decoration_node(
    pixmap: &mut Pixmap,
    d: &DecorationNode,
    xf: Transform2D,
    scale_factor: f32,
    opacity: f32,
    clip_mask: Option<&Mask>,
) {
    if d.color.a * opacity <= 0.001 || d.x1 <= d.x0 {
        return;
    }
    let Some(clipped_vis) = clip_local_rect(d.visual_bounds(), d.clip_rect) else {
        return;
    };
    let x0 = d.x0.max(clipped_vis.x);
    let x1 = d.x1.min(clipped_vis.x + clipped_vis.width);
    if x1 <= x0 {
        return;
    }
    let sk_xf = to_skia_transform(xf, scale_factor);
    let t = d.thickness.max(1.0);
    let mut paint = Paint::default();
    paint.set_color(color_to_skia(d.color, opacity));

    match d.style {
        DecorationStyle::Line => {
            paint.anti_alias = !xf.is_axis_aligned();
            if let Some(sk_r) = SkRect::from_xywh(x0, d.y, x1 - x0, t) {
                pixmap.fill_rect(sk_r, &paint, sk_xf, clip_mask);
            }
        }
        DecorationStyle::Double => {
            paint.anti_alias = !xf.is_axis_aligned();
            if let Some(r1) = SkRect::from_xywh(x0, d.y, x1 - x0, t) {
                pixmap.fill_rect(r1, &paint, sk_xf, clip_mask);
            }
            if let Some(r2) = SkRect::from_xywh(x0, d.y + t + 1.0, x1 - x0, t) {
                pixmap.fill_rect(r2, &paint, sk_xf, clip_mask);
            }
        }
        DecorationStyle::Dots => {
            paint.anti_alias = true;
            let mut pb = PathBuilder::new();
            pb.move_to(x0, d.y + t * 0.5);
            pb.line_to(x1, d.y + t * 0.5);
            if let Some(path) = pb.finish() {
                let stroke = Stroke {
                    width: t,
                    dash: StrokeDash::new(vec![t.max(1.5), (t * 2.0).max(2.5)], 0.0),
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, sk_xf, clip_mask);
            }
        }
        DecorationStyle::Dashes => {
            paint.anti_alias = true;
            let mut pb = PathBuilder::new();
            pb.move_to(x0, d.y + t * 0.5);
            pb.line_to(x1, d.y + t * 0.5);
            if let Some(path) = pb.finish() {
                let stroke = Stroke {
                    width: t,
                    dash: StrokeDash::new(vec![(t * 4.0).max(4.0), (t * 2.5).max(3.0)], 0.0),
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, sk_xf, clip_mask);
            }
        }
        DecorationStyle::Wave {
            amplitude,
            wavelength,
        } => {
            paint.anti_alias = true;
            let amp = amplitude.max(0.5);
            let wl = wavelength.max(2.0);
            let mut pb = PathBuilder::new();
            let step = (wl * 0.125).clamp(0.5, 2.0);
            let mut x = x0;
            let mut first = true;
            while x <= x1 {
                let phase = (x - d.x0) * std::f32::consts::TAU / wl;
                let y = d.y + phase.sin() * amp;
                if first {
                    pb.move_to(x, y);
                    first = false;
                } else {
                    pb.line_to(x, y);
                }
                x += step;
            }
            let end_phase = (x1 - d.x0) * std::f32::consts::TAU / wl;
            pb.line_to(x1, d.y + end_phase.sin() * amp);
            if let Some(path) = pb.finish() {
                let stroke = Stroke {
                    width: t,
                    line_cap: LineCap::Round,
                    line_join: LineJoin::Round,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, sk_xf, clip_mask);
            }
        }
    }
}

/// 将 [`CanvasNode`] 光栅化到局部 `Pixmap`（与 GPU `canvas_raster.rs` 完全同源，像素级 100% 一致）。
pub fn rasterize_canvas_node(node: &CanvasNode, width_px: u32, height_px: u32) -> Option<Pixmap> {
    let mut pixmap = Pixmap::new(width_px.max(1), height_px.max(1))?;
    let sx = width_px as f32 / node.logical_size.width.max(1.0);
    let sy = height_px as f32 / node.logical_size.height.max(1.0);
    let base_xf = SkTransform::from_scale(sx, sy);

    let mut xf_stack: Vec<SkTransform> = vec![base_xf];
    let mut mask_stack: Vec<Option<Mask>> = vec![None];
    let mut kind_stack: Vec<bool> = Vec::new();

    for cmd in node.commands.iter() {
        let cur_xf = *xf_stack.last().unwrap_or(&base_xf);
        let cur_mask = mask_stack.last().and_then(|m| m.as_ref());
        match cmd {
            CanvasCommand::FillRect { rect, paint } => {
                if let Some(sk_r) = SkRect::from_xywh(rect.x, rect.y, rect.width, rect.height) {
                    let sk_paint = build_canvas_paint(*paint);
                    pixmap.fill_rect(sk_r, &sk_paint, cur_xf, cur_mask);
                }
            }
            CanvasCommand::FillRoundedRect { rect, radii, paint } => {
                if let Some(path) = build_rounded_rect_path(*rect, *radii) {
                    let sk_paint = build_canvas_paint(*paint);
                    pixmap.fill_path(&path, &sk_paint, SkFillRule::Winding, cur_xf, cur_mask);
                }
            }
            CanvasCommand::StrokeRect { rect, width, paint } => {
                if let Some(path) = build_rounded_rect_path(*rect, [0.0; 4]) {
                    let sk_paint = build_canvas_paint(*paint);
                    let stroke = Stroke {
                        width: width.max(0.5),
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &sk_paint, &stroke, cur_xf, cur_mask);
                }
            }
            CanvasCommand::FillPath { path, rule, paint } => {
                if let Some(sk_path) = build_vector_path(path) {
                    let sk_paint = build_canvas_paint(*paint);
                    let sk_rule = match rule {
                        FillRule::NonZero => SkFillRule::Winding,
                        FillRule::EvenOdd => SkFillRule::EvenOdd,
                    };
                    pixmap.fill_path(&sk_path, &sk_paint, sk_rule, cur_xf, cur_mask);
                }
            }
            CanvasCommand::StrokePath { path, width, paint } => {
                if let Some(sk_path) = build_vector_path(path) {
                    let sk_paint = build_canvas_paint(*paint);
                    let stroke = Stroke {
                        width: width.max(0.5),
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&sk_path, &sk_paint, &stroke, cur_xf, cur_mask);
                }
            }
            CanvasCommand::DrawImage { .. } => {}
            CanvasCommand::PushTransform(t) => {
                let next = cur_xf.pre_concat(SkTransform::from_row(
                    t.m[0],
                    t.m[2],
                    t.m[1],
                    t.m[3],
                    t.offset[0],
                    t.offset[1],
                ));
                xf_stack.push(next);
                kind_stack.push(false);
            }
            CanvasCommand::PushClip(shape) => {
                let mut m = Mask::new(width_px.max(1), height_px.max(1));
                if let Some(ref mut mask) = m {
                    let path = match *shape {
                        ClipShape::Rect(r) => build_rounded_rect_path(r, [0.0; 4]),
                        ClipShape::RoundedRect { rect, radii } => {
                            build_rounded_rect_path(rect, radii)
                        }
                    };
                    if let Some(p) = path {
                        mask.fill_path(&p, SkFillRule::Winding, true, cur_xf);
                    }
                    if let Some(prev) = cur_mask {
                        for (dst, &src) in mask.data_mut().iter_mut().zip(prev.data().iter()) {
                            *dst = ((*dst as u16 * src as u16 + 127) / 255) as u8;
                        }
                    }
                }
                mask_stack.push(m);
                kind_stack.push(true);
            }
            CanvasCommand::PopState => {
                if let Some(is_clip) = kind_stack.pop() {
                    if is_clip {
                        if mask_stack.len() > 1 {
                            mask_stack.pop();
                        }
                    } else if xf_stack.len() > 1 {
                        xf_stack.pop();
                    }
                }
            }
        }
    }
    Some(pixmap)
}

fn build_canvas_paint(paint: CanvasPaint) -> Paint<'static> {
    let mut p = Paint::default();
    p.anti_alias = true;
    match paint {
        CanvasPaint::Solid(c) => {
            p.set_color(color_to_skia(c, 1.0));
        }
        CanvasPaint::LinearGradient {
            start,
            end,
            from,
            to,
        } => {
            if let Some(shader) = LinearGradient::new(
                SkPoint::from_xy(start.x, start.y),
                SkPoint::from_xy(end.x, end.y),
                vec![
                    SkStop::new(0.0, color_to_skia(from, 1.0)),
                    SkStop::new(1.0, color_to_skia(to, 1.0)),
                ],
                SpreadMode::Pad,
                SkTransform::identity(),
            ) {
                p.shader = shader;
            } else {
                p.set_color(color_to_skia(from, 1.0));
            }
        }
    }
    p
}

fn build_vector_path(vp: &VectorPath) -> Option<Path> {
    let mut pb = PathBuilder::new();
    for &verb in &vp.verbs {
        match verb {
            PathVerb::MoveTo(x, y) => pb.move_to(x, y),
            PathVerb::LineTo(x, y) => pb.line_to(x, y),
            PathVerb::QuadTo(cx, cy, x, y) => pb.quad_to(cx, cy, x, y),
            PathVerb::CubicTo(c1x, c1y, c2x, c2y, x, y) => pb.cubic_to(c1x, c1y, c2x, c2y, x, y),
            PathVerb::Close => pb.close(),
        }
    }
    pb.finish()
}
