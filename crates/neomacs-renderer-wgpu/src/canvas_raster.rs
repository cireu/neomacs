//! `CanvasNode` 2D 矢量命令流光栅化与 GPU 纹理缓存（基于 `tiny-skia`）。
//!
//! 设计原则：
//! - Phase 1：按 `(CanvasId, content_hash, scale_bits, width_px, height_px)` 缓存为 VRAM 纹理，
//!   内容未变时 0 CPU 光栅化、0 纹理上传，且与未来纯 CPU `SceneCpuRenderer` 保持像素级 100% 一致；
//! - Phase 2：热点超大画布可无缝升级为 GPU 原生矢量管线而不改动 `CanvasNode` IR；
//! - 帧末自动按 `last_used_frame` 清扫长期未用的旧画布纹理，防止显存泄漏。

use neomacs_display_protocol::scene_graph::{
    CanvasCommand, CanvasId, CanvasNode, CanvasPaint, ClipShape, FillRule, PathVerb, Transform2D,
    VectorPath,
};
use neomacs_display_protocol::types::Color;
use rustc_hash::FxHashMap;
use tiny_skia::{
    Color as SkColor, FillRule as SkFillRule, GradientStop, LineCap, LineJoin, LinearGradient,
    Mask, Paint, Path, PathBuilder, Pixmap, Point as SkPoint, Rect as SkRect, SpreadMode, Stroke,
    Transform as SkTransform,
};

/// 单张矢量画布纹理的最大物理边长（防止异常输入触发巨型分配）。
const MAX_CANVAS_TEX_DIM: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CanvasCacheKey {
    canvas_id: CanvasId,
    content_hash: u64,
    scale_bits: u32,
    width_px: u32,
    height_px: u32,
}

pub(crate) struct CachedCanvasTexture {
    pub(crate) _texture: wgpu::Texture,
    pub(crate) bind_group: wgpu::BindGroup,
    pub(crate) width_px: u32,
    pub(crate) height_px: u32,
    last_used_frame: u64,
}

/// 跨帧 `CanvasNode` GPU 纹理缓存。
#[derive(Default)]
pub struct CanvasTextureCache {
    entries: FxHashMap<CanvasCacheKey, CachedCanvasTexture>,
}

impl CanvasTextureCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 帧末清扫超过 `max_idle_frames` 未被访问的画布纹理。
    pub fn sweep_stale(&mut self, current_frame: u64, max_idle_frames: u64) {
        self.entries
            .retain(|_, v| current_frame.saturating_sub(v.last_used_frame) <= max_idle_frames);
    }

    /// 仅按已就绪缓存键只读获取 `BindGroup`（供 RenderPass 录制阶段无可变借用查询）。
    pub(crate) fn bind_group(&self, key: CanvasCacheKey) -> Option<&wgpu::BindGroup> {
        self.entries.get(&key).map(|e| &e.bind_group)
    }

    /// 确保 `CanvasNode` 已光栅化并驻留 VRAM，返回可于 RenderPass 只读查询的缓存键。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_and_key(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bind_group_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        node: &CanvasNode,
        scale_factor: f32,
        frame_seq: u64,
    ) -> Option<CanvasCacheKey> {
        let sf = scale_factor.max(0.5);
        let width_px = ((node.dst_rect.width * sf).ceil() as u32).clamp(1, MAX_CANVAS_TEX_DIM);
        let height_px = ((node.dst_rect.height * sf).ceil() as u32).clamp(1, MAX_CANVAS_TEX_DIM);
        let key = CanvasCacheKey {
            canvas_id: node.canvas_id,
            content_hash: node.content_hash,
            scale_bits: sf.to_bits(),
            width_px,
            height_px,
        };
        let _ = self.get_or_rasterize(
            device,
            queue,
            bind_group_layout,
            sampler,
            node,
            scale_factor,
            frame_seq,
        )?;
        Some(key)
    }

    /// 获取或光栅化并上传 `CanvasNode` 对应的 GPU 纹理与 `BindGroup`（复用 `image_bind_group_layout`）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_or_rasterize(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bind_group_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        node: &CanvasNode,
        scale_factor: f32,
        frame_seq: u64,
    ) -> Option<&CachedCanvasTexture> {
        let sf = scale_factor.max(0.5);
        let width_px = ((node.dst_rect.width * sf).ceil() as u32).clamp(1, MAX_CANVAS_TEX_DIM);
        let height_px = ((node.dst_rect.height * sf).ceil() as u32).clamp(1, MAX_CANVAS_TEX_DIM);
        let key = CanvasCacheKey {
            canvas_id: node.canvas_id,
            content_hash: node.content_hash,
            scale_bits: sf.to_bits(),
            width_px,
            height_px,
        };

        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_frame = frame_seq;
            return self.entries.get(&key);
        }

        // 先淘汰同 canvas_id 的旧版本（避免动画画布堆积历史 hash 帧）
        self.entries.retain(|k, _| k.canvas_id != node.canvas_id);

        let pixmap = rasterize_canvas_to_pixmap(node, width_px, height_px)?;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Scene CanvasNode Texture"),
            size: wgpu::Extent3d {
                width: width_px,
                height: height_px,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            pixmap.data(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width_px),
                rows_per_image: Some(height_px),
            },
            wgpu::Extent3d {
                width: width_px,
                height: height_px,
                depth_or_array_layers: 1,
            },
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene CanvasNode BindGroup"),
            layout: bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });

        self.entries.insert(
            key,
            CachedCanvasTexture {
                _texture: texture,
                bind_group,
                width_px,
                height_px,
                last_used_frame: frame_seq,
            },
        );
        self.entries.get(&key)
    }
}

#[inline]
fn linear_to_srgb_f32(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn color_to_sk(c: Color) -> SkColor {
    SkColor::from_rgba(
        linear_to_srgb_f32(c.r),
        linear_to_srgb_f32(c.g),
        linear_to_srgb_f32(c.b),
        c.a.clamp(0.0, 1.0),
    )
    .unwrap_or(SkColor::TRANSPARENT)
}

fn make_paint(paint: CanvasPaint) -> Paint<'static> {
    let mut p = Paint {
        anti_alias: true,
        ..Paint::default()
    };
    match paint {
        CanvasPaint::Solid(c) => p.set_color(color_to_sk(c)),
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
                    GradientStop::new(0.0, color_to_sk(from)),
                    GradientStop::new(1.0, color_to_sk(to)),
                ],
                SpreadMode::Pad,
                SkTransform::identity(),
            ) {
                p.shader = shader;
            } else {
                p.set_color(color_to_sk(from));
            }
        }
    }
    p
}

fn build_sk_path(v: &VectorPath) -> Option<Path> {
    let mut pb = PathBuilder::new();
    for &verb in &v.verbs {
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

fn build_rounded_rect_path(x: f32, y: f32, w: f32, h: f32, radii: [f32; 4]) -> Option<Path> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let max_r = (w * 0.5).min(h * 0.5);
    let tl = radii[0].clamp(0.0, max_r);
    let tr = radii[1].clamp(0.0, max_r);
    let br = radii[2].clamp(0.0, max_r);
    let bl = radii[3].clamp(0.0, max_r);
    let k = 0.552_284_8;

    let mut pb = PathBuilder::new();
    pb.move_to(x + tl, y);
    pb.line_to(x + w - tr, y);
    if tr > 0.0 {
        pb.cubic_to(x + w - tr * (1.0 - k), y, x + w, y + tr * (1.0 - k), x + w, y + tr);
    }
    pb.line_to(x + w, y + h - br);
    if br > 0.0 {
        pb.cubic_to(
            x + w,
            y + h - br * (1.0 - k),
            x + w - br * (1.0 - k),
            y + h,
            x + w - br,
            y + h,
        );
    }
    pb.line_to(x + bl, y + h);
    if bl > 0.0 {
        pb.cubic_to(
            x + bl * (1.0 - k),
            y + h,
            x,
            y + h - bl * (1.0 - k),
            x,
            y + h - bl,
        );
    }
    pb.line_to(x, y + tl);
    if tl > 0.0 {
        pb.cubic_to(x, y + tl * (1.0 - k), x + tl * (1.0 - k), y, x + tl, y);
    }
    pb.close();
    pb.finish()
}

#[inline]
fn xform_to_sk(t: Transform2D) -> SkTransform {
    SkTransform::from_row(t.m[0], t.m[2], t.m[1], t.m[3], t.offset[0], t.offset[1])
}

/// 将 [`CanvasNode`] 的 2D 矢量命令流光栅化为 `tiny_skia::Pixmap`（GPU 缓存与未来 CPU 后端完全复用此纯函数）。
pub fn rasterize_canvas_to_pixmap(node: &CanvasNode, width_px: u32, height_px: u32) -> Option<Pixmap> {
    let mut pixmap = Pixmap::new(width_px, height_px)?;
    let sx = width_px as f32 / node.logical_size.width.max(1.0);
    let sy = height_px as f32 / node.logical_size.height.max(1.0);
    let base_xform = SkTransform::from_scale(sx, sy);

    let mut xform_stack: Vec<SkTransform> = vec![base_xform];
    let mut mask_stack: Vec<Option<Mask>> = vec![None];
    // 记录每个 Push 压入的类型，保证 PopState 严格对称恢复
    let mut state_kind_stack: Vec<bool> = Vec::new(); // true = transform, false = clip

    for cmd in node.commands.iter() {
        let cur_xform = *xform_stack.last().unwrap_or(&base_xform);
        let cur_mask = mask_stack.last().and_then(|m| m.as_ref());
        match cmd {
            CanvasCommand::FillRect { rect, paint } => {
                if let Some(r) = SkRect::from_xywh(rect.x, rect.y, rect.width, rect.height) {
                    let p = make_paint(*paint);
                    pixmap.fill_rect(r, &p, cur_xform, cur_mask);
                }
            }
            CanvasCommand::FillRoundedRect { rect, radii, paint } => {
                if let Some(path) =
                    build_rounded_rect_path(rect.x, rect.y, rect.width, rect.height, *radii)
                {
                    let p = make_paint(*paint);
                    pixmap.fill_path(&path, &p, SkFillRule::Winding, cur_xform, cur_mask);
                }
            }
            CanvasCommand::StrokeRect { rect, width, paint } => {
                if let Some(r) = SkRect::from_xywh(rect.x, rect.y, rect.width, rect.height) {
                    let path = PathBuilder::from_rect(r);
                    let p = make_paint(*paint);
                    let stroke = Stroke {
                        width: (*width).max(0.5),
                        line_cap: LineCap::Butt,
                        line_join: LineJoin::Miter,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &p, &stroke, cur_xform, cur_mask);
                }
            }
            CanvasCommand::FillPath { path, rule, paint } => {
                if let Some(sk_path) = build_sk_path(path) {
                    let p = make_paint(*paint);
                    let sk_rule = match rule {
                        FillRule::NonZero => SkFillRule::Winding,
                        FillRule::EvenOdd => SkFillRule::EvenOdd,
                    };
                    pixmap.fill_path(&sk_path, &p, sk_rule, cur_xform, cur_mask);
                }
            }
            CanvasCommand::StrokePath { path, width, paint } => {
                if let Some(sk_path) = build_sk_path(path) {
                    let p = make_paint(*paint);
                    let stroke = Stroke {
                        width: (*width).max(0.5),
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&sk_path, &p, &stroke, cur_xform, cur_mask);
                }
            }
            CanvasCommand::DrawImage { .. } => {
                // 嵌套位图命令预留扩展点（由上层按需合成）
            }
            CanvasCommand::PushTransform(t) => {
                let next = cur_xform.pre_concat(xform_to_sk(*t));
                xform_stack.push(next);
                state_kind_stack.push(true);
            }
            CanvasCommand::PushClip(shape) => {
                let mut mask = Mask::new(width_px, height_px);
                if let Some(ref mut m) = mask {
                    let path = match *shape {
                        ClipShape::Rect(r) => {
                            SkRect::from_xywh(r.x, r.y, r.width, r.height).map(PathBuilder::from_rect)
                        }
                        ClipShape::RoundedRect { rect, radii } => {
                            build_rounded_rect_path(rect.x, rect.y, rect.width, rect.height, radii)
                        }
                    };
                    if let Some(p) = path {
                        m.fill_path(&p, SkFillRule::Winding, true, cur_xform);
                        if let Some(prev) = cur_mask {
                            for (dst, &src) in m.data_mut().iter_mut().zip(prev.data().iter()) {
                                *dst = ((*dst as u16 * src as u16) / 255) as u8;
                            }
                        }
                    }
                }
                mask_stack.push(mask);
                state_kind_stack.push(false);
            }
            CanvasCommand::PopState => {
                if let Some(is_xform) = state_kind_stack.pop() {
                    if is_xform && xform_stack.len() > 1 {
                        xform_stack.pop();
                    } else if !is_xform && mask_stack.len() > 1 {
                        mask_stack.pop();
                    }
                }
            }
        }
    }

    Some(pixmap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use neomacs_display_protocol::types::{Rect, Size};
    use std::sync::Arc;

    #[test]
    fn rasterize_canvas_commands_produces_non_empty_pixels() {
        let mut path = VectorPath::new();
        path.move_to(4.0, 4.0)
            .line_to(60.0, 28.0)
            .line_to(4.0, 52.0)
            .close();
        let node = CanvasNode {
            canvas_id: CanvasId(1),
            content_hash: 0x1234,
            dst_rect: Rect::new(0.0, 0.0, 64.0, 64.0),
            logical_size: Size::new(64.0, 64.0),
            commands: Arc::from([
                CanvasCommand::FillRoundedRect {
                    rect: Rect::new(2.0, 2.0, 60.0, 60.0),
                    radii: [8.0; 4],
                    paint: CanvasPaint::Solid(Color::rgb(0.1, 0.2, 0.4)),
                },
                CanvasCommand::StrokePath {
                    path: Arc::new(path),
                    width: 3.0,
                    paint: CanvasPaint::Solid(Color::rgb(0.2, 0.9, 0.5)),
                },
            ]),
        };
        let pm = rasterize_canvas_to_pixmap(&node, 64, 64).expect("pixmap");
        let non_zero = pm.data().iter().filter(|&&b| b != 0).count();
        assert!(non_zero > 500, "expected rasterized canvas pixels, got {non_zero}");
    }
}
