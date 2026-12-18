//! Scene IR 视觉调试屏 GPU 叠加渲染器（类 `GTK_DEBUG=updates`）。
//!
//! 直接复用 Scene IR 现有的 `ScenePipelines::quad`（`scene_quad_instanced.wgsl` 的 `RoundedBox`
//! 路径），用单次 Instanced Draw Call 同时绘制全部半透明填充 + 抗锯齿细边框与 HUD 底板；
//! 文本行复用 `WgpuRenderer::render_overlay_glyphs`，并在上传前重置 `arenas.glyph` 游标。

use crate::glyph_atlas::{
    AnyAtlasEntry, GlyphKey, SubpixelRequest, WgpuGlyphAtlas, glyph_font_identity,
    types::GlyphMaterialKind,
};
use crate::renderer::WgpuRenderer;
use crate::scene_renderer::{GlyphInstance, QuadInstance, SceneRendererState};
use cosmic_text::SubpixelBin;
use neomacs_display_protocol::scene_ir::QuadKind;
use neomacs_display_protocol::types::{Color, FaceId, Rect};
use std::ops::Range;

/// Scene IR 调试高亮语义分类（决定配色与边框粗细）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SceneDebugKind {
    /// Layout 标记为 `RowDamage::New` 的脏行或整帧重建 —— 红色。
    Damage,
    /// Layout 标记为复用，但 Scene IR `CompiledRowCache` 未命中而重编译 —— 品红色。
    CacheMiss,
    /// Layout 标记为 `RowDamage::ReusedShifted` 且命中缓存的平移行 —— 橙黄色。
    Shifted,
    /// 同场景代数下 0 编译行、仅光标更新 —— 青色。
    CursorOnly,
    /// 窗口外框（`outer_bounds`）线框 —— 浅蓝色。
    WindowBox,
    /// 窗口文本裁切区（`body_clip`）线框 —— 浅绿色。
    BodyClipBox,
    /// 浮动子帧（posframe / corfu 等）边界 —— 紫色。
    ChildFrameBox,
}

impl SceneDebugKind {
    /// 返回 `(填充色, 边框色, 边框逻辑像素宽度)`，颜色已转换为线性色空间。
    pub fn style(self, intensity: f32) -> (Color, Color, f32) {
        let k = intensity.clamp(0.0, 1.0);
        let (fill_srgb, border_srgb, border_w) = match self {
            Self::Damage => (
                Color::new(1.0, 0.12, 0.12, 0.34 * k),
                Color::new(1.0, 0.24, 0.24, 0.92 * k),
                1.0,
            ),
            Self::CacheMiss => (
                Color::new(0.95, 0.14, 0.85, 0.34 * k),
                Color::new(1.0, 0.30, 0.92, 0.92 * k),
                1.0,
            ),
            Self::Shifted => (
                Color::new(1.0, 0.62, 0.08, 0.18 * k),
                Color::new(1.0, 0.72, 0.20, 0.72 * k),
                1.0,
            ),
            Self::CursorOnly => (
                Color::new(0.10, 0.85, 1.0, 0.28 * k),
                Color::new(0.20, 0.94, 1.0, 0.95 * k),
                1.5,
            ),
            Self::WindowBox => (
                Color::TRANSPARENT,
                Color::new(0.30, 0.72, 1.0, 0.78 * k),
                1.0,
            ),
            Self::BodyClipBox => (
                Color::TRANSPARENT,
                Color::new(0.22, 0.95, 0.58, 0.70 * k),
                1.0,
            ),
            Self::ChildFrameBox => (
                Color::new(0.58, 0.38, 1.0, 0.16 * k),
                Color::new(0.72, 0.52, 1.0, 0.90 * k),
                1.5,
            ),
        };
        (
            fill_srgb.srgb_to_linear(),
            border_srgb.srgb_to_linear(),
            border_w,
        )
    }
}

/// 单条待绘制的 Scene IR 调试矩形（逻辑像素坐标）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneDebugRect {
    pub bounds: Rect,
    pub kind: SceneDebugKind,
    /// 衰减强度 `[0.0, 1.0]`。
    pub intensity: f32,
}

/// 将调试矩形列表编码为 `scene_quad_instanced.wgsl` 的 `QuadInstance` 数组（纯函数，便于单测）。
pub fn build_debug_quad_instances(rects: &[SceneDebugRect], out: &mut Vec<QuadInstance>) {
    for r in rects {
        if r.bounds.width <= 0.0 || r.bounds.height <= 0.0 || r.intensity <= 0.0 {
            continue;
        }
        let (fill, border, bw) = r.kind.style(r.intensity);
        let bc = [border.r, border.g, border.b, border.a];
        out.push(QuadInstance {
            bounds: [r.bounds.x, r.bounds.y, r.bounds.width, r.bounds.height],
            fill_color: [fill.r, fill.g, fill.b, fill.a],
            border_color: bc,
            border_widths: [bw; 4],
            corner_radii: [0.0; 4],
            kind_params: [QuadKind::RoundedBox as u8 as f32, 0.0, 0.0, 0.0],
            border_color2: bc,
            meta: [0, 1.0f32.to_bits(), 0, 0],
        });
    }
}

impl WgpuRenderer {
    /// 将 Scene IR 调试高亮框与可选右上角 HUD 直接录制到调用方的 `CommandEncoder`（单 Pass、0 额外 `queue.submit`）。
    #[allow(clippy::too_many_arguments)]
    pub fn encode_scene_debug_overlay(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        rects: &[SceneDebugRect],
        hud_lines: &[String],
        hud_top_offset: f32,
        mut glyph_atlas: Option<&mut WgpuGlyphAtlas>,
        surface_width: u32,
        surface_height: u32,
    ) {
        if rects.is_empty() && hud_lines.is_empty() {
            return;
        }
        if surface_width == 0 || surface_height == 0 {
            return;
        }

        let sf = self.scale_factor.max(0.01);
        let logical_w = surface_width as f32 / sf;
        let logical_h = surface_height as f32 / sf;

        // 确保 SceneRendererState 已初始化以复用 `sr.pipelines`
        if self.scene_renderer.is_none() {
            let uniform_layout = self.draw_parameters_bind_group_layout();
            let image_layout = self.image_bind_group_layout();
            self.scene_renderer = Some(SceneRendererState::new(
                &self.device,
                self.surface_format,
                uniform_layout,
                &self.glyph_bind_group_layout,
                image_layout,
            ));
        }

        let Ok(draw) = self.scene_uniform_bind_group(logical_w.max(1.0), logical_h.max(1.0), 1.0)
        else {
            return;
        };

        let mut quads: Vec<QuadInstance> = Vec::with_capacity(rects.len() + 2);
        build_debug_quad_instances(rects, &mut quads);

        // 若有 HUD 文本，在同一次 Instanced Draw 中先画 HUD 深色半透明圆角底板
        let hud_layout = if !hud_lines.is_empty()
            && let Some(atlas) = glyph_atlas.as_deref()
        {
            let char_width = atlas.default_char_width().max(6.0);
            let line_height = atlas.default_line_height().max(12.0);
            let padding = 6.0_f32;
            let line_spacing = 2.0_f32;
            let max_chars = hud_lines
                .iter()
                .map(|l| l.chars().count())
                .max()
                .unwrap_or(0);
            let badge_w = (max_chars as f32 * char_width + padding * 2.0).min(logical_w - 8.0);
            let num_lines = hud_lines.len() as f32;
            let badge_h =
                num_lines * line_height + (num_lines - 1.0).max(0.0) * line_spacing + padding * 2.0;
            let badge_x = (logical_w - badge_w - 6.0).max(4.0);
            let badge_y = hud_top_offset.max(4.0);

            let bg = Color::new(0.05, 0.06, 0.08, 0.84).srgb_to_linear();
            let border = Color::new(0.42, 0.48, 0.58, 0.90).srgb_to_linear();
            let bc = [border.r, border.g, border.b, border.a];
            quads.push(QuadInstance {
                bounds: [badge_x, badge_y, badge_w, badge_h],
                fill_color: [bg.r, bg.g, bg.b, bg.a],
                border_color: bc,
                border_widths: [1.0; 4],
                corner_radii: [4.0; 4],
                kind_params: [QuadKind::RoundedBox as u8 as f32, 0.0, 0.0, 0.0],
                border_color2: bc,
                meta: [0, 1.0f32.to_bits(), 0, 0],
            });
            Some((badge_x, badge_y, padding, char_width, line_height, line_spacing))
        } else {
            None
        };

        // 收集 HUD 文本为 Instanced GlyphInstance（按 Atlas 页合并批次，零依赖旧 overlay 管线）
        let mut hud_glyphs: Vec<GlyphInstance> = Vec::new();
        let mut hud_batches: Vec<(GlyphMaterialKind, AnyAtlasEntry, Range<u32>)> = Vec::new();
        if let Some((badge_x, badge_y, padding, char_width, line_height, line_spacing)) = hud_layout
            && let Some(atlas) = glyph_atlas.as_deref_mut()
        {
            let font_size_bits = 0.0_f32.to_bits();
            let ascent = (line_height * 0.8).round();
            for (li, line) in hud_lines.iter().enumerate() {
                let text_color = match li {
                    0 => [0.98, 0.88, 0.25, 1.0],
                    1 => [0.35, 0.98, 0.55, 1.0],
                    2 => [0.85, 0.92, 1.00, 1.0],
                    _ => [0.78, 0.82, 0.88, 1.0],
                };
                let baseline_y = badge_y + padding + li as f32 * (line_height + line_spacing) + ascent;
                for (ci, ch) in line.chars().enumerate() {
                    if ch == ' ' {
                        continue;
                    }
                    let key = GlyphKey {
                        charcode: ch as u32,
                        face_id: FaceId::new(0),
                        font_size_bits,
                        font_identity: glyph_font_identity(None),
                        x_bin: SubpixelBin::Zero,
                        y_bin: SubpixelBin::Zero,
                    };
                    if let Some(handle) = atlas.get_or_create_atlas(
                        &self.device,
                        &self.queue,
                        &key,
                        None,
                        SubpixelRequest::Disabled,
                    ) {
                        let entry = handle.entry;
                        let metrics = entry.metrics();
                        let uv = entry.uv();
                        let rect = entry.rect();
                        let gx = badge_x + padding + ci as f32 * char_width + metrics.bearing_x / sf;
                        let gy = baseline_y - metrics.bearing_y / sf;
                        let gw = rect.width() as f32 / sf;
                        let gh = rect.height() as f32 / sf;
                        let idx = hud_glyphs.len() as u32;
                        hud_glyphs.push(GlyphInstance {
                            dst_rect: [gx, gy, gw, gh],
                            atlas_uv: [uv.min()[0], uv.min()[1], uv.max()[0], uv.max()[1]],
                            fg_color: text_color,
                            bg_color: [0.0; 4],
                            blend_params: entry.blend().to_shader_params(),
                            meta: [0, 1.0f32.to_bits(), 0, 0],
                        });
                        let mat = entry.material_kind();
                        if let Some(last) = hud_batches.last_mut()
                            && last.0 == mat
                            && last.1.binding_id_value() == entry.binding_id_value()
                            && last.2.end == idx
                        {
                            last.2.end = idx + 1;
                        } else {
                            hud_batches.push((mat, entry, idx..(idx + 1)));
                        }
                    }
                }
            }
        }

        let quad_count = quads.len() as u32;
        let quad_bytes = quads.len() * std::mem::size_of::<QuadInstance>();
        let glyph_bytes = hud_glyphs.len() * std::mem::size_of::<GlyphInstance>();
        let (has_quads, has_glyphs) = {
            let sr = self.scene_renderer.as_mut().unwrap();
            let hq = !quads.is_empty() && sr.upload_debug_quads(&self.device, &self.queue, &quads);
            let hg = !hud_glyphs.is_empty()
                && sr.upload_debug_glyphs(&self.device, &self.queue, &hud_glyphs);
            (hq, hg)
        };
        if !has_quads && !has_glyphs {
            return;
        }

        let sr = self.scene_renderer.as_ref().unwrap();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Scene Debug Overlay Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        if has_quads
            && let Some(slice) = sr.debug_quad_slice(quad_bytes)
        {
            pass.set_pipeline(sr.quad_pipeline());
            pass.set_bind_group(0, draw.binding(), &[]);
            pass.set_bind_group(1, sr.identity_transform_bind_group(), &[]);
            pass.set_vertex_buffer(0, slice);
            pass.draw(0..6, 0..quad_count);
        }

        if has_glyphs
            && let Some(atlas) = glyph_atlas.as_deref()
            && let Some(slice) = sr.debug_glyph_slice(glyph_bytes)
        {
            pass.set_vertex_buffer(0, slice);
            for (material, entry, range) in &hud_batches {
                let Ok(bg_tex) = atlas.atlas_bind_group(*entry) else {
                    continue;
                };
                let pl = match material {
                    GlyphMaterialKind::ColorRgba => &sr.pipelines.glyph_color,
                    _ => &sr.pipelines.glyph_transparent,
                };
                pass.set_pipeline(pl);
                pass.set_bind_group(0, draw.binding(), &[]);
                pass.set_bind_group(1, bg_tex, &[]);
                pass.set_bind_group(2, sr.identity_transform_bind_group(), &[]);
                pass.draw(0..6, range.clone());
            }
        }
    }

    /// 将 Scene IR 调试高亮框与可选右上角 HUD 叠加绘制到目标视图（`LoadOp::Load`）。
    pub fn render_scene_debug_overlay(
        &mut self,
        view: &wgpu::TextureView,
        rects: &[SceneDebugRect],
        hud_lines: &[String],
        hud_top_offset: f32,
        mut glyph_atlas: Option<&mut WgpuGlyphAtlas>,
        surface_width: u32,
        surface_height: u32,
    ) {
        if rects.is_empty() && hud_lines.is_empty() {
            return;
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Scene Debug Overlay Encoder"),
            });
        self.encode_scene_debug_overlay(
            &mut encoder,
            view,
            rects,
            hud_lines,
            hud_top_offset,
            glyph_atlas,
            surface_width,
            surface_height,
        );
        self.submit_command_buffers([encoder.finish()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_debug_quads_skips_empty_and_zero_intensity() {
        let rects = [
            SceneDebugRect {
                bounds: Rect::new(10.0, 20.0, 100.0, 18.0),
                kind: SceneDebugKind::Damage,
                intensity: 1.0,
            },
            SceneDebugRect {
                bounds: Rect::new(0.0, 0.0, 0.0, 18.0),
                kind: SceneDebugKind::Damage,
                intensity: 1.0,
            },
            SceneDebugRect {
                bounds: Rect::new(10.0, 40.0, 100.0, 18.0),
                kind: SceneDebugKind::CacheMiss,
                intensity: 0.0,
            },
        ];
        let mut out = Vec::new();
        build_debug_quad_instances(&rects, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].bounds, [10.0, 20.0, 100.0, 18.0]);
        assert_eq!(out[0].kind_params[0], QuadKind::RoundedBox as u8 as f32);
        assert!(out[0].fill_color[0] > out[0].fill_color[1]);
        assert!(out[0].border_color[3] > 0.8);
    }

    #[test]
    fn wireframe_boxes_have_zero_fill_alpha() {
        let (fill, border, bw) = SceneDebugKind::WindowBox.style(1.0);
        assert_eq!(fill.a, 0.0);
        assert!(border.a > 0.5);
        assert_eq!(bw, 1.0);
    }
}
