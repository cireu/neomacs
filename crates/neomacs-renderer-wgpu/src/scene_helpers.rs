//! Scene Graph 与 Scene IR 渲染器共用的无状态纯几何与着色辅助函数。
//!
//! 从旧即时模式 `renderer/` 剥离而来，确保新的 15 节点 Compositional Scene Graph
//! GPU/CPU 渲染路径完全不依赖旧即时模式绘制代码。

use crate::vertex::GlyphVertex;
use cosmic_text::SubpixelBin;
use neomacs_display_protocol::types::{Color, Rect};
use neomacs_display_protocol::{
    DeviceScale, ImageLayoutExtent, ImageRasterExtent, ImageSourceRect,
};

/// 将逻辑/物理字形坐标对齐到整数像素网格（与光栅化 key 保持一致）。
#[inline]
pub(crate) fn snap_glyph_origin(phys_x: f32, phys_y: f32) -> (i32, i32, SubpixelBin, SubpixelBin) {
    (
        phys_x.round() as i32,
        phys_y.round() as i32,
        SubpixelBin::Zero,
        SubpixelBin::Zero,
    )
}

/// 覆盖率字形前景色编码：将不透明度单独保留在 alpha 通道中供着色器合成。
#[inline]
pub(crate) fn coverage_foreground_color(fg: Color, opacity: f32) -> [f32; 4] {
    [fg.r, fg.g, fg.b, opacity.clamp(0.0, 1.0)]
}

/// 覆盖率字形背景色编码。
#[inline]
pub(crate) fn coverage_background_color(bg: Color) -> [f32; 4] {
    [bg.r, bg.g, bg.b, bg.a]
}

/// 经裁切矩形裁剪后的媒体目标区域与归一化 UV 区间。
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClippedMediaRect {
    pub(crate) draw_x: f32,
    pub(crate) draw_y: f32,
    pub(crate) draw_width: f32,
    pub(crate) draw_height: f32,
    pub(crate) u_min: f32,
    pub(crate) u_max: f32,
    pub(crate) v_min: f32,
    pub(crate) v_max: f32,
}

/// 将 `(x, y, width, height)` 裁切到可选 `clip` 矩形内，并同步计算裁剪后的 `[0, 1]` UV 范围。
pub(crate) fn clipped_media_rect(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    clip: Option<&Rect>,
) -> Option<ClippedMediaRect> {
    let Some(clip) = clip else {
        if width <= 0.0 || height <= 0.0 {
            return None;
        }
        return Some(ClippedMediaRect {
            draw_x: x,
            draw_y: y,
            draw_width: width,
            draw_height: height,
            u_min: 0.0,
            u_max: 1.0,
            v_min: 0.0,
            v_max: 1.0,
        });
    };
    let left = x.max(clip.x);
    let top = y.max(clip.y);
    let right = (x + width).min(clip.x + clip.width);
    let bottom = (y + height).min(clip.y + clip.height);
    let draw_width = right - left;
    let draw_height = bottom - top;
    if draw_width <= 0.0 || draw_height <= 0.0 || width <= 0.0 || height <= 0.0 {
        return None;
    }
    Some(ClippedMediaRect {
        draw_x: left,
        draw_y: top,
        draw_width,
        draw_height,
        u_min: (left - x) / width,
        u_max: (right - x) / width,
        v_min: (top - y) / height,
        v_max: (bottom - y) / height,
    })
}

/// 当内联图片以 1:1 设备像素分辨率光栅化且无裁剪缩放时，对齐到物理像素避免模糊。
pub(crate) fn inline_image_rect(
    rect: Rect,
    source: ImageSourceRect,
    layout: Option<ImageLayoutExtent>,
    raster: ImageRasterExtent,
    scale: DeviceScale,
) -> Rect {
    let Some(layout) = layout else {
        return rect;
    };
    let scale = scale.get();
    const EXTENT_EPSILON: f32 = 1.0e-3;
    if source != ImageSourceRect::FULL
        || (rect.width - layout.width() as f32).abs() > EXTENT_EPSILON
        || (rect.height - layout.height() as f32).abs() > EXTENT_EPSILON
        || neomacs_display_protocol::ImageRealization::with_device_scale(1.0, scale)
            .raster_extent(layout)
            != raster
    {
        return rect;
    }
    Rect::new(
        (rect.x * scale).round() / scale,
        (rect.y * scale).round() / scale,
        raster.width() as f32 / scale,
        raster.height() as f32 / scale,
    )
}

/// 生成带 UV 与染色（含不透明度）的 6 顶点纹理四边形。
#[allow(clippy::too_many_arguments)]
pub(crate) fn textured_quad_vertices_tinted(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    tex_u_min: f32,
    tex_u_max: f32,
    tex_v_min: f32,
    tex_v_max: f32,
    tint: [f32; 4],
) -> [GlyphVertex; 6] {
    [
        GlyphVertex {
            position: [x, y],
            tex_coords: [tex_u_min, tex_v_min],
            color: tint,
        },
        GlyphVertex {
            position: [x + width, y],
            tex_coords: [tex_u_max, tex_v_min],
            color: tint,
        },
        GlyphVertex {
            position: [x + width, y + height],
            tex_coords: [tex_u_max, tex_v_max],
            color: tint,
        },
        GlyphVertex {
            position: [x, y],
            tex_coords: [tex_u_min, tex_v_min],
            color: tint,
        },
        GlyphVertex {
            position: [x + width, y + height],
            tex_coords: [tex_u_max, tex_v_max],
            color: tint,
        },
        GlyphVertex {
            position: [x, y + height],
            tex_coords: [tex_u_min, tex_v_max],
            color: tint,
        },
    ]
}

/// 生成白色不透明的 6 顶点纹理四边形。
#[allow(clippy::too_many_arguments)]
pub(crate) fn textured_quad_vertices_uv(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    tex_u_min: f32,
    tex_u_max: f32,
    tex_v_min: f32,
    tex_v_max: f32,
) -> [GlyphVertex; 6] {
    textured_quad_vertices_tinted(
        x,
        y,
        width,
        height,
        tex_u_min,
        tex_u_max,
        tex_v_min,
        tex_v_max,
        [1.0, 1.0, 1.0, 1.0],
    )
}
