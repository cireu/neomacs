//! Neomacs Scene IR Instanced GPU 渲染引擎（`renderer-scene-ir` 核心实现）。
//!
//! 核心架构特征：
//! 1. **行级内容寻址缓存 `CompiledRowCache`**：
//!    以 `(RowSceneId, content_hash, atlas_eviction_gen, scale_bits, subpixel)` 为缓存契约，
//!    无论发生多少次跳帧，未变化的行 0 编译开销直接复用，彻底消除 `invalidate_row_reuse()` 雪崩；
//! 2. **1 字 = 1 Instance + 按 Atlas Page 分桶**：
//!    彻底消灭 CPU 展开 6 顶点与中英混排每字切换 `BindGroup` 的 Draw Call 爆炸，
//!    整屏中英混排稳定压缩到每个活跃 Atlas Page 仅 1 个 Instanced Draw Call；
//! 3. **Atlas 按页 shelf 合批上传**：
//!    本帧所有脏行缺失字形在 Pre-Pass/编译阶段开启 `begin_upload_batch()`，
//!    进入 RenderPass 前 `flush_upload_batch()` 一次性合批提交 GPU；
//! 4. **统一 6 层严格 Z-Order + 富内容一等支持**：
//!    `Bg Quads → Borders → Inline Media (Image / Video / WPE WebKit / ShaderSurface)
//!     → Text & Fringe (按 PageId 分桶) → Decorations (含 SDF 波浪线) → Cursors & ScrollBars`。

use crate::canvas_raster::CanvasTextureCache;
use crate::glyph_atlas::{
    AnyAtlasEntry, CachedFaceFontIdentity, GlyphAtlasHandle, GlyphKey, SubpixelRequest,
    WgpuGlyphAtlas, types::GlyphMaterialKind,
};
use crate::renderer::WgpuRenderer;
use crate::renderer::fringe_paint::{fringe_bitmap_rects, fringe_ink_color, fringe_place};
use crate::scene_graph_renderer::LocalOffscreenPool;
use crate::scene_helpers::{
    clipped_media_rect, coverage_background_color, coverage_foreground_color, inline_image_rect,
    snap_glyph_origin, textured_quad_vertices_uv,
};
use crate::vertex::GlyphVertex;
use neomacs_display_protocol::face::Face;
use neomacs_display_protocol::frame_glyphs::{CursorStyle, DisplaySlotId};
use neomacs_display_protocol::glyph_matrix::FringeBitmapTable;
use neomacs_display_protocol::scene_graph::{
    DecorationNode, QuadNode, Transform2D, TransformId,
};
use neomacs_display_protocol::scene_ir::{
    DecorationStyle, ExternalSurfaceKey, ExternalTexturePrimitive, FrameScene, ImagePrimitive,
    QuadKind, QuadPrimitive, ResolvedNativeViewPlacement, RowSceneId, RowSceneNode, SceneTextGlyph,
    resolve_native_view_placements,
};
use neomacs_display_protocol::types::{AnimatedCursor, Color, FaceId, ImageId, Rect};
use neomacs_display_protocol::{DeviceScale, ImageGlyphPresentation, PresentMapping};
use rustc_hash::FxHashMap;
use std::ops::Range;
use std::sync::Arc;

/// 统一 SDF 矩形与文本装饰 GPU 实例（128 字节，16 字节对齐），匹配 `scene_quad_instanced.wgsl`。
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QuadInstance {
    pub bounds: [f32; 4],
    pub fill_color: [f32; 4],
    /// 顶/左边框色（或渐变止色）。
    pub border_color: [f32; 4],
    pub border_widths: [f32; 4],
    pub corner_radii: [f32; 4],
    pub kind_params: [f32; 4],
    /// 右/底边框色（用于 Emacs `:box released-button / pressed-button` 3D 双色边框）。
    pub border_color2: [f32; 4],
    /// `[transform_id, opacity.to_bits(), flags, _reserved]`。
    pub meta: [u32; 4],
}

impl QuadInstance {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 16,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 48,
                shader_location: 3,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 64,
                shader_location: 4,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 80,
                shader_location: 5,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 96,
                shader_location: 6,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 112,
                shader_location: 7,
                format: wgpu::VertexFormat::Uint32x4,
            },
        ],
    };

    #[inline]
    pub fn with_transform_opacity(mut self, transform_id: TransformId, opacity: f32) -> Self {
        self.meta[0] = transform_id.0;
        self.meta[1] = opacity.clamp(0.0, 1.0).to_bits();
        self
    }

    #[inline]
    pub fn from_primitive(q: &QuadPrimitive, offset_x: f32, offset_y: f32) -> Option<Self> {
        let mut x = q.bounds.x + offset_x;
        let mut y = q.bounds.y + offset_y;
        let mut w = q.bounds.width;
        let mut h = q.bounds.height;
        if let Some(clip) = q.clip_rect {
            let x0 = x.max(clip.x);
            let y0 = y.max(clip.y);
            let x1 = (x + w).min(clip.x + clip.width);
            let y1 = (y + h).min(clip.y + clip.height);
            if x1 <= x0 || y1 <= y0 {
                return None;
            }
            x = x0;
            y = y0;
            w = x1 - x0;
            h = y1 - y0;
        }
        if w <= 0.0 || h <= 0.0 {
            return None;
        }
        let bc = [
            q.border_color.r,
            q.border_color.g,
            q.border_color.b,
            q.border_color.a,
        ];
        Some(Self {
            bounds: [x, y, w, h],
            fill_color: [q.fill_color.r, q.fill_color.g, q.fill_color.b, q.fill_color.a],
            border_color: bc,
            border_widths: q.border_widths,
            corner_radii: q.corner_radii,
            kind_params: [
                q.kind as u8 as f32,
                if q.kind == QuadKind::LinearGradient {
                    0.0
                } else {
                    q.wave_params[0]
                },
                if q.kind == QuadKind::LinearGradient {
                    1.0
                } else {
                    q.wave_params[1]
                },
                q.wave_params[2],
            ],
            border_color2: bc,
            meta: [0, 1.0f32.to_bits(), 0, 0],
        })
    }

    /// 从 IR v3 [`QuadNode`] 编译出 1~5 个 GPU 实例（支持四边任意独立配色、多向渐变与外扩阴影）。
    pub fn push_from_quad_node(
        q: &QuadNode,
        transform_id: TransformId,
        opacity: f32,
        out: &mut Vec<Self>,
    ) {
        let clip_rect_fn = |bounds: Rect, clip: Option<Rect>| -> Option<Rect> {
            let mut r = bounds;
            if let Some(c) = clip {
                let x0 = r.x.max(c.x);
                let y0 = r.y.max(c.y);
                let x1 = (r.x + r.width).min(c.x + c.width);
                let y1 = (r.y + r.height).min(c.y + c.height);
                if x1 <= x0 || y1 <= y0 {
                    return None;
                }
                r = Rect::new(x0, y0, x1 - x0, y1 - y0);
            }
            if r.width <= 0.0 || r.height <= 0.0 {
                None
            } else {
                Some(r)
            }
        };

        let meta = [transform_id.0, opacity.clamp(0.0, 1.0).to_bits(), 0, 0];
        match q {
            QuadNode::Rect {
                bounds,
                clip_rect,
                fill,
                border,
                corner_radii,
            } => {
                let Some(r) = clip_rect_fn(*bounds, *clip_rect) else {
                    return;
                };
                let has_radius = corner_radii.iter().any(|&v| v > 0.0);
                if border.is_empty() && !has_radius {
                    out.push(Self {
                        bounds: [r.x, r.y, r.width, r.height],
                        fill_color: [fill.r, fill.g, fill.b, fill.a],
                        border_color: [0.0; 4],
                        border_widths: [0.0; 4],
                        corner_radii: [0.0; 4],
                        kind_params: [0.0, 0.0, 0.0, 0.0],
                        border_color2: [0.0; 4],
                        meta,
                    });
                    return;
                }
                let is_dual_bevel = border.colors[0] == border.colors[3]
                    && border.colors[1] == border.colors[2];
                if is_dual_bevel || has_radius {
                    let c_tl = border.colors[0];
                    let c_br = border.colors[1];
                    out.push(Self {
                        bounds: [r.x, r.y, r.width, r.height],
                        fill_color: [fill.r, fill.g, fill.b, fill.a],
                        border_color: [c_tl.r, c_tl.g, c_tl.b, c_tl.a],
                        border_widths: border.widths,
                        corner_radii: *corner_radii,
                        kind_params: [1.0, 0.0, 0.0, 0.0],
                        border_color2: [c_br.r, c_br.g, c_br.b, c_br.a],
                        meta,
                    });
                } else {
                    if fill.a > 0.0 {
                        out.push(
                            Self::solid(r.x, r.y, r.width, r.height, *fill)
                                .with_transform_opacity(transform_id, opacity),
                        );
                    }
                    let [bt, br, bb, bl] = border.widths;
                    if bt > 0.0 && border.colors[0].a > 0.0 {
                        out.push(
                            Self::solid(r.x, r.y, r.width, bt, border.colors[0])
                                .with_transform_opacity(transform_id, opacity),
                        );
                    }
                    if br > 0.0 && border.colors[1].a > 0.0 {
                        out.push(
                            Self::solid(r.x + r.width - br, r.y, br, r.height, border.colors[1])
                                .with_transform_opacity(transform_id, opacity),
                        );
                    }
                    if bb > 0.0 && border.colors[2].a > 0.0 {
                        out.push(
                            Self::solid(r.x, r.y + r.height - bb, r.width, bb, border.colors[2])
                                .with_transform_opacity(transform_id, opacity),
                        );
                    }
                    if bl > 0.0 && border.colors[3].a > 0.0 {
                        out.push(
                            Self::solid(r.x, r.y, bl, r.height, border.colors[3])
                                .with_transform_opacity(transform_id, opacity),
                        );
                    }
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
                let Some(r) = clip_rect_fn(*bounds, *clip_rect) else {
                    return;
                };
                if stops.is_empty() {
                    return;
                }
                let c0 = stops[0].color;
                let c1 = stops[stops.len() - 1].color;
                let dx = end.x - start.x;
                let dy = end.y - start.y;
                out.push(Self {
                    bounds: [r.x, r.y, r.width, r.height],
                    fill_color: [c0.r, c0.g, c0.b, c0.a],
                    border_color: [c1.r, c1.g, c1.b, c1.a],
                    border_widths: [0.0; 4],
                    corner_radii: *corner_radii,
                    kind_params: [3.0, dx, dy, 0.0],
                    border_color2: [c1.r, c1.g, c1.b, c1.a],
                    meta,
                });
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
                let pad = if *inset {
                    0.0
                } else {
                    blur_sigma.max(0.5) + spread.max(0.0)
                };
                let expanded = Rect::new(
                    bounds.x + offset.x - pad,
                    bounds.y + offset.y - pad,
                    (bounds.width + pad * 2.0).max(0.0),
                    (bounds.height + pad * 2.0).max(0.0),
                );
                let Some(r) = clip_rect_fn(expanded, *clip_rect) else {
                    return;
                };
                out.push(Self {
                    bounds: [r.x, r.y, r.width, r.height],
                    fill_color: [color.r, color.g, color.b, color.a],
                    border_color: [0.0; 4],
                    border_widths: [0.0; 4],
                    corner_radii: *corner_radii,
                    kind_params: [
                        4.0,
                        blur_sigma.max(0.5),
                        if *inset { 1.0 } else { 0.0 },
                        0.0,
                    ],
                    border_color2: [0.0; 4],
                    meta,
                });
            }
        }
    }

    /// 从 IR v3 [`DecorationNode`] 编译为 GPU 实例（覆盖 Line / Wave / Dots / Dashes / Double）。
    pub fn from_decoration_node(
        d: &DecorationNode,
        transform_id: TransformId,
        opacity: f32,
    ) -> Option<Self> {
        let mut r = d.visual_bounds();
        if let Some(c) = d.clip_rect {
            let x0 = r.x.max(c.x);
            let y0 = r.y.max(c.y);
            let x1 = (r.x + r.width).min(c.x + c.width);
            let y1 = (r.y + r.height).min(c.y + c.height);
            if x1 <= x0 || y1 <= y0 {
                return None;
            }
            r = Rect::new(x0, y0, x1 - x0, y1 - y0);
        }
        if r.width <= 0.0 || r.height <= 0.0 {
            return None;
        }
        let t = d.thickness.max(1.0);
        let kind_params = match d.style {
            DecorationStyle::Line => [0.0, 0.0, 0.0, 0.0],
            DecorationStyle::Wave {
                amplitude,
                wavelength,
            } => [2.0, amplitude.max(0.5), wavelength.max(2.0), t],
            DecorationStyle::Dots => [5.0, t.max(1.5), (t * 3.0).max(4.0), 0.0],
            DecorationStyle::Dashes => [6.0, (t * 4.0).max(4.0), (t * 2.5).max(3.0), 0.0],
            DecorationStyle::Double => [7.0, t, 0.0, 0.0],
        };
        Some(Self {
            bounds: [r.x, r.y, r.width, r.height],
            fill_color: [d.color.r, d.color.g, d.color.b, d.color.a],
            border_color: [0.0; 4],
            border_widths: [0.0; 4],
            corner_radii: [0.0; 4],
            kind_params,
            border_color2: [0.0; 4],
            meta: [transform_id.0, opacity.clamp(0.0, 1.0).to_bits(), 0, 0],
        })
    }

    #[inline]
    pub fn solid(x: f32, y: f32, w: f32, h: f32, color: Color) -> Self {
        Self {
            bounds: [x, y, w, h],
            fill_color: [color.r, color.g, color.b, color.a],
            border_color: [0.0; 4],
            border_widths: [0.0; 4],
            corner_radii: [0.0; 4],
            kind_params: [QuadKind::Solid as u8 as f32, 0.0, 0.0, 0.0],
            border_color2: [0.0; 4],
            meta: [0, 1.0f32.to_bits(), 0, 0],
        }
    }
}

/// 统一文字/Sprite GPU 实例（96 字节，16 字节对齐），匹配 `scene_glyph_instanced.wgsl`。
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GlyphInstance {
    pub dst_rect: [f32; 4],
    pub atlas_uv: [f32; 4],
    pub fg_color: [f32; 4],
    pub bg_color: [f32; 4],
    pub blend_params: [f32; 4],
    /// `[transform_id, opacity.to_bits(), _r2, _r3]`。
    pub meta: [u32; 4],
}

impl GlyphInstance {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 16,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 48,
                shader_location: 3,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 64,
                shader_location: 4,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 80,
                shader_location: 5,
                format: wgpu::VertexFormat::Uint32x4,
            },
        ],
    };

    #[inline]
    pub fn with_transform_opacity(mut self, transform_id: TransformId, opacity: f32) -> Self {
        self.meta[0] = transform_id.0;
        self.meta[1] = opacity.clamp(0.0, 1.0).to_bits();
        self
    }
}

/// Atlas 绑定分桶键：由 `(材质种类, 页编号, 采样模式)` 唯一确定一次 BindGroup 绑定。
pub type AtlasBindingKey = (GlyphMaterialKind, u32, crate::glyph_atlas::GlyphSampling);

/// 按 `(material, page, sampling)` 归桶的单行字形实例切片。
#[derive(Clone, Debug)]
pub struct RowGlyphBucket {
    pub sample_entry: AnyAtlasEntry,
    pub material: GlyphMaterialKind,
    pub binding_id: AtlasBindingKey,
    pub instances: Vec<GlyphInstance>,
    /// 与 `instances` 一一对应的逻辑槽位 ID，用于 `FilledBox` 光标精确反色重绘。
    pub slot_ids: Vec<DisplaySlotId>,
}

/// 单行持久化编译结果（内容寻址缓存于 `CompiledRowCache`）。
#[derive(Clone, Debug, Default)]
pub struct CompiledRowChunk {
    pub bg_quads: Vec<QuadInstance>,
    pub border_quads: Vec<QuadInstance>,
    pub deco_quads: Vec<QuadInstance>,
    pub glyph_buckets: Vec<RowGlyphBucket>,
    pub images: Vec<ImagePrimitive>,
    pub external_textures: Vec<ExternalTexturePrimitive>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompiledRowKey {
    pub(crate) content_hash: u64,
    pub(crate) atlas_eviction_gen: u64,
    pub(crate) font_bindings_id: crate::glyph_atlas::FrameFontBindingsIdentity,
    pub(crate) scale_bits: u32,
    pub(crate) subpixel: bool,
}

pub(crate) struct CachedCompiledRow {
    pub(crate) key: CompiledRowKey,
    pub(crate) row_font_bindings_hash: u64,
    pub(crate) chunk: CompiledRowChunk,
    pub(crate) last_used_frame: u64,
}

/// Scene Graph v3 `CacheNode` 内容寻址查找键（与屏幕槽位 `slot` 解耦，平移行可零重编译命中）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CompiledNodeCacheKey {
    pub(crate) resource_scope: u32,
    pub(crate) scope_id: u64,
    pub(crate) role: u8,
    pub(crate) content_hash: u64,
    pub(crate) subpixel: bool,
}

/// Scene Graph v3 `CacheNode` 零克隆缓存条目（内部持有 `Arc<CompiledRowChunk>`）。
pub(crate) struct CachedCompiledNodeChunk {
    pub(crate) key: CompiledRowKey,
    /// 本行所有字形实际引用的 `(face, font, char_font, shaped_cluster)` 局部绑定指纹。
    ///
    /// 当帧级 `FrameFontBindingsIdentity` 仅因其他行/Chrome 增量加入新字符而变化时，
    /// 通过该按行局部指纹二次核验可避免无关行缓存被全局误击穿。
    pub(crate) row_font_bindings_hash: u64,
    pub(crate) chunk: Arc<CompiledRowChunk>,
    pub(crate) last_used_frame: u64,
}

/// 将单批 `SceneTextGlyph` 实际引用的字体/Face/CharFont/ShapedCluster 绑定喂入哈希器。
pub(crate) fn hash_glyph_slice_font_bindings(
    text_glyphs: &[SceneTextGlyph],
    resources: &neomacs_display_protocol::scene_ir::FrameSceneResources,
    face_hash_cache: &mut FxHashMap<FaceId, u64>,
    font_hash_cache: &mut FxHashMap<neomacs_display_protocol::font::ResolvedFontId, u64>,
    hasher: &mut rustc_hash::FxHasher,
) {
    use std::hash::{Hash, Hasher};

    let mut font_hash = |fid: neomacs_display_protocol::font::ResolvedFontId| -> u64 {
        *font_hash_cache.entry(fid).or_insert_with(|| {
            resources
                .fonts
                .get(&fid)
                .map(crate::glyph_atlas::resolved_font_identity)
                .unwrap_or(0)
        })
    };

    for tg in text_glyphs {
        tg.face_id.hash(hasher);
        let f_hash = *face_hash_cache.entry(tg.face_id).or_insert_with(|| {
            let mut fh = rustc_hash::FxHasher::default();
            if let Some(face) = resources.faces.get(&tg.face_id) {
                1u8.hash(&mut fh);
                crate::glyph_atlas::glyph_font_identity(Some(face)).hash(&mut fh);
                if let Some(def_fid) = face.default_resolved_font_id {
                    def_fid.hash(&mut fh);
                    font_hash(def_fid).hash(&mut fh);
                }
            } else {
                0u8.hash(&mut fh);
            }
            fh.finish()
        });
        f_hash.hash(hasher);

        if let Some(ref composed) = tg.composed {
            1u8.hash(hasher);
            composed.hash(hasher);
            if let Some(stream) = resources
                .shaped_clusters
                .get(&tg.face_id)
                .and_then(|by_text| by_text.get(composed.as_ref()))
            {
                1u8.hash(hasher);
                crate::glyph_atlas::resolved_glyph_stream_identity(stream).hash(hasher);
                for rg in stream {
                    font_hash(rg.resolved_font_id).hash(hasher);
                }
            } else {
                0u8.hash(hasher);
            }
        } else {
            0u8.hash(hasher);
            tg.ch.hash(hasher);
            if let Some(rcg) = resources
                .char_fonts
                .get(&tg.face_id)
                .and_then(|by_char| by_char.get(&tg.ch))
            {
                1u8.hash(hasher);
                rcg.resolved_font_id.hash(hasher);
                rcg.glyph_id.hash(hasher);
                rcg.advance_px.to_bits().hash(hasher);
                font_hash(rcg.resolved_font_id).hash(hasher);
            } else {
                0u8.hash(hasher);
            }
        }
    }
}

/// 跨帧行级编译缓存（内容寻址，完全免疫跳帧雪崩；按帧号 LRU 清扫防长会话泄漏）。
#[derive(Default)]
pub struct CompiledRowCache {
    pub(crate) entries: FxHashMap<RowSceneId, CachedCompiledRow>,
}

impl CompiledRowCache {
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

    /// 淘汰超过 `max_idle_frames` 帧未被访问的行缓存条目。
    pub fn sweep_stale(&mut self, current_frame: u64, max_idle_frames: u64) {
        self.entries
            .retain(|_, v| current_frame.saturating_sub(v.last_used_frame) <= max_idle_frames);
    }
}

/// 单帧 Scene IR 编译与提交统计（用于慢帧打点、调试屏 HUD 与 Benchmark 量化对比）。
#[derive(Clone, Copy, Debug, Default)]
pub struct SceneRenderStats {
    pub total_rows: u32,
    pub cached_rows: u32,
    pub compiled_rows: u32,
    pub quad_instances: u32,
    pub glyph_instances: u32,
    pub draw_calls: u32,
    pub bind_group_changes: u32,
    pub native_views_synced: u32,
    /// 本帧是否命中静态拓扑复用快路径（仅上传 `transforms` 表，静态缓冲零重建/零重传）。
    pub transform_only_frame: bool,
    /// 累计命中的纯变换热更新帧数。
    pub transform_only_frames_total: u64,
    /// 本帧上传的 GPU `Transform2D` StorageBuffer 字节数。
    pub uploaded_transform_bytes: u32,
    /// Stage 1 脏行编译 + Atlas 光栅化与合批上传耗时（微秒，仅耗时打点开启时填充）。
    pub compile_us: u64,
    /// Stage 2+3 全帧实例打包 + GPU 缓冲上传耗时（微秒，仅耗时打点开启时填充）。
    pub pack_upload_us: u64,
    /// Stage 4 RenderPass 录制 + `queue.submit` 耗时（微秒，仅耗时打点开启时填充）。
    pub encode_submit_us: u64,
}

/// 可复用 GPU Instance Buffer（按 2 的幂扩容，避免每帧重新 `create_buffer`）。
pub(crate) struct GrowableInstanceBuffer {
    buffer: Option<wgpu::Buffer>,
    capacity_bytes: usize,
    label: &'static str,
}

impl GrowableInstanceBuffer {
    pub(crate) fn new(label: &'static str) -> Self {
        Self {
            buffer: None,
            capacity_bytes: 0,
            label,
        }
    }

    pub(crate) fn upload<T: bytemuck::Pod>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[T],
    ) -> bool {
        if data.is_empty() {
            return false;
        }
        let bytes = bytemuck::cast_slice(data);
        let needed = bytes.len();
        if needed > self.capacity_bytes || self.buffer.is_none() {
            let cap = needed.next_power_of_two().max(4096);
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: cap as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.capacity_bytes = cap;
        }
        if let Some(buf) = self.buffer.as_ref() {
            queue.write_buffer(buf, 0, bytes);
            true
        } else {
            false
        }
    }

    pub(crate) fn slice(&self, count_bytes: usize) -> Option<wgpu::BufferSlice<'_>> {
        self.buffer
            .as_ref()
            .map(|b| b.slice(0..count_bytes as u64))
    }
}

/// 局部可分离高斯模糊 Uniform 载荷（80 字节，匹配 `scene_backdrop_blur.wgsl`）。
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BlurParamsUniform {
    pub(crate) dst_rect: [f32; 4],
    pub(crate) uv_rect: [f32; 4],
    pub(crate) step_and_target: [f32; 4],
    pub(crate) size_and_radii0: [f32; 4],
    pub(crate) radii1_and_tex: [f32; 4],
}

/// 可复用 GPU `Transform2D` StorageBuffer（按 2 的幂扩容，并持有默认恒等 BindGroup）。
pub(crate) struct GrowableTransformStorageBuffer {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    capacity_count: usize,
    identity_bind_group: wgpu::BindGroup,
    _identity_buffer: wgpu::Buffer,
}

impl GrowableTransformStorageBuffer {
    pub(crate) fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let init_cap = 64usize;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Scene Transform2D StorageBuffer"),
            size: (init_cap * std::mem::size_of::<Transform2D>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group =
            Self::make_bind_group(device, layout, &buffer, "Scene Transform2D BindGroup");

        let identity_bytes = bytemuck::bytes_of(&Transform2D::IDENTITY);
        let identity_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Scene Identity Transform2D StorageBuffer"),
            size: identity_bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        if let Ok(mut view) = identity_buffer.slice(..).get_mapped_range_mut() {
            view.copy_from_slice(identity_bytes);
        }
        identity_buffer.unmap();
        let identity_bind_group = Self::make_bind_group(
            device,
            layout,
            &identity_buffer,
            "Scene Identity Transform2D BindGroup",
        );

        Self {
            buffer,
            bind_group,
            capacity_count: init_cap,
            identity_bind_group,
            _identity_buffer: identity_buffer,
        }
    }

    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
        label: &'static str,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        })
    }

    /// 上传全帧 `Transform2D` 表并返回上传字节数（表空时自动补 1 个恒等矩阵）。
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        transforms: &[Transform2D],
    ) -> u32 {
        let fallback = [Transform2D::IDENTITY];
        let slice = if transforms.is_empty() {
            &fallback[..]
        } else {
            transforms
        };
        if slice.len() > self.capacity_count {
            let new_cap = slice.len().next_power_of_two().max(64);
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Scene Transform2D StorageBuffer"),
                size: (new_cap * std::mem::size_of::<Transform2D>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.bind_group =
                Self::make_bind_group(device, layout, &self.buffer, "Scene Transform2D BindGroup");
            self.capacity_count = new_cap;
        }
        let bytes = bytemuck::cast_slice(slice);
        queue.write_buffer(&self.buffer, 0, bytes);
        bytes.len() as u32
    }

    #[inline]
    pub(crate) fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    #[inline]
    pub(crate) fn identity_bind_group(&self) -> &wgpu::BindGroup {
        &self.identity_bind_group
    }
}

pub(crate) struct ScenePipelines {
    pub(crate) transform_layout: wgpu::BindGroupLayout,
    pub(crate) blur_uniform_layout: wgpu::BindGroupLayout,
    pub(crate) quad: wgpu::RenderPipeline,
    pub(crate) glyph_subpixel: wgpu::RenderPipeline,
    pub(crate) glyph_grayscale: wgpu::RenderPipeline,
    pub(crate) glyph_transparent: wgpu::RenderPipeline,
    pub(crate) glyph_color: wgpu::RenderPipeline,
    pub(crate) backdrop_blur: wgpu::RenderPipeline,
}

impl ScenePipelines {
    fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        uniform_layout: &wgpu::BindGroupLayout,
        glyph_layout: &wgpu::BindGroupLayout,
        image_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let transform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Scene Transform2D Storage Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let blur_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Scene Backdrop Blur Uniform Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let quad_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Scene Quad Instanced Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/scene_quad_instanced.wgsl").into(),
            ),
        });
        let quad_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Scene Quad Instanced Pipeline Layout"),
            bind_group_layouts: &[Some(uniform_layout), Some(&transform_layout)],
            immediate_size: 0,
        });
        let quad = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Scene Quad Instanced Pipeline"),
            layout: Some(&quad_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &quad_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(QuadInstance::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &quad_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let glyph_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Scene Glyph Instanced Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/scene_glyph_instanced.wgsl").into(),
            ),
        });
        let glyph_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Scene Glyph Instanced Pipeline Layout"),
            bind_group_layouts: &[
                Some(uniform_layout),
                Some(glyph_layout),
                Some(&transform_layout),
            ],
            immediate_size: 0,
        });

        let make_glyph_pl = |label: &'static str, fs_entry: &'static str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&glyph_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &glyph_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(GlyphInstance::LAYOUT)],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &glyph_shader,
                    entry_point: Some(fs_entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Scene Backdrop Blur Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/scene_backdrop_blur.wgsl").into(),
            ),
        });
        let blur_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Scene Backdrop Blur Pipeline Layout"),
            bind_group_layouts: &[Some(&blur_uniform_layout), Some(image_layout)],
            immediate_size: 0,
        });
        let backdrop_blur = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Scene Backdrop Blur Pipeline"),
            layout: Some(&blur_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blur_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blur_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            transform_layout,
            blur_uniform_layout,
            quad,
            glyph_subpixel: make_glyph_pl("Scene Glyph Subpixel Instanced", "fs_subpixel"),
            glyph_grayscale: make_glyph_pl("Scene Glyph Grayscale Instanced", "fs_grayscale"),
            glyph_transparent: make_glyph_pl("Scene Glyph Transparent Instanced", "fs_transparent"),
            glyph_color: make_glyph_pl("Scene Glyph Color Instanced", "fs_color"),
            backdrop_blur,
        }
    }
}

/// 窗口提交计划（一次大上传后，按严格 6 层 Z-Order 切片发射极少量 Draw Call）。
struct WindowDrawPlan {
    scissor: Option<[u32; 4]>,
    bg_range: Range<u32>,
    border_range: Range<u32>,
    deco_range: Range<u32>,
    images: Vec<ImagePrimitive>,
    /// 全帧单次上传 `arenas.image` 后的本窗图片绘制项 `(ImageId, 顶点范围)`。
    image_draws: Vec<(ImageId, Range<u32>)>,
    external_textures: Vec<ExternalTexturePrimitive>,
    /// 全帧单次上传 `arenas.image` 后的外部 ShaderSurface 绘制项 `(surface_id, 顶点范围)`。
    surface_draws: Vec<(u32, Range<u32>)>,
    /// 按 `(MaterialKind, binding_id)` 聚合后的本窗文字 Draw 批次。
    glyph_batches: Vec<(GlyphMaterialKind, AnyAtlasEntry, Range<u32>)>,
}

/// 静态拓扑复用签名（全项一致时本帧仅上传 `Transform2D` StorageBuffer，零重建实例缓冲）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StaticFramePlanKey {
    pub(crate) static_signature: u64,
    pub(crate) static_gen: u64,
    pub(crate) root_font_bindings_id: crate::glyph_atlas::FrameFontBindingsIdentity,
    pub(crate) target_w: u32,
    pub(crate) target_h: u32,
    pub(crate) scale_bits: u32,
    pub(crate) eviction_gen: u64,
    pub(crate) subpixel: bool,
    pub(crate) has_backdrop: bool,
    pub(crate) has_offscreen: bool,
    pub(crate) has_textured_media: bool,
}

/// 缓存的主 Pass 静态绘制列表（仅用于零重传纯变换热更新路径）。
pub(crate) struct CachedStaticFramePlan {
    pub(crate) key: StaticFramePlanKey,
    pub(crate) quad_count: usize,
    pub(crate) glyph_count: usize,
    pub(crate) total_rows: u32,
    pub(crate) ops: Vec<crate::scene_graph_renderer::StaticReplayOp>,
}

/// `WgpuRenderer` 上惰性挂载的 Scene IR / Scene Graph 渲染状态总成。
pub struct SceneRendererState {
    pub(crate) pipelines: ScenePipelines,
    pub row_cache: CompiledRowCache,
    pub(crate) node_cache: FxHashMap<CompiledNodeCacheKey, CachedCompiledNodeChunk>,
    pub(crate) canvas_cache: CanvasTextureCache,
    pub(crate) offscreen_pool: LocalOffscreenPool,
    pub(crate) transform_buf: GrowableTransformStorageBuffer,
    pub(crate) cached_static_plan: Option<CachedStaticFramePlan>,
    pub(crate) transform_only_frames_total: u64,
    pub(crate) frame_seq: u64,
    pub(crate) quad_buf: GrowableInstanceBuffer,
    pub(crate) glyph_buf: GrowableInstanceBuffer,
    /// 调试屏专用的惰性 GPU 实例缓冲（未开启调试屏时不分配显存）。
    debug_quad_buf: GrowableInstanceBuffer,
    debug_glyph_buf: GrowableInstanceBuffer,
    /// 跨帧复用的 CPU 暂存容器（每帧 `.clear()`，稳态 0 堆分配）
    pub(crate) quad_scratch: Vec<QuadInstance>,
    pub(crate) glyph_scratch: Vec<GlyphInstance>,
    pub(crate) glyph_slot_scratch: Vec<DisplaySlotId>,
    pub(crate) bucket_scratch:
        FxHashMap<AtlasBindingKey, (AnyAtlasEntry, Vec<GlyphInstance>, Vec<DisplaySlotId>)>,
    pub last_stats: SceneRenderStats,
    /// 最近一帧实际未命中 `CompiledRowCache` 而重新编译的行 ID（仅调试屏开启时填充）。
    pub last_compiled_rows: Vec<RowSceneId>,
    pub last_native_placements: Vec<ResolvedNativeViewPlacement>,
}

impl SceneRendererState {
    pub(crate) fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        uniform_layout: &wgpu::BindGroupLayout,
        glyph_layout: &wgpu::BindGroupLayout,
        image_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let pipelines = ScenePipelines::new(
            device,
            surface_format,
            uniform_layout,
            glyph_layout,
            image_layout,
        );
        let transform_buf =
            GrowableTransformStorageBuffer::new(device, &pipelines.transform_layout);
        Self {
            pipelines,
            row_cache: CompiledRowCache::new(),
            node_cache: FxHashMap::default(),
            canvas_cache: CanvasTextureCache::new(),
            offscreen_pool: LocalOffscreenPool::new(),
            transform_buf,
            cached_static_plan: None,
            transform_only_frames_total: 0,
            frame_seq: 0,
            quad_buf: GrowableInstanceBuffer::new("Scene Quad Instance Buffer"),
            glyph_buf: GrowableInstanceBuffer::new("Scene Glyph Instance Buffer"),
            debug_quad_buf: GrowableInstanceBuffer::new("Scene Debug Quad Instance Buffer"),
            debug_glyph_buf: GrowableInstanceBuffer::new("Scene Debug Glyph Instance Buffer"),
            quad_scratch: Vec::with_capacity(1024),
            glyph_scratch: Vec::with_capacity(4096),
            glyph_slot_scratch: Vec::with_capacity(4096),
            bucket_scratch: FxHashMap::default(),
            last_stats: SceneRenderStats::default(),
            last_compiled_rows: Vec::new(),
            last_native_placements: Vec::new(),
        }
    }

    pub(crate) fn identity_transform_bind_group(&self) -> &wgpu::BindGroup {
        self.transform_buf.identity_bind_group()
    }

    pub(crate) fn quad_pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipelines.quad
    }

    pub(crate) fn upload_debug_quads(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        quads: &[QuadInstance],
    ) -> bool {
        self.debug_quad_buf.upload(device, queue, quads)
    }

    pub(crate) fn debug_quad_slice(&self, count_bytes: usize) -> Option<wgpu::BufferSlice<'_>> {
        self.debug_quad_buf.slice(count_bytes)
    }

    pub(crate) fn upload_debug_glyphs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        glyphs: &[GlyphInstance],
    ) -> bool {
        self.debug_glyph_buf.upload(device, queue, glyphs)
    }

    pub(crate) fn debug_glyph_slice(&self, count_bytes: usize) -> Option<wgpu::BufferSlice<'_>> {
        self.debug_glyph_buf.slice(count_bytes)
    }
}

/// 将单批 `SceneTextGlyph` 编译并按 `(MaterialKind, AtlasPageId, Sampling)` 归桶写入 `out_buckets`。
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_glyph_slice_into_buckets(
    text_glyphs: &[SceneTextGlyph],
    faces: &neomacs_display_protocol::face::FrameFaceMap,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &mut WgpuGlyphAtlas,
    scale_factor: f32,
    enable_subpixel: bool,
    face_id_cache: &mut FxHashMap<FaceId, CachedFaceFontIdentity>,
    out_buckets: &mut Vec<RowGlyphBucket>,
) {
    let subpixel_req = if enable_subpixel {
        SubpixelRequest::Enabled
    } else {
        SubpixelRequest::Disabled
    };
    let sf = scale_factor;

    enum Handles {
        Empty,
        Single(GlyphAtlasHandle),
        Many(Vec<GlyphAtlasHandle>),
    }
    impl Handles {
        fn as_slice(&self) -> &[GlyphAtlasHandle] {
            match self {
                Self::Empty => &[],
                Self::Single(h) => std::slice::from_ref(h),
                Self::Many(v) => v.as_slice(),
            }
        }
    }

    for tg in text_glyphs {
        let face: Option<&Face> = faces.get(&tg.face_id);
        let cached_face_id = *face_id_cache
            .entry(tg.face_id)
            .or_insert_with(|| atlas.cached_face_font_identity(face));
        let font_identity = atlas.glyph_font_identity_for_char_cached(face, cached_face_id, tg.ch);
        let (x_int, y_int, x_bin, y_bin) = snap_glyph_origin(tg.x * sf, tg.baseline * sf);

        let handles = if let Some(ref text) = tg.composed {
            match atlas.get_or_create_composed_atlas(
                device,
                queue,
                text,
                tg.face_id,
                tg.font_size.to_bits(),
                face,
                x_bin,
                y_bin,
                subpixel_req,
            ) {
                Some(v) if !v.is_empty() => Handles::Many(v),
                _ => Handles::Empty,
            }
        } else {
            let key = GlyphKey {
                charcode: tg.ch as u32,
                face_id: tg.face_id,
                font_size_bits: tg.font_size.to_bits(),
                font_identity,
                x_bin,
                y_bin,
            };
            match atlas.get_or_create_atlas_with_identity(device, queue, &key, face, subpixel_req) {
                Some(h) => Handles::Single(h),
                None => Handles::Empty,
            }
        };

        for handle in handles.as_slice() {
            let entry = handle.entry;
            let metrics = entry.metrics();
            let uv = entry.uv();
            let rect = entry.rect();
            let base_x = (x_int as f32 + metrics.bearing_x) / sf;
            let base_y = (y_int as f32 - metrics.bearing_y) / sf;
            let base_w = rect.width() as f32 / sf;
            let base_h = rect.height() as f32 / sf;

            let Some(clipped) =
                clipped_media_rect(base_x, base_y, base_w, base_h, tg.clip_rect.as_ref())
            else {
                continue;
            };
            let u0 = uv.min()[0];
            let u1 = uv.max()[0];
            let v0 = uv.min()[1];
            let v1 = uv.max()[1];
            let tex_u0 = u0 + (u1 - u0) * clipped.u_min;
            let tex_u1 = u0 + (u1 - u0) * clipped.u_max;
            let tex_v0 = v0 + (v1 - v0) * clipped.v_min;
            let tex_v1 = v0 + (v1 - v0) * clipped.v_max;

            let material = entry.material_kind();
            let (fg_arr, bg_arr, blend_params) = if material == GlyphMaterialKind::ColorRgba {
                ([1.0, 1.0, 1.0, 1.0], [0.0; 4], [0.0; 4])
            } else {
                (
                    coverage_foreground_color(tg.fg, tg.fg.a),
                    coverage_background_color(tg.bg),
                    entry.blend().to_shader_params(),
                )
            };

            let inst = GlyphInstance {
                dst_rect: [
                    clipped.draw_x,
                    clipped.draw_y,
                    clipped.draw_width,
                    clipped.draw_height,
                ],
                atlas_uv: [tex_u0, tex_v0, tex_u1, tex_v1],
                fg_color: fg_arr,
                bg_color: bg_arr,
                blend_params,
                meta: [0, 1.0f32.to_bits(), 0, 0],
            };

            let binding_id = entry.binding_id_value();
            if let Some(bucket) = out_buckets
                .iter_mut()
                .find(|b| b.material == material && b.binding_id == binding_id)
            {
                bucket.instances.push(inst);
                bucket.slot_ids.push(tg.slot_id);
                if tg.overstrike {
                    let mut ov = inst;
                    ov.dst_rect[0] += 1.0 / sf;
                    bucket.instances.push(ov);
                    bucket.slot_ids.push(tg.slot_id);
                }
            } else {
                let mut instances = Vec::with_capacity(8);
                let mut slot_ids = Vec::with_capacity(8);
                instances.push(inst);
                slot_ids.push(tg.slot_id);
                if tg.overstrike {
                    let mut ov = inst;
                    ov.dst_rect[0] += 1.0 / sf;
                    instances.push(ov);
                    slot_ids.push(tg.slot_id);
                }
                out_buckets.push(RowGlyphBucket {
                    sample_entry: entry,
                    material,
                    binding_id,
                    instances,
                    slot_ids,
                });
            }
        }
    }
}

/// 将单行 `RowSceneNode` 编译成 `CompiledRowChunk`（含按 Atlas Page 分桶的 `GlyphInstance`）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_row_node(
    row: &RowSceneNode,
    faces: &neomacs_display_protocol::face::FrameFaceMap,
    fringe_bitmaps: &FringeBitmapTable,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &mut WgpuGlyphAtlas,
    scale_factor: f32,
    enable_subpixel: bool,
    face_id_cache: &mut FxHashMap<FaceId, CachedFaceFontIdentity>,
) -> CompiledRowChunk {
    let mut chunk = CompiledRowChunk {
        bg_quads: Vec::with_capacity(row.primitives.bg_quads.len()),
        border_quads: Vec::with_capacity(row.primitives.border_quads.len()),
        deco_quads: Vec::with_capacity(row.primitives.decoration_quads.len()),
        glyph_buckets: Vec::new(),
        images: row.primitives.images.clone(),
        external_textures: row.primitives.external_textures.clone(),
    };

    for q in &row.primitives.bg_quads {
        if let Some(inst) = QuadInstance::from_primitive(q, 0.0, 0.0) {
            chunk.bg_quads.push(inst);
        }
    }
    for q in &row.primitives.border_quads {
        if let Some(inst) = QuadInstance::from_primitive(q, 0.0, 0.0) {
            chunk.border_quads.push(inst);
        }
    }
    for q in &row.primitives.decoration_quads {
        if let Some(inst) = QuadInstance::from_primitive(q, 0.0, 0.0) {
            chunk.deco_quads.push(inst);
        }
    }

    // 编译左右边栏 Fringe 位图（续行/截断箭头、git-gutter、overlay arrow 等）为 Instanced Quad
    for fr in &row.primitives.fringes {
        let Some(bitmap) = fringe_bitmaps.get(&fr.bitmap_index) else {
            continue;
        };
        let place = fringe_place(
            fr.bounds.x,
            fr.bounds.y,
            fr.bounds.width,
            fr.bounds.height,
            fr.clip_rect,
            (0.0, 0.0),
            bitmap,
            fr.side,
            fr.kind,
        );
        for rect in fringe_bitmap_rects(place) {
            if let Some(color) = fringe_ink_color(rect.ink, fr.fg, fr.bg) {
                chunk.bg_quads.push(QuadInstance::solid(
                    rect.x,
                    rect.y,
                    rect.width,
                    rect.height,
                    color,
                ));
            }
        }
    }

    compile_glyph_slice_into_buckets(
        &row.primitives.text_glyphs,
        faces,
        device,
        queue,
        atlas,
        scale_factor,
        enable_subpixel,
        face_id_cache,
        &mut chunk.glyph_buckets,
    );

    chunk
}

pub(crate) fn rect_to_scissor(rect: Rect, scale: f32, target_w: u32, target_h: u32) -> Option<[u32; 4]> {
    let x0 = (rect.x * scale).floor().max(0.0) as u32;
    let y0 = (rect.y * scale).floor().max(0.0) as u32;
    let x1 = ((rect.x + rect.width) * scale).ceil().max(0.0) as u32;
    let y1 = ((rect.y + rect.height) * scale).ceil().max(0.0) as u32;
    let cx0 = x0.min(target_w);
    let cy0 = y0.min(target_h);
    let cx1 = x1.min(target_w);
    let cy1 = y1.min(target_h);
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    Some([cx0, cy0, cx1 - cx0, cy1 - cy0])
}

/// 全局运行时开关：检测是否启用 Scene IR 渲染路径。
/// 当启用 Cargo feature `renderer-scene-ir` 时默认为 true，允许用 `NEOMACS_SCENE_IR=0` 随时回切 A/B 对比；
/// 未启用该 feature 时，可通过 `NEOMACS_SCENE_IR=1` 动态体验开启。
#[inline]
pub fn scene_ir_runtime_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("NEOMACS_SCENE_IR").ok().as_deref() {
        Some("1" | "true" | "on" | "yes") => true,
        Some("0" | "false" | "off" | "no") => false,
        _ => cfg!(feature = "renderer-scene-ir"),
    })
}

impl WgpuRenderer {
    /// Scene IR 主渲染入口：零 `FrameGlyphBuffer` 摊平、行级内容寻址缓存、按 Atlas Page 分桶 Instanced Draw。
    pub fn render_frame_scene(
        &mut self,
        surface_view: &wgpu::TextureView,
        scene: &FrameScene,
        glyph_atlas: &mut WgpuGlyphAtlas,
        present_mapping: PresentMapping,
        cursor_visible: bool,
        animated_cursor: Option<AnimatedCursor>,
    ) -> SceneRenderStats {
        let surface_size = present_mapping.surface();
        let target_w = surface_size.device_width().get().max(1);
        let target_h = surface_size.device_height().get().max(1);
        let sf = self.scale_factor;
        let enable_subpixel = glyph_atlas.subpixel_enabled() && scene.background_alpha == 1.0;

        // 惰性创建 SceneRendererState（共享现有 Uniform 与 Glyph BindGroupLayout）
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

        // 推进本帧 Atlas 代数并重置单帧统计计数器（避免跨帧累加失真）
        glyph_atlas.advance_generation();

        // 安装当前帧字体绑定（与 FrameDisplayState 保持完全一致的桌面渲染选项）
        let font_bindings = neomacs_display_protocol::font::FrameFontBindings {
            catalog_generation: scene.font_catalog_generation,
            desktop_font_render_options: scene.desktop_font_render_options,
            faces: &scene.resources.faces,
            fonts: &scene.resources.fonts,
            char_fonts: &scene.resources.char_fonts,
            shaped_clusters: &scene.resources.shaped_clusters,
        };
        glyph_atlas.set_current_frame_fonts(font_bindings);

        // Stage 1: 编译脏行（开启 Atlas 按页合批上传窗口）
        let timing_on = neomacs_display_protocol::slow_frame_trace::is_enabled();
        let record_compiled = neomacs_display_protocol::render_debug::overlay_enabled();
        let compile_t0 = timing_on.then(std::time::Instant::now);
        let mut stats = SceneRenderStats::default();
        let eviction_gen = glyph_atlas.eviction_generation();
        let font_bindings_id = glyph_atlas.frame_font_bindings_identity();
        let scale_bits = sf.to_bits();
        let mut face_id_cache: FxHashMap<FaceId, CachedFaceFontIdentity> = FxHashMap::default();
        let mut face_binding_hashes: FxHashMap<FaceId, u64> = FxHashMap::default();
        let mut font_binding_hashes: FxHashMap<neomacs_display_protocol::font::ResolvedFontId, u64> =
            FxHashMap::default();

        glyph_atlas.begin_upload_batch();
        let current_frame = {
            let sr = self.scene_renderer.as_mut().unwrap();
            sr.frame_seq = sr.frame_seq.wrapping_add(1);
            sr.frame_seq
        };
        {
            let sr = self.scene_renderer.as_mut().unwrap();
            sr.last_compiled_rows.clear();
            let mut ensure_row_compiled = |row: &RowSceneNode| {
                use std::hash::Hasher;
                stats.total_rows += 1;
                let expected = CompiledRowKey {
                    content_hash: row.content_hash,
                    atlas_eviction_gen: eviction_gen,
                    font_bindings_id,
                    scale_bits,
                    subpixel: enable_subpixel,
                };
                let mut computed_row_fb: Option<u64> = None;
                if let Some(cached) = sr.row_cache.entries.get_mut(&row.id)
                    && cached.key.content_hash == expected.content_hash
                    && cached.key.atlas_eviction_gen == expected.atlas_eviction_gen
                    && cached.key.scale_bits == expected.scale_bits
                    && cached.key.subpixel == expected.subpixel
                {
                    if cached.key.font_bindings_id == font_bindings_id {
                        cached.last_used_frame = current_frame;
                        stats.cached_rows += 1;
                        return;
                    }
                    let mut h = rustc_hash::FxHasher::default();
                    hash_glyph_slice_font_bindings(
                        &row.primitives.text_glyphs,
                        &scene.resources,
                        &mut face_binding_hashes,
                        &mut font_binding_hashes,
                        &mut h,
                    );
                    let cur_row_fb = h.finish();
                    if cur_row_fb == cached.row_font_bindings_hash {
                        cached.key.font_bindings_id = font_bindings_id;
                        cached.last_used_frame = current_frame;
                        stats.cached_rows += 1;
                        return;
                    }
                    computed_row_fb = Some(cur_row_fb);
                }
                stats.compiled_rows += 1;
                if record_compiled {
                    sr.last_compiled_rows.push(row.id);
                }
                let row_font_bindings_hash = computed_row_fb.unwrap_or_else(|| {
                    let mut h = rustc_hash::FxHasher::default();
                    hash_glyph_slice_font_bindings(
                        &row.primitives.text_glyphs,
                        &scene.resources,
                        &mut face_binding_hashes,
                        &mut font_binding_hashes,
                        &mut h,
                    );
                    h.finish()
                });
                let chunk = compile_row_node(
                    row,
                    &scene.resources.faces,
                    &scene.resources.fringe_bitmaps,
                    &self.device,
                    &self.queue,
                    glyph_atlas,
                    sf,
                    enable_subpixel,
                    &mut face_id_cache,
                );
                // 若编译期间触发了 Atlas 页淘汰导致 eviction_gen 前进，更新记录的代数。
                let final_gen = glyph_atlas.eviction_generation();
                sr.row_cache.entries.insert(
                    row.id,
                    CachedCompiledRow {
                        key: CompiledRowKey {
                            atlas_eviction_gen: final_gen,
                            ..expected
                        },
                        row_font_bindings_hash,
                        chunk,
                        last_used_frame: current_frame,
                    },
                );
            };

            for row in &scene.frame_chrome {
                ensure_row_compiled(row);
            }
            for win in &scene.windows {
                for row in &win.body_rows {
                    ensure_row_compiled(row);
                }
                for row in &win.chrome_rows {
                    ensure_row_compiled(row);
                }
            }
        }
        // 将本帧所有新增字形按页连续 shelf 合批提交 GPU（每页极少 write_texture！）
        glyph_atlas.flush_upload_batch(&self.queue);
        if let Some(t0) = compile_t0 {
            stats.compile_us = t0.elapsed().as_micros() as u64;
        }

        // Stage 2: 线性打包全帧 Instance，并按 (Window, Layer, Material, AtlasPageId) 归桶
        let pack_t0 = timing_on.then(std::time::Instant::now);
        let sr = self.scene_renderer.as_mut().unwrap();
        sr.quad_scratch.clear();
        sr.glyph_scratch.clear();
        sr.glyph_slot_scratch.clear();
        sr.last_native_placements = resolve_native_view_placements(scene, &[]);
        stats.native_views_synced = sr.last_native_placements.len() as u32;

        // 帧背景 Quads
        let frame_bg_start = sr.quad_scratch.len() as u32;
        for q in &scene.background_quads {
            if let Some(inst) = QuadInstance::from_primitive(q, 0.0, 0.0) {
                sr.quad_scratch.push(inst);
            }
        }
        let frame_bg_range = frame_bg_start..sr.quad_scratch.len() as u32;

        let mut window_plans: Vec<WindowDrawPlan> = Vec::with_capacity(scene.windows.len() + 1);

        // 公共打包函数：把一组行按 6 层归桶进 quad_scratch / glyph_scratch
        let pack_rows_into_plan = |rows: &[std::sync::Arc<RowSceneNode>],
                                   scissor: Option<[u32; 4]>,
                                   scroll_y: f32,
                                   sr: &mut SceneRendererState|
         -> WindowDrawPlan {
            let bg_start = sr.quad_scratch.len() as u32;
            for row in rows {
                if let Some(c) = sr.row_cache.entries.get(&row.id) {
                    if scroll_y == 0.0 {
                        sr.quad_scratch.extend_from_slice(&c.chunk.bg_quads);
                    } else {
                        for mut q in c.chunk.bg_quads.iter().copied() {
                            q.bounds[1] += scroll_y;
                            sr.quad_scratch.push(q);
                        }
                    }
                }
            }
            let bg_range = bg_start..sr.quad_scratch.len() as u32;

            let border_start = sr.quad_scratch.len() as u32;
            for row in rows {
                if let Some(c) = sr.row_cache.entries.get(&row.id) {
                    if scroll_y == 0.0 {
                        sr.quad_scratch.extend_from_slice(&c.chunk.border_quads);
                    } else {
                        for mut q in c.chunk.border_quads.iter().copied() {
                            q.bounds[1] += scroll_y;
                            sr.quad_scratch.push(q);
                        }
                    }
                }
            }
            let border_range = border_start..sr.quad_scratch.len() as u32;

            let deco_start = sr.quad_scratch.len() as u32;
            for row in rows {
                if let Some(c) = sr.row_cache.entries.get(&row.id) {
                    if scroll_y == 0.0 {
                        sr.quad_scratch.extend_from_slice(&c.chunk.deco_quads);
                    } else {
                        for mut q in c.chunk.deco_quads.iter().copied() {
                            q.bounds[1] += scroll_y;
                            sr.quad_scratch.push(q);
                        }
                    }
                }
            }
            let deco_range = deco_start..sr.quad_scratch.len() as u32;

            let mut images = Vec::new();
            let mut external_textures = Vec::new();
            sr.bucket_scratch.clear();
            for row in rows {
                if let Some(c) = sr.row_cache.entries.get(&row.id) {
                    if scroll_y == 0.0 {
                        images.extend_from_slice(&c.chunk.images);
                    } else {
                        for mut img in c.chunk.images.iter().copied() {
                            img.dst_rect.y += scroll_y;
                            images.push(img);
                        }
                    }
                    external_textures.extend_from_slice(&c.chunk.external_textures);
                    for bucket in &c.chunk.glyph_buckets {
                        let (_, dst, dst_slots) = sr
                            .bucket_scratch
                            .entry(bucket.binding_id)
                            .or_insert_with(|| (bucket.sample_entry, Vec::new(), Vec::new()));
                        if scroll_y == 0.0 {
                            dst.extend_from_slice(&bucket.instances);
                        } else {
                            for mut gi in bucket.instances.iter().copied() {
                                gi.dst_rect[1] += scroll_y;
                                dst.push(gi);
                            }
                        }
                        dst_slots.extend_from_slice(&bucket.slot_ids);
                    }
                }
            }

            // 按 (MaterialKind, page_id, sampling) 确定性顺序把各桶连续排入 glyph_scratch
            let mut keys: Vec<AtlasBindingKey> =
                sr.bucket_scratch.keys().copied().collect();
            keys.sort_unstable();
            let mut glyph_batches = Vec::with_capacity(keys.len());
            for key in keys {
                if let Some((entry, insts, slots)) = sr.bucket_scratch.remove(&key)
                    && !insts.is_empty()
                {
                    let start = sr.glyph_scratch.len() as u32;
                    sr.glyph_scratch.extend_from_slice(&insts);
                    sr.glyph_slot_scratch.extend_from_slice(&slots);
                    let end = sr.glyph_scratch.len() as u32;
                    glyph_batches.push((key.0, entry, start..end));
                }
            }

            WindowDrawPlan {
                scissor,
                bg_range,
                border_range,
                deco_range,
                images,
                image_draws: Vec::new(),
                external_textures,
                surface_draws: Vec::new(),
                glyph_batches,
            }
        };

        if !scene.frame_chrome.is_empty() {
            window_plans.push(pack_rows_into_plan(&scene.frame_chrome, None, 0.0, sr));
        }
        for win in &scene.windows {
            if !win.body_rows.is_empty() {
                let sc = rect_to_scissor(win.body_clip, sf, target_w, target_h);
                window_plans.push(pack_rows_into_plan(
                    &win.body_rows,
                    sc,
                    win.scroll_offset_px.y,
                    sr,
                ));
            }
            if !win.chrome_rows.is_empty() {
                let sc = rect_to_scissor(win.outer_bounds, sf, target_w, target_h);
                window_plans.push(pack_rows_into_plan(&win.chrome_rows, sc, 0.0, sr));
            }
        }

        // 帧级分割线、滚动条与光标 Quads
        let overlay_quad_start = sr.quad_scratch.len() as u32;
        // 统一在 RenderPass 前收集全帧内联图片（PNG/JPEG/SVG）顶点并单次上传，避免多窗反复 begin_frame 覆盖缓冲
        let device_scale = DeviceScale::new(sf).unwrap_or(DeviceScale::ONE);
        let mut all_image_verts: Vec<GlyphVertex> = Vec::new();
        for plan in &mut window_plans {
            for img in &plan.images {
                if matches!(img.presentation, ImageGlyphPresentation::FailedPlaceholder) {
                    let r = img.dst_rect;
                    let col = Color::WHITE;
                    for edge in [
                        Rect::new(r.x, r.y, r.width, r.height.min(1.0)),
                        Rect::new(r.x, r.y + r.height - 1.0, r.width, 1.0),
                        Rect::new(r.x, r.y + 1.0, r.width.min(1.0), (r.height - 2.0).max(0.0)),
                        Rect::new(
                            r.x + r.width - 1.0,
                            r.y + 1.0,
                            1.0,
                            (r.height - 2.0).max(0.0),
                        ),
                    ] {
                        if let Some(inst) = QuadInstance::from_primitive(
                            &QuadPrimitive::solid(edge, img.clip_rect, col),
                            0.0,
                            0.0,
                        ) {
                            sr.quad_scratch.push(inst);
                        }
                    }
                    continue;
                }
                let Some(cached) = self.caches.image.get(img.image_id) else {
                    continue;
                };
                let draw = inline_image_rect(
                    img.dst_rect,
                    img.source_rect,
                    cached.metadata.as_ref().map(|m| m.layout),
                    cached.raster,
                    device_scale,
                );
                let Some(clipped) = clipped_media_rect(
                    draw.x,
                    draw.y,
                    draw.width,
                    draw.height,
                    img.clip_rect.as_ref(),
                ) else {
                    continue;
                };
                if clipped.draw_width <= 0.0 || clipped.draw_height <= 0.0 {
                    continue;
                }
                let (tex_u_min, tex_v_min) = img.source_rect.map_uv(clipped.u_min, clipped.v_min);
                let (tex_u_max, tex_v_max) = img.source_rect.map_uv(clipped.u_max, clipped.v_max);
                let Some((tex_v_max, draw_h)) =
                    cached.filled.clip_span(tex_v_min, tex_v_max, clipped.draw_height)
                else {
                    continue;
                };
                self.media_budget
                    .touch(crate::media_budget::MediaType::Image, img.image_id.get());
                let vert_start = all_image_verts.len() as u32;
                let verts = textured_quad_vertices_uv(
                    clipped.draw_x,
                    clipped.draw_y,
                    clipped.draw_width,
                    draw_h,
                    tex_u_min,
                    tex_u_max,
                    tex_v_min,
                    tex_v_max,
                );
                all_image_verts.extend_from_slice(&verts);
                let vert_end = all_image_verts.len() as u32;
                plan.image_draws.push((img.image_id, vert_start..vert_end));
            }
            for ext in &plan.external_textures {
                if let ExternalSurfaceKey::ShaderSurface(surface_id) = ext.surface
                    && self.caches.surface.get(surface_id.get()).is_some()
                    && let Some(clipped) = clipped_media_rect(
                        ext.dst_rect.x,
                        ext.dst_rect.y,
                        ext.dst_rect.width,
                        ext.dst_rect.height,
                        ext.clip_rect.as_ref(),
                    )
                {
                    let sid = surface_id.get();
                    self.caches.surface.mark_drawn(sid);
                    let vert_start = all_image_verts.len() as u32;
                    let verts = textured_quad_vertices_uv(
                        clipped.draw_x,
                        clipped.draw_y,
                        clipped.draw_width,
                        clipped.draw_height,
                        clipped.u_min,
                        clipped.u_max,
                        clipped.v_min,
                        clipped.v_max,
                    );
                    all_image_verts.extend_from_slice(&verts);
                    let vert_end = all_image_verts.len() as u32;
                    plan.surface_draws.push((sid, vert_start..vert_end));
                }
            }
        }
        self.arenas.image.begin_frame();
        let image_upload = if all_image_verts.is_empty() {
            None
        } else {
            self.arenas
                .image
                .upload(&self.device, &self.queue, &all_image_verts)
        };

        for b in &scene.frame_borders {
            if let Some(inst) = QuadInstance::from_primitive(b, 0.0, 0.0) {
                sr.quad_scratch.push(inst);
            }
        }
        for sb in &scene.scroll_bars {
            sr.quad_scratch.push(QuadInstance::solid(
                sb.bounds.x,
                sb.bounds.y,
                sb.bounds.width,
                sb.bounds.height,
                sb.track_color,
            ));
            if sb.horizontal {
                sr.quad_scratch.push(QuadInstance::solid(
                    sb.bounds.x + sb.thumb_start,
                    sb.bounds.y + 1.0,
                    sb.thumb_size,
                    (sb.bounds.height - 2.0).max(1.0),
                    sb.thumb_color,
                ));
            } else {
                sr.quad_scratch.push(QuadInstance::solid(
                    sb.bounds.x + 1.0,
                    sb.bounds.y + sb.thumb_start,
                    (sb.bounds.width - 2.0).max(1.0),
                    sb.thumb_size,
                    sb.thumb_color,
                ));
            }
        }
        if cursor_visible {
            for c in &scene.cursors {
                let (cx, cy, cw, ch) = if c.active
                    && let Some(anim) = animated_cursor.as_ref()
                    && anim.window_id == c.window_id
                {
                    (anim.x, anim.y, anim.width.max(1.0), anim.height.max(1.0))
                } else {
                    (c.x, c.y, c.width, c.height)
                };
                match c.style {
                    CursorStyle::FilledBox => {
                        sr.quad_scratch
                            .push(QuadInstance::solid(cx, cy, cw, ch, c.color));
                    }
                    CursorStyle::Bar(bw) => {
                        let w = CursorStyle::bar_paint_width(bw, cw);
                        sr.quad_scratch
                            .push(QuadInstance::solid(cx, cy, w, ch, c.color));
                    }
                    CursorStyle::Hbar(hh) => {
                        let w = CursorStyle::hbar_paint_width(cw);
                        sr.quad_scratch.push(QuadInstance::solid(
                            cx,
                            cy + ch - hh,
                            w,
                            hh,
                            c.color,
                        ));
                    }
                    CursorStyle::Hollow => {
                        sr.quad_scratch
                            .push(QuadInstance::solid(cx, cy, cw, 1.0, c.color));
                        sr.quad_scratch.push(QuadInstance::solid(
                            cx,
                            cy + ch - 1.0,
                            cw,
                            1.0,
                            c.color,
                        ));
                        sr.quad_scratch
                            .push(QuadInstance::solid(cx, cy, 1.0, ch, c.color));
                        sr.quad_scratch.push(QuadInstance::solid(
                            cx + cw - 1.0,
                            cy,
                            1.0,
                            ch,
                            c.color,
                        ));
                    }
                }
            }
        }
        let overlay_quad_range = overlay_quad_start..sr.quad_scratch.len() as u32;

        // 按 slot_id 精确匹配 FilledBox 光标覆盖的字形进行反色重绘（匹配 GNU Emacs inverse video，绝不误伤左邻汉字）
        let mut cursor_inverse_batches: Vec<(GlyphMaterialKind, AnyAtlasEntry, Range<u32>)> =
            Vec::new();
        if cursor_visible {
            let filled_cursors: Vec<&neomacs_display_protocol::frame_glyphs::WindowCursor> = scene
                .cursors
                .iter()
                .filter(|c| matches!(c.style, CursorStyle::FilledBox))
                .collect();
            if !filled_cursors.is_empty() {
                for plan in &window_plans {
                    for &(material, entry, ref range) in &plan.glyph_batches {
                        let inv_start = sr.glyph_scratch.len() as u32;
                        for idx in range.start as usize..range.end as usize {
                            let slot = sr.glyph_slot_scratch[idx];
                            if let Some(c) = filled_cursors.iter().find(|c| c.slot_id == slot) {
                                let mut inv = sr.glyph_scratch[idx];
                                if material != GlyphMaterialKind::ColorRgba {
                                    let inv_fg = c.cursor_fg;
                                    inv.fg_color = coverage_foreground_color(inv_fg, 1.0);
                                    inv.bg_color = coverage_background_color(c.color);
                                }
                                sr.glyph_scratch.push(inv);
                                sr.glyph_slot_scratch.push(slot);
                            }
                        }
                        let inv_end = sr.glyph_scratch.len() as u32;
                        if inv_end > inv_start {
                            cursor_inverse_batches.push((material, entry, inv_start..inv_end));
                        }
                    }
                }
            }
        }

        stats.quad_instances = sr.quad_scratch.len() as u32;
        stats.glyph_instances = sr.glyph_scratch.len() as u32;

        // Stage 3: 一次性上传全帧 QuadInstance 与 GlyphInstance
        let has_quads = sr.quad_buf.upload(&self.device, &self.queue, &sr.quad_scratch);
        let has_glyphs = sr
            .glyph_buf
            .upload(&self.device, &self.queue, &sr.glyph_scratch);
        let quad_bytes = sr.quad_scratch.len() * std::mem::size_of::<QuadInstance>();
        let glyph_bytes = sr.glyph_scratch.len() * std::mem::size_of::<GlyphInstance>();

        // 准备 Uniform BindGroup（复用现有 DrawParameterCache）
        let Ok(draw_params) = self.scene_uniform_bind_group(
            scene.size_px.width.max(1.0),
            scene.size_px.height.max(1.0),
            1.0,
        ) else {
            return stats;
        };
        let uniform_binding = draw_params.binding();
        if let Some(t0) = pack_t0 {
            stats.pack_upload_us = t0.elapsed().as_micros() as u64;
        }

        // Stage 4: wgpu RenderPass 按 6 层严格 Z-Order 提交
        let encode_t0 = timing_on.then(std::time::Instant::now);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Scene IR Render Encoder"),
            });
        let bg = scene.background;
        {
            let sr = self.scene_renderer.as_ref().unwrap();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Scene IR Main Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: surface_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg.r as f64,
                            g: bg.g as f64,
                            b: bg.b as f64,
                            a: scene.background_alpha as f64,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 1. 帧级全局背景
            if has_quads && !frame_bg_range.is_empty() {
                pass.set_pipeline(&sr.pipelines.quad);
                pass.set_bind_group(0, uniform_binding, &[]);
                pass.set_bind_group(1, sr.identity_transform_bind_group(), &[]);
                if let Some(slice) = sr.quad_buf.slice(quad_bytes) {
                    pass.set_vertex_buffer(0, slice);
                    pass.draw(0..6, frame_bg_range);
                    stats.draw_calls += 1;
                }
            }

            // 2. 逐 Window 严格 6 层 Z-Order
            for plan in &window_plans {
                if let Some([sx, sy, sw, sh]) = plan.scissor {
                    pass.set_scissor_rect(sx, sy, sw, sh);
                } else {
                    pass.set_scissor_rect(0, 0, target_w, target_h);
                }

                // Layer 0 & 1: 背景与边框
                if has_quads && (!plan.bg_range.is_empty() || !plan.border_range.is_empty()) {
                    pass.set_pipeline(&sr.pipelines.quad);
                    pass.set_bind_group(0, uniform_binding, &[]);
                    pass.set_bind_group(1, sr.identity_transform_bind_group(), &[]);
                    if let Some(slice) = sr.quad_buf.slice(quad_bytes) {
                        pass.set_vertex_buffer(0, slice);
                        if !plan.bg_range.is_empty() {
                            pass.draw(0..6, plan.bg_range.clone());
                            stats.draw_calls += 1;
                        }
                        if !plan.border_range.is_empty() {
                            pass.draw(0..6, plan.border_range.clone());
                            stats.draw_calls += 1;
                        }
                    }
                }

                // Layer 2: 行内图片 / SVG（单次全帧顶点上传 + ImageCache VRAM 纹理直绑，零覆盖）
                if !plan.image_draws.is_empty()
                    && let Some(ref img_up) = image_upload
                {
                    pass.set_pipeline(&self.pipelines.image);
                    pass.set_bind_group(0, uniform_binding, &[]);
                    pass.set_vertex_buffer(0, self.arenas.image.slice(img_up));
                    for (image_id, vert_range) in &plan.image_draws {
                        if let Some(cached) = self.caches.image.get(*image_id) {
                            pass.set_bind_group(1, &cached.bind_group, &[]);
                            pass.draw(vert_range.clone(), 0..1);
                            stats.draw_calls += 1;
                            stats.bind_group_changes += 1;
                        }
                    }
                }
                if !plan.surface_draws.is_empty()
                    && let Some(ref img_up) = image_upload
                {
                    pass.set_pipeline(&self.pipelines.image);
                    pass.set_bind_group(0, uniform_binding, &[]);
                    pass.set_vertex_buffer(0, self.arenas.image.slice(img_up));
                    for (surface_id, vert_range) in &plan.surface_draws {
                        if let Some(cached) = self.caches.surface.get(*surface_id) {
                            pass.set_bind_group(1, &cached.composite_bind_group, &[]);
                            pass.draw(vert_range.clone(), 0..1);
                            stats.draw_calls += 1;
                            stats.bind_group_changes += 1;
                        }
                    }
                }

                // Layer 3: 文字字形（按 (MaterialKind, AtlasPageId) 分桶：整屏 2~3 个 Draw Call！）
                if has_glyphs && !plan.glyph_batches.is_empty() {
                    if let Some(slice) = sr.glyph_buf.slice(glyph_bytes) {
                        pass.set_vertex_buffer(0, slice);
                        for (material, entry, range) in &plan.glyph_batches {
                            let Ok(bg_tex) = glyph_atlas.atlas_bind_group(*entry) else {
                                continue;
                            };
                            let pl = match material {
                                GlyphMaterialKind::SubpixelMask => &sr.pipelines.glyph_subpixel,
                                GlyphMaterialKind::AlphaMask => {
                                    if scene.background_alpha == 1.0 {
                                        &sr.pipelines.glyph_grayscale
                                    } else {
                                        &sr.pipelines.glyph_transparent
                                    }
                                }
                                GlyphMaterialKind::ColorRgba => &sr.pipelines.glyph_color,
                            };
                            pass.set_pipeline(pl);
                            pass.set_bind_group(0, uniform_binding, &[]);
                            pass.set_bind_group(1, bg_tex, &[]);
                            pass.set_bind_group(2, sr.identity_transform_bind_group(), &[]);
                            pass.draw(0..6, range.clone());
                            stats.draw_calls += 1;
                            stats.bind_group_changes += 1;
                        }
                    }
                }

                // Layer 4: 装饰线（含 SDF 波浪下划线）
                if has_quads && !plan.deco_range.is_empty() {
                    pass.set_pipeline(&sr.pipelines.quad);
                    pass.set_bind_group(0, uniform_binding, &[]);
                    pass.set_bind_group(1, sr.identity_transform_bind_group(), &[]);
                    if let Some(slice) = sr.quad_buf.slice(quad_bytes) {
                        pass.set_vertex_buffer(0, slice);
                        pass.draw(0..6, plan.deco_range.clone());
                        stats.draw_calls += 1;
                    }
                }
            }

            // 3. 帧级分割线、滚动条与光标
            pass.set_scissor_rect(0, 0, target_w, target_h);
            if has_quads && !overlay_quad_range.is_empty() {
                pass.set_pipeline(&sr.pipelines.quad);
                pass.set_bind_group(0, uniform_binding, &[]);
                pass.set_bind_group(1, sr.identity_transform_bind_group(), &[]);
                if let Some(slice) = sr.quad_buf.slice(quad_bytes) {
                    pass.set_vertex_buffer(0, slice);
                    pass.draw(0..6, overlay_quad_range);
                    stats.draw_calls += 1;
                }
            }

            // 4. FilledBox 光标反色字形（确保光标下方文字清晰可读）
            if has_glyphs && !cursor_inverse_batches.is_empty() {
                if let Some(slice) = sr.glyph_buf.slice(glyph_bytes) {
                    pass.set_vertex_buffer(0, slice);
                    for (material, entry, range) in &cursor_inverse_batches {
                        let Ok(bg_tex) = glyph_atlas.atlas_bind_group(*entry) else {
                            continue;
                        };
                        let pl = match material {
                            GlyphMaterialKind::SubpixelMask => &sr.pipelines.glyph_subpixel,
                            GlyphMaterialKind::AlphaMask => {
                                if scene.background_alpha == 1.0 {
                                    &sr.pipelines.glyph_grayscale
                                } else {
                                    &sr.pipelines.glyph_transparent
                                }
                            }
                            GlyphMaterialKind::ColorRgba => &sr.pipelines.glyph_color,
                        };
                        pass.set_pipeline(pl);
                        pass.set_bind_group(0, uniform_binding, &[]);
                        pass.set_bind_group(1, bg_tex, &[]);
                        pass.set_bind_group(2, sr.identity_transform_bind_group(), &[]);
                        pass.draw(0..6, range.clone());
                        stats.draw_calls += 1;
                        stats.bind_group_changes += 1;
                    }
                }
            }
        }

        self.submit_command_buffers([encoder.finish()]);
        if let Some(t0) = encode_t0 {
            stats.encode_submit_us = t0.elapsed().as_micros() as u64;
        }
        self.glyph_stats.glyph_draw_calls = stats.draw_calls as usize;
        self.glyph_stats.glyph_bind_group_changes = stats.bind_group_changes as usize;
        self.glyph_stats.cache_hits = glyph_atlas.cache_hits_this_frame;
        self.glyph_stats.cache_misses = glyph_atlas.cache_misses_this_frame;
        if let Some(sr) = self.scene_renderer.as_mut() {
            sr.last_stats = stats;
            if current_frame % 60 == 0 {
                sr.row_cache.sweep_stale(current_frame, 240);
            }
        }
        stats
    }

    /// 返回最近一帧 Scene IR 渲染统计（供调试屏 HUD 与分段耗时日志读取）。
    pub fn last_scene_stats(&self) -> Option<SceneRenderStats> {
        self.scene_renderer.as_ref().map(|sr| sr.last_stats)
    }

    /// 返回最近一帧 Scene IR 未命中 `CompiledRowCache` 而重新编译的行 ID 切片。
    pub fn last_scene_compiled_rows(&self) -> &[RowSceneId] {
        self.scene_renderer
            .as_ref()
            .map(|sr| sr.last_compiled_rows.as_slice())
            .unwrap_or(&[])
    }
}
