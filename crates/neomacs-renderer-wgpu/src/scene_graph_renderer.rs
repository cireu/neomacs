//! Scene Graph IR v3（5 容器 + 7 叶子 + 帧级元数据）的 WGPU 单 Encoder GPU 渲染器。
//!
//! 架构特征：
//! 1. **严格单 `CommandEncoder` / 单 `queue.submit`**：主场景、所有 ChildFrame、
//!    `EffectNode` 局部离屏、`BackdropNode` 目标采样毛玻璃模糊以及调试屏 HUD
//!    统一录制进同一个 `CommandEncoder`；
//! 2. **GPU `StorageBuffer` Transform 表 + 纯变换热更新快路径**：
//!    `QuadInstance` / `GlyphInstance` 仅携带局部坐标与跨帧稳定 `transform_id`，
//!    由 Vertex Shader 查表 `transforms[transform_id]` 直算世界坐标；
//!    当静态拓扑未变仅滚动/光标滑动时，跳过实例重建与静态缓冲上传，仅上传 `transforms` 表；
//! 3. **`CacheNode(Arc<SubScene>)` 零克隆复用**：
//!    `node_cache` 持有 `Arc<CompiledRowChunk>`，命中行 0 堆克隆；
//! 4. **真实 `BackdropNode` 局部毛玻璃**：
//!    仅当本帧存在 `BackdropNode` 时按需借出主目标背板纹理，切分 Pass 拷贝局部目标像素、
//!    经 9-tap 可分离高斯模糊后按圆角 SDF 裁切回写，普通帧零额外开销直画 Swapchain。

use crate::canvas_raster::CanvasCacheKey;
use crate::glyph_atlas::{
    AnyAtlasEntry, CachedFaceFontIdentity, WgpuGlyphAtlas, types::GlyphMaterialKind,
};
use crate::renderer::WgpuRenderer;
use crate::renderer::fringe_paint::{fringe_bitmap_rects, fringe_ink_color, fringe_place};
use crate::scene_helpers::{
    clipped_media_rect, inline_image_rect, textured_quad_vertices_tinted,
};
use crate::scene_renderer::{
    BlurParamsUniform, CachedCompiledNodeChunk, CachedStaticFramePlan, CompiledNodeCacheKey,
    CompiledRowChunk, CompiledRowKey, GlyphInstance, QuadInstance, RowGlyphBucket,
    SceneRenderStats, SceneRendererState, StaticFramePlanKey, compile_glyph_slice_into_buckets,
    hash_glyph_slice_font_bindings, rect_to_scissor,
};
use crate::vertex::GlyphVertex;
use neomacs_display_protocol::frame_glyphs::{FringeBitmapKind, FringeSide, GlyphRowRole};
use neomacs_display_protocol::scene_graph::{
    BackdropFilter, BackdropNode, CacheKey, ClipShape, FilterOp, NodeId, OffscreenRequirement,
    ResourceScopeId, SceneGraph, SceneNode, SubScene, TextureNode, TextureRepeat, TextureSource,
    Transform2D, TransformId,
};
use neomacs_display_protocol::scene_ir::{
    ExternalSurfaceKey, ExternalTexturePrimitive, FrameSceneResources, ImagePrimitive, RowSceneId,
};
use neomacs_display_protocol::types::{
    AnimatedCursor, Color, DisplayWindowId, FaceId, ImageId, Rect,
};
use neomacs_display_protocol::{DeviceScale, PresentMapping};
use rustc_hash::FxHashMap;
use std::ops::Range;
use std::sync::Arc;

/// 局部离屏纹理池最大物理边长（与 `MAX_SURFACE_SIZE` 对齐）。
const MAX_OFFSCREEN_DIM: u32 = 4096;
/// 局部离屏纹理尺寸分桶粒度（像素），减少窗口微调时的重建抖动。
const OFFSCREEN_BUCKET_PX: u32 = 64;

/// 局部离屏池中的单个可复用 GPU 纹理槽位（支持作为渲染目标、采样源与 `copy_texture_to_texture` 源/目标）。
pub(crate) struct LocalOffscreenSlot {
    pub(crate) texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) bind_group: wgpu::BindGroup,
    pub(crate) width_px: u32,
    pub(crate) height_px: u32,
    pub(crate) in_use: bool,
    pub(crate) last_used_frame: u64,
}

/// 局部包围盒临时离屏纹理池（供 `EffectNode` 局部离屏与 `BackdropNode` 毛玻璃复用）。
#[derive(Default)]
pub struct LocalOffscreenPool {
    slots: Vec<LocalOffscreenSlot>,
}

impl LocalOffscreenPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// 每帧开始时将全部槽位归还为可借出状态（仅改标志位，0 GPU 分配）。
    pub fn begin_frame(&mut self) {
        for slot in &mut self.slots {
            slot.in_use = false;
        }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// 帧末清扫超过 `max_idle_frames` 帧未被借用的临时离屏纹理。
    pub fn sweep_stale(&mut self, current_frame: u64, max_idle_frames: u64) {
        self.slots.retain(|s| {
            s.in_use || current_frame.saturating_sub(s.last_used_frame) <= max_idle_frames
        });
    }

    /// 按向上对齐到 64px 桶的最小物理尺寸借出一个空闲槽位，返回槽位索引。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn acquire(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        bind_group_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        req_w_px: u32,
        req_h_px: u32,
        frame_seq: u64,
    ) -> usize {
        let bucket_w = round_up_bucket(req_w_px).clamp(OFFSCREEN_BUCKET_PX, MAX_OFFSCREEN_DIM);
        let bucket_h = round_up_bucket(req_h_px).clamp(OFFSCREEN_BUCKET_PX, MAX_OFFSCREEN_DIM);

        let mut best_idx: Option<usize> = None;
        let mut best_area = u64::MAX;
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.in_use
                && slot.width_px >= bucket_w
                && slot.height_px >= bucket_h
                && slot.width_px <= bucket_w.saturating_mul(2)
                && slot.height_px <= bucket_h.saturating_mul(2)
            {
                let area = slot.width_px as u64 * slot.height_px as u64;
                if area < best_area {
                    best_area = area;
                    best_idx = Some(i);
                }
            }
        }
        if let Some(idx) = best_idx {
            let slot = &mut self.slots[idx];
            slot.in_use = true;
            slot.last_used_frame = frame_seq;
            return idx;
        }

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("SceneGraph Local Offscreen Texture"),
            size: wgpu::Extent3d {
                width: bucket_w,
                height: bucket_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SceneGraph Local Offscreen BindGroup"),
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
        let idx = self.slots.len();
        self.slots.push(LocalOffscreenSlot {
            texture,
            view,
            bind_group,
            width_px: bucket_w,
            height_px: bucket_h,
            in_use: true,
            last_used_frame: frame_seq,
        });
        idx
    }

    pub(crate) fn slot(&self, idx: usize) -> Option<&LocalOffscreenSlot> {
        self.slots.get(idx)
    }
}

#[inline]
pub(crate) fn round_up_bucket(v: u32) -> u32 {
    let v = v.max(1);
    v.div_ceil(OFFSCREEN_BUCKET_PX) * OFFSCREEN_BUCKET_PX
}

/// 纯静态拓扑回放操作（仅包含 Quads / Glyphs，用于纯变换热更新零重建快路径）。
#[derive(Clone)]
pub(crate) enum StaticReplayOp {
    Quads {
        scissor: [u32; 4],
        range: Range<u32>,
    },
    Glyphs {
        scissor: [u32; 4],
        material: GlyphMaterialKind,
        entry: AnyAtlasEntry,
        range: Range<u32>,
    },
}

/// 单个 Pass 内的有序绘制命令（相邻同类命令自动合批）。
enum DrawOp {
    Quads {
        scissor: [u32; 4],
        range: Range<u32>,
    },
    Glyphs {
        scissor: [u32; 4],
        material: GlyphMaterialKind,
        entry: AnyAtlasEntry,
        range: Range<u32>,
    },
    Image {
        scissor: [u32; 4],
        image_id: ImageId,
        vert_range: Range<u32>,
    },
    ShaderSurface {
        scissor: [u32; 4],
        surface_id: u32,
        vert_range: Range<u32>,
    },
    #[cfg(all(feature = "webview", target_os = "linux"))]
    WebView {
        scissor: [u32; 4],
        webview_id: neomacs_display_protocol::types::WebViewId,
        vert_range: Range<u32>,
    },
    Canvas {
        scissor: [u32; 4],
        key: CanvasCacheKey,
        vert_range: Range<u32>,
    },
    OffscreenBlit {
        scissor: [u32; 4],
        slot_idx: usize,
        vert_range: Range<u32>,
    },
    /// 真实背景毛玻璃：切分当前 Pass，从主背板拷贝目标区域 → 两趟可分离高斯模糊 → 按形状裁切回写。
    BackdropBlur {
        scissor: [u32; 4],
        copy_origin_px: [u32; 2],
        copy_size_px: [u32; 2],
        dst_rect_px: [f32; 4],
        radii_px: [f32; 4],
        radius_px: f32,
        slot_a: usize,
        slot_b: usize,
        opacity: f32,
    },
}

/// 一个待录制到 `CommandEncoder` 的 RenderPass（既可是主目标，也可是局部离屏子 Pass）。
struct CompiledPass {
    offscreen_slot: Option<usize>,
    /// 若该离屏 Pass 需要后处理高斯模糊（`EffectNode` 含 `GaussianBlur`），记录临时辅助槽位与模糊半径。
    post_blur: Option<(usize, f32, [u32; 2])>,
    logical_w: f32,
    logical_h: f32,
    target_w: u32,
    target_h: u32,
    ops: Vec<DrawOp>,
}

impl CompiledPass {
    fn new(
        offscreen_slot: Option<usize>,
        logical_w: f32,
        logical_h: f32,
        target_w: u32,
        target_h: u32,
    ) -> Self {
        Self {
            offscreen_slot,
            post_blur: None,
            logical_w,
            logical_h,
            target_w,
            target_h,
            ops: Vec::with_capacity(64),
        }
    }

    fn push_quad_range(&mut self, scissor: [u32; 4], range: Range<u32>) {
        if range.is_empty() {
            return;
        }
        if let Some(DrawOp::Quads {
            scissor: prev_sc,
            range: prev_r,
        }) = self.ops.last_mut()
            && *prev_sc == scissor
            && prev_r.end == range.start
        {
            prev_r.end = range.end;
            return;
        }
        self.ops.push(DrawOp::Quads { scissor, range });
    }

    fn push_glyph_range(
        &mut self,
        scissor: [u32; 4],
        material: GlyphMaterialKind,
        entry: AnyAtlasEntry,
        range: Range<u32>,
    ) {
        if range.is_empty() {
            return;
        }
        if let Some(DrawOp::Glyphs {
            scissor: prev_sc,
            material: prev_mat,
            entry: prev_entry,
            range: prev_r,
        }) = self.ops.last_mut()
            && *prev_sc == scissor
            && *prev_mat == material
            && prev_entry.binding_id_value() == entry.binding_id_value()
            && prev_r.end == range.start
        {
            prev_r.end = range.end;
            return;
        }
        self.ops.push(DrawOp::Glyphs {
            scissor,
            material,
            entry,
            range,
        });
    }
}

#[inline]
fn intersect_scissor(a: [u32; 4], b: [u32; 4]) -> Option<[u32; 4]> {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = (a[0] + a[2]).min(b[0] + b[2]);
    let y1 = (a[1] + a[3]).min(b[1] + b[3]);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some([x0, y0, x1 - x0, y1 - y0])
}

#[inline]
fn cache_key_to_row_id(key: CacheKey) -> Option<RowSceneId> {
    let role = match key.role {
        0 => GlyphRowRole::Text,
        1 => GlyphRowRole::TabLine,
        2 => GlyphRowRole::HeaderLine,
        3 => GlyphRowRole::ModeLine,
        4 => GlyphRowRole::Minibuffer,
        5 => GlyphRowRole::TabBar,
        _ => return None,
    };
    Some(RowSceneId {
        window_id: DisplayWindowId::new(key.scope_id as i64),
        role,
        row_slot: key.slot,
    })
}

/// 将指定作用域的帧级字体/Face/字符映射绑定安装到 `WgpuGlyphAtlas`。
fn bind_resource_scope(
    graph: &SceneGraph,
    scope: ResourceScopeId,
    glyph_atlas: &mut WgpuGlyphAtlas,
) {
    let res = graph.resource_table(scope);
    let font_bindings = neomacs_display_protocol::font::FrameFontBindings {
        catalog_generation: graph.font_catalog_generation,
        desktop_font_render_options: graph.desktop_font_render_options,
        faces: &res.faces,
        fonts: &res.fonts,
        char_fonts: &res.char_fonts,
        shaped_clusters: &res.shaped_clusters,
    };
    glyph_atlas.set_current_frame_fonts(font_bindings);
}

/// 将 1-bit 位图掩码（Fringe / XBM / `:stipple` 平铺）编码为局部坐标 `QuadInstance` 序列（零纹理切换快路径）。
#[allow(clippy::too_many_arguments)]
fn emit_mask1bit_quads(
    resources: &FrameSceneResources,
    dst_rect: Rect,
    clip_rect: Option<Rect>,
    repeat: TextureRepeat,
    bitmap_index: u16,
    fg: Color,
    bg: Color,
    side: FringeSide,
    kind: FringeBitmapKind,
    transform_id: TransformId,
    opacity: f32,
    out: &mut Vec<QuadInstance>,
) {
    let Some(bitmap) = resources.fringe_bitmaps.get(&bitmap_index) else {
        return;
    };
    if repeat == TextureRepeat::Clamp {
        let place = fringe_place(
            dst_rect.x,
            dst_rect.y,
            dst_rect.width,
            dst_rect.height,
            clip_rect,
            (0.0, 0.0),
            bitmap,
            side,
            kind,
        );
        for rect in fringe_bitmap_rects(place) {
            if let Some(color) = fringe_ink_color(rect.ink, fg, bg) {
                out.push(
                    QuadInstance::solid(rect.x, rect.y, rect.width, rect.height, color)
                        .with_transform_opacity(transform_id, opacity),
                );
            }
        }
        return;
    }

    // 平铺模式（Emacs face `:stipple`）：按位图周期平铺并在 dst_rect 内裁切
    let bw = (bitmap.width as f32).max(1.0);
    let bh = (bitmap.height as f32).max(1.0);
    let eff_clip = match clip_rect {
        Some(c) => {
            let x0 = dst_rect.x.max(c.x);
            let y0 = dst_rect.y.max(c.y);
            let x1 = (dst_rect.x + dst_rect.width).min(c.x + c.width);
            let y1 = (dst_rect.y + dst_rect.height).min(c.y + c.height);
            if x1 <= x0 || y1 <= y0 {
                return;
            }
            Rect::new(x0, y0, x1 - x0, y1 - y0)
        }
        None => dst_rect,
    };
    if bg.a > 0.0 {
        out.push(
            QuadInstance::solid(eff_clip.x, eff_clip.y, eff_clip.width, eff_clip.height, bg)
                .with_transform_opacity(transform_id, opacity),
        );
    }
    let repeat_x = matches!(repeat, TextureRepeat::RepeatX | TextureRepeat::RepeatXY);
    let repeat_y = matches!(repeat, TextureRepeat::RepeatY | TextureRepeat::RepeatXY);
    let cols = if repeat_x {
        ((eff_clip.width / bw).ceil() as usize).clamp(1, 256)
    } else {
        1
    };
    let rows = if repeat_y {
        ((eff_clip.height / bh).ceil() as usize).clamp(1, 256)
    } else {
        1
    };
    for ry in 0..rows {
        let ty = eff_clip.y + ry as f32 * bh;
        if ty >= eff_clip.y + eff_clip.height {
            break;
        }
        for cx in 0..cols {
            let tx = eff_clip.x + cx as f32 * bw;
            if tx >= eff_clip.x + eff_clip.width {
                break;
            }
            let tile_rect = Rect::new(tx, ty, bw, bh);
            let place = fringe_place(
                tile_rect.x,
                tile_rect.y,
                tile_rect.width,
                tile_rect.height,
                Some(eff_clip),
                (0.0, 0.0),
                bitmap,
                side,
                kind,
            );
            for rect in fringe_bitmap_rects(place) {
                if let Some(color) = fringe_ink_color(rect.ink, fg, Color::TRANSPARENT) {
                    out.push(
                        QuadInstance::solid(rect.x, rect.y, rect.width, rect.height, color)
                            .with_transform_opacity(transform_id, opacity),
                    );
                }
            }
        }
    }
}

/// 计算单行 `SubScene` 所有 `GlyphRun` 实际引用的局部字体绑定指纹（零堆分配）。
fn subscene_font_bindings_hash(
    sub: &SubScene,
    resources: &FrameSceneResources,
    face_hash_cache: &mut FxHashMap<FaceId, u64>,
    font_hash_cache: &mut FxHashMap<neomacs_display_protocol::font::ResolvedFontId, u64>,
) -> u64 {
    use std::hash::Hasher;
    let mut hasher = rustc_hash::FxHasher::default();
    for node in &sub.nodes {
        if let SceneNode::GlyphRun(gr) = node {
            hash_glyph_slice_font_bindings(
                &gr.glyphs,
                resources,
                face_hash_cache,
                font_hash_cache,
                &mut hasher,
            );
        }
    }
    hasher.finish()
}

/// 将 `CacheNode` 持有的局部坐标 [`SubScene`] 编译为可跨帧零克隆复用的 `Arc<CompiledRowChunk>`。
#[allow(clippy::too_many_arguments)]
fn compile_subscene_chunk(
    resources: &FrameSceneResources,
    sub: &SubScene,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &mut WgpuGlyphAtlas,
    scale_factor: f32,
    enable_subpixel: bool,
    face_id_cache: &mut FxHashMap<FaceId, CachedFaceFontIdentity>,
) -> Arc<CompiledRowChunk> {
    let mut chunk = CompiledRowChunk::default();
    let mut stack = vec![sub.root];
    let mut ordered = Vec::with_capacity(sub.nodes.len());
    while let Some(nid) = stack.pop() {
        let Some(node) = sub.node(nid) else {
            continue;
        };
        if let SceneNode::Group(g) = node {
            let kids = sub.children_of(g);
            for &kid in kids.iter().rev() {
                stack.push(kid);
            }
        } else {
            ordered.push(nid);
        }
    }

    let mut saw_glyphs = false;
    for nid in ordered {
        let Some(node) = sub.node(nid) else {
            continue;
        };
        match node {
            SceneNode::Quad(q) => {
                let dst = if saw_glyphs {
                    &mut chunk.deco_quads
                } else {
                    &mut chunk.bg_quads
                };
                QuadInstance::push_from_quad_node(q, TransformId(0), 1.0, dst);
            }
            SceneNode::Decoration(d) => {
                if let Some(inst) = QuadInstance::from_decoration_node(d, TransformId(0), 1.0) {
                    chunk.deco_quads.push(inst);
                }
            }
            SceneNode::GlyphRun(gr) => {
                saw_glyphs = true;
                let subpx = enable_subpixel && gr.allow_subpixel;
                compile_glyph_slice_into_buckets(
                    &gr.glyphs,
                    &resources.faces,
                    device,
                    queue,
                    atlas,
                    scale_factor,
                    subpx,
                    face_id_cache,
                    &mut chunk.glyph_buckets,
                );
            }
            SceneNode::Texture(tex) => match tex.source {
                TextureSource::Mask1Bit {
                    bitmap_index,
                    fg,
                    bg,
                    side,
                    kind,
                } => {
                    emit_mask1bit_quads(
                        resources,
                        tex.dst_rect,
                        tex.clip_rect,
                        tex.repeat,
                        bitmap_index,
                        fg,
                        bg,
                        side,
                        kind,
                        TransformId(0),
                        tex.opacity,
                        &mut chunk.border_quads,
                    );
                }
                TextureSource::Image {
                    image_id,
                    source_rect,
                    presentation,
                } => {
                    chunk.images.push(ImagePrimitive {
                        image_id,
                        dst_rect: tex.dst_rect,
                        source_rect,
                        clip_rect: tex.clip_rect,
                        fallback_bg: tex.fallback_bg,
                        presentation,
                    });
                }
                TextureSource::Video(id) => {
                    chunk.external_textures.push(ExternalTexturePrimitive {
                        surface: ExternalSurfaceKey::Video(id),
                        dst_rect: tex.dst_rect,
                        clip_rect: tex.clip_rect,
                        opacity: tex.opacity,
                        fallback_bg: tex.fallback_bg,
                    });
                }
                TextureSource::WebViewTexture(id) => {
                    chunk.external_textures.push(ExternalTexturePrimitive {
                        surface: ExternalSurfaceKey::WebViewTexture(id),
                        dst_rect: tex.dst_rect,
                        clip_rect: tex.clip_rect,
                        opacity: tex.opacity,
                        fallback_bg: tex.fallback_bg,
                    });
                }
                TextureSource::ShaderSurface(id) => {
                    chunk.external_textures.push(ExternalTexturePrimitive {
                        surface: ExternalSurfaceKey::ShaderSurface(id),
                        dst_rect: tex.dst_rect,
                        clip_rect: tex.clip_rect,
                        opacity: tex.opacity,
                        fallback_bg: tex.fallback_bg,
                    });
                }
                TextureSource::ExternalShared(_) => {}
            },
            _ => {}
        }
    }
    Arc::new(chunk)
}

/// 遍历场景图时使用的可变上下文。
struct GraphCompileCtx<'a> {
    graph: &'a SceneGraph,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    surface_format: wgpu::TextureFormat,
    image_bind_group_layout: &'a wgpu::BindGroupLayout,
    image_sampler: &'a wgpu::Sampler,
    caches: &'a mut crate::renderer::RenderCaches,
    media_budget: &'a mut crate::media_budget::MediaBudget,
    glyph_atlas: &'a mut WgpuGlyphAtlas,
    sr: &'a mut SceneRendererState,
    /// 当前遍历子树活跃的资源作用域（`0` 为根帧，`1..` 为各 Child Frame）。
    active_resource_scope: ResourceScopeId,
    /// 按资源作用域隔离的 `FaceId -> CachedFaceFontIdentity` 缓存，避免不同帧相同数字 `FaceId` 串台。
    face_id_caches: Vec<FxHashMap<FaceId, CachedFaceFontIdentity>>,
    /// 按资源作用域隔离的 `FaceId -> 绑定指纹` 缓存，用于增量字表变化时的按行二次核验。
    face_binding_hashes: Vec<FxHashMap<FaceId, u64>>,
    /// 按资源作用域隔离的 `ResolvedFontId -> 字体指纹` 缓存，避免同帧重复哈希字体结构。
    font_binding_hashes: Vec<FxHashMap<neomacs_display_protocol::font::ResolvedFontId, u64>>,
    /// 本帧待上传到 GPU `StorageBuffer` 的世界变换表（槽位 0..graph.transforms.len() 跨帧稳定，
    /// 局部离屏子 Pass 使用的相对变换追加在尾部）。
    frame_transforms: Vec<Transform2D>,
    sf: f32,
    device_scale: DeviceScale,
    enable_subpixel: bool,
    current_frame: u64,
    eviction_gen: u64,
    scale_bits: u32,
    record_compiled: bool,
    all_textured_verts: Vec<GlyphVertex>,
    pre_passes: Vec<CompiledPass>,
    has_backdrop: bool,
    has_offscreen: bool,
    has_textured_media: bool,
    stats: SceneRenderStats,
}

impl<'a> GraphCompileCtx<'a> {
    fn push_ephemeral_transform(&mut self, xf: Transform2D) -> TransformId {
        if xf.is_identity() {
            return TransformId(0);
        }
        let id = TransformId(self.frame_transforms.len() as u32);
        self.frame_transforms.push(xf);
        id
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_node(
        &mut self,
        id: NodeId,
        pass: &mut CompiledPass,
        active_tid: TransformId,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
        in_effect: bool,
    ) {
        if opacity <= 0.001 {
            return;
        }
        let Some(node) = self.graph.node(id) else {
            return;
        };
        match node {
            SceneNode::Group(g) => {
                let prev_scope = self.active_resource_scope;
                let switched = if let Some(next_scope) = g.resource_scope
                    && next_scope != prev_scope
                {
                    self.active_resource_scope = next_scope;
                    bind_resource_scope(self.graph, next_scope, self.glyph_atlas);
                    true
                } else {
                    false
                };
                for &child in self.graph.children_of(g) {
                    self.walk_node(child, pass, active_tid, xf, scissor, opacity, in_effect);
                }
                if switched {
                    self.active_resource_scope = prev_scope;
                    bind_resource_scope(self.graph, prev_scope, self.glyph_atlas);
                }
            }
            SceneNode::Transform(t) => {
                let next_xf = xf.compose(t.local).snapped(t.snap, self.sf);
                let next_tid = if pass.offscreen_slot.is_none() {
                    // 主目标 Pass 直接复用跨帧稳定的 TransformId（已烘焙于 frame_transforms）
                    let idx = t.transform_id.0 as usize;
                    if idx < self.frame_transforms.len() {
                        t.transform_id
                    } else {
                        self.push_ephemeral_transform(next_xf)
                    }
                } else {
                    self.push_ephemeral_transform(next_xf)
                };
                self.walk_node(t.child, pass, next_tid, next_xf, scissor, opacity, in_effect);
            }
            SceneNode::Clip(c) => {
                let world_r = xf.apply_rect(c.shape.bounding_rect());
                let Some(next_sc) = rect_to_scissor(world_r, self.sf, pass.target_w, pass.target_h)
                    .and_then(|r_sc| intersect_scissor(scissor, r_sc))
                else {
                    return;
                };
                self.walk_node(c.child, pass, active_tid, xf, next_sc, opacity, in_effect);
            }
            SceneNode::Effect(eff) => match self.graph.offscreen_requirement(id) {
                OffscreenRequirement::Cull => {}
                OffscreenRequirement::None => {
                    self.walk_node(
                        eff.child,
                        pass,
                        active_tid,
                        xf,
                        scissor,
                        opacity * eff.alpha.clamp(0.0, 1.0),
                        in_effect || eff.alpha < 0.999,
                    );
                }
                OffscreenRequirement::LocalBbox(mut local_bbox) => {
                    self.has_offscreen = true;
                    let mut blur_radius = 0.0f32;
                    let mut tint = [1.0, 1.0, 1.0, (opacity * eff.alpha).clamp(0.0, 1.0)];
                    for f in &eff.filters {
                        match f {
                            FilterOp::GaussianBlur { radius_px } if *radius_px > 0.0 => {
                                blur_radius = blur_radius.max(radius_px.clamp(0.0, 32.0));
                            }
                            FilterOp::ColorMatrix(m) => {
                                tint = [
                                    (m[0] + m[4]).clamp(0.0, 2.0),
                                    (m[6] + m[9]).clamp(0.0, 2.0),
                                    (m[12] + m[14]).clamp(0.0, 2.0),
                                    ((m[18] + m[19]) * tint[3]).clamp(0.0, 1.0),
                                ];
                            }
                            _ => {}
                        }
                    }
                    if blur_radius > 0.0 {
                        local_bbox = Rect::new(
                            local_bbox.x - blur_radius,
                            local_bbox.y - blur_radius,
                            local_bbox.width + blur_radius * 2.0,
                            local_bbox.height + blur_radius * 2.0,
                        );
                    }
                    self.emit_offscreen_subtree(
                        eff.child,
                        local_bbox,
                        tint,
                        blur_radius,
                        pass,
                        xf,
                        scissor,
                    );
                }
            },
            SceneNode::Cache(c) => {
                self.stats.total_rows += 1;
                let subpx_ok =
                    self.enable_subpixel && opacity >= 0.999 && !in_effect && xf.is_pure_translation();
                let font_bindings_id = self.glyph_atlas.frame_font_bindings_identity();
                let expected = CompiledRowKey {
                    content_hash: c.content_hash,
                    atlas_eviction_gen: self.eviction_gen,
                    font_bindings_id,
                    scale_bits: self.scale_bits,
                    subpixel: subpx_ok,
                };
                let lookup_key = CompiledNodeCacheKey {
                    resource_scope: self.active_resource_scope.0,
                    scope_id: c.key.scope_id,
                    role: c.key.role,
                    content_hash: c.content_hash,
                    subpixel: subpx_ok,
                };
                let resources = self.graph.resource_table(self.active_resource_scope);
                let cache_idx =
                    (self.active_resource_scope.0 as usize).min(self.face_id_caches.len() - 1);

                let mut computed_row_fb: Option<u64> = None;
                let mut hit_chunk: Option<Arc<CompiledRowChunk>> = None;
                if let Some(entry) = self.sr.node_cache.get_mut(&lookup_key)
                    && entry.key.content_hash == expected.content_hash
                    && entry.key.atlas_eviction_gen == expected.atlas_eviction_gen
                    && entry.key.scale_bits == expected.scale_bits
                    && entry.key.subpixel == expected.subpixel
                {
                    if entry.key.font_bindings_id == font_bindings_id {
                        entry.last_used_frame = self.current_frame;
                        self.stats.cached_rows += 1;
                        hit_chunk = Some(Arc::clone(&entry.chunk));
                    } else {
                        let cur_row_fb = subscene_font_bindings_hash(
                            &c.payload,
                            resources,
                            &mut self.face_binding_hashes[cache_idx],
                            &mut self.font_binding_hashes[cache_idx],
                        );
                        if cur_row_fb == entry.row_font_bindings_hash {
                            // 仅其他行或 mode-line 增量加入新字符导致全局字表哈希变化，本行实际绑定完全未变：
                            // 原地升级帧级快路径键，零重编译命中缓存。
                            entry.key.font_bindings_id = font_bindings_id;
                            entry.last_used_frame = self.current_frame;
                            self.stats.cached_rows += 1;
                            hit_chunk = Some(Arc::clone(&entry.chunk));
                        } else {
                            computed_row_fb = Some(cur_row_fb);
                        }
                    }
                }

                let cached_arc = if let Some(chunk) = hit_chunk {
                    chunk
                } else {
                    self.stats.compiled_rows += 1;
                    if self.record_compiled
                        && let Some(row_id) = cache_key_to_row_id(c.key)
                    {
                        self.sr.last_compiled_rows.push(row_id);
                    }
                    let row_font_bindings_hash = computed_row_fb.unwrap_or_else(|| {
                        subscene_font_bindings_hash(
                            &c.payload,
                            resources,
                            &mut self.face_binding_hashes[cache_idx],
                            &mut self.font_binding_hashes[cache_idx],
                        )
                    });
                    let chunk = compile_subscene_chunk(
                        resources,
                        &c.payload,
                        self.device,
                        self.queue,
                        self.glyph_atlas,
                        self.sf,
                        subpx_ok,
                        &mut self.face_id_caches[cache_idx],
                    );
                    let final_gen = self.glyph_atlas.eviction_generation();
                    self.sr.node_cache.insert(
                        lookup_key,
                        CachedCompiledNodeChunk {
                            key: CompiledRowKey {
                                atlas_eviction_gen: final_gen,
                                ..expected
                            },
                            row_font_bindings_hash,
                            chunk: Arc::clone(&chunk),
                            last_used_frame: self.current_frame,
                        },
                    );
                    chunk
                };
                self.emit_compiled_chunk(&cached_arc, pass, active_tid, xf, scissor, opacity);
            }
            SceneNode::Quad(q) => {
                let start = self.sr.quad_scratch.len() as u32;
                QuadInstance::push_from_quad_node(q, active_tid, opacity, &mut self.sr.quad_scratch);
                let end = self.sr.quad_scratch.len() as u32;
                pass.push_quad_range(scissor, start..end);
            }
            SceneNode::Decoration(d) => {
                if let Some(inst) = QuadInstance::from_decoration_node(d, active_tid, opacity) {
                    let start = self.sr.quad_scratch.len() as u32;
                    self.sr.quad_scratch.push(inst);
                    let end = self.sr.quad_scratch.len() as u32;
                    pass.push_quad_range(scissor, start..end);
                }
            }
            SceneNode::GlyphRun(gr) => {
                let subpx_ok = self.enable_subpixel
                    && gr.allow_subpixel
                    && opacity >= 0.999
                    && !in_effect
                    && xf.is_pure_translation();
                let resources = self.graph.resource_table(self.active_resource_scope);
                let cache_idx =
                    (self.active_resource_scope.0 as usize).min(self.face_id_caches.len() - 1);
                let mut buckets: Vec<RowGlyphBucket> = Vec::new();
                compile_glyph_slice_into_buckets(
                    &gr.glyphs,
                    &resources.faces,
                    self.device,
                    self.queue,
                    self.glyph_atlas,
                    self.sf,
                    subpx_ok,
                    &mut self.face_id_caches[cache_idx],
                    &mut buckets,
                );
                self.emit_glyph_buckets(&buckets, pass, active_tid, scissor, opacity);
            }
            SceneNode::Texture(tex) => {
                self.emit_texture_node(tex, pass, active_tid, xf, scissor, opacity);
            }
            SceneNode::Canvas(cv) => {
                self.has_textured_media = true;
                let eff_scale = (self.sf * xf.effective_scale()).clamp(0.5, 8.0);
                if let Some(key) = self.sr.canvas_cache.ensure_and_key(
                    self.device,
                    self.queue,
                    self.image_bind_group_layout,
                    self.image_sampler,
                    cv,
                    eff_scale,
                    self.current_frame,
                ) {
                    let mapped = xf.apply_rect(cv.dst_rect);
                    if mapped.width > 0.0 && mapped.height > 0.0 {
                        let start = self.all_textured_verts.len() as u32;
                        let verts = textured_quad_vertices_tinted(
                            mapped.x,
                            mapped.y,
                            mapped.width,
                            mapped.height,
                            0.0,
                            1.0,
                            0.0,
                            1.0,
                            [1.0, 1.0, 1.0, opacity],
                        );
                        self.all_textured_verts.extend_from_slice(&verts);
                        let end = self.all_textured_verts.len() as u32;
                        pass.ops.push(DrawOp::Canvas {
                            scissor,
                            key,
                            vert_range: start..end,
                        });
                    }
                }
            }
            SceneNode::Backdrop(bd) => {
                self.emit_backdrop_node(bd, pass, xf, scissor, opacity);
            }
            SceneNode::NativeView(_) => {
                // OS 原生子视图几何与降级状态已在帧开头由 `graph.resolve_native_views()` 解析。
            }
        }
    }

    fn emit_backdrop_node(
        &mut self,
        bd: &BackdropNode,
        pass: &mut CompiledPass,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        let radius_px = match bd.filter {
            BackdropFilter::Blur { radius_px } => radius_px.clamp(0.0, 32.0),
            BackdropFilter::ColorMatrix(_) => 0.0,
        };
        if radius_px <= 0.05 {
            return;
        }
        let world_r = xf.apply_rect(bd.shape.bounding_rect());
        let Some(sc) = rect_to_scissor(world_r, self.sf, pass.target_w, pass.target_h)
            .and_then(|s| intersect_scissor(scissor, s))
        else {
            return;
        };
        let [cx, cy, cw, ch] = sc;
        if cw == 0 || ch == 0 {
            return;
        }
        let slot_a = self.sr.offscreen_pool.acquire(
            self.device,
            self.surface_format,
            self.image_bind_group_layout,
            self.image_sampler,
            cw,
            ch,
            self.current_frame,
        );
        let slot_b = self.sr.offscreen_pool.acquire(
            self.device,
            self.surface_format,
            self.image_bind_group_layout,
            self.image_sampler,
            cw,
            ch,
            self.current_frame,
        );
        let radii_px = match bd.shape {
            ClipShape::Rect(_) => [0.0; 4],
            ClipShape::RoundedRect { radii, .. } => {
                let s = self.sf * xf.effective_scale();
                [radii[0] * s, radii[1] * s, radii[2] * s, radii[3] * s]
            }
        };
        self.has_backdrop = true;
        pass.ops.push(DrawOp::BackdropBlur {
            scissor: sc,
            copy_origin_px: [cx, cy],
            copy_size_px: [cw, ch],
            dst_rect_px: [cx as f32, cy as f32, cw as f32, ch as f32],
            radii_px,
            radius_px: radius_px * self.sf,
            slot_a,
            slot_b,
            opacity,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_offscreen_subtree(
        &mut self,
        child_id: NodeId,
        local_bbox: Rect,
        tint: [f32; 4],
        blur_radius: f32,
        parent_pass: &mut CompiledPass,
        xf: Transform2D,
        scissor: [u32; 4],
    ) {
        let screen_bbox = xf.apply_rect(local_bbox);
        let bx0 = screen_bbox.x.max(0.0);
        let by0 = screen_bbox.y.max(0.0);
        let bx1 = (screen_bbox.x + screen_bbox.width).min(parent_pass.logical_w);
        let by1 = (screen_bbox.y + screen_bbox.height).min(parent_pass.logical_h);
        let bw = bx1 - bx0;
        let bh = by1 - by0;
        if bw <= 0.5 || bh <= 0.5 {
            return;
        }

        let req_w_px = (bw * self.sf).ceil() as u32;
        let req_h_px = (bh * self.sf).ceil() as u32;
        let slot_idx = self.sr.offscreen_pool.acquire(
            self.device,
            self.surface_format,
            self.image_bind_group_layout,
            self.image_sampler,
            req_w_px,
            req_h_px,
            self.current_frame,
        );
        let (tex_w, tex_h) = {
            let s = self.sr.offscreen_pool.slot(slot_idx).unwrap();
            (s.width_px, s.height_px)
        };
        let sub_logical_w = tex_w as f32 / self.sf;
        let sub_logical_h = tex_h as f32 / self.sf;
        let mut sub_pass = CompiledPass::new(
            Some(slot_idx),
            sub_logical_w,
            sub_logical_h,
            tex_w,
            tex_h,
        );
        if blur_radius > 0.05 {
            let tmp_slot = self.sr.offscreen_pool.acquire(
                self.device,
                self.surface_format,
                self.image_bind_group_layout,
                self.image_sampler,
                req_w_px,
                req_h_px,
                self.current_frame,
            );
            sub_pass.post_blur = Some((tmp_slot, blur_radius * self.sf, [req_w_px, req_h_px]));
        }

        let sub_xf = Transform2D::translate(-bx0, -by0).compose(xf);
        let sub_tid = self.push_ephemeral_transform(sub_xf);
        self.walk_node(
            child_id,
            &mut sub_pass,
            sub_tid,
            sub_xf,
            [0, 0, req_w_px.min(tex_w), req_h_px.min(tex_h)],
            1.0,
            true,
        );
        self.pre_passes.push(sub_pass);

        let u_max = (bw / sub_logical_w).clamp(0.0, 1.0);
        let v_max = (bh / sub_logical_h).clamp(0.0, 1.0);
        let start = self.all_textured_verts.len() as u32;
        let verts = textured_quad_vertices_tinted(
            bx0, by0, bw, bh, 0.0, u_max, 0.0, v_max, tint,
        );
        self.all_textured_verts.extend_from_slice(&verts);
        let end = self.all_textured_verts.len() as u32;
        parent_pass.ops.push(DrawOp::OffscreenBlit {
            scissor,
            slot_idx,
            vert_range: start..end,
        });
    }

    fn emit_compiled_chunk(
        &mut self,
        chunk: &CompiledRowChunk,
        pass: &mut CompiledPass,
        active_tid: TransformId,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        if !chunk.bg_quads.is_empty() || !chunk.border_quads.is_empty() {
            let start = self.sr.quad_scratch.len() as u32;
            for &q in &chunk.bg_quads {
                self.sr
                    .quad_scratch
                    .push(q.with_transform_opacity(active_tid, opacity));
            }
            for &q in &chunk.border_quads {
                self.sr
                    .quad_scratch
                    .push(q.with_transform_opacity(active_tid, opacity));
            }
            let end = self.sr.quad_scratch.len() as u32;
            pass.push_quad_range(scissor, start..end);
        }

        for img in &chunk.images {
            self.emit_image_primitive(img, pass, xf, scissor, opacity);
        }
        for ext in &chunk.external_textures {
            self.emit_external_texture(
                TextureSource::from(ext.surface),
                ext.dst_rect,
                ext.clip_rect,
                Rect::new(0.0, 0.0, 1.0, 1.0),
                ext.fallback_bg,
                pass,
                xf,
                scissor,
                opacity * ext.opacity.clamp(0.0, 1.0),
            );
        }

        self.emit_glyph_buckets(&chunk.glyph_buckets, pass, active_tid, scissor, opacity);

        if !chunk.deco_quads.is_empty() {
            let start = self.sr.quad_scratch.len() as u32;
            for &q in &chunk.deco_quads {
                self.sr
                    .quad_scratch
                    .push(q.with_transform_opacity(active_tid, opacity));
            }
            let end = self.sr.quad_scratch.len() as u32;
            pass.push_quad_range(scissor, start..end);
        }
    }

    fn emit_glyph_buckets(
        &mut self,
        buckets: &[RowGlyphBucket],
        pass: &mut CompiledPass,
        active_tid: TransformId,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        for bucket in buckets {
            if bucket.instances.is_empty() {
                continue;
            }
            let start = self.sr.glyph_scratch.len() as u32;
            for &g in &bucket.instances {
                self.sr
                    .glyph_scratch
                    .push(g.with_transform_opacity(active_tid, opacity));
            }
            let end = self.sr.glyph_scratch.len() as u32;
            pass.push_glyph_range(scissor, bucket.material, bucket.sample_entry, start..end);
        }
    }

    fn emit_texture_node(
        &mut self,
        tex: &TextureNode,
        pass: &mut CompiledPass,
        active_tid: TransformId,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        let eff_opacity = opacity * tex.opacity.clamp(0.0, 1.0);
        match tex.source {
            TextureSource::Mask1Bit {
                bitmap_index,
                fg,
                bg,
                side,
                kind,
            } => {
                let resources = self.graph.resource_table(self.active_resource_scope);
                let start = self.sr.quad_scratch.len() as u32;
                emit_mask1bit_quads(
                    resources,
                    tex.dst_rect,
                    tex.clip_rect,
                    tex.repeat,
                    bitmap_index,
                    fg,
                    bg,
                    side,
                    kind,
                    active_tid,
                    eff_opacity,
                    &mut self.sr.quad_scratch,
                );
                let end = self.sr.quad_scratch.len() as u32;
                pass.push_quad_range(scissor, start..end);
            }
            TextureSource::Image {
                image_id,
                source_rect,
                presentation,
            } => {
                let img = ImagePrimitive {
                    image_id,
                    dst_rect: tex.dst_rect,
                    source_rect,
                    clip_rect: tex.clip_rect,
                    fallback_bg: tex.fallback_bg,
                    presentation,
                };
                self.emit_image_primitive(&img, pass, xf, scissor, eff_opacity);
            }
            source @ (TextureSource::Video(_)
            | TextureSource::WebViewTexture(_)
            | TextureSource::ShaderSurface(_)
            | TextureSource::ExternalShared(_)) => {
                self.emit_external_texture(
                    source,
                    tex.dst_rect,
                    tex.clip_rect,
                    tex.uv_rect,
                    tex.fallback_bg,
                    pass,
                    xf,
                    scissor,
                    eff_opacity,
                );
            }
        }
    }

    fn emit_image_primitive(
        &mut self,
        img: &ImagePrimitive,
        pass: &mut CompiledPass,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        self.has_textured_media = true;
        let mapped = xf.apply_rect(img.dst_rect);
        let mapped_clip = img.clip_rect.map(|r| xf.apply_rect(r));
        let Some(clipped) = clipped_media_rect(
            mapped.x,
            mapped.y,
            mapped.width,
            mapped.height,
            mapped_clip.as_ref(),
        ) else {
            return;
        };
        let Some(cached) = self.caches.image.get(img.image_id) else {
            if img.fallback_bg.a > 0.001 {
                let start = self.sr.quad_scratch.len() as u32;
                self.sr.quad_scratch.push(
                    QuadInstance::solid(
                        clipped.draw_x,
                        clipped.draw_y,
                        clipped.draw_width,
                        clipped.draw_height,
                        img.fallback_bg,
                    )
                    .with_transform_opacity(TransformId(0), opacity),
                );
                let end = self.sr.quad_scratch.len() as u32;
                pass.push_quad_range(scissor, start..end);
            }
            return;
        };
        let draw = inline_image_rect(
            mapped,
            img.source_rect,
            cached.metadata.as_ref().map(|m| m.layout),
            cached.raster,
            self.device_scale,
        );
        let Some(clipped) = clipped_media_rect(
            draw.x,
            draw.y,
            draw.width,
            draw.height,
            mapped_clip.as_ref(),
        ) else {
            return;
        };
        if clipped.draw_width <= 0.0 || clipped.draw_height <= 0.0 {
            return;
        }
        let (tex_u_min, tex_v_min) = img.source_rect.map_uv(clipped.u_min, clipped.v_min);
        let (tex_u_max, tex_v_max) = img.source_rect.map_uv(clipped.u_max, clipped.v_max);
        let Some((tex_v_max, draw_h)) =
            cached
                .filled
                .clip_span(tex_v_min, tex_v_max, clipped.draw_height)
        else {
            return;
        };
        self.media_budget
            .touch(crate::media_budget::MediaType::Image, img.image_id.get());
        let start = self.all_textured_verts.len() as u32;
        let verts = textured_quad_vertices_tinted(
            clipped.draw_x,
            clipped.draw_y,
            clipped.draw_width,
            draw_h,
            tex_u_min,
            tex_u_max,
            tex_v_min,
            tex_v_max,
            [1.0, 1.0, 1.0, opacity],
        );
        self.all_textured_verts.extend_from_slice(&verts);
        let end = self.all_textured_verts.len() as u32;
        pass.ops.push(DrawOp::Image {
            scissor,
            image_id: img.image_id,
            vert_range: start..end,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_external_texture(
        &mut self,
        source: TextureSource,
        dst_rect: Rect,
        clip_rect: Option<Rect>,
        uv_rect: Rect,
        fallback_bg: Color,
        pass: &mut CompiledPass,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        self.has_textured_media = true;
        let mapped = xf.apply_rect(dst_rect);
        let mapped_clip = clip_rect.map(|r| xf.apply_rect(r));
        let Some(clipped) = clipped_media_rect(
            mapped.x,
            mapped.y,
            mapped.width,
            mapped.height,
            mapped_clip.as_ref(),
        ) else {
            return;
        };
        let u0 = uv_rect.x + uv_rect.width * clipped.u_min;
        let u1 = uv_rect.x + uv_rect.width * clipped.u_max;
        let v0 = uv_rect.y + uv_rect.height * clipped.v_min;
        let v1 = uv_rect.y + uv_rect.height * clipped.v_max;

        let mut drew_texture = false;
        match source {
            TextureSource::ShaderSurface(surface_id) => {
                let sid = surface_id.get();
                if self.caches.surface.get(sid).is_some() {
                    self.caches.surface.mark_drawn(sid);
                    let start = self.all_textured_verts.len() as u32;
                    let verts = textured_quad_vertices_tinted(
                        clipped.draw_x,
                        clipped.draw_y,
                        clipped.draw_width,
                        clipped.draw_height,
                        u0,
                        u1,
                        v0,
                        v1,
                        [1.0, 1.0, 1.0, opacity],
                    );
                    self.all_textured_verts.extend_from_slice(&verts);
                    let end = self.all_textured_verts.len() as u32;
                    pass.ops.push(DrawOp::ShaderSurface {
                        scissor,
                        surface_id: sid,
                        vert_range: start..end,
                    });
                    drew_texture = true;
                }
            }
            #[cfg(all(feature = "webview", target_os = "linux"))]
            TextureSource::WebViewTexture(webview_id) => {
                if self.caches.webview.get(webview_id).is_some() {
                    let start = self.all_textured_verts.len() as u32;
                    let verts = textured_quad_vertices_tinted(
                        clipped.draw_x,
                        clipped.draw_y,
                        clipped.draw_width,
                        clipped.draw_height,
                        u0,
                        u1,
                        v0,
                        v1,
                        [1.0, 1.0, 1.0, opacity],
                    );
                    self.all_textured_verts.extend_from_slice(&verts);
                    let end = self.all_textured_verts.len() as u32;
                    pass.ops.push(DrawOp::WebView {
                        scissor,
                        webview_id,
                        vert_range: start..end,
                    });
                    drew_texture = true;
                }
            }
            _ => {}
        }

        if !drew_texture && fallback_bg.a > 0.001 {
            let start = self.sr.quad_scratch.len() as u32;
            self.sr.quad_scratch.push(
                QuadInstance::solid(
                    clipped.draw_x,
                    clipped.draw_y,
                    clipped.draw_width,
                    clipped.draw_height,
                    fallback_bg,
                )
                .with_transform_opacity(TransformId(0), opacity),
            );
            let end = self.sr.quad_scratch.len() as u32;
            pass.push_quad_range(scissor, start..end);
        }
    }
}

/// 将渲染线程 120Hz `animated_cursor` 插值位置直接覆写进对应活动光标的稳定 `TransformId` 槽位。
fn apply_animated_cursor_to_transforms(
    graph: &SceneGraph,
    animated_cursor: Option<&AnimatedCursor>,
    transforms: &mut [Transform2D],
) {
    let Some(anim) = animated_cursor else {
        return;
    };
    for info in &graph.cursor_info {
        if info.active && info.window_id == anim.window_id {
            let idx = info.transform_id.0 as usize;
            if idx < transforms.len() {
                let sx = if info.bounds.width > 0.5 && anim.width > 0.5 {
                    anim.width / info.bounds.width
                } else {
                    1.0
                };
                let sy = if info.bounds.height > 0.5 && anim.height > 0.5 {
                    anim.height / info.bounds.height
                } else {
                    1.0
                };
                transforms[idx] = Transform2D {
                    m: [sx, 0.0, 0.0, sy],
                    offset: [anim.x, anim.y],
                    _pad: [0.0, 0.0],
                };
            }
        }
    }
}

/// 在同一 `CommandEncoder` 上录制单趟 `scene_backdrop_blur.wgsl` 模糊 Pass。
#[allow(clippy::too_many_arguments)]
fn encode_blur_pass(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    blur_pipeline: &wgpu::RenderPipeline,
    blur_uniform_layout: &wgpu::BindGroupLayout,
    src_bind_group: &wgpu::BindGroup,
    dst_view: &wgpu::TextureView,
    load_op: wgpu::LoadOp<wgpu::Color>,
    scissor: Option<[u32; 4]>,
    params: BlurParamsUniform,
    label: &'static str,
) {
    let bytes = bytemuck::bytes_of(&params);
    let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Scene BlurParams Uniform"),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    if let Ok(mut view) = ubuf.slice(..).get_mapped_range_mut() {
        view.copy_from_slice(bytes);
    }
    ubuf.unmap();
    let ubg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Scene BlurParams BindGroup"),
        layout: blur_uniform_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf.as_entire_binding(),
        }],
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: dst_view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: load_op,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let Some([sx, sy, sw, sh]) = scissor {
        pass.set_scissor_rect(sx, sy, sw, sh);
    }
    pass.set_pipeline(blur_pipeline);
    pass.set_bind_group(0, &ubg, &[]);
    pass.set_bind_group(1, src_bind_group, &[]);
    pass.draw(0..6, 0..1);
}

impl WgpuRenderer {
    /// 将整棵 Scene Graph IR v3 录制进调用方提供的单个 `wgpu::CommandEncoder`（零内部 `queue.submit`）。
    #[allow(clippy::too_many_arguments)]
    pub fn encode_scene_graph(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        graph: &SceneGraph,
        glyph_atlas: &mut WgpuGlyphAtlas,
        present_mapping: PresentMapping,
        _cursor_visible: bool,
        animated_cursor: Option<AnimatedCursor>,
        clear_target: bool,
    ) -> SceneRenderStats {
        let surface_size = present_mapping.surface();
        let target_w = surface_size.device_width().get().max(1);
        let target_h = surface_size.device_height().get().max(1);
        let sf = self.scale_factor.max(0.01);
        let logical_w = graph.size_px.width.max(1.0);
        let logical_h = graph.size_px.height.max(1.0);
        let enable_subpixel = glyph_atlas.subpixel_enabled() && graph.background_alpha == 1.0;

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

        glyph_atlas.advance_generation();
        bind_resource_scope(graph, ResourceScopeId(0), glyph_atlas);
        let root_font_bindings_id = glyph_atlas.frame_font_bindings_identity();

        let timing_on = neomacs_display_protocol::slow_frame_trace::is_enabled();
        let record_compiled = neomacs_display_protocol::render_debug::overlay_enabled();
        let compile_t0 = timing_on.then(std::time::Instant::now);

        let eviction_gen = glyph_atlas.eviction_generation();
        let scale_bits = sf.to_bits();
        let device_scale = DeviceScale::new(sf).unwrap_or(DeviceScale::ONE);

        // 准备本帧变换表（并覆写 120Hz 光标平滑动画矩阵）
        let mut frame_transforms = if graph.transforms.is_empty() {
            vec![Transform2D::IDENTITY]
        } else {
            graph.transforms.clone()
        };
        apply_animated_cursor_to_transforms(graph, animated_cursor.as_ref(), &mut frame_transforms);

        // 检查是否命中“纯变换热更新快路径”（滚动/光标滑动等仅改变 transforms 表的帧）
        let fast_replay_key = StaticFramePlanKey {
            static_signature: graph.static_signature,
            static_gen: graph.static_gen,
            root_font_bindings_id,
            target_w,
            target_h,
            scale_bits,
            eviction_gen,
            subpixel: enable_subpixel,
            has_backdrop: false,
            has_offscreen: false,
            has_textured_media: false,
        };

        let hit_transform_only = self
            .scene_renderer
            .as_ref()
            .and_then(|sr| sr.cached_static_plan.as_ref())
            .is_some_and(|plan| plan.key == fast_replay_key && graph.static_gen != 0);

        if hit_transform_only {
            let Ok(main_uniform) = self.scene_uniform_bind_group(logical_w, logical_h, 1.0) else {
                return SceneRenderStats::default();
            };
            let sr = self.scene_renderer.as_mut().unwrap();
            sr.frame_seq = sr.frame_seq.wrapping_add(1);
            sr.last_compiled_rows.clear();
            sr.last_native_placements = graph.resolve_native_views();
            let native_views_synced = sr.last_native_placements.len() as u32;
            let uploaded_transform_bytes = sr.transform_buf.upload(
                &self.device,
                &self.queue,
                &sr.pipelines.transform_layout,
                &frame_transforms,
            );
            sr.transform_only_frames_total = sr.transform_only_frames_total.saturating_add(1);

            let plan = sr.cached_static_plan.as_ref().unwrap();
            let quad_bytes = plan.quad_count * std::mem::size_of::<QuadInstance>();
            let glyph_bytes = plan.glyph_count * std::mem::size_of::<GlyphInstance>();
            let mut stats = SceneRenderStats {
                total_rows: plan.total_rows,
                cached_rows: plan.total_rows,
                compiled_rows: 0,
                quad_instances: plan.quad_count as u32,
                glyph_instances: plan.glyph_count as u32,
                native_views_synced,
                transform_only_frame: true,
                transform_only_frames_total: sr.transform_only_frames_total,
                uploaded_transform_bytes,
                ..SceneRenderStats::default()
            };

            let bg = graph.background;
            let main_load = if clear_target {
                wgpu::LoadOp::Clear(wgpu::Color {
                    r: bg.r as f64,
                    g: bg.g as f64,
                    b: bg.b as f64,
                    a: graph.background_alpha as f64,
                })
            } else {
                wgpu::LoadOp::Load
            };
            let transparent_bg = graph.background_alpha < 1.0;
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("SceneGraph Transform-Only Fast Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: main_load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let mut last_scissor: Option<[u32; 4]> = None;
                for op in &plan.ops {
                    match op {
                        StaticReplayOp::Quads { scissor, range } => {
                            if let Some(slice) = sr.quad_buf.slice(quad_bytes) {
                                if last_scissor != Some(*scissor) {
                                    pass.set_scissor_rect(
                                        scissor[0], scissor[1], scissor[2], scissor[3],
                                    );
                                    last_scissor = Some(*scissor);
                                }
                                pass.set_pipeline(&sr.pipelines.quad);
                                pass.set_bind_group(0, main_uniform.binding(), &[]);
                                pass.set_bind_group(1, sr.transform_buf.bind_group(), &[]);
                                pass.set_vertex_buffer(0, slice);
                                pass.draw(0..6, range.clone());
                                stats.draw_calls += 1;
                            }
                        }
                        StaticReplayOp::Glyphs {
                            scissor,
                            material,
                            entry,
                            range,
                        } => {
                            let Ok(bg_tex) = glyph_atlas.atlas_bind_group(*entry) else {
                                continue;
                            };
                            if let Some(slice) = sr.glyph_buf.slice(glyph_bytes) {
                                if last_scissor != Some(*scissor) {
                                    pass.set_scissor_rect(
                                        scissor[0], scissor[1], scissor[2], scissor[3],
                                    );
                                    last_scissor = Some(*scissor);
                                }
                                let pl = match material {
                                    GlyphMaterialKind::SubpixelMask => {
                                        if transparent_bg {
                                            &sr.pipelines.glyph_transparent
                                        } else {
                                            &sr.pipelines.glyph_subpixel
                                        }
                                    }
                                    GlyphMaterialKind::AlphaMask => {
                                        if transparent_bg {
                                            &sr.pipelines.glyph_transparent
                                        } else {
                                            &sr.pipelines.glyph_grayscale
                                        }
                                    }
                                    GlyphMaterialKind::ColorRgba => &sr.pipelines.glyph_color,
                                };
                                pass.set_pipeline(pl);
                                pass.set_bind_group(0, main_uniform.binding(), &[]);
                                pass.set_bind_group(1, bg_tex, &[]);
                                pass.set_bind_group(2, sr.transform_buf.bind_group(), &[]);
                                pass.set_vertex_buffer(0, slice);
                                pass.draw(0..6, range.clone());
                                stats.draw_calls += 1;
                                stats.bind_group_changes += 1;
                            }
                        }
                    }
                }
            }
            sr.last_stats = stats;
            return stats;
        }

        // 标准完整编译路径
        glyph_atlas.begin_upload_batch();

        let (
            current_frame,
            pre_passes,
            main_pass,
            all_textured_verts,
            frame_transforms,
            has_backdrop,
            has_offscreen,
            has_textured_media,
            backdrop_backing_slot,
            mut stats,
        ) = {
            let sr = self.scene_renderer.as_mut().unwrap();
            sr.frame_seq = sr.frame_seq.wrapping_add(1);
            let current_frame = sr.frame_seq;
            sr.offscreen_pool.begin_frame();
            sr.last_compiled_rows.clear();
            sr.quad_scratch.clear();
            sr.glyph_scratch.clear();
            sr.glyph_slot_scratch.clear();
            sr.last_native_placements = graph.resolve_native_views();
            let native_views_synced = sr.last_native_placements.len() as u32;

            let image_bind_group_layout = self.caches.image.bind_group_layout().clone();
            let image_sampler = self.caches.image.sampler().clone();

            let mut main_pass = CompiledPass::new(None, logical_w, logical_h, target_w, target_h);
            let mut ctx = GraphCompileCtx {
                graph,
                device: &self.device,
                queue: &self.queue,
                surface_format: self.surface_format,
                image_bind_group_layout: &image_bind_group_layout,
                image_sampler: &image_sampler,
                caches: &mut self.caches,
                media_budget: &mut self.media_budget,
                glyph_atlas,
                sr,
                active_resource_scope: ResourceScopeId(0),
                face_id_caches: vec![FxHashMap::default(); graph.resource_tables.len().max(1)],
                face_binding_hashes: vec![FxHashMap::default(); graph.resource_tables.len().max(1)],
                font_binding_hashes: vec![FxHashMap::default(); graph.resource_tables.len().max(1)],
                frame_transforms,
                sf,
                device_scale,
                enable_subpixel,
                current_frame,
                eviction_gen,
                scale_bits,
                record_compiled,
                all_textured_verts: Vec::new(),
                pre_passes: Vec::new(),
                has_backdrop: false,
                has_offscreen: false,
                has_textured_media: false,
                stats: SceneRenderStats {
                    native_views_synced,
                    ..SceneRenderStats::default()
                },
            };

            ctx.walk_node(
                graph.root,
                &mut main_pass,
                TransformId(0),
                Transform2D::IDENTITY,
                [0, 0, target_w, target_h],
                1.0,
                false,
            );

            // 若本帧含 BackdropNode，借出与目标等大的离屏背板纹理，确保跨平台 100% 合法 COPY_SRC
            let backdrop_backing_slot = if ctx.has_backdrop {
                Some(ctx.sr.offscreen_pool.acquire(
                    ctx.device,
                    ctx.surface_format,
                    ctx.image_bind_group_layout,
                    ctx.image_sampler,
                    target_w,
                    target_h,
                    current_frame,
                ))
            } else {
                None
            };

            (
                current_frame,
                ctx.pre_passes,
                main_pass,
                ctx.all_textured_verts,
                ctx.frame_transforms,
                ctx.has_backdrop,
                ctx.has_offscreen,
                ctx.has_textured_media,
                backdrop_backing_slot,
                ctx.stats,
            )
        };

        glyph_atlas.flush_upload_batch(&self.queue);
        if let Some(t0) = compile_t0 {
            stats.compile_us = t0.elapsed().as_micros() as u64;
        }

        let pack_t0 = timing_on.then(std::time::Instant::now);
        let (has_quads, has_glyphs, quad_bytes, glyph_bytes) = {
            let sr = self.scene_renderer.as_mut().unwrap();
            stats.quad_instances = sr.quad_scratch.len() as u32;
            stats.glyph_instances = sr.glyph_scratch.len() as u32;
            stats.uploaded_transform_bytes = sr.transform_buf.upload(
                &self.device,
                &self.queue,
                &sr.pipelines.transform_layout,
                &frame_transforms,
            );
            stats.transform_only_frames_total = sr.transform_only_frames_total;
            let hq = sr.quad_buf.upload(&self.device, &self.queue, &sr.quad_scratch);
            let hg = sr
                .glyph_buf
                .upload(&self.device, &self.queue, &sr.glyph_scratch);
            (
                hq,
                hg,
                sr.quad_scratch.len() * std::mem::size_of::<QuadInstance>(),
                sr.glyph_scratch.len() * std::mem::size_of::<GlyphInstance>(),
            )
        };

        // 若本帧存在 BackdropNode，额外在 `all_textured_verts` 尾部追加一张全屏 Blit 顶点
        let mut all_textured_verts = all_textured_verts;
        let backdrop_final_blit = backdrop_backing_slot.and_then(|slot_idx| {
            let sr = self.scene_renderer.as_ref().unwrap();
            let slot = sr.offscreen_pool.slot(slot_idx)?;
            let u_max = (target_w as f32 / slot.width_px.max(1) as f32).clamp(0.0, 1.0);
            let v_max = (target_h as f32 / slot.height_px.max(1) as f32).clamp(0.0, 1.0);
            let start = all_textured_verts.len() as u32;
            let verts = textured_quad_vertices_tinted(
                0.0,
                0.0,
                logical_w,
                logical_h,
                0.0,
                u_max,
                0.0,
                v_max,
                [1.0, 1.0, 1.0, 1.0],
            );
            all_textured_verts.extend_from_slice(&verts);
            let end = all_textured_verts.len() as u32;
            Some((slot_idx, start..end))
        });

        self.arenas.image.begin_frame();
        let textured_upload = if all_textured_verts.is_empty() {
            None
        } else {
            self.arenas
                .image
                .upload(&self.device, &self.queue, &all_textured_verts)
        };

        let mut pass_uniforms = Vec::with_capacity(pre_passes.len() + 1);
        for p in &pre_passes {
            let Ok(u) = self.scene_uniform_bind_group(p.logical_w, p.logical_h, 1.0) else {
                return stats;
            };
            pass_uniforms.push(u);
        }
        let Ok(main_uniform) =
            self.scene_uniform_bind_group(main_pass.logical_w, main_pass.logical_h, 1.0)
        else {
            return stats;
        };
        let backing_uniform = if let Some(slot_idx) = backdrop_backing_slot {
            let sr = self.scene_renderer.as_ref().unwrap();
            let slot = sr.offscreen_pool.slot(slot_idx).unwrap();
            let bw = slot.width_px as f32 / sf;
            let bh = slot.height_px as f32 / sf;
            self.scene_uniform_bind_group(bw.max(1.0), bh.max(1.0), 1.0)
                .ok()
        } else {
            None
        };
        if let Some(t0) = pack_t0 {
            stats.pack_upload_us = t0.elapsed().as_micros() as u64;
        }

        let encode_t0 = timing_on.then(std::time::Instant::now);
        {
            let sr = self.scene_renderer.as_ref().unwrap();
            let xf_bg = sr.transform_buf.bind_group();

            // 录制一段不含 BackdropBlur 的普通 DrawOp 切片到一个 RenderPass（显式传入 encoder/stats 避免闭包独占借用）
            let record_draw_slice = |encoder: &mut wgpu::CommandEncoder,
                                     stats: &mut SceneRenderStats,
                                     ops: &[DrawOp],
                                     view: &wgpu::TextureView,
                                     uniform_binding: &wgpu::BindGroup,
                                     load_op: wgpu::LoadOp<wgpu::Color>,
                                     transparent_bg: bool,
                                     label: &'static str| {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                let mut last_scissor: Option<[u32; 4]> = None;
                let mut set_sc = |pass: &mut wgpu::RenderPass<'_>, sc: [u32; 4]| {
                    if last_scissor != Some(sc) {
                        pass.set_scissor_rect(sc[0], sc[1], sc[2], sc[3]);
                        last_scissor = Some(sc);
                    }
                };

                for op in ops {
                    match op {
                        DrawOp::Quads { scissor, range } => {
                            if !has_quads {
                                continue;
                            }
                            if let Some(slice) = sr.quad_buf.slice(quad_bytes) {
                                set_sc(&mut pass, *scissor);
                                pass.set_pipeline(&sr.pipelines.quad);
                                pass.set_bind_group(0, uniform_binding, &[]);
                                pass.set_bind_group(1, xf_bg, &[]);
                                pass.set_vertex_buffer(0, slice);
                                pass.draw(0..6, range.clone());
                                stats.draw_calls += 1;
                            }
                        }
                        DrawOp::Glyphs {
                            scissor,
                            material,
                            entry,
                            range,
                        } => {
                            if !has_glyphs {
                                continue;
                            }
                            let Ok(bg_tex) = glyph_atlas.atlas_bind_group(*entry) else {
                                continue;
                            };
                            if let Some(slice) = sr.glyph_buf.slice(glyph_bytes) {
                                set_sc(&mut pass, *scissor);
                                let pl = match material {
                                    GlyphMaterialKind::SubpixelMask => {
                                        if transparent_bg {
                                            &sr.pipelines.glyph_transparent
                                        } else {
                                            &sr.pipelines.glyph_subpixel
                                        }
                                    }
                                    GlyphMaterialKind::AlphaMask => {
                                        if transparent_bg {
                                            &sr.pipelines.glyph_transparent
                                        } else {
                                            &sr.pipelines.glyph_grayscale
                                        }
                                    }
                                    GlyphMaterialKind::ColorRgba => &sr.pipelines.glyph_color,
                                };
                                pass.set_pipeline(pl);
                                pass.set_bind_group(0, uniform_binding, &[]);
                                pass.set_bind_group(1, bg_tex, &[]);
                                pass.set_bind_group(2, xf_bg, &[]);
                                pass.set_vertex_buffer(0, slice);
                                pass.draw(0..6, range.clone());
                                stats.draw_calls += 1;
                                stats.bind_group_changes += 1;
                            }
                        }
                        DrawOp::Image {
                            scissor,
                            image_id,
                            vert_range,
                        } => {
                            if let Some(ref up) = textured_upload
                                && let Some(cached) = self.caches.image.get(*image_id)
                            {
                                set_sc(&mut pass, *scissor);
                                pass.set_pipeline(&self.pipelines.image);
                                pass.set_bind_group(0, uniform_binding, &[]);
                                pass.set_bind_group(1, &cached.bind_group, &[]);
                                pass.set_vertex_buffer(0, self.arenas.image.slice(up));
                                pass.draw(vert_range.clone(), 0..1);
                                stats.draw_calls += 1;
                                stats.bind_group_changes += 1;
                            }
                        }
                        DrawOp::ShaderSurface {
                            scissor,
                            surface_id,
                            vert_range,
                        } => {
                            if let Some(ref up) = textured_upload
                                && let Some(cached) = self.caches.surface.get(*surface_id)
                            {
                                set_sc(&mut pass, *scissor);
                                pass.set_pipeline(&self.pipelines.image);
                                pass.set_bind_group(0, uniform_binding, &[]);
                                pass.set_bind_group(1, &cached.composite_bind_group, &[]);
                                pass.set_vertex_buffer(0, self.arenas.image.slice(up));
                                pass.draw(vert_range.clone(), 0..1);
                                stats.draw_calls += 1;
                                stats.bind_group_changes += 1;
                            }
                        }
                        #[cfg(all(feature = "webview", target_os = "linux"))]
                        DrawOp::WebView {
                            scissor,
                            webview_id,
                            vert_range,
                        } => {
                            if let Some(ref up) = textured_upload
                                && let Some(cached) = self.caches.webview.get(*webview_id)
                            {
                                set_sc(&mut pass, *scissor);
                                pass.set_pipeline(&self.pipelines.image);
                                pass.set_bind_group(0, uniform_binding, &[]);
                                pass.set_bind_group(1, &cached.bind_group, &[]);
                                pass.set_vertex_buffer(0, self.arenas.image.slice(up));
                                pass.draw(vert_range.clone(), 0..1);
                                stats.draw_calls += 1;
                                stats.bind_group_changes += 1;
                            }
                        }
                        DrawOp::Canvas {
                            scissor,
                            key,
                            vert_range,
                        } => {
                            if let Some(ref up) = textured_upload
                                && let Some(bg) = sr.canvas_cache.bind_group(*key)
                            {
                                set_sc(&mut pass, *scissor);
                                pass.set_pipeline(&self.pipelines.image);
                                pass.set_bind_group(0, uniform_binding, &[]);
                                pass.set_bind_group(1, bg, &[]);
                                pass.set_vertex_buffer(0, self.arenas.image.slice(up));
                                pass.draw(vert_range.clone(), 0..1);
                                stats.draw_calls += 1;
                                stats.bind_group_changes += 1;
                            }
                        }
                        DrawOp::OffscreenBlit {
                            scissor,
                            slot_idx,
                            vert_range,
                        } => {
                            if let Some(ref up) = textured_upload
                                && let Some(slot) = sr.offscreen_pool.slot(*slot_idx)
                            {
                                set_sc(&mut pass, *scissor);
                                pass.set_pipeline(&self.pipelines.image);
                                pass.set_bind_group(0, uniform_binding, &[]);
                                pass.set_bind_group(1, &slot.bind_group, &[]);
                                pass.set_vertex_buffer(0, self.arenas.image.slice(up));
                                pass.draw(vert_range.clone(), 0..1);
                                stats.draw_calls += 1;
                                stats.bind_group_changes += 1;
                            }
                        }
                        DrawOp::BackdropBlur { .. } => {}
                    }
                }
            };

            // 1. 录制所有局部离屏子 Pass（以及可选的高斯模糊后处理）
            for (sub, uniform) in pre_passes.iter().zip(pass_uniforms.iter()) {
                if let Some(slot_idx) = sub.offscreen_slot
                    && let Some(slot) = sr.offscreen_pool.slot(slot_idx)
                {
                    record_draw_slice(
                        encoder,
                        &mut stats,
                        &sub.ops,
                        &slot.view,
                        uniform.binding(),
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        true,
                        "SceneGraph Local Offscreen Pass",
                    );
                    if let Some((tmp_idx, radius_px, [rw, rh])) = sub.post_blur
                        && let Some(tmp_slot) = sr.offscreen_pool.slot(tmp_idx)
                    {
                        let u_max = (rw as f32 / slot.width_px.max(1) as f32).clamp(0.0, 1.0);
                        let v_max = (rh as f32 / slot.height_px.max(1) as f32).clamp(0.0, 1.0);
                        // 水平模糊：slot -> tmp_slot
                        encode_blur_pass(
                            &self.device,
                            encoder,
                            &sr.pipelines.backdrop_blur,
                            &sr.pipelines.blur_uniform_layout,
                            &slot.bind_group,
                            &tmp_slot.view,
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            None,
                            BlurParamsUniform {
                                dst_rect: [0.0, 0.0, rw as f32, rh as f32],
                                uv_rect: [0.0, 0.0, u_max, v_max],
                                step_and_target: [1.0, 0.0, radius_px, tmp_slot.width_px as f32],
                                size_and_radii0: [tmp_slot.height_px as f32, 1.0, 0.0, 0.0],
                                radii1_and_tex: [
                                    0.0,
                                    0.0,
                                    slot.width_px as f32,
                                    slot.height_px as f32,
                                ],
                            },
                            "SceneGraph Effect Blur H",
                        );
                        // 垂直模糊：tmp_slot -> slot
                        let tu_max = (rw as f32 / tmp_slot.width_px.max(1) as f32).clamp(0.0, 1.0);
                        let tv_max = (rh as f32 / tmp_slot.height_px.max(1) as f32).clamp(0.0, 1.0);
                        encode_blur_pass(
                            &self.device,
                            encoder,
                            &sr.pipelines.backdrop_blur,
                            &sr.pipelines.blur_uniform_layout,
                            &tmp_slot.bind_group,
                            &slot.view,
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            None,
                            BlurParamsUniform {
                                dst_rect: [0.0, 0.0, rw as f32, rh as f32],
                                uv_rect: [0.0, 0.0, tu_max, tv_max],
                                step_and_target: [0.0, 1.0, radius_px, slot.width_px as f32],
                                size_and_radii0: [slot.height_px as f32, 1.0, 0.0, 0.0],
                                radii1_and_tex: [
                                    0.0,
                                    0.0,
                                    tmp_slot.width_px as f32,
                                    tmp_slot.height_px as f32,
                                ],
                            },
                            "SceneGraph Effect Blur V",
                        );
                        stats.draw_calls += 2;
                    }
                }
            }

            // 2. 录制主场景 Pass（无 Backdrop 时直画 target_view；有 Backdrop 时在背板纹理上切分 Pass 执行真实目标采样模糊）
            let bg = graph.background;
            let main_load = if clear_target {
                wgpu::LoadOp::Clear(wgpu::Color {
                    r: bg.r as f64,
                    g: bg.g as f64,
                    b: bg.b as f64,
                    a: graph.background_alpha as f64,
                })
            } else {
                wgpu::LoadOp::Load
            };

            if let (Some(backing_idx), Some(ref backing_u)) =
                (backdrop_backing_slot, backing_uniform.as_ref())
            {
                let backing = sr.offscreen_pool.slot(backing_idx).unwrap();
                let mut seg_start = 0usize;
                let mut is_first_seg = true;
                for (idx, op) in main_pass.ops.iter().enumerate() {
                    if let DrawOp::BackdropBlur {
                        scissor,
                        copy_origin_px,
                        copy_size_px,
                        dst_rect_px,
                        radii_px,
                        radius_px,
                        slot_a,
                        slot_b,
                        opacity,
                    } = *op
                    {
                        // 先提交 Backdrop 之前的所有主场景绘制
                        let load = if is_first_seg {
                            is_first_seg = false;
                            main_load
                        } else {
                            wgpu::LoadOp::Load
                        };
                        record_draw_slice(
                            encoder,
                            &mut stats,
                            &main_pass.ops[seg_start..idx],
                            &backing.view,
                            backing_u.binding(),
                            load,
                            graph.background_alpha < 1.0,
                            "SceneGraph Main Pre-Backdrop Pass",
                        );

                        // 拷贝当前主背板已绘制目标像素 → slot_a → 水平模糊至 slot_b → 垂直模糊并按圆角裁切回写 backing
                        if let (Some(sa), Some(sb)) = (
                            sr.offscreen_pool.slot(slot_a),
                            sr.offscreen_pool.slot(slot_b),
                        ) {
                            let cw = copy_size_px[0]
                                .min(backing.width_px.saturating_sub(copy_origin_px[0]))
                                .min(sa.width_px);
                            let ch = copy_size_px[1]
                                .min(backing.height_px.saturating_sub(copy_origin_px[1]))
                                .min(sa.height_px);
                            if cw > 0 && ch > 0 {
                                encoder.copy_texture_to_texture(
                                    wgpu::TexelCopyTextureInfo {
                                        texture: &backing.texture,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d {
                                            x: copy_origin_px[0],
                                            y: copy_origin_px[1],
                                            z: 0,
                                        },
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::TexelCopyTextureInfo {
                                        texture: &sa.texture,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::Extent3d {
                                        width: cw,
                                        height: ch,
                                        depth_or_array_layers: 1,
                                    },
                                );
                                let u_a = (cw as f32 / sa.width_px.max(1) as f32).clamp(0.0, 1.0);
                                let v_a = (ch as f32 / sa.height_px.max(1) as f32).clamp(0.0, 1.0);
                                encode_blur_pass(
                                    &self.device,
                                    encoder,
                                    &sr.pipelines.backdrop_blur,
                                    &sr.pipelines.blur_uniform_layout,
                                    &sa.bind_group,
                                    &sb.view,
                                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    None,
                                    BlurParamsUniform {
                                        dst_rect: [0.0, 0.0, cw as f32, ch as f32],
                                        uv_rect: [0.0, 0.0, u_a, v_a],
                                        step_and_target: [1.0, 0.0, radius_px, sb.width_px as f32],
                                        size_and_radii0: [sb.height_px as f32, 1.0, 0.0, 0.0],
                                        radii1_and_tex: [
                                            0.0,
                                            0.0,
                                            sa.width_px as f32,
                                            sa.height_px as f32,
                                        ],
                                    },
                                    "SceneGraph Backdrop Blur H",
                                );
                                let u_b = (cw as f32 / sb.width_px.max(1) as f32).clamp(0.0, 1.0);
                                let v_b = (ch as f32 / sb.height_px.max(1) as f32).clamp(0.0, 1.0);
                                encode_blur_pass(
                                    &self.device,
                                    encoder,
                                    &sr.pipelines.backdrop_blur,
                                    &sr.pipelines.blur_uniform_layout,
                                    &sb.bind_group,
                                    &backing.view,
                                    wgpu::LoadOp::Load,
                                    Some(scissor),
                                    BlurParamsUniform {
                                        dst_rect: dst_rect_px,
                                        uv_rect: [0.0, 0.0, u_b, v_b],
                                        step_and_target: [
                                            0.0,
                                            1.0,
                                            radius_px,
                                            backing.width_px as f32,
                                        ],
                                        size_and_radii0: [
                                            backing.height_px as f32,
                                            opacity,
                                            radii_px[0],
                                            radii_px[1],
                                        ],
                                        radii1_and_tex: [
                                            radii_px[2],
                                            radii_px[3],
                                            sb.width_px as f32,
                                            sb.height_px as f32,
                                        ],
                                    },
                                    "SceneGraph Backdrop Blur V Writeback",
                                );
                                stats.draw_calls += 2;
                            }
                        }
                        seg_start = idx + 1;
                    }
                }
                let tail_load = if is_first_seg {
                    main_load
                } else {
                    wgpu::LoadOp::Load
                };
                if seg_start < main_pass.ops.len() || is_first_seg {
                    record_draw_slice(
                        encoder,
                        &mut stats,
                        &main_pass.ops[seg_start..],
                        &backing.view,
                        backing_u.binding(),
                        tail_load,
                        graph.background_alpha < 1.0,
                        "SceneGraph Main Post-Backdrop Pass",
                    );
                }

                // 帧末把背板纹理一次性 Blit 至最终 target_view
                if let (Some((slot_idx, vert_range)), Some(ref up)) =
                    (backdrop_final_blit, textured_upload.as_ref())
                    && let Some(slot) = sr.offscreen_pool.slot(slot_idx)
                {
                    let mut blit_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("SceneGraph Backdrop Backing Final Blit"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target_view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    blit_pass.set_pipeline(&self.pipelines.image);
                    blit_pass.set_bind_group(0, main_uniform.binding(), &[]);
                    blit_pass.set_bind_group(1, &slot.bind_group, &[]);
                    blit_pass.set_vertex_buffer(0, self.arenas.image.slice(up));
                    blit_pass.draw(vert_range, 0..1);
                    stats.draw_calls += 1;
                }
            } else {
                record_draw_slice(
                    encoder,
                    &mut stats,
                    &main_pass.ops,
                    target_view,
                    main_uniform.binding(),
                    main_load,
                    graph.background_alpha < 1.0,
                    "SceneGraph Main Pass",
                );
            }
        }

        if let Some(t0) = encode_t0 {
            stats.encode_submit_us = t0.elapsed().as_micros() as u64;
        }
        self.glyph_stats.glyph_draw_calls = stats.draw_calls as usize;
        self.glyph_stats.glyph_bind_group_changes = stats.bind_group_changes as usize;
        self.glyph_stats.cache_hits = glyph_atlas.cache_hits_this_frame;
        self.glyph_stats.cache_misses = glyph_atlas.cache_misses_this_frame;

        // 缓存可复用的纯静态拓扑回放计划（供下一帧纯滚动/光标滑动走零重传快路径）
        if let Some(sr) = self.scene_renderer.as_mut() {
            if !has_backdrop && !has_offscreen && !has_textured_media && graph.static_gen != 0 {
                let mut replay_ops = Vec::with_capacity(main_pass.ops.len());
                let mut all_replayable = true;
                for op in &main_pass.ops {
                    match op {
                        DrawOp::Quads { scissor, range } => {
                            replay_ops.push(StaticReplayOp::Quads {
                                scissor: *scissor,
                                range: range.clone(),
                            });
                        }
                        DrawOp::Glyphs {
                            scissor,
                            material,
                            entry,
                            range,
                        } => {
                            replay_ops.push(StaticReplayOp::Glyphs {
                                scissor: *scissor,
                                material: *material,
                                entry: *entry,
                                range: range.clone(),
                            });
                        }
                        _ => {
                            all_replayable = false;
                            break;
                        }
                    }
                }
                if all_replayable {
                    sr.cached_static_plan = Some(CachedStaticFramePlan {
                        key: StaticFramePlanKey {
                            static_signature: graph.static_signature,
                            static_gen: graph.static_gen,
                            root_font_bindings_id,
                            target_w,
                            target_h,
                            scale_bits,
                            eviction_gen: glyph_atlas.eviction_generation(),
                            subpixel: enable_subpixel,
                            has_backdrop: false,
                            has_offscreen: false,
                            has_textured_media: false,
                        },
                        quad_count: sr.quad_scratch.len(),
                        glyph_count: sr.glyph_scratch.len(),
                        total_rows: stats.total_rows,
                        ops: replay_ops,
                    });
                } else {
                    sr.cached_static_plan = None;
                }
            } else {
                sr.cached_static_plan = None;
            }

            sr.last_stats = stats;
            if current_frame % 60 == 0 {
                sr.row_cache.sweep_stale(current_frame, 240);
                sr.node_cache
                    .retain(|_, v| current_frame.saturating_sub(v.last_used_frame) <= 240);
                sr.canvas_cache.sweep_stale(current_frame, 180);
                sr.offscreen_pool.sweep_stale(current_frame, 120);
            }
        }
        stats
    }

    /// 提交单个已录制完毕的 `CommandEncoder` 并记入帧级 `queue_submits` 诊断计数。
    pub fn submit_encoder(&self, encoder: wgpu::CommandEncoder) {
        self.submit_command_buffers([encoder.finish()]);
    }

    /// 便捷入口：创建单个 `CommandEncoder`，录制整棵 `SceneGraph` 并单次提交 GPU 队列。
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_graph(
        &mut self,
        target_view: &wgpu::TextureView,
        graph: &SceneGraph,
        glyph_atlas: &mut WgpuGlyphAtlas,
        present_mapping: PresentMapping,
        cursor_visible: bool,
        animated_cursor: Option<AnimatedCursor>,
    ) -> SceneRenderStats {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("SceneGraph Single Encoder"),
            });
        let stats = self.encode_scene_graph(
            &mut encoder,
            target_view,
            graph,
            glyph_atlas,
            present_mapping,
            cursor_visible,
            animated_cursor,
            true,
        );
        self.submit_command_buffers([encoder.finish()]);
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neomacs_display_protocol::scene_graph::{BorderSpec, DecorationNode, QuadNode};
    use neomacs_display_protocol::scene_ir::DecorationStyle;

    #[test]
    fn bucket_rounding_and_scissor_intersection() {
        assert_eq!(round_up_bucket(1), 64);
        assert_eq!(round_up_bucket(64), 64);
        assert_eq!(round_up_bucket(65), 128);
        assert_eq!(
            intersect_scissor([10, 10, 100, 100], [50, 60, 200, 200]),
            Some([50, 60, 60, 50])
        );
        assert_eq!(intersect_scissor([0, 0, 10, 10], [20, 20, 10, 10]), None);
    }

    #[test]
    fn quad_and_glyph_batch_coalescing_merges_adjacent_ranges() {
        let mut pass = CompiledPass::new(None, 800.0, 600.0, 800, 600);
        pass.push_quad_range([0, 0, 800, 600], 0..4);
        pass.push_quad_range([0, 0, 800, 600], 4..10);
        pass.push_quad_range([10, 10, 100, 100], 10..12);
        assert_eq!(pass.ops.len(), 2);
        match &pass.ops[0] {
            DrawOp::Quads { range, .. } => assert_eq!(*range, 0..10),
            _ => panic!("expected merged quads op"),
        }
    }

    #[test]
    fn quad_node_bevel_3d_and_decorations_encode_transform_id() {
        let mut out = Vec::new();
        let bevel = QuadNode::rounded_box(
            Rect::new(0.0, 0.0, 80.0, 24.0),
            None,
            Color::rgb(0.3, 0.3, 0.35),
            BorderSpec::bevel_3d(2.0, Color::WHITE, Color::BLACK, false),
            [0.0; 4],
        );
        QuadInstance::push_from_quad_node(&bevel, TransformId(7), 0.75, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].meta[0], 7);
        assert!((f32::from_bits(out[0].meta[1]) - 0.75).abs() < 1e-5);
        assert_eq!(out[0].border_color, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(out[0].border_color2, [0.0, 0.0, 0.0, 1.0]);

        for (style, expected_kind) in [
            (DecorationStyle::Line, 0.0),
            (
                DecorationStyle::Wave {
                    amplitude: 2.0,
                    wavelength: 8.0,
                },
                2.0,
            ),
            (DecorationStyle::Dots, 5.0),
            (DecorationStyle::Dashes, 6.0),
            (DecorationStyle::Double, 7.0),
        ] {
            let deco = DecorationNode {
                x0: 0.0,
                x1: 64.0,
                y: 14.0,
                thickness: 1.5,
                color: Color::rgb(1.0, 0.2, 0.2),
                style,
                clip_rect: None,
            };
            let inst = QuadInstance::from_decoration_node(&deco, TransformId(3), 1.0).unwrap();
            assert_eq!(inst.kind_params[0], expected_kind);
            assert_eq!(inst.meta[0], 3);
        }
    }

    #[test]
    fn animated_cursor_overrides_stable_transform_slot_without_cursor_node() {
        use neomacs_display_protocol::face::FrameFaceMap;
        use neomacs_display_protocol::font::{
            CharFontTable, FontCatalogGeneration, ResolvedFontTable, ShapedClusterTable,
        };
        use neomacs_display_protocol::frame_chrome::PresentationId;
        use neomacs_display_protocol::frame_glyphs::{CursorStyle, DisplaySlotId, WindowCursor};
        use neomacs_display_protocol::glyph_matrix::FringeBitmapTable;
        use neomacs_display_protocol::scene_graph::{TransformKey, TransformSlotAllocator};
        use neomacs_display_protocol::scene_ir::{
            ActiveDynamicSurfaces, FrameScene, FrameSceneResources, SceneBuildStats,
        };
        use neomacs_display_protocol::types::{DisplayFrameId, Size};

        let mut scene = FrameScene {
            presentation_id: PresentationId::new(1),
            frame_id: DisplayFrameId::new(1),
            size_px: Size::new(400.0, 200.0),
            char_width: 8.0,
            char_height: 16.0,
            font_pixel_size: 14.0,
            background: Color::BLACK,
            background_alpha: 1.0,
            font_catalog_generation: FontCatalogGeneration::default(),
            desktop_font_render_options: None,
            resources: Arc::new(FrameSceneResources {
                faces: FrameFaceMap::default(),
                fonts: ResolvedFontTable::default(),
                char_fonts: CharFontTable::default(),
                shaped_clusters: ShapedClusterTable::default(),
                fringe_bitmaps: FringeBitmapTable::default(),
            }),
            background_quads: Vec::new(),
            frame_chrome: Vec::new(),
            windows: Vec::new(),
            frame_borders: Vec::new(),
            scroll_bars: Vec::new(),
            cursors: vec![WindowCursor {
                window_id: DisplayWindowId::new(5),
                slot_id: DisplaySlotId::ZERO,
                x: 10.0,
                y: 20.0,
                width: 8.0,
                height: 16.0,
                style: CursorStyle::FilledBox,
                color: Color::WHITE,
                cursor_fg: Color::BLACK,
                ascent: 12.0,
                active: true,
                clip_window_id: None,
            }],
            active_dynamic_surfaces: ActiveDynamicSurfaces::default(),
            build_stats: SceneBuildStats::default(),
            input_checkpoint: Vec::new(),
        };

        let mut alloc = TransformSlotAllocator::new();
        let g = scene.to_scene_graph_with_allocator(&mut alloc, None, 0.0, true, 1, 1.0);
        let mut xforms = g.transforms.clone();
        let anim = AnimatedCursor {
            window_id: DisplayWindowId::new(5),
            x: 144.0,
            y: 88.0,
            width: 16.0,
            height: 16.0,
            corners: None,
            frame_id: DisplayFrameId::new(1),
        };
        apply_animated_cursor_to_transforms(&g, Some(&anim), &mut xforms);
        let tid = alloc
            .lookup(TransformKey::ActiveCursor(DisplayWindowId::new(5)))
            .unwrap();
        assert!((xforms[tid.0 as usize].offset[0] - 144.0).abs() < 1e-4);
        assert!((xforms[tid.0 as usize].offset[1] - 88.0).abs() < 1e-4);
        assert!((xforms[tid.0 as usize].m[0] - 2.0).abs() < 1e-4);
        let _ = &mut scene;
    }

    #[test]
    fn gpu_headless_transform_only_fast_path_and_backdrop_blur() {
        use neomacs_display_protocol::face::FrameFaceMap;
        use neomacs_display_protocol::font::{
            CharFontTable, FontCatalogGeneration, ResolvedFontTable, ShapedClusterTable,
        };
        use neomacs_display_protocol::frame_chrome::PresentationId;
        use neomacs_display_protocol::geometry::{GeometrySize, LogicalPixels};
        use neomacs_display_protocol::glyph_matrix::FringeBitmapTable;
        use neomacs_display_protocol::present_mapping::{DrawableSurface, PresentationExtent};
        use neomacs_display_protocol::scene_graph::{
            BackdropFilter, ClipShape, SceneGraphBuilder, TransformSlotAllocator, Volatility,
        };
        use neomacs_display_protocol::scene_ir::{
            ActiveDynamicSurfaces, FrameScene, FrameSceneResources, QuadPrimitive, RowPrimitives,
            RowSceneId, RowSceneNode, SceneBuildStats,
        };
        use neomacs_display_protocol::types::{DisplayFrameId, Size};
        use std::num::NonZeroU32;

        // 优先尝试软件/硬件无头 WGPU 适配器；CI 无适配器时跳过不报错
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
        });
        let Ok(adapter) = adapter else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };

        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let w = 64u32;
        let h = 64u32;
        let mut renderer =
            WgpuRenderer::with_device(Arc::new(device), Arc::new(queue), w, h, format, 1.0);
        let mut atlas = WgpuGlyphAtlas::new(renderer.device());
        let target_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("Unit Test Target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let base = FrameScene {
            presentation_id: PresentationId::new(1),
            frame_id: DisplayFrameId::new(1),
            size_px: Size::new(w as f32, h as f32),
            char_width: 8.0,
            char_height: 16.0,
            font_pixel_size: 14.0,
            background: Color::BLACK,
            background_alpha: 1.0,
            font_catalog_generation: FontCatalogGeneration::default(),
            desktop_font_render_options: None,
            resources: Arc::new(FrameSceneResources {
                faces: FrameFaceMap::default(),
                fonts: ResolvedFontTable::default(),
                char_fonts: CharFontTable::default(),
                shaped_clusters: ShapedClusterTable::default(),
                fringe_bitmaps: FringeBitmapTable::default(),
            }),
            background_quads: Vec::new(),
            frame_chrome: Vec::new(),
            windows: Vec::new(),
            frame_borders: Vec::new(),
            scroll_bars: Vec::new(),
            cursors: Vec::new(),
            active_dynamic_surfaces: ActiveDynamicSurfaces::default(),
            build_stats: SceneBuildStats::default(),
            input_checkpoint: Vec::new(),
        };
        let surface = DrawableSurface::new(
            NonZeroU32::new(w).unwrap(),
            NonZeroU32::new(h).unwrap(),
            DeviceScale::ONE,
        )
        .unwrap();
        let extent = PresentationExtent::new(
            PresentationId::new(1),
            GeometrySize::<LogicalPixels>::from_px(w as f32, h as f32).unwrap(),
        );
        let mapping = PresentMapping::top_left_clip(surface, extent);

        // 1. 验证 A2：同静态行跨帧仅改 y_bias（滚动），第 2 帧命中 transform_only_frame 且 compiled_rows == 0
        let mut prims = RowPrimitives::default();
        prims.bg_quads.push(QuadPrimitive::solid(
            Rect::new(0.0, 10.0, 64.0, 16.0),
            None,
            Color::rgb(0.2, 0.5, 0.8),
        ));
        let row = Arc::new(RowSceneNode::new(
            RowSceneId {
                window_id: DisplayWindowId::new(1),
                role: GlyphRowRole::Text,
                row_slot: 0,
            },
            0xCAFE_0001,
            Rect::new(0.0, 10.0, 64.0, 16.0),
            None,
            prims,
        ));
        let mut alloc = TransformSlotAllocator::new();
        let mut b1 = SceneGraphBuilder::with_allocator(&mut alloc);
        let r1 = b1.emit_row_node(&row, 0.0);
        let g1 = b1.finish(&base, r1, 42);
        let s1 = renderer.render_scene_graph(&target_view, &g1, &mut atlas, mapping, true, None);
        assert!(!s1.transform_only_frame);
        assert_eq!(s1.compiled_rows, 1);

        let mut b2 = SceneGraphBuilder::with_allocator(&mut alloc);
        let r2 = b2.emit_row_node(&row, 8.0);
        let g2 = b2.finish(&base, r2, 42);
        let s2 = renderer.render_scene_graph(&target_view, &g2, &mut atlas, mapping, true, None);
        assert!(
            s2.transform_only_frame,
            "second frame with same static_gen & static_signature must hit transform-only fast path"
        );
        assert_eq!(s2.compiled_rows, 0);
        assert!(s2.uploaded_transform_bytes > 0);
        assert_eq!(s2.transform_only_frames_total, 1);

        // 1.5 验证内容寻址平移行缓存命中：相同局部内容从 row_slot=0 (y=10) 平移至 row_slot=1 (y=26)，
        // 新代数下跳过 transform_only 但 node_cache 仍零重编译命中（compiled_rows == 0, cached_rows == 1）。
        let shifted_row = Arc::new(row.repositioned(
            RowSceneId {
                window_id: DisplayWindowId::new(1),
                role: GlyphRowRole::Text,
                row_slot: 1,
            },
            Rect::new(0.0, 26.0, 64.0, 16.0),
            None,
        ));
        let mut b2_shift = SceneGraphBuilder::with_allocator(&mut alloc);
        let r2_shift = b2_shift.emit_row_node(&shifted_row, 0.0);
        let g2_shift = b2_shift.finish(&base, r2_shift, 44);
        let s2_shift =
            renderer.render_scene_graph(&target_view, &g2_shift, &mut atlas, mapping, true, None);
        assert_eq!(
            s2_shift.compiled_rows, 0,
            "跨 row_slot 平移的同内容行必须命中 GPU node_cache，不得触发重编译"
        );
        assert_eq!(s2_shift.cached_rows, 1);

        // 2. 验证 A3：真实 BackdropNode 模糊 Pass 在单 CommandEncoder 下无验证错误完成提交
        let mut b3 = SceneGraphBuilder::new();
        let q_l = b3.quad(QuadNode::solid(
            Rect::new(0.0, 0.0, 32.0, 64.0),
            None,
            Color::rgb(1.0, 0.0, 0.0),
        ));
        let q_r = b3.quad(QuadNode::solid(
            Rect::new(32.0, 0.0, 32.0, 64.0),
            None,
            Color::rgb(0.0, 0.0, 1.0),
        ));
        let bd = b3.backdrop(
            ClipShape::Rect(Rect::new(16.0, 16.0, 32.0, 32.0)),
            BackdropFilter::Blur { radius_px: 6.0 },
        );
        let root3 = b3.group(Rect::new(0.0, 0.0, 64.0, 64.0), &[q_l, q_r, bd], Volatility::Static);
        let g3 = b3.finish(&base, root3, 43);
        let s3 = renderer.render_scene_graph(&target_view, &g3, &mut atlas, mapping, true, None);
        assert!(!s3.transform_only_frame);
        assert!(s3.draw_calls >= 4);
    }

    #[test]
    fn gpu_headless_child_frame_replays_own_cjk_char_fonts_without_fallback() {
        use neomacs_display_protocol::face::{Face, FrameFaceMap};
        use neomacs_display_protocol::font::{
            CharFontTable, FaceCharFontMap, FontCatalogGeneration, FontFileAsset, FontOutlineAsset,
            FontReplay, FontSlantKind, ResolvedCharGlyph, ResolvedFont, ResolvedFontId,
            ResolvedFontIdentity, ResolvedFontTable, ResolvedGlyphId, ShapedClusterTable,
        };
        use neomacs_display_protocol::frame_chrome::PresentationId;
        use neomacs_display_protocol::frame_glyphs::DisplaySlotId;
        use neomacs_display_protocol::geometry::{GeometrySize, LogicalPixels};
        use neomacs_display_protocol::glyph_matrix::FringeBitmapTable;
        use neomacs_display_protocol::present_mapping::{DrawableSurface, PresentationExtent};
        use neomacs_display_protocol::scene_graph::{
            ChildFrameCompositeSpec, SceneGraphBuilder, Volatility,
        };
        use neomacs_display_protocol::scene_ir::{
            ActiveDynamicSurfaces, FrameScene, FrameSceneResources, RowPrimitives, RowSceneId,
            RowSceneNode, SceneBuildStats, SceneTextGlyph, WindowSceneNode,
        };
        use neomacs_display_protocol::types::{DisplayFrameId, Point, Size};
        use std::num::NonZeroU32;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
        });
        let Ok(adapter) = adapter else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };

        let make_resolved_font = |id: u32, path: &std::path::Path, family: &str| {
            let identity = ResolvedFontIdentity::from_file(path.to_str().unwrap(), 0, None);
            ResolvedFont {
                id: ResolvedFontId(id),
                replay: FontReplay::Swash {
                    asset: FontOutlineAsset::File(FontFileAsset::from_identity(&identity).unwrap()),
                },
                identity,
                family: family.into(),
                full_name: None,
                postscript_name: None,
                weight: 400,
                slant: FontSlantKind::Normal,
                width: 5,
                pixel_size: 16.0,
                ascent_px: 14.0,
                descent_px: 4.0,
                space_advance_px: 8.0,
                glyph_advance: Default::default(),
                spacing: None,
            }
        };

        let root_font_path = neomacs_test_fonts::dejavu_2_37().sans_regular();
        let cjk_font_path = neomacs_test_fonts::noto_sans_cjk_variable();
        let cjk_bytes = std::fs::read(cjk_font_path).expect("read CJK fixture font");
        let cjk_glyph_id = swash::FontRef::from_index(&cjk_bytes, 0)
            .expect("parse CJK fixture font")
            .charmap()
            .map('错');
        assert_ne!(cjk_glyph_id, 0, "CJK fixture font must cover U+9519 '错'");

        let root_font = make_resolved_font(101, root_font_path, "DejaVu Sans");
        let child_cjk_font = make_resolved_font(202, cjk_font_path, "Noto Sans CJK JP");

        // 根帧：FaceId(0) 使用 DejaVu Sans，char_fonts 为空（不含任何汉字绑定）
        let mut root_faces = FrameFaceMap::default();
        let mut root_face = Face::new(FaceId::new(0));
        root_face.font_family = "DejaVu Sans".into();
        root_face.font_size = 16.0;
        root_face.default_resolved_font_id = Some(root_font.id);
        root_faces.insert(FaceId::new(0), root_face);
        let mut root_fonts = ResolvedFontTable::default();
        root_fonts.insert(root_font.id, root_font);

        let w = 160u32;
        let h = 80u32;
        let root_scene = FrameScene {
            presentation_id: PresentationId::new(1),
            frame_id: DisplayFrameId::new(1),
            size_px: Size::new(w as f32, h as f32),
            char_width: 8.0,
            char_height: 18.0,
            font_pixel_size: 16.0,
            background: Color::BLACK,
            background_alpha: 1.0,
            font_catalog_generation: FontCatalogGeneration::default(),
            desktop_font_render_options: None,
            resources: Arc::new(FrameSceneResources {
                faces: root_faces,
                fonts: root_fonts,
                char_fonts: CharFontTable::default(),
                shaped_clusters: ShapedClusterTable::default(),
                fringe_bitmaps: FringeBitmapTable::default(),
            }),
            background_quads: Vec::new(),
            frame_chrome: Vec::new(),
            windows: Vec::new(),
            frame_borders: Vec::new(),
            scroll_bars: Vec::new(),
            cursors: Vec::new(),
            active_dynamic_surfaces: ActiveDynamicSurfaces::default(),
            build_stats: SceneBuildStats::default(),
            input_checkpoint: Vec::new(),
        };

        // Child Frame：同样使用 FaceId(0)，绘制汉字 '错'，并在自身 char_fonts 中精确指向 CJK 字体
        let mut child_faces = FrameFaceMap::default();
        let mut child_face = Face::new(FaceId::new(0));
        child_face.font_family = "DejaVu Sans".into();
        child_face.font_size = 16.0;
        child_face.default_resolved_font_id = Some(child_cjk_font.id);
        child_faces.insert(FaceId::new(0), child_face);
        let mut child_fonts = ResolvedFontTable::default();
        child_fonts.insert(child_cjk_font.id, child_cjk_font.clone());
        let mut child_by_char = FaceCharFontMap::default();
        child_by_char.insert(
            '错',
            ResolvedCharGlyph {
                resolved_font_id: child_cjk_font.id,
                glyph_id: ResolvedGlyphId::new(u32::from(cjk_glyph_id)),
                advance_px: 16.0,
            },
        );
        let mut child_char_fonts = CharFontTable::default();
        child_char_fonts.insert(FaceId::new(0), child_by_char);

        let row_bounds = Rect::new(0.0, 0.0, 120.0, 20.0);
        let mut child_prims = RowPrimitives::default();
        child_prims.text_glyphs.push(SceneTextGlyph {
            slot_id: DisplaySlotId {
                window_id: DisplayWindowId::new(99),
                row: 0,
                col: 0,
            },
            ch: '错',
            composed: None,
            x: 4.0,
            y: 0.0,
            baseline: 15.0,
            width: 16.0,
            height: 20.0,
            face_id: FaceId::new(0),
            fg: Color::WHITE,
            bg: Color::BLACK,
            font_size: 16.0,
            overstrike: false,
            clip_rect: None,
        });
        let child_row = Arc::new(RowSceneNode::new(
            RowSceneId {
                window_id: DisplayWindowId::new(99),
                role: GlyphRowRole::Text,
                row_slot: 0,
            },
            0xC1D0_0001,
            row_bounds,
            None,
            child_prims,
        ));
        let child_scene = FrameScene {
            presentation_id: PresentationId::new(2),
            frame_id: DisplayFrameId::new(2),
            size_px: Size::new(120.0, 32.0),
            char_width: 8.0,
            char_height: 20.0,
            font_pixel_size: 16.0,
            background: Color::rgb(0.15, 0.15, 0.18),
            background_alpha: 1.0,
            font_catalog_generation: FontCatalogGeneration::default(),
            desktop_font_render_options: None,
            resources: Arc::new(FrameSceneResources {
                faces: child_faces,
                fonts: child_fonts,
                char_fonts: child_char_fonts,
                shaped_clusters: ShapedClusterTable::default(),
                fringe_bitmaps: FringeBitmapTable::default(),
            }),
            background_quads: Vec::new(),
            frame_chrome: Vec::new(),
            windows: vec![WindowSceneNode {
                window_id: DisplayWindowId::new(99),
                outer_bounds: Rect::new(0.0, 0.0, 120.0, 32.0),
                body_clip: Rect::new(0.0, 0.0, 120.0, 32.0),
                scroll_offset_px: Point::ZERO,
                is_selected: false,
                body_rows: vec![child_row],
                chrome_rows: Vec::new(),
                native_views: Vec::new(),
                layer_effect: None,
            }],
            frame_borders: Vec::new(),
            scroll_bars: Vec::new(),
            cursors: Vec::new(),
            active_dynamic_surfaces: ActiveDynamicSurfaces::default(),
            build_stats: SceneBuildStats::default(),
            input_checkpoint: Vec::new(),
        };

        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let mut renderer =
            WgpuRenderer::with_device(Arc::new(device), Arc::new(queue), w, h, format, 1.0);
        let mut atlas = WgpuGlyphAtlas::new(renderer.device());
        let target_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("ChildFrame Font Isolation Target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let surface = DrawableSurface::new(
            NonZeroU32::new(w).unwrap(),
            NonZeroU32::new(h).unwrap(),
            DeviceScale::ONE,
        )
        .unwrap();
        let extent = PresentationExtent::new(
            PresentationId::new(1),
            GeometrySize::<LogicalPixels>::from_px(w as f32, h as f32).unwrap(),
        );
        let mapping = PresentMapping::top_left_clip(surface, extent);

        let build_combined = |child: &FrameScene, static_gen: u64| {
            let mut b = SceneGraphBuilder::new();
            let root_node = b.emit_frame_scene_subtree(&root_scene, None, 0.0, false);
            let child_node = b.emit_child_frame(ChildFrameCompositeSpec {
                child_id: 2,
                scene: child,
                abs_origin: Point::new(10.0, 10.0),
                clip_in_root: Rect::new(0.0, 0.0, w as f32, h as f32),
                scale: 1.0,
                opacity: 1.0,
                corner_radius: 0.0,
                border_width: 0.0,
                border_color: Color::TRANSPARENT,
                shadow_color: Color::TRANSPARENT,
                shadow_blur_px: 0.0,
                shadow_offset: Point::ZERO,
                backdrop_blur_px: 0.0,
                cursor_visible: false,
            });
            let top = b.group(
                Rect::new(0.0, 0.0, w as f32, h as f32),
                &[root_node, child_node],
                Volatility::Static,
            );
            b.finish(&root_scene, top, static_gen)
        };

        let graph = build_combined(&child_scene, 1);
        let stats = renderer.render_scene_graph(&target_view, &graph, &mut atlas, mapping, false, None);
        assert!(
            stats.glyph_instances >= 1,
            "child frame CJK glyph must be emitted into GPU instances"
        );
        assert_eq!(
            atlas.unresolved_face_text_total(),
            0,
            "child frame glyph must not trigger emergency font fallback"
        );
        assert_eq!(
            atlas.fallback_shape_attempts_total(),
            0,
            "child frame CJK glyph must replay its own layout-resolved char_fonts without render-side fallback"
        );
        // 渲染完毕后 atlas 必须自动切回根帧字体绑定
        let after_render_bindings = atlas.frame_font_bindings_identity();
        bind_resource_scope(&graph, ResourceScopeId(0), &mut atlas);
        assert_eq!(
            after_render_bindings,
            atlas.frame_font_bindings_identity(),
            "glyph atlas font bindings must restore to root scope after child frame traversal"
        );

        // 第 2 帧：仅变更子帧 char_fonts（复用同一个 RowSceneNode 与 content_hash），
        // node_cache 必须因 font_bindings_id 变化而重新编译，不复用陈旧字体块。
        let mut child_scene_v2 = child_scene.clone();
        child_scene_v2.presentation_id = PresentationId::new(3);
        let alt_cjk_font = make_resolved_font(203, cjk_font_path, "Noto Sans CJK JP");
        let mut child_faces_v2 = FrameFaceMap::default();
        let mut child_face_v2 = Face::new(FaceId::new(0));
        child_face_v2.font_family = "DejaVu Sans".into();
        child_face_v2.font_size = 16.0;
        child_face_v2.default_resolved_font_id = Some(alt_cjk_font.id);
        child_faces_v2.insert(FaceId::new(0), child_face_v2);
        let mut child_fonts_v2 = ResolvedFontTable::default();
        child_fonts_v2.insert(alt_cjk_font.id, alt_cjk_font.clone());
        let mut child_by_char_v2 = FaceCharFontMap::default();
        child_by_char_v2.insert(
            '错',
            ResolvedCharGlyph {
                resolved_font_id: alt_cjk_font.id,
                glyph_id: ResolvedGlyphId::new(u32::from(cjk_glyph_id)),
                advance_px: 16.0,
            },
        );
        let mut child_char_fonts_v2 = CharFontTable::default();
        child_char_fonts_v2.insert(FaceId::new(0), child_by_char_v2);
        child_scene_v2.resources = Arc::new(FrameSceneResources {
            faces: child_faces_v2,
            fonts: child_fonts_v2,
            char_fonts: child_char_fonts_v2,
            shaped_clusters: ShapedClusterTable::default(),
            fringe_bitmaps: FringeBitmapTable::default(),
        });

        let graph_v2 = build_combined(&child_scene_v2, 1);
        let stats_v2 =
            renderer.render_scene_graph(&target_view, &graph_v2, &mut atlas, mapping, false, None);
        assert!(!stats_v2.transform_only_frame);
        assert_eq!(
            stats_v2.compiled_rows, 1,
            "child frame row cache must recompile when child font bindings change"
        );
        assert_eq!(atlas.fallback_shape_attempts_total(), 0);
    }

    #[test]
    fn subscene_font_bindings_hash_ignores_unrelated_char_font_additions() {
        use neomacs_display_protocol::face::Face;
        use neomacs_display_protocol::font::{
            CharFontTable, FaceCharFontMap, FontFileAsset, FontOutlineAsset, FontReplay,
            FontSlantKind, ResolvedCharGlyph, ResolvedFont, ResolvedFontId, ResolvedFontIdentity,
            ResolvedFontTable, ResolvedGlyphId, ShapedClusterTable,
        };
        use neomacs_display_protocol::frame_glyphs::DisplaySlotId;
        use neomacs_display_protocol::glyph_matrix::FringeBitmapTable;
        use neomacs_display_protocol::scene_ir::{
            RowPrimitives, RowSceneId, RowSceneNode, SceneTextGlyph,
        };
        use neomacs_display_protocol::types::{DisplayWindowId, FaceId};

        let font_path = neomacs_test_fonts::dejavu_2_37().sans_regular();
        let make_font = |id: u32, family: &str| {
            let identity = ResolvedFontIdentity::from_file(font_path.to_str().unwrap(), 0, None);
            ResolvedFont {
                id: ResolvedFontId(id),
                replay: FontReplay::Swash {
                    asset: FontOutlineAsset::File(FontFileAsset::from_identity(&identity).unwrap()),
                },
                identity,
                family: family.into(),
                full_name: None,
                postscript_name: None,
                weight: 400,
                slant: FontSlantKind::Normal,
                width: 5,
                pixel_size: 16.0,
                ascent_px: 13.0,
                descent_px: 3.0,
                space_advance_px: 8.0,
                glyph_advance: Default::default(),
                spacing: None,
            }
        };
        let font_a = make_font(10, "TestMono");
        let font_b = make_font(11, "AltMono");

        let mut face0 = Face::new(FaceId::new(0));
        face0.font_family = "TestMono".into();
        face0.font_size = 16.0;
        face0.default_resolved_font_id = Some(font_a.id);

        let mut faces = neomacs_display_protocol::face::FrameFaceMap::default();
        faces.insert(FaceId::new(0), face0);

        let mut fonts = ResolvedFontTable::default();
        fonts.insert(font_a.id, font_a.clone());
        fonts.insert(font_b.id, font_b.clone());

        let mut by_char = FaceCharFontMap::default();
        by_char.insert(
            'A',
            ResolvedCharGlyph {
                resolved_font_id: font_a.id,
                glyph_id: ResolvedGlyphId::new(65),
                advance_px: 8.0,
            },
        );
        let mut char_fonts = CharFontTable::default();
        char_fonts.insert(FaceId::new(0), by_char);

        let res_v1 = FrameSceneResources {
            faces: faces.clone(),
            fonts: fonts.clone(),
            char_fonts: char_fonts.clone(),
            shaped_clusters: ShapedClusterTable::default(),
            fringe_bitmaps: FringeBitmapTable::default(),
        };

        let mut prims = RowPrimitives::default();
        prims.text_glyphs.push(SceneTextGlyph {
            slot_id: DisplaySlotId {
                window_id: DisplayWindowId::new(1),
                row: 0,
                col: 0,
            },
            ch: 'A',
            composed: None,
            x: 0.0,
            y: 0.0,
            baseline: 13.0,
            width: 8.0,
            height: 16.0,
            face_id: FaceId::new(0),
            fg: Color::WHITE,
            bg: Color::BLACK,
            font_size: 16.0,
            overstrike: false,
            clip_rect: None,
        });
        let row = RowSceneNode::new(
            RowSceneId {
                window_id: DisplayWindowId::new(1),
                role: GlyphRowRole::Text,
                row_slot: 0,
            },
            0xABCD,
            Rect::new(0.0, 0.0, 80.0, 16.0),
            None,
            prims,
        );
        let sub = &row.sub_scene;

        let h1 = subscene_font_bindings_hash(
            sub,
            &res_v1,
            &mut FxHashMap::default(),
            &mut FxHashMap::default(),
        );

        // 模拟滚屏/切行号时 mode-line 或其他行新增字符 '%' 到 char_fonts：
        // 当前只含 'A' 的行局部绑定指纹必须严格保持不变！
        let mut char_fonts_v2 = char_fonts.clone();
        char_fonts_v2.entry(FaceId::new(0)).or_default().insert(
            '%',
            ResolvedCharGlyph {
                resolved_font_id: font_a.id,
                glyph_id: ResolvedGlyphId::new(37),
                advance_px: 8.0,
            },
        );
        let res_v2 = FrameSceneResources {
            faces: faces.clone(),
            fonts: fonts.clone(),
            char_fonts: char_fonts_v2,
            shaped_clusters: ShapedClusterTable::default(),
            fringe_bitmaps: FringeBitmapTable::default(),
        };
        let h2 = subscene_font_bindings_hash(
            sub,
            &res_v2,
            &mut FxHashMap::default(),
            &mut FxHashMap::default(),
        );
        assert_eq!(
            h1, h2,
            "adding an unrelated char_font entry must not invalidate untouched row font binding hash"
        );

        // 若本行实际使用的字符 'A' 的绑定切换到另一字体 font_b，指纹必须立刻变化！
        let mut char_fonts_v3 = char_fonts;
        char_fonts_v3.entry(FaceId::new(0)).or_default().insert(
            'A',
            ResolvedCharGlyph {
                resolved_font_id: font_b.id,
                glyph_id: ResolvedGlyphId::new(99),
                advance_px: 8.0,
            },
        );
        let res_v3 = FrameSceneResources {
            faces,
            fonts,
            char_fonts: char_fonts_v3,
            shaped_clusters: ShapedClusterTable::default(),
            fringe_bitmaps: FringeBitmapTable::default(),
        };
        let h3 = subscene_font_bindings_hash(
            sub,
            &res_v3,
            &mut FxHashMap::default(),
            &mut FxHashMap::default(),
        );
        assert_ne!(
            h1, h3,
            "changing the font binding of a glyph actually used in the row must change its hash"
        );
    }
}
