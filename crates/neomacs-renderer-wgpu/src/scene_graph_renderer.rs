//! 15 节点 Compositional Scene Graph 的 WGPU 单 Encoder GPU 渲染器。
//!
//! 架构特征：
//! 1. **严格单 `CommandEncoder` / 单 `queue.submit`**：主场景、所有 ChildFrame、
//!    重叠半透明 `OpacityNode` / `FilterNode` 局部离屏子 Pass 以及可选调试屏 HUD
//!    统一录制进同一个 `CommandEncoder`，消除历史多 Pass 多次 `queue.submit` 气泡；
//! 2. **15 节点正交完备**：
//!    - 6 组合节点：`Group` / `Transform` / `Clip` / `Opacity` / `Filter` / `Cache`
//!    - 8 正交叶节点：`Quad`(5种SDF) / `GlyphRun` / `Fringe` / `Image`(含动图序列)
//!      / `GpuTexture`(ShaderSurface/WebView/Video) / `Canvas`(tiny-skia 缓存纹理)
//!      / `NativeView`(OS原生子视图几何解析) / `Cursor`(含按 `slot_id` 精确反色重绘)
//! 3. **局部包围盒临时离屏池 `LocalOffscreenPool`**：
//!    仅对重叠半透明 `OpacityNode` 与 `FilterNode` 按需借出局部包围盒尺寸纹理（64px 分桶复用），
//!    彻底消灭全屏级 `composition_ring` / `retained_static` / `retained_scroll` 显存开销；
//! 4. **自动相邻合批 + 长会话防泄漏**：
//!    相邻同类 `Quad` 与同页 `GlyphRun` 自动合并为单次 Instanced Draw Call；
//!    帧末周期性按 `frame_seq` 清扫 `node_cache`、`CompiledRowCache`、`CanvasTextureCache` 与 `LocalOffscreenPool`。

use crate::canvas_raster::CanvasCacheKey;
use crate::glyph_atlas::{
    AnyAtlasEntry, CachedFaceFontIdentity, WgpuGlyphAtlas, types::GlyphMaterialKind,
};
use crate::renderer::WgpuRenderer;
use crate::renderer::fringe_paint::{fringe_bitmap_rects, fringe_ink_color, fringe_place};
use crate::scene_helpers::{
    clipped_media_rect, coverage_background_color, coverage_foreground_color, inline_image_rect,
    textured_quad_vertices_tinted,
};
use crate::scene_renderer::{
    CachedCompiledRow, CompiledRowChunk, CompiledRowKey, GlyphInstance, QuadInstance,
    RowGlyphBucket, SceneRenderStats, SceneRendererState, compile_glyph_slice_into_buckets,
    rect_to_scissor,
};
use crate::vertex::GlyphVertex;
use neomacs_display_protocol::frame_glyphs::{CursorStyle, GlyphRowRole};
use neomacs_display_protocol::scene_graph::{
    CacheKey, FilterKind, GpuTextureSource, NodeId, OffscreenRequirement, SceneGraph, SceneNode,
    Transform2D,
};
use neomacs_display_protocol::scene_ir::{
    ExternalSurfaceKey, ExternalTexturePrimitive, QuadPrimitive, RowSceneId,
};
use neomacs_display_protocol::types::{AnimatedCursor, Color, DisplayWindowId, FaceId, ImageId, Rect};
use neomacs_display_protocol::{DeviceScale, ImageGlyphPresentation, PresentMapping};
use rustc_hash::FxHashMap;
use std::ops::Range;

/// 局部离屏纹理池最大物理边长（与 `MAX_SURFACE_SIZE` 对齐）。
const MAX_OFFSCREEN_DIM: u32 = 4096;
/// 局部离屏纹理尺寸分桶粒度（像素），减少窗口微调时的重建抖动。
const OFFSCREEN_BUCKET_PX: u32 = 64;

/// 局部离屏池中的单个可复用 GPU 纹理槽位。
pub(crate) struct LocalOffscreenSlot {
    pub(crate) _texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) bind_group: wgpu::BindGroup,
    pub(crate) width_px: u32,
    pub(crate) height_px: u32,
    pub(crate) in_use: bool,
    pub(crate) last_used_frame: u64,
}

/// 局部包围盒临时离屏纹理池（供重叠半透明 `OpacityNode` 与 `FilterNode` 按需复用）。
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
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
            _texture: texture,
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
}

/// 一个待录制到 `CommandEncoder` 的 RenderPass（既可是主目标，也可是局部离屏子 Pass）。
struct CompiledPass {
    offscreen_slot: Option<usize>,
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

/// 把 `Transform2D` 和下推不透明度应用到 `QuadInstance` 上。
#[inline]
fn transform_quad(mut q: QuadInstance, xf: Transform2D, opacity: f32) -> QuadInstance {
    if !xf.is_identity() {
        let r = xf.apply_rect(Rect::new(q.bounds[0], q.bounds[1], q.bounds[2], q.bounds[3]));
        q.bounds = [r.x, r.y, r.width, r.height];
        if (xf.m[0] - 1.0).abs() > 1e-4 || (xf.m[3] - 1.0).abs() > 1e-4 {
            let s = 0.5 * (xf.m[0].abs() + xf.m[3].abs());
            for w in &mut q.border_widths {
                *w *= s;
            }
            for cr in &mut q.corner_radii {
                *cr *= s;
            }
        }
    }
    if opacity < 0.999 {
        q.fill_color[3] *= opacity;
        q.border_color[3] *= opacity;
    }
    q
}

/// 把 `Transform2D` 和下推不透明度应用到 `GlyphInstance` 上。
#[inline]
fn transform_glyph(mut g: GlyphInstance, xf: Transform2D, opacity: f32) -> GlyphInstance {
    if !xf.is_identity() {
        let r = xf.apply_rect(Rect::new(
            g.dst_rect[0],
            g.dst_rect[1],
            g.dst_rect[2],
            g.dst_rect[3],
        ));
        g.dst_rect = [r.x, r.y, r.width, r.height];
    }
    if opacity < 0.999 {
        g.fg_color[3] *= opacity;
        g.bg_color[3] *= opacity;
    }
    g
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

/// 递归计算子树在局部坐标下的近似包围盒（用于 `FilterNode` 等需局部离屏的节点）。
fn estimate_subtree_local_bbox(graph: &SceneGraph, id: NodeId) -> Option<Rect> {
    let node = graph.node(id)?;
    match node {
        SceneNode::Group(g) => {
            if g.bounds.width > 0.0 && g.bounds.height > 0.0 {
                return Some(g.bounds);
            }
            let mut acc: Option<Rect> = None;
            for &child in graph.children_of(g) {
                if let Some(r) = estimate_subtree_local_bbox(graph, child) {
                    acc = Some(match acc {
                        Some(prev) => union_rect(prev, r),
                        None => r,
                    });
                }
            }
            acc
        }
        SceneNode::Transform(t) => {
            let xf = graph.transform(t.transform_id);
            estimate_subtree_local_bbox(graph, t.child).map(|r| xf.apply_rect(r))
        }
        SceneNode::Clip(c) => Some(c.shape.bounding_rect()),
        SceneNode::Opacity(o) => {
            if o.bounds.width > 0.0 && o.bounds.height > 0.0 {
                Some(o.bounds)
            } else {
                estimate_subtree_local_bbox(graph, o.child)
            }
        }
        SceneNode::Filter(f) => {
            if f.bounds.width > 0.0 && f.bounds.height > 0.0 {
                Some(f.bounds)
            } else {
                estimate_subtree_local_bbox(graph, f.child)
            }
        }
        SceneNode::Cache(c) => {
            if c.bounds.width > 0.0 && c.bounds.height > 0.0 {
                Some(c.bounds)
            } else {
                estimate_subtree_local_bbox(graph, c.child)
            }
        }
        SceneNode::Quad(q) => Some(q.bounds),
        SceneNode::GlyphRun(gr) => Some(gr.bounds),
        SceneNode::Fringe(fr) => Some(fr.bounds),
        SceneNode::Image(im) => Some(im.dst_rect),
        SceneNode::GpuTexture(gt) => Some(gt.dst_rect),
        SceneNode::Canvas(cv) => Some(cv.dst_rect),
        SceneNode::NativeView(nv) => Some(nv.bounds),
        SceneNode::Cursor(cu) => Some(Rect::new(cu.x, cu.y, cu.width, cu.height)),
    }
}

#[inline]
fn union_rect(a: Rect, b: Rect) -> Rect {
    let x0 = a.x.min(b.x);
    let y0 = a.y.min(b.y);
    let x1 = (a.x + a.width).max(b.x + b.width);
    let y1 = (a.y + a.height).max(b.y + b.height);
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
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

/// 检查 `CacheNode` 子树是否全部为可安全扁平缓存的叶子原语（无嵌套变换/滤镜/矢量画布/动态光标）。
fn subtree_is_cacheable_row_chunk(graph: &SceneGraph, root: NodeId) -> bool {
    let mut stack = vec![root];
    while let Some(nid) = stack.pop() {
        let Some(node) = graph.node(nid) else {
            continue;
        };
        match node {
            SceneNode::Group(g) => stack.extend_from_slice(graph.children_of(g)),
            SceneNode::Quad(_)
            | SceneNode::Fringe(_)
            | SceneNode::Image(_)
            | SceneNode::GpuTexture(_)
            | SceneNode::GlyphRun(_)
            | SceneNode::NativeView(_) => {}
            _ => return false,
        }
    }
    true
}

/// 将 `CacheNode` 下的扁平叶节点子树编译为可跨帧复用的 `CompiledRowChunk`。
#[allow(clippy::too_many_arguments)]
fn compile_row_subtree_chunk(
    graph: &SceneGraph,
    child_id: NodeId,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &mut WgpuGlyphAtlas,
    scale_factor: f32,
    enable_subpixel: bool,
    face_id_cache: &mut FxHashMap<FaceId, CachedFaceFontIdentity>,
) -> CompiledRowChunk {
    let mut chunk = CompiledRowChunk::default();
    let mut stack = vec![child_id];
    let mut ordered = Vec::new();
    while let Some(nid) = stack.pop() {
        let Some(node) = graph.node(nid) else {
            continue;
        };
        if let SceneNode::Group(g) = node {
            let kids = graph.children_of(g);
            for &kid in kids.iter().rev() {
                stack.push(kid);
            }
        } else {
            ordered.push(nid);
        }
    }

    let mut saw_glyphs = false;
    for nid in ordered {
        let Some(node) = graph.node(nid) else {
            continue;
        };
        match node {
            SceneNode::Quad(q) => {
                if let Some(inst) = QuadInstance::from_primitive(q, 0.0, 0.0) {
                    if saw_glyphs {
                        chunk.deco_quads.push(inst);
                    } else {
                        chunk.bg_quads.push(inst);
                    }
                }
            }
            SceneNode::Fringe(fr) => {
                if let Some(bitmap) = graph.resources.fringe_bitmaps.get(&fr.bitmap_index) {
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
            }
            SceneNode::Image(im) => {
                chunk.images.push(*im);
            }
            SceneNode::GpuTexture(gt) => {
                let surface = match gt.source {
                    GpuTextureSource::ShaderSurface(id) => Some(ExternalSurfaceKey::ShaderSurface(id)),
                    GpuTextureSource::Video(id) => Some(ExternalSurfaceKey::Video(id)),
                    GpuTextureSource::WebViewTexture(id) => {
                        Some(ExternalSurfaceKey::WebViewTexture(id))
                    }
                    _ => None,
                };
                if let Some(surface) = surface {
                    chunk.external_textures.push(ExternalTexturePrimitive {
                        surface,
                        dst_rect: gt.dst_rect,
                        clip_rect: None,
                        opacity: gt.opacity,
                        fallback_bg: gt.fallback_bg,
                    });
                }
            }
            SceneNode::GlyphRun(gr) => {
                saw_glyphs = true;
                compile_glyph_slice_into_buckets(
                    &gr.glyphs,
                    &graph.resources.faces,
                    device,
                    queue,
                    atlas,
                    scale_factor,
                    enable_subpixel,
                    face_id_cache,
                    &mut chunk.glyph_buckets,
                );
            }
            _ => {}
        }
    }
    chunk
}

/// 将 `SceneGraph` 打包为有序 RenderPass 列表（含按需局部离屏子 Pass）的编译上下文。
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
    face_id_cache: FxHashMap<FaceId, CachedFaceFontIdentity>,
    sf: f32,
    device_scale: DeviceScale,
    enable_subpixel: bool,
    current_frame: u64,
    eviction_gen: u64,
    scale_bits: u32,
    cursor_visible: bool,
    animated_cursor: Option<AnimatedCursor>,
    record_compiled: bool,
    all_textured_verts: Vec<GlyphVertex>,
    pre_passes: Vec<CompiledPass>,
    pending_filled_cursors: Vec<(
        neomacs_display_protocol::frame_glyphs::WindowCursor,
        [u32; 4],
        f32,
    )>,
    emitted_glyph_batches: Vec<(GlyphMaterialKind, AnyAtlasEntry, Range<u32>)>,
    stats: SceneRenderStats,
}

impl<'a> GraphCompileCtx<'a> {
    fn walk_node(
        &mut self,
        node_id: NodeId,
        pass: &mut CompiledPass,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        let Some(node) = self.graph.node(node_id) else {
            return;
        };
        if opacity <= 0.001 {
            return;
        }
        match node {
            SceneNode::Group(g) => {
                let children = self.graph.children_of(g);
                for &child in children {
                    self.walk_node(child, pass, xf, scissor, opacity);
                }
            }
            SceneNode::Transform(t) => {
                let local = self.graph.transform(t.transform_id);
                let next_xf = xf.compose(local);
                self.walk_node(t.child, pass, next_xf, scissor, opacity);
            }
            SceneNode::Clip(c) => {
                let clip_rect = c.shape.bounding_rect();
                let mapped = xf.apply_rect(clip_rect);
                let Some(next_sc) =
                    rect_to_scissor(mapped, self.sf, pass.target_w, pass.target_h)
                        .and_then(|sc| intersect_scissor(scissor, sc))
                else {
                    return;
                };
                self.walk_node(c.child, pass, xf, next_sc, opacity);
            }
            SceneNode::Opacity(o) => match self.graph.offscreen_requirement(node_id) {
                OffscreenRequirement::Cull => {}
                OffscreenRequirement::None => {
                    self.walk_node(
                        o.child,
                        pass,
                        xf,
                        scissor,
                        opacity * o.alpha.clamp(0.0, 1.0),
                    );
                }
                OffscreenRequirement::LocalBbox(local_bbox) => {
                    self.emit_offscreen_subtree(
                        o.child,
                        local_bbox,
                        [1.0, 1.0, 1.0, (opacity * o.alpha).clamp(0.0, 1.0)],
                        pass,
                        xf,
                        scissor,
                    );
                }
            },
            SceneNode::Filter(f) => {
                let Some(mut local_bbox) = (if f.bounds.width > 0.0 && f.bounds.height > 0.0 {
                    Some(f.bounds)
                } else {
                    estimate_subtree_local_bbox(self.graph, f.child)
                }) else {
                    self.walk_node(f.child, pass, xf, scissor, opacity);
                    return;
                };
                let mut tint = [1.0, 1.0, 1.0, opacity];
                match f.kind {
                    FilterKind::GaussianBlur { radius_px }
                    | FilterKind::BackdropBlur { radius_px } => {
                        let pad = radius_px.clamp(0.0, 32.0);
                        local_bbox = Rect::new(
                            local_bbox.x - pad,
                            local_bbox.y - pad,
                            local_bbox.width + pad * 2.0,
                            local_bbox.height + pad * 2.0,
                        );
                    }
                    FilterKind::ColorMatrix(m) => {
                        tint = [
                            (m[0] + m[4]).clamp(0.0, 2.0),
                            (m[6] + m[9]).clamp(0.0, 2.0),
                            (m[12] + m[14]).clamp(0.0, 2.0),
                            ((m[18] + m[19]) * opacity).clamp(0.0, 1.0),
                        ];
                    }
                    FilterKind::ShaderPass(_) => {}
                }
                self.emit_offscreen_subtree(f.child, local_bbox, tint, pass, xf, scissor);
            }
            SceneNode::Cache(c) => {
                if subtree_is_cacheable_row_chunk(self.graph, c.child) {
                    self.stats.total_rows += 1;
                    let expected = CompiledRowKey {
                        content_hash: c.content_hash,
                        atlas_eviction_gen: self.eviction_gen,
                        scale_bits: self.scale_bits,
                        subpixel: self.enable_subpixel,
                    };
                    let hit = if let Some(cached) = self.sr.node_cache.get_mut(&c.key)
                        && cached.key == expected
                    {
                        cached.last_used_frame = self.current_frame;
                        true
                    } else {
                        false
                    };

                    if hit {
                        self.stats.cached_rows += 1;
                    } else {
                        self.stats.compiled_rows += 1;
                        if self.record_compiled
                            && let Some(row_id) = cache_key_to_row_id(c.key)
                        {
                            self.sr.last_compiled_rows.push(row_id);
                        }
                        let chunk = compile_row_subtree_chunk(
                            self.graph,
                            c.child,
                            self.device,
                            self.queue,
                            self.glyph_atlas,
                            self.sf,
                            self.enable_subpixel,
                            &mut self.face_id_cache,
                        );
                        let final_gen = self.glyph_atlas.eviction_generation();
                        self.sr.node_cache.insert(
                            c.key,
                            CachedCompiledRow {
                                key: CompiledRowKey {
                                    atlas_eviction_gen: final_gen,
                                    ..expected
                                },
                                chunk,
                                last_used_frame: self.current_frame,
                            },
                        );
                    }

                    if let Some(chunk) = self.sr.node_cache.get(&c.key).map(|e| e.chunk.clone()) {
                        self.emit_compiled_row_chunk(&chunk, pass, xf, scissor, opacity);
                    }
                } else {
                    self.walk_node(c.child, pass, xf, scissor, opacity);
                }
            }
            SceneNode::Quad(q) => {
                if let Some(inst) = QuadInstance::from_primitive(q, 0.0, 0.0) {
                    let start = self.sr.quad_scratch.len() as u32;
                    self.sr
                        .quad_scratch
                        .push(transform_quad(inst, xf, opacity));
                    let end = self.sr.quad_scratch.len() as u32;
                    pass.push_quad_range(scissor, start..end);
                }
            }
            SceneNode::Fringe(fr) => {
                if let Some(bitmap) = self.graph.resources.fringe_bitmaps.get(&fr.bitmap_index) {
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
                    let start = self.sr.quad_scratch.len() as u32;
                    for rect in fringe_bitmap_rects(place) {
                        if let Some(color) = fringe_ink_color(rect.ink, fr.fg, fr.bg) {
                            let inst = QuadInstance::solid(
                                rect.x,
                                rect.y,
                                rect.width,
                                rect.height,
                                color,
                            );
                            self.sr
                                .quad_scratch
                                .push(transform_quad(inst, xf, opacity));
                        }
                    }
                    let end = self.sr.quad_scratch.len() as u32;
                    pass.push_quad_range(scissor, start..end);
                }
            }
            SceneNode::GlyphRun(gr) => {
                let mut buckets: Vec<RowGlyphBucket> = Vec::new();
                compile_glyph_slice_into_buckets(
                    &gr.glyphs,
                    &self.graph.resources.faces,
                    self.device,
                    self.queue,
                    self.glyph_atlas,
                    self.sf,
                    self.enable_subpixel,
                    &mut self.face_id_cache,
                    &mut buckets,
                );
                self.emit_glyph_buckets(&buckets, pass, xf, scissor, opacity);
            }
            SceneNode::Image(im) => {
                self.emit_image_primitive(im, pass, xf, scissor, opacity);
            }
            SceneNode::GpuTexture(gt) => {
                self.emit_gpu_texture(
                    gt.source,
                    gt.dst_rect,
                    None,
                    gt.uv_rect,
                    gt.fallback_bg,
                    pass,
                    xf,
                    scissor,
                    opacity * gt.opacity.clamp(0.0, 1.0),
                );
            }
            SceneNode::Canvas(cv) => {
                if let Some(key) = self.sr.canvas_cache.ensure_and_key(
                    self.device,
                    self.queue,
                    self.image_bind_group_layout,
                    self.image_sampler,
                    cv,
                    self.sf,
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
            SceneNode::NativeView(_) => {
                // OS 原生子视图摆放列表已在 Stage 1 开头经 `graph.resolve_native_views()` 精确解析。
            }
            SceneNode::Cursor(c) => {
                if !self.cursor_visible {
                    return;
                }
                let (cx, cy, cw, ch) = if c.active
                    && let Some(anim) = self.animated_cursor.as_ref()
                    && anim.window_id == c.window_id
                {
                    (anim.x, anim.y, anim.width.max(1.0), anim.height.max(1.0))
                } else {
                    (c.x, c.y, c.width, c.height)
                };
                let start = self.sr.quad_scratch.len() as u32;
                let mut push_cursor_quad = |x: f32, y: f32, w: f32, h: f32| {
                    let inst = QuadInstance::solid(x, y, w, h, c.color);
                    self.sr
                        .quad_scratch
                        .push(transform_quad(inst, xf, opacity));
                };
                match c.style {
                    CursorStyle::FilledBox => {
                        push_cursor_quad(cx, cy, cw, ch);
                        self.pending_filled_cursors
                            .push((c.clone(), scissor, opacity));
                    }
                    CursorStyle::Bar(bw) => {
                        let w = CursorStyle::bar_paint_width(bw, cw);
                        push_cursor_quad(cx, cy, w, ch);
                    }
                    CursorStyle::Hbar(hh) => {
                        let w = CursorStyle::hbar_paint_width(cw);
                        push_cursor_quad(cx, cy + ch - hh, w, hh);
                    }
                    CursorStyle::Hollow => {
                        push_cursor_quad(cx, cy, cw, 1.0);
                        push_cursor_quad(cx, cy + ch - 1.0, cw, 1.0);
                        push_cursor_quad(cx, cy, 1.0, ch);
                        push_cursor_quad(cx + cw - 1.0, cy, 1.0, ch);
                    }
                }
                let end = self.sr.quad_scratch.len() as u32;
                pass.push_quad_range(scissor, start..end);
            }
        }
    }

    fn emit_offscreen_subtree(
        &mut self,
        child_id: NodeId,
        local_bbox: Rect,
        tint: [f32; 4],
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
        let tex_logical_w = tex_w as f32 / self.sf;
        let tex_logical_h = tex_h as f32 / self.sf;

        let mut sub_pass =
            CompiledPass::new(Some(slot_idx), tex_logical_w, tex_logical_h, tex_w, tex_h);
        let sub_xf = Transform2D::translate(-bx0, -by0).compose(xf);
        let sub_scissor = [0, 0, req_w_px.min(tex_w), req_h_px.min(tex_h)];
        self.walk_node(child_id, &mut sub_pass, sub_xf, sub_scissor, 1.0);
        self.pre_passes.push(sub_pass);

        let u_max = (bw / tex_logical_w).clamp(0.0, 1.0);
        let v_max = (bh / tex_logical_h).clamp(0.0, 1.0);
        let start = self.all_textured_verts.len() as u32;
        let verts = textured_quad_vertices_tinted(bx0, by0, bw, bh, 0.0, u_max, 0.0, v_max, tint);
        self.all_textured_verts.extend_from_slice(&verts);
        let end = self.all_textured_verts.len() as u32;
        parent_pass.ops.push(DrawOp::OffscreenBlit {
            scissor,
            slot_idx,
            vert_range: start..end,
        });
    }

    fn emit_compiled_row_chunk(
        &mut self,
        chunk: &CompiledRowChunk,
        pass: &mut CompiledPass,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        if !chunk.bg_quads.is_empty() {
            let start = self.sr.quad_scratch.len() as u32;
            for &q in &chunk.bg_quads {
                self.sr.quad_scratch.push(transform_quad(q, xf, opacity));
            }
            let end = self.sr.quad_scratch.len() as u32;
            pass.push_quad_range(scissor, start..end);
        }
        if !chunk.border_quads.is_empty() {
            let start = self.sr.quad_scratch.len() as u32;
            for &q in &chunk.border_quads {
                self.sr.quad_scratch.push(transform_quad(q, xf, opacity));
            }
            let end = self.sr.quad_scratch.len() as u32;
            pass.push_quad_range(scissor, start..end);
        }
        for img in &chunk.images {
            self.emit_image_primitive(img, pass, xf, scissor, opacity);
        }
        for ext in &chunk.external_textures {
            self.emit_gpu_texture(
                GpuTextureSource::from(ext.surface),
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
        self.emit_glyph_buckets(&chunk.glyph_buckets, pass, xf, scissor, opacity);
        if !chunk.deco_quads.is_empty() {
            let start = self.sr.quad_scratch.len() as u32;
            for &q in &chunk.deco_quads {
                self.sr.quad_scratch.push(transform_quad(q, xf, opacity));
            }
            let end = self.sr.quad_scratch.len() as u32;
            pass.push_quad_range(scissor, start..end);
        }
    }

    fn emit_glyph_buckets(
        &mut self,
        buckets: &[RowGlyphBucket],
        pass: &mut CompiledPass,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        for bucket in buckets {
            if bucket.instances.is_empty() {
                continue;
            }
            let start = self.sr.glyph_scratch.len() as u32;
            for &gi in &bucket.instances {
                self.sr
                    .glyph_scratch
                    .push(transform_glyph(gi, xf, opacity));
            }
            self.sr
                .glyph_slot_scratch
                .extend_from_slice(&bucket.slot_ids);
            let end = self.sr.glyph_scratch.len() as u32;
            let range = start..end;
            self.emitted_glyph_batches
                .push((bucket.material, bucket.sample_entry, range.clone()));
            pass.push_glyph_range(scissor, bucket.material, bucket.sample_entry, range);
        }
    }

    fn emit_image_primitive(
        &mut self,
        img: &neomacs_display_protocol::scene_ir::ImagePrimitive,
        pass: &mut CompiledPass,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
        if matches!(img.presentation, ImageGlyphPresentation::FailedPlaceholder) {
            let r = img.dst_rect;
            let col = Color::WHITE;
            let start = self.sr.quad_scratch.len() as u32;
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
                    self.sr
                        .quad_scratch
                        .push(transform_quad(inst, xf, opacity));
                }
            }
            let end = self.sr.quad_scratch.len() as u32;
            pass.push_quad_range(scissor, start..end);
            return;
        }

        let Some(cached) = self.caches.image.get(img.image_id) else {
            return;
        };
        let draw = inline_image_rect(
            xf.apply_rect(img.dst_rect),
            img.source_rect,
            cached.metadata.as_ref().map(|m| m.layout),
            cached.raster,
            self.device_scale,
        );
        let mapped_clip = img.clip_rect.map(|r| xf.apply_rect(r));
        let Some(clipped) = clipped_media_rect(
            draw.x,
            draw.y,
            draw.width,
            draw.height,
            mapped_clip.as_ref(),
        ) else {
            return;
        };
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
    fn emit_gpu_texture(
        &mut self,
        source: GpuTextureSource,
        dst_rect: Rect,
        clip_rect: Option<Rect>,
        uv_rect: Rect,
        fallback_bg: Color,
        pass: &mut CompiledPass,
        xf: Transform2D,
        scissor: [u32; 4],
        opacity: f32,
    ) {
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
            GpuTextureSource::ShaderSurface(surface_id) => {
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
            GpuTextureSource::WebViewTexture(webview_id) => {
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
            let inst = QuadInstance::solid(
                clipped.draw_x,
                clipped.draw_y,
                clipped.draw_width,
                clipped.draw_height,
                fallback_bg,
            );
            self.sr
                .quad_scratch
                .push(transform_quad(inst, Transform2D::IDENTITY, opacity));
            let end = self.sr.quad_scratch.len() as u32;
            pass.push_quad_range(scissor, start..end);
        }
    }

    fn append_cursor_inverse_glyphs(&mut self, main_pass: &mut CompiledPass) {
        if self.pending_filled_cursors.is_empty() {
            return;
        }
        let cursors = std::mem::take(&mut self.pending_filled_cursors);
        let batches = std::mem::take(&mut self.emitted_glyph_batches);
        for (material, entry, range) in batches {
            for (c, scissor, opacity) in &cursors {
                let inv_start = self.sr.glyph_scratch.len() as u32;
                for idx in range.start as usize..range.end as usize {
                    let slot = self.sr.glyph_slot_scratch[idx];
                    if slot == c.slot_id {
                        let mut inv = self.sr.glyph_scratch[idx];
                        if material != GlyphMaterialKind::ColorRgba {
                            inv.fg_color = coverage_foreground_color(c.cursor_fg, *opacity);
                            inv.bg_color = coverage_background_color(c.color);
                        }
                        self.sr.glyph_scratch.push(inv);
                        self.sr.glyph_slot_scratch.push(slot);
                    }
                }
                let inv_end = self.sr.glyph_scratch.len() as u32;
                if inv_end > inv_start {
                    main_pass.push_glyph_range(*scissor, material, entry, inv_start..inv_end);
                }
            }
        }
    }
}

impl WgpuRenderer {
    /// 将整棵 15 节点 `SceneGraph` 录制进调用方提供的单个 `wgpu::CommandEncoder`（零内部 `queue.submit`）。
    #[allow(clippy::too_many_arguments)]
    pub fn encode_scene_graph(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        graph: &SceneGraph,
        glyph_atlas: &mut WgpuGlyphAtlas,
        present_mapping: PresentMapping,
        cursor_visible: bool,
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
            self.scene_renderer = Some(SceneRendererState::new(
                &self.device,
                self.surface_format,
                uniform_layout,
                &self.glyph_bind_group_layout,
            ));
        }

        glyph_atlas.advance_generation();
        let font_bindings = neomacs_display_protocol::font::FrameFontBindings {
            catalog_generation: graph.font_catalog_generation,
            desktop_font_render_options: graph.desktop_font_render_options,
            faces: &graph.resources.faces,
            fonts: &graph.resources.fonts,
            char_fonts: &graph.resources.char_fonts,
            shaped_clusters: &graph.resources.shaped_clusters,
        };
        glyph_atlas.set_current_frame_fonts(font_bindings);

        let timing_on = neomacs_display_protocol::slow_frame_trace::is_enabled();
        let record_compiled = neomacs_display_protocol::render_debug::overlay_enabled();
        let compile_t0 = timing_on.then(std::time::Instant::now);

        let eviction_gen = glyph_atlas.eviction_generation();
        let scale_bits = sf.to_bits();
        let device_scale = DeviceScale::new(sf).unwrap_or(DeviceScale::ONE);

        glyph_atlas.begin_upload_batch();

        let (current_frame, pre_passes, main_pass, all_textured_verts, mut stats) = {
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
                face_id_cache: FxHashMap::default(),
                sf,
                device_scale,
                enable_subpixel,
                current_frame,
                eviction_gen,
                scale_bits,
                cursor_visible,
                animated_cursor,
                record_compiled,
                all_textured_verts: Vec::new(),
                pre_passes: Vec::new(),
                pending_filled_cursors: Vec::new(),
                emitted_glyph_batches: Vec::new(),
                stats: SceneRenderStats {
                    native_views_synced,
                    ..SceneRenderStats::default()
                },
            };

            ctx.walk_node(
                graph.root,
                &mut main_pass,
                Transform2D::IDENTITY,
                [0, 0, target_w, target_h],
                1.0,
            );
            ctx.append_cursor_inverse_glyphs(&mut main_pass);

            (
                current_frame,
                ctx.pre_passes,
                main_pass,
                ctx.all_textured_verts,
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
        if let Some(t0) = pack_t0 {
            stats.pack_upload_us = t0.elapsed().as_micros() as u64;
        }

        let encode_t0 = timing_on.then(std::time::Instant::now);
        {
            let sr = self.scene_renderer.as_ref().unwrap();

            let mut record_pass = |compiled: &CompiledPass,
                                   view: &wgpu::TextureView,
                                   uniform_binding: &wgpu::BindGroup,
                                   load_op: wgpu::LoadOp<wgpu::Color>,
                                   transparent_bg: bool| {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(if compiled.offscreen_slot.is_some() {
                        "SceneGraph Local Offscreen Pass"
                    } else {
                        "SceneGraph Main Pass"
                    }),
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

                for op in &compiled.ops {
                    match op {
                        DrawOp::Quads { scissor, range } => {
                            if !has_quads {
                                continue;
                            }
                            if let Some(slice) = sr.quad_buf.slice(quad_bytes) {
                                set_sc(&mut pass, *scissor);
                                pass.set_pipeline(&sr.pipelines.quad);
                                pass.set_bind_group(0, uniform_binding, &[]);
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
                    }
                }
            };

            for (sub, uniform) in pre_passes.iter().zip(pass_uniforms.iter()) {
                if let Some(slot_idx) = sub.offscreen_slot
                    && let Some(slot) = sr.offscreen_pool.slot(slot_idx)
                {
                    record_pass(
                        sub,
                        &slot.view,
                        uniform.binding(),
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        true,
                    );
                }
            }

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
            record_pass(
                &main_pass,
                target_view,
                main_uniform.binding(),
                main_load,
                graph.background_alpha < 1.0,
            );
        }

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
    fn transform_quad_applies_translation_scale_and_opacity() {
        let q = QuadInstance::solid(10.0, 20.0, 30.0, 40.0, Color::new(1.0, 0.5, 0.2, 0.8));
        let xf = Transform2D::translate(5.0, 6.0).compose(Transform2D::scale(2.0, 2.0));
        let out = transform_quad(q, xf, 0.5);
        assert_eq!(out.bounds, [25.0, 46.0, 60.0, 80.0]);
        assert!((out.fill_color[3] - 0.4).abs() < 1e-5);
    }
}
