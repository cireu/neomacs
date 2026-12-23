//! 零 WGPU 依赖的纯 CPU SIMD Scene Graph IR v3 渲染器（`SceneCpuRenderer`）。
//!
//! 架构特征：
//! - **严格消费同一套 Scene Graph IR v3（5 容器 + 7 叶子 + 帧级 `cursor_info`）**；
//! - **SIMD 全链路加速**：`tiny-skia 0.12`（SSE2/AVX2/NEON）负责矩形/圆角/渐变/裁切/图片/Canvas，
//!   `wide::f32x4` + `rayon` 负责字形覆盖率混合与局部高斯模糊；
//! - **`CacheNode(Arc<SubScene>)` 脏块像素缓存**：纯平移下未变行 O(1) `Pixmap` blit 复用，
//!   即使关闭缓存直接展开 `SubScene` 也产出完全一致像素；
//! - **真实 `BackdropNode` 毛玻璃**：直接回读主 `Pixmap` 局部区域 → SIMD 3-pass 可分离模糊 → 按形状裁切回写；
//! - **零 WGPU / 零显卡依赖**：可在任何无 GPU 容器、SSH 服务器或 CI 环境中产出清晰中英文 PNG。

use crate::glyph_cache::CpuGlyphCache;
use crate::quad_raster::{
    build_clip_mask, draw_decoration_node, draw_quad_node, rasterize_canvas_node,
    to_skia_transform,
};
use crate::simd_ops::{
    apply_color_matrix_simd, blend_alpha_mask_span_simd, blend_color_rgba_span_simd,
    color_to_skia, color_to_srgb_f32, separable_box_blur_simd,
};
use neomacs_display_protocol::scene_graph::{
    BackdropFilter, BackdropNode, BlendMode, CacheKey, CanvasId, FilterOp, NodeId,
    OffscreenRequirement, ResourceScopeId, SceneGraph, SceneNode, SubScene, TextureFilter,
    TextureNode, TextureRepeat, TextureSource, Transform2D,
};
use neomacs_display_protocol::scene_ir::SceneTextGlyph;
use neomacs_display_protocol::types::{AnimatedCursor, Color, ImageId, Rect};
use neovm_valloc::{AssetBytes, AssetHeap, AssetMemoryClass};
use quick_cache::unsync::{Cache as UnsyncCache, DefaultLifecycle};
use quick_cache::{OptionsBuilder, Weighter};
use rustc_hash::{FxBuildHasher, FxHashMap};
use std::path::Path;
use std::sync::Arc;
use tiny_skia::{
    BlendMode as SkBlendMode, FilterQuality, Mask, Paint, Pixmap, PixmapMut, PixmapPaint,
    PixmapRef, Rect as SkRect, Transform as SkTransform,
};

/// 单帧 CPU 渲染统计。
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuRenderStats {
    pub total_rows: u32,
    pub cached_rows: u32,
    pub compiled_rows: u32,
    pub drawn_quads: u32,
    pub drawn_decorations: u32,
    pub drawn_glyphs: u32,
    pub backdrop_passes: u32,
    pub offscreen_passes: u32,
    pub frame_us: u64,
}

const DEFAULT_CPU_IMAGE_BUDGET_BYTES: usize = 64 * 1024 * 1024;
const MAX_CPU_SVG_RASTER_DIM: u32 = 4096;

enum CpuImagePixels {
    Asset(Arc<AssetBytes>),
    Heap(Arc<[u8]>),
}

impl CpuImagePixels {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Asset(bytes) => bytes.as_slice(),
            Self::Heap(bytes) => bytes,
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

struct CpuStoredImage {
    width: u32,
    height: u32,
    premultiplied_rgba: CpuImagePixels,
}

impl CpuStoredImage {
    fn pixmap_ref(&self) -> Option<PixmapRef<'_>> {
        PixmapRef::from_bytes(self.premultiplied_rgba.as_slice(), self.width, self.height)
    }

    fn memory_bytes(&self) -> usize {
        self.premultiplied_rgba.len()
    }
}

#[derive(Clone, Default)]
struct CpuImageWeighter;

impl Weighter<ImageId, CpuStoredImage> for CpuImageWeighter {
    #[inline]
    fn weight(&self, _key: &ImageId, val: &CpuStoredImage) -> u64 {
        val.memory_bytes() as u64
    }
}

type CpuImageCache = UnsyncCache<
    ImageId,
    CpuStoredImage,
    CpuImageWeighter,
    FxBuildHasher,
    DefaultLifecycle<ImageId, CpuStoredImage>,
>;

/// CPU 端内存图像表（已解码的预乘 sRGB 像素直接托管于 `neovm-valloc` 域 4 `AssetHeap::ImageDecoded`，
/// 绘制时以零拷贝 `tiny_skia::PixmapRef` 采样，由 `quick_cache` S3-FIFO 按字节预算治理）。
pub struct CpuImageStore {
    heap: Arc<AssetHeap>,
    images: CpuImageCache,
    max_bytes: usize,
}

impl Default for CpuImageStore {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuImageStore {
    pub fn new() -> Self {
        Self::with_heap_and_budget(
            Arc::clone(AssetHeap::global_arc()),
            DEFAULT_CPU_IMAGE_BUDGET_BYTES,
        )
    }

    #[must_use]
    pub fn with_heap_and_budget(heap: Arc<AssetHeap>, max_bytes: usize) -> Self {
        let estimated_items = (max_bytes / (64 * 1024)).clamp(16, 4096);
        let options = OptionsBuilder::new()
            .estimated_items_capacity(estimated_items)
            .weight_capacity(max_bytes as u64)
            // 允许单张体积达到 100% 预算且采用 CLOCK/Second-Chance 淘汰，
            // 避免接近预算的大图被 overweight 拒收或冷启动顺序插入时误驱逐最新图像。
            .hot_allocation(1.0)
            .build()
            .expect("valid CPU image cache options");
        Self {
            heap,
            images: UnsyncCache::with_options(
                options,
                CpuImageWeighter,
                FxBuildHasher::default(),
                DefaultLifecycle::default(),
            ),
            max_bytes,
        }
    }

    #[inline]
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.images.weight() as usize
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.images.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    fn insert_premultiplied(&mut self, id: ImageId, width: u32, height: u32, pixels: CpuImagePixels) -> bool {
        let expected = match (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
        {
            Some(n) if n > 0 && pixels.len() == n => n,
            _ => return false,
        };
        if self.max_bytes == 0 || expected > self.max_bytes {
            return false;
        }
        let prev_weight = self.images.weight();
        self.images.insert(
            id,
            CpuStoredImage {
                width,
                height,
                premultiplied_rgba: pixels,
            },
        );
        // 若插入触发了旧图像淘汰，顺带触发 AssetHeap 空闲回收。
        if prev_weight.saturating_add(expected as u64) > self.max_bytes as u64 {
            let _ = self.heap.scavenge_idle();
        }
        true
    }

    /// 登记一张非预乘 RGBA8 图像（直接写入 `AssetHeap::ImageDecoded` 并转为预乘 sRGB，零额外 `Pixmap` 拷贝）。
    pub fn insert_rgba8(&mut self, id: ImageId, width: u32, height: u32, rgba: &[u8]) -> bool {
        let Some(byte_len) = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
        else {
            return false;
        };
        if width == 0 || height == 0 || rgba.len() < byte_len {
            return false;
        }
        let pixels = match self
            .heap
            .alloc_bytes_mut(byte_len, AssetMemoryClass::ImageDecoded)
        {
            Ok(mut buf) => {
                premultiply_rgba_into(buf.as_mut_slice(), &rgba[..byte_len]);
                CpuImagePixels::Asset(Arc::new(buf.freeze()))
            }
            Err(_) => {
                let mut fallback = vec![0u8; byte_len];
                premultiply_rgba_into(&mut fallback, &rgba[..byte_len]);
                CpuImagePixels::Heap(fallback.into())
            }
        };
        self.insert_premultiplied(id, width, height, pixels)
    }

    /// 从磁盘或内存字节流解码 PNG/JPEG/WebP/GIF 或 SVG 矢量图并直接写入域 4 `AssetHeap`。
    pub fn insert_encoded_bytes(&mut self, id: ImageId, bytes: &[u8]) -> bool {
        if let Some((width, height, pixels)) =
            decode_raster_premultiplied_into_asset_heap(&self.heap, bytes)
        {
            return self.insert_premultiplied(id, width, height, pixels);
        }
        // 回退解码 SVG / SVGZ：经 `PixmapMut::from_bytes` 直接原地光栅化进 `AssetBytesMut`，零二次拷贝。
        if let Some((width, height, pixels)) = decode_svg_into_asset_heap(&self.heap, bytes) {
            return self.insert_premultiplied(id, width, height, pixels);
        }
        false
    }

    pub fn remove(&mut self, id: ImageId) {
        self.images.remove(&id);
    }

    pub fn clear(&mut self) {
        self.images.clear();
        let _ = self.heap.scavenge_idle();
    }

    /// 非临界内存压力释放：按 S3-FIFO 收缩至预算一半并空闲回收 `AssetHeap`。
    pub fn release_noncritical(&mut self) {
        let half = self.max_bytes / 2;
        if half == 0 {
            self.images.clear();
        } else {
            self.images.set_capacity(half as u64);
            self.images.set_capacity(self.max_bytes as u64);
        }
        let _ = self.heap.scavenge_idle();
    }

    /// 临界内存压力释放：清空全部 CPU 解码图像并激进归还物理页。
    pub fn release_critical(&mut self) {
        self.images.clear();
        let _ = self.heap.scavenge_aggressive();
    }

    /// 零拷贝获取只读 `PixmapRef`，直接采样域 4 `AssetHeap` 像素，并在 `&self` 上自动刷新 S3-FIFO 访问热度。
    pub fn get(&self, id: ImageId) -> Option<PixmapRef<'_>> {
        self.images.get(&id).and_then(CpuStoredImage::pixmap_ref)
    }
}

fn premultiply_rgba_into(dst_buf: &mut [u8], src_buf: &[u8]) {
    for (dst, src) in dst_buf.chunks_exact_mut(4).zip(src_buf.chunks_exact(4)) {
        let a = src[3] as u16;
        if a == 255 {
            dst.copy_from_slice(src);
        } else if a == 0 {
            dst.fill(0);
        } else {
            dst[0] = ((src[0] as u16 * a + 127) / 255) as u8;
            dst[1] = ((src[1] as u16 * a + 127) / 255) as u8;
            dst[2] = ((src[2] as u16 * a + 127) / 255) as u8;
            dst[3] = src[3];
        }
    }
}

fn decode_raster_premultiplied_into_asset_heap(
    heap: &Arc<AssetHeap>,
    bytes: &[u8],
) -> Option<(u32, u32, CpuImagePixels)> {
    use image::{ColorType, DynamicImage, ImageDecoder};

    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    let decoder = reader.into_decoder().ok()?;
    let (w, h) = decoder.dimensions();
    let pixel_count = (w as usize).checked_mul(h as usize)?;
    let rgba_len = pixel_count.checked_mul(4)?;
    if w == 0 || h == 0 {
        return None;
    }

    match decoder.color_type() {
        ColorType::Rgba8 if decoder.total_bytes() == rgba_len as u64 => {
            if let Ok(mut buf) = heap.alloc_bytes_mut(rgba_len, AssetMemoryClass::ImageDecoded) {
                decoder.read_image(buf.as_mut_slice()).ok()?;
                premultiply_rgba_in_place(buf.as_mut_slice());
                return Some((w, h, CpuImagePixels::Asset(Arc::new(buf.freeze()))));
            }
        }
        ColorType::Rgb8
            if pixel_count
                .checked_mul(3)
                .is_some_and(|rgb_len| decoder.total_bytes() == rgb_len as u64) =>
        {
            if let Ok(mut buf) = heap.alloc_bytes_mut(rgba_len, AssetMemoryClass::ImageDecoded) {
                let slice = buf.as_mut_slice();
                decoder.read_image(&mut slice[pixel_count..rgba_len]).ok()?;
                // 全不透明 RGB8（a = 255）预乘恒等，正向无重叠扩充即可，单次分配零拷贝。
                for i in 0..pixel_count {
                    let src = pixel_count + i * 3;
                    let r = slice[src];
                    let g = slice[src + 1];
                    let b = slice[src + 2];
                    let dst = i * 4;
                    slice[dst] = r;
                    slice[dst + 1] = g;
                    slice[dst + 2] = b;
                    slice[dst + 3] = 255;
                }
                return Some((w, h, CpuImagePixels::Asset(Arc::new(buf.freeze()))));
            }
        }
        _ => {}
    }

    let rgba = DynamicImage::from_decoder(decoder).ok()?.to_rgba8();
    let (rw, rh) = rgba.dimensions();
    let raw = rgba.into_raw();
    let byte_len = raw.len();
    let pixels = match heap.alloc_bytes_mut(byte_len, AssetMemoryClass::ImageDecoded) {
        Ok(mut buf) => {
            premultiply_rgba_into(buf.as_mut_slice(), &raw);
            CpuImagePixels::Asset(Arc::new(buf.freeze()))
        }
        Err(_) => {
            let mut fallback = raw;
            premultiply_rgba_in_place(&mut fallback);
            CpuImagePixels::Heap(fallback.into())
        }
    };
    Some((rw, rh, pixels))
}

fn premultiply_rgba_in_place(buf: &mut [u8]) {
    for px in buf.chunks_exact_mut(4) {
        let a = px[3] as u16;
        if a == 255 {
            continue;
        }
        if a == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        } else {
            px[0] = ((px[0] as u16 * a + 127) / 255) as u8;
            px[1] = ((px[1] as u16 * a + 127) / 255) as u8;
            px[2] = ((px[2] as u16 * a + 127) / 255) as u8;
        }
    }
}

fn decode_svg_into_asset_heap(
    heap: &Arc<AssetHeap>,
    bytes: &[u8],
) -> Option<(u32, u32, CpuImagePixels)> {
    let opts = resvg::usvg::Options::default();
    let tree = resvg::usvg::Tree::from_data(bytes, &opts).ok()?;
    let size = tree.size();
    let w = size.width().ceil().clamp(1.0, MAX_CPU_SVG_RASTER_DIM as f32) as u32;
    let h = size.height().ceil().clamp(1.0, MAX_CPU_SVG_RASTER_DIM as f32) as u32;
    let byte_len = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
    let sx = w as f32 / size.width().max(f32::EPSILON);
    let sy = h as f32 / size.height().max(f32::EPSILON);
    let xf = SkTransform::from_scale(sx, sy);

    if let Ok(mut buf) = heap.alloc_bytes_mut(byte_len, AssetMemoryClass::ImageDecoded) {
        buf.as_mut_slice().fill(0);
        let mut pixmap = PixmapMut::from_bytes(buf.as_mut_slice(), w, h)?;
        resvg::render(&tree, xf, &mut pixmap);
        return Some((w, h, CpuImagePixels::Asset(Arc::new(buf.freeze()))));
    }
    let mut pixmap = Pixmap::new(w, h)?;
    resvg::render(&tree, xf, &mut pixmap.as_mut());
    Some((w, h, CpuImagePixels::Heap(pixmap.take().into())))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CpuRowCacheKey {
    content_hash: u64,
    scale_bits: u32,
    width_px: u32,
    height_px: u32,
}

struct CachedCpuRowPixmap {
    key: CpuRowCacheKey,
    pixmap: Pixmap,
    last_used_frame: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CpuCanvasCacheKey {
    canvas_id: CanvasId,
    content_hash: u64,
    scale_bits: u32,
    width_px: u32,
    height_px: u32,
}

struct CachedCpuCanvas {
    pixmap: Pixmap,
    last_used_frame: u64,
}

/// 零 WGPU 依赖的纯 CPU SIMD Scene Graph IR v3 渲染器。
pub struct SceneCpuRenderer {
    logical_width: u32,
    logical_height: u32,
    scale_factor: f32,
    target: Pixmap,
    glyph_cache: CpuGlyphCache,
    row_cache: FxHashMap<CacheKey, CachedCpuRowPixmap>,
    canvas_cache: FxHashMap<CpuCanvasCacheKey, CachedCpuCanvas>,
    pub images: CpuImageStore,
    frame_seq: u64,
    pub last_stats: CpuRenderStats,
    /// 测试开关：可强制禁用 `CacheNode` 像素缓存以验证“忽略缓存必须画出一致结果”的 IR 契约。
    pub enable_row_cache: bool,
}

impl SceneCpuRenderer {
    pub fn new(logical_width: u32, logical_height: u32, scale_factor: f32) -> Self {
        let lw = logical_width.max(1);
        let lh = logical_height.max(1);
        let sf = scale_factor.clamp(0.25, 8.0);
        let pw = ((lw as f32 * sf).round() as u32).clamp(1, 8192);
        let ph = ((lh as f32 * sf).round() as u32).clamp(1, 8192);
        let target = Pixmap::new(pw, ph).expect("allocate CPU target pixmap");
        Self {
            logical_width: lw,
            logical_height: lh,
            scale_factor: sf,
            target,
            glyph_cache: CpuGlyphCache::new(),
            row_cache: FxHashMap::default(),
            canvas_cache: FxHashMap::default(),
            images: CpuImageStore::new(),
            frame_seq: 0,
            last_stats: CpuRenderStats::default(),
            enable_row_cache: true,
        }
    }

    pub fn resize(&mut self, logical_width: u32, logical_height: u32, scale_factor: f32) {
        let lw = logical_width.max(1);
        let lh = logical_height.max(1);
        let sf = scale_factor.clamp(0.25, 8.0);
        let pw = ((lw as f32 * sf).round() as u32).clamp(1, 8192);
        let ph = ((lh as f32 * sf).round() as u32).clamp(1, 8192);
        if self.target.width() != pw || self.target.height() != ph || (self.scale_factor - sf).abs() > 1e-4 {
            if let Some(pm) = Pixmap::new(pw, ph) {
                self.target = pm;
            }
            if (self.scale_factor - sf).abs() > 1e-4 {
                self.row_cache.clear();
            }
        }
        self.logical_width = lw;
        self.logical_height = lh;
        self.scale_factor = sf;
    }

    /// 非临界内存压力释放（Tier 1）：收缩 CPU 解码图像表、清扫冷字形与陈旧行/画布位图。
    pub fn release_noncritical(&mut self) {
        self.images.release_noncritical();
        self.glyph_cache.release_noncritical(self.frame_seq);
        let frame_seq = self.frame_seq;
        self.row_cache
            .retain(|_, v| frame_seq.saturating_sub(v.last_used_frame) <= 30);
        self.canvas_cache
            .retain(|_, v| frame_seq.saturating_sub(v.last_used_frame) <= 30);
    }

    /// 临界内存压力释放（Tier 2）：清空全部 CPU 图像、字形、行与画布像素缓存。
    pub fn release_critical(&mut self) {
        self.images.release_critical();
        self.glyph_cache.release_critical();
        self.row_cache.clear();
        self.canvas_cache.clear();
    }

    #[inline]
    pub fn width_px(&self) -> u32 {
        self.target.width()
    }

    #[inline]
    pub fn height_px(&self) -> u32 {
        self.target.height()
    }

    /// 返回当前帧内部预乘 sRGB RGBA8 像素引用。
    #[inline]
    pub fn pixmap(&self) -> &Pixmap {
        &self.target
    }

    /// 导出标准非预乘 sRGB RGBA8 字节数组（与 WGPU 读回 PNG 像素格式完全一致）。
    pub fn to_unpremultiplied_rgba8(&self) -> Vec<u8> {
        let src = self.target.data();
        let mut out = vec![0u8; src.len()];
        for (dst, px) in out.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let a = px[3];
            if a == 0 {
                dst.copy_from_slice(&[0, 0, 0, 0]);
            } else if a == 255 {
                dst.copy_from_slice(px);
            } else {
                let af = 255.0 / a as f32;
                dst[0] = ((px[0] as f32 * af).min(255.0) + 0.5) as u8;
                dst[1] = ((px[1] as f32 * af).min(255.0) + 0.5) as u8;
                dst[2] = ((px[2] as f32 * af).min(255.0) + 0.5) as u8;
                dst[3] = a;
            }
        }
        out
    }

    /// 将当前帧画布保存为标准 RGBA8 PNG 文件。
    pub fn save_png(&self, path: &Path) -> Result<(), String> {
        let rgba = self.to_unpremultiplied_rgba8();
        let file = std::fs::File::create(path)
            .map_err(|e| format!("failed to create CPU PNG {}: {e}", path.display()))?;
        let w = std::io::BufWriter::new(file);
        let mut encoder = png::Encoder::new(w, self.target.width(), self.target.height());
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| format!("failed to write CPU PNG header: {e}"))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| format!("failed to write CPU PNG pixels: {e}"))
    }

    /// 消费一帧 Scene Graph IR v3，将全部 5 容器 + 7 叶子光栅化到内部 `Pixmap`。
    pub fn render_scene_graph(
        &mut self,
        graph: &SceneGraph,
        animated_cursor: Option<&AnimatedCursor>,
    ) -> CpuRenderStats {
        let t0 = std::time::Instant::now();
        self.frame_seq = self.frame_seq.wrapping_add(1);
        let frame_seq = self.frame_seq;

        // 按帧尺寸自动同步画布
        let req_lw = (graph.size_px.width.round() as u32).max(1);
        let req_lh = (graph.size_px.height.round() as u32).max(1);
        if req_lw != self.logical_width || req_lh != self.logical_height {
            self.resize(req_lw, req_lh, self.scale_factor);
        }

        // 清屏为帧背景色（线性转 sRGB）
        self.target
            .fill(color_to_skia(graph.background, graph.background_alpha));

        // 准备动画光标覆写后的变换表
        let mut anim_override: FxHashMap<u32, Transform2D> = FxHashMap::default();
        if let Some(anim) = animated_cursor {
            for info in &graph.cursor_info {
                if info.active && info.window_id == anim.window_id {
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
                    anim_override.insert(
                        info.transform_id.0,
                        Transform2D {
                            m: [sx, 0.0, 0.0, sy],
                            offset: [anim.x, anim.y],
                            _pad: [0.0, 0.0],
                        },
                    );
                }
            }
        }

        let mut stats = CpuRenderStats::default();
        let mut target = std::mem::replace(&mut self.target, Pixmap::new(1, 1).unwrap());
        let sf = self.scale_factor;
        let full_clip = Rect::new(0.0, 0.0, self.logical_width as f32, self.logical_height as f32);

        self.walk_node(
            graph,
            graph.root,
            ResourceScopeId(0),
            &mut target,
            Transform2D::IDENTITY,
            full_clip,
            None,
            1.0,
            sf,
            frame_seq,
            &anim_override,
            &mut stats,
        );

        self.target = target;
        stats.frame_us = t0.elapsed().as_micros() as u64;
        self.last_stats = stats;

        if frame_seq % 60 == 0 {
            self.glyph_cache.sweep_stale(frame_seq, 240);
            self.row_cache
                .retain(|_, v| frame_seq.saturating_sub(v.last_used_frame) <= 240);
            self.canvas_cache
                .retain(|_, v| frame_seq.saturating_sub(v.last_used_frame) <= 180);
        }
        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_node(
        &mut self,
        graph: &SceneGraph,
        id: NodeId,
        active_scope: ResourceScopeId,
        target: &mut Pixmap,
        xf: Transform2D,
        clip_world: Rect,
        clip_mask: Option<&Mask>,
        opacity: f32,
        sf: f32,
        frame_seq: u64,
        anim_override: &FxHashMap<u32, Transform2D>,
        stats: &mut CpuRenderStats,
    ) {
        if opacity <= 0.001 || clip_world.width <= 0.0 || clip_world.height <= 0.0 {
            return;
        }
        let Some(node) = graph.node(id) else {
            return;
        };
        match node {
            SceneNode::Group(g) => {
                let next_scope = g.resource_scope.unwrap_or(active_scope);
                for &child in graph.children_of(g) {
                    self.walk_node(
                        graph,
                        child,
                        next_scope,
                        target,
                        xf,
                        clip_world,
                        clip_mask,
                        opacity,
                        sf,
                        frame_seq,
                        anim_override,
                        stats,
                    );
                }
            }
            SceneNode::Transform(t) => {
                let next_xf = if let Some(&ov) = anim_override.get(&t.transform_id.0) {
                    ov
                } else {
                    xf.compose(t.local).snapped(t.snap, sf)
                };
                self.walk_node(
                    graph,
                    t.child,
                    active_scope,
                    target,
                    next_xf,
                    clip_world,
                    clip_mask,
                    opacity,
                    sf,
                    frame_seq,
                    anim_override,
                    stats,
                );
            }
            SceneNode::Clip(c) => {
                let world_r = xf.apply_rect(c.shape.bounding_rect());
                let Some(next_clip) = intersect_rect_local(clip_world, world_r) else {
                    return;
                };
                let next_mask = build_clip_mask(
                    target.width(),
                    target.height(),
                    c.shape,
                    xf,
                    sf,
                    clip_mask,
                );
                self.walk_node(
                    graph,
                    c.child,
                    active_scope,
                    target,
                    xf,
                    next_clip,
                    next_mask.as_ref().or(clip_mask),
                    opacity,
                    sf,
                    frame_seq,
                    anim_override,
                    stats,
                );
            }
            SceneNode::Effect(eff) => match graph.offscreen_requirement(id) {
                OffscreenRequirement::Cull => {}
                OffscreenRequirement::None => {
                    self.walk_node(
                        graph,
                        eff.child,
                        active_scope,
                        target,
                        xf,
                        clip_world,
                        clip_mask,
                        opacity * eff.alpha.clamp(0.0, 1.0),
                        sf,
                        frame_seq,
                        anim_override,
                        stats,
                    );
                }
                OffscreenRequirement::LocalBbox(mut local_bbox) => {
                    stats.offscreen_passes += 1;
                    let mut blur_radius = 0.0f32;
                    let mut color_matrix: Option<[f32; 20]> = None;
                    for f in &eff.filters {
                        match f {
                            FilterOp::GaussianBlur { radius_px } if *radius_px > 0.0 => {
                                blur_radius = blur_radius.max(radius_px.clamp(0.0, 32.0));
                            }
                            FilterOp::ColorMatrix(m) => {
                                color_matrix = Some(*m);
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
                    let world_bbox = xf.apply_rect(local_bbox);
                    let Some(vis) = intersect_rect_local(world_bbox, clip_world) else {
                        return;
                    };
                    let pw = ((vis.width * sf).ceil() as u32).clamp(1, 4096);
                    let ph = ((vis.height * sf).ceil() as u32).clamp(1, 4096);
                    let Some(mut offscreen) = Pixmap::new(pw, ph) else {
                        return;
                    };
                    let sub_xf = Transform2D::translate(-vis.x, -vis.y).compose(xf);
                    self.walk_node(
                        graph,
                        eff.child,
                        active_scope,
                        &mut offscreen,
                        sub_xf,
                        Rect::new(0.0, 0.0, vis.width, vis.height),
                        None,
                        1.0,
                        sf,
                        frame_seq,
                        anim_override,
                        stats,
                    );
                    if blur_radius > 0.05 {
                        separable_box_blur_simd(
                            offscreen.data_mut(),
                            pw as usize,
                            ph as usize,
                            blur_radius * sf,
                        );
                    }
                    if let Some(m) = color_matrix {
                        apply_color_matrix_simd(offscreen.data_mut(), &m);
                    }
                    let paint = PixmapPaint {
                        opacity: (opacity * eff.alpha).clamp(0.0, 1.0),
                        blend_mode: to_skia_blend(eff.blend),
                        quality: FilterQuality::Bilinear,
                    };
                    target.draw_pixmap(
                        (vis.x * sf).round() as i32,
                        (vis.y * sf).round() as i32,
                        offscreen.as_ref(),
                        &paint,
                        SkTransform::identity(),
                        clip_mask,
                    );
                }
            },
            SceneNode::Cache(c) => {
                stats.total_rows += 1;
                // 纯平移快路径：按 (CacheKey, content_hash, scale, size) 缓存行 Pixmap，未变行 O(1) blit
                let can_cache = self.enable_row_cache
                    && xf.is_pure_translation()
                    && c.bounds.width > 0.0
                    && c.bounds.height > 0.0
                    && c.bounds.width <= 4096.0
                    && c.bounds.height <= 512.0;

                if can_cache {
                    let pw = ((c.bounds.width * sf).ceil() as u32).clamp(1, 4096);
                    let ph = ((c.bounds.height * sf).ceil() as u32).clamp(1, 512);
                    let key = CpuRowCacheKey {
                        content_hash: c.content_hash,
                        scale_bits: sf.to_bits(),
                        width_px: pw,
                        height_px: ph,
                    };
                    let hit = self
                        .row_cache
                        .get_mut(&c.key)
                        .is_some_and(|entry| {
                            if entry.key == key {
                                entry.last_used_frame = frame_seq;
                                true
                            } else {
                                false
                            }
                        });
                    if hit {
                        stats.cached_rows += 1;
                    } else {
                        stats.compiled_rows += 1;
                        if let Some(mut row_pm) = Pixmap::new(pw, ph) {
                            self.walk_subscene(
                                graph,
                                active_scope,
                                &c.payload,
                                c.payload.root,
                                &mut row_pm,
                                Transform2D::IDENTITY,
                                Rect::new(0.0, 0.0, c.bounds.width, c.bounds.height),
                                None,
                                1.0,
                                sf,
                                frame_seq,
                                stats,
                            );
                            self.row_cache.insert(
                                c.key,
                                CachedCpuRowPixmap {
                                    key,
                                    pixmap: row_pm,
                                    last_used_frame: frame_seq,
                                },
                            );
                        }
                    }
                    if let Some(entry) = self.row_cache.get(&c.key) {
                        let dst_x = ((c.bounds.x + xf.offset[0]) * sf).round() as i32;
                        let dst_y = ((c.bounds.y + xf.offset[1]) * sf).round() as i32;
                        let paint = PixmapPaint {
                            opacity,
                            blend_mode: SkBlendMode::SourceOver,
                            quality: FilterQuality::Nearest,
                        };
                        target.draw_pixmap(
                            dst_x,
                            dst_y,
                            entry.pixmap.as_ref(),
                            &paint,
                            SkTransform::identity(),
                            clip_mask,
                        );
                        return;
                    }
                }

                // 降级直画路径（缩放/旋转或缓存关闭时直接展开 SubScene，结果严格一致）
                stats.compiled_rows += 1;
                self.walk_subscene(
                    graph,
                    active_scope,
                    &c.payload,
                    c.payload.root,
                    target,
                    xf,
                    clip_world,
                    clip_mask,
                    opacity,
                    sf,
                    frame_seq,
                    stats,
                );
            }
            SceneNode::Quad(q) => {
                stats.drawn_quads += 1;
                draw_quad_node(target, q, xf, sf, opacity, clip_mask);
            }
            SceneNode::Decoration(d) => {
                stats.drawn_decorations += 1;
                draw_decoration_node(target, d, xf, sf, opacity, clip_mask);
            }
            SceneNode::GlyphRun(gr) => {
                self.draw_glyph_run(
                    graph,
                    active_scope,
                    &gr.glyphs,
                    target,
                    xf,
                    clip_world,
                    clip_mask,
                    opacity,
                    sf,
                    frame_seq,
                    stats,
                );
            }
            SceneNode::Texture(tex) => {
                self.draw_texture_node(graph, active_scope, tex, target, xf, clip_mask, opacity, sf);
            }
            SceneNode::Canvas(cv) => {
                let eff_scale = (sf * xf.effective_scale()).clamp(0.5, 8.0);
                let pw = ((cv.dst_rect.width * eff_scale).ceil() as u32).clamp(1, 4096);
                let ph = ((cv.dst_rect.height * eff_scale).ceil() as u32).clamp(1, 4096);
                let key = CpuCanvasCacheKey {
                    canvas_id: cv.canvas_id,
                    content_hash: cv.content_hash,
                    scale_bits: eff_scale.to_bits(),
                    width_px: pw,
                    height_px: ph,
                };
                if let Some(entry) = self.canvas_cache.get_mut(&key) {
                    entry.last_used_frame = frame_seq;
                } else if let Some(pm) = rasterize_canvas_node(cv, pw, ph) {
                    self.canvas_cache.retain(|k, _| k.canvas_id != cv.canvas_id);
                    self.canvas_cache.insert(
                        key,
                        CachedCpuCanvas {
                            pixmap: pm,
                            last_used_frame: frame_seq,
                        },
                    );
                }
                if let Some(entry) = self.canvas_cache.get(&key) {
                    let sx = cv.dst_rect.width / pw as f32;
                    let sy = cv.dst_rect.height / ph as f32;
                    let local_to_dst =
                        Transform2D::translate(cv.dst_rect.x, cv.dst_rect.y).compose(Transform2D::scale(sx, sy));
                    let paint = PixmapPaint {
                        opacity,
                        blend_mode: SkBlendMode::SourceOver,
                        quality: FilterQuality::Bilinear,
                    };
                    target.draw_pixmap(
                        0,
                        0,
                        entry.pixmap.as_ref(),
                        &paint,
                        to_skia_transform(xf.compose(local_to_dst), sf),
                        clip_mask,
                    );
                }
            }
            SceneNode::Backdrop(bd) => {
                self.draw_backdrop_node(bd, target, xf, clip_world, clip_mask, opacity, sf, stats);
            }
            SceneNode::NativeView(_) => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_subscene(
        &mut self,
        graph: &SceneGraph,
        active_scope: ResourceScopeId,
        sub: &SubScene,
        id: NodeId,
        target: &mut Pixmap,
        xf: Transform2D,
        clip_world: Rect,
        clip_mask: Option<&Mask>,
        opacity: f32,
        sf: f32,
        frame_seq: u64,
        stats: &mut CpuRenderStats,
    ) {
        let Some(node) = sub.node(id) else {
            return;
        };
        match node {
            SceneNode::Group(g) => {
                let next_scope = g.resource_scope.unwrap_or(active_scope);
                for &ch in sub.children_of(g) {
                    self.walk_subscene(
                        graph,
                        next_scope,
                        sub,
                        ch,
                        target,
                        xf,
                        clip_world,
                        clip_mask,
                        opacity,
                        sf,
                        frame_seq,
                        stats,
                    );
                }
            }
            SceneNode::Quad(q) => {
                stats.drawn_quads += 1;
                draw_quad_node(target, q, xf, sf, opacity, clip_mask);
            }
            SceneNode::Decoration(d) => {
                stats.drawn_decorations += 1;
                draw_decoration_node(target, d, xf, sf, opacity, clip_mask);
            }
            SceneNode::GlyphRun(gr) => {
                self.draw_glyph_run(
                    graph,
                    active_scope,
                    &gr.glyphs,
                    target,
                    xf,
                    clip_world,
                    clip_mask,
                    opacity,
                    sf,
                    frame_seq,
                    stats,
                );
            }
            SceneNode::Texture(tex) => {
                self.draw_texture_node(graph, active_scope, tex, target, xf, clip_mask, opacity, sf);
            }
            _ => {}
        }
    }

    /// 真实背景毛玻璃：从当前主 `Pixmap` 回读 `shape` 物理区域 → SIMD 模糊/颜色矩阵 → 按圆角/矩形裁切回写。
    #[allow(clippy::too_many_arguments)]
    fn draw_backdrop_node(
        &mut self,
        bd: &BackdropNode,
        target: &mut Pixmap,
        xf: Transform2D,
        clip_world: Rect,
        clip_mask: Option<&Mask>,
        opacity: f32,
        sf: f32,
        stats: &mut CpuRenderStats,
    ) {
        let world_r = xf.apply_rect(bd.shape.bounding_rect());
        let Some(vis) = intersect_rect_local(world_r, clip_world) else {
            return;
        };
        let tw = target.width() as i32;
        let th = target.height() as i32;
        let x0 = ((vis.x * sf).floor() as i32).clamp(0, tw);
        let y0 = ((vis.y * sf).floor() as i32).clamp(0, th);
        let x1 = (((vis.x + vis.width) * sf).ceil() as i32).clamp(0, tw);
        let y1 = (((vis.y + vis.height) * sf).ceil() as i32).clamp(0, th);
        let cw = (x1 - x0) as usize;
        let ch = (y1 - y0) as usize;
        if cw == 0 || ch == 0 {
            return;
        }

        let Some(mut region) = Pixmap::new(cw as u32, ch as u32) else {
            return;
        };
        let src_data = target.data();
        let dst_data = region.data_mut();
        let src_stride = target.width() as usize * 4;
        let dst_stride = cw * 4;
        for row in 0..ch {
            let src_off = (y0 as usize + row) * src_stride + x0 as usize * 4;
            let dst_off = row * dst_stride;
            dst_data[dst_off..dst_off + dst_stride]
                .copy_from_slice(&src_data[src_off..src_off + dst_stride]);
        }

        match bd.filter {
            BackdropFilter::Blur { radius_px } => {
                if radius_px <= 0.05 {
                    return;
                }
                separable_box_blur_simd(region.data_mut(), cw, ch, radius_px * sf);
            }
            BackdropFilter::ColorMatrix(m) => {
                apply_color_matrix_simd(region.data_mut(), &m);
            }
        }
        stats.backdrop_passes += 1;

        let shape_mask = if bd.shape.is_rounded() || !xf.is_axis_aligned() {
            build_clip_mask(target.width(), target.height(), bd.shape, xf, sf, clip_mask)
        } else {
            None
        };
        let eff_mask = shape_mask.as_ref().or(clip_mask);
        let paint = PixmapPaint {
            opacity,
            blend_mode: SkBlendMode::SourceOver,
            quality: FilterQuality::Nearest,
        };
        target.draw_pixmap(
            x0,
            y0,
            region.as_ref(),
            &paint,
            SkTransform::identity(),
            eff_mask,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_glyph_run(
        &mut self,
        graph: &SceneGraph,
        active_scope: ResourceScopeId,
        glyphs: &[SceneTextGlyph],
        target: &mut Pixmap,
        xf: Transform2D,
        clip_world: Rect,
        clip_mask: Option<&Mask>,
        opacity: f32,
        sf: f32,
        frame_seq: u64,
        stats: &mut CpuRenderStats,
    ) {
        let resources = graph.resource_table(active_scope);
        let tw = target.width() as i32;
        let th = target.height() as i32;
        let clip_x0 = ((clip_world.x * sf).floor() as i32).clamp(0, tw);
        let clip_y0 = ((clip_world.y * sf).floor() as i32).clamp(0, th);
        let clip_x1 = (((clip_world.x + clip_world.width) * sf).ceil() as i32).clamp(0, tw);
        let clip_y1 = (((clip_world.y + clip_world.height) * sf).ceil() as i32).clamp(0, th);
        let eff_sf = (sf * xf.effective_scale()).clamp(0.5, 8.0);

        for tg in glyphs {
            let face = resources.faces.get(&tg.face_id);
            let Some(bmp) = self.glyph_cache.get_or_rasterize(
                tg.ch,
                tg.composed.as_deref(),
                tg.face_id,
                face,
                tg.font_size,
                eff_sf,
                frame_seq,
            ) else {
                continue;
            };
            stats.drawn_glyphs += 1;

            let origin = xf.apply_point(tg.x, tg.baseline);
            let gx = (origin.x * sf).round() as i32 + bmp.left;
            let gy = (origin.y * sf).round() as i32 - bmp.top;

            let mut sx0 = clip_x0;
            let mut sy0 = clip_y0;
            let mut sx1 = clip_x1;
            let mut sy1 = clip_y1;
            if let Some(cr) = tg.clip_rect {
                let wcr = xf.apply_rect(cr);
                sx0 = sx0.max((wcr.x * sf).floor() as i32);
                sy0 = sy0.max((wcr.y * sf).floor() as i32);
                sx1 = sx1.min(((wcr.x + wcr.width) * sf).ceil() as i32);
                sy1 = sy1.min(((wcr.y + wcr.height) * sf).ceil() as i32);
            }

            let draw_x0 = gx.max(sx0);
            let draw_y0 = gy.max(sy0);
            let draw_x1 = (gx + bmp.width as i32).min(sx1);
            let draw_y1 = (gy + bmp.height as i32).min(sy1);
            if draw_x1 <= draw_x0 || draw_y1 <= draw_y0 {
                continue;
            }

            let fg_srgb = color_to_srgb_f32(tg.fg, opacity);
            let dst_stride = target.width() as usize * 4;
            let mask_data = clip_mask.map(|m| m.data());
            let target_w = target.width() as usize;
            let dst_buf = target.data_mut();

            for py in draw_y0..draw_y1 {
                let by = (py - gy) as usize;
                let bx0 = (draw_x0 - gx) as usize;
                let span_w = (draw_x1 - draw_x0) as usize;
                let dst_row_off = py as usize * dst_stride + draw_x0 as usize * 4;

                if bmp.is_color {
                    let src_off = (by * bmp.width as usize + bx0) * 4;
                    blend_color_rgba_span_simd(
                        &mut dst_buf[dst_row_off..dst_row_off + span_w * 4],
                        &bmp.data[src_off..src_off + span_w * 4],
                        opacity,
                    );
                } else if let Some(mdata) = mask_data {
                    // 存在圆角/复杂 Mask 裁切时逐像素调制覆盖率
                    let m_off = py as usize * target_w + draw_x0 as usize;
                    let src_off = by * bmp.width as usize + bx0;
                    let mut modulated = [0u8; 256];
                    let mut x = 0usize;
                    while x < span_w {
                        let chunk = (span_w - x).min(modulated.len());
                        for k in 0..chunk {
                            let cov = bmp.data[src_off + x + k] as u16;
                            let mv = mdata[m_off + x + k] as u16;
                            modulated[k] = ((cov * mv + 127) / 255) as u8;
                        }
                        let off = dst_row_off + x * 4;
                        blend_alpha_mask_span_simd(
                            &mut dst_buf[off..off + chunk * 4],
                            &modulated[..chunk],
                            fg_srgb,
                        );
                        x += chunk;
                    }
                } else {
                    let src_off = by * bmp.width as usize + bx0;
                    blend_alpha_mask_span_simd(
                        &mut dst_buf[dst_row_off..dst_row_off + span_w * 4],
                        &bmp.data[src_off..src_off + span_w],
                        fg_srgb,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_texture_node(
        &self,
        graph: &SceneGraph,
        active_scope: ResourceScopeId,
        tex: &TextureNode,
        target: &mut Pixmap,
        xf: Transform2D,
        clip_mask: Option<&Mask>,
        opacity: f32,
        sf: f32,
    ) {
        let eff_opacity = (opacity * tex.opacity).clamp(0.0, 1.0);
        if eff_opacity <= 0.001 || tex.dst_rect.width <= 0.0 || tex.dst_rect.height <= 0.0 {
            return;
        }
        let resources = graph.resource_table(active_scope);
        let sk_xf = to_skia_transform(xf, sf);
        match tex.source {
            TextureSource::Mask1Bit {
                bitmap_index,
                fg,
                bg,
                ..
            } => {
                let Some(bmp) = resources.fringe_bitmaps.get(&bitmap_index) else {
                    return;
                };
                if bg.a * eff_opacity > 0.001
                    && let Some(sk_r) = SkRect::from_xywh(
                        tex.dst_rect.x,
                        tex.dst_rect.y,
                        tex.dst_rect.width,
                        tex.dst_rect.height,
                    )
                {
                    let mut p = Paint::default();
                    p.set_color(color_to_skia(bg, eff_opacity));
                    p.anti_alias = false;
                    target.fill_rect(sk_r, &p, sk_xf, clip_mask);
                }
                let bw = (bmp.width as usize).max(1);
                let bh = (bmp.height as usize).max(1);
                let repeat_x = matches!(tex.repeat, TextureRepeat::RepeatX | TextureRepeat::RepeatXY);
                let repeat_y = matches!(tex.repeat, TextureRepeat::RepeatY | TextureRepeat::RepeatXY);
                let cols = if repeat_x {
                    ((tex.dst_rect.width / bw as f32).ceil() as usize).clamp(1, 256)
                } else {
                    1
                };
                let rows = if repeat_y {
                    ((tex.dst_rect.height / bh as f32).ceil() as usize).clamp(1, 256)
                } else {
                    1
                };
                let mut fg_paint = Paint::default();
                fg_paint.set_color(color_to_skia(fg, eff_opacity));
                fg_paint.anti_alias = false;
                for ry in 0..rows {
                    for cx in 0..cols {
                        let ox = tex.dst_rect.x + (cx * bw) as f32;
                        let oy = tex.dst_rect.y + (ry * bh) as f32;
                        for (row_i, &bits) in bmp.bits.iter().enumerate() {
                            if row_i >= bh {
                                break;
                            }
                            let py = oy + row_i as f32;
                            if py >= tex.dst_rect.y + tex.dst_rect.height {
                                break;
                            }
                            // MSB-aligned u16：列 col 对应 bit (15 - col)，水平游程合并绘制
                            let mut col = 0usize;
                            while col < bw {
                                if (bits >> (15 - col)) & 1 != 0 {
                                    let start = col;
                                    while col < bw && ((bits >> (15 - col)) & 1 != 0) {
                                        col += 1;
                                    }
                                    let px = ox + start as f32;
                                    let run_w = ((col - start) as f32)
                                        .min((tex.dst_rect.x + tex.dst_rect.width - px).max(0.0));
                                    if run_w > 0.0
                                        && let Some(sk_r) = SkRect::from_xywh(px, py, run_w, 1.0)
                                    {
                                        target.fill_rect(sk_r, &fg_paint, sk_xf, clip_mask);
                                    }
                                } else {
                                    col += 1;
                                }
                            }
                        }
                    }
                }
            }
            TextureSource::Image { image_id, .. } => {
                if let Some(pm) = self.images.get(image_id) {
                    let sx = tex.dst_rect.width / pm.width().max(1) as f32;
                    let sy = tex.dst_rect.height / pm.height().max(1) as f32;
                    let img_xf = xf
                        .compose(Transform2D::translate(tex.dst_rect.x, tex.dst_rect.y))
                        .compose(Transform2D::scale(sx, sy));
                    let paint = PixmapPaint {
                        opacity: eff_opacity,
                        blend_mode: SkBlendMode::SourceOver,
                        quality: match tex.sampling {
                            TextureFilter::Nearest => FilterQuality::Nearest,
                            TextureFilter::Linear => FilterQuality::Bilinear,
                        },
                    };
                    target.draw_pixmap(
                        0,
                        0,
                        pm,
                        &paint,
                        to_skia_transform(img_xf, sf),
                        clip_mask,
                    );
                } else {
                    self.draw_fallback_rect(target, tex.dst_rect, tex.fallback_bg, eff_opacity, sk_xf, clip_mask);
                }
            }
            TextureSource::Video(_)
            | TextureSource::WebViewTexture(_)
            | TextureSource::ShaderSurface(_)
            | TextureSource::ExternalShared(_) => {
                self.draw_fallback_rect(target, tex.dst_rect, tex.fallback_bg, eff_opacity, sk_xf, clip_mask);
            }
        }
    }

    fn draw_fallback_rect(
        &self,
        target: &mut Pixmap,
        r: Rect,
        color: Color,
        opacity: f32,
        sk_xf: SkTransform,
        clip_mask: Option<&Mask>,
    ) {
        if color.a * opacity > 0.001
            && let Some(sk_r) = SkRect::from_xywh(r.x, r.y, r.width, r.height)
        {
            let mut p = Paint::default();
            p.set_color(color_to_skia(color, opacity));
            p.anti_alias = false;
            target.fill_rect(sk_r, &p, sk_xf, clip_mask);
        }
    }
}

#[inline]
fn to_skia_blend(b: BlendMode) -> SkBlendMode {
    match b {
        BlendMode::Normal => SkBlendMode::SourceOver,
        BlendMode::Additive => SkBlendMode::Plus,
        BlendMode::Multiply => SkBlendMode::Multiply,
        BlendMode::Screen => SkBlendMode::Screen,
        BlendMode::Replace => SkBlendMode::Source,
    }
}

#[inline]
fn intersect_rect_local(a: Rect, b: Rect) -> Option<Rect> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some(Rect::new(x0, y0, x1 - x0, y1 - y0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neomacs_display_protocol::face::FrameFaceMap;
    use neomacs_display_protocol::font::{
        CharFontTable, FontCatalogGeneration, ResolvedFontTable, ShapedClusterTable,
    };
    use neomacs_display_protocol::frame_chrome::PresentationId;
    use neomacs_display_protocol::frame_glyphs::{
        FringeBitmapData, FringeBitmapKind, FringeSide, GlyphRowRole,
    };
    use neomacs_display_protocol::glyph_matrix::FringeBitmapTable;
    use neomacs_display_protocol::scene_graph::{
        BackdropFilter, BorderSpec, CanvasCommand, CanvasPaint, ClipShape, DecorationNode,
        FillRule, FilterOp, QuadNode, SceneGraphBuilder, TextureColorSpace, TextureFilter,
        TextureRepeat, TransformSlotAllocator, VectorPath, Volatility,
    };
    use neomacs_display_protocol::scene_ir::{
        ActiveDynamicSurfaces, DecorationStyle, FrameScene, FrameSceneResources, QuadPrimitive,
        RowPrimitives, RowSceneId, RowSceneNode, SceneBuildStats,
    };
    use neomacs_display_protocol::types::{DisplayFrameId, DisplayWindowId, Size};
    use smallvec::SmallVec;

    fn make_base_scene(w: f32, h: f32) -> FrameScene {
        let mut fringe_bitmaps = FringeBitmapTable::default();
        fringe_bitmaps.insert(
            1,
            FringeBitmapData {
                width: 4,
                height: 4,
                bits: vec![0xA000, 0x5000, 0xA000, 0x5000],
                period: 0,
                align: 0,
            },
        );
        FrameScene {
            presentation_id: PresentationId::new(1),
            frame_id: DisplayFrameId::new(1),
            size_px: Size::new(w, h),
            char_width: 8.0,
            char_height: 16.0,
            font_pixel_size: 14.0,
            background: Color::rgb(0.0, 0.0, 0.0),
            background_alpha: 1.0,
            font_catalog_generation: FontCatalogGeneration::default(),
            desktop_font_render_options: None,
            resources: Arc::new(FrameSceneResources {
                faces: FrameFaceMap::default(),
                fonts: ResolvedFontTable::default(),
                char_fonts: CharFontTable::default(),
                shaped_clusters: ShapedClusterTable::default(),
                fringe_bitmaps,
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
        }
    }

    fn pixel_at(pm: &Pixmap, x: u32, y: u32) -> [u8; 4] {
        let off = (y * pm.width() + x) as usize * 4;
        let d = pm.data();
        [d[off], d[off + 1], d[off + 2], d[off + 3]]
    }

    #[test]
    fn cpu_renders_quad_bevel_decorations_and_tiled_mask1bit() {
        let base = make_base_scene(128.0, 96.0);
        let mut b = SceneGraphBuilder::new();
        // 3D bevel 四边独立配色矩形
        let bevel = b.quad(QuadNode::rounded_box(
            Rect::new(4.0, 4.0, 40.0, 20.0),
            None,
            Color::rgb(0.2, 0.2, 0.2),
            BorderSpec::bevel_3d(2.0, Color::rgb(1.0, 0.0, 0.0), Color::rgb(0.0, 0.0, 1.0), false),
            [0.0; 4],
        ));
        // 5 种装饰线
        let mut decos = Vec::new();
        for (idx, style) in [
            DecorationStyle::Line,
            DecorationStyle::Wave {
                amplitude: 2.0,
                wavelength: 8.0,
            },
            DecorationStyle::Dots,
            DecorationStyle::Dashes,
            DecorationStyle::Double,
        ]
        .into_iter()
        .enumerate()
        {
            decos.push(b.decoration(DecorationNode {
                x0: 4.0,
                x1: 120.0,
                y: 34.0 + idx as f32 * 10.0,
                thickness: 2.0,
                color: Color::rgb(0.0, 1.0, 0.0),
                style,
                clip_rect: None,
            }));
        }
        // 平铺 1-bit stipple 掩码
        let stipple = b.texture(TextureNode {
            source: TextureSource::Mask1Bit {
                bitmap_index: 1,
                fg: Color::WHITE,
                bg: Color::BLACK,
                side: FringeSide::Left,
                kind: FringeBitmapKind::RowBitmap,
            },
            dst_rect: Rect::new(60.0, 4.0, 32.0, 16.0),
            uv_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            clip_rect: None,
            sampling: TextureFilter::Nearest,
            repeat: TextureRepeat::RepeatXY,
            color_space: TextureColorSpace::Srgb,
            premultiplied: true,
            flip_y: false,
            opacity: 1.0,
            fallback_bg: Color::BLACK,
        });

        let mut kids = vec![bevel, stipple];
        kids.extend(decos);
        let root = b.group(Rect::new(0.0, 0.0, 128.0, 96.0), &kids, Volatility::Static);
        let graph = b.finish(&base, root, 1);

        let mut renderer = SceneCpuRenderer::new(128, 96, 1.0);
        let stats = renderer.render_scene_graph(&graph, None);
        assert_eq!(stats.drawn_decorations, 5);

        // 验证顶边红、底边蓝（3D bevel 四边独立配色）
        let top_px = pixel_at(renderer.pixmap(), 20, 4);
        let bot_px = pixel_at(renderer.pixmap(), 20, 23);
        assert!(top_px[0] > 200 && top_px[2] < 20, "top border should be red: {top_px:?}");
        assert!(bot_px[2] > 200 && bot_px[0] < 20, "bottom border should be blue: {bot_px:?}");

        // 验证平铺棋盘格 stipple 有亮有暗
        let s0 = pixel_at(renderer.pixmap(), 60, 4);
        let s1 = pixel_at(renderer.pixmap(), 61, 4);
        assert!(s0[0] > 200 && s1[0] < 20, "tiled stipple checkerboard mismatch: {s0:?} vs {s1:?}");
    }

    #[test]
    fn cpu_backdrop_node_blurs_underlying_target_pixels() {
        let base = make_base_scene(64.0, 64.0);
        let mut b = SceneGraphBuilder::new();
        // 左半边纯红，右半边纯蓝，交界在 x = 32
        let left = b.quad(QuadNode::solid(
            Rect::new(0.0, 0.0, 32.0, 64.0),
            None,
            Color::rgb(1.0, 0.0, 0.0),
        ));
        let right = b.quad(QuadNode::solid(
            Rect::new(32.0, 0.0, 32.0, 64.0),
            None,
            Color::rgb(0.0, 0.0, 1.0),
        ));
        // 在交界区域放一个 BackdropNode 毛玻璃模糊
        let bd = b.backdrop(
            ClipShape::Rect(Rect::new(16.0, 16.0, 32.0, 32.0)),
            BackdropFilter::Blur { radius_px: 6.0 },
        );
        let root = b.group(Rect::new(0.0, 0.0, 64.0, 64.0), &[left, right, bd], Volatility::Static);
        let graph = b.finish(&base, root, 1);

        let mut renderer = SceneCpuRenderer::new(64, 64, 1.0);
        let stats = renderer.render_scene_graph(&graph, None);
        assert_eq!(stats.backdrop_passes, 1);

        // 交界中心 (32, 32) 在模糊后必须同时混合红色和蓝色通道
        let mid = pixel_at(renderer.pixmap(), 32, 32);
        assert!(
            mid[0] > 50 && mid[2] > 50,
            "backdrop blur must mix underlying red and blue across boundary, got {mid:?}"
        );
        // 模糊区域外 (2, 2) 保持纯红不受影响
        let outside = pixel_at(renderer.pixmap(), 2, 2);
        assert!(outside[0] > 240 && outside[2] < 10);
    }

    #[test]
    fn cpu_cache_node_hits_across_frames_and_matches_uncached_pixels() {
        let base = make_base_scene(100.0, 40.0);
        let mut prims = RowPrimitives::default();
        prims.bg_quads.push(QuadPrimitive::solid(
            Rect::new(0.0, 10.0, 100.0, 16.0),
            None,
            Color::rgb(0.1, 0.6, 0.9),
        ));
        let row = Arc::new(RowSceneNode::new(
            RowSceneId {
                window_id: DisplayWindowId::new(1),
                role: GlyphRowRole::Text,
                row_slot: 0,
            },
            0x55AA_9911,
            Rect::new(0.0, 10.0, 100.0, 16.0),
            None,
            prims,
        ));
        let mut alloc = TransformSlotAllocator::new();
        let mut b = SceneGraphBuilder::with_allocator(&mut alloc);
        let n = b.emit_row_node(&row, 0.0);
        let graph = b.finish(&base, n, 1);

        let mut r_cached = SceneCpuRenderer::new(100, 40, 1.0);
        let s1 = r_cached.render_scene_graph(&graph, None);
        let s2 = r_cached.render_scene_graph(&graph, None);
        assert_eq!(s1.compiled_rows, 1);
        assert_eq!(s2.cached_rows, 1);
        assert_eq!(s2.compiled_rows, 0);

        // 禁用缓存渲染必须与启用缓存逐字节一致
        let mut r_uncached = SceneCpuRenderer::new(100, 40, 1.0);
        r_uncached.enable_row_cache = false;
        r_uncached.render_scene_graph(&graph, None);
        assert_eq!(r_cached.pixmap().data(), r_uncached.pixmap().data());
    }

    #[test]
    fn cpu_effect_and_canvas_nodes_render_cleanly() {
        let base = make_base_scene(80.0, 80.0);
        let mut b = SceneGraphBuilder::new();
        let mut path = VectorPath::new();
        path.move_to(0.0, 0.0).line_to(40.0, 0.0).line_to(40.0, 40.0).close();
        let cv = b.canvas(neomacs_display_protocol::scene_graph::CanvasNode {
            canvas_id: CanvasId(7),
            content_hash: 123,
            dst_rect: Rect::new(10.0, 10.0, 40.0, 40.0),
            logical_size: Size::new(40.0, 40.0),
            commands: Arc::from([CanvasCommand::FillPath {
                path: Arc::new(path),
                rule: FillRule::NonZero,
                paint: CanvasPaint::Solid(Color::rgb(0.9, 0.4, 0.1)),
            }]),
        });
        let mut filters = SmallVec::new();
        filters.push(FilterOp::GaussianBlur { radius_px: 2.0 });
        let eff = b.effect(0.8, false, filters, BlendMode::Normal, Rect::new(10.0, 10.0, 40.0, 40.0), cv);
        let g = b.finish(&base, eff, 1);

        let mut renderer = SceneCpuRenderer::new(80, 80, 1.0);
        let stats = renderer.render_scene_graph(&g, None);
        assert_eq!(stats.offscreen_passes, 1);
        let px = pixel_at(renderer.pixmap(), 35, 15);
        assert!(px[0] > 80, "canvas inside effect must produce visible pixels: {px:?}");
    }

    #[test]
    fn cpu_image_store_uses_asset_heap_decodes_svg_and_enforces_lru() {
        use neovm_valloc::AssetHeapConfig;

        let heap = Arc::new(AssetHeap::new(AssetHeapConfig::default()));
        // 64 KiB 预算，每个 64x64 图像占 16 KiB，最多留 4 张。
        let mut store = CpuImageStore::with_heap_and_budget(Arc::clone(&heap), 64 * 1024);
        let rgba = vec![0x80u8; 64 * 64 * 4];
        for id in 1..=6u32 {
            assert!(store.insert_rgba8(ImageId::new(id), 64, 64, &rgba));
        }
        assert_eq!(store.len(), 4);
        assert_eq!(store.total_bytes(), 64 * 1024);
        assert!(store.get(ImageId::new(1)).is_none());
        assert!(store.get(ImageId::new(6)).is_some());
        assert!(heap.live_bytes_for(AssetMemoryClass::ImageDecoded) >= 64 * 1024);

        // SVG 矢量图也可直接解码并托管于 AssetHeap。
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="16" height="16" fill="#ff0000"/></svg>"##;
        assert!(store.insert_encoded_bytes(ImageId::new(99), svg));
        let pm = store.get(ImageId::new(99)).expect("svg pixmap ref");
        assert_eq!((pm.width(), pm.height()), (16, 16));
        assert_eq!(pm.data()[0], 255);
        assert_eq!(pm.data()[3], 255);

        // 两级泄压：非临界减半，临界归零。
        store.release_noncritical();
        assert!(store.total_bytes() <= 32 * 1024);
        store.release_critical();
        assert_eq!(store.len(), 0);
        assert_eq!(store.total_bytes(), 0);
        assert_eq!(heap.live_bytes_for(AssetMemoryClass::ImageDecoded), 0);

        // 验证 `&self` 的 `get()` 确实刷新热度（修复旧实现退化为纯 FIFO 的缺陷）：
        // 填满 1..=4 后访问 1，再插入 5 时必须保住热点图 1 而淘汰未访问的图 2。
        for id in 1..=4u32 {
            assert!(store.insert_rgba8(ImageId::new(id), 64, 64, &rgba));
        }
        assert!(store.get(ImageId::new(1)).is_some());
        assert!(store.insert_rgba8(ImageId::new(5), 64, 64, &rgba));
        assert!(store.get(ImageId::new(1)).is_some(), "hot image 1 must survive");
        assert!(store.get(ImageId::new(2)).is_none(), "cold image 2 must be evicted");
        assert!(store.get(ImageId::new(5)).is_some(), "newly inserted image 5 must reside");
        store.release_critical();
        assert_eq!(heap.live_bytes_for(AssetMemoryClass::ImageDecoded), 0);
    }
}
