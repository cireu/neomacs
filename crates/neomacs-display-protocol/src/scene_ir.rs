//! Neomacs 行级持久化 Scene IR（`renderer-scene-ir` 架构核心中间表示）。
//!
//! 设计要点：
//! 1. **保结构、去摊平**：直接以 `FrameScene -> WindowSceneNode -> Vec<Arc<RowSceneNode>>`
//!    表达完整 Emacs 富文本文档场景，不再每帧调用 `FrameDisplayState::materialize()` 摊平为
//!    一维 `Vec<FrameGlyph>`；
//! 2. **行级内容寻址复用（零跳帧雪崩）**：每一行自带 `(RowSceneId, content_hash)`，
//!    无论中间发生多少次跳帧，渲染线程仅需按内容哈希查 `CompiledRowCache`，未变行 O(1) 复用；
//! 3. **六种正交 GPU 原语 + 行内预分层**：
//!    - `QuadPrimitive`（背景/选区/圆角框/边框/下划线/波浪线/光标）
//!    - `GlyphSpan`（单字与组合簇，携带已解析 `face_id` 与局部坐标，由渲染器按 Atlas Page 分桶）
//!    - `FringePrimitive`（左右边栏位图）
//!    - `ImagePrimitive`（行内 PNG/JPEG/SVG）
//!    - `ExternalTexturePrimitive`（Video / Linux WPE WebKit / ShaderSurface）
//!    - `NativeViewSlot`（Windows WebView2 / macOS WKWebView 几何锚点）

use crate::face::{FaceAttributes, FrameFaceMap, UnderlineStyle};
use crate::font::{CharFontTable, FontCatalogGeneration, ResolvedFontTable, ShapedClusterTable};
use crate::frame_chrome::{FrameChromeContent, PresentationId};
use crate::frame_glyphs::{
    DisplaySlotId, FrameGlyph, FringeBitmapKind, FringeSide, GlyphRowRole, WindowCursor,
};
use crate::glyph_matrix::{
    CursorItem, FrameDisplayState, FringeBitmapTable, Glyph, GlyphRow, GlyphRowAreaLayout,
};
use crate::image::{ImageGlyphPresentation, ImageSourceRect};
use crate::input_progress::InputCheckpoint;
use crate::types::{
    Color, DisplayFrameId, DisplayWindowId, FaceId, ImageId, Point, Rect, Size, SurfaceId,
    Transform, VideoId, WebViewId, XwidgetId,
};
use crate::geometry::FrameSpace;
use crate::xwidget_extent::XwidgetPresentationGeometry;
use rustc_hash::{FxHashMap, FxHasher};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// 顶层不可变帧场景快照（由主线程发布至渲染线程的最新帧 Mailbox）。
#[derive(Clone, Debug)]
pub struct FrameScene {
    pub presentation_id: PresentationId,
    pub frame_id: DisplayFrameId,
    pub size_px: Size,
    pub char_width: f32,
    pub char_height: f32,
    pub font_pixel_size: f32,
    pub background: Color,
    pub background_alpha: f32,
    pub font_catalog_generation: FontCatalogGeneration,
    pub desktop_font_render_options: Option<crate::DesktopFontRenderOptions>,
    pub resources: Arc<FrameSceneResources>,

    /// 帧级全局背景块（窗口背景、face fill、fringe 背景列）
    pub background_quads: Vec<QuadPrimitive>,
    /// 帧级 Chrome 行（菜单栏/工具栏/Tab-bar）
    pub frame_chrome: Vec<Arc<RowSceneNode>>,
    /// 窗口树（按绘制顺序排列）
    pub windows: Vec<WindowSceneNode>,
    /// 帧级分割线与滚动条原语
    pub frame_borders: Vec<QuadPrimitive>,
    pub scroll_bars: Vec<ScrollBarPrimitive>,
    /// 活动与非活动光标列表
    pub cursors: Vec<WindowCursor>,
    /// 视口内可见的动态外部媒体清单（用于驱动 VSync Pacing，滚出视口自动停止唤醒）
    pub active_dynamic_surfaces: ActiveDynamicSurfaces,
    /// 本帧场景构建的复用统计（用于慢帧遥测与 Benchmark 验收）
    pub build_stats: SceneBuildStats,
    pub input_checkpoint: Vec<InputCheckpoint>,
}

/// 跨帧 O(1) 共享的只读资源大表（`FrameFaceMap` / `FringeBitmapTable` 内部自带 `Arc` 共享）。
#[derive(Clone, Debug)]
pub struct FrameSceneResources {
    pub faces: FrameFaceMap,
    pub fonts: ResolvedFontTable,
    pub char_fonts: CharFontTable,
    pub shaped_clusters: ShapedClusterTable,
    pub fringe_bitmaps: FringeBitmapTable,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneBuildStats {
    pub total_rows: u32,
    pub reused_rows: u32,
    pub rebuilt_rows: u32,
}

/// 视口内活跃动态表面集合。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ActiveDynamicSurfaces {
    pub videos: Vec<VideoId>,
    pub texture_webviews: Vec<WebViewId>,
    pub shader_surfaces: Vec<SurfaceId>,
    /// 视口内可见的动图序列（WebP 动图 / GIF / APNG / 动效 SVG / 软解小视频贴纸），
    /// 供渲染线程自主推进播放时钟，滚出视口即自动停表、零 Elisp/Layout 唤醒。
    pub animated_images: Vec<ImageId>,
}

/// 单个 Emacs 窗口的独立场景容器节点。
#[derive(Clone, Debug)]
pub struct WindowSceneNode {
    pub window_id: DisplayWindowId,
    pub outer_bounds: Rect,
    pub body_clip: Rect,
    /// 平滑滚动偏移（像素）：仅修改此值即可平移整窗内容而无需重排或像素搬运。
    pub scroll_offset_px: Point,
    pub is_selected: bool,
    pub body_rows: Vec<Arc<RowSceneNode>>,
    pub chrome_rows: Vec<Arc<RowSceneNode>>,
    pub native_views: Vec<NativeViewSlot>,
    pub layer_effect: Option<LayerEffect>,
}

/// 按需离屏合成属性（取代全局特化的 `retained_static` / `retained_scroll`）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerEffect {
    pub opacity: f32,
    pub backdrop_blur_radius: f32,
    pub transform: Option<Transform>,
}

/// 稳定行标识：跨帧定位同一窗口内同一逻辑行槽位。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowSceneId {
    pub window_id: DisplayWindowId,
    pub role: GlyphRowRole,
    pub row_slot: u32,
}

/// 不可变单行场景节点（行级缓存与增量编译的最小原子单元）。
#[derive(Clone, Debug)]
pub struct RowSceneNode {
    pub id: RowSceneId,
    /// 行内全部原语与坐标的内容哈希（渲染端用于内容寻址命中 `CompiledRowCache`）。
    pub content_hash: u64,
    pub bounds: Rect,
    pub clip_rect: Option<Rect>,
    pub primitives: RowPrimitives,
    /// 预构建的纯局部坐标不可变子场景（跨帧 `Arc` 零拷贝挂载到 `CacheNode`）。
    pub sub_scene: Arc<crate::scene_graph::SubScene>,
}

impl RowSceneNode {
    /// 构造不可变单行节点，并一次性生成局部坐标 `Arc<SubScene>` 供后续帧 O(1) 复用。
    pub fn new(
        id: RowSceneId,
        content_hash: u64,
        bounds: Rect,
        clip_rect: Option<Rect>,
        primitives: RowPrimitives,
    ) -> Self {
        let sub_scene = crate::scene_graph::SubScene::from_row_primitives(bounds, &primitives);
        Self {
            id,
            content_hash,
            bounds,
            clip_rect,
            primitives,
            sub_scene,
        }
    }

    /// 复用在后台线程已按 `(0, 0)` 局部坐标预建的 `Arc<SubScene>`，零 `SubScene` 重建挂载至屏幕坐标 `bounds`。
    #[inline]
    pub fn from_local_subscene(
        id: RowSceneId,
        content_hash: u64,
        bounds: Rect,
        clip_rect: Option<Rect>,
        local_primitives: &RowPrimitives,
        sub_scene: Arc<crate::scene_graph::SubScene>,
    ) -> Self {
        let primitives = local_primitives.shifted_xy(
            bounds.x,
            bounds.y,
            id.window_id,
            id.row_slot,
            clip_rect,
        );
        Self {
            id,
            content_hash,
            bounds,
            clip_rect,
            primitives,
            sub_scene,
        }
    }

    /// 复用既有局部坐标 `Arc<SubScene>`，仅将行槽位与纵向屏幕坐标平移至新位置（零图元重构建）。
    pub fn repositioned(&self, id: RowSceneId, bounds: Rect, clip_rect: Option<Rect>) -> Self {
        let dy = bounds.y - self.bounds.y;
        let primitives = if dy == 0.0 {
            self.primitives.clone()
        } else {
            self.primitives.shifted_y(dy)
        };
        Self {
            id,
            content_hash: self.content_hash,
            bounds,
            clip_rect,
            primitives,
            sub_scene: Arc::clone(&self.sub_scene),
        }
    }
}

/// 文本线装饰样式（覆盖 GNU Emacs 全部 5 种下划线样式以及上划线/删除线）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecorationStyle {
    Line,
    Wave { amplitude: f32, wavelength: f32 },
    Dots,
    Dashes,
    Double,
}

/// 独立文本线装饰原语。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecorationPrimitive {
    pub x0: f32,
    pub x1: f32,
    pub y: f32,
    pub thickness: f32,
    pub color: Color,
    pub style: DecorationStyle,
    pub clip_rect: Option<Rect>,
}

/// 单行原语已按严格 Z-order 预分桶，渲染线程无需再做 4 遍全帧扫描。
#[derive(Clone, Debug, Default)]
pub struct RowPrimitives {
    /// Layer 0: 行/字符/Stretch 背景块
    pub bg_quads: Vec<QuadPrimitive>,
    /// Layer 1: Box 边框与装饰背景
    pub border_quads: Vec<QuadPrimitive>,
    /// Layer 2: 行内媒体（图片 / Video / WPE WebKit / ShaderSurface）
    pub images: Vec<ImagePrimitive>,
    pub external_textures: Vec<ExternalTexturePrimitive>,
    /// Layer 3: 文字字形与 Fringe 位图（渲染端按 Atlas Page 分桶 Instanced Draw）
    pub text_glyphs: Vec<SceneTextGlyph>,
    pub fringes: Vec<FringePrimitive>,
    /// Layer 4: 独立线装饰（直线 / 波浪 / 点线 / 虚线 / 双线 / 上划线 / 删除线）
    pub decorations: Vec<DecorationPrimitive>,
    /// 兼容保留的旧装饰矩形列表
    pub decoration_quads: Vec<QuadPrimitive>,
}

impl RowPrimitives {
    /// 将行内原语的绝对 Y 坐标平移 `dy`（保留窗口级 `clip_rect` 不变），供平移行复用 `Arc<SubScene>` 时保持光标反色检索坐标一致。
    pub fn shifted_y(&self, dy: f32) -> Self {
        let mut out = self.clone();
        for q in &mut out.bg_quads {
            q.bounds.y += dy;
        }
        for q in &mut out.border_quads {
            q.bounds.y += dy;
        }
        for img in &mut out.images {
            img.dst_rect.y += dy;
        }
        for ext in &mut out.external_textures {
            ext.dst_rect.y += dy;
        }
        for g in &mut out.text_glyphs {
            g.y += dy;
            g.baseline += dy;
        }
        for fr in &mut out.fringes {
            fr.bounds.y += dy;
        }
        for d in &mut out.decorations {
            d.y += dy;
        }
        for q in &mut out.decoration_quads {
            q.bounds.y += dy;
        }
        out
    }

    /// 将 `(0, 0)` 局部坐标原语平移至屏幕坐标 `(dx, dy)` 并写入目标 `window_id`、`row_slot` 与 `clip_rect`。
    pub fn shifted_xy(
        &self,
        dx: f32,
        dy: f32,
        window_id: DisplayWindowId,
        row_slot: u32,
        clip_rect: Option<Rect>,
    ) -> Self {
        let mut out = self.clone();
        for q in &mut out.bg_quads {
            q.bounds.x += dx;
            q.bounds.y += dy;
            q.clip_rect = clip_rect;
        }
        for q in &mut out.border_quads {
            q.bounds.x += dx;
            q.bounds.y += dy;
            q.clip_rect = clip_rect;
        }
        for img in &mut out.images {
            img.dst_rect.x += dx;
            img.dst_rect.y += dy;
            img.clip_rect = clip_rect;
        }
        for ext in &mut out.external_textures {
            ext.dst_rect.x += dx;
            ext.dst_rect.y += dy;
            ext.clip_rect = clip_rect;
        }
        for (col_idx, g) in out.text_glyphs.iter_mut().enumerate() {
            g.slot_id = DisplaySlotId {
                window_id,
                row: row_slot,
                col: col_idx.min(u16::MAX as usize) as u16,
            };
            g.x += dx;
            g.y += dy;
            g.baseline += dy;
            g.clip_rect = clip_rect;
        }
        for fr in &mut out.fringes {
            fr.bounds.x += dx;
            fr.bounds.y += dy;
            fr.clip_rect = clip_rect;
        }
        for d in &mut out.decorations {
            d.x0 += dx;
            d.x1 += dx;
            d.y += dy;
            d.clip_rect = clip_rect;
        }
        for q in &mut out.decoration_quads {
            q.bounds.x += dx;
            q.bounds.y += dy;
            q.clip_rect = clip_rect;
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadKind {
    Solid = 0,
    RoundedBox = 1,
    WaveUnderline = 2,
    LinearGradient = 3,
    DropShadow = 4,
}

/// 统一 SDF 矩形原语（背景 / 选区 / 边框 / 圆角 / 波浪下划线 / 光标）。
#[derive(Clone, Copy, Debug)]
pub struct QuadPrimitive {
    pub bounds: Rect,
    pub clip_rect: Option<Rect>,
    pub fill_color: Color,
    pub border_color: Color,
    pub border_widths: [f32; 4],
    pub corner_radii: [f32; 4],
    pub kind: QuadKind,
    /// 波浪线专用参数 `[amplitude, wavelength, thickness]`。
    pub wave_params: [f32; 3],
}

impl QuadPrimitive {
    #[inline]
    pub fn solid(bounds: Rect, clip_rect: Option<Rect>, fill_color: Color) -> Self {
        Self {
            bounds,
            clip_rect,
            fill_color,
            border_color: Color::TRANSPARENT,
            border_widths: [0.0; 4],
            corner_radii: [0.0; 4],
            kind: QuadKind::Solid,
            wave_params: [0.0; 3],
        }
    }

    #[inline]
    pub fn wave(
        bounds: Rect,
        clip_rect: Option<Rect>,
        color: Color,
        amplitude: f32,
        wavelength: f32,
        thickness: f32,
    ) -> Self {
        Self {
            bounds,
            clip_rect,
            fill_color: color,
            border_color: Color::TRANSPARENT,
            border_widths: [0.0; 4],
            corner_radii: [0.0; 4],
            kind: QuadKind::WaveUnderline,
            wave_params: [amplitude, wavelength, thickness],
        }
    }

    /// 纵向线性渐变矩形（顶部 `top_color` → 底部 `bottom_color`，复用于 `bg_gradient`）。
    #[inline]
    pub fn linear_gradient(
        bounds: Rect,
        clip_rect: Option<Rect>,
        top_color: Color,
        bottom_color: Color,
    ) -> Self {
        Self {
            bounds,
            clip_rect,
            fill_color: top_color,
            border_color: bottom_color,
            border_widths: [0.0; 4],
            corner_radii: [0.0; 4],
            kind: QuadKind::LinearGradient,
            wave_params: [0.0; 3],
        }
    }

    /// SDF 柔和外阴影矩形（`bounds` 需包含外扩 `blur_sigma` 边距，零离屏绘制 ChildFrame/Menu 阴影）。
    #[inline]
    pub fn drop_shadow(
        bounds: Rect,
        clip_rect: Option<Rect>,
        color: Color,
        corner_radii: [f32; 4],
        blur_sigma: f32,
    ) -> Self {
        Self {
            bounds,
            clip_rect,
            fill_color: color,
            border_color: Color::TRANSPARENT,
            border_widths: [0.0; 4],
            corner_radii,
            kind: QuadKind::DropShadow,
            wave_params: [blur_sigma.max(0.5), 0.0, 0.0],
        }
    }
}

/// 行内单个文本字形或组合簇（渲染端直接按 `face_id + char/composed` 查 Atlas 并按页分桶）。
#[derive(Clone, Debug)]
pub struct SceneTextGlyph {
    pub slot_id: DisplaySlotId,
    pub ch: char,
    pub composed: Option<Box<str>>,
    pub x: f32,
    pub y: f32,
    pub baseline: f32,
    pub width: f32,
    pub height: f32,
    pub face_id: FaceId,
    pub fg: Color,
    pub bg: Color,
    pub font_size: f32,
    pub overstrike: bool,
    pub clip_rect: Option<Rect>,
}

#[derive(Clone, Copy, Debug)]
pub struct FringePrimitive {
    pub bounds: Rect,
    pub clip_rect: Option<Rect>,
    pub bitmap_index: u16,
    pub fg: Color,
    pub bg: Color,
    pub side: FringeSide,
    pub kind: FringeBitmapKind,
}

#[derive(Clone, Copy, Debug)]
pub struct ImagePrimitive {
    pub image_id: ImageId,
    pub dst_rect: Rect,
    pub source_rect: ImageSourceRect,
    pub clip_rect: Option<Rect>,
    pub fallback_bg: Color,
    pub presentation: ImageGlyphPresentation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExternalSurfaceKey {
    Video(VideoId),
    WebViewTexture(WebViewId),
    ShaderSurface(SurfaceId),
}

#[derive(Clone, Copy, Debug)]
pub struct ExternalTexturePrimitive {
    pub surface: ExternalSurfaceKey,
    pub dst_rect: Rect,
    pub clip_rect: Option<Rect>,
    pub opacity: f32,
    pub fallback_bg: Color,
}

#[derive(Clone, Copy, Debug)]
pub struct ScrollBarPrimitive {
    pub window_id: DisplayWindowId,
    pub horizontal: bool,
    pub bounds: Rect,
    pub clip_rect: Option<Rect>,
    pub thumb_start: f32,
    pub thumb_size: f32,
    pub track_color: Color,
    pub thumb_color: Color,
}

/// 原生平台子视图槽位（Windows WebView2 / macOS WKWebView）。
#[derive(Clone, Debug)]
pub struct NativeViewSlot {
    pub xwidget_id: XwidgetId,
    pub view_id: WebViewId,
    pub presentation: XwidgetPresentationGeometry<FrameSpace>,
}

/// 遍历 Scene 裁切树后输出的原生子视图精确几何指令。
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedNativeViewPlacement {
    pub view_id: WebViewId,
    pub target_bounds: Rect,
    pub visible_clip: Rect,
    pub occluded_rects: Vec<Rect>,
    pub visible: bool,
}

/// 单行复用缓存槽位：同时支持零 COW 的 O(1) 指针快路径与跳帧免疫的内容哈希路径。
struct CachedRowSceneEntry {
    node: Arc<RowSceneNode>,
    /// 不持有 Weak/Arc 引用，彻底避免触发 Layout 侧 `Arc::make_mut` 的 COW 搬移。
    row_ptr: usize,
    row_appearance_id: u64,
    row_glyph_count: usize,
    row_hash: u64,
    row_pixel_x_bits: u32,
    row_pixel_y_bits: u32,
    row_height_bits: u32,
    row_ascent_bits: u32,
    row_line_spacing_bits: u32,
    row_bounds: Rect,
    row_clip: Option<Rect>,
    char_w_bits: u32,
    char_h_bits: u32,
}

/// 跨帧行级 Scene 节点复用缓存（可由 Layout 侧或 Render 侧持有）。
#[derive(Default)]
pub struct RowSceneReuseCache {
    entries: FxHashMap<RowSceneId, CachedRowSceneEntry>,
    /// 按 `(window_id, role, content_hash)` 建立的内容寻址二级索引：
    /// 滚动或插删行导致行槽位与 `pixel_y` 变化时，可直接复用 `Arc<SubScene>`。
    by_content: FxHashMap<(DisplayWindowId, GlyphRowRole, u64), Arc<RowSceneNode>>,
    last_font_gen: Option<FontCatalogGeneration>,
    last_faces_sig: u64,
}

impl RowSceneReuseCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.by_content.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[inline]
fn geom_rect_to_rect(g: crate::geometry::GeometryRect<FrameSpace, crate::geometry::LogicalPixels>) -> Rect {
    Rect::new(g.x(), g.y(), g.width(), g.height())
}

#[inline]
fn hash_f32(h: &mut FxHasher, v: f32) {
    v.to_bits().hash(h);
}

#[inline]
fn hash_rect(h: &mut FxHasher, r: Rect) {
    hash_f32(h, r.x);
    hash_f32(h, r.y);
    hash_f32(h, r.width);
    hash_f32(h, r.height);
}

#[inline]
fn hash_glyph(h: &mut FxHasher, row: &GlyphRow, g: &Glyph) {
    g.face_id.hash(h);
    g.bidi_level.hash(h);
    g.wide.hash(h);
    hash_f32(h, g.pixel_width);
    hash_f32(h, g.pixel_height);
    hash_f32(h, g.pixel_ascent);
    hash_f32(h, g.vertical_offset_px);
    g.box_vertical_edges.hash_code().hash(h);
    g.padding.hash(h);
    match &g.glyph_type {
        crate::glyph_matrix::GlyphType::Char { ch } => {
            0u8.hash(h);
            ch.hash(h);
        }
        crate::glyph_matrix::GlyphType::Composite { text } => {
            1u8.hash(h);
            text.hash(h);
        }
        crate::glyph_matrix::GlyphType::AutomaticComposite { text, terminal } => {
            2u8.hash(h);
            text.hash(h);
            terminal.width_cols.hash(h);
            terminal.cells.len().hash(h);
            for cell in &terminal.cells {
                cell.base.hash(h);
                cell.extenders.hash(h);
                cell.width_cols.hash(h);
                cell.source_char_len.hash(h);
            }
        }
        crate::glyph_matrix::GlyphType::Stretch { width_cols } => {
            3u8.hash(h);
            width_cols.hash(h);
        }
        crate::glyph_matrix::GlyphType::Image {
            image_id,
            width_cols,
            source_rect,
            margins,
            opaque_background,
            presentation,
        } => {
            // 必须覆盖 `source_rect`（切片 UV）及边距/底色/展示态：
            // `insert-sliced-image`（如 Telega 大图与贴纸）的多行等高切片共享同一 `image_id`，
            // 漏哈希会导致滚动复用同一 `row_slot` 时错画旧切片。
            4u8.hash(h);
            image_id.hash(h);
            width_cols.hash(h);
            hash_f32(h, source_rect.x());
            hash_f32(h, source_rect.y());
            hash_f32(h, source_rect.width());
            hash_f32(h, source_rect.height());
            row.image_margins(*margins)
                .copied()
                .unwrap_or_default()
                .packed()
                .hash(h);
            opaque_background.packed().hash(h);
            presentation.packed().hash(h);
        }
        crate::glyph_matrix::GlyphType::Glyphless { ch, presentation } => {
            5u8.hash(h);
            ch.hash(h);
            (*presentation as u8).hash(h);
        }
        crate::glyph_matrix::GlyphType::Video {
            video_id,
            opacity,
            width_cols,
        } => {
            6u8.hash(h);
            video_id.hash(h);
            width_cols.hash(h);
            hash_f32(h, *opacity);
        }
        crate::glyph_matrix::GlyphType::Xwidget {
            xwidget_id,
            webview_id,
            width_cols,
            content,
        } => {
            7u8.hash(h);
            xwidget_id.hash(h);
            webview_id.hash(h);
            width_cols.hash(h);
            hash_f32(h, content.width_px());
            hash_f32(h, content.height_px());
        }
        crate::glyph_matrix::GlyphType::Surface {
            surface_id,
            width_cols,
        } => {
            8u8.hash(h);
            surface_id.hash(h);
            width_cols.hash(h);
        }
    }
}

/// 在不执行整行 `FrameGlyph` 展开的情况下，直接对 `GlyphRow` 原数据计算结构内容哈希。
/// 命中后整行直接 `Arc::clone` 复用，跳过整行物化与下游 GPU Instance 重编。
/// 判断行内是否存在依赖绝对 `row.pixel_y` 换算局部 `clip_rect` 的纹理/Fringe 图元。
///
/// 普通正文行（字符、背景块、边框、装饰线）均由外层 `SceneNode::Clip(row.clip_rect)` 裁切，
/// 其局部 `SubScene` 完全平移不变；仅含 Fringe 位图或媒体纹理的行保留对 `pixel_y` 的哈希依赖。
#[inline]
fn row_has_y_dependent_inner_clip(row: &GlyphRow) -> bool {
    row.left_fringe_bitmap.is_some()
        || row.right_fringe_bitmap.is_some()
        || row.overlay_arrow_bitmap.is_some()
        || row.glyphs.iter().flatten().any(|g| {
            matches!(
                g.glyph_type,
                crate::GlyphType::Image { .. }
                    | crate::GlyphType::Video { .. }
                    | crate::GlyphType::Xwidget { .. }
                    | crate::GlyphType::Surface { .. }
            )
        })
}

pub fn compute_glyph_row_hash(
    row: &GlyphRow,
    row_bounds: Rect,
    clip: Option<Rect>,
    char_w: f32,
    char_h: f32,
) -> u64 {
    let mut h = FxHasher::default();
    row.enabled.hash(&mut h);
    row.role.hash(&mut h);
    row.mode_line.hash(&mut h);
    row.reversed_p.hash(&mut h);
    row.start_col.hash(&mut h);
    hash_f32(&mut h, row.pixel_x);
    if row_has_y_dependent_inner_clip(row) {
        hash_f32(&mut h, row.pixel_y);
    }
    hash_f32(&mut h, row.height_px);
    hash_f32(&mut h, row.line_spacing_px);
    hash_f32(&mut h, row.ascent_px);
    hash_rect(&mut h, row_bounds);
    if let Some(c) = clip {
        1u8.hash(&mut h);
        hash_rect(&mut h, c);
    } else {
        0u8.hash(&mut h);
    }
    hash_f32(&mut h, char_w);
    hash_f32(&mut h, char_h);
    row.left_fringe_bitmap.hash(&mut h);
    row.right_fringe_bitmap.hash(&mut h);
    row.overlay_arrow_bitmap.hash(&mut h);
    for area in &row.glyphs {
        area.len().hash(&mut h);
        for g in area {
            hash_glyph(&mut h, row, g);
        }
    }
    h.finish()
}

fn push_frame_glyph_into_row<'a>(
    state: &'a FrameDisplayState,
    glyph: FrameGlyph,
    prims: &mut RowPrimitives,
    native_views: &mut Vec<NativeViewSlot>,
    active_dynamic: &mut ActiveDynamicSurfaces,
    last_face: &mut Option<(FaceId, &'a crate::face::Face)>,
) {
    match glyph {
        FrameGlyph::Char {
            slot_id,
            char: ch,
            composed,
            x,
            y,
            baseline,
            width,
            height,
            face_id,
            clip_rect,
            ..
        } => {
            let face_opt = match *last_face {
                Some((cached_id, f)) if cached_id == face_id => Some(f),
                _ => {
                    let fetched = state.faces.get(&face_id);
                    if let Some(f) = fetched {
                        *last_face = Some((face_id, f));
                    }
                    fetched
                }
            };
            let (fg, bg, font_size, underline, ul_color, strike, strike_color, overline, ol_color, ul_pos, ul_thick) =
                if let Some(f) = face_opt {
                    (
                        f.foreground,
                        f.background,
                        f.font_size,
                        f.underline_style,
                        f.underline_color,
                        f.attributes.contains(FaceAttributes::STRIKE_THROUGH),
                        f.strike_through_color,
                        f.attributes.contains(FaceAttributes::OVERLINE),
                        f.overline_color,
                        f.underline_placement,
                        f.underline_thickness as f32,
                    )
                } else {
                    (
                        Color::WHITE,
                        state.background,
                        state.font_pixel_size,
                        UnderlineStyle::None,
                        None,
                        false,
                        None,
                        false,
                        None,
                        Default::default(),
                        1.0,
                    )
                };

            // 非默认背景色的字符单元写入背景层，与相邻同色背景在着色器/实例化层高效绘制
            if bg != state.background && bg.a > 0.0 {
                prims.bg_quads.push(QuadPrimitive::solid(
                    Rect::new(x, y, width, height),
                    clip_rect,
                    bg,
                ));
            }

            prims.text_glyphs.push(SceneTextGlyph {
                slot_id,
                ch,
                composed,
                x,
                y,
                baseline,
                width,
                height,
                face_id,
                fg,
                bg,
                font_size,
                overstrike: false,
                clip_rect,
            });

            if underline != UnderlineStyle::None {
                let col = ul_color.unwrap_or(fg);
                let geom = ul_pos.resolve(y, height, baseline, ul_thick);
                let thickness = geom.thickness.max(1.0);
                let style = match underline {
                    UnderlineStyle::Wave => DecorationStyle::Wave {
                        amplitude: 2.0,
                        wavelength: 8.0,
                    },
                    UnderlineStyle::Double => DecorationStyle::Double,
                    UnderlineStyle::Dotted => DecorationStyle::Dots,
                    UnderlineStyle::Dashed => DecorationStyle::Dashes,
                    UnderlineStyle::Line | UnderlineStyle::None => DecorationStyle::Line,
                };
                let deco_y = if matches!(style, DecorationStyle::Wave { .. }) {
                    geom.top_y + thickness * 0.5
                } else {
                    geom.top_y
                };
                prims.decorations.push(DecorationPrimitive {
                    x0: x,
                    x1: x + width,
                    y: deco_y,
                    thickness,
                    color: col,
                    style,
                    clip_rect,
                });
            }
            if strike {
                let col = strike_color.unwrap_or(fg);
                prims.decorations.push(DecorationPrimitive {
                    x0: x,
                    x1: x + width,
                    y: y + height * 0.5,
                    thickness: 1.0,
                    color: col,
                    style: DecorationStyle::Line,
                    clip_rect,
                });
            }
            if overline {
                let col = ol_color.unwrap_or(fg);
                prims.decorations.push(DecorationPrimitive {
                    x0: x,
                    x1: x + width,
                    y,
                    thickness: 1.0,
                    color: col,
                    style: DecorationStyle::Line,
                    clip_rect,
                });
            }
        }
        FrameGlyph::Stretch {
            x,
            y,
            width,
            height,
            bg,
            clip_rect,
            ..
        } => {
            if bg.a > 0.0 {
                prims.bg_quads.push(QuadPrimitive::solid(
                    Rect::new(x, y, width, height),
                    clip_rect,
                    bg,
                ));
            }
        }
        FrameGlyph::Image {
            image_id,
            source_rect,
            x,
            y,
            width,
            height,
            clip_rect,
            face_id,
            presentation,
            ..
        } => {
            let fallback_bg = state
                .faces
                .get(&face_id)
                .map(|f| f.background)
                .unwrap_or(state.background);
            prims.images.push(ImagePrimitive {
                image_id,
                dst_rect: Rect::new(x, y, width, height),
                source_rect,
                clip_rect,
                fallback_bg,
                presentation,
            });
        }
        FrameGlyph::Video {
            video_id,
            x,
            y,
            width,
            height,
            opacity,
            clip_rect,
            face_id,
            ..
        } => {
            let fallback_bg = state
                .faces
                .get(&face_id)
                .map(|f| f.background)
                .unwrap_or(state.background);
            if !active_dynamic.videos.contains(&video_id) {
                active_dynamic.videos.push(video_id);
            }
            prims.external_textures.push(ExternalTexturePrimitive {
                surface: ExternalSurfaceKey::Video(video_id),
                dst_rect: Rect::new(x, y, width, height),
                clip_rect,
                opacity,
                fallback_bg,
            });
        }
        FrameGlyph::Xwidget {
            xwidget_id,
            webview_id,
            presentation,
            face_id,
            ..
        } => {
            let fallback_bg = state
                .faces
                .get(&face_id)
                .map(|f| f.background)
                .unwrap_or(state.background);
            if !active_dynamic.texture_webviews.contains(&webview_id) {
                active_dynamic.texture_webviews.push(webview_id);
            }
            let bounds = geom_rect_to_rect(presentation.content_rect());
            let clip = presentation.clip_rect().map(geom_rect_to_rect);
            prims.external_textures.push(ExternalTexturePrimitive {
                surface: ExternalSurfaceKey::WebViewTexture(webview_id),
                dst_rect: bounds,
                clip_rect: clip,
                opacity: 1.0,
                fallback_bg,
            });
            native_views.push(NativeViewSlot {
                xwidget_id,
                view_id: webview_id,
                presentation,
            });
        }
        FrameGlyph::Surface {
            surface_id,
            x,
            y,
            width,
            height,
            clip_rect,
            face_id,
            ..
        } => {
            let fallback_bg = state
                .faces
                .get(&face_id)
                .map(|f| f.background)
                .unwrap_or(state.background);
            if !active_dynamic.shader_surfaces.contains(&surface_id) {
                active_dynamic.shader_surfaces.push(surface_id);
            }
            prims.external_textures.push(ExternalTexturePrimitive {
                surface: ExternalSurfaceKey::ShaderSurface(surface_id),
                dst_rect: Rect::new(x, y, width, height),
                clip_rect,
                opacity: 1.0,
                fallback_bg,
            });
        }
        FrameGlyph::FringeBitmap {
            x,
            y,
            width,
            height,
            bitmap_index,
            face_id,
            side,
            kind,
            clip_rect,
            ..
        } => {
            let (fg, bg) = state
                .faces
                .get(&face_id)
                .map(|f| (f.foreground, f.background))
                .unwrap_or((Color::WHITE, state.background));
            prims.fringes.push(FringePrimitive {
                bounds: Rect::new(x, y, width, height),
                clip_rect,
                bitmap_index,
                fg,
                bg,
                side,
                kind,
            });
        }
        FrameGlyph::Background { bounds, color } => {
            prims.bg_quads.push(QuadPrimitive::solid(bounds, None, color));
        }
        FrameGlyph::Border {
            x,
            y,
            width,
            height,
            color,
            clip_rect,
            ..
        } => {
            prims.border_quads.push(QuadPrimitive::solid(
                Rect::new(x, y, width, height),
                clip_rect,
                color,
            ));
        }
        FrameGlyph::ScrollBar { .. } => {}
        #[cfg(feature = "neo-term")]
        FrameGlyph::Terminal { .. } => {}
    }
}

fn convert_cursor_item(c: &CursorItem) -> WindowCursor {
    WindowCursor {
        window_id: c.window_id,
        slot_id: c.slot_id,
        x: c.x,
        y: c.y,
        width: c.width,
        height: c.height,
        style: c.style,
        color: c.color,
        cursor_fg: c.cursor_fg,
        ascent: c.ascent,
        active: false,
        clip_window_id: c.clip_window_id,
    }
}

/// 计算整帧 Face 映射的顺序无关轻量签名（用于检测主题切换或 Face 样式变更）。
fn compute_faces_signature(faces: &FrameFaceMap) -> u64 {
    let mut acc = faces.len() as u64;
    for (id, f) in faces.iter() {
        let mut h = FxHasher::default();
        id.get().hash(&mut h);
        hash_f32(&mut h, f.foreground.r);
        hash_f32(&mut h, f.foreground.g);
        hash_f32(&mut h, f.foreground.b);
        hash_f32(&mut h, f.foreground.a);
        hash_f32(&mut h, f.background.r);
        hash_f32(&mut h, f.background.g);
        hash_f32(&mut h, f.background.b);
        hash_f32(&mut h, f.background.a);
        hash_f32(&mut h, f.font_size);
        f.attributes.bits().hash(&mut h);
        std::mem::discriminant(&f.underline_style).hash(&mut h);
        f.default_resolved_font_id.hash(&mut h);
        acc ^= h.finish().rotate_left((id.get() & 63) as u32);
    }
    acc
}

impl FrameDisplayState {
    /// 直接从 `FrameDisplayState` 增量构建不可变 `FrameScene`（不经过整帧 `materialize()` 扁平拷贝）。
    /// 未变化的行优先走 `Weak<GlyphRow>` O(1) 指针复用，再回退内容寻址 `Arc<RowSceneNode>` 复用。
    pub fn to_scene(&self, reuse: &mut RowSceneReuseCache) -> Arc<FrameScene> {
        let faces_sig = compute_faces_signature(&self.faces);
        if reuse.last_font_gen != Some(self.font_catalog_generation)
            || reuse.last_faces_sig != faces_sig
        {
            reuse.entries.clear();
            reuse.last_font_gen = Some(self.font_catalog_generation);
            reuse.last_faces_sig = faces_sig;
        }

        let mut build_stats = SceneBuildStats::default();
        let mut active_dynamic = ActiveDynamicSurfaces::default();
        let mut next_cache: FxHashMap<RowSceneId, CachedRowSceneEntry> =
            FxHashMap::with_capacity_and_hasher(reuse.entries.len().max(64), Default::default());
        let mut next_by_content: FxHashMap<(DisplayWindowId, GlyphRowRole, u64), Arc<RowSceneNode>> =
            FxHashMap::with_capacity_and_hasher(reuse.by_content.len().max(64), Default::default());

        // 1. 帧级背景块
        let mut background_quads = Vec::with_capacity(
            self.backgrounds.len() + self.face_fills.len() + self.fringe_backgrounds.len(),
        );
        for bg in &self.backgrounds {
            background_quads.push(QuadPrimitive::solid(bg.bounds, None, bg.color));
        }
        for fill in &self.face_fills {
            let color = self
                .faces
                .get(&fill.face_id)
                .map(|f| f.background)
                .unwrap_or(self.background);
            background_quads.push(QuadPrimitive::solid(fill.bounds, None, color));
        }
        for bg in &self.fringe_backgrounds {
            background_quads.push(QuadPrimitive::solid(bg.bounds, None, bg.color));
        }

        // 2. 帧级 Chrome 行
        let mut frame_chrome = Vec::new();
        for (band_idx, band) in self.frame_chrome.bands().iter().enumerate() {
            let FrameChromeContent::DisplayRow(content) = band.content() else {
                continue;
            };
            let bounds = band.bounds().raw();
            let row = content.row();
            if !row.enabled {
                continue;
            }
            let row_id = RowSceneId {
                window_id: DisplayWindowId::new(0),
                role: row.role,
                row_slot: band_idx as u32,
            };
            let hash = compute_glyph_row_hash(row, bounds, Some(bounds), self.char_width, self.char_height)
                ^ faces_sig;
            build_stats.total_rows += 1;
            if let Some(prev) = reuse.entries.get(&row_id)
                && prev.node.content_hash == hash
                && prev.row_bounds == bounds
            {
                build_stats.reused_rows += 1;
                frame_chrome.push(Arc::clone(&prev.node));
                next_cache.insert(
                    row_id,
                    CachedRowSceneEntry {
                        node: Arc::clone(&prev.node),
                        row_ptr: 0,
                        row_appearance_id: 0,
                        row_glyph_count: 0,
                        row_hash: 0,
                        row_pixel_x_bits: 0,
                        row_pixel_y_bits: 0,
                        row_height_bits: 0,
                        row_ascent_bits: 0,
                        row_line_spacing_bits: 0,
                        row_bounds: bounds,
                        row_clip: Some(bounds),
                        char_w_bits: self.char_width.to_bits(),
                        char_h_bits: self.char_height.to_bits(),
                    },
                );
                continue;
            }
            let mut prims = RowPrimitives::default();
            let mut ignored_views = Vec::new();
            let mut last_face = None;
            let row_index = band.canonical_row(self.char_height);
            self.for_each_grid_row_glyph(
                DisplayWindowId::new(0),
                row_index,
                row,
                bounds,
                GlyphRowAreaLayout::unpartitioned(bounds, bounds),
                self.char_width,
                self.char_height,
                &mut |g| {
                    push_frame_glyph_into_row(
                        self,
                        g,
                        &mut prims,
                        &mut ignored_views,
                        &mut active_dynamic,
                        &mut last_face,
                    );
                },
            );
            let node = Arc::new(RowSceneNode::new(
                row_id,
                hash,
                bounds,
                Some(bounds),
                prims,
            ));
            build_stats.rebuilt_rows += 1;
            next_cache.insert(
                row_id,
                CachedRowSceneEntry {
                    node: Arc::clone(&node),
                    row_ptr: 0,
                    row_appearance_id: 0,
                    row_glyph_count: 0,
                    row_hash: 0,
                    row_pixel_x_bits: 0,
                    row_pixel_y_bits: 0,
                    row_height_bits: 0,
                    row_ascent_bits: 0,
                    row_line_spacing_bits: 0,
                    row_bounds: bounds,
                    row_clip: Some(bounds),
                    char_w_bits: self.char_width.to_bits(),
                    char_h_bits: self.char_height.to_bits(),
                },
            );
            frame_chrome.push(node);
        }

        // 3. 逐窗口增量构建 WindowSceneNode（未变行直接 Arc::clone）
        let mut windows = Vec::with_capacity(self.window_matrices.len());
        for entry in &self.window_matrices {
            let body_clip = entry.text_area_clip_rect();
            let mut body_rows = Vec::with_capacity(entry.matrix.rows.len());
            let mut chrome_rows = Vec::new();
            let mut native_views = Vec::new();

            for (row_idx, matrix_row) in entry.matrix.rows.iter().enumerate() {
                let glyph_row: &GlyphRow = matrix_row;
                if !glyph_row.enabled {
                    continue;
                }
                let row_bounds = entry.row_pixel_bounds(glyph_row.role);
                let row_clip = if glyph_row.role == GlyphRowRole::Text {
                    Some(body_clip)
                } else {
                    Some(row_bounds)
                };
                let char_w = if entry.matrix.ncols > 0 {
                    row_bounds.width / entry.matrix.ncols as f32
                } else {
                    self.char_width
                };
                let char_w_bits = char_w.to_bits();
                let char_h_bits = self.char_height.to_bits();
                let row_id = RowSceneId {
                    window_id: entry.window_id,
                    role: glyph_row.role,
                    row_slot: row_idx as u32,
                };
                build_stats.total_rows += 1;

                // O(1) 快速复用路径：Layout 标记该行未改（RowDamage::Reused）且底层 GlyphRow 指针、
                // 外观身份、字形数、布局哈希、行级几何（pixel_x/y/height/ascent/line_spacing）
                // 与窗口裁剪几何完全一致时，跳过逐字符哈希与物化，直接复用旧 RowSceneNode。
                let cur_ptr = matrix_row.as_ptr() as usize;
                let cur_appearance_id = glyph_row.appearance_id();
                let cur_glyph_count = glyph_row.total_glyphs();
                let cur_row_hash = glyph_row.hash;
                let cur_pixel_x_bits = glyph_row.pixel_x.to_bits();
                let cur_pixel_y_bits = glyph_row.pixel_y.to_bits();
                let cur_height_bits = glyph_row.height_px.to_bits();
                let cur_ascent_bits = glyph_row.ascent_px.to_bits();
                let cur_line_spacing_bits = glyph_row.line_spacing_px.to_bits();
                let prev_entry = reuse.entries.get(&row_id);
                let fast_ptr_hit = prev_entry.is_some_and(|prev| {
                    matches!(
                        entry.matrix.row_damage(row_idx),
                        crate::glyph_matrix::RowDamage::Reused
                    ) && prev.row_ptr == cur_ptr
                        && prev.row_appearance_id == cur_appearance_id
                        && prev.row_glyph_count == cur_glyph_count
                        && prev.row_hash == cur_row_hash
                        && prev.row_pixel_x_bits == cur_pixel_x_bits
                        && prev.row_pixel_y_bits == cur_pixel_y_bits
                        && prev.row_height_bits == cur_height_bits
                        && prev.row_ascent_bits == cur_ascent_bits
                        && prev.row_line_spacing_bits == cur_line_spacing_bits
                        && prev.row_bounds == row_bounds
                        && prev.row_clip == row_clip
                        && prev.char_w_bits == char_w_bits
                        && prev.char_h_bits == char_h_bits
                });

                let row_y = if glyph_row.height_px > 0.0 {
                    row_bounds.y + glyph_row.pixel_y
                } else {
                    row_bounds.y + row_idx as f32 * self.char_height
                };
                let row_h = if glyph_row.height_px > 0.0 {
                    glyph_row.height_px
                } else {
                    self.char_height
                };
                let new_node_bounds = Rect::new(row_bounds.x, row_y, row_bounds.width, row_h);
                let y_dependent_clip = row_has_y_dependent_inner_clip(glyph_row);

                let mut computed_hash: Option<u64> = None;
                let reused_node: Option<Arc<RowSceneNode>> = if fast_ptr_hit {
                    prev_entry.map(|p| Arc::clone(&p.node))
                } else {
                    let hash =
                        compute_glyph_row_hash(glyph_row, row_bounds, row_clip, char_w, self.char_height)
                            ^ faces_sig;
                    computed_hash = Some(hash);
                    if let Some(prev) = prev_entry
                        && prev.node.content_hash == hash
                        && prev.row_pixel_y_bits == cur_pixel_y_bits
                        && prev.row_bounds == row_bounds
                        && prev.row_clip == row_clip
                        && prev.node.bounds == new_node_bounds
                    {
                        Some(Arc::clone(&prev.node))
                    } else if !y_dependent_clip
                        && let Some(prev_node) =
                            reuse.by_content.get(&(entry.window_id, glyph_row.role, hash))
                        && prev_node.bounds.x.to_bits() == new_node_bounds.x.to_bits()
                        && prev_node.bounds.width.to_bits() == new_node_bounds.width.to_bits()
                        && prev_node.bounds.height.to_bits() == new_node_bounds.height.to_bits()
                    {
                        // 跨槽位/平移行内容寻址命中：复用局部 `Arc<SubScene>`，仅更新行槽位与纵向位置。
                        Some(Arc::new(prev_node.repositioned(
                            row_id,
                            new_node_bounds,
                            row_clip,
                        )))
                    } else {
                        None
                    }
                };

                let node = if let Some(prev_node) = reused_node {
                    // 复用的行若含动态外部表面，也要登记到 active_dynamic_surfaces
                    for ext in &prev_node.primitives.external_textures {
                        match ext.surface {
                            ExternalSurfaceKey::Video(id) => {
                                if !active_dynamic.videos.contains(&id) {
                                    active_dynamic.videos.push(id);
                                }
                            }
                            ExternalSurfaceKey::WebViewTexture(id) => {
                                if !active_dynamic.texture_webviews.contains(&id) {
                                    active_dynamic.texture_webviews.push(id);
                                }
                            }
                            ExternalSurfaceKey::ShaderSurface(id) => {
                                if !active_dynamic.shader_surfaces.contains(&id) {
                                    active_dynamic.shader_surfaces.push(id);
                                }
                            }
                        }
                    }
                    build_stats.reused_rows += 1;
                    prev_node
                } else {
                    let hash = computed_hash.unwrap_or_else(|| {
                        compute_glyph_row_hash(
                            glyph_row,
                            row_bounds,
                            row_clip,
                            char_w,
                            self.char_height,
                        ) ^ faces_sig
                    });
                    let mut prims = RowPrimitives::default();
                    let mut last_face = None;
                    // O(1) 单行流式直出：直接展开并归类到 RowPrimitives，零中间 Vec 分配
                    self.for_each_window_row_glyph(entry, row_idx, glyph_row, &mut |g| {
                        push_frame_glyph_into_row(
                            self,
                            g,
                            &mut prims,
                            &mut native_views,
                            &mut active_dynamic,
                            &mut last_face,
                        );
                    });
                    build_stats.rebuilt_rows += 1;
                    Arc::new(RowSceneNode::new(
                        row_id,
                        hash,
                        new_node_bounds,
                        row_clip,
                        prims,
                    ))
                };

                if !y_dependent_clip {
                    next_by_content.insert(
                        (entry.window_id, glyph_row.role, node.content_hash),
                        Arc::clone(&node),
                    );
                }

                next_cache.insert(
                    row_id,
                    CachedRowSceneEntry {
                        node: Arc::clone(&node),
                        row_ptr: cur_ptr,
                        row_appearance_id: cur_appearance_id,
                        row_glyph_count: cur_glyph_count,
                        row_hash: cur_row_hash,
                        row_pixel_x_bits: cur_pixel_x_bits,
                        row_pixel_y_bits: cur_pixel_y_bits,
                        row_height_bits: cur_height_bits,
                        row_ascent_bits: cur_ascent_bits,
                        row_line_spacing_bits: cur_line_spacing_bits,
                        row_bounds,
                        row_clip,
                        char_w_bits,
                        char_h_bits,
                    },
                );
                if glyph_row.role == GlyphRowRole::Text {
                    body_rows.push(node);
                } else {
                    chrome_rows.push(node);
                }
            }

            windows.push(WindowSceneNode {
                window_id: entry.window_id,
                outer_bounds: entry.pixel_bounds,
                body_clip,
                scroll_offset_px: Point::ZERO,
                is_selected: entry.selected,
                body_rows,
                chrome_rows,
                native_views,
                layer_effect: None,
            });
        }

        reuse.entries = next_cache;
        reuse.by_content = next_by_content;

        // 4. 分割线、滚动条与光标
        let frame_borders = self
            .borders
            .iter()
            .map(|b| QuadPrimitive::solid(Rect::new(b.x, b.y, b.width, b.height), None, b.color))
            .collect();
        let scroll_bars = self
            .scroll_bars
            .iter()
            .map(|sb| ScrollBarPrimitive {
                window_id: sb.window_id,
                horizontal: sb.horizontal,
                bounds: Rect::new(sb.x, sb.y, sb.width, sb.height),
                clip_rect: sb.clip_rect,
                thumb_start: sb.thumb_start,
                thumb_size: sb.thumb_size,
                track_color: sb.track_color,
                thumb_color: sb.thumb_color,
            })
            .collect();

        let mut cursors: Vec<WindowCursor> = self
            .cursors
            .iter()
            .map(|c| {
                let mut wc = convert_cursor_item(c);
                let (style, (x, y, width, height)) = self.resolve_cursor_draw_rect(
                    wc.slot_id,
                    wc.style,
                    (wc.x, wc.y, wc.width, wc.height),
                    false,
                );
                wc.style = style;
                wc.x = x;
                wc.y = y;
                wc.width = width;
                wc.height = height;
                wc
            })
            .collect();
        if let Some(phys) = &self.phys_cursor {
            let (style, (x, y, width, height)) = self.resolve_cursor_draw_rect(
                phys.slot_id,
                phys.style,
                (phys.x, phys.y, phys.width, phys.height),
                true,
            );
            let clamped_ascent = phys.ascent.min(height).max(1.0);
            let entry = WindowCursor {
                window_id: phys.window_id,
                slot_id: phys.slot_id,
                x,
                y,
                width,
                height,
                style,
                color: phys.color,
                cursor_fg: phys.cursor_fg,
                ascent: clamped_ascent,
                active: true,
                clip_window_id: Some(phys.window_id),
            };
            if let Some(existing) = cursors
                .iter_mut()
                .find(|c| c.active && c.window_id == entry.window_id)
            {
                *existing = entry;
            } else {
                cursors.push(entry);
            }
        }

        let resources = Arc::new(FrameSceneResources {
            faces: self.faces.clone(),
            fonts: self.fonts.clone(),
            char_fonts: self.char_fonts.clone(),
            shaped_clusters: self.shaped_clusters.clone(),
            fringe_bitmaps: self.fringe_bitmaps.clone(),
        });

        Arc::new(FrameScene {
            presentation_id: self.presentation_id,
            frame_id: self.frame_placement.frame(),
            size_px: Size::new(self.frame_pixel_width, self.frame_pixel_height),
            char_width: self.char_width,
            char_height: self.char_height,
            font_pixel_size: self.font_pixel_size,
            background: self.background,
            background_alpha: self.background_alpha,
            font_catalog_generation: self.font_catalog_generation,
            desktop_font_render_options: self.desktop_font_render_options,
            resources,
            background_quads,
            frame_chrome,
            windows,
            frame_borders,
            scroll_bars,
            cursors,
            active_dynamic_surfaces: active_dynamic,
            build_stats,
            input_checkpoint: self.input_checkpoint.clone(),
        })
    }
}

/// 解析本帧所有原生子视图的最终裁剪矩形与遮挡列表。
pub fn resolve_native_view_placements(
    scene: &FrameScene,
    child_frame_occluders: &[Rect],
) -> Vec<ResolvedNativeViewPlacement> {
    let mut out = Vec::new();
    for win in &scene.windows {
        for slot in &win.native_views {
            let target_bounds = geom_rect_to_rect(slot.presentation.content_rect());
            let clip = win.body_clip;
            let x0 = target_bounds.x.max(clip.x);
            let y0 = target_bounds.y.max(clip.y);
            let x1 = (target_bounds.x + target_bounds.width).min(clip.x + clip.width);
            let y1 = (target_bounds.y + target_bounds.height).min(clip.y + clip.height);
            let visible = x1 > x0 && y1 > y0;
            let visible_clip = if visible {
                Rect::new(x0, y0, x1 - x0, y1 - y0)
            } else {
                Rect::ZERO
            };
            let occluded_rects = if visible {
                child_frame_occluders
                    .iter()
                    .filter_map(|occ| {
                        let ox0 = visible_clip.x.max(occ.x);
                        let oy0 = visible_clip.y.max(occ.y);
                        let ox1 = (visible_clip.x + visible_clip.width).min(occ.x + occ.width);
                        let oy1 = (visible_clip.y + visible_clip.height).min(occ.y + occ.height);
                        (ox1 > ox0 && oy1 > oy0).then(|| Rect::new(ox0, oy0, ox1 - ox0, oy1 - oy0))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            out.push(ResolvedNativeViewPlacement {
                view_id: slot.view_id,
                target_bounds,
                visible_clip,
                occluded_rects,
                visible,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glyph_matrix::{GlyphMatrix, GlyphType, MatrixRow, WindowMatrixEntry};

    #[test]
    fn scene_ir_reuses_unchanged_rows_across_frames_and_rebuilds_only_dirty_row() {
        let mut state = FrameDisplayState::new(80, 24, 8.0, 16.0);
        let mut matrix = GlyphMatrix::new(20, 80);
        for r in 0..20 {
            let row = MatrixRow::make_mut(&mut matrix.rows[r]);
            row.enabled = true;
            row.role = GlyphRowRole::Text;
            row.pixel_y = r as f32 * 16.0;
            row.height_px = 16.0;
            row.ascent_px = 12.0;
            for c in 0..40 {
                let mut g = Glyph::char(
                    (b'a' + ((r + c) % 26) as u8) as char,
                    FaceId::new(0),
                    r * 80 + c,
                );
                g.pixel_width = 8.0;
                row.glyphs[1].push(g);
            }
        }
        let bounds = Rect::new(0.0, 0.0, 640.0, 320.0);
        state.window_matrices.push(WindowMatrixEntry {
            window_id: DisplayWindowId::new(1),
            matrix,
            pixel_bounds: bounds,
            text_pixel_bounds: bounds,
            text_clip_bounds: Some(bounds),
            selected: true,
        });

        let mut reuse = RowSceneReuseCache::new();
        let scene1 = state.to_scene(&mut reuse);
        assert_eq!(scene1.build_stats.total_rows, 20);
        assert_eq!(scene1.build_stats.reused_rows, 0);
        assert_eq!(scene1.build_stats.rebuilt_rows, 20);

        // 仅修改第 5 行的 1 个字符：其余 19 行应 100% O(1) Arc 指针复用
        MatrixRow::make_mut(&mut state.window_matrices[0].matrix.rows[5]).glyphs[1][0].glyph_type =
            GlyphType::Char { ch: '中' };
        let scene2 = state.to_scene(&mut reuse);
        assert_eq!(scene2.build_stats.total_rows, 20);
        assert_eq!(scene2.build_stats.reused_rows, 19);
        assert_eq!(scene2.build_stats.rebuilt_rows, 1);
        assert!(Arc::ptr_eq(
            &scene1.windows[0].body_rows[0],
            &scene2.windows[0].body_rows[0]
        ));
        assert!(!Arc::ptr_eq(
            &scene1.windows[0].body_rows[5],
            &scene2.windows[0].body_rows[5]
        ));
    }

    #[test]
    fn scene_ir_pointer_fast_path_face_invalidation_and_zero_cow() {
        use crate::face::Face;
        use crate::glyph_matrix::RowDamage;

        let mut state = FrameDisplayState::new(80, 24, 8.0, 16.0);
        state.faces.insert(FaceId::new(0), Face::new(FaceId::new(0)));
        let mut matrix = GlyphMatrix::new(10, 80);
        for r in 0..10 {
            let row = MatrixRow::make_mut(&mut matrix.rows[r]);
            row.enabled = true;
            row.role = GlyphRowRole::Text;
            row.pixel_y = r as f32 * 16.0;
            row.height_px = 16.0;
            row.ascent_px = 12.0;
            for c in 0..30 {
                let mut g = Glyph::char('x', FaceId::new(0), r * 80 + c);
                g.pixel_width = 8.0;
                row.glyphs[1].push(g);
            }
            matrix.set_row_damage(r, RowDamage::Reused);
        }
        let bounds = Rect::new(0.0, 0.0, 640.0, 160.0);
        state.window_matrices.push(WindowMatrixEntry {
            window_id: DisplayWindowId::new(1),
            matrix,
            pixel_bounds: bounds,
            text_pixel_bounds: bounds,
            text_clip_bounds: Some(bounds),
            selected: true,
        });

        let mut reuse = RowSceneReuseCache::new();
        let scene1 = state.to_scene(&mut reuse);
        assert_eq!(scene1.build_stats.rebuilt_rows, 10);

        // 校验 Weak 缓存不会拉高 MatrixRow 的强引用计数（避免触发 Layout COW 拷贝）
        let ptr_before = state.window_matrices[0].matrix.rows[0].as_ptr();
        let _ = MatrixRow::make_mut(&mut state.window_matrices[0].matrix.rows[0]);
        assert_eq!(
            ptr_before,
            state.window_matrices[0].matrix.rows[0].as_ptr(),
            "RowSceneReuseCache 持有 Weak 引用不得引发 Arc::make_mut COW 拷贝"
        );

        // O(1) Reused 指针快路径应 100% 复用全部 10 行
        let scene2 = state.to_scene(&mut reuse);
        assert_eq!(scene2.build_stats.reused_rows, 10);
        assert_eq!(scene2.build_stats.rebuilt_rows, 0);

        // 修改 Face 前景色后，签名改变应自动重建全部行以防陈旧样式
        state.faces.get_mut(&FaceId::new(0)).unwrap().foreground = Color::rgb(1.0, 0.2, 0.2);
        let scene3 = state.to_scene(&mut reuse);
        assert_eq!(scene3.build_stats.rebuilt_rows, 10);
        assert_eq!(scene3.build_stats.reused_rows, 0);
    }

    #[test]
    fn bench_materialize_vs_scene_ir_cpu_60x120() {
        use crate::face::Face;
        use crate::glyph_matrix::RowDamage;
        use std::time::Instant;

        let rows = 60usize;
        let cols = 120usize;
        let mut state = FrameDisplayState::new(cols, rows, 8.0, 16.0);
        state.faces.insert(FaceId::new(0), Face::new(FaceId::new(0)));
        let mut matrix = GlyphMatrix::new(rows, cols);
        for r in 0..rows {
            let row = MatrixRow::make_mut(&mut matrix.rows[r]);
            row.enabled = true;
            row.role = GlyphRowRole::Text;
            row.pixel_y = r as f32 * 16.0;
            row.height_px = 16.0;
            row.ascent_px = 12.0;
            for c in 0..cols {
                let ch = if (r + c) % 5 == 0 {
                    '汉'
                } else {
                    (b'a' + ((r + c) % 26) as u8) as char
                };
                let mut g = Glyph::char(ch, FaceId::new(0), r * cols + c);
                g.pixel_width = 8.0;
                row.glyphs[1].push(g);
            }
            matrix.set_row_damage(r, RowDamage::New);
        }
        let bounds = Rect::new(0.0, 0.0, cols as f32 * 8.0, rows as f32 * 16.0);
        state.window_matrices.push(WindowMatrixEntry {
            window_id: DisplayWindowId::new(1),
            matrix,
            pixel_bounds: bounds,
            text_pixel_bounds: bounds,
            text_clip_bounds: Some(bounds),
            selected: true,
        });

        // 1. 全屏冷构建 A/B
        let t_mat_cold = Instant::now();
        let mat_buf = state.materialize();
        let mat_cold_us = t_mat_cold.elapsed().as_micros();

        let mut reuse = RowSceneReuseCache::new();
        let t_scene_cold = Instant::now();
        let scene_cold = state.to_scene(&mut reuse);
        let _meta_buf = state.materialize_metadata_only();
        let scene_cold_us = t_scene_cold.elapsed().as_micros();
        assert_eq!(scene_cold.build_stats.rebuilt_rows, rows as u32);
        assert!(mat_buf.glyphs.len() >= rows * cols);

        // 2. 连续 30 帧每次修改 1 行（模拟打字/增量刷新）：对比 materialize vs Scene IR
        let mut mat_state = state.clone();
        let iters = 30usize;
        let t_mat_inc = Instant::now();
        for i in 0..iters {
            let dirty = i % rows;
            MatrixRow::make_mut(&mut mat_state.window_matrices[0].matrix.rows[dirty]).glyphs[1][0]
                .glyph_type = GlyphType::Char {
                ch: (b'A' + (i % 26) as u8) as char,
            };
            let b = mat_state.materialize();
            std::hint::black_box(b.glyphs.len());
        }
        let mat_inc_us = t_mat_inc.elapsed().as_micros();

        let t_scene_inc = Instant::now();
        let mut total_reused = 0u32;
        let mut total_rebuilt = 0u32;
        for i in 0..iters {
            let dirty = i % rows;
            for r in 0..rows {
                state.window_matrices[0].matrix.set_row_damage(
                    r,
                    if r == dirty {
                        RowDamage::New
                    } else {
                        RowDamage::Reused
                    },
                );
            }
            MatrixRow::make_mut(&mut state.window_matrices[0].matrix.rows[dirty]).glyphs[1][0]
                .glyph_type = GlyphType::Char {
                ch: (b'A' + (i % 26) as u8) as char,
            };
            let s = state.to_scene(&mut reuse);
            let m = state.materialize_metadata_only();
            total_reused += s.build_stats.reused_rows;
            total_rebuilt += s.build_stats.rebuilt_rows;
            std::hint::black_box((s.windows.len(), m.glyphs.len()));
        }
        let scene_inc_us = t_scene_inc.elapsed().as_micros();

        eprintln!(
            "[bench-cpu 60x120] cold: materialize={}us scene_ir={}us | 30-frame 1-row-edit: materialize={}us ({:.1}us/f) scene_ir={}us ({:.1}us/f) speedup={:.2}x reused={} rebuilt={}",
            mat_cold_us,
            scene_cold_us,
            mat_inc_us,
            mat_inc_us as f64 / iters as f64,
            scene_inc_us,
            scene_inc_us as f64 / iters as f64,
            mat_inc_us as f64 / scene_inc_us.max(1) as f64,
            total_reused,
            total_rebuilt,
        );
        assert_eq!(total_rebuilt, iters as u32);
        assert_eq!(total_reused, (iters * (rows - 1)) as u32);
    }

    #[test]
    fn scene_ir_sliced_image_scroll_does_not_collide_on_same_image_id() {
        use crate::face::Face;
        use crate::glyph_matrix::RowDamage;
        use crate::image::{ImageGlyphPresentation, ImageOpaqueBackground, ImageSourceRect};

        let make_slice_state = |slices: &[ImageSourceRect]| {
            let mut state = FrameDisplayState::new(80, 10, 8.0, 20.0);
            state.faces.insert(FaceId::new(0), Face::new(FaceId::new(0)));
            let mut matrix = GlyphMatrix::new(slices.len(), 80);
            for (r, &source_rect) in slices.iter().enumerate() {
                let row = MatrixRow::make_mut(&mut matrix.rows[r]);
                row.enabled = true;
                row.role = GlyphRowRole::Text;
                row.pixel_y = r as f32 * 20.0;
                row.height_px = 20.0;
                row.ascent_px = 16.0;
                let margins = row.intern_image_margins(Default::default()).unwrap();
                let mut g = Glyph::stretch(20, FaceId::new(0)).with_pixel_geometry(160.0, 20.0, 16.0);
                g.glyph_type = GlyphType::Image {
                    image_id: 77,
                    width_cols: 20,
                    source_rect,
                    margins,
                    opaque_background: ImageOpaqueBackground::new(None),
                    presentation: ImageGlyphPresentation::Texture,
                };
                row.glyphs[1].push(g);
                matrix.set_row_damage(r, RowDamage::New);
            }
            let bounds = Rect::new(0.0, 0.0, 640.0, slices.len() as f32 * 20.0);
            state.window_matrices.push(WindowMatrixEntry {
                window_id: DisplayWindowId::new(1),
                matrix,
                pixel_bounds: bounds,
                text_pixel_bounds: bounds,
                text_clip_bounds: Some(bounds),
                selected: true,
            });
            state
        };

        let s0 = ImageSourceRect::new(0.0, 0.0, 1.0, 0.25).unwrap();
        let s1 = ImageSourceRect::new(0.0, 0.25, 1.0, 0.25).unwrap();
        let s2 = ImageSourceRect::new(0.0, 0.50, 1.0, 0.25).unwrap();
        let s3 = ImageSourceRect::new(0.0, 0.75, 1.0, 0.25).unwrap();

        let mut reuse = RowSceneReuseCache::new();
        let state1 = make_slice_state(&[s0, s1, s2, s3]);
        let scene1 = state1.to_scene(&mut reuse);
        assert_eq!(scene1.windows[0].body_rows[0].primitives.images[0].source_rect, s0);
        assert_eq!(scene1.windows[0].body_rows[1].primitives.images[0].source_rect, s1);
        assert_eq!(scene1.windows[0].body_rows[2].primitives.images[0].source_rect, s2);
        assert_eq!(scene1.windows[0].body_rows[3].primitives.images[0].source_rect, s3);

        // 模拟向上滚动 1 行：相同 image_id、相同尺寸与相同 row_slot 换上了不同 source_rect
        let state2 = make_slice_state(&[s1, s2, s3, s0]);
        let scene2 = state2.to_scene(&mut reuse);
        assert_eq!(
            scene2.build_stats.rebuilt_rows, 4,
            "不同 source_rect 的图片切片行不得命中上一帧同槽位缓存"
        );
        assert_eq!(scene2.build_stats.reused_rows, 0);
        assert_eq!(scene2.windows[0].body_rows[0].primitives.images[0].source_rect, s1);
        assert_eq!(scene2.windows[0].body_rows[1].primitives.images[0].source_rect, s2);
        assert_eq!(scene2.windows[0].body_rows[2].primitives.images[0].source_rect, s3);
        assert_eq!(scene2.windows[0].body_rows[3].primitives.images[0].source_rect, s0);
        assert_ne!(
            scene1.windows[0].body_rows[0].content_hash,
            scene2.windows[0].body_rows[0].content_hash
        );
    }

    #[test]
    fn scene_ir_pointer_fast_path_rebuilds_when_row_pixel_y_shifts() {
        use crate::face::Face;
        use crate::glyph_matrix::RowDamage;

        let mut state = FrameDisplayState::new(80, 10, 8.0, 16.0);
        state.faces.insert(FaceId::new(0), Face::new(FaceId::new(0)));
        let mut matrix = GlyphMatrix::new(2, 80);
        for r in 0..2 {
            let row = MatrixRow::make_mut(&mut matrix.rows[r]);
            row.enabled = true;
            row.role = GlyphRowRole::Text;
            row.pixel_y = r as f32 * 16.0;
            row.height_px = 16.0;
            row.ascent_px = 12.0;
            let mut g = Glyph::char('A', FaceId::new(0), r);
            g.pixel_width = 8.0;
            row.glyphs[1].push(g);
            matrix.set_row_damage(r, RowDamage::Reused);
        }
        let bounds = Rect::new(0.0, 0.0, 640.0, 160.0);
        state.window_matrices.push(WindowMatrixEntry {
            window_id: DisplayWindowId::new(1),
            matrix,
            pixel_bounds: bounds,
            text_pixel_bounds: bounds,
            text_clip_bounds: Some(bounds),
            selected: true,
        });

        let mut reuse = RowSceneReuseCache::new();
        let scene1 = state.to_scene(&mut reuse);
        assert_eq!(scene1.windows[0].body_rows[1].bounds.y, 16.0);

        // 原地修改第 1 行的 pixel_y（模拟 vscroll 或上方图片高度变更）但保持 RowDamage::Reused 与同指针
        let ptr_before = state.window_matrices[0].matrix.rows[1].as_ptr();
        MatrixRow::make_mut(&mut state.window_matrices[0].matrix.rows[1]).pixel_y = 28.0;
        assert_eq!(ptr_before, state.window_matrices[0].matrix.rows[1].as_ptr());

        let scene2 = state.to_scene(&mut reuse);
        assert_eq!(
            scene2.windows[0].body_rows[1].bounds.y, 28.0,
            "行 pixel_y 位移后指针快路径必须失效并更新行几何"
        );
        assert_eq!(scene2.windows[0].body_rows[1].primitives.text_glyphs[0].y, 28.0);
        assert!(
            Arc::ptr_eq(
                &scene1.windows[0].body_rows[1].sub_scene,
                &scene2.windows[0].body_rows[1].sub_scene
            ),
            "纯文本行仅发生 pixel_y 位移时应更新几何坐标并复用局部 Arc<SubScene>"
        );
        assert_eq!(scene2.build_stats.rebuilt_rows, 0);
        assert_eq!(scene2.build_stats.reused_rows, 2);
    }

    #[test]
    fn scene_ir_shifted_row_across_slots_keeps_content_hash_and_reuses_sub_scene() {
        use crate::face::Face;
        use crate::glyph_matrix::RowDamage;
        use crate::types::Px;

        let make_state = |rows_spec: &[(char, f32, RowDamage)]| {
            let mut state = FrameDisplayState::new(80, 10, 8.0, 16.0);
            state.faces.insert(FaceId::new(0), Face::new(FaceId::new(0)));
            let mut matrix = GlyphMatrix::new(rows_spec.len(), 80);
            for (r, &(ch, py, dmg)) in rows_spec.iter().enumerate() {
                let row = MatrixRow::make_mut(&mut matrix.rows[r]);
                row.enabled = true;
                row.role = GlyphRowRole::Text;
                row.pixel_y = py;
                row.height_px = 16.0;
                row.ascent_px = 12.0;
                let mut g = Glyph::char(ch, FaceId::new(0), 0);
                g.pixel_width = 8.0;
                row.glyphs[1].push(g);
                matrix.set_row_damage(r, dmg);
            }
            let bounds = Rect::new(0.0, 0.0, 640.0, 160.0);
            state.window_matrices.push(WindowMatrixEntry {
                window_id: DisplayWindowId::new(1),
                matrix,
                pixel_bounds: bounds,
                text_pixel_bounds: bounds,
                text_clip_bounds: Some(bounds),
                selected: true,
            });
            state
        };

        let mut reuse = RowSceneReuseCache::new();
        let scene1 = make_state(&[
            ('A', 0.0, RowDamage::New),
            ('B', 16.0, RowDamage::New),
            ('C', 32.0, RowDamage::New),
        ])
        .to_scene(&mut reuse);

        // 模拟向下滚 1 行：旧槽位 1('B')/2('C') 平移至新槽位 0/1，仅底部槽位 2('D') 新建。
        let scene2 = make_state(&[
            ('B', 0.0, RowDamage::ReusedShifted { dvpos: Px(-16.0) }),
            ('C', 16.0, RowDamage::ReusedShifted { dvpos: Px(-16.0) }),
            ('D', 32.0, RowDamage::New),
        ])
        .to_scene(&mut reuse);

        assert_eq!(scene2.build_stats.reused_rows, 2);
        assert_eq!(scene2.build_stats.rebuilt_rows, 1);
        assert_eq!(
            scene1.windows[0].body_rows[1].content_hash,
            scene2.windows[0].body_rows[0].content_hash
        );
        assert_eq!(
            scene1.windows[0].body_rows[2].content_hash,
            scene2.windows[0].body_rows[1].content_hash
        );
        assert!(Arc::ptr_eq(
            &scene1.windows[0].body_rows[1].sub_scene,
            &scene2.windows[0].body_rows[0].sub_scene
        ));
        assert_eq!(scene2.windows[0].body_rows[0].bounds.y, 0.0);
        assert_eq!(scene2.windows[0].body_rows[0].primitives.text_glyphs[0].y, 0.0);
        assert_eq!(scene2.windows[0].body_rows[1].bounds.y, 16.0);
        assert_eq!(scene2.windows[0].body_rows[1].primitives.text_glyphs[0].y, 16.0);
    }
}
