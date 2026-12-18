//! Neomacs Compositional Scene Graph IR（15 节点扁平 Arena 架构）。
//!
//! 将渲染中间表示彻底解耦为“上游语义构造器 → 15 个正交 Scene Graph 节点 → GPU/CPU 双后端”：
//! - **1 个扁平 Arena 帧根**：[`SceneGraph`]（连续 `Vec<SceneNode>` + `Vec<Transform2D>` + `Arc<FrameSceneResources>`）；
//! - **6 个合成容器节点（Combinators）**：
//!   1. [`GroupNode`]（严格 Z-Order 有序子树 + 动静层级标记）
//!   2. [`TransformNode`]（2D 仿射变换，索引扁平 `Transform2D` 表供 GPU `StorageBuffer` 直算）
//!   3. [`ClipNode`]（轴对齐 `Rect` 硬件 Scissor / `RoundedRect` 片元 SDF 裁切）
//!   4. [`OpacityNode`]（组透明度隔离，无重叠子树自动免离屏下推，重叠子树按需借局部 bbox 离屏）
//!   5. [`FilterNode`]（`GaussianBlur` / `BackdropBlur` / `ColorMatrix` / 用户自定义 `ShaderPass`）
//!   6. [`CacheNode`]（`(CacheKey, content_hash)` 内容寻址持久化锚点，跳帧免疫，GPU/CPU 共用）
//! - **8 个正交叶子原语（Leaves）**：
//!   1. [`QuadNode`]（`Solid` / `RoundedBox` / `WaveUnderline` / `LinearGradient` / `DropShadow`）
//!   2. [`GlyphRunNode`]（不可变 `Arc<[SceneTextGlyph]>`，按 AtlasPage 分桶）
//!   3. [`FringeNode`]（1-bit 边栏位图）
//!   4. [`ImageNode`]（静态/分带解码图像）
//!   5. [`GpuTextureNode`]（DMA-BUF / DXGI / IOSurface / Video / WPE / ShaderSurface / 离屏纹理）
//!   6. [`CanvasNode`]（一等 2D 矢量命令流 `Arc<[CanvasCommand]>` + `content_hash` 缓存）
//!   7. [`NativeViewNode`]（WebView2 / WKWebView 宿主锚点，沿树自动解算裁切与遮挡）
//!   8. [`CursorNode`]（动态光标 + `slot_id` 精确反色字形）
//!
//! 诸如 Window、ChildFrame（`corfu`/`pyim`/`posframe`）、PopupMenu、Tooltip、Toolbar、
//! ScrollBar、Selection 均通过 [`SceneGraphBuilder`] 上游组合表达，渲染后端零控件特判。

use crate::font::FontCatalogGeneration;
use crate::frame_chrome::PresentationId;
use crate::frame_glyphs::WindowCursor;
use crate::input_progress::InputCheckpoint;
use crate::scene_ir::{
    ActiveDynamicSurfaces, ExternalSurfaceKey, ExternalTexturePrimitive, FrameScene,
    FrameSceneResources, FringePrimitive, ImagePrimitive, QuadKind, QuadPrimitive,
    ResolvedNativeViewPlacement, RowSceneId, RowSceneNode, SceneBuildStats, SceneTextGlyph,
    ScrollBarPrimitive,
};
use crate::types::{
    Color, DisplayFrameId, ImageId, Point, Rect, Size, SurfaceId, VideoId, WebViewId, XwidgetId,
};
use std::ops::Range;
use std::sync::Arc;

/// 扁平 Arena 节点句柄（4 字节紧凑索引，零指针追逐）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(pub u32);

/// 扁平变换表句柄，直接映射到 GPU `Transform2D` StorageBuffer 下标。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransformId(pub u32);

/// 矢量画布稳定标识（用于 GPU 纹理与 CPU Pixmap 跨帧缓存索引）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CanvasId(pub u64);

/// 2D 仿射变换矩阵（32 字节 16B 对齐，可直接作为 GPU `StorageBuffer` 元素）。
///
/// 数学语义：
/// - `x' = m[0] * x + m[1] * y + offset[0]`
/// - `y' = m[2] * x + m[3] * y + offset[1]`
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform2D {
    /// 行主序线性部分 `[m00, m01, m10, m11]`。
    pub m: [f32; 4],
    /// 平移分量 `[tx, ty]`（承载 `scroll_offset_px` / `y_bias_px` / ChildFrame 原点）。
    pub offset: [f32; 2],
    /// 保留 16 字节对齐填充。
    pub _pad: [f32; 2],
}

impl Default for Transform2D {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform2D {
    pub const IDENTITY: Self = Self {
        m: [1.0, 0.0, 0.0, 1.0],
        offset: [0.0, 0.0],
        _pad: [0.0, 0.0],
    };

    #[inline]
    pub const fn translate(tx: f32, ty: f32) -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 1.0],
            offset: [tx, ty],
            _pad: [0.0, 0.0],
        }
    }

    #[inline]
    pub const fn scale(sx: f32, sy: f32) -> Self {
        Self {
            m: [sx, 0.0, 0.0, sy],
            offset: [0.0, 0.0],
            _pad: [0.0, 0.0],
        }
    }

    /// 围绕指定锚点缩放并平移（适用于 Child Frame 弹出缩放动画）。
    #[inline]
    pub fn translate_scale_around(tx: f32, ty: f32, sx: f32, sy: f32, pivot_x: f32, pivot_y: f32) -> Self {
        Self {
            m: [sx, 0.0, 0.0, sy],
            offset: [
                tx + pivot_x * (1.0 - sx),
                ty + pivot_y * (1.0 - sy),
            ],
            _pad: [0.0, 0.0],
        }
    }

    /// 组合父变换与子变换：`parent ∘ child`（先应用 `child`，再应用 `parent`）。
    #[inline]
    pub fn compose(self, child: Self) -> Self {
        let [a00, a01, a10, a11] = self.m;
        let [b00, b01, b10, b11] = child.m;
        Self {
            m: [
                a00 * b00 + a01 * b10,
                a00 * b01 + a01 * b11,
                a10 * b00 + a11 * b10,
                a10 * b01 + a11 * b11,
            ],
            offset: [
                a00 * child.offset[0] + a01 * child.offset[1] + self.offset[0],
                a10 * child.offset[0] + a11 * child.offset[1] + self.offset[1],
            ],
            _pad: [0.0, 0.0],
        }
    }

    #[inline]
    pub fn apply_point(self, x: f32, y: f32) -> Point {
        Point::new(
            self.m[0] * x + self.m[1] * y + self.offset[0],
            self.m[2] * x + self.m[3] * y + self.offset[1],
        )
    }

    /// 将局部轴对齐矩形映射为变换后的世界包围盒（支持旋转/缩放）。
    #[inline]
    pub fn apply_rect(self, r: Rect) -> Rect {
        if self.is_axis_aligned() && self.m[0] >= 0.0 && self.m[3] >= 0.0 {
            return Rect::new(
                r.x * self.m[0] + self.offset[0],
                r.y * self.m[3] + self.offset[1],
                r.width * self.m[0],
                r.height * self.m[3],
            );
        }
        let p0 = self.apply_point(r.x, r.y);
        let p1 = self.apply_point(r.x + r.width, r.y);
        let p2 = self.apply_point(r.x + r.width, r.y + r.height);
        let p3 = self.apply_point(r.x, r.y + r.height);
        let min_x = p0.x.min(p1.x).min(p2.x).min(p3.x);
        let min_y = p0.y.min(p1.y).min(p2.y).min(p3.y);
        let max_x = p0.x.max(p1.x).max(p2.x).max(p3.x);
        let max_y = p0.y.max(p1.y).max(p2.y).max(p3.y);
        Rect::new(min_x, min_y, (max_x - min_x).max(0.0), (max_y - min_y).max(0.0))
    }

    /// 是否为严格恒等变换。
    #[inline]
    pub fn is_identity(self) -> bool {
        self.m == [1.0, 0.0, 0.0, 1.0] && self.offset == [0.0, 0.0]
    }

    /// 是否为无旋转/错切的轴对齐变换（可直接复用硬件 Scissor 与 SDF 圆角裁切）。
    #[inline]
    pub fn is_axis_aligned(self) -> bool {
        self.m[1].abs() <= 1e-6 && self.m[2].abs() <= 1e-6
    }

    /// 是否为纯平移变换（CPU 后端可直接触发像素块 `memmove`）。
    #[inline]
    pub fn is_pure_translation(self) -> bool {
        (self.m[0] - 1.0).abs() <= 1e-6
            && (self.m[3] - 1.0).abs() <= 1e-6
            && self.is_axis_aligned()
    }
}

// ---------------------------------------------------------------------------
// 6 个正交合成容器节点（Combinators）
// ---------------------------------------------------------------------------

/// 容器 #1：严格 Z-Order 有序子树容器。
#[derive(Clone, Debug)]
pub struct GroupNode {
    /// 子树在局部坐标系下的紧致包围盒（供视口快速剔除与局部离屏推导）。
    pub bounds: Rect,
    /// 指向 [`SceneGraph::child_lists`] 的连续子节点区间。
    pub children: Range<u32>,
    /// 为 `true` 时指示后端将该子树归入动态缓冲层（光标/选区/滚动条/调试叠加层）。
    pub dynamic_tier: bool,
}

/// 容器 #2：2D 仿射变换节点（窗口滚动、行 `y_bias`、Child Frame 定位与弹出缩放）。
#[derive(Clone, Copy, Debug)]
pub struct TransformNode {
    pub transform_id: TransformId,
    pub child: NodeId,
}

/// 裁切形状：轴对齐矩形走硬件 Scissor，圆角矩形走片元 SDF 裁切或局部 Stencil/Mask。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClipShape {
    Rect(Rect),
    RoundedRect { rect: Rect, radii: [f32; 4] },
}

impl ClipShape {
    #[inline]
    pub fn bounding_rect(self) -> Rect {
        match self {
            Self::Rect(r) | Self::RoundedRect { rect: r, .. } => r,
        }
    }

    #[inline]
    pub fn is_rounded(self) -> bool {
        match self {
            Self::Rect(_) => false,
            Self::RoundedRect { radii, .. } => radii.iter().any(|&r| r > 0.0),
        }
    }
}

/// 容器 #3：统一裁切容器（可任意嵌套）。
#[derive(Clone, Copy, Debug)]
pub struct ClipNode {
    pub shape: ClipShape,
    pub child: NodeId,
}

/// 容器 #4：组透明度隔离节点。
#[derive(Clone, Copy, Debug)]
pub struct OpacityNode {
    /// 透明度 `[0.0..=1.0]`：`<= 0.001` 整树剔除，`>= 0.999` 零开销穿透。
    pub alpha: f32,
    /// 为 `true` 时声明子树图元彼此不重叠，允许直接下推 `alpha` 避免开离屏纹理。
    pub hint_disjoint: bool,
    /// 需要组隔离离屏合成时的局部包围盒。
    pub bounds: Rect,
    pub child: NodeId,
}

/// 滤镜与用户 Shader Pass 混合模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    Normal,
    Additive,
    Multiply,
    Screen,
    Replace,
}

/// 对应 5 个最小 Elisp 原语的可编程 Shader Pass 描述。
#[derive(Clone, Debug)]
pub struct ShaderPassSpec {
    pub name: Arc<str>,
    pub surface_id: SurfaceId,
    pub blend: BlendMode,
    /// 静止超过该毫秒数后自动停止 VSync 唤醒以省电。
    pub settle_ms: u32,
    /// 最多 8 个自定义 `vec4<f32>` Uniform 槽位（索引 + 线性 RGBA/数值）。
    pub uniforms: Vec<(u8, [f32; 4])>,
}

/// 容器 #5：滤镜 / 模糊 / 自定义 Shader Pass 种类。
#[derive(Clone, Debug)]
pub enum FilterKind {
    GaussianBlur { radius_px: f32 },
    BackdropBlur { radius_px: f32 },
    ColorMatrix([f32; 20]),
    ShaderPass(ShaderPassSpec),
}

/// 容器 #5：按需局部离屏滤镜与后处理节点。
#[derive(Clone, Debug)]
pub struct FilterNode {
    pub kind: FilterKind,
    pub bounds: Rect,
    pub child: NodeId,
}

/// 内容寻址缓存键（支持正文行、Chrome、BodyView 块与自定义控件）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub scope_id: u64,
    pub role: u8,
    pub slot: u32,
}

impl CacheKey {
    pub const ROLE_BODY_ROW: u8 = 0;
    pub const ROLE_CHROME_ROW: u8 = 1;
    pub const ROLE_BODY_BLOCK: u8 = 2;
    pub const ROLE_WIDGET: u8 = 3;

    #[inline]
    pub fn from_row_scene_id(id: RowSceneId) -> Self {
        Self {
            scope_id: id.window_id.get() as u64,
            role: id.role as u8,
            slot: id.row_slot,
        }
    }
}

/// 容器 #6：持久化内容寻址缓存锚点（GPU `CompiledChunkCache` 与 CPU 脏块缓存共用）。
#[derive(Clone, Copy, Debug)]
pub struct CacheNode {
    pub key: CacheKey,
    pub content_hash: u64,
    pub bounds: Rect,
    pub child: NodeId,
}

// ---------------------------------------------------------------------------
// 8 个正交叶子原语节点（Leaves）
// ---------------------------------------------------------------------------

/// 叶子 #1：统一 SDF 矩形原语（`Solid` / `RoundedBox` / `WaveUnderline` / `LinearGradient` / `DropShadow`）。
pub type QuadNode = QuadPrimitive;

/// 叶子 #2：不可变字形序列节点（跨帧 O(1) 共享，渲染端按 AtlasPage 分桶）。
#[derive(Clone, Debug)]
pub struct GlyphRunNode {
    pub bounds: Rect,
    pub glyphs: Arc<[SceneTextGlyph]>,
}

/// 叶子 #3：1-bit 边栏位图节点。
pub type FringeNode = FringePrimitive;

/// 叶子 #4：静态/分带位图节点（PNG / JPEG / SVG / XPM / XBM）。
pub type ImageNode = ImagePrimitive;

/// 外部/共享 GPU 纹理来源（统一 Video / WPE / ShaderSurface / DMA-BUF / DXGI / 离屏产物）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuTextureSource {
    Video(VideoId),
    WebViewTexture(WebViewId),
    ShaderSurface(SurfaceId),
    /// 跨进程零拷贝共享 GPU 纹理句柄（DMA-BUF / DXGI Shared Handle / IOSurface）。
    ExternalShared(u64),
    /// 帧内前置离屏渲染阶段产出的纹理引用。
    OffscreenLayer(u64),
}

impl From<ExternalSurfaceKey> for GpuTextureSource {
    #[inline]
    fn from(k: ExternalSurfaceKey) -> Self {
        match k {
            ExternalSurfaceKey::Video(id) => Self::Video(id),
            ExternalSurfaceKey::WebViewTexture(id) => Self::WebViewTexture(id),
            ExternalSurfaceKey::ShaderSurface(id) => Self::ShaderSurface(id),
        }
    }
}

/// GPU/CPU 纹理采样滤波模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TextureFilter {
    #[default]
    Linear,
    Nearest,
}

/// GPU 纹理色彩空间声明。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TextureColorSpace {
    #[default]
    Srgb,
    Linear,
    Bt709,
}

/// 叶子 #5：一等 GPU 纹理原语（升级并泛化原 `ExternalTexturePrimitive`）。
#[derive(Clone, Copy, Debug)]
pub struct GpuTextureNode {
    pub source: GpuTextureSource,
    pub dst_rect: Rect,
    pub uv_rect: Rect,
    pub sampling: TextureFilter,
    pub color_space: TextureColorSpace,
    pub premultiplied: bool,
    pub flip_y: bool,
    pub opacity: f32,
    /// CPU 后端无软件帧镜像或异步纹理尚未就绪时的降级占位底色。
    pub fallback_bg: Color,
}

impl GpuTextureNode {
    #[inline]
    pub fn from_external(ext: &ExternalTexturePrimitive) -> Self {
        Self {
            source: GpuTextureSource::from(ext.surface),
            dst_rect: ext.dst_rect,
            uv_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            sampling: TextureFilter::Linear,
            color_space: TextureColorSpace::Srgb,
            premultiplied: true,
            flip_y: false,
            opacity: ext.opacity,
            fallback_bg: ext.fallback_bg,
        }
    }
}

/// 2D 矢量路径指令（供 `CanvasNode` 与 `tiny-skia` / `vello` 共用）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathVerb {
    MoveTo(f32, f32),
    LineTo(f32, f32),
    QuadTo(f32, f32, f32, f32),
    CubicTo(f32, f32, f32, f32, f32, f32),
    Close,
}

/// 不可变 2D 矢量路径。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorPath {
    pub verbs: Vec<PathVerb>,
}

impl VectorPath {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn move_to(&mut self, x: f32, y: f32) -> &mut Self {
        self.verbs.push(PathVerb::MoveTo(x, y));
        self
    }

    pub fn line_to(&mut self, x: f32, y: f32) -> &mut Self {
        self.verbs.push(PathVerb::LineTo(x, y));
        self
    }

    pub fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) -> &mut Self {
        self.verbs.push(PathVerb::QuadTo(cx, cy, x, y));
        self
    }

    pub fn cubic_to(&mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32) -> &mut Self {
        self.verbs.push(PathVerb::CubicTo(c1x, c1y, c2x, c2y, x, y));
        self
    }

    pub fn close(&mut self) -> &mut Self {
        self.verbs.push(PathVerb::Close);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CanvasPaint {
    Solid(Color),
    LinearGradient {
        start: Point,
        end: Point,
        from: Color,
        to: Color,
    },
}

/// 不可变 2D 矢量画布绘图指令。
#[derive(Clone, Debug, PartialEq)]
pub enum CanvasCommand {
    FillRect {
        rect: Rect,
        paint: CanvasPaint,
    },
    FillRoundedRect {
        rect: Rect,
        radii: [f32; 4],
        paint: CanvasPaint,
    },
    StrokeRect {
        rect: Rect,
        width: f32,
        paint: CanvasPaint,
    },
    FillPath {
        path: Arc<VectorPath>,
        rule: FillRule,
        paint: CanvasPaint,
    },
    StrokePath {
        path: Arc<VectorPath>,
        width: f32,
        paint: CanvasPaint,
    },
    DrawImage {
        image_id: ImageId,
        dst: Rect,
        opacity: f32,
    },
    PushClip(ClipShape),
    PushTransform(Transform2D),
    PopState,
}

/// 叶子 #6：一等 2D 矢量画布节点（前期 GPU/CPU 共用 `tiny-skia` 缓存光栅化，后期 GPU 可切 `vello`）。
#[derive(Clone, Debug)]
pub struct CanvasNode {
    pub canvas_id: CanvasId,
    pub content_hash: u64,
    pub dst_rect: Rect,
    pub logical_size: Size,
    pub commands: Arc<[CanvasCommand]>,
}

/// 叶子 #7：宿主原生子视图锚点（Windows WebView2 / macOS WKWebView）。
#[derive(Clone, Copy, Debug)]
pub struct NativeViewNode {
    pub xwidget_id: XwidgetId,
    pub view_id: WebViewId,
    pub bounds: Rect,
}

/// 叶子 #8：动态光标节点（驻留动态层缓冲，按 `slot_id` 精确反色重绘）。
pub type CursorNode = WindowCursor;

// ---------------------------------------------------------------------------
// 统一 Arena 节点枚举（6 容器 + 8 叶子 = 14 变体 + 1 帧根 SceneGraph = 15 节点）
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum SceneNode {
    // --- 6 Combinators ---
    Group(GroupNode),
    Transform(TransformNode),
    Clip(ClipNode),
    Opacity(OpacityNode),
    Filter(FilterNode),
    Cache(CacheNode),

    // --- 8 Orthogonal Leaves ---
    Quad(QuadNode),
    GlyphRun(GlyphRunNode),
    Fringe(FringeNode),
    Image(ImageNode),
    GpuTexture(GpuTextureNode),
    Canvas(CanvasNode),
    NativeView(NativeViewNode),
    Cursor(CursorNode),
}

/// 节点自动离屏判定结论（GPU 与 CPU 后端共享同一规则）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OffscreenRequirement {
    /// 无需离屏：直接绘制到当前目标（Swapchain 或父离屏）。
    None,
    /// 整棵子树完全不可见（如 `OpacityNode { alpha <= 0.001 }`），直接剔除跳过。
    Cull,
    /// 需要向局部瞬态纹理池借一张仅覆盖 `local_bounds` 大小的离屏目标。
    LocalBbox(Rect),
}

/// 扁平 Arena 顶层场景图（单帧唯一权威 IR）。
#[derive(Clone, Debug)]
pub struct SceneGraph {
    pub presentation_id: PresentationId,
    pub frame_id: DisplayFrameId,
    pub size_px: Size,
    pub background: Color,
    pub background_alpha: f32,
    pub font_catalog_generation: FontCatalogGeneration,
    pub desktop_font_render_options: Option<crate::DesktopFontRenderOptions>,
    /// 静态内容代数：仅光标闪烁/滚动等动态变化时保持不变，供 GPU 零重传静态缓冲。
    pub static_gen: u64,
    pub root: NodeId,
    pub nodes: Vec<SceneNode>,
    pub child_lists: Vec<NodeId>,
    pub transforms: Vec<Transform2D>,
    pub resources: Arc<FrameSceneResources>,
    pub active_dynamic_surfaces: ActiveDynamicSurfaces,
    pub build_stats: SceneBuildStats,
    pub input_checkpoint: Vec<InputCheckpoint>,
}

impl SceneGraph {
    #[inline]
    pub fn node(&self, id: NodeId) -> Option<&SceneNode> {
        self.nodes.get(id.0 as usize)
    }

    #[inline]
    pub fn children_of(&self, group: &GroupNode) -> &[NodeId] {
        let start = group.children.start as usize;
        let end = (group.children.end as usize).min(self.child_lists.len());
        if start >= end {
            &[]
        } else {
            &self.child_lists[start..end]
        }
    }

    #[inline]
    pub fn transform(&self, id: TransformId) -> Transform2D {
        self.transforms
            .get(id.0 as usize)
            .copied()
            .unwrap_or(Transform2D::IDENTITY)
    }

    /// 评估单个容器节点是否需要借用局部 bbox 瞬态离屏纹理。
    ///
    /// 快路径铁律：
    /// - `OpacityNode`: `alpha <= 0.001` 整树剔除；`alpha >= 0.999` 或 `hint_disjoint` 或单叶子树直接免离屏下推；
    /// - `FilterNode`: 模糊半径为 0 时免离屏穿透，否则申请局部 `bounds` 离屏；
    /// - 其余节点默认 `OffscreenRequirement::None`。
    pub fn offscreen_requirement(&self, id: NodeId) -> OffscreenRequirement {
        let Some(node) = self.node(id) else {
            return OffscreenRequirement::Cull;
        };
        match node {
            SceneNode::Opacity(op) => {
                if op.alpha <= 0.001 {
                    OffscreenRequirement::Cull
                } else if op.alpha >= 0.999 || op.hint_disjoint || self.is_single_leaf(op.child) {
                    OffscreenRequirement::None
                } else if op.bounds.width > 0.0 && op.bounds.height > 0.0 {
                    OffscreenRequirement::LocalBbox(op.bounds)
                } else {
                    OffscreenRequirement::None
                }
            }
            SceneNode::Filter(f) => match &f.kind {
                FilterKind::GaussianBlur { radius_px } | FilterKind::BackdropBlur { radius_px }
                    if *radius_px <= 0.0 =>
                {
                    OffscreenRequirement::None
                }
                _ if f.bounds.width > 0.0 && f.bounds.height > 0.0 => {
                    OffscreenRequirement::LocalBbox(f.bounds)
                }
                _ => OffscreenRequirement::None,
            },
            _ => OffscreenRequirement::None,
        }
    }

    /// 判断子树是否仅包含单一非容器叶子（允许 `OpacityNode` 免离屏直接下推 `alpha`）。
    fn is_single_leaf(&self, mut id: NodeId) -> bool {
        for _ in 0..8 {
            let Some(node) = self.node(id) else {
                return false;
            };
            match node {
                SceneNode::Transform(t) => id = t.child,
                SceneNode::Clip(c) => id = c.child,
                SceneNode::Cache(c) => id = c.child,
                SceneNode::Group(g) => {
                    let ch = self.children_of(g);
                    if ch.len() == 1 {
                        id = ch[0];
                    } else {
                        return ch.is_empty();
                    }
                }
                SceneNode::Opacity(_) | SceneNode::Filter(_) => return false,
                _ => return true,
            }
        }
        false
    }

    /// 遍历整棵场景图，自动沿 `TransformNode` 累积矩阵、`ClipNode` 交集与 Z-Order 在后的不透明矩形
    /// 解算所有 [`NativeViewNode`] 的最终屏幕几何与遮挡列表。
    pub fn resolve_native_views(&self) -> Vec<ResolvedNativeViewPlacement> {
        let frame_clip = Rect::new(0.0, 0.0, self.size_px.width, self.size_px.height);
        let mut results: Vec<ResolvedNativeViewPlacement> = Vec::new();
        self.walk_native_views(self.root, Transform2D::IDENTITY, Some(frame_clip), 1.0, &mut results);
        results
    }

    fn walk_native_views(
        &self,
        id: NodeId,
        xform: Transform2D,
        clip: Option<Rect>,
        alpha: f32,
        out: &mut Vec<ResolvedNativeViewPlacement>,
    ) {
        if alpha <= 0.001 {
            return;
        }
        let Some(node) = self.node(id) else {
            return;
        };
        match node {
            SceneNode::Group(g) => {
                for &child in self.children_of(g) {
                    self.walk_native_views(child, xform, clip, alpha, out);
                }
            }
            SceneNode::Transform(t) => {
                let next_xform = xform.compose(self.transform(t.transform_id));
                self.walk_native_views(t.child, next_xform, clip, alpha, out);
            }
            SceneNode::Clip(c) => {
                let world_clip = xform.apply_rect(c.shape.bounding_rect());
                let next_clip = match clip {
                    Some(cur) => intersect_rect(cur, world_clip),
                    None => Some(world_clip),
                };
                if next_clip.is_some() {
                    self.walk_native_views(c.child, xform, next_clip, alpha, out);
                }
            }
            SceneNode::Opacity(o) => {
                self.walk_native_views(o.child, xform, clip, alpha * o.alpha, out);
            }
            SceneNode::Filter(f) => {
                self.walk_native_views(f.child, xform, clip, alpha, out);
            }
            SceneNode::Cache(c) => {
                self.walk_native_views(c.child, xform, clip, alpha, out);
            }
            SceneNode::NativeView(nv) => {
                let target_bounds = xform.apply_rect(nv.bounds);
                let visible_clip = clip
                    .and_then(|c| intersect_rect(target_bounds, c))
                    .unwrap_or_else(|| Rect::new(0.0, 0.0, 0.0, 0.0));
                let visible = visible_clip.width > 0.0 && visible_clip.height > 0.0;
                out.push(ResolvedNativeViewPlacement {
                    view_id: nv.view_id,
                    target_bounds,
                    visible_clip,
                    occluded_rects: Vec::new(),
                    visible,
                });
            }
            SceneNode::Quad(q) => {
                // 在 NativeView 之后绘制的实心/圆角面板（如 ChildFrame/PopupMenu/Tooltip）自动登记为遮挡矩形
                if q.fill_color.a * alpha > 0.05
                    && matches!(q.kind, QuadKind::Solid | QuadKind::RoundedBox | QuadKind::LinearGradient)
                    && !out.is_empty()
                {
                    let world_q = xform.apply_rect(q.bounds);
                    let clipped_q = clip
                        .and_then(|c| intersect_rect(world_q, c))
                        .unwrap_or(world_q);
                    if clipped_q.width > 0.0 && clipped_q.height > 0.0 {
                        for nv in out.iter_mut() {
                            if nv.visible
                                && let Some(occ) = intersect_rect(nv.visible_clip, clipped_q)
                            {
                                nv.occluded_rects.push(occ);
                            }
                        }
                    }
                }
            }
            SceneNode::GlyphRun(_)
            | SceneNode::Fringe(_)
            | SceneNode::Image(_)
            | SceneNode::GpuTexture(_)
            | SceneNode::Canvas(_)
            | SceneNode::Cursor(_) => {}
        }
    }
}

#[inline]
pub fn intersect_rect(a: Rect, b: Rect) -> Option<Rect> {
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

// ---------------------------------------------------------------------------
// 扁平 Arena SceneGraphBuilder + 上游语义组合构造器（零后端耦合）
// ---------------------------------------------------------------------------

/// Child Frame（`corfu` / `pyim` / `posframe`）上游组合入参，直接由 15 个正交节点拼装。
pub struct ChildFrameCompositeSpec<'a> {
    pub scene: &'a FrameScene,
    pub abs_origin: Point,
    pub clip_in_root: Rect,
    pub scale: f32,
    pub opacity: f32,
    pub corner_radius: f32,
    pub border_width: f32,
    pub border_color: Color,
    pub shadow_color: Color,
    pub shadow_blur_px: f32,
    pub shadow_offset: Point,
    pub backdrop_blur_px: f32,
    pub cursor_visible: bool,
}

/// 通用浮动面板（PopupMenu / Tooltip）组合入参，完全复用正交节点。
pub struct PopupPanelSpec<'a> {
    pub bounds: Rect,
    pub fill_color: Color,
    pub border_color: Color,
    pub border_width: f32,
    pub corner_radius: f32,
    pub shadow_color: Color,
    pub shadow_blur_px: f32,
    pub highlight_rect: Option<(Rect, Color)>,
    pub separators: &'a [Rect],
    pub separator_color: Color,
    pub item_glyphs: &'a [Arc<[SceneTextGlyph]>],
}

/// 构建扁平 Arena [`SceneGraph`] 的零分配友好构造器。
pub struct SceneGraphBuilder {
    nodes: Vec<SceneNode>,
    child_lists: Vec<NodeId>,
    transforms: Vec<Transform2D>,
    active_dynamic: ActiveDynamicSurfaces,
}

impl Default for SceneGraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneGraphBuilder {
    pub fn new() -> Self {
        let mut transforms = Vec::with_capacity(16);
        transforms.push(Transform2D::IDENTITY);
        Self {
            nodes: Vec::with_capacity(256),
            child_lists: Vec::with_capacity(256),
            transforms,
            active_dynamic: ActiveDynamicSurfaces::default(),
        }
    }

    #[inline]
    pub fn identity_transform(&self) -> TransformId {
        TransformId(0)
    }

    #[inline]
    pub fn add_transform(&mut self, t: Transform2D) -> TransformId {
        if t.is_identity() {
            return TransformId(0);
        }
        let id = TransformId(self.transforms.len() as u32);
        self.transforms.push(t);
        id
    }

    #[inline]
    fn push_node(&mut self, node: SceneNode) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        id
    }

    pub fn group(&mut self, bounds: Rect, children: &[NodeId], dynamic_tier: bool) -> NodeId {
        let start = self.child_lists.len() as u32;
        self.child_lists.extend_from_slice(children);
        let end = self.child_lists.len() as u32;
        self.push_node(SceneNode::Group(GroupNode {
            bounds,
            children: start..end,
            dynamic_tier,
        }))
    }

    pub fn transform(&mut self, t: Transform2D, child: NodeId) -> NodeId {
        if t.is_identity() {
            return child;
        }
        let transform_id = self.add_transform(t);
        self.push_node(SceneNode::Transform(TransformNode { transform_id, child }))
    }

    pub fn clip_rect(&mut self, rect: Rect, child: NodeId) -> NodeId {
        self.push_node(SceneNode::Clip(ClipNode {
            shape: ClipShape::Rect(rect),
            child,
        }))
    }

    pub fn clip_rounded(&mut self, rect: Rect, radii: [f32; 4], child: NodeId) -> NodeId {
        if radii.iter().all(|&r| r <= 0.0) {
            return self.clip_rect(rect, child);
        }
        self.push_node(SceneNode::Clip(ClipNode {
            shape: ClipShape::RoundedRect { rect, radii },
            child,
        }))
    }

    pub fn opacity(&mut self, alpha: f32, hint_disjoint: bool, bounds: Rect, child: NodeId) -> NodeId {
        if alpha >= 0.999 {
            return child;
        }
        self.push_node(SceneNode::Opacity(OpacityNode {
            alpha: alpha.clamp(0.0, 1.0),
            hint_disjoint,
            bounds,
            child,
        }))
    }

    pub fn filter(&mut self, kind: FilterKind, bounds: Rect, child: NodeId) -> NodeId {
        self.push_node(SceneNode::Filter(FilterNode { kind, bounds, child }))
    }

    pub fn cache(&mut self, key: CacheKey, content_hash: u64, bounds: Rect, child: NodeId) -> NodeId {
        self.push_node(SceneNode::Cache(CacheNode {
            key,
            content_hash,
            bounds,
            child,
        }))
    }

    pub fn quad(&mut self, q: QuadNode) -> NodeId {
        self.push_node(SceneNode::Quad(q))
    }

    pub fn glyph_run(&mut self, bounds: Rect, glyphs: Arc<[SceneTextGlyph]>) -> NodeId {
        self.push_node(SceneNode::GlyphRun(GlyphRunNode { bounds, glyphs }))
    }

    pub fn fringe(&mut self, f: FringeNode) -> NodeId {
        self.push_node(SceneNode::Fringe(f))
    }

    pub fn image(&mut self, img: ImageNode) -> NodeId {
        self.push_node(SceneNode::Image(img))
    }

    /// 登记一张视口内活跃动图（WebP / GIF / APNG / 动效 SVG），由渲染线程自主推进播放时钟。
    pub fn register_animated_image(&mut self, image_id: ImageId) {
        if !self.active_dynamic.animated_images.contains(&image_id) {
            self.active_dynamic.animated_images.push(image_id);
        }
    }

    pub fn gpu_texture(&mut self, tex: GpuTextureNode) -> NodeId {
        match tex.source {
            GpuTextureSource::Video(id) => self.active_dynamic.videos.push(id),
            GpuTextureSource::WebViewTexture(id) => self.active_dynamic.texture_webviews.push(id),
            GpuTextureSource::ShaderSurface(id) => self.active_dynamic.shader_surfaces.push(id),
            GpuTextureSource::ExternalShared(_) | GpuTextureSource::OffscreenLayer(_) => {}
        }
        self.push_node(SceneNode::GpuTexture(tex))
    }

    pub fn canvas(&mut self, c: CanvasNode) -> NodeId {
        self.push_node(SceneNode::Canvas(c))
    }

    pub fn native_view(&mut self, nv: NativeViewNode) -> NodeId {
        self.push_node(SceneNode::NativeView(nv))
    }

    pub fn cursor(&mut self, c: CursorNode) -> NodeId {
        self.push_node(SceneNode::Cursor(c))
    }

    /// 将单个行级持久化节点 [`RowSceneNode`] 包装为 `CacheNode -> (optional TransformNode) -> GroupNode`。
    pub fn emit_row_node(&mut self, row: &RowSceneNode, y_bias: f32) -> NodeId {
        let p = &row.primitives;
        let mut children = Vec::with_capacity(
            p.bg_quads.len()
                + p.border_quads.len()
                + p.images.len()
                + p.external_textures.len()
                + p.fringes.len()
                + p.decoration_quads.len()
                + usize::from(!p.text_glyphs.is_empty()),
        );
        for &q in &p.bg_quads {
            children.push(self.quad(q));
        }
        for &q in &p.border_quads {
            children.push(self.quad(q));
        }
        for &img in &p.images {
            children.push(self.image(img));
        }
        for ext in &p.external_textures {
            children.push(self.gpu_texture(GpuTextureNode::from_external(ext)));
        }
        for &fr in &p.fringes {
            children.push(self.fringe(fr));
        }
        if !p.text_glyphs.is_empty() {
            let arc: Arc<[SceneTextGlyph]> = Arc::from(p.text_glyphs.as_slice());
            children.push(self.glyph_run(row.bounds, arc));
        }
        for &q in &p.decoration_quads {
            children.push(self.quad(q));
        }
        let mut inner = self.group(row.bounds, &children, false);
        if let Some(clip) = row.clip_rect {
            inner = self.clip_rect(clip, inner);
        }
        let cached = self.cache(
            CacheKey::from_row_scene_id(row.id),
            row.content_hash,
            row.bounds,
            inner,
        );
        if y_bias.abs() > 1e-4 {
            self.transform(Transform2D::translate(0.0, y_bias), cached)
        } else {
            cached
        }
    }

    /// 将现有 [`FrameScene`] 转换为可组合 Arena 子树（含背景渐变、滚动 `TransformNode`、
    /// `ClipNode` 窗口裁切、滚动条与动态光标层）。
    pub fn emit_frame_scene_subtree(
        &mut self,
        scene: &FrameScene,
        bg_gradient: Option<(Color, Color)>,
        idle_dim_alpha: f32,
        cursor_visible: bool,
    ) -> NodeId {
        let frame_rect = Rect::new(0.0, 0.0, scene.size_px.width, scene.size_px.height);
        let mut top_children = Vec::with_capacity(scene.windows.len() + 8);

        if let Some((top_col, bot_col)) = bg_gradient {
            top_children.push(self.quad(QuadPrimitive::linear_gradient(frame_rect, None, top_col, bot_col)));
        }
        for &q in &scene.background_quads {
            top_children.push(self.quad(q));
        }
        for row in &scene.frame_chrome {
            top_children.push(self.emit_row_node(row, 0.0));
        }

        for win in &scene.windows {
            let mut win_parts = Vec::with_capacity(4);
            if !win.body_rows.is_empty() {
                let body_ids: Vec<NodeId> = win
                    .body_rows
                    .iter()
                    .map(|r| self.emit_row_node(r, 0.0))
                    .collect();
                let mut body = self.group(win.body_clip, &body_ids, false);
                if win.scroll_offset_px.x.abs() > 1e-4 || win.scroll_offset_px.y.abs() > 1e-4 {
                    body = self.transform(
                        Transform2D::translate(win.scroll_offset_px.x, win.scroll_offset_px.y),
                        body,
                    );
                }
                body = self.clip_rect(win.body_clip, body);
                win_parts.push(body);
            }
            if !win.chrome_rows.is_empty() {
                let chrome_ids: Vec<NodeId> = win
                    .chrome_rows
                    .iter()
                    .map(|r| self.emit_row_node(r, 0.0))
                    .collect();
                let chrome = self.group(win.outer_bounds, &chrome_ids, false);
                win_parts.push(self.clip_rect(win.outer_bounds, chrome));
            }
            for nv in &win.native_views {
                let cr = nv.presentation.content_rect();
                let r = Rect::new(cr.x(), cr.y(), cr.width(), cr.height());
                win_parts.push(self.native_view(NativeViewNode {
                    xwidget_id: nv.xwidget_id,
                    view_id: nv.view_id,
                    bounds: r,
                }));
            }

            let mut win_node = self.group(win.outer_bounds, &win_parts, false);
            if let Some(eff) = win.layer_effect {
                if eff.backdrop_blur_radius > 0.0 {
                    win_node = self.filter(
                        FilterKind::BackdropBlur {
                            radius_px: eff.backdrop_blur_radius,
                        },
                        win.outer_bounds,
                        win_node,
                    );
                }
                if eff.opacity < 0.999 {
                    win_node = self.opacity(eff.opacity, false, win.outer_bounds, win_node);
                }
            }
            top_children.push(win_node);
        }

        // 帧级分割线、滚动条与动态光标归入 dynamic_tier 组
        let mut dyn_children = Vec::with_capacity(
            scene.frame_borders.len() + scene.scroll_bars.len() * 2 + scene.cursors.len(),
        );
        for &b in &scene.frame_borders {
            dyn_children.push(self.quad(b));
        }
        for sb in &scene.scroll_bars {
            self.push_scroll_bar_quads(sb, &mut dyn_children);
        }
        if cursor_visible {
            for c in &scene.cursors {
                dyn_children.push(self.cursor(c.clone()));
            }
        }
        if !dyn_children.is_empty() {
            top_children.push(self.group(frame_rect, &dyn_children, true));
        }

        let mut root = self.group(frame_rect, &top_children, false);
        if idle_dim_alpha > 0.001 {
            let dim = self.quad(QuadPrimitive::solid(
                frame_rect,
                None,
                Color::new(0.0, 0.0, 0.0, idle_dim_alpha.clamp(0.0, 1.0)),
            ));
            root = self.group(frame_rect, &[root, dim], false);
        }
        root
    }

    fn push_scroll_bar_quads(&mut self, sb: &ScrollBarPrimitive, dst: &mut Vec<NodeId>) {
        dst.push(self.quad(QuadPrimitive::solid(sb.bounds, sb.clip_rect, sb.track_color)));
        let thumb_rect = if sb.horizontal {
            Rect::new(
                sb.bounds.x + sb.thumb_start,
                sb.bounds.y + 1.0,
                sb.thumb_size,
                (sb.bounds.height - 2.0).max(1.0),
            )
        } else {
            Rect::new(
                sb.bounds.x + 1.0,
                sb.bounds.y + sb.thumb_start,
                (sb.bounds.width - 2.0).max(1.0),
                sb.thumb_size,
            )
        };
        dst.push(self.quad(QuadPrimitive::solid(thumb_rect, sb.clip_rect, sb.thumb_color)));
    }

    /// 用正交容器拼装 Child Frame（`corfu` / `pyim` / `posframe`）：
    /// `Clip(clip_in_root) -> Transform(abs_origin, scale) -> Opacity -> Group [ DropShadow, Clip(Rounded), Panel+Body ]`
    pub fn emit_child_frame(&mut self, spec: ChildFrameCompositeSpec<'_>) -> NodeId {
        let local_rect = Rect::new(0.0, 0.0, spec.scene.size_px.width, spec.scene.size_px.height);
        let radii = [spec.corner_radius; 4];

        let mut parts = Vec::with_capacity(4);
        if spec.shadow_blur_px > 0.0 && spec.shadow_color.a > 0.0 {
            let pad = spec.shadow_blur_px;
            let shadow_rect = Rect::new(
                spec.shadow_offset.x - pad,
                spec.shadow_offset.y - pad,
                local_rect.width + pad * 2.0,
                local_rect.height + pad * 2.0,
            );
            parts.push(self.quad(QuadPrimitive::drop_shadow(
                shadow_rect,
                None,
                spec.shadow_color,
                radii,
                spec.shadow_blur_px,
            )));
        }

        let mut inner_parts = Vec::with_capacity(3);
        let bg_panel = QuadPrimitive {
            bounds: local_rect,
            clip_rect: None,
            fill_color: Color::new(
                spec.scene.background.r,
                spec.scene.background.g,
                spec.scene.background.b,
                spec.scene.background_alpha,
            ),
            border_color: spec.border_color,
            border_widths: [spec.border_width; 4],
            corner_radii: radii,
            kind: if spec.corner_radius > 0.0 || spec.border_width > 0.0 {
                QuadKind::RoundedBox
            } else {
                QuadKind::Solid
            },
            wave_params: [0.0; 3],
        };
        inner_parts.push(self.quad(bg_panel));
        inner_parts.push(self.emit_frame_scene_subtree(spec.scene, None, 0.0, spec.cursor_visible));

        let mut clipped_content = self.group(local_rect, &inner_parts, false);
        clipped_content = self.clip_rounded(local_rect, radii, clipped_content);
        if spec.backdrop_blur_px > 0.0 {
            clipped_content = self.filter(
                FilterKind::BackdropBlur {
                    radius_px: spec.backdrop_blur_px,
                },
                local_rect,
                clipped_content,
            );
        }
        parts.push(clipped_content);

        let mut child_group = self.group(local_rect, &parts, false);
        child_group = self.opacity(spec.opacity, false, local_rect, child_group);
        let xform = Transform2D::translate_scale_around(
            spec.abs_origin.x,
            spec.abs_origin.y,
            spec.scale,
            spec.scale,
            local_rect.width * 0.5,
            local_rect.height * 0.5,
        );
        child_group = self.transform(xform, child_group);
        self.clip_rect(spec.clip_in_root, child_group)
    }

    /// 用正交容器拼装通用弹出面板（PopupMenu / Tooltip），后端零专用代码。
    pub fn emit_popup_panel(&mut self, spec: PopupPanelSpec<'_>) -> NodeId {
        let radii = [spec.corner_radius; 4];
        let mut parts = Vec::with_capacity(4 + spec.separators.len() + spec.item_glyphs.len());
        if spec.shadow_blur_px > 0.0 && spec.shadow_color.a > 0.0 {
            let pad = spec.shadow_blur_px;
            parts.push(self.quad(QuadPrimitive::drop_shadow(
                Rect::new(
                    spec.bounds.x - pad,
                    spec.bounds.y - pad + 4.0,
                    spec.bounds.width + pad * 2.0,
                    spec.bounds.height + pad * 2.0,
                ),
                None,
                spec.shadow_color,
                radii,
                spec.shadow_blur_px,
            )));
        }
        let mut inner = Vec::with_capacity(2 + spec.separators.len() + spec.item_glyphs.len());
        inner.push(self.quad(QuadPrimitive {
            bounds: spec.bounds,
            clip_rect: None,
            fill_color: spec.fill_color,
            border_color: spec.border_color,
            border_widths: [spec.border_width; 4],
            corner_radii: radii,
            kind: QuadKind::RoundedBox,
            wave_params: [0.0; 3],
        }));
        if let Some((hr, hc)) = spec.highlight_rect {
            inner.push(self.quad(QuadPrimitive::solid(hr, Some(spec.bounds), hc)));
        }
        for &sep in spec.separators {
            inner.push(self.quad(QuadPrimitive::solid(sep, Some(spec.bounds), spec.separator_color)));
        }
        for run in spec.item_glyphs {
            if !run.is_empty() {
                inner.push(self.glyph_run(spec.bounds, Arc::clone(run)));
            }
        }
        let inner_group = self.group(spec.bounds, &inner, true);
        let clipped = self.clip_rounded(spec.bounds, radii, inner_group);
        parts.push(clipped);
        self.group(spec.bounds, &parts, true)
    }

    /// 封口构建不可变 [`SceneGraph`]。
    pub fn finish(self, base: &FrameScene, root: NodeId, static_gen: u64) -> SceneGraph {
        let mut active_dynamic = base.active_dynamic_surfaces.clone();
        for id in self.active_dynamic.videos {
            if !active_dynamic.videos.contains(&id) {
                active_dynamic.videos.push(id);
            }
        }
        for id in self.active_dynamic.texture_webviews {
            if !active_dynamic.texture_webviews.contains(&id) {
                active_dynamic.texture_webviews.push(id);
            }
        }
        for id in self.active_dynamic.shader_surfaces {
            if !active_dynamic.shader_surfaces.contains(&id) {
                active_dynamic.shader_surfaces.push(id);
            }
        }
        for id in self.active_dynamic.animated_images {
            if !active_dynamic.animated_images.contains(&id) {
                active_dynamic.animated_images.push(id);
            }
        }
        SceneGraph {
            presentation_id: base.presentation_id,
            frame_id: base.frame_id,
            size_px: base.size_px,
            background: base.background,
            background_alpha: base.background_alpha,
            font_catalog_generation: base.font_catalog_generation,
            desktop_font_render_options: base.desktop_font_render_options,
            static_gen,
            root,
            nodes: self.nodes,
            child_lists: self.child_lists,
            transforms: self.transforms,
            resources: Arc::clone(&base.resources),
            active_dynamic_surfaces: active_dynamic,
            build_stats: base.build_stats,
            input_checkpoint: base.input_checkpoint.clone(),
        }
    }
}

impl FrameScene {
    /// 将当前 [`FrameScene`] 转换为 15 节点扁平 Arena [`SceneGraph`]。
    pub fn to_scene_graph(
        &self,
        bg_gradient: Option<(Color, Color)>,
        idle_dim_alpha: f32,
        cursor_visible: bool,
        static_gen: u64,
    ) -> SceneGraph {
        let mut b = SceneGraphBuilder::new();
        let root = b.emit_frame_scene_subtree(self, bg_gradient, idle_dim_alpha, cursor_visible);
        b.finish(self, root, static_gen)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::FrameFaceMap;
    use crate::font::{CharFontTable, ResolvedFontTable, ShapedClusterTable};
    use crate::glyph_matrix::FringeBitmapTable;

    fn empty_frame_scene(w: f32, h: f32) -> FrameScene {
        FrameScene {
            presentation_id: PresentationId::new(1),
            frame_id: DisplayFrameId::new(1),
            size_px: Size::new(w, h),
            char_width: 8.0,
            char_height: 16.0,
            font_pixel_size: 14.0,
            background: Color::rgb(0.1, 0.1, 0.15),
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
        }
    }

    #[test]
    fn transform2d_compose_and_rect_mapping() {
        let parent = Transform2D::translate(100.0, 50.0);
        let child = Transform2D::translate_scale_around(10.0, 20.0, 2.0, 2.0, 0.0, 0.0);
        let combined = parent.compose(child);
        assert!(combined.is_axis_aligned());
        assert!(!combined.is_pure_translation());

        let mapped = combined.apply_rect(Rect::new(5.0, 10.0, 30.0, 40.0));
        assert!((mapped.x - 120.0).abs() < 1e-4);
        assert!((mapped.y - 90.0).abs() < 1e-4);
        assert!((mapped.width - 60.0).abs() < 1e-4);
        assert!((mapped.height - 80.0).abs() < 1e-4);
    }

    #[test]
    fn opacity_fast_path_vs_local_bbox_offscreen() {
        let base = empty_frame_scene(800.0, 600.0);
        let mut b = SceneGraphBuilder::new();
        let bounds = Rect::new(10.0, 20.0, 200.0, 100.0);
        let q1 = b.quad(QuadPrimitive::solid(bounds, None, Color::WHITE));
        let q2 = b.quad(QuadPrimitive::solid(bounds, None, Color::rgb(1.0, 0.0, 0.0)));

        // 单叶半透明 -> 自动免离屏下推
        let op_single = b.opacity(0.5, false, bounds, q1);
        // 重叠双叶 + hint_disjoint=false -> 触发局部 bbox 离屏
        let grp_overlap = b.group(bounds, &[q1, q2], false);
        let op_overlap = b.opacity(0.5, false, bounds, grp_overlap);
        // 重叠双叶但 alpha=0 -> 整树剔除
        let op_zero = b.opacity(0.0, false, bounds, grp_overlap);
        // BackdropBlur(0) 穿透，BackdropBlur(8) 触发局部 bbox 离屏
        let blur_zero = b.filter(FilterKind::BackdropBlur { radius_px: 0.0 }, bounds, q1);
        let blur_on = b.filter(FilterKind::BackdropBlur { radius_px: 8.0 }, bounds, q1);

        let root = b.group(
            Rect::new(0.0, 0.0, 800.0, 600.0),
            &[op_single, op_overlap, op_zero, blur_zero, blur_on],
            false,
        );
        let g = b.finish(&base, root, 1);

        assert_eq!(g.offscreen_requirement(op_single), OffscreenRequirement::None);
        assert_eq!(g.offscreen_requirement(op_overlap), OffscreenRequirement::LocalBbox(bounds));
        assert_eq!(g.offscreen_requirement(op_zero), OffscreenRequirement::Cull);
        assert_eq!(g.offscreen_requirement(blur_zero), OffscreenRequirement::None);
        assert_eq!(g.offscreen_requirement(blur_on), OffscreenRequirement::LocalBbox(bounds));
    }

    #[test]
    fn native_view_resolution_tracks_transform_clip_and_child_frame_occlusion() {
        let base = empty_frame_scene(800.0, 600.0);
        let child_scene = empty_frame_scene(200.0, 120.0);
        let mut b = SceneGraphBuilder::new();

        // 在 Win0 内放一个 NativeView，经 Transform(0, -10) 与 Clip(500, 100, 260, 200) 裁切
        let nv = b.native_view(NativeViewNode {
            xwidget_id: XwidgetId::new(1),
            view_id: WebViewId::new(7),
            bounds: Rect::new(520.0, 120.0, 220.0, 160.0),
        });
        let nv_xform = b.transform(Transform2D::translate(0.0, -10.0), nv);
        let nv_clip = b.clip_rect(Rect::new(500.0, 100.0, 260.0, 200.0), nv_xform);

        // 在其上方叠加一个 ChildFrame（位于 560, 150, 200×120）
        let cf = b.emit_child_frame(ChildFrameCompositeSpec {
            scene: &child_scene,
            abs_origin: Point::new(560.0, 150.0),
            clip_in_root: Rect::new(0.0, 0.0, 800.0, 600.0),
            scale: 1.0,
            opacity: 1.0,
            corner_radius: 8.0,
            border_width: 1.0,
            border_color: Color::WHITE,
            shadow_color: Color::new(0.0, 0.0, 0.0, 0.5),
            shadow_blur_px: 12.0,
            shadow_offset: Point::new(0.0, 6.0),
            backdrop_blur_px: 0.0,
            cursor_visible: false,
        });

        let root = b.group(Rect::new(0.0, 0.0, 800.0, 600.0), &[nv_clip, cf], false);
        let g = b.finish(&base, root, 2);
        let resolved = g.resolve_native_views();
        assert_eq!(resolved.len(), 1);
        assert!(resolved[0].visible);
        assert_eq!(resolved[0].target_bounds, Rect::new(520.0, 110.0, 220.0, 160.0));
        assert_eq!(resolved[0].visible_clip, Rect::new(520.0, 110.0, 220.0, 160.0));
        // ChildFrame 的实心面板应自动被识别为遮挡矩形
        assert!(!resolved[0].occluded_rects.is_empty());
        assert_eq!(resolved[0].occluded_rects[0], Rect::new(560.0, 150.0, 180.0, 120.0));
    }

    #[test]
    fn canvas_and_gpu_texture_nodes_register_dynamic_surfaces() {
        let base = empty_frame_scene(400.0, 300.0);
        let mut b = SceneGraphBuilder::new();
        let mut path = VectorPath::new();
        path.move_to(0.0, 0.0).line_to(100.0, 50.0).close();
        let c_node = b.canvas(CanvasNode {
            canvas_id: CanvasId(42),
            content_hash: 0xDEAD_BEEF,
            dst_rect: Rect::new(10.0, 10.0, 100.0, 50.0),
            logical_size: Size::new(100.0, 50.0),
            commands: Arc::from([CanvasCommand::FillPath {
                path: Arc::new(path),
                rule: FillRule::NonZero,
                paint: CanvasPaint::Solid(Color::rgb(0.2, 0.8, 0.5)),
            }]),
        });
        let tex_node = b.gpu_texture(GpuTextureNode {
            source: GpuTextureSource::ShaderSurface(SurfaceId::new(9)),
            dst_rect: Rect::new(10.0, 70.0, 200.0, 80.0),
            uv_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            sampling: TextureFilter::Linear,
            color_space: TextureColorSpace::Srgb,
            premultiplied: true,
            flip_y: false,
            opacity: 1.0,
            fallback_bg: Color::BLACK,
        });
        let root = b.group(Rect::new(0.0, 0.0, 400.0, 300.0), &[c_node, tex_node], false);
        let g = b.finish(&base, root, 3);
        assert_eq!(g.active_dynamic_surfaces.shader_surfaces, vec![SurfaceId::new(9)]);
        assert!(matches!(g.node(c_node), Some(SceneNode::Canvas(_))));
        assert!(matches!(g.node(tex_node), Some(SceneNode::GpuTexture(_))));
    }
}
