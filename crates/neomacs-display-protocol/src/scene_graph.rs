//! Neomacs Compositional Scene Graph IR v3（5 容器 + 7 叶子 + 帧级元数据）。
//!
//! 设计铁律：**IR 按语义划分，管线按批处理划分，渲染器实现细节不进 IR**。
//!
//! 节点集合（全部坐标均为局部坐标系，由外层 `TransformNode` 累积到世界坐标）：
//! - **5 个正交合成容器（Combinators）**：
//!   1. [`GroupNode`]（严格 Z-Order 有序子树 + `Volatility` 提示）
//!   2. [`TransformNode`]（2D 变换 + 跨帧稳定 [`TransformKey`] + [`TransformKind`] 分类 + [`PixelSnapPolicy`]）
//!   3. [`ClipNode`]（轴对齐 `Rect` 硬件 Scissor / `RoundedRect` 片元 SDF 或 Mask 裁切）
//!   4. [`EffectNode`]（合并原 `Opacity` 与 `Filter`：单一隔离上下文，避免嵌套双重离屏；纯 `alpha + hint_disjoint` 免离屏下推）
//!   5. [`CacheNode`]（`payload: Arc<SubScene>` 跨帧 O(1) 共享的持久化子场景提示节点，渲染器忽略它仍须画出一致结果）
//! - **7 个正交叶子原语（Leaves）**：
//!   1. [`QuadNode`]（语义拆分为 `Rect`（含四边独立颜色/宽度）、`Gradient`（多停靠点）、`BoxShadow`）
//!   2. [`DecorationNode`]（独立文本线装饰：`Line` / `Wave` / `Dots` / `Dashes` / `Double`）
//!   3. [`GlyphRunNode`]（不可变 `Arc<[SceneTextGlyph]>`，补齐半透明/滤镜/非轴对齐回落灰度 AA 契约）
//!   4. [`TextureNode`]（合并原 `Image` / `Fringe` / `GpuTexture`，统一 [`TextureSource`] + `repeat/tile` + `sampling` + `opacity`，剔除 `OffscreenLayer`）
//!   5. [`CanvasNode`]（一等 2D 矢量命令流 `Arc<[CanvasCommand]>` + 外层 scale 重光栅化契约）
//!   6. [`BackdropNode`]（独立叶子：读取当前目标在 `shape` 范围内的已绘像素做滤镜后回写，修复原与子树滤镜混用导致的数据依赖倒置）
//!   7. [`NativeViewNode`]（WebView2 / WKWebView 宿主锚点 + Effect/Affine 下降级契约）
//! - **帧级元数据**：
//!   - [`CursorInfo`]（取代 `CursorNode`，光标本身由 Builder 降级为动态 `Group[Quad, GlyphRun]` + 稳定 `TransformKey::ActiveCursor`）
//!   - [`ShaderSchedule`]（承载从 `ShaderPassSpec` 剥离出的 `settle_ms` 调度策略）
//!   - [`ActiveDynamicSurfaces`]、`static_gen`

use crate::font::FontCatalogGeneration;
use crate::frame_chrome::PresentationId;
use crate::frame_glyphs::{CursorStyle, FringeBitmapKind, FringeSide, WindowCursor};
use crate::image::{ImageGlyphPresentation, ImageSourceRect};
use crate::input_progress::InputCheckpoint;
use crate::scene_ir::{
    ActiveDynamicSurfaces, DecorationPrimitive, DecorationStyle, ExternalSurfaceKey,
    ExternalTexturePrimitive, FrameScene, FrameSceneResources, FringePrimitive, ImagePrimitive,
    QuadKind, QuadPrimitive, ResolvedNativeViewPlacement, RowPrimitives, RowSceneId, RowSceneNode,
    SceneBuildStats, SceneTextGlyph, ScrollBarPrimitive,
};
use crate::types::{
    Color, DisplayFrameId, DisplayWindowId, ImageId, Point, Rect, Size, SurfaceId, VideoId,
    WebViewId, XwidgetId,
};
use rustc_hash::{FxHashMap, FxHasher};
use smallvec::SmallVec;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

/// 扁平 Arena 节点句柄（4 字节紧凑索引，零指针追逐）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(pub u32);

/// 扁平变换表句柄，直接映射到 GPU `Transform2D` `StorageBuffer` 下标。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct TransformId(pub u32);

/// 扁平资源作用域句柄，指向 [`SceneGraph::resource_tables`] 中的 [`FrameSceneResources`]。
///
/// 约定：`ResourceScopeId(0)` 恒为根帧资源表；每个合成进来的 Child Frame 拥有独立作用域，
/// 避免不同帧的本地 `FaceId`、`char_fonts`、`shaped_clusters` 与 `fringe_bitmaps` 互相串台或丢失。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct ResourceScopeId(pub u32);

/// 矢量画布稳定标识（用于 GPU 纹理与 CPU Pixmap 跨帧缓存索引）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CanvasId(pub u64);

/// 变换矩阵数学类别（参照 WebRender ScaleOffset / Affine 区分）。
///
/// 降级契约：
/// - `Identity` / `Translate`：硬件 Scissor、LCD 子像素 AA、CPU `memmove` 滚动快路径、NativeView 均全速可用；
/// - `ScaleTranslate`：支持轴对齐 Scissor 与 SDF 圆角；非整数缩放下 `GlyphRun` 必须回落灰度 AA、`Canvas` 按有效 scale 重光栅化；
/// - `Affine`（含旋转/错切）：强制灰度 AA、`Clip` 走 Mask、`NativeView` 按 [`NativeViewDegradePolicy`] 降级、禁用 CPU `memmove`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TransformKind {
    #[default]
    Identity,
    Translate,
    ScaleTranslate,
    Affine,
}

/// 平移像素对齐策略（明确滚动小数偏移的字形与边框对齐语义）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PixelSnapPolicy {
    /// 保持亚像素定位（适用于平滑滚动动画与缩放弹出）。
    #[default]
    Subpixel,
    /// 将最终屏幕平移分量四舍五入到整物理像素（适用于静态文本行与清晰 1px 细线）。
    RoundToPhysicalPixel,
}

/// 跨帧稳定的逻辑变换键：保证静态 GPU 实例缓冲中记录的 `TransformId` 跨帧指向同一逻辑变换。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransformKey {
    /// 恒等根变换（固定槽位 `TransformId(0)`）。
    Root,
    /// 指定窗口的正文滚动平移（滚动时仅更新此槽位的 32 字节矩阵）。
    WindowBodyScroll(DisplayWindowId),
    /// 指定行的局部坐标原点 + 行级 `y_bias`。
    RowOrigin(RowSceneId),
    /// 指定 Child Frame（`corfu` / `pyim` / `posframe`）的定位与弹出缩放。
    ChildFrame(u64),
    /// 指定窗口的活动光标定位（供渲染线程 120Hz 平滑移动动画直接覆写矩阵）。
    ActiveCursor(DisplayWindowId),
    /// 其他具名动画或业务自定义逻辑变换槽位。
    Custom(u64),
}

/// 跨帧稳定 `TransformId` 槽位分配器。
///
/// 同一个 [`TransformKey`] 在生命周期内始终映射到固定的 [`TransformId`]，
/// 使 GPU 静态缓冲里的实例可直接携带 `transform_id` 并在后续帧零重传复用。
#[derive(Clone, Debug)]
pub struct TransformSlotAllocator {
    key_to_id: FxHashMap<TransformKey, TransformId>,
    next_slot: u32,
}

impl Default for TransformSlotAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl TransformSlotAllocator {
    pub fn new() -> Self {
        let mut key_to_id = FxHashMap::default();
        key_to_id.insert(TransformKey::Root, TransformId(0));
        Self {
            key_to_id,
            next_slot: 1,
        }
    }

    /// 为逻辑键获取或分配跨帧稳定的 [`TransformId`]。
    pub fn id_for(&mut self, key: TransformKey) -> TransformId {
        if let Some(&id) = self.key_to_id.get(&key) {
            return id;
        }
        let id = TransformId(self.next_slot);
        self.next_slot = self.next_slot.saturating_add(1);
        self.key_to_id.insert(key, id);
        id
    }

    /// 查询已分配的稳定槽位（不创建新槽位）。
    pub fn lookup(&self, key: TransformKey) -> Option<TransformId> {
        self.key_to_id.get(&key).copied()
    }

    /// 当前已分配的槽位总数（含槽位 0）。
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.next_slot as usize
    }

    /// 帧间回收不再活跃的逻辑键（当槽位数超出上限时按需压缩重置）。
    pub fn retain_keys<F>(&mut self, mut keep: F)
    where
        F: FnMut(&TransformKey) -> bool,
    {
        self.key_to_id
            .retain(|k, _| matches!(k, TransformKey::Root) || keep(k));
    }
}

/// 2D 仿射变换矩阵（32 字节 16B 对齐，可直接作为 GPU `StorageBuffer` 元素零拷贝上传）。
///
/// 数学语义：
/// - `x' = m[0] * x + m[1] * y + offset[0]`
/// - `y' = m[2] * x + m[3] * y + offset[1]`
///
/// 在 [`SceneGraph::transforms`] 表中统一存储**已累积的世界变换矩阵**，
/// 供 GPU Vertex Shader 按 `transforms[instance.transform_id]` 一次查表直算屏幕坐标。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Transform2D {
    /// 行主序线性部分 `[m00, m01, m10, m11]`。
    pub m: [f32; 4],
    /// 平移分量 `[tx, ty]`。
    pub offset: [f32; 2],
    /// 16 字节对齐填充（可存放扩展标志位，默认 0）。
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
    pub fn translate_scale_around(
        tx: f32,
        ty: f32,
        sx: f32,
        sy: f32,
        pivot_x: f32,
        pivot_y: f32,
    ) -> Self {
        Self {
            m: [sx, 0.0, 0.0, sy],
            offset: [tx + pivot_x * (1.0 - sx), ty + pivot_y * (1.0 - sy)],
            _pad: [0.0, 0.0],
        }
    }

    /// 构造带旋转角度（弧度）的 2D 仿射变换。
    #[inline]
    pub fn rotate(radians: f32) -> Self {
        let (s, c) = radians.sin_cos();
        Self {
            m: [c, -s, s, c],
            offset: [0.0, 0.0],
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
        Rect::new(
            min_x,
            min_y,
            (max_x - min_x).max(0.0),
            (max_y - min_y).max(0.0),
        )
    }

    #[inline]
    pub fn classify(self) -> TransformKind {
        if self.is_identity() {
            TransformKind::Identity
        } else if self.is_pure_translation() {
            TransformKind::Translate
        } else if self.is_axis_aligned() {
            TransformKind::ScaleTranslate
        } else {
            TransformKind::Affine
        }
    }

    /// 按像素对齐策略对平移分量做规范化。
    #[inline]
    pub fn snapped(mut self, policy: PixelSnapPolicy, scale_factor: f32) -> Self {
        if matches!(policy, PixelSnapPolicy::RoundToPhysicalPixel) && scale_factor > 0.0 {
            self.offset[0] = (self.offset[0] * scale_factor).round() / scale_factor;
            self.offset[1] = (self.offset[1] * scale_factor).round() / scale_factor;
        }
        self
    }

    /// 估算线性部分的最大缩放系数（用于 `CanvasNode` 重光栅化键与字形 AA 回落判断）。
    #[inline]
    pub fn effective_scale(self) -> f32 {
        let sx = self.m[0].hypot(self.m[2]);
        let sy = self.m[1].hypot(self.m[3]);
        sx.max(sy)
    }

    /// 是否为严格恒等变换。
    #[inline]
    pub fn is_identity(self) -> bool {
        (self.m[0] - 1.0).abs() <= 1e-6
            && self.m[1].abs() <= 1e-6
            && self.m[2].abs() <= 1e-6
            && (self.m[3] - 1.0).abs() <= 1e-6
            && self.offset[0].abs() <= 1e-6
            && self.offset[1].abs() <= 1e-6
    }

    /// 是否为无旋转/错切的轴对齐变换。
    #[inline]
    pub fn is_axis_aligned(self) -> bool {
        self.m[1].abs() <= 1e-6 && self.m[2].abs() <= 1e-6
    }

    /// 是否为纯平移变换（CPU 后端可触发像素块 `memmove` 与零重采样 blit）。
    #[inline]
    pub fn is_pure_translation(self) -> bool {
        (self.m[0] - 1.0).abs() <= 1e-6
            && (self.m[3] - 1.0).abs() <= 1e-6
            && self.is_axis_aligned()
    }
}

// ---------------------------------------------------------------------------
// 5 个正交合成容器节点（Combinators）
// ---------------------------------------------------------------------------

/// 子树变化频率提示（渲染器优化提示，不影响最终像素语义）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Volatility {
    /// 静态/低频变化内容（窗口正文、Chrome、静态面板）。
    #[default]
    Static,
    /// 高频动态内容（光标、滚动条、选区、HUD 叠加层）。
    Dynamic,
}

/// 容器 #1：严格 Z-Order 有序子树容器。
#[derive(Clone, Debug)]
pub struct GroupNode {
    /// 子树在局部坐标系下的紧致包围盒。
    pub bounds: Rect,
    /// 指向所属 Arena `child_lists` 的连续子节点区间。
    pub children: Range<u32>,
    /// 变化频率提示（仅影响缓冲分层策略，不改变绘制语义）。
    pub volatility: Volatility,
    /// 可选资源作用域覆写：非 `None` 时，子树内所有 `GlyphRun`、`Cache` 与 `Mask1Bit`
    /// 均切换至对应的 [`FrameSceneResources`]（用于 Child Frame 独立字体/Face/Fringe 隔离）。
    pub resource_scope: Option<ResourceScopeId>,
}

/// 容器 #2：2D 仿射变换节点（携带跨帧稳定 `transform_id` 与局部变换矩阵）。
#[derive(Clone, Copy, Debug)]
pub struct TransformNode {
    /// 指向 `SceneGraph::transforms` 的世界矩阵槽位（跨帧稳定）。
    pub transform_id: TransformId,
    /// 可选稳定逻辑键（用于调试与动画热更新匹配）。
    pub key: Option<TransformKey>,
    /// 本节点的局部变换矩阵（`bake_world_transforms` 会沿父链累积写入 `transforms[transform_id]`）。
    pub local: Transform2D,
    /// 显式变换类别标记。
    pub kind: TransformKind,
    /// 平移像素对齐策略。
    pub snap: PixelSnapPolicy,
    pub child: NodeId,
}

/// 裁切形状：轴对齐矩形走硬件 Scissor，圆角矩形走片元 SDF 裁切或局部 Mask。
///
/// 嵌套规则：
/// - 矩形嵌套矩形：取轴对齐交集；
/// - 含圆角嵌套：边界盒取交集，像素覆盖率取各层圆角 SDF 的最小值（交集）；
/// - `NativeView` 的世界坐标裁切交集统一由 [`SceneGraph::resolve_native_views`] 计算。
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

/// 合成混合模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum BlendMode {
    #[default]
    Normal,
    Additive,
    Multiply,
    Screen,
    Replace,
}

/// 纯场景语义的自定义 Shader Pass 描述（已剥离 `settle_ms`/`iTime` 调度策略）。
#[derive(Clone, Debug)]
pub struct ShaderPassSpec {
    pub name: Arc<str>,
    pub surface_id: SurfaceId,
    pub blend: BlendMode,
    /// 最多 8 个自定义 `vec4<f32>` 静态 Uniform 槽位（光标位置由帧级 `cursor_info` 注入）。
    pub uniforms: Vec<(u8, [f32; 4])>,
}

/// 帧级 Shader 动画调度元数据（从 IR 节点中剥离，供渲染线程控制 VSync 省电唤醒）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderSchedule {
    pub surface_id: SurfaceId,
    pub settle_ms: u32,
}

/// 作用于子树内容的滤镜操作（仅含正向依赖子树内容的滤镜；`BackdropBlur` 已拆为独立叶子 [`BackdropNode`]）。
#[derive(Clone, Debug)]
pub enum FilterOp {
    GaussianBlur { radius_px: f32 },
    ColorMatrix([f32; 20]),
    ShaderPass(ShaderPassSpec),
}

impl FilterOp {
    #[inline]
    pub fn is_noop(&self) -> bool {
        matches!(self, Self::GaussianBlur { radius_px } if *radius_px <= 0.0)
    }
}

/// 容器 #4：统一视觉隔离层节点（合并原 `OpacityNode` 与 `FilterNode`）。
///
/// 语义与性能铁律：
/// - `alpha <= 0.001`：整棵子树直接剔除；
/// - `filters` 为空且 `blend == Normal` 且（`alpha >= 0.999` 或 `hint_disjoint` 或单叶子）：免离屏直接下推 `alpha`；
/// - 同时携带 `alpha < 1` 与 `filters` 时，合并进**单次**局部离屏合成，消除双重离屏浪费。
#[derive(Clone, Debug)]
pub struct EffectNode {
    pub alpha: f32,
    pub hint_disjoint: bool,
    pub filters: SmallVec<[FilterOp; 2]>,
    pub blend: BlendMode,
    /// 需要离屏隔离时的局部包围盒。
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

/// 跨帧不可变共享的局部坐标小 Arena（供 [`CacheNode`] O(1) `Arc` 挂载）。
///
/// 契约：
/// - 所有图元坐标均为相对于自身原点 `(0, 0)` 的**局部坐标**；
/// - 内部仅包含局部节点，不引用顶层 `SceneGraph` 的不稳定索引；
/// - 渲染器忽略外层 `CacheNode` 直接展开 `SubScene` 时，必须画出与命中缓存完全相同的像素结果。
#[derive(Clone, Debug)]
pub struct SubScene {
    pub root: NodeId,
    pub bounds: Rect,
    pub nodes: Vec<SceneNode>,
    pub child_lists: Vec<NodeId>,
}

impl SubScene {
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
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// 构造局部坐标 `SubScene` 的一次性构建器（脏行编译时调用一次，之后多帧 `Arc` 复用）。
    pub fn from_row_primitives(
        row_bounds: Rect,
        prims: &RowPrimitives,
    ) -> Arc<Self> {
        let ox = row_bounds.x;
        let oy = row_bounds.y;
        let local_bounds = Rect::new(0.0, 0.0, row_bounds.width, row_bounds.height);
        let cap = prims.bg_quads.len()
            + prims.border_quads.len()
            + prims.images.len()
            + prims.external_textures.len()
            + prims.decoration_quads.len()
            + prims.decorations.len()
            + 2;
        let mut nodes = Vec::with_capacity(cap);
        let mut child_lists = Vec::with_capacity(cap);
        let mut push = |node: SceneNode| -> NodeId {
            let id = NodeId(nodes.len() as u32);
            nodes.push(node);
            id
        };

        let shift_rect = |r: Rect| Rect::new(r.x - ox, r.y - oy, r.width, r.height);
        let shift_clip = |c: Option<Rect>| c.map(shift_rect);

        let mut kids = Vec::with_capacity(cap);
        for &q in &prims.bg_quads {
            kids.push(push(SceneNode::Quad(QuadNode::from_legacy_shifted(&q, ox, oy))));
        }
        for &q in &prims.border_quads {
            kids.push(push(SceneNode::Quad(QuadNode::from_legacy_shifted(&q, ox, oy))));
        }
        for &img in &prims.images {
            kids.push(push(SceneNode::Texture(TextureNode::from_image_shifted(
                &img, ox, oy,
            ))));
        }
        for ext in &prims.external_textures {
            kids.push(push(SceneNode::Texture(TextureNode::from_external_shifted(
                ext, ox, oy,
            ))));
        }
        // 注：`prims.fringes` 位于正文裁切区（`win.body_clip` / `row.clip_rect`）左右外侧的 Fringe 列中，
        // 统一由 `SceneGraphBuilder::emit_frame_scene_subtree` 挂入窗口级 Fringe 裁切层，
        // 避免在正文 SubScene 中被 `body_clip` 裁空且消除重复绘制。
        if !prims.text_glyphs.is_empty() {
            let local_glyphs: Vec<SceneTextGlyph> = prims
                .text_glyphs
                .iter()
                .map(|g| {
                    let mut lg = g.clone();
                    lg.x -= ox;
                    lg.y -= oy;
                    lg.baseline -= oy;
                    lg.clip_rect = shift_clip(lg.clip_rect);
                    lg
                })
                .collect();
            kids.push(push(SceneNode::GlyphRun(GlyphRunNode {
                bounds: local_bounds,
                glyphs: Arc::from(local_glyphs),
                allow_subpixel: true,
            })));
        }
        for d in &prims.decorations {
            kids.push(push(SceneNode::Decoration(DecorationNode {
                x0: d.x0 - ox,
                x1: d.x1 - ox,
                y: d.y - oy,
                thickness: d.thickness,
                color: d.color,
                style: d.style,
                clip_rect: shift_clip(d.clip_rect),
            })));
        }
        for &q in &prims.decoration_quads {
            if q.kind == QuadKind::WaveUnderline {
                kids.push(push(SceneNode::Decoration(DecorationNode {
                    x0: q.bounds.x - ox,
                    x1: q.bounds.x + q.bounds.width - ox,
                    y: q.bounds.y + q.bounds.height * 0.5 - oy,
                    thickness: q.wave_params[2].max(1.0),
                    color: q.fill_color,
                    style: DecorationStyle::Wave {
                        amplitude: q.wave_params[0].max(0.5),
                        wavelength: q.wave_params[1].max(2.0),
                    },
                    clip_rect: shift_clip(q.clip_rect),
                })));
            } else {
                kids.push(push(SceneNode::Quad(QuadNode::from_legacy_shifted(&q, ox, oy))));
            }
        }

        let start = child_lists.len() as u32;
        child_lists.extend_from_slice(&kids);
        let end = child_lists.len() as u32;
        let root = push(SceneNode::Group(GroupNode {
            bounds: local_bounds,
            children: start..end,
            volatility: Volatility::Static,
            resource_scope: None,
        }));

        Arc::new(Self {
            root,
            bounds: local_bounds,
            nodes,
            child_lists,
        })
    }
}

/// 容器 #5：持久化内容寻址缓存锚点（`Arc<SubScene>` 跨帧 O(1) 共享）。
///
/// 契约：`CacheNode` 仅是缓存优化提示，任何语义不得依赖缓存命中状态。
#[derive(Clone, Debug)]
pub struct CacheNode {
    pub key: CacheKey,
    pub content_hash: u64,
    /// 局部包围盒（通常与 `payload.bounds` 一致）。
    pub bounds: Rect,
    /// 跨帧 `Arc` 共享的局部坐标子场景。
    pub payload: Arc<SubScene>,
}

// ---------------------------------------------------------------------------
// 7 个正交叶子原语节点（Leaves）
// ---------------------------------------------------------------------------

/// 四边独立边框描述（支持 Emacs `:box (:style released-button / pressed-button)` 明暗四边配色）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BorderSpec {
    /// `[top, right, bottom, left]` 边框宽度（逻辑像素）。
    pub widths: [f32; 4],
    /// `[top, right, bottom, left]` 独立边框颜色。
    pub colors: [Color; 4],
}

impl Default for BorderSpec {
    #[inline]
    fn default() -> Self {
        Self::NONE
    }
}

impl BorderSpec {
    pub const NONE: Self = Self {
        widths: [0.0; 4],
        colors: [Color::TRANSPARENT; 4],
    };

    #[inline]
    pub const fn uniform(width: f32, color: Color) -> Self {
        Self {
            widths: [width; 4],
            colors: [color; 4],
        }
    }

    #[inline]
    pub const fn per_side(widths: [f32; 4], colors: [Color; 4]) -> Self {
        Self { widths, colors }
    }

    /// 构造 Emacs `:box (:style released-button / pressed-button)` 3D 立体边框。
    #[inline]
    pub const fn bevel_3d(width: f32, light: Color, dark: Color, pressed: bool) -> Self {
        let (tl, br) = if pressed { (dark, light) } else { (light, dark) };
        Self {
            widths: [width; 4],
            colors: [tl, br, br, tl],
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.widths.iter().all(|&w| w <= 0.0) || self.colors.iter().all(|c| c.a <= 0.0)
    }

    #[inline]
    pub fn is_uniform_color(&self) -> bool {
        self.colors[0] == self.colors[1]
            && self.colors[1] == self.colors[2]
            && self.colors[2] == self.colors[3]
    }
}

/// 渐变色停靠点。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientStop {
    /// 归一化位置 `[0.0..=1.0]`。
    pub offset: f32,
    pub color: Color,
}

/// 叶子 #1：语义拆分的矩形原语（GPU 侧仍可合批进同一条 instanced 管线）。
#[derive(Clone, Debug, PartialEq)]
pub enum QuadNode {
    /// 实心 / 圆角 / 四边独立边框矩形。
    Rect {
        bounds: Rect,
        clip_rect: Option<Rect>,
        fill: Color,
        border: BorderSpec,
        corner_radii: [f32; 4],
    },
    /// 线性渐变矩形（支持多停靠点与圆角）。
    Gradient {
        bounds: Rect,
        clip_rect: Option<Rect>,
        /// 归一化起止点（如纵向渐变 `(0,0) -> (0,1)`）。
        start: Point,
        end: Point,
        stops: SmallVec<[GradientStop; 4]>,
        corner_radii: [f32; 4],
    },
    /// 独立外扩/内嵌盒阴影（拥有独立的阴影包围盒与剔除契约）。
    BoxShadow {
        /// 被投影主体的局部矩形（最终绘制区域自动外扩 `blur_sigma + spread`）。
        bounds: Rect,
        clip_rect: Option<Rect>,
        color: Color,
        offset: Point,
        blur_sigma: f32,
        spread: f32,
        inset: bool,
        corner_radii: [f32; 4],
    },
}

impl QuadNode {
    #[inline]
    pub fn solid(bounds: Rect, clip_rect: Option<Rect>, fill: Color) -> Self {
        Self::Rect {
            bounds,
            clip_rect,
            fill,
            border: BorderSpec::NONE,
            corner_radii: [0.0; 4],
        }
    }

    #[inline]
    pub fn rounded_box(
        bounds: Rect,
        clip_rect: Option<Rect>,
        fill: Color,
        border: BorderSpec,
        corner_radii: [f32; 4],
    ) -> Self {
        Self::Rect {
            bounds,
            clip_rect,
            fill,
            border,
            corner_radii,
        }
    }

    #[inline]
    pub fn vertical_gradient(
        bounds: Rect,
        clip_rect: Option<Rect>,
        top_color: Color,
        bottom_color: Color,
        corner_radii: [f32; 4],
    ) -> Self {
        let mut stops = SmallVec::new();
        stops.push(GradientStop {
            offset: 0.0,
            color: top_color,
        });
        stops.push(GradientStop {
            offset: 1.0,
            color: bottom_color,
        });
        Self::Gradient {
            bounds,
            clip_rect,
            start: Point::new(0.0, 0.0),
            end: Point::new(0.0, 1.0),
            stops,
            corner_radii,
        }
    }

    #[inline]
    pub fn drop_shadow(
        box_bounds: Rect,
        clip_rect: Option<Rect>,
        color: Color,
        offset: Point,
        blur_sigma: f32,
        spread: f32,
        corner_radii: [f32; 4],
    ) -> Self {
        Self::BoxShadow {
            bounds: box_bounds,
            clip_rect,
            color,
            offset,
            blur_sigma: blur_sigma.max(0.5),
            spread,
            inset: false,
            corner_radii,
        }
    }

    /// 估算节点的真实局部包围盒（`BoxShadow` 自动包含偏移、扩散与模糊外扩）。
    #[inline]
    pub fn visual_bounds(&self) -> Rect {
        match self {
            Self::Rect { bounds, .. } | Self::Gradient { bounds, .. } => *bounds,
            Self::BoxShadow {
                bounds,
                offset,
                blur_sigma,
                spread,
                inset,
                ..
            } => {
                if *inset {
                    *bounds
                } else {
                    let pad = blur_sigma.max(0.0) + spread.max(0.0);
                    Rect::new(
                        bounds.x + offset.x - pad,
                        bounds.y + offset.y - pad,
                        (bounds.width + pad * 2.0).max(0.0),
                        (bounds.height + pad * 2.0).max(0.0),
                    )
                }
            }
        }
    }

    /// 兼容旧 `QuadPrimitive` 构造并可选平移到局部坐标。
    pub fn from_legacy_shifted(q: &QuadPrimitive, ox: f32, oy: f32) -> Self {
        let bounds = Rect::new(q.bounds.x - ox, q.bounds.y - oy, q.bounds.width, q.bounds.height);
        let clip_rect = q
            .clip_rect
            .map(|c| Rect::new(c.x - ox, c.y - oy, c.width, c.height));
        match q.kind {
            QuadKind::Solid | QuadKind::RoundedBox => Self::Rect {
                bounds,
                clip_rect,
                fill: q.fill_color,
                border: BorderSpec::per_side(q.border_widths, [q.border_color; 4]),
                corner_radii: q.corner_radii,
            },
            QuadKind::LinearGradient => {
                Self::vertical_gradient(bounds, clip_rect, q.fill_color, q.border_color, q.corner_radii)
            }
            QuadKind::DropShadow => {
                let sigma = q.wave_params[0].max(0.5);
                let inner = Rect::new(
                    bounds.x + sigma,
                    bounds.y + sigma,
                    (bounds.width - sigma * 2.0).max(0.0),
                    (bounds.height - sigma * 2.0).max(0.0),
                );
                Self::drop_shadow(
                    inner,
                    clip_rect,
                    q.fill_color,
                    Point::new(0.0, 0.0),
                    sigma,
                    0.0,
                    q.corner_radii,
                )
            }
            QuadKind::WaveUnderline => Self::Rect {
                bounds,
                clip_rect,
                fill: q.fill_color,
                border: BorderSpec::NONE,
                corner_radii: [0.0; 4],
            },
        }
    }
}

/// 叶子 #2：独立文本线装饰原语（underline / overline / strike-through）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecorationNode {
    pub x0: f32,
    pub x1: f32,
    pub y: f32,
    pub thickness: f32,
    pub color: Color,
    pub style: DecorationStyle,
    pub clip_rect: Option<Rect>,
}

impl DecorationNode {
    /// 计算装饰线在局部坐标系下的紧致包围盒。
    #[inline]
    pub fn visual_bounds(&self) -> Rect {
        let w = (self.x1 - self.x0).max(0.0);
        let t = self.thickness.max(1.0);
        match self.style {
            DecorationStyle::Line | DecorationStyle::Dots | DecorationStyle::Dashes => {
                Rect::new(self.x0, self.y, w, t)
            }
            DecorationStyle::Double => Rect::new(self.x0, self.y, w, t * 2.0 + 1.0),
            DecorationStyle::Wave { amplitude, .. } => {
                let amp = amplitude.max(0.5);
                let h = t + amp * 2.0 + 1.0;
                Rect::new(self.x0, self.y - h * 0.5, w, h)
            }
        }
    }
}

/// 叶子 #3：不可变字形序列节点（跨帧 O(1) `Arc` 共享）。
///
/// 契约：
/// - 每个 [`SceneTextGlyph`] 携带逐字形颜色 (`fg`/`bg`) 与 `face_id`；
/// - 当位于 `alpha < 0.999`、`EffectNode` 离屏、`TransformKind::Affine` 或非整数缩放下时，
///   渲染器必须忽略 `allow_subpixel` 并强制回落灰度 AA，避免 LCD 子像素彩边伪影。
#[derive(Clone, Debug)]
pub struct GlyphRunNode {
    pub bounds: Rect,
    pub glyphs: Arc<[SceneTextGlyph]>,
    pub allow_subpixel: bool,
}

/// GPU/CPU 纹理采样滤波模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TextureFilter {
    #[default]
    Linear,
    Nearest,
}

/// 纹理色彩空间声明。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TextureColorSpace {
    #[default]
    Srgb,
    Linear,
    Bt709,
}

/// 纹理平铺模式（支持 Emacs face `:stipple` 背景平铺）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TextureRepeat {
    #[default]
    Clamp,
    RepeatX,
    RepeatY,
    RepeatXY,
}

/// 统一纹理来源（合并原 `Image` / `Fringe` / `GpuTexture`，移除破坏静态生命周期的 `OffscreenLayer`）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TextureSource {
    /// 静态或动图位图资产（PNG / JPEG / SVG / XPM / XBM / WebP 动图 / GIF / APNG）。
    Image {
        image_id: ImageId,
        source_rect: ImageSourceRect,
        presentation: ImageGlyphPresentation,
    },
    /// 1-bit 双色位图掩码（统一覆盖 Emacs Fringe、XBM 与 `:stipple` 平铺掩码）。
    ///
    /// 后端对小尺寸 Fringe 可走游程 Quad 快路径（零纹理切换），同时保留完整 `fg`/`bg` 双色语义。
    Mask1Bit {
        bitmap_index: u16,
        fg: Color,
        bg: Color,
        side: FringeSide,
        kind: FringeBitmapKind,
    },
    /// 硬件/软解视频帧纹理（CPU 后端无软件帧镜像时按 `fallback_bg` 降级）。
    Video(VideoId),
    /// 离屏 WebView 共享纹理（如 Linux WPE WebKit）。
    WebViewTexture(WebViewId),
    /// 用户自定义 WGSL/GLSL ShaderSurface 产出纹理。
    ShaderSurface(SurfaceId),
    /// 跨进程零拷贝共享 GPU 纹理句柄（DMA-BUF / DXGI Shared Handle / IOSurface）。
    ExternalShared(u64),
}

impl From<ExternalSurfaceKey> for TextureSource {
    #[inline]
    fn from(k: ExternalSurfaceKey) -> Self {
        match k {
            ExternalSurfaceKey::Video(id) => Self::Video(id),
            ExternalSurfaceKey::WebViewTexture(id) => Self::WebViewTexture(id),
            ExternalSurfaceKey::ShaderSurface(id) => Self::ShaderSurface(id),
        }
    }
}

/// 叶子 #4：统一纹理/掩码原语（合并原 `ImageNode` + `FringeNode` + `GpuTextureNode`）。
#[derive(Clone, Copy, Debug)]
pub struct TextureNode {
    pub source: TextureSource,
    pub dst_rect: Rect,
    pub uv_rect: Rect,
    pub clip_rect: Option<Rect>,
    pub sampling: TextureFilter,
    pub repeat: TextureRepeat,
    pub color_space: TextureColorSpace,
    pub premultiplied: bool,
    pub flip_y: bool,
    pub opacity: f32,
    /// 异步资源尚未就绪或 CPU 后端无法读取外部 GPU 纹理时的降级底色。
    pub fallback_bg: Color,
}

impl TextureNode {
    #[inline]
    pub fn from_image_shifted(img: &ImagePrimitive, ox: f32, oy: f32) -> Self {
        Self {
            source: TextureSource::Image {
                image_id: img.image_id,
                source_rect: img.source_rect,
                presentation: img.presentation,
            },
            dst_rect: Rect::new(
                img.dst_rect.x - ox,
                img.dst_rect.y - oy,
                img.dst_rect.width,
                img.dst_rect.height,
            ),
            uv_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            clip_rect: img
                .clip_rect
                .map(|c| Rect::new(c.x - ox, c.y - oy, c.width, c.height)),
            sampling: TextureFilter::Linear,
            repeat: TextureRepeat::Clamp,
            color_space: TextureColorSpace::Srgb,
            premultiplied: true,
            flip_y: false,
            opacity: 1.0,
            fallback_bg: img.fallback_bg,
        }
    }

    #[inline]
    pub fn from_fringe_shifted(fr: &FringePrimitive, ox: f32, oy: f32) -> Self {
        Self {
            source: TextureSource::Mask1Bit {
                bitmap_index: fr.bitmap_index,
                fg: fr.fg,
                bg: fr.bg,
                side: fr.side,
                kind: fr.kind,
            },
            dst_rect: Rect::new(
                fr.bounds.x - ox,
                fr.bounds.y - oy,
                fr.bounds.width,
                fr.bounds.height,
            ),
            uv_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            clip_rect: fr
                .clip_rect
                .map(|c| Rect::new(c.x - ox, c.y - oy, c.width, c.height)),
            sampling: TextureFilter::Nearest,
            repeat: TextureRepeat::Clamp,
            color_space: TextureColorSpace::Srgb,
            premultiplied: true,
            flip_y: false,
            opacity: 1.0,
            fallback_bg: fr.bg,
        }
    }

    #[inline]
    pub fn from_external_shifted(ext: &ExternalTexturePrimitive, ox: f32, oy: f32) -> Self {
        Self {
            source: TextureSource::from(ext.surface),
            dst_rect: Rect::new(
                ext.dst_rect.x - ox,
                ext.dst_rect.y - oy,
                ext.dst_rect.width,
                ext.dst_rect.height,
            ),
            uv_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            clip_rect: ext
                .clip_rect
                .map(|c| Rect::new(c.x - ox, c.y - oy, c.width, c.height)),
            sampling: TextureFilter::Linear,
            repeat: TextureRepeat::Clamp,
            color_space: TextureColorSpace::Srgb,
            premultiplied: true,
            flip_y: false,
            opacity: ext.opacity,
            fallback_bg: ext.fallback_bg,
        }
    }
}

/// 2D 矢量路径指令（供 `CanvasNode` 与 `tiny-skia` 共用）。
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

    pub fn cubic_to(
        &mut self,
        c1x: f32,
        c1y: f32,
        c2x: f32,
        c2y: f32,
        x: f32,
        y: f32,
    ) -> &mut Self {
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

/// 叶子 #5：一等 2D 矢量画布节点（坐标系为 `[0..logical_size]`，映射到 `dst_rect`）。
///
/// 重光栅化契约：当外层有效缩放因子 `scale_factor * xf.effective_scale()` 变化时，
/// 缓存键包含有效缩放因子以按新分辨率重光栅化，防止放大变糊。
#[derive(Clone, Debug)]
pub struct CanvasNode {
    pub canvas_id: CanvasId,
    pub content_hash: u64,
    pub dst_rect: Rect,
    pub logical_size: Size,
    pub commands: Arc<[CanvasCommand]>,
}

/// 背景滤镜操作（读取当前目标已绘制像素，经滤镜处理后回写）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BackdropFilter {
    Blur { radius_px: f32 },
    ColorMatrix([f32; 20]),
}

/// 叶子 #6：独立背景滤镜节点（毛玻璃效果）。
///
/// 数据依赖：消费**在此节点之前已绘制到当前渲染目标的像素**，在 `shape` 范围内执行模糊/调色并回写。
/// 在 GPU 端切分当前 RenderPass、拷贝目标局部区域至临时纹理模糊后回写；在 CPU 端直接回读当前 Pixmap 区域模糊回写。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BackdropNode {
    pub shape: ClipShape,
    pub filter: BackdropFilter,
}

/// 原生子视图处于 `EffectNode` 或 `TransformKind::Affine` 之下的降级策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum NativeViewDegradePolicy {
    /// 隐藏原生子视图（避免错位浮在旋转/半透明动画上方）。
    #[default]
    Hide,
    /// 忽略特效约束，仍按轴对齐包围盒摆放原生视图。
    IgnoreEffects,
}

/// 叶子 #7：宿主原生子视图锚点（Windows WebView2 / macOS WKWebView）。
#[derive(Clone, Copy, Debug)]
pub struct NativeViewNode {
    pub xwidget_id: XwidgetId,
    pub view_id: WebViewId,
    pub bounds: Rect,
    pub degrade_policy: NativeViewDegradePolicy,
}

// ---------------------------------------------------------------------------
// 统一 Arena 节点枚举（5 容器 + 7 叶子 = 12 变体）
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum SceneNode {
    // --- 5 Combinators ---
    Group(GroupNode),
    Transform(TransformNode),
    Clip(ClipNode),
    Effect(EffectNode),
    Cache(CacheNode),

    // --- 7 Orthogonal Leaves ---
    Quad(QuadNode),
    Decoration(DecorationNode),
    GlyphRun(GlyphRunNode),
    Texture(TextureNode),
    Canvas(CanvasNode),
    Backdrop(BackdropNode),
    NativeView(NativeViewNode),
}

/// 帧级光标元数据（替代原 `CursorNode`；供 ShaderPass `iCurrentCursor`、IME 定位、120Hz 光标平滑动画消费）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CursorInfo {
    pub window_id: DisplayWindowId,
    pub bounds: Rect,
    pub style: CursorStyle,
    pub color: Color,
    pub cursor_fg: Color,
    pub active: bool,
    /// 绑定到该光标动态子树的稳定变换槽位（渲染线程可直接覆写该矩阵驱动 120Hz 平滑滑动）。
    pub transform_id: TransformId,
}

/// 节点自动离屏判定结论（GPU 与 CPU 后端共享同一规则）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OffscreenRequirement {
    /// 无需离屏：直接绘制到当前目标（Swapchain 或父离屏）。
    None,
    /// 整棵子树完全不可见（如 `EffectNode { alpha <= 0.001 }`），直接剔除跳过。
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
    /// 静态内容代数：仅变换/光标滑动变化时保持不变，供 GPU 静态缓冲零重传复用。
    pub static_gen: u64,
    /// 静态拓扑与内容签名（用于 GPU 判定本帧是否可走纯 `transforms` 表热更新快路径）。
    pub static_signature: u64,
    pub root: NodeId,
    pub nodes: Vec<SceneNode>,
    pub child_lists: Vec<NodeId>,
    /// 已烘焙的世界变换表：直接作为 GPU `StorageBuffer` 上传，按 `TransformId` 索引。
    pub transforms: Vec<Transform2D>,
    /// 根帧资源表（等同于 `resource_tables[0]`，保留以兼容既有单帧访问路径）。
    pub resources: Arc<FrameSceneResources>,
    /// 全场景多帧资源作用域表：`[0]` 为根帧资源，`[1..]` 为各 Child Frame 独立资源。
    pub resource_tables: Vec<Arc<FrameSceneResources>>,
    /// 帧级光标元数据（非渲染节点）。
    pub cursor_info: Vec<CursorInfo>,
    /// 帧级 Shader 动画调度表（已从 `ShaderPassSpec` 剥离）。
    pub shader_schedules: Vec<ShaderSchedule>,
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

    /// 按 [`ResourceScopeId`] 查询对应的帧级资源表，越界时安全回退到根帧资源表。
    #[inline]
    pub fn resource_table(&self, scope: ResourceScopeId) -> &FrameSceneResources {
        self.resource_tables
            .get(scope.0 as usize)
            .map(Arc::as_ref)
            .unwrap_or(&self.resources)
    }

    /// 评估单个容器节点是否需要借用局部 bbox 瞬态离屏纹理。
    pub fn offscreen_requirement(&self, id: NodeId) -> OffscreenRequirement {
        let Some(node) = self.node(id) else {
            return OffscreenRequirement::Cull;
        };
        match node {
            SceneNode::Effect(eff) => {
                if eff.alpha <= 0.001 {
                    return OffscreenRequirement::Cull;
                }
                let has_active_filter = eff.filters.iter().any(|f| !f.is_noop());
                let needs_blend = eff.blend != BlendMode::Normal;
                let needs_alpha_isolation =
                    eff.alpha < 0.999 && !eff.hint_disjoint && !self.is_single_leaf(eff.child);
                if !has_active_filter && !needs_blend && !needs_alpha_isolation {
                    OffscreenRequirement::None
                } else if eff.bounds.width > 0.0 && eff.bounds.height > 0.0 {
                    OffscreenRequirement::LocalBbox(eff.bounds)
                } else {
                    OffscreenRequirement::None
                }
            }
            _ => OffscreenRequirement::None,
        }
    }

    /// 判断子树是否仅包含单一非容器叶子（允许纯透明 `EffectNode` 免离屏下推 `alpha`）。
    fn is_single_leaf(&self, mut id: NodeId) -> bool {
        for _ in 0..8 {
            let Some(node) = self.node(id) else {
                return false;
            };
            match node {
                SceneNode::Transform(t) => id = t.child,
                SceneNode::Clip(c) => id = c.child,
                SceneNode::Cache(c) => return c.payload.nodes.len() <= 2,
                SceneNode::Group(g) => {
                    let ch = self.children_of(g);
                    if ch.len() == 1 {
                        id = ch[0];
                    } else {
                        return ch.is_empty();
                    }
                }
                SceneNode::Effect(_) => return false,
                _ => return true,
            }
        }
        false
    }

    /// 沿顶层场景树烘焙每个 `TransformNode` 的累积世界矩阵至 `self.transforms[transform_id]`。
    ///
    /// 调用后，GPU Vertex Shader 可直接以 `transforms[instance.transform_id]` 查表求世界坐标，
    /// 无需在 CPU 端逐图元乘矩阵。
    pub fn bake_world_transforms(&mut self, scale_factor: f32) {
        if self.transforms.is_empty() {
            self.transforms.push(Transform2D::IDENTITY);
        } else {
            self.transforms[0] = Transform2D::IDENTITY;
        }
        let mut stack: Vec<(NodeId, Transform2D)> = vec![(self.root, Transform2D::IDENTITY)];
        while let Some((nid, parent_xf)) = stack.pop() {
            let Some(node) = self.nodes.get(nid.0 as usize) else {
                continue;
            };
            match node {
                SceneNode::Group(g) => {
                    let start = g.children.start as usize;
                    let end = (g.children.end as usize).min(self.child_lists.len());
                    for i in (start..end).rev() {
                        stack.push((self.child_lists[i], parent_xf));
                    }
                }
                SceneNode::Transform(t) => {
                    let world = parent_xf.compose(t.local).snapped(t.snap, scale_factor);
                    let idx = t.transform_id.0 as usize;
                    if idx >= self.transforms.len() {
                        self.transforms.resize(idx + 1, Transform2D::IDENTITY);
                    }
                    self.transforms[idx] = world;
                    stack.push((t.child, world));
                }
                SceneNode::Clip(c) => stack.push((c.child, parent_xf)),
                SceneNode::Effect(e) => stack.push((e.child, parent_xf)),
                _ => {}
            }
        }
    }

    /// 遍历整棵场景图，解算所有 [`NativeViewNode`] 的最终世界几何、裁切交集、降级隐藏与遮挡列表。
    pub fn resolve_native_views(&self) -> Vec<ResolvedNativeViewPlacement> {
        let frame_clip = Rect::new(0.0, 0.0, self.size_px.width, self.size_px.height);
        let mut results: Vec<ResolvedNativeViewPlacement> = Vec::new();
        self.walk_native_views(
            self.root,
            Transform2D::IDENTITY,
            Some(frame_clip),
            1.0,
            false,
            false,
            &mut results,
        );
        results
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_native_views(
        &self,
        id: NodeId,
        xform: Transform2D,
        clip: Option<Rect>,
        alpha: f32,
        in_effect: bool,
        in_affine: bool,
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
                    self.walk_native_views(child, xform, clip, alpha, in_effect, in_affine, out);
                }
            }
            SceneNode::Transform(t) => {
                let next_xform = xform.compose(t.local);
                let next_affine = in_affine || matches!(t.kind, TransformKind::Affine) || !next_xform.is_axis_aligned();
                self.walk_native_views(t.child, next_xform, clip, alpha, in_effect, next_affine, out);
            }
            SceneNode::Clip(c) => {
                let world_clip = xform.apply_rect(c.shape.bounding_rect());
                let next_clip = match clip {
                    Some(cur) => intersect_rect(cur, world_clip),
                    None => Some(world_clip),
                };
                if next_clip.is_some() {
                    self.walk_native_views(c.child, xform, next_clip, alpha, in_effect, in_affine, out);
                }
            }
            SceneNode::Effect(e) => {
                let eff_active = e.alpha < 0.999 || !e.filters.is_empty() || e.blend != BlendMode::Normal;
                self.walk_native_views(
                    e.child,
                    xform,
                    clip,
                    alpha * e.alpha,
                    in_effect || eff_active,
                    in_affine,
                    out,
                );
            }
            SceneNode::Cache(c) => {
                // 检查 SubScene 中是否有实心遮挡矩形
                self.walk_subscene_occluders(&c.payload, c.payload.root, xform, clip, alpha, out);
            }
            SceneNode::NativeView(nv) => {
                let target_bounds = xform.apply_rect(nv.bounds);
                let visible_clip = clip
                    .and_then(|c| intersect_rect(target_bounds, c))
                    .unwrap_or_else(|| Rect::new(0.0, 0.0, 0.0, 0.0));
                let degraded_hide = (in_effect || in_affine)
                    && matches!(nv.degrade_policy, NativeViewDegradePolicy::Hide);
                let visible = !degraded_hide && visible_clip.width > 0.0 && visible_clip.height > 0.0;
                out.push(ResolvedNativeViewPlacement {
                    view_id: nv.view_id,
                    target_bounds,
                    visible_clip,
                    occluded_rects: Vec::new(),
                    visible,
                });
            }
            SceneNode::Quad(q) => {
                self.record_quad_occlusion(q, xform, clip, alpha, out);
            }
            SceneNode::Decoration(_)
            | SceneNode::GlyphRun(_)
            | SceneNode::Texture(_)
            | SceneNode::Canvas(_)
            | SceneNode::Backdrop(_) => {}
        }
    }

    fn walk_subscene_occluders(
        &self,
        sub: &SubScene,
        id: NodeId,
        xform: Transform2D,
        clip: Option<Rect>,
        alpha: f32,
        out: &mut [ResolvedNativeViewPlacement],
    ) {
        if out.is_empty() {
            return;
        }
        let Some(node) = sub.node(id) else {
            return;
        };
        match node {
            SceneNode::Group(g) => {
                for &ch in sub.children_of(g) {
                    self.walk_subscene_occluders(sub, ch, xform, clip, alpha, out);
                }
            }
            SceneNode::Quad(q) => self.record_quad_occlusion(q, xform, clip, alpha, out),
            _ => {}
        }
    }

    fn record_quad_occlusion(
        &self,
        q: &QuadNode,
        xform: Transform2D,
        clip: Option<Rect>,
        alpha: f32,
        out: &mut [ResolvedNativeViewPlacement],
    ) {
        if out.is_empty() {
            return;
        }
        let (opaque, bounds) = match q {
            QuadNode::Rect { fill, bounds, .. } => (fill.a * alpha > 0.05, *bounds),
            QuadNode::Gradient { stops, bounds, .. } => {
                let max_a = stops.iter().map(|s| s.color.a).fold(0.0f32, f32::max);
                (max_a * alpha > 0.05, *bounds)
            }
            QuadNode::BoxShadow { .. } => (false, Rect::new(0.0, 0.0, 0.0, 0.0)),
        };
        if !opaque {
            return;
        }
        let world_q = xform.apply_rect(bounds);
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

/// Child Frame（`corfu` / `pyim` / `posframe`）上游组合入参。
pub struct ChildFrameCompositeSpec<'a> {
    pub child_id: u64,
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

/// 通用浮动面板（PopupMenu / Tooltip）组合入参。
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

/// 构建扁平 Arena [`SceneGraph`] 的构造器（支持注入跨帧 [`TransformSlotAllocator`]）。
pub struct SceneGraphBuilder<'a> {
    nodes: Vec<SceneNode>,
    child_lists: Vec<NodeId>,
    transforms: Vec<Transform2D>,
    owned_allocator: TransformSlotAllocator,
    external_allocator: Option<&'a mut TransformSlotAllocator>,
    extra_resources: Vec<Arc<FrameSceneResources>>,
    cursor_info: Vec<CursorInfo>,
    shader_schedules: Vec<ShaderSchedule>,
    active_dynamic: ActiveDynamicSurfaces,
    static_hasher: FxHasher,
}

impl Default for SceneGraphBuilder<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneGraphBuilder<'static> {
    pub fn new() -> Self {
        let mut transforms = Vec::with_capacity(32);
        transforms.push(Transform2D::IDENTITY);
        Self {
            nodes: Vec::with_capacity(128),
            child_lists: Vec::with_capacity(128),
            transforms,
            owned_allocator: TransformSlotAllocator::new(),
            external_allocator: None,
            extra_resources: Vec::new(),
            cursor_info: Vec::new(),
            shader_schedules: Vec::new(),
            active_dynamic: ActiveDynamicSurfaces::default(),
            static_hasher: FxHasher::default(),
        }
    }
}

impl<'a> SceneGraphBuilder<'a> {
    /// 使用外部持久化 [`TransformSlotAllocator`] 创建构造器，确保 `TransformId` 跨帧严格稳定。
    pub fn with_allocator(allocator: &'a mut TransformSlotAllocator) -> Self {
        let cap = allocator.slot_count().max(32);
        let transforms = vec![Transform2D::IDENTITY; cap];
        Self {
            nodes: Vec::with_capacity(128),
            child_lists: Vec::with_capacity(128),
            transforms,
            owned_allocator: TransformSlotAllocator::new(),
            external_allocator: Some(allocator),
            extra_resources: Vec::new(),
            cursor_info: Vec::new(),
            shader_schedules: Vec::new(),
            active_dynamic: ActiveDynamicSurfaces::default(),
            static_hasher: FxHasher::default(),
        }
    }

    #[inline]
    pub fn identity_transform(&self) -> TransformId {
        TransformId(0)
    }

    #[inline]
    fn alloc_transform_slot(&mut self, key: Option<TransformKey>) -> TransformId {
        let id = if let Some(k) = key {
            if let Some(ext) = self.external_allocator.as_deref_mut() {
                ext.id_for(k)
            } else {
                self.owned_allocator.id_for(k)
            }
        } else {
            let id = TransformId(self.transforms.len() as u32);
            self.transforms.push(Transform2D::IDENTITY);
            id
        };
        let idx = id.0 as usize;
        if idx >= self.transforms.len() {
            self.transforms.resize(idx + 1, Transform2D::IDENTITY);
        }
        id
    }

    #[inline]
    fn push_node(&mut self, node: SceneNode) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        id
    }

    /// 为子帧注册独立的 [`FrameSceneResources`] 作用域，返回对应的 [`ResourceScopeId`]。
    /// 若同一份 `Arc` 已登记过则直接复用其槽位，避免重复绑定切换。
    pub fn register_resources(&mut self, resources: Arc<FrameSceneResources>) -> ResourceScopeId {
        if let Some(idx) = self
            .extra_resources
            .iter()
            .position(|existing| Arc::ptr_eq(existing, &resources))
        {
            return ResourceScopeId((idx + 1) as u32);
        }
        let id = ResourceScopeId((self.extra_resources.len() + 1) as u32);
        self.extra_resources.push(resources);
        id
    }

    pub fn group(&mut self, bounds: Rect, children: &[NodeId], volatility: Volatility) -> NodeId {
        self.group_inner(bounds, children, volatility, None)
    }

    /// 构造携带独立 [`ResourceScopeId`] 的有序子树容器（供 Child Frame 隔离字体与 Face 表）。
    pub fn group_with_resource_scope(
        &mut self,
        bounds: Rect,
        children: &[NodeId],
        volatility: Volatility,
        scope: ResourceScopeId,
    ) -> NodeId {
        self.group_inner(bounds, children, volatility, Some(scope))
    }

    fn group_inner(
        &mut self,
        bounds: Rect,
        children: &[NodeId],
        volatility: Volatility,
        resource_scope: Option<ResourceScopeId>,
    ) -> NodeId {
        let start = self.child_lists.len() as u32;
        self.child_lists.extend_from_slice(children);
        let end = self.child_lists.len() as u32;
        self.push_node(SceneNode::Group(GroupNode {
            bounds,
            children: start..end,
            volatility,
            resource_scope,
        }))
    }

    /// 构造匿名局部变换节点（自动在 `finish` 时烘焙至 `transforms`）。
    pub fn transform(&mut self, local: Transform2D, child: NodeId) -> NodeId {
        if local.is_identity() {
            return child;
        }
        self.transform_keyed(None, local, PixelSnapPolicy::Subpixel, child)
    }

    /// 构造带跨帧稳定 [`TransformKey`] 的变换节点（即使当前为恒等变换也保留稳定槽位以便后续帧热更新）。
    pub fn transform_keyed(
        &mut self,
        key: Option<TransformKey>,
        local: Transform2D,
        snap: PixelSnapPolicy,
        child: NodeId,
    ) -> NodeId {
        let transform_id = self.alloc_transform_slot(key);
        self.transforms[transform_id.0 as usize] = local;
        let kind = local.classify();
        self.push_node(SceneNode::Transform(TransformNode {
            transform_id,
            key,
            local,
            kind,
            snap,
            child,
        }))
    }

    pub fn clip_rect(&mut self, rect: Rect, child: NodeId) -> NodeId {
        1u8.hash(&mut self.static_hasher);
        hash_rect_bits(&mut self.static_hasher, rect);
        self.push_node(SceneNode::Clip(ClipNode {
            shape: ClipShape::Rect(rect),
            child,
        }))
    }

    pub fn clip_rounded(&mut self, rect: Rect, radii: [f32; 4], child: NodeId) -> NodeId {
        if radii.iter().all(|&r| r <= 0.0) {
            return self.clip_rect(rect, child);
        }
        2u8.hash(&mut self.static_hasher);
        hash_rect_bits(&mut self.static_hasher, rect);
        for r in radii {
            r.to_bits().hash(&mut self.static_hasher);
        }
        self.push_node(SceneNode::Clip(ClipNode {
            shape: ClipShape::RoundedRect { rect, radii },
            child,
        }))
    }

    pub fn effect(
        &mut self,
        alpha: f32,
        hint_disjoint: bool,
        filters: SmallVec<[FilterOp; 2]>,
        blend: BlendMode,
        bounds: Rect,
        child: NodeId,
    ) -> NodeId {
        let alpha = alpha.clamp(0.0, 1.0);
        if alpha >= 0.999 && filters.is_empty() && blend == BlendMode::Normal {
            return child;
        }
        3u8.hash(&mut self.static_hasher);
        alpha.to_bits().hash(&mut self.static_hasher);
        filters.len().hash(&mut self.static_hasher);
        self.push_node(SceneNode::Effect(EffectNode {
            alpha,
            hint_disjoint,
            filters,
            blend,
            bounds,
            child,
        }))
    }

    /// 便捷方法：仅不透明度的 `EffectNode`。
    pub fn opacity(
        &mut self,
        alpha: f32,
        hint_disjoint: bool,
        bounds: Rect,
        child: NodeId,
    ) -> NodeId {
        self.effect(
            alpha,
            hint_disjoint,
            SmallVec::new(),
            BlendMode::Normal,
            bounds,
            child,
        )
    }

    pub fn cache(
        &mut self,
        key: CacheKey,
        content_hash: u64,
        bounds: Rect,
        payload: Arc<SubScene>,
    ) -> NodeId {
        4u8.hash(&mut self.static_hasher);
        key.hash(&mut self.static_hasher);
        content_hash.hash(&mut self.static_hasher);
        self.push_node(SceneNode::Cache(CacheNode {
            key,
            content_hash,
            bounds,
            payload,
        }))
    }

    pub fn quad(&mut self, q: QuadNode) -> NodeId {
        5u8.hash(&mut self.static_hasher);
        hash_rect_bits(&mut self.static_hasher, q.visual_bounds());
        self.push_node(SceneNode::Quad(q))
    }

    pub fn decoration(&mut self, d: DecorationNode) -> NodeId {
        6u8.hash(&mut self.static_hasher);
        hash_rect_bits(&mut self.static_hasher, d.visual_bounds());
        self.push_node(SceneNode::Decoration(d))
    }

    pub fn glyph_run(
        &mut self,
        bounds: Rect,
        glyphs: Arc<[SceneTextGlyph]>,
        allow_subpixel: bool,
    ) -> NodeId {
        7u8.hash(&mut self.static_hasher);
        glyphs.len().hash(&mut self.static_hasher);
        self.push_node(SceneNode::GlyphRun(GlyphRunNode {
            bounds,
            glyphs,
            allow_subpixel,
        }))
    }

    pub fn texture(&mut self, tex: TextureNode) -> NodeId {
        match tex.source {
            TextureSource::Video(id) => {
                if !self.active_dynamic.videos.contains(&id) {
                    self.active_dynamic.videos.push(id);
                }
            }
            TextureSource::WebViewTexture(id) => {
                if !self.active_dynamic.texture_webviews.contains(&id) {
                    self.active_dynamic.texture_webviews.push(id);
                }
            }
            TextureSource::ShaderSurface(id) => {
                if !self.active_dynamic.shader_surfaces.contains(&id) {
                    self.active_dynamic.shader_surfaces.push(id);
                }
            }
            TextureSource::Mask1Bit {
                bitmap_index,
                fg,
                bg,
                side,
                kind,
            } => {
                // 必须混入位图索引、前景色/背景色、左右边与叠加类别：
                // 如 Magit 展开/折叠在同一位置切换 `>` <-> `v` 位图时必须令静态签名变化。
                bitmap_index.hash(&mut self.static_hasher);
                fg.r.to_bits().hash(&mut self.static_hasher);
                fg.g.to_bits().hash(&mut self.static_hasher);
                fg.b.to_bits().hash(&mut self.static_hasher);
                fg.a.to_bits().hash(&mut self.static_hasher);
                bg.r.to_bits().hash(&mut self.static_hasher);
                bg.g.to_bits().hash(&mut self.static_hasher);
                bg.b.to_bits().hash(&mut self.static_hasher);
                bg.a.to_bits().hash(&mut self.static_hasher);
                (side as u8).hash(&mut self.static_hasher);
                (kind as u8).hash(&mut self.static_hasher);
            }
            TextureSource::Image { .. } | TextureSource::ExternalShared(_) => {}
        }
        8u8.hash(&mut self.static_hasher);
        hash_rect_bits(&mut self.static_hasher, tex.dst_rect);
        self.push_node(SceneNode::Texture(tex))
    }

    /// 登记一张视口内活跃动图（WebP / GIF / APNG / 动效 SVG）。
    pub fn register_animated_image(&mut self, image_id: ImageId) {
        if !self.active_dynamic.animated_images.contains(&image_id) {
            self.active_dynamic.animated_images.push(image_id);
        }
    }

    /// 登记帧级 Shader 动画调度策略。
    pub fn register_shader_schedule(&mut self, surface_id: SurfaceId, settle_ms: u32) {
        if !self
            .shader_schedules
            .iter()
            .any(|s| s.surface_id == surface_id)
        {
            self.shader_schedules.push(ShaderSchedule {
                surface_id,
                settle_ms,
            });
        }
    }

    pub fn canvas(&mut self, c: CanvasNode) -> NodeId {
        9u8.hash(&mut self.static_hasher);
        c.canvas_id.hash(&mut self.static_hasher);
        c.content_hash.hash(&mut self.static_hasher);
        self.push_node(SceneNode::Canvas(c))
    }

    pub fn backdrop(&mut self, shape: ClipShape, filter: BackdropFilter) -> NodeId {
        10u8.hash(&mut self.static_hasher);
        hash_rect_bits(&mut self.static_hasher, shape.bounding_rect());
        self.push_node(SceneNode::Backdrop(BackdropNode { shape, filter }))
    }

    pub fn native_view(&mut self, nv: NativeViewNode) -> NodeId {
        self.push_node(SceneNode::NativeView(nv))
    }

    /// O(1) 挂载单个行级持久化 [`RowSceneNode`]：直接 `Arc::clone(&row.sub_scene)`，零节点重压入、零字形深拷贝。
    pub fn emit_row_node(&mut self, row: &RowSceneNode, y_bias: f32) -> NodeId {
        let local_bounds = row.sub_scene.bounds;
        let cached = self.cache(
            CacheKey::from_row_scene_id(row.id),
            row.content_hash,
            local_bounds,
            Arc::clone(&row.sub_scene),
        );
        let positioned = self.transform_keyed(
            Some(TransformKey::RowOrigin(row.id)),
            Transform2D::translate(row.bounds.x, row.bounds.y + y_bias),
            PixelSnapPolicy::RoundToPhysicalPixel,
            cached,
        );
        if let Some(clip) = row.clip_rect {
            self.clip_rect(clip, positioned)
        } else {
            positioned
        }
    }

    /// 由 Builder 直接将光标降级为正交原语配方（`Quad` + 可选反色覆盖 `GlyphRun`）并挂入稳定 `TransformKey::ActiveCursor`，
    /// 同时把光标几何写入帧级 `cursor_info`，彻底消除 `CursorNode` 跨树引用。
    fn emit_cursor_recipe(
        &mut self,
        scene: &FrameScene,
        c: &WindowCursor,
        cursor_visible: bool,
    ) -> Option<NodeId> {
        let key = if c.active {
            Some(TransformKey::ActiveCursor(c.window_id))
        } else {
            None
        };
        let transform_id = self.alloc_transform_slot(key);
        self.transforms[transform_id.0 as usize] = Transform2D::translate(c.x, c.y);

        self.cursor_info.push(CursorInfo {
            window_id: c.window_id,
            bounds: Rect::new(c.x, c.y, c.width, c.height),
            style: c.style,
            color: c.color,
            cursor_fg: c.cursor_fg,
            active: c.active,
            transform_id,
        });

        if !cursor_visible {
            return None;
        }

        let cw = c.width.max(1.0);
        let ch = c.height.max(1.0);
        let mut parts: SmallVec<[NodeId; 2]> = SmallVec::new();
        match c.style {
            CursorStyle::FilledBox => {
                parts.push(self.quad(QuadNode::solid(
                    Rect::new(0.0, 0.0, cw, ch),
                    None,
                    c.color,
                )));
                // 在 Builder 侧直接从所属窗口行查找被光标覆盖的字形，生成局部反色 GlyphRun
                if let Some(mut covered) = find_covered_glyph_in_scene(scene, c) {
                    covered.x -= c.x;
                    covered.y -= c.y;
                    covered.baseline -= c.y;
                    covered.fg = c.cursor_fg;
                    covered.bg = c.color;
                    covered.clip_rect = Some(Rect::new(0.0, 0.0, cw, ch));
                    parts.push(self.glyph_run(
                        Rect::new(0.0, 0.0, cw, ch),
                        Arc::from([covered]),
                        false,
                    ));
                }
            }
            CursorStyle::Bar(bw) => {
                let w = CursorStyle::bar_paint_width(bw, cw);
                parts.push(self.quad(QuadNode::solid(Rect::new(0.0, 0.0, w, ch), None, c.color)));
            }
            CursorStyle::Hbar(hh) => {
                let w = CursorStyle::hbar_paint_width(cw);
                parts.push(self.quad(QuadNode::solid(
                    Rect::new(0.0, (ch - hh).max(0.0), w, hh.max(1.0)),
                    None,
                    c.color,
                )));
            }
            CursorStyle::Hollow => {
                parts.push(self.quad(QuadNode::rounded_box(
                    Rect::new(0.0, 0.0, cw, ch),
                    None,
                    Color::TRANSPARENT,
                    BorderSpec::uniform(1.0, c.color),
                    [0.0; 4],
                )));
            }
        }

        let grp = self.group(Rect::new(0.0, 0.0, cw, ch), &parts, Volatility::Dynamic);
        Some(self.push_node(SceneNode::Transform(TransformNode {
            transform_id,
            key,
            local: Transform2D::translate(c.x, c.y),
            kind: TransformKind::Translate,
            snap: PixelSnapPolicy::Subpixel,
            child: grp,
        })))
    }

    /// 将现有 [`FrameScene`] 转换为 IR v3 可组合 Arena 子树。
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
            top_children.push(self.quad(QuadNode::vertical_gradient(
                frame_rect,
                None,
                top_col,
                bot_col,
                [0.0; 4],
            )));
        }
        for &q in &scene.background_quads {
            top_children.push(self.quad(QuadNode::from_legacy_shifted(&q, 0.0, 0.0)));
        }
        for row in &scene.frame_chrome {
            top_children.push(self.emit_row_node(row, 0.0));
            for fr in &row.primitives.fringes {
                top_children.push(self.texture(TextureNode::from_fringe_shifted(fr, 0.0, 0.0)));
            }
        }

        for win in &scene.windows {
            let mut win_parts = Vec::with_capacity(5);
            // 窗口级毛玻璃背景滤镜作为独立叶子放在窗口内容之前
            if let Some(eff) = win.layer_effect
                && eff.backdrop_blur_radius > 0.0
            {
                win_parts.push(self.backdrop(
                    ClipShape::Rect(win.outer_bounds),
                    BackdropFilter::Blur {
                        radius_px: eff.backdrop_blur_radius,
                    },
                ));
            }
            if !win.body_rows.is_empty() {
                let body_ids: Vec<NodeId> = win
                    .body_rows
                    .iter()
                    .map(|r| self.emit_row_node(r, 0.0))
                    .collect();
                let body = self.group(win.body_clip, &body_ids, Volatility::Static);
                // 恒定分配窗口滚动稳定 TransformId，使滚动仅更新 32B 槽位而不改变静态结构
                let scrolled = self.transform_keyed(
                    Some(TransformKey::WindowBodyScroll(win.window_id)),
                    Transform2D::translate(win.scroll_offset_px.x, win.scroll_offset_px.y),
                    PixelSnapPolicy::Subpixel,
                    body,
                );
                win_parts.push(self.clip_rect(win.body_clip, scrolled));

                // Fringe 位图位于正文区左右两侧（`body_clip` 横向外部），
                // 需沿用同一窗口滚动变换但横向放宽至 `outer_bounds`，纵向仍与正文等高裁切。
                let mut fringe_ids: Vec<NodeId> = Vec::new();
                for r in &win.body_rows {
                    for fr in &r.primitives.fringes {
                        fringe_ids.push(self.texture(TextureNode::from_fringe_shifted(fr, 0.0, 0.0)));
                    }
                }
                if !fringe_ids.is_empty() {
                    let fringe_clip = Rect::new(
                        win.outer_bounds.x,
                        win.body_clip.y,
                        win.outer_bounds.width,
                        win.body_clip.height,
                    );
                    let fringe_grp = self.group(fringe_clip, &fringe_ids, Volatility::Static);
                    let scrolled_fringes = self.transform_keyed(
                        Some(TransformKey::WindowBodyScroll(win.window_id)),
                        Transform2D::translate(win.scroll_offset_px.x, win.scroll_offset_px.y),
                        PixelSnapPolicy::Subpixel,
                        fringe_grp,
                    );
                    win_parts.push(self.clip_rect(fringe_clip, scrolled_fringes));
                }
            }
            if !win.chrome_rows.is_empty() {
                let mut chrome_ids: Vec<NodeId> = Vec::with_capacity(win.chrome_rows.len());
                for r in &win.chrome_rows {
                    chrome_ids.push(self.emit_row_node(r, 0.0));
                    for fr in &r.primitives.fringes {
                        chrome_ids.push(self.texture(TextureNode::from_fringe_shifted(fr, 0.0, 0.0)));
                    }
                }
                let chrome = self.group(win.outer_bounds, &chrome_ids, Volatility::Static);
                win_parts.push(self.clip_rect(win.outer_bounds, chrome));
            }
            for nv in &win.native_views {
                let cr = nv.presentation.content_rect();
                let r = Rect::new(cr.x(), cr.y(), cr.width(), cr.height());
                win_parts.push(self.native_view(NativeViewNode {
                    xwidget_id: nv.xwidget_id,
                    view_id: nv.view_id,
                    bounds: r,
                    degrade_policy: NativeViewDegradePolicy::Hide,
                }));
            }

            let mut win_node = self.group(win.outer_bounds, &win_parts, Volatility::Static);
            if let Some(eff) = win.layer_effect
                && eff.opacity < 0.999
            {
                win_node = self.opacity(eff.opacity, false, win.outer_bounds, win_node);
            }
            top_children.push(win_node);
        }

        // 帧级分割线、滚动条与动态光标归入 Dynamic 组
        let mut dyn_children = Vec::with_capacity(
            scene.frame_borders.len() + scene.scroll_bars.len() * 2 + scene.cursors.len(),
        );
        for &b in &scene.frame_borders {
            dyn_children.push(self.quad(QuadNode::from_legacy_shifted(&b, 0.0, 0.0)));
        }
        for sb in &scene.scroll_bars {
            self.push_scroll_bar_quads(sb, &mut dyn_children);
        }
        for c in &scene.cursors {
            if let Some(node) = self.emit_cursor_recipe(scene, c, cursor_visible) {
                dyn_children.push(node);
            }
        }
        if !dyn_children.is_empty() {
            top_children.push(self.group(frame_rect, &dyn_children, Volatility::Dynamic));
        }

        let mut root = self.group(frame_rect, &top_children, Volatility::Static);
        if idle_dim_alpha > 0.001 {
            let dim = self.quad(QuadNode::solid(
                frame_rect,
                None,
                Color::new(0.0, 0.0, 0.0, idle_dim_alpha.clamp(0.0, 1.0)),
            ));
            root = self.group(frame_rect, &[root, dim], Volatility::Static);
        }
        root
    }

    fn push_scroll_bar_quads(&mut self, sb: &ScrollBarPrimitive, dst: &mut Vec<NodeId>) {
        dst.push(self.quad(QuadNode::solid(sb.bounds, sb.clip_rect, sb.track_color)));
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
        dst.push(self.quad(QuadNode::solid(thumb_rect, sb.clip_rect, sb.thumb_color)));
    }

    /// 用正交容器拼装 Child Frame（`corfu` / `pyim` / `posframe`）：
    /// `Clip(clip_in_root) -> Transform(ChildFrame) -> Effect(opacity) -> Group [ BoxShadow, Backdrop?, Clip(Rounded), Panel+Body ]`
    pub fn emit_child_frame(&mut self, spec: ChildFrameCompositeSpec<'_>) -> NodeId {
        let local_rect = Rect::new(0.0, 0.0, spec.scene.size_px.width, spec.scene.size_px.height);
        let radii = [spec.corner_radius; 4];

        let mut parts = Vec::with_capacity(4);
        if spec.shadow_blur_px > 0.0 && spec.shadow_color.a > 0.0 {
            parts.push(self.quad(QuadNode::drop_shadow(
                local_rect,
                None,
                spec.shadow_color,
                spec.shadow_offset,
                spec.shadow_blur_px,
                0.0,
                radii,
            )));
        }

        // 毛玻璃背景滤镜作为独立叶子放在面板背景之前（真正模糊下方已绘制的目标像素）
        if spec.backdrop_blur_px > 0.0 {
            let shape = if spec.corner_radius > 0.0 {
                ClipShape::RoundedRect {
                    rect: local_rect,
                    radii,
                }
            } else {
                ClipShape::Rect(local_rect)
            };
            parts.push(self.backdrop(
                shape,
                BackdropFilter::Blur {
                    radius_px: spec.backdrop_blur_px,
                },
            ));
        }

        // 登记 Child Frame 独立的字体/Face/Fringe 资源表，并将子帧发布代数混入静态签名，
        // 避免子帧字体变更被误判为纯变换复用帧，同时保证子帧未变时根帧 120Hz 快路径不受影响。
        let child_resource_scope = self.register_resources(Arc::clone(&spec.scene.resources));
        11u8.hash(&mut self.static_hasher);
        spec.child_id.hash(&mut self.static_hasher);
        spec.scene.presentation_id.get().hash(&mut self.static_hasher);
        child_resource_scope.hash(&mut self.static_hasher);

        let mut inner_parts = Vec::with_capacity(2);
        inner_parts.push(self.quad(QuadNode::rounded_box(
            local_rect,
            None,
            Color::new(
                spec.scene.background.r,
                spec.scene.background.g,
                spec.scene.background.b,
                spec.scene.background_alpha,
            ),
            BorderSpec::uniform(spec.border_width, spec.border_color),
            radii,
        )));
        inner_parts.push(self.emit_frame_scene_subtree(
            spec.scene,
            None,
            0.0,
            spec.cursor_visible,
        ));

        let clipped_content = self.group_with_resource_scope(
            local_rect,
            &inner_parts,
            Volatility::Static,
            child_resource_scope,
        );
        let clipped_content = self.clip_rounded(local_rect, radii, clipped_content);
        parts.push(clipped_content);

        let mut child_group = self.group(local_rect, &parts, Volatility::Static);
        child_group = self.opacity(spec.opacity, false, local_rect, child_group);
        let xform = Transform2D::translate_scale_around(
            spec.abs_origin.x,
            spec.abs_origin.y,
            spec.scale,
            spec.scale,
            local_rect.width * 0.5,
            local_rect.height * 0.5,
        );
        child_group = self.transform_keyed(
            Some(TransformKey::ChildFrame(spec.child_id)),
            xform,
            PixelSnapPolicy::Subpixel,
            child_group,
        );
        self.clip_rect(spec.clip_in_root, child_group)
    }

    /// 用正交容器拼装通用弹出面板（PopupMenu / Tooltip），后端零专用代码。
    pub fn emit_popup_panel(&mut self, spec: PopupPanelSpec<'_>) -> NodeId {
        let radii = [spec.corner_radius; 4];
        let mut parts = Vec::with_capacity(4);
        if spec.shadow_blur_px > 0.0 && spec.shadow_color.a > 0.0 {
            parts.push(self.quad(QuadNode::drop_shadow(
                spec.bounds,
                None,
                spec.shadow_color,
                Point::new(0.0, 4.0),
                spec.shadow_blur_px,
                0.0,
                radii,
            )));
        }
        let mut inner = Vec::with_capacity(2 + spec.separators.len() + spec.item_glyphs.len());
        inner.push(self.quad(QuadNode::rounded_box(
            spec.bounds,
            None,
            spec.fill_color,
            BorderSpec::uniform(spec.border_width, spec.border_color),
            radii,
        )));
        if let Some((hr, hc)) = spec.highlight_rect {
            inner.push(self.quad(QuadNode::solid(hr, Some(spec.bounds), hc)));
        }
        for &sep in spec.separators {
            inner.push(self.quad(QuadNode::solid(sep, Some(spec.bounds), spec.separator_color)));
        }
        for run in spec.item_glyphs {
            if !run.is_empty() {
                inner.push(self.glyph_run(spec.bounds, Arc::clone(run), true));
            }
        }
        let inner_group = self.group(spec.bounds, &inner, Volatility::Dynamic);
        let clipped = self.clip_rounded(spec.bounds, radii, inner_group);
        parts.push(clipped);
        self.group(spec.bounds, &parts, Volatility::Dynamic)
    }

    /// 封口构建不可变 [`SceneGraph`] 并烘焙世界变换表。
    pub fn finish(self, base: &FrameScene, root: NodeId, static_gen: u64) -> SceneGraph {
        self.finish_with_scale(base, root, static_gen, 1.0)
    }

    /// 封口构建不可变 [`SceneGraph`] 并按 `scale_factor` 烘焙世界变换表。
    pub fn finish_with_scale(
        self,
        base: &FrameScene,
        root: NodeId,
        static_gen: u64,
        scale_factor: f32,
    ) -> SceneGraph {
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
        let static_signature = self.static_hasher.finish();
        let root_resources = Arc::clone(&base.resources);
        let mut resource_tables = Vec::with_capacity(1 + self.extra_resources.len());
        resource_tables.push(Arc::clone(&root_resources));
        resource_tables.extend(self.extra_resources);
        let mut graph = SceneGraph {
            presentation_id: base.presentation_id,
            frame_id: base.frame_id,
            size_px: base.size_px,
            background: base.background,
            background_alpha: base.background_alpha,
            font_catalog_generation: base.font_catalog_generation,
            desktop_font_render_options: base.desktop_font_render_options,
            static_gen,
            static_signature,
            root,
            nodes: self.nodes,
            child_lists: self.child_lists,
            transforms: self.transforms,
            resources: root_resources,
            resource_tables,
            cursor_info: self.cursor_info,
            shader_schedules: self.shader_schedules,
            active_dynamic_surfaces: active_dynamic,
            build_stats: base.build_stats,
            input_checkpoint: base.input_checkpoint.clone(),
        };
        graph.bake_world_transforms(scale_factor);
        graph
    }
}

/// 在 Builder 侧从窗口行中精确查找被 `FilledBox` 光标覆盖的字形（无需渲染器跨树反查 `slot_id`）。
fn find_covered_glyph_in_scene(scene: &FrameScene, c: &WindowCursor) -> Option<SceneTextGlyph> {
    let win = scene
        .windows
        .iter()
        .find(|w| w.window_id == c.window_id)?;
    for row in win.body_rows.iter().chain(win.chrome_rows.iter()) {
        if let Some(g) = row
            .primitives
            .text_glyphs
            .iter()
            .find(|g| g.slot_id == c.slot_id)
        {
            return Some(g.clone());
        }
    }
    // 直出 Scene IR 路径的 `text_glyphs` 跳过空格且按字形顺序编号 `slot_id.col`，
    // 而光标的 `slot_id.col` 按像素列估算；此时直接按帧全局坐标 `(c.x, c.y)` 回退匹配被覆盖字形
    // （`RowSceneNode::from_local_subscene` 已将 `row.primitives.text_glyphs` 平移至帧全局坐标）。
    for row in win.body_rows.iter().chain(win.chrome_rows.iter()) {
        if c.y + 0.5 < row.bounds.y || c.y >= row.bounds.bottom() - 0.5 {
            continue;
        }
        if let Some(g) = row.primitives.text_glyphs.iter().find(|g| {
            (g.x - c.x).abs() < 1.5 || (c.x >= g.x - 0.5 && c.x < g.x + g.width - 0.5)
        }) {
            return Some(g.clone());
        }
    }
    None
}

#[inline]
fn hash_rect_bits(h: &mut FxHasher, r: Rect) {
    r.x.to_bits().hash(h);
    r.y.to_bits().hash(h);
    r.width.to_bits().hash(h);
    r.height.to_bits().hash(h);
}

impl FrameScene {
    /// 将当前 [`FrameScene`] 转换为 IR v3 扁平 Arena [`SceneGraph`]。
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

    /// 使用持久化 [`TransformSlotAllocator`] 转换为跨帧稳定 `TransformId` 的 [`SceneGraph`]。
    pub fn to_scene_graph_with_allocator(
        &self,
        allocator: &mut TransformSlotAllocator,
        bg_gradient: Option<(Color, Color)>,
        idle_dim_alpha: f32,
        cursor_visible: bool,
        static_gen: u64,
        scale_factor: f32,
    ) -> SceneGraph {
        let mut b = SceneGraphBuilder::with_allocator(allocator);
        let root = b.emit_frame_scene_subtree(self, bg_gradient, idle_dim_alpha, cursor_visible);
        b.finish_with_scale(self, root, static_gen, scale_factor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::FrameFaceMap;
    use crate::font::{CharFontTable, ResolvedFontTable, ShapedClusterTable};
    use crate::frame_glyphs::{DisplaySlotId, GlyphRowRole};
    use crate::glyph_matrix::FringeBitmapTable;
    use crate::scene_ir::WindowSceneNode;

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
    fn transform2d_compose_classify_and_stable_allocator() {
        let parent = Transform2D::translate(100.0, 50.0);
        assert_eq!(parent.classify(), TransformKind::Translate);
        let child = Transform2D::translate_scale_around(10.0, 20.0, 2.0, 2.0, 0.0, 0.0);
        assert_eq!(child.classify(), TransformKind::ScaleTranslate);
        let combined = parent.compose(child);
        assert_eq!(combined.classify(), TransformKind::ScaleTranslate);
        assert_eq!(Transform2D::rotate(0.5).classify(), TransformKind::Affine);

        let mut alloc = TransformSlotAllocator::new();
        let k_win = TransformKey::WindowBodyScroll(DisplayWindowId::new(7));
        let k_cur = TransformKey::ActiveCursor(DisplayWindowId::new(7));
        let id_win_1 = alloc.id_for(k_win);
        let id_cur_1 = alloc.id_for(k_cur);
        // 即使跨帧顺序变化，相同逻辑键仍映射到完全一致的 TransformId
        let id_cur_2 = alloc.id_for(k_cur);
        let id_win_2 = alloc.id_for(k_win);
        assert_eq!(id_win_1, id_win_2);
        assert_eq!(id_cur_1, id_cur_2);
        assert_ne!(id_win_1, id_cur_1);
        assert_ne!(id_win_1, TransformId(0));
    }

    #[test]
    fn cache_node_shares_arc_subscene_zero_copy_across_frames() {
        let row_bounds = Rect::new(0.0, 32.0, 400.0, 16.0);
        let mut prims = RowPrimitives::default();
        prims.bg_quads.push(QuadPrimitive::solid(row_bounds, None, Color::rgb(0.2, 0.2, 0.3)));
        let row = Arc::new(RowSceneNode::new(
            RowSceneId {
                window_id: DisplayWindowId::new(1),
                role: GlyphRowRole::Text,
                row_slot: 2,
            },
            0xABCD_1234,
            row_bounds,
            None,
            prims,
        ));
        let base = empty_frame_scene(800.0, 600.0);
        let mut alloc = TransformSlotAllocator::new();

        let mut b1 = SceneGraphBuilder::with_allocator(&mut alloc);
        let r1 = b1.emit_row_node(&row, 0.0);
        let g1 = b1.finish(&base, r1, 1);

        let mut b2 = SceneGraphBuilder::with_allocator(&mut alloc);
        let r2 = b2.emit_row_node(&row, 12.0);
        let g2 = b2.finish(&base, r2, 1);

        // 两帧的 CacheNode 共享完全同一份 Arc<SubScene>（零节点重压入与字形深拷贝）
        let sub1 = g1.nodes.iter().find_map(|n| match n {
            SceneNode::Cache(c) => Some(Arc::clone(&c.payload)),
            _ => None,
        }).unwrap();
        let sub2 = g2.nodes.iter().find_map(|n| match n {
            SceneNode::Cache(c) => Some(Arc::clone(&c.payload)),
            _ => None,
        }).unwrap();
        assert!(Arc::ptr_eq(&sub1, &sub2));
        // 且仅靠稳定 TransformId 的平移变化表达 y_bias
        assert_eq!(g1.static_signature, g2.static_signature);
        let tid = alloc.lookup(TransformKey::RowOrigin(row.id)).unwrap();
        assert!((g1.transform(tid).offset[1] - 32.0).abs() < 1e-4);
        assert!((g2.transform(tid).offset[1] - 44.0).abs() < 1e-4);
    }

    #[test]
    fn effect_node_fast_path_and_merged_alpha_blur_single_offscreen() {
        let base = empty_frame_scene(800.0, 600.0);
        let mut b = SceneGraphBuilder::new();
        let bounds = Rect::new(10.0, 20.0, 200.0, 100.0);
        let q1 = b.quad(QuadNode::solid(bounds, None, Color::WHITE));
        let q2 = b.quad(QuadNode::solid(bounds, None, Color::rgb(1.0, 0.0, 0.0)));

        let op_single = b.opacity(0.5, false, bounds, q1);
        let grp_overlap = b.group(bounds, &[q1, q2], Volatility::Static);
        let op_overlap = b.opacity(0.5, false, bounds, grp_overlap);
        let op_zero = b.opacity(0.0, false, bounds, grp_overlap);
        // 合并 alpha + GaussianBlur 只需一个 EffectNode（1 次离屏，非 2 次）
        let mut filters = SmallVec::new();
        filters.push(FilterOp::GaussianBlur { radius_px: 6.0 });
        let merged = b.effect(0.7, false, filters, BlendMode::Normal, bounds, grp_overlap);

        let root = b.group(
            Rect::new(0.0, 0.0, 800.0, 600.0),
            &[op_single, op_overlap, op_zero, merged],
            Volatility::Static,
        );
        let g = b.finish(&base, root, 1);

        assert_eq!(g.offscreen_requirement(op_single), OffscreenRequirement::None);
        assert_eq!(
            g.offscreen_requirement(op_overlap),
            OffscreenRequirement::LocalBbox(bounds)
        );
        assert_eq!(g.offscreen_requirement(op_zero), OffscreenRequirement::Cull);
        assert_eq!(
            g.offscreen_requirement(merged),
            OffscreenRequirement::LocalBbox(bounds)
        );
    }

    #[test]
    fn cursor_recipe_replaces_cursor_node_and_populates_cursor_info() {
        let mut scene = empty_frame_scene(400.0, 200.0);
        let slot = DisplaySlotId {
            window_id: DisplayWindowId::new(1),
            row: 0,
            col: 0,
        };
        let mut prims = RowPrimitives::default();
        prims.text_glyphs.push(SceneTextGlyph {
            slot_id: slot,
            ch: 'A',
            composed: None,
            x: 16.0,
            y: 20.0,
            baseline: 32.0,
            width: 8.0,
            height: 16.0,
            face_id: crate::types::FaceId::new(0),
            fg: Color::WHITE,
            bg: Color::BLACK,
            font_size: 14.0,
            overstrike: false,
            clip_rect: None,
        });
        let row = Arc::new(RowSceneNode::new(
            RowSceneId {
                window_id: DisplayWindowId::new(1),
                role: GlyphRowRole::Text,
                row_slot: 0,
            },
            99,
            Rect::new(0.0, 20.0, 400.0, 16.0),
            None,
            prims,
        ));
        scene.windows.push(WindowSceneNode {
            window_id: DisplayWindowId::new(1),
            outer_bounds: Rect::new(0.0, 0.0, 400.0, 200.0),
            body_clip: Rect::new(0.0, 0.0, 400.0, 200.0),
            scroll_offset_px: Point::new(0.0, 0.0),
            is_selected: true,
            body_rows: vec![row],
            chrome_rows: Vec::new(),
            native_views: Vec::new(),
            layer_effect: None,
        });
        scene.cursors.push(WindowCursor {
            window_id: DisplayWindowId::new(1),
            slot_id: slot,
            x: 16.0,
            y: 20.0,
            width: 8.0,
            height: 16.0,
            style: CursorStyle::FilledBox,
            color: Color::rgb(0.9, 0.7, 0.2),
            cursor_fg: Color::BLACK,
            ascent: 12.0,
            active: true,
            clip_window_id: None,
        });

        let mut alloc = TransformSlotAllocator::new();
        let g = scene.to_scene_graph_with_allocator(&mut alloc, None, 0.0, true, 1, 1.0);
        assert_eq!(g.cursor_info.len(), 1);
        assert!(g.cursor_info[0].active);
        assert_eq!(
            g.cursor_info[0].transform_id,
            alloc.lookup(TransformKey::ActiveCursor(DisplayWindowId::new(1))).unwrap()
        );
        // 顶层直接包含为光标生成的反色 GlyphRun（fg == cursor_fg）
        let found_inverted = g.nodes.iter().any(|n| match n {
            SceneNode::GlyphRun(gr) => {
                gr.glyphs.len() == 1
                    && gr.glyphs[0].ch == 'A'
                    && gr.glyphs[0].fg == Color::BLACK
                    && !gr.allow_subpixel
            }
            _ => false,
        });
        assert!(found_inverted);
    }

    #[test]
    fn native_view_resolution_tracks_transform_clip_effect_and_child_frame_occlusion() {
        let base = empty_frame_scene(800.0, 600.0);
        let child_scene = empty_frame_scene(200.0, 120.0);
        let mut b = SceneGraphBuilder::new();

        let nv = b.native_view(NativeViewNode {
            xwidget_id: XwidgetId::new(1),
            view_id: WebViewId::new(7),
            bounds: Rect::new(520.0, 120.0, 220.0, 160.0),
            degrade_policy: NativeViewDegradePolicy::Hide,
        });
        let nv_xform = b.transform(Transform2D::translate(0.0, -10.0), nv);
        let nv_clip = b.clip_rect(Rect::new(500.0, 100.0, 260.0, 200.0), nv_xform);

        let cf = b.emit_child_frame(ChildFrameCompositeSpec {
            child_id: 1,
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
            backdrop_blur_px: 6.0,
            cursor_visible: false,
        });

        let root = b.group(
            Rect::new(0.0, 0.0, 800.0, 600.0),
            &[nv_clip, cf],
            Volatility::Static,
        );
        let g = b.finish(&base, root, 2);
        // ChildFrame 带 backdrop_blur_px > 0 时必须发射独立的 Backdrop 叶子节点
        assert!(g.nodes.iter().any(|n| matches!(n, SceneNode::Backdrop(_))));
        let resolved = g.resolve_native_views();
        assert_eq!(resolved.len(), 1);
        assert!(resolved[0].visible);
        assert_eq!(resolved[0].target_bounds, Rect::new(520.0, 110.0, 220.0, 160.0));
        assert!(!resolved[0].occluded_rects.is_empty());
        assert_eq!(resolved[0].occluded_rects[0], Rect::new(560.0, 150.0, 180.0, 120.0));
    }

    #[test]
    fn canvas_decoration_and_texture_nodes_register_dynamic_surfaces() {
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
        let tex_node = b.texture(TextureNode {
            source: TextureSource::ShaderSurface(SurfaceId::new(9)),
            dst_rect: Rect::new(10.0, 70.0, 200.0, 80.0),
            uv_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            clip_rect: None,
            sampling: TextureFilter::Linear,
            repeat: TextureRepeat::Clamp,
            color_space: TextureColorSpace::Srgb,
            premultiplied: true,
            flip_y: false,
            opacity: 1.0,
            fallback_bg: Color::BLACK,
        });
        let deco_node = b.decoration(DecorationNode {
            x0: 10.0,
            x1: 110.0,
            y: 60.0,
            thickness: 1.5,
            color: Color::rgb(1.0, 0.3, 0.3),
            style: DecorationStyle::Wave {
                amplitude: 2.0,
                wavelength: 8.0,
            },
            clip_rect: None,
        });
        let root = b.group(
            Rect::new(0.0, 0.0, 400.0, 300.0),
            &[c_node, tex_node, deco_node],
            Volatility::Static,
        );
        let g = b.finish(&base, root, 3);
        assert_eq!(g.active_dynamic_surfaces.shader_surfaces, vec![SurfaceId::new(9)]);
        assert!(matches!(g.node(c_node), Some(SceneNode::Canvas(_))));
        assert!(matches!(g.node(tex_node), Some(SceneNode::Texture(_))));
        assert!(matches!(g.node(deco_node), Some(SceneNode::Decoration(_))));
    }

    #[test]
    fn child_frame_preserves_independent_resource_scope_and_invalidates_static_signature() {
        use crate::face::Face;
        use crate::font::{
            FaceCharFontMap, ResolvedCharGlyph, ResolvedFontId, ResolvedGlyphId,
        };
        use crate::types::FaceId;

        let mut root_scene = empty_frame_scene(800.0, 600.0);
        let mut root_faces = FrameFaceMap::default();
        let mut root_default = Face::new(FaceId::new(0));
        root_default.default_resolved_font_id = Some(ResolvedFontId(1));
        root_faces.insert(FaceId::new(0), root_default);
        root_scene.resources = Arc::new(FrameSceneResources {
            faces: root_faces,
            fonts: ResolvedFontTable::default(),
            char_fonts: CharFontTable::default(),
            shaped_clusters: ShapedClusterTable::default(),
            fringe_bitmaps: FringeBitmapTable::default(),
        });

        let mut child_scene = empty_frame_scene(240.0, 64.0);
        child_scene.presentation_id = PresentationId::new(10);
        let mut child_faces = FrameFaceMap::default();
        let mut child_default = Face::new(FaceId::new(0));
        child_default.default_resolved_font_id = Some(ResolvedFontId(2));
        child_faces.insert(FaceId::new(0), child_default);
        let mut child_by_char = FaceCharFontMap::default();
        child_by_char.insert(
            '错',
            ResolvedCharGlyph {
                resolved_font_id: ResolvedFontId(99),
                glyph_id: ResolvedGlyphId::new(42),
                advance_px: 16.0,
            },
        );
        let mut child_char_fonts = CharFontTable::default();
        child_char_fonts.insert(FaceId::new(0), child_by_char);
        child_scene.resources = Arc::new(FrameSceneResources {
            faces: child_faces,
            fonts: ResolvedFontTable::default(),
            char_fonts: child_char_fonts,
            shaped_clusters: ShapedClusterTable::default(),
            fringe_bitmaps: FringeBitmapTable::default(),
        });

        let build_graph = |child: &FrameScene, origin: Point| {
            let mut b = SceneGraphBuilder::new();
            let root_sub = b.emit_frame_scene_subtree(&root_scene, None, 0.0, true);
            let child_sub = b.emit_child_frame(ChildFrameCompositeSpec {
                child_id: 7,
                scene: child,
                abs_origin: origin,
                clip_in_root: Rect::new(0.0, 0.0, 800.0, 600.0),
                scale: 1.0,
                opacity: 1.0,
                corner_radius: 0.0,
                border_width: 1.0,
                border_color: Color::WHITE,
                shadow_color: Color::TRANSPARENT,
                shadow_blur_px: 0.0,
                shadow_offset: Point::ZERO,
                backdrop_blur_px: 0.0,
                cursor_visible: false,
            });
            let top = b.group(
                Rect::new(0.0, 0.0, 800.0, 600.0),
                &[root_sub, child_sub],
                Volatility::Static,
            );
            b.finish(&root_scene, top, 1)
        };

        let g1 = build_graph(&child_scene, Point::new(100.0, 200.0));
        assert_eq!(g1.resource_tables.len(), 2);
        assert_eq!(
            g1.resource_table(ResourceScopeId(0))
                .faces
                .get(&FaceId::new(0))
                .and_then(|f| f.default_resolved_font_id),
            Some(ResolvedFontId(1))
        );
        assert!(g1.resource_table(ResourceScopeId(0)).char_fonts.is_empty());
        assert_eq!(
            g1.resource_table(ResourceScopeId(1))
                .faces
                .get(&FaceId::new(0))
                .and_then(|f| f.default_resolved_font_id),
            Some(ResolvedFontId(2))
        );
        assert_eq!(
            g1.resource_table(ResourceScopeId(1))
                .char_fonts
                .get(&FaceId::new(0))
                .and_then(|m| m.get(&'错'))
                .map(|g| (g.resolved_font_id, g.glyph_id)),
            Some((ResolvedFontId(99), ResolvedGlyphId::new(42)))
        );
        // Child Frame 内部内容容器必须标记为独立的 ResourceScopeId(1)
        assert!(g1.nodes.iter().any(|n| matches!(
            n,
            SceneNode::Group(grp) if grp.resource_scope == Some(ResourceScopeId(1))
        )));

        // 仅平移子帧位置时静态签名不变（保持 120Hz 纯变换热更新快路径）
        let g2 = build_graph(&child_scene, Point::new(140.0, 240.0));
        assert_eq!(g1.static_signature, g2.static_signature);

        // 子帧更新发布代数后静态签名必须变化，禁止误复用旧字体实例缓冲
        let mut updated_child = child_scene.clone();
        updated_child.presentation_id = PresentationId::new(11);
        let g3 = build_graph(&updated_child, Point::new(100.0, 200.0));
        assert_ne!(g1.static_signature, g3.static_signature);
    }

    #[test]
    fn body_row_fringe_primitives_are_clipped_to_outer_width_not_body_clip() {
        use crate::frame_glyphs::{FringeBitmapKind, FringeSide};
        use crate::glyph_matrix::FringeBitmapTable;
        use crate::scene_ir::{FringePrimitive, WindowSceneNode};

        let outer = Rect::new(0.0, 0.0, 400.0, 200.0);
        let body_clip = Rect::new(8.0, 0.0, 384.0, 200.0);
        let fringe_rect = Rect::new(0.0, 0.0, 8.0, 16.0);
        let fringe_clip = Rect::new(0.0, 0.0, 400.0, 200.0);

        let make_scene = |bitmap_index: u16| -> FrameScene {
            let mut prims = RowPrimitives::default();
            prims.fringes.push(FringePrimitive {
                bounds: fringe_rect,
                clip_rect: Some(fringe_clip),
                bitmap_index,
                fg: Color::rgb(0.2, 0.2, 0.2),
                bg: Color::rgb(0.95, 0.95, 0.95),
                side: FringeSide::Left,
                kind: FringeBitmapKind::RowBitmap,
            });
            let row = Arc::new(RowSceneNode::new(
                RowSceneId {
                    window_id: DisplayWindowId::new(1),
                    role: GlyphRowRole::Text,
                    row_slot: 0,
                },
                0xABCD ^ (bitmap_index as u64),
                Rect::new(8.0, 0.0, 384.0, 16.0),
                Some(body_clip),
                prims,
            ));
            let mut scene = empty_frame_scene(400.0, 200.0);
            scene.resources = Arc::new(FrameSceneResources {
                faces: FrameFaceMap::default(),
                fonts: ResolvedFontTable::default(),
                char_fonts: CharFontTable::default(),
                shaped_clusters: ShapedClusterTable::default(),
                fringe_bitmaps: FringeBitmapTable::default(),
            });
            scene.windows.push(WindowSceneNode {
                window_id: DisplayWindowId::new(1),
                is_selected: true,
                outer_bounds: outer,
                body_clip,
                scroll_offset_px: Point::ZERO,
                body_rows: vec![row],
                chrome_rows: Vec::new(),
                native_views: Vec::new(),
                layer_effect: None,
            });
            scene
        };

        // 递归收集顶层场景树中所有 Mask1Bit 节点在经历所有祖先 Clip 后的可见交集区域
        fn collect_visible_mask_rects(
            g: &SceneGraph,
            nid: NodeId,
            xf: Transform2D,
            clip: Option<Rect>,
            out: &mut Vec<(u16, Rect)>,
        ) {
            let Some(node) = g.node(nid) else { return };
            match node {
                SceneNode::Group(grp) => {
                    for &ch in g.children_of(grp) {
                        collect_visible_mask_rects(g, ch, xf, clip, out);
                    }
                }
                SceneNode::Transform(t) => {
                    collect_visible_mask_rects(g, t.child, xf.compose(t.local), clip, out);
                }
                SceneNode::Clip(c) => {
                    let wclip = xf.apply_rect(c.shape.bounding_rect());
                    let next = match clip {
                        Some(cur) => intersect_rect(cur, wclip),
                        None => Some(wclip),
                    };
                    if next.is_some() {
                        collect_visible_mask_rects(g, c.child, xf, next, out);
                    }
                }
                SceneNode::Effect(e) => {
                    collect_visible_mask_rects(g, e.child, xf, clip, out);
                }
                SceneNode::Cache(c) => {
                    // 同样检视 Cache 内部 SubScene（若 fringe 仍在被 body_clip 裁切的 Cache 中，
                    // 其可见交集必被 body_clip.x = 8 裁成空）
                    fn walk_sub(
                        sub: &SubScene,
                        sid: NodeId,
                        xf: Transform2D,
                        clip: Option<Rect>,
                        out: &mut Vec<(u16, Rect)>,
                    ) {
                        let Some(sn) = sub.node(sid) else { return };
                        match sn {
                            SceneNode::Group(grp) => {
                                for &ch in sub.children_of(grp) {
                                    walk_sub(sub, ch, xf, clip, out);
                                }
                            }
                            SceneNode::Texture(tex) => {
                                if let TextureSource::Mask1Bit { bitmap_index, .. } = tex.source {
                                    let dst = xf.apply_rect(tex.dst_rect);
                                    let vis = match clip {
                                        Some(cl) => intersect_rect(dst, cl),
                                        None => Some(dst),
                                    };
                                    if let Some(v) = vis {
                                        out.push((bitmap_index, v));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    walk_sub(&c.payload, c.payload.root, xf, clip, out);
                }
                SceneNode::Texture(tex) => {
                    if let TextureSource::Mask1Bit { bitmap_index, .. } = tex.source {
                        let dst = xf.apply_rect(tex.dst_rect);
                        let vis = match clip {
                            Some(cl) => intersect_rect(dst, cl),
                            None => Some(dst),
                        };
                        if let Some(v) = vis {
                            out.push((bitmap_index, v));
                        }
                    }
                }
                _ => {}
            }
        }

        let s1 = make_scene(1);
        let mut b1 = SceneGraphBuilder::new();
        let r1 = b1.emit_frame_scene_subtree(&s1, None, 0.0, false);
        let g1 = b1.finish(&s1, r1, 1);

        let mut visible = Vec::new();
        collect_visible_mask_rects(
            &g1,
            g1.root,
            Transform2D::IDENTITY,
            Some(outer),
            &mut visible,
        );
        assert_eq!(
            visible.len(),
            1,
            "左 fringe 位图不得被 body_clip(x=8..) 裁死，必须保留完整可见区域"
        );
        assert_eq!(visible[0].0, 1);
        assert!((visible[0].1.x - 0.0).abs() < 0.01);
        assert!((visible[0].1.width - 8.0).abs() < 0.01);
        assert!((visible[0].1.height - 16.0).abs() < 0.01);

        // 同位置切换位图索引（如 Magit `>` <-> `v`）必须变更静态签名
        let s2 = make_scene(2);
        let mut b2 = SceneGraphBuilder::new();
        let r2 = b2.emit_frame_scene_subtree(&s2, None, 0.0, false);
        let g2 = b2.finish(&s2, r2, 1);
        assert_ne!(
            g1.static_signature, g2.static_signature,
            "切换 fringe 位图索引必须使 static_signature 失配"
        );
    }
}
