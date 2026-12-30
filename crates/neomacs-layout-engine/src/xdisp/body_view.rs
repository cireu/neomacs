//! 新一代持久化增量块级排版视图 [`BodyView`]（`SumTreeView<BodyBlockModel>`）。
//!
//! 将 Buffer 排版建模为基于 [`BufferSnapshot`](neovm_core::buffer::BufferSnapshot) 的延迟增量物化视图：
//! 1. **50 万行大文件秒开虚拟化**：`LAZY_VIRTUALIZED = true`，冷建或全局上下文变更时 $O(1)$
//!    折叠为单个 [`BlockSlot::Unmeasured`] 占位叶，仅按视口 + DisplayPort 按需填实；
//! 2. **`ABCD -> AFBCDE` 子树零拷贝直通**：中段插入/删除仅标脏受影响逻辑块，前后未触碰块
//!    直接沿用原 `Arc<SceneBlock>`（`block_id` 不变，零重排）；
//! 3. **多核 Rayon 并行爆算**：视口内脏块数达到 `PAR_THRESHOLD_BLOCKS` 自动在专用
//!    [`MvComputePool`](neovm_core::mv_pool::MvComputePool) 上并行排版，每 worker 独占无锁
//!    [`LineLayoutCache`] + [`RunCache`]；
//! 4. **与 Elisp 无锁协同**：开启 `require_fontified` 时利用 `TextPropsSnapshot` 的 $O(\log N)$
//!    `all_fontified` 幺半群秒检未着色段，立即返回 `HostEffectReq::NeedFontify` 交由主线程着色；
//! 5. **$O(\log N)$ 像素/字节双维寻址**：`LayoutSummary` 采用整数毫像素（`height_milli_px: u64`）
//!    确保严格幺半群结合律，支持 `seek_y_px` 毫秒级滚动条跳转。

use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use neomacs_display_protocol::frame_glyphs::DisplaySlotId;
use neomacs_display_protocol::scene_graph::SubScene;
use neomacs_display_protocol::scene_ir::{
    DecorationPrimitive, DecorationStyle, ImagePrimitive, QuadKind, QuadPrimitive, RowPrimitives,
    SceneTextGlyph,
};
use neomacs_display_protocol::types::{Color, DisplayWindowId, FaceId, ImageId, Rect};
use neomacs_display_protocol::{ImageGlyphPresentation, ImageSourceRect};
use neovm_core::buffer::{
    BufferSnapshot, EmacsBytePos, EmacsByteRange, OvlDomainMask, PropDomainMask, WalInterest,
};
use neovm_core::define_soa_summary;
use neovm_core::mv::{
    ComputePriority, HostEffectReq, MvParkSlot, MvSlot, MvStep, SmallVec, SumTreeView,
    TreeBlockModel, TreeFocusView,
};
use neovm_core::sum_tree::{Bias, Dimension, TreeItem};
use rustc_hash::{FxHashMap, FxHasher};

use super::iterator::LineWrapMode;
use super::line_cache::{LineLayoutCache, RunCache};
use super::text_source::{TextEncoding, decode_one_char, is_raw_byte_code};

static NEXT_SCENE_BLOCK_ID: AtomicU64 = AtomicU64::new(1);

/// 供后台 Rayon 排版线程无锁查表的纯值 Face 样式条目（零 GC 根）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyStyleEntry {
    pub face_id: FaceId,
    pub fg: Color,
    pub bg: Color,
    /// `true` 表示此 Face 显式覆盖前景色（叠加于默认/父 Face 之上）。
    pub has_fg: bool,
    /// `true` 表示此 Face 显式覆盖背景色。
    pub has_bg: bool,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    /// GNU `enum face_underline_type`：0=none, 1=line, 2=double, 3=wave, 4=dots, 5=dashes。
    pub underline_style: u8,
    /// 显式下划线颜色（`None` 时沿用前景色）。
    pub underline_color: Option<Color>,
    pub strike_through: bool,
    pub overline: bool,
    pub extend: bool,
    pub box_color: Option<Color>,
    pub box_width: f32,
    /// 若 > 0.0，覆盖默认字号（支持 `:height 1.5` / `:height 200` 等缩放 Face）。
    pub font_size: f32,
    /// 若 > 0.0，覆盖默认行高。
    pub line_height: f32,
    /// 若 > 0.0，覆盖默认基线高度。
    pub ascent: f32,
    /// 若 > 0.0，覆盖默认单字符宽度。
    pub char_width: f32,
    /// 垂直基线偏移（正值上移、负值下移，支持 `(raise F)`）。
    pub raise_px: f32,
}

impl Default for BodyStyleEntry {
    fn default() -> Self {
        Self {
            face_id: FaceId::new(0),
            fg: Color::BLACK,
            bg: Color::WHITE,
            has_fg: true,
            has_bg: true,
            bold: false,
            italic: false,
            underline: false,
            underline_style: 0,
            underline_color: None,
            strike_through: false,
            overline: false,
            extend: false,
            box_color: None,
            box_width: 0.0,
            font_size: 0.0,
            line_height: 0.0,
            ascent: 0.0,
            char_width: 0.0,
            raise_px: 0.0,
        }
    }
}

/// 已解析的行内图片运行项（含切片矩形、边距、基线与动图标记，零 GC 根）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedImageRun {
    pub image_id: ImageId,
    pub source_rect: ImageSourceRect,
    pub width: f32,
    pub height: f32,
    pub ascent: f32,
    pub h_margin: f32,
    pub v_margin: f32,
    pub fallback_bg: Color,
    pub presentation: ImageGlyphPresentation,
    pub animated: bool,
}

/// 已解析的 GNU `(space ...)` 拉伸占位规格（坐标相对于 `text_body.x`）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedSpaceSpec {
    /// 显式像素宽度（来自 `:width`）。
    pub width_px: Option<f32>,
    /// 相对 `text_body.x` 的目标对齐像素横坐标（来自 `:align-to`，已计入行号槽宽度）。
    pub align_to_px: Option<f32>,
    /// 相对首被覆字符宽度的缩放因子（来自 `:relative-width`）。
    pub relative_width: Option<f32>,
    /// 显式像素高度（来自 `:height` / `:relative-height`）。
    pub height_px: Option<f32>,
    /// 显式像素基线（来自 `:ascent`）。
    pub ascent_px: Option<f32>,
    /// 是否允许 0 宽（GNU `:width 0` 或 `:align-to` 已越过目标时为 `true`）。
    pub zero_width_ok: bool,
}

/// 富文本片段：供 `before-string`、`after-string`、`display` 字符串、`line-prefix`、`wrap-prefix` 与 chrome 行共用。
#[derive(Clone, Debug)]
pub enum RichSegment {
    Text {
        text: Box<str>,
        style: Option<BodyStyleEntry>,
    },
    Image(ResolvedImageRun),
    Space {
        spec: ResolvedSpaceSpec,
        style: Option<BodyStyleEntry>,
    },
}

/// 已解析的单个 `'display` 属性结果（零 GC 根）。
#[derive(Clone, Debug)]
pub enum ResolvedDisplayItem {
    Image(ResolvedImageRun),
    Space(ResolvedSpaceSpec),
    String(Arc<[RichSegment]>),
    /// 非替换型显示修饰符（`(raise F)` / `(height F)` / `(space-width F)`）。
    Modifiers {
        raise_factor: Option<f32>,
        height_factor: Option<f32>,
        space_width_factor: Option<f32>,
    },
    /// 零宽占位（如空图片切片或已转交 fringe/margin 的 display 项）。
    Empty,
}

/// 锚定在字节偏移处的虚拟前后缀（按 `(byte_pos, phase)` 有序排列，支持零宽 Overlay）。
#[derive(Clone, Debug)]
pub struct PointAffix {
    pub byte_pos: usize,
    /// GNU 发射顺序：
    /// - 0: 非空 overlay 的 `after-string`（`end == pos`）
    /// - 1: 零宽 overlay 的 `before-string`（`start == end == pos`）
    /// - 2: 零宽 overlay 的 `after-string`（`start == end == pos`）
    /// - 3: 非空 overlay 的 `before-string`（`start == pos`）
    pub phase: u8,
    pub segments: Arc<[RichSegment]>,
}

/// 经 `buffer-invisibility-spec` 精确计算后的不可见字节区间。
#[derive(Clone, Debug)]
pub struct InvisibleByteRange {
    pub start_byte: usize,
    pub end_byte: usize,
    /// `Some("...")` 表示折叠并显示省略号；`None` 表示完全隐藏。
    pub ellipsis: Option<Box<str>>,
}

/// 附加字节区间样式（用于 `font-lock-face` 回退或 `category` 继承的 face）。
#[derive(Clone, Copy, Debug)]
pub struct ByteRangeStyle {
    pub start_byte: usize,
    pub end_byte: usize,
    pub style: BodyStyleEntry,
}

/// 字节区间前缀段（用于 `line-prefix` / `wrap-prefix`）。
#[derive(Clone, Debug)]
pub struct ByteRangeSegments {
    pub start_byte: usize,
    pub end_byte: usize,
    pub segments: Arc<[RichSegment]>,
}

/// 窗口行号槽纯值配置（`display-line-numbers-mode`）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineNumberConfig {
    /// 1=Absolute, 2=Relative, 3=Visual
    pub mode: u8,
    pub width_px: f32,
    /// 1-based 当前光标逻辑行号。
    pub current_line: usize,
    pub normal_style: BodyStyleEntry,
    pub current_style: BodyStyleEntry,
}

/// 窗口级纯值富渲染资产快照（在主线程仅针对当前视口提取一次，100% `Send + Sync`、零 GC 根）。
#[derive(Clone, Debug, Default)]
pub struct WindowRenderAssets {
    pub semantic_hash: u64,
    /// 匿名 plist / 列表 / 重映射 Face 解析表（`Value::bits() -> BodyStyleEntry`）。
    pub extra_faces: FxHashMap<u64, BodyStyleEntry>,
    /// 文本属性与 Overlay 的 `'display` 属性解析表（`display_bits -> ResolvedDisplayItem`）。
    pub displays: FxHashMap<u64, ResolvedDisplayItem>,
    /// 视口内全部 Overlay `before-string` / `after-string`（含零宽 overlay），按 `(byte_pos, phase)` 有序。
    pub point_affixes: Vec<PointAffix>,
    /// 按 `buffer-invisibility-spec` 精确计算的不可见区间（有序且不重叠）。
    pub invisible_ranges: Vec<InvisibleByteRange>,
    /// 为 `true` 时使用精确 `invisible_ranges`，避免在 `buffer-invisibility-spec` 未匹配时误隐藏。
    pub has_invisibility_rules: bool,
    /// `font-lock-face` 回退与 `category` 继承样式区间（按 `start_byte` 有序）。
    pub extra_byte_faces: Vec<ByteRangeStyle>,
    /// `line-prefix` 区间（按 `start_byte` 有序）。
    pub line_prefixes: Vec<ByteRangeSegments>,
    /// `wrap-prefix` 区间（按 `start_byte` 有序）。
    pub wrap_prefixes: Vec<ByteRangeSegments>,
    /// 经 `FontMetricsService` 实测的 `(FaceId, char) -> advance_px`（精确对齐 CJK/框线/Nerd Font/Emoji）。
    pub char_advances: FxHashMap<(FaceId, char), f32>,
    /// 非默认字体/字号 Face 的 ASCII 0..128 实测字宽表。
    pub face_ascii_advances: FxHashMap<FaceId, [f32; 128]>,
    /// 可选行号槽配置（`display-line-numbers`）。
    pub line_numbers: Option<LineNumberConfig>,
}

impl WindowRenderAssets {
    #[inline]
    pub fn find_extra_byte_face(&self, byte_pos: usize) -> Option<BodyStyleEntry> {
        if self.extra_byte_faces.is_empty() {
            return None;
        }
        let idx = self
            .extra_byte_faces
            .partition_point(|r| r.start_byte <= byte_pos);
        if idx > 0 {
            let r = &self.extra_byte_faces[idx - 1];
            if byte_pos < r.end_byte {
                return Some(r.style);
            }
        }
        None
    }

    #[inline]
    pub fn find_line_prefix(&self, byte_pos: usize) -> Option<&[RichSegment]> {
        find_byte_segments(&self.line_prefixes, byte_pos)
    }

    #[inline]
    pub fn find_wrap_prefix(&self, byte_pos: usize) -> Option<&[RichSegment]> {
        find_byte_segments(&self.wrap_prefixes, byte_pos)
    }

    #[inline]
    pub fn find_invisible_range(&self, byte_pos: usize) -> Option<(usize, &InvisibleByteRange)> {
        if self.invisible_ranges.is_empty() {
            return None;
        }
        let idx = self
            .invisible_ranges
            .partition_point(|r| r.start_byte <= byte_pos);
        if idx > 0 {
            let r = &self.invisible_ranges[idx - 1];
            if byte_pos < r.end_byte {
                return Some((idx - 1, r));
            }
        }
        None
    }
}

#[inline]
fn find_byte_segments(table: &[ByteRangeSegments], byte_pos: usize) -> Option<&[RichSegment]> {
    if table.is_empty() {
        return None;
    }
    let idx = table.partition_point(|r| r.start_byte <= byte_pos);
    if idx > 0 {
        let r = &table[idx - 1];
        if byte_pos < r.end_byte {
            return Some(&r.segments);
        }
    }
    None
}

/// 跨线程只读字体度量与 Face 调色板快照（按帧/主题变化构建一次，零 GC 根、`Send + Sync`）。
#[derive(Clone, Debug)]
pub struct BodyStylePalette {
    /// 仅哈希渲染生效属性的语义摘要（用于 `BodyLayoutContext` 相等判断与 Early Cutoff）。
    pub semantic_hash: u64,
    pub default_style: BodyStyleEntry,
    pub font_size: f32,
    pub char_width: f32,
    pub ascent: f32,
    pub descent: f32,
    pub line_height: f32,
    /// ASCII 0..128 真实字体字宽表（热路径 O(1) 数组直查）。
    pub ascii_advances: [f32; 128],
    /// 宽字符（CJK / 全角 / Emoji）默认参考字宽。
    pub wide_char_advance: f32,
    /// 预解析 `Value::bits() as u64 -> BodyStyleEntry`（直接命中 `SpanScan` 的 `face_bits` 与 Overlay `face_bits`）。
    pub by_face_bits: FxHashMap<u64, BodyStyleEntry>,
    /// 已测得的非 ASCII 字符精确字宽覆盖表。
    pub char_advances: FxHashMap<char, f32>,
}

impl Default for BodyStylePalette {
    fn default() -> Self {
        Self {
            semantic_hash: 0x9e37_79b9_7f4a_7c15,
            default_style: BodyStyleEntry::default(),
            font_size: 14.0,
            char_width: 8.0,
            ascent: 12.0,
            descent: 4.0,
            line_height: 16.0,
            ascii_advances: [8.0; 128],
            wide_char_advance: 16.0,
            by_face_bits: FxHashMap::default(),
            char_advances: FxHashMap::default(),
        }
    }
}

impl BodyStylePalette {
    #[inline]
    pub fn char_advance(&self, ch: char) -> f32 {
        let code = ch as u32;
        if code < 128 {
            return self.ascii_advances[code as usize];
        }
        if let Some(&w) = self.char_advances.get(&ch) {
            return w;
        }
        if is_wide_unicode(ch) {
            self.wide_char_advance
        } else {
            self.char_width
        }
    }

    #[inline]
    pub fn resolve_span_style(
        &self,
        prop_face_bits: u64,
        overlay_faces: &[u64],
    ) -> BodyStyleEntry {
        self.resolve_span_style_with_assets(prop_face_bits, overlay_faces, None, None)
    }

    #[inline]
    pub fn resolve_span_style_with_assets(
        &self,
        prop_face_bits: u64,
        overlay_faces: &[u64],
        fallback_byte_style: Option<BodyStyleEntry>,
        assets: Option<&WindowRenderAssets>,
    ) -> BodyStyleEntry {
        let mut style = self.default_style;
        if prop_face_bits != 0 {
            if let Some(s) = self
                .by_face_bits
                .get(&prop_face_bits)
                .or_else(|| assets.and_then(|a| a.extra_faces.get(&prop_face_bits)))
            {
                style = merge_body_style(style, *s);
            }
        } else if let Some(s) = fallback_byte_style {
            style = merge_body_style(style, s);
        }
        // `active_overlays` 已按优先级从高到低排序，反向叠加以令最高优先级胜出。
        for &ov_bits in overlay_faces.iter().rev() {
            if ov_bits != 0
                && let Some(s) = self
                    .by_face_bits
                    .get(&ov_bits)
                    .or_else(|| assets.and_then(|a| a.extra_faces.get(&ov_bits)))
            {
                style = merge_body_style(style, *s);
            }
        }
        style
    }
}

#[inline]
pub fn merge_body_style(base: BodyStyleEntry, top: BodyStyleEntry) -> BodyStyleEntry {
    let underline_style = if top.underline_style != 0 {
        top.underline_style
    } else if top.underline && base.underline_style == 0 {
        1
    } else {
        base.underline_style
    };
    BodyStyleEntry {
        face_id: if top.face_id.get() != 0 {
            top.face_id
        } else {
            base.face_id
        },
        fg: if top.has_fg { top.fg } else { base.fg },
        bg: if top.has_bg { top.bg } else { base.bg },
        has_fg: base.has_fg || top.has_fg,
        has_bg: base.has_bg || top.has_bg,
        bold: base.bold || top.bold,
        italic: base.italic || top.italic,
        underline: base.underline || top.underline || underline_style != 0,
        underline_style,
        underline_color: top.underline_color.or(base.underline_color),
        strike_through: base.strike_through || top.strike_through,
        overline: base.overline || top.overline,
        extend: base.extend || top.extend,
        box_color: top.box_color.or(base.box_color),
        box_width: if top.box_color.is_some() {
            top.box_width
        } else {
            base.box_width
        },
        font_size: if top.font_size > 0.0 {
            top.font_size
        } else {
            base.font_size
        },
        line_height: if top.line_height > 0.0 {
            top.line_height
        } else {
            base.line_height
        },
        ascent: if top.ascent > 0.0 {
            top.ascent
        } else {
            base.ascent
        },
        char_width: if top.char_width > 0.0 {
            top.char_width
        } else {
            base.char_width
        },
        raise_px: base.raise_px + top.raise_px,
    }
}

#[inline]
fn measure_char_advance(
    palette: &BodyStylePalette,
    assets: Option<&WindowRenderAssets>,
    style: &BodyStyleEntry,
    ch: char,
) -> f32 {
    let cp = ch as u32;
    if let Some(a) = assets {
        if cp < 128 {
            if let Some(tbl) = a.face_ascii_advances.get(&style.face_id) {
                return tbl[cp as usize];
            }
        } else if let Some(&w) = a.char_advances.get(&(style.face_id, ch)) {
            return w;
        }
    }
    let scale = if style.font_size > 0.0 && (style.font_size - palette.font_size).abs() > 0.25 {
        style.font_size / palette.font_size.max(1.0)
    } else {
        1.0
    };
    if cp < 128 {
        palette.ascii_advances[cp as usize] * scale
    } else {
        palette.char_advance(ch) * scale
    }
}

#[inline]
fn effective_style_metrics(style: &BodyStyleEntry, palette: &BodyStylePalette) -> (f32, f32, f32) {
    let fsize = if style.font_size > 0.0 {
        style.font_size
    } else {
        palette.font_size
    };
    let lh = if style.line_height > 0.0 {
        style.line_height
    } else if (fsize - palette.font_size).abs() > 0.25 {
        (palette.line_height * (fsize / palette.font_size.max(1.0))).max(1.0)
    } else {
        palette.line_height
    };
    let asc = if style.ascent > 0.0 {
        style.ascent
    } else if (lh - palette.line_height).abs() > 0.25 {
        (palette.ascent * (lh / palette.line_height.max(1.0))).clamp(1.0, lh)
    } else {
        palette.ascent
    };
    (fsize.max(6.0), asc.max(1.0), lh.max(1.0))
}

#[inline]
fn decoration_style_for_underline(style: u8) -> DecorationStyle {
    match style {
        2 => DecorationStyle::Double,
        3 => DecorationStyle::Wave {
            amplitude: 1.5,
            wavelength: 6.0,
        },
        4 => DecorationStyle::Dots,
        5 => DecorationStyle::Dashes,
        _ => DecorationStyle::Line,
    }
}

#[inline]
fn is_wide_unicode(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x1100..=0x115F
            | 0x2329..=0x232A
            | 0x2E80..=0x303E
            | 0x3040..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1F300..=0x1FAFF
            | 0x20000..=0x3FFFD
    )
}

/// 单个已排版视觉行的纯值 Scene IR 布局结果（无 GC 句柄，内置局部坐标 `Arc<SubScene>` 直通 GPU）。
#[derive(Clone, Debug)]
pub struct BodyVisualLine {
    pub byte_start: usize,
    pub byte_end: usize,
    pub char_start: usize,
    pub char_end: usize,
    pub width_px: f32,
    pub height_px: f32,
    pub ascent_px: f32,
    pub wrapped: bool,
    pub truncated: bool,
    pub ends_at_newline: bool,
    pub style_fingerprint: u64,
    pub content_hash: u64,
    pub has_non_ascii: bool,
    /// 行局部 `(0, 0)` 坐标系图元（包含已解析颜色、face_id、下划线与背景块）。
    pub local_primitives: Arc<RowPrimitives>,
    /// 在 Rayon worker 中预构建好的不可变局部 `Arc<SubScene>`（帧组装零重建直挂 `RowSceneNode`）。
    pub sub_scene: Arc<SubScene>,
    /// 逐字符相对定位锚点 `(char_offset_from_char_start, x_px, advance_px)`，供 O(log L) 精确光标与鼠标命中。
    pub char_anchors: Arc<[(u32, f32, f32)]>,
    /// 本视觉行内出现的活跃动图 ID（供组装器汇总至 `FrameScene::active_dynamic_surfaces.animated_images`）。
    pub animated_images: SmallVec<[ImageId; 2]>,
}

impl BodyVisualLine {
    /// 按块内已换算后的行相对字符偏移 `rel_char`（`0..=(char_end - char_start)`）定位 `(x_px, width_px)`。
    #[inline]
    pub fn locate_rel_char_x(&self, rel_char: usize, default_char_w: f32) -> Option<(f32, f32)> {
        let row_chars = self.char_end.saturating_sub(self.char_start);
        if rel_char > row_chars {
            return None;
        }
        let target = rel_char as u32;
        if let Ok(idx) = self.char_anchors.binary_search_by_key(&target, |&(off, _, _)| off) {
            let (_, x, w) = self.char_anchors[idx];
            return Some((x, w.max(default_char_w * 0.5)));
        }
        // 位于行尾换行符或 EOB 处
        if rel_char == row_chars || (self.ends_at_newline && rel_char + 1 == row_chars) {
            return Some((self.width_px, default_char_w));
        }
        // 落在锚点之间（如折叠/不可见/截断区域）：回退到前驱锚点右边界
        let pos = self.char_anchors.partition_point(|&(off, _, _)| off < target);
        if pos > 0 {
            let (_, x, w) = self.char_anchors[pos - 1];
            Some((x + w, default_char_w))
        } else {
            Some((0.0, default_char_w))
        }
    }

    /// 定位给定 0-based `charpos` 在本视觉行内的 `(x_px, width_px)`。
    #[inline]
    pub fn locate_char_x(&self, charpos: usize, default_char_w: f32) -> Option<(f32, f32)> {
        if charpos < self.char_start || charpos > self.char_end {
            return None;
        }
        self.locate_rel_char_x(charpos - self.char_start, default_char_w)
    }

    /// 按行局部 X 像素坐标反查对应的 0-based `charpos`（供鼠标点击命中测试）。
    #[inline]
    pub fn charpos_at_x(&self, local_x: f32) -> usize {
        if self.char_anchors.is_empty() || local_x <= 0.0 {
            return self.char_start;
        }
        for &(off, x, w) in self.char_anchors.iter() {
            if local_x < x + w {
                return self.char_start + off as usize;
            }
        }
        if self.ends_at_newline && self.char_end > self.char_start {
            self.char_end - 1
        } else {
            self.char_end
        }
    }
}

impl PartialEq for BodyVisualLine {
    fn eq(&self, other: &Self) -> bool {
        self.byte_start == other.byte_start
            && self.byte_end == other.byte_end
            && self.char_start == other.char_start
            && self.char_end == other.char_end
            && self.width_px.to_bits() == other.width_px.to_bits()
            && self.height_px.to_bits() == other.height_px.to_bits()
            && self.wrapped == other.wrapped
            && self.truncated == other.truncated
            && self.style_fingerprint == other.style_fingerprint
            && self.content_hash == other.content_hash
    }
}

/// 不可变已测量排版块（作为 `SumTree` 叶子，未脏子树直接零拷贝共享 `Arc<SceneBlock>`）。
#[derive(Clone, Debug)]
pub struct SceneBlock {
    /// 单调递增构建序号：未重算块的 `block_id` 跨编辑保持不变（可供测试断言零重排复用）。
    pub block_id: u64,
    /// 构造本块时的快照基准字节偏移（中段编辑复用后续块时，用 `prefix_bytes + (line.byte_start - base_byte)` 换算实时坐标）。
    pub base_byte: usize,
    /// 构造本块时的快照基准字符偏移（配合 `block_abs_char` 实现零漂移复用）。
    pub base_char: usize,
    pub buf_bytes: usize,
    pub buf_chars: usize,
    pub logical_lines: usize,
    pub visual_rows: usize,
    pub height_px: f32,
    pub max_width_px: f32,
    pub lines: Vec<BodyVisualLine>,
}

/// `BodyView` 持久化 `SumTree` 的叶子槽位：未测占位块 vs 已测不可变 Scene 块。
#[derive(Clone, Debug)]
pub enum BlockSlot {
    Unmeasured {
        buf_bytes: usize,
        estimated_height_milli_px: u64,
    },
    Measured(Arc<SceneBlock>),
}

impl BlockSlot {
    #[inline]
    pub fn buf_bytes(&self) -> usize {
        match self {
            Self::Unmeasured { buf_bytes, .. } => *buf_bytes,
            Self::Measured(b) => b.buf_bytes,
        }
    }

    #[inline]
    pub fn is_measured(&self) -> bool {
        matches!(self, Self::Measured(_))
    }

    #[inline]
    pub fn measured_block(&self) -> Option<&Arc<SceneBlock>> {
        match self {
            Self::Measured(b) => Some(b),
            Self::Unmeasured { .. } => None,
        }
    }
}

define_soa_summary! {
    /// `BodyView` 内联定长 SoA 幺半群摘要（高度/宽度使用整数毫像素，严守结合律无浮点漂移）。
    pub struct LayoutSummary / LayoutSummarySoa {
        pub buf_bytes: usize,
        pub visual_rows: usize,
        pub height_milli_px: u64,
        pub max_width_milli_px: u64,
        pub unmeasured_blocks: usize,
        pub measured_blocks: usize,
    }
    zero = Self {
        buf_bytes: 0,
        visual_rows: 0,
        height_milli_px: 0,
        max_width_milli_px: 0,
        unmeasured_blocks: 0,
        measured_blocks: 0,
    };
    add(a, b) = Self {
        buf_bytes: a.buf_bytes + b.buf_bytes,
        visual_rows: a.visual_rows + b.visual_rows,
        height_milli_px: a.height_milli_px + b.height_milli_px,
        max_width_milli_px: if a.max_width_milli_px >= b.max_width_milli_px {
            a.max_width_milli_px
        } else {
            b.max_width_milli_px
        },
        unmeasured_blocks: a.unmeasured_blocks + b.unmeasured_blocks,
        measured_blocks: a.measured_blocks + b.measured_blocks,
    };
}

#[inline]
fn px_to_milli(px: f32) -> u64 {
    (px.max(0.0) * 1000.0).round() as u64
}

impl TreeItem for BlockSlot {
    type Summary = LayoutSummary;

    #[inline]
    fn summary(&self) -> Self::Summary {
        match self {
            Self::Unmeasured {
                buf_bytes,
                estimated_height_milli_px,
            } => LayoutSummary {
                buf_bytes: *buf_bytes,
                visual_rows: 0,
                height_milli_px: *estimated_height_milli_px,
                max_width_milli_px: 0,
                unmeasured_blocks: 1,
                measured_blocks: 0,
            },
            Self::Measured(block) => LayoutSummary {
                buf_bytes: block.buf_bytes,
                visual_rows: block.visual_rows,
                height_milli_px: px_to_milli(block.height_px),
                max_width_milli_px: px_to_milli(block.max_width_px),
                unmeasured_blocks: 0,
                measured_blocks: 1,
            },
        }
    }
}

/// 字节寻址维度（供 `SumTreeView` 增量 WAL 标脏与按视口字节窗口物化）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct BodyByteDim(pub usize);

impl Dimension<LayoutSummary> for BodyByteDim {
    #[inline]
    fn from_summary(summary: &LayoutSummary) -> Self {
        Self(summary.buf_bytes)
    }

    #[inline]
    fn add_summary(self, summary: &LayoutSummary) -> Self {
        Self(self.0 + summary.buf_bytes)
    }
}

/// 纵向像素寻址维度（供滚动条 $O(\log N)$ 按 Y 像素坐标直接定位块）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct BodyHeightDim(pub u64);

impl Dimension<LayoutSummary> for BodyHeightDim {
    #[inline]
    fn from_summary(summary: &LayoutSummary) -> Self {
        Self(summary.height_milli_px)
    }

    #[inline]
    fn add_summary(self, summary: &LayoutSummary) -> Self {
        Self(self.0 + summary.height_milli_px)
    }
}

/// 决定 `BodyView` 语义有效性的窗口级排版上下文指纹。
#[derive(Clone, Debug)]
pub struct BodyLayoutContext {
    pub window_id: u64,
    pub window_bits: Option<u64>,
    pub text_area_width_px_bits: u32,
    pub char_width_px_bits: u32,
    pub line_height_px_bits: u32,
    pub wrap_mode: LineWrapMode,
    pub tab_width: u16,
    pub font_epoch: u64,
    pub display_vars_hash: u64,
    /// 为 `true` 时，遇到未着色区间立即通过 `HostEffectReq::NeedFontify` 交还主线程着色。
    pub require_fontified: bool,
    /// 可选真实字体与 Face 调色板快照；`None` 时退化为轻量等宽默认调色板（兼容独立单测）。
    pub palette: Option<Arc<BodyStylePalette>>,
    /// 可选窗口级富渲染资产（overlay 前后缀、`display` 替换/图片/空格对齐、匿名 Face、精确字宽、行号槽）。
    pub assets: Option<Arc<WindowRenderAssets>>,
}

impl PartialEq for BodyLayoutContext {
    fn eq(&self, other: &Self) -> bool {
        self.window_id == other.window_id
            && self.window_bits == other.window_bits
            && self.text_area_width_px_bits == other.text_area_width_px_bits
            && self.char_width_px_bits == other.char_width_px_bits
            && self.line_height_px_bits == other.line_height_px_bits
            && self.wrap_mode == other.wrap_mode
            && self.tab_width == other.tab_width
            && self.font_epoch == other.font_epoch
            && self.display_vars_hash == other.display_vars_hash
            && self.require_fontified == other.require_fontified
            && self.palette.as_ref().map(|p| p.semantic_hash)
                == other.palette.as_ref().map(|p| p.semantic_hash)
            && self.assets.as_ref().map(|a| a.semantic_hash)
                == other.assets.as_ref().map(|a| a.semantic_hash)
    }
}

impl Eq for BodyLayoutContext {}

impl Default for BodyLayoutContext {
    fn default() -> Self {
        Self {
            window_id: 1,
            window_bits: None,
            text_area_width_px_bits: 640.0f32.to_bits(),
            char_width_px_bits: 8.0f32.to_bits(),
            line_height_px_bits: 16.0f32.to_bits(),
            wrap_mode: LineWrapMode::WindowWrap,
            tab_width: 8,
            font_epoch: 1,
            display_vars_hash: 0,
            require_fontified: false,
            palette: None,
            assets: None,
        }
    }
}

impl BodyLayoutContext {
    #[inline]
    pub fn text_area_width_px(&self) -> f32 {
        f32::from_bits(self.text_area_width_px_bits).max(16.0)
    }

    #[inline]
    pub fn char_width_px(&self) -> f32 {
        f32::from_bits(self.char_width_px_bits).max(1.0)
    }

    #[inline]
    pub fn line_height_px(&self) -> f32 {
        f32::from_bits(self.line_height_px_bits).max(1.0)
    }

    #[inline]
    fn wrap_mode_code(&self) -> u8 {
        match self.wrap_mode {
            LineWrapMode::WindowWrap => 0,
            LineWrapMode::WordWrap => 1,
            LineWrapMode::Truncate => 2,
        }
    }
}

/// Rayon worker 线程局部无锁暂存（每 worker 持有独立两级缓存与复用缓冲，零锁争用）。
#[derive(Default)]
pub struct BodyWorkerScratch {
    pub line_cache: LineLayoutCache,
    pub run_cache: RunCache,
    overlay_faces_buf: Vec<u64>,
}

/// `BodyView` 的声明式块模型（接入泛型 `SumTreeView<BodyBlockModel>` 自动获得多核并行与子树复用）。
#[derive(Clone, Debug, Default)]
pub struct BodyBlockModel;

impl TreeBlockModel for BodyBlockModel {
    type Snapshot = BufferSnapshot;
    type Context = BodyLayoutContext;
    type Leaf = BlockSlot;
    type ByteDim = BodyByteDim;
    type WorkerScratch = BodyWorkerScratch;

    const INTEREST: WalInterest = WalInterest::TEXT
        .union(WalInterest::PROP_DISPLAY)
        .union(WalInterest::PROP_OTHER)
        .union(WalInterest::OVERLAY)
        .union(WalInterest::DISPLAY_VARS);
    const PRIORITY: ComputePriority = ComputePriority::Urgent;
    /// 视口内脏块数 >= 4 自动交由专用 Rayon `MvComputePool` 多核并行排版。
    const PAR_THRESHOLD_BLOCKS: usize = 4;
    /// 虚拟化壳开关：推倒/全局变宽时 O(1) 折叠回单占位叶，50 万行大文件秒开。
    const LAZY_VIRTUALIZED: bool = true;
    const CHUNK_BYTES: usize = 2048;

    #[inline]
    fn snapshot_byte_len(snap: &Self::Snapshot) -> usize {
        snap.total_bytes()
    }

    #[inline]
    fn byte_dim(bytes: usize) -> Self::ByteDim {
        BodyByteDim(bytes)
    }

    #[inline]
    fn summary_bytes(summary: &LayoutSummary) -> Option<usize> {
        Some(summary.buf_bytes)
    }

    #[inline]
    fn leaf_byte_len(leaf: &Self::Leaf) -> usize {
        leaf.buf_bytes()
    }

    #[inline]
    fn is_dirty_leaf(leaf: &Self::Leaf) -> bool {
        matches!(leaf, BlockSlot::Unmeasured { .. })
    }

    fn leaf_semantically_eq(old: &Self::Leaf, new: &Self::Leaf) -> bool {
        match (old, new) {
            (BlockSlot::Measured(a), BlockSlot::Measured(b)) => {
                a.buf_bytes == b.buf_bytes
                    && a.buf_chars == b.buf_chars
                    && a.logical_lines == b.logical_lines
                    && a.visual_rows == b.visual_rows
                    && a.height_px.to_bits() == b.height_px.to_bits()
                    && a.max_width_px.to_bits() == b.max_width_px.to_bits()
                    && a.lines.len() == b.lines.len()
                    && a.lines.iter().zip(b.lines.iter()).all(|(la, lb)| {
                        (la.byte_end.saturating_sub(la.byte_start))
                            == (lb.byte_end.saturating_sub(lb.byte_start))
                            && la.width_px.to_bits() == lb.width_px.to_bits()
                            && la.height_px.to_bits() == lb.height_px.to_bits()
                            && la.wrapped == lb.wrapped
                            && la.truncated == lb.truncated
                            && la.style_fingerprint == lb.style_fingerprint
                            && la.content_hash == lb.content_hash
                    })
            }
            _ => false,
        }
    }

    fn precheck_host_effect(
        snap: &Self::Snapshot,
        ctx: &Self::Context,
        range: EmacsByteRange,
    ) -> Option<HostEffectReq> {
        if !ctx.require_fontified {
            return None;
        }
        let start_b = range.start().get();
        let end_b = range.end().get().min(snap.total_bytes());
        if start_b >= end_b {
            return None;
        }
        let start_c = if snap.is_all_ascii() || !snap.is_multibyte() {
            start_b
        } else {
            snap.text.byte_to_char(start_b)
        };
        let end_c = if snap.is_all_ascii() || !snap.is_multibyte() {
            end_b
        } else {
            snap.text.byte_to_char(end_b)
        };
        snap.first_unfontified_char_pos(start_c, end_c)
            .map(|_| HostEffectReq::NeedFontify(range))
    }

    fn dirty_placeholder(
        buf_bytes: usize,
        _snap: &Self::Snapshot,
        ctx: &Self::Context,
    ) -> Self::Leaf {
        // 按每行约 48 字节粗估未测冷块高度（供滚动条比例估算，真正滚到视口即替换为精确值）。
        let est_lines = buf_bytes.div_ceil(48).max(1) as f32;
        let est_height = est_lines * ctx.line_height_px();
        BlockSlot::Unmeasured {
            buf_bytes,
            estimated_height_milli_px: px_to_milli(est_height),
        }
    }

    fn expand_dirty_range(
        range: EmacsByteRange,
        snap: &Self::Snapshot,
        _ctx: &Self::Context,
    ) -> EmacsByteRange {
        let total = snap.total_bytes();
        let lo = range.start().get().min(total);
        let hi = range.end().get().min(total).max(lo);
        let line_start = snap.text.prev_newline(lo, 0).map_or(0, |nl| nl + 1);
        let line_end = snap.text.next_newline(hi, total).map_or(total, |nl| nl + 1);
        EmacsByteRange::new(EmacsBytePos::new(line_start), EmacsBytePos::new(line_end))
    }

    /// 每线程（主线程与各 Rayon worker 线程）各自持有一份持久化 `BodyWorkerScratch`，
    /// 让 `LineLayoutCache` 与 `RunCache` 真正跨块跨帧零锁复用，避免每次块排版新建哈希表。
    #[inline]
    fn with_worker_scratch<R>(f: impl FnOnce(&mut Self::WorkerScratch) -> R) -> R {
        thread_local! {
            static BODY_SCRATCH: RefCell<BodyWorkerScratch> = RefCell::new(BodyWorkerScratch::default());
        }
        BODY_SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut guard) => f(&mut guard),
            Err(_) => {
                let mut fallback = BodyWorkerScratch::default();
                f(&mut fallback)
            }
        })
    }

    fn compute_chunk(
        snap: &Self::Snapshot,
        ctx: &Self::Context,
        range: EmacsByteRange,
        scratch: &mut Self::WorkerScratch,
    ) -> MvStep<SmallVec<[Self::Leaf; 4]>> {
        let start_b = range.start().get();
        let end_b = range.end().get().min(snap.total_bytes());
        if start_b >= end_b {
            return MvStep::Ready(SmallVec::new());
        }

        // 1. 若启用着色前置检查，利用 O(log N) `all_fontified` 幺半群秒检未着色段
        if ctx.require_fontified {
            let start_c = if snap.is_all_ascii() || !snap.is_multibyte() {
                start_b
            } else {
                snap.text.byte_to_char(start_b)
            };
            let end_c = if snap.is_all_ascii() || !snap.is_multibyte() {
                end_b
            } else {
                snap.text.byte_to_char(end_b)
            };
            if snap.first_unfontified_char_pos(start_c, end_c).is_some() {
                return MvStep::NeedHostEffect(HostEffectReq::NeedFontify(range));
            }
        }

        // 2. 准备跨线程只读字体/Face 调色板（有真实调色板直用，单测缺省退回等宽默认值）
        let default_palette_holder;
        let palette: &BodyStylePalette = match ctx.palette.as_deref() {
            Some(p) => p,
            None => {
                let cw = ctx.char_width_px();
                let lh = ctx.line_height_px();
                default_palette_holder = BodyStylePalette {
                    semantic_hash: ctx.font_epoch,
                    default_style: BodyStyleEntry::default(),
                    font_size: (lh * 0.85).max(8.0),
                    char_width: cw,
                    ascent: lh * 0.78,
                    descent: lh * 0.22,
                    line_height: lh,
                    ascii_advances: [cw; 128],
                    wide_char_advance: cw * 2.0,
                    by_face_bits: FxHashMap::default(),
                    char_advances: FxHashMap::default(),
                };
                &default_palette_holder
            }
        };

        let wrap_w = ctx.text_area_width_px();
        let char_w = palette.char_width.max(1.0);
        let base_line_h = palette.line_height.max(1.0);
        let base_ascent = palette.ascent.max(1.0);
        let base_descent = (base_line_h - base_ascent).max(1.0);
        let tab_w = (ctx.tab_width.max(1) as f32) * char_w;
        let default_bg = palette.default_style.bg;
        let assets = ctx.assets.as_deref();
        let encoding = if snap.is_multibyte() {
            TextEncoding::Multibyte
        } else {
            TextEncoding::Unibyte
        };

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum DisplayRunOwner {
            TextProp(u64),
            Overlay { serial: u64, display_bits: u64 },
        }

        impl DisplayRunOwner {
            #[inline]
            fn display_bits(self) -> u64 {
                match self {
                    Self::TextProp(b) | Self::Overlay { display_bits: b, .. } => b,
                }
            }
        }

        // 当前正在构建的视觉行状态（支持动态行高、基线统一对齐、图片/切片/动图与全套下划线样式）
        struct ActiveVisualRow {
            byte_start: usize,
            char_start: usize,
            x: f32,
            row_ascent: f32,
            row_descent: f32,
            has_normal_glyph: bool,
            has_explicit_stretch_height: bool,
            wrapped: bool,
            truncated: bool,
            has_non_ascii: bool,
            style_fp: u64,
            prims: RowPrimitives,
            /// 与 `prims.decorations` 等长：0=underline, 1=strike-through, 2=overline，供 finish 时按最终基线对齐。
            deco_kinds: Vec<u8>,
            anchors: Vec<(u32, f32, f32)>,
            animated_images: SmallVec<[ImageId; 2]>,
            bg_run: Option<(f32, f32, Color)>,
            box_run: Option<(f32, f32, Color, f32)>,
            underline_run: Option<(f32, f32, Color, u8)>,
            strike_run: Option<(f32, f32, Color)>,
            overline_run: Option<(f32, f32, Color)>,
            hasher: FxHasher,
        }

        impl ActiveVisualRow {
            fn new(byte_start: usize, char_start: usize, wrapped: bool, base_hash: u64) -> Self {
                let mut hasher = FxHasher::default();
                base_hash.hash(&mut hasher);
                wrapped.hash(&mut hasher);
                Self {
                    byte_start,
                    char_start,
                    x: 0.0,
                    row_ascent: 0.0,
                    row_descent: 0.0,
                    has_normal_glyph: false,
                    has_explicit_stretch_height: false,
                    wrapped,
                    truncated: false,
                    has_non_ascii: false,
                    style_fp: 0,
                    prims: RowPrimitives::default(),
                    deco_kinds: Vec::new(),
                    anchors: Vec::with_capacity(64),
                    animated_images: SmallVec::new(),
                    bg_run: None,
                    box_run: None,
                    underline_run: None,
                    strike_run: None,
                    overline_run: None,
                    hasher,
                }
            }

            #[inline]
            fn flush_bg_run(&mut self, placeholder_h: f32) {
                if let Some((x0, x1, color)) = self.bg_run.take()
                    && x1 > x0
                {
                    self.prims.bg_quads.push(QuadPrimitive::solid(
                        Rect::new(x0, 0.0, x1 - x0, placeholder_h),
                        None,
                        color,
                    ));
                    x0.to_bits().hash(&mut self.hasher);
                    x1.to_bits().hash(&mut self.hasher);
                    color.r.to_bits().hash(&mut self.hasher);
                    color.g.to_bits().hash(&mut self.hasher);
                    color.b.to_bits().hash(&mut self.hasher);
                    color.a.to_bits().hash(&mut self.hasher);
                }
            }

            #[inline]
            fn push_bg(
                &mut self,
                x0: f32,
                x1: f32,
                color: Color,
                default_bg: Color,
                placeholder_h: f32,
            ) {
                if color == default_bg || color.a <= 0.0 || x1 <= x0 {
                    self.flush_bg_run(placeholder_h);
                    return;
                }
                match &mut self.bg_run {
                    Some((rx0, rx1, rcol)) if *rcol == color && (*rx1 - x0).abs() <= 0.5 => {
                        let _ = rx0;
                        *rx1 = x1;
                    }
                    _ => {
                        self.flush_bg_run(placeholder_h);
                        self.bg_run = Some((x0, x1, color));
                    }
                }
            }

            #[inline]
            fn flush_box_run(&mut self, line_h: f32) {
                if let Some((x0, x1, bc, bw)) = self.box_run.take()
                    && x1 > x0
                {
                    let bw = bw.max(1.0);
                    self.prims.border_quads.push(QuadPrimitive {
                        bounds: Rect::new(x0, 0.0, (x1 - x0).max(1.0), line_h),
                        clip_rect: None,
                        fill_color: Color::TRANSPARENT,
                        border_color: bc,
                        border_widths: [bw, bw, bw, bw],
                        corner_radii: [0.0; 4],
                        kind: QuadKind::RoundedBox,
                        wave_params: [0.0; 3],
                    });
                    (4u8, x0.to_bits(), x1.to_bits(), bc.r.to_bits()).hash(&mut self.hasher);
                }
            }

            #[inline]
            fn flush_underline_run(&mut self, ascent: f32, line_h: f32) {
                if let Some((x0, x1, color, ustyle_code)) = self.underline_run.take()
                    && x1 > x0
                {
                    self.prims.decorations.push(DecorationPrimitive {
                        x0,
                        x1,
                        y: (ascent + 2.0).min(line_h - 1.0),
                        thickness: 1.0,
                        color,
                        style: decoration_style_for_underline(ustyle_code),
                        clip_rect: None,
                    });
                    self.deco_kinds.push(0);
                    (1u8, ustyle_code, x0.to_bits(), x1.to_bits()).hash(&mut self.hasher);
                }
            }

            #[inline]
            fn flush_strike_run(&mut self, ascent: f32) {
                if let Some((x0, x1, color)) = self.strike_run.take()
                    && x1 > x0
                {
                    self.prims.decorations.push(DecorationPrimitive {
                        x0,
                        x1,
                        y: ascent * 0.6,
                        thickness: 1.0,
                        color,
                        style: DecorationStyle::Line,
                        clip_rect: None,
                    });
                    self.deco_kinds.push(1);
                    (2u8, x0.to_bits(), x1.to_bits()).hash(&mut self.hasher);
                }
            }

            #[inline]
            fn flush_overline_run(&mut self) {
                if let Some((x0, x1, color)) = self.overline_run.take()
                    && x1 > x0
                {
                    self.prims.decorations.push(DecorationPrimitive {
                        x0,
                        x1,
                        y: 1.0,
                        thickness: 1.0,
                        color,
                        style: DecorationStyle::Line,
                        clip_rect: None,
                    });
                    self.deco_kinds.push(2);
                    (3u8, x0.to_bits(), x1.to_bits()).hash(&mut self.hasher);
                }
            }

            #[inline]
            fn push_decorations(
                &mut self,
                x0: f32,
                x1: f32,
                style: &BodyStyleEntry,
                ascent: f32,
                line_h: f32,
            ) {
                if x1 <= x0 {
                    return;
                }
                // 连续下划线合并（确保波浪线相位连续且减少图元数）
                if style.underline || style.underline_style != 0 {
                    let ucolor = style.underline_color.unwrap_or(style.fg);
                    let ucode = if style.underline_style != 0 {
                        style.underline_style
                    } else {
                        1
                    };
                    match &mut self.underline_run {
                        Some((_, rx1, rcol, rcode))
                            if *rcol == ucolor && *rcode == ucode && (*rx1 - x0).abs() <= 0.5 =>
                        {
                            *rx1 = x1;
                        }
                        _ => {
                            self.flush_underline_run(ascent, line_h);
                            self.underline_run = Some((x0, x1, ucolor, ucode));
                        }
                    }
                } else {
                    self.flush_underline_run(ascent, line_h);
                }

                if style.strike_through {
                    match &mut self.strike_run {
                        Some((_, rx1, rcol))
                            if *rcol == style.fg && (*rx1 - x0).abs() <= 0.5 =>
                        {
                            *rx1 = x1;
                        }
                        _ => {
                            self.flush_strike_run(ascent);
                            self.strike_run = Some((x0, x1, style.fg));
                        }
                    }
                } else {
                    self.flush_strike_run(ascent);
                }

                if style.overline {
                    match &mut self.overline_run {
                        Some((_, rx1, rcol))
                            if *rcol == style.fg && (*rx1 - x0).abs() <= 0.5 =>
                        {
                            *rx1 = x1;
                        }
                        _ => {
                            self.flush_overline_run();
                            self.overline_run = Some((x0, x1, style.fg));
                        }
                    }
                } else {
                    self.flush_overline_run();
                }

                // 连续 :box 合并为单个完整边框矩形（消除字间多余竖线）
                if let Some(bc) = style.box_color {
                    let bw = style.box_width.max(1.0);
                    match &mut self.box_run {
                        Some((_, rx1, rcol, rbw))
                            if *rcol == bc
                                && (*rbw - bw).abs() < 0.01
                                && (*rx1 - x0).abs() <= 0.5 =>
                        {
                            *rx1 = x1;
                        }
                        _ => {
                            self.flush_box_run(line_h);
                            self.box_run = Some((x0, x1, bc, bw));
                        }
                    }
                } else {
                    self.flush_box_run(line_h);
                }
            }

            #[allow(clippy::too_many_arguments)]
            fn emit_glyph(
                &mut self,
                ch: char,
                char_pos: usize,
                adv: f32,
                style: &BodyStyleEntry,
                palette: &BodyStylePalette,
                default_bg: Color,
                record_anchor: bool,
            ) {
                let (eff_fsize, eff_asc, eff_lh) = effective_style_metrics(style, palette);
                let eff_desc = (eff_lh - eff_asc).max(1.0);
                let raise = style.raise_px;
                self.has_normal_glyph = true;
                self.row_ascent = self.row_ascent.max(eff_asc + raise.max(0.0));
                self.row_descent = self.row_descent.max(eff_desc + (-raise).max(0.0));

                let gx = self.x;
                if record_anchor {
                    let rel_c = char_pos.saturating_sub(self.char_start) as u32;
                    self.anchors.push((rel_c, gx, adv));
                }
                self.push_bg(gx, gx + adv, style.bg, default_bg, eff_lh);
                self.push_decorations(gx, gx + adv, style, eff_asc, eff_lh);
                if ch != ' ' {
                    if ch as u32 >= 128 {
                        self.has_non_ascii = true;
                    }
                    let col = self.prims.text_glyphs.len().min(u16::MAX as usize) as u16;
                    self.prims.text_glyphs.push(SceneTextGlyph {
                        slot_id: DisplaySlotId {
                            window_id: DisplayWindowId::new(0),
                            row: 0,
                            col,
                        },
                        ch,
                        composed: None,
                        x: gx,
                        // 暂存 raise_px，finish() 统一按整行最终基线换算并清零 y。
                        y: raise,
                        baseline: eff_asc,
                        width: adv,
                        height: eff_lh,
                        face_id: style.face_id,
                        fg: style.fg,
                        bg: style.bg,
                        font_size: eff_fsize,
                        overstrike: style.bold,
                        clip_rect: None,
                    });
                    (ch as u32).hash(&mut self.hasher);
                    gx.to_bits().hash(&mut self.hasher);
                    style.face_id.get().hash(&mut self.hasher);
                    eff_fsize.to_bits().hash(&mut self.hasher);
                    style.fg.r.to_bits().hash(&mut self.hasher);
                    style.fg.g.to_bits().hash(&mut self.hasher);
                    style.fg.b.to_bits().hash(&mut self.hasher);
                }
                self.x += adv;
            }

            #[allow(clippy::too_many_arguments)]
            fn emit_space(
                &mut self,
                spec: &ResolvedSpaceSpec,
                char_pos: usize,
                style: &BodyStyleEntry,
                palette: &BodyStylePalette,
                assets: Option<&WindowRenderAssets>,
                first_char: Option<char>,
                default_bg: Color,
                record_anchor: bool,
            ) {
                let char_w = palette.char_width.max(1.0);
                let mut adv = if let Some(target_x) = spec.align_to_px {
                    (target_x - self.x).max(0.0)
                } else if let Some(w) = spec.width_px {
                    w.max(0.0)
                } else if let Some(factor) = spec.relative_width {
                    let base_w = first_char
                        .map_or(char_w, |c| measure_char_advance(palette, assets, style, c));
                    (base_w * factor).trunc().max(0.0)
                } else {
                    char_w
                };
                if !spec.zero_width_ok && adv <= 0.0 {
                    adv = char_w;
                }

                let (_, eff_asc, eff_lh) = effective_style_metrics(style, palette);
                let eff_desc = (eff_lh - eff_asc).max(1.0);
                if let Some(sh) = spec.height_px {
                    self.has_explicit_stretch_height = true;
                    let sh_c = sh.max(0.0);
                    let s_asc = spec.ascent_px.unwrap_or(sh_c).clamp(0.0, sh_c);
                    let s_desc = (sh_c - s_asc).max(0.0);
                    self.row_ascent = self.row_ascent.max(s_asc);
                    self.row_descent = self.row_descent.max(s_desc);
                } else {
                    self.row_ascent = self.row_ascent.max(eff_asc);
                    self.row_descent = self.row_descent.max(eff_desc);
                }

                let gx = self.x;
                if record_anchor {
                    let rel_c = char_pos.saturating_sub(self.char_start) as u32;
                    self.anchors.push((rel_c, gx, adv.max(char_w * 0.5)));
                }
                if adv > 0.0 {
                    self.push_bg(gx, gx + adv, style.bg, default_bg, eff_lh);
                    self.push_decorations(gx, gx + adv, style, eff_asc, eff_lh);
                    (0x53u8, gx.to_bits(), adv.to_bits()).hash(&mut self.hasher);
                    self.x += adv;
                }
            }

            fn emit_image(
                &mut self,
                img: &ResolvedImageRun,
                char_pos: usize,
                style: &BodyStyleEntry,
                default_bg: Color,
                record_anchor: bool,
            ) {
                let total_w = (img.width + img.h_margin * 2.0).max(1.0);
                let total_h = (img.height + img.v_margin * 2.0).max(1.0);
                let img_asc_total = (img.ascent + img.v_margin).clamp(0.0, total_h);
                let img_desc_total = (total_h - img_asc_total).max(0.0);
                self.has_normal_glyph = true;
                self.row_ascent = self.row_ascent.max(img_asc_total);
                self.row_descent = self.row_descent.max(img_desc_total);

                let gx = self.x;
                if record_anchor {
                    let rel_c = char_pos.saturating_sub(self.char_start) as u32;
                    self.anchors.push((rel_c, gx, total_w));
                }
                self.push_bg(gx, gx + total_w, style.bg, default_bg, total_h);
                self.prims.images.push(ImagePrimitive {
                    image_id: img.image_id,
                    // 暂存 img.ascent 于 dst_rect.y，finish() 统一按整行最终基线换算为 `final_ascent - img.ascent`。
                    dst_rect: Rect::new(gx + img.h_margin, img.ascent, img.width, img.height),
                    source_rect: img.source_rect,
                    clip_rect: None,
                    fallback_bg: img.fallback_bg,
                    presentation: img.presentation,
                });
                if img.animated && !self.animated_images.contains(&img.image_id) {
                    self.animated_images.push(img.image_id);
                }
                (
                    0x49u8,
                    img.image_id.get(),
                    gx.to_bits(),
                    img.width.to_bits(),
                    img.height.to_bits(),
                    img.source_rect.x().to_bits(),
                    img.source_rect.y().to_bits(),
                    img.source_rect.width().to_bits(),
                    img.source_rect.height().to_bits(),
                )
                    .hash(&mut self.hasher);
                self.x += total_w;
            }

            #[allow(clippy::too_many_arguments)]
            fn finish(
                mut self,
                byte_end: usize,
                char_end: usize,
                ends_at_newline: bool,
                wrap_w: f32,
                base_line_h: f32,
                base_ascent: f32,
                base_descent: f32,
                extend_style: Option<&BodyStyleEntry>,
                default_bg: Color,
            ) -> BodyVisualLine {
                let (final_ascent, final_line_h) = if !self.has_normal_glyph
                    && self.has_explicit_stretch_height
                    && (self.row_ascent + self.row_descent) > 0.0
                {
                    let h = (self.row_ascent + self.row_descent).max(1.0);
                    let a = self.row_ascent.clamp(0.5, h);
                    (a, h)
                } else {
                    let a = self.row_ascent.max(base_ascent);
                    let d = self.row_descent.max(base_descent);
                    (a, (a + d).max(base_line_h))
                };

                if let Some(st) = extend_style
                    && st.extend
                    && st.bg != default_bg
                    && st.bg.a > 0.0
                    && self.x < wrap_w
                {
                    self.push_bg(self.x, wrap_w, st.bg, default_bg, final_line_h);
                }
                self.flush_bg_run(final_line_h);
                self.flush_box_run(final_line_h);
                self.flush_underline_run(final_ascent, final_line_h);
                self.flush_strike_run(final_ascent);
                self.flush_overline_run();

                // 按整行最终高度与基线统一对齐所有图元（支持混合图片、缩放字号、raise 与紧凑分隔线）
                for q in &mut self.prims.bg_quads {
                    q.bounds.y = 0.0;
                    q.bounds.height = final_line_h;
                }
                for q in &mut self.prims.border_quads {
                    q.bounds.y = 0.0;
                    q.bounds.height = final_line_h;
                }
                for g in &mut self.prims.text_glyphs {
                    let raise_px = g.y;
                    g.y = 0.0;
                    g.height = final_line_h;
                    g.baseline = (final_ascent - raise_px).clamp(1.0, final_line_h);
                }
                for img in &mut self.prims.images {
                    let img_asc = img.dst_rect.y;
                    img.dst_rect.y = (final_ascent - img_asc).max(0.0);
                }
                for (d, &kind) in self
                    .prims
                    .decorations
                    .iter_mut()
                    .zip(self.deco_kinds.iter())
                {
                    d.y = match kind {
                        0 => (final_ascent + 2.0).min(final_line_h - 1.0).max(0.0),
                        1 => final_ascent * 0.6,
                        _ => 1.0,
                    };
                }

                final_line_h.to_bits().hash(&mut self.hasher);
                final_ascent.to_bits().hash(&mut self.hasher);
                self.truncated.hash(&mut self.hasher);
                let content_hash = self.hasher.finish();
                let local_bounds = Rect::new(0.0, 0.0, wrap_w.max(self.x).max(1.0), final_line_h);
                let sub_scene = SubScene::from_row_primitives(local_bounds, &self.prims);
                BodyVisualLine {
                    byte_start: self.byte_start,
                    byte_end,
                    char_start: self.char_start,
                    char_end,
                    width_px: self.x,
                    height_px: final_line_h,
                    ascent_px: final_ascent,
                    wrapped: self.wrapped,
                    truncated: self.truncated,
                    ends_at_newline,
                    style_fingerprint: self.style_fp,
                    content_hash,
                    has_non_ascii: self.has_non_ascii,
                    local_primitives: Arc::new(self.prims),
                    sub_scene,
                    char_anchors: Arc::from(self.anchors),
                    animated_images: self.animated_images,
                }
            }
        }

        let base_row_hash = {
            let mut h = FxHasher::default();
            ctx.font_epoch.hash(&mut h);
            palette.semantic_hash.hash(&mut h);
            if let Some(a) = assets {
                a.semantic_hash.hash(&mut h);
            }
            wrap_w.to_bits().hash(&mut h);
            ctx.wrap_mode_code().hash(&mut h);
            ctx.tab_width.hash(&mut h);
            h.finish()
        };

        let start_char_0 = if snap.is_all_ascii() || !snap.is_multibyte() {
            start_b
        } else {
            snap.text.byte_to_char(start_b)
        };
        let total_buf_bytes = snap.total_bytes();
        let initial_line_1based = if assets.and_then(|a| a.line_numbers).is_some() {
            snap.text.count_newlines(0, start_b) + 1
        } else {
            1
        };

        struct ChunkLayouter<'a> {
            palette: &'a BodyStylePalette,
            assets: Option<&'a WindowRenderAssets>,
            wrap_w: f32,
            char_w: f32,
            base_line_h: f32,
            base_ascent: f32,
            base_descent: f32,
            tab_w: f32,
            default_bg: Color,
            wrap_mode: LineWrapMode,
            base_row_hash: u64,
            total_buf_bytes: usize,
            active: ActiveVisualRow,
            lines: Vec<BodyVisualLine>,
            logical_lines: usize,
            total_visual_rows: usize,
            total_height_px: f32,
            max_width_px: f32,
            cur_logical_line: usize,
            row_has_content: bool,
            row_min_x: f32,
            skip_to_newline: bool,
            affix_idx: usize,
            last_invisible_emitted: Option<usize>,
            active_display_owner: Option<DisplayRunOwner>,
        }

        impl<'a> ChunkLayouter<'a> {
            fn commit_finished(&mut self, row: BodyVisualLine) {
                self.total_visual_rows += 1;
                self.total_height_px += row.height_px;
                if row.width_px > self.max_width_px {
                    self.max_width_px = row.width_px;
                }
                self.lines.push(row);
            }

            fn init_row_prefix(&mut self, byte_pos: usize, is_continuation: bool, is_virtual: bool) {
                self.row_min_x = 0.0;
                if let Some(a) = self.assets
                    && let Some(lnum) = a.line_numbers
                {
                    let gw = lnum.width_px.max(0.0);
                    let is_cur = !is_continuation
                        && !is_virtual
                        && self.cur_logical_line == lnum.current_line;
                    let gutter_style = if is_cur {
                        lnum.current_style
                    } else {
                        lnum.normal_style
                    };
                    if gw > 0.0 {
                        self.active.push_bg(
                            0.0,
                            gw,
                            gutter_style.bg,
                            self.default_bg,
                            self.base_line_h,
                        );
                        if !is_continuation && !is_virtual {
                            let disp_num = match lnum.mode {
                                2 | 3 if self.cur_logical_line != lnum.current_line => {
                                    self.cur_logical_line.abs_diff(lnum.current_line)
                                }
                                _ => self.cur_logical_line,
                            };
                            let text = disp_num.to_string();
                            let num_w: f32 = text
                                .chars()
                                .map(|c| {
                                    measure_char_advance(
                                        self.palette,
                                        self.assets,
                                        &gutter_style,
                                        c,
                                    )
                                })
                                .sum();
                            let pad_right = self.char_w;
                            let start_x = (gw - pad_right - num_w).max(0.0);
                            self.active.x = start_x;
                            for ch in text.chars() {
                                let adv = measure_char_advance(
                                    self.palette,
                                    self.assets,
                                    &gutter_style,
                                    ch,
                                );
                                self.active.emit_glyph(
                                    ch,
                                    0,
                                    adv,
                                    &gutter_style,
                                    self.palette,
                                    self.default_bg,
                                    false,
                                );
                            }
                        }
                        self.active.x = gw;
                        self.active.flush_bg_run(self.base_line_h);
                        self.row_min_x = gw;
                    }
                }
                if !is_virtual
                    && let Some(a) = self.assets
                {
                    let pref = if is_continuation {
                        a.find_wrap_prefix(byte_pos)
                    } else {
                        a.find_line_prefix(byte_pos)
                    };
                    if let Some(segs) = pref {
                        let base_st = self.palette.default_style;
                        self.emit_rich_segments_nonbreaking(segs, byte_pos, 0, &base_st);
                        self.row_min_x = self.active.x;
                    }
                }
            }

            #[allow(clippy::too_many_arguments)]
            fn finish_and_start_row(
                &mut self,
                byte_end: usize,
                char_end: usize,
                ends_at_newline: bool,
                next_wrapped: bool,
                next_is_virtual: bool,
                extend_style: Option<&BodyStyleEntry>,
                span_fp: u64,
            ) {
                if ends_at_newline {
                    self.logical_lines += 1;
                    self.cur_logical_line += 1;
                }
                let finished = std::mem::replace(
                    &mut self.active,
                    ActiveVisualRow::new(byte_end, char_end, next_wrapped, self.base_row_hash),
                )
                .finish(
                    byte_end,
                    char_end,
                    ends_at_newline,
                    self.wrap_w,
                    self.base_line_h,
                    self.base_ascent,
                    self.base_descent,
                    extend_style,
                    self.default_bg,
                );
                self.commit_finished(finished);
                self.active.style_fp ^= span_fp;
                self.row_has_content = false;
                self.init_row_prefix(byte_end, next_wrapped, next_is_virtual);
            }

            fn emit_rich_segments_nonbreaking(
                &mut self,
                segments: &[RichSegment],
                _byte_pos: usize,
                char_pos: usize,
                base_style: &BodyStyleEntry,
            ) {
                for seg in segments {
                    match seg {
                        RichSegment::Text { text, style } => {
                            let eff = style
                                .map_or(*base_style, |s| merge_body_style(*base_style, s));
                            for ch in text.chars() {
                                if ch == '\n' || ch == '\r' {
                                    continue;
                                }
                                let adv = measure_char_advance(self.palette, self.assets, &eff, ch);
                                if self.active.x + adv > self.wrap_w && self.active.x > self.row_min_x {
                                    break;
                                }
                                self.active.emit_glyph(
                                    ch,
                                    char_pos,
                                    adv,
                                    &eff,
                                    self.palette,
                                    self.default_bg,
                                    false,
                                );
                            }
                        }
                        RichSegment::Image(img) => {
                            self.active.emit_image(img, char_pos, base_style, self.default_bg, false);
                        }
                        RichSegment::Space { spec, style } => {
                            let eff = style
                                .map_or(*base_style, |s| merge_body_style(*base_style, s));
                            self.active.emit_space(
                                spec,
                                char_pos,
                                &eff,
                                self.palette,
                                self.assets,
                                None,
                                self.default_bg,
                                false,
                            );
                        }
                    }
                }
            }

            fn emit_rich_segments(
                &mut self,
                segments: &[RichSegment],
                byte_pos: usize,
                char_pos: usize,
                base_style: &BodyStyleEntry,
                record_first_anchor: bool,
                span_fp: u64,
            ) {
                let mut anchor_pending = record_first_anchor;
                let mut virtual_truncated = false;
                for seg in segments {
                    match seg {
                        RichSegment::Text { text, style } => {
                            let eff = style
                                .map_or(*base_style, |s| merge_body_style(*base_style, s));
                            for ch in text.chars() {
                                if ch == '\n' {
                                    virtual_truncated = false;
                                    self.finish_and_start_row(
                                        byte_pos,
                                        char_pos,
                                        false,
                                        false,
                                        true,
                                        Some(&eff),
                                        span_fp,
                                    );
                                    continue;
                                }
                                if virtual_truncated || ch == '\r' {
                                    continue;
                                }
                                self.row_has_content = true;
                                let adv = if ch == '\t' {
                                    let next_stop = ((self.active.x / self.tab_w).floor() + 1.0) * self.tab_w;
                                    (next_stop - self.active.x).max(self.char_w)
                                } else {
                                    measure_char_advance(self.palette, self.assets, &eff, ch)
                                };
                                if self.active.x + adv > self.wrap_w && self.active.x > self.row_min_x {
                                    if self.wrap_mode == LineWrapMode::Truncate {
                                        self.active.truncated = true;
                                        virtual_truncated = true;
                                        continue;
                                    }
                                    self.finish_and_start_row(
                                        byte_pos,
                                        char_pos,
                                        false,
                                        true,
                                        true,
                                        None,
                                        span_fp,
                                    );
                                    self.row_has_content = true;
                                }
                                let draw_ch = if ch == '\t' { ' ' } else { ch };
                                self.active.emit_glyph(
                                    draw_ch,
                                    char_pos,
                                    adv,
                                    &eff,
                                    self.palette,
                                    self.default_bg,
                                    anchor_pending,
                                );
                                anchor_pending = false;
                            }
                        }
                        RichSegment::Image(img) => {
                            if virtual_truncated {
                                continue;
                            }
                            self.row_has_content = true;
                            let total_w = (img.width + img.h_margin * 2.0).max(1.0);
                            if self.active.x + total_w > self.wrap_w
                                && self.active.x > self.row_min_x
                            {
                                if self.wrap_mode == LineWrapMode::Truncate {
                                    self.active.truncated = true;
                                    virtual_truncated = true;
                                    continue;
                                }
                                self.finish_and_start_row(
                                    byte_pos,
                                    char_pos,
                                    false,
                                    true,
                                    true,
                                    None,
                                    span_fp,
                                );
                                self.row_has_content = true;
                            }
                            self.active.emit_image(
                                img,
                                char_pos,
                                base_style,
                                self.default_bg,
                                anchor_pending,
                            );
                            anchor_pending = false;
                        }
                        RichSegment::Space { spec, style } => {
                            if virtual_truncated {
                                continue;
                            }
                            self.row_has_content = true;
                            let eff = style
                                .map_or(*base_style, |s| merge_body_style(*base_style, s));
                            self.active.emit_space(
                                spec,
                                char_pos,
                                &eff,
                                self.palette,
                                self.assets,
                                None,
                                self.default_bg,
                                anchor_pending,
                            );
                            anchor_pending = false;
                        }
                    }
                }
            }

            #[inline]
            fn emit_affixes_at(
                &mut self,
                byte_pos: usize,
                char_pos: usize,
                allow_phase0: bool,
                allow_other: bool,
                span_fp: u64,
            ) {
                let Some(a) = self.assets else {
                    return;
                };
                if self.affix_idx >= a.point_affixes.len() {
                    return;
                }
                let default_st = self.palette.default_style;
                while self.affix_idx < a.point_affixes.len() {
                    let aff = &a.point_affixes[self.affix_idx];
                    if aff.byte_pos < byte_pos {
                        self.affix_idx += 1;
                        continue;
                    }
                    if aff.byte_pos > byte_pos {
                        break;
                    }
                    let allowed = if aff.phase == 0 {
                        allow_phase0
                    } else {
                        allow_other
                    };
                    if !allowed {
                        if aff.phase == 0 && !allow_phase0 {
                            self.affix_idx += 1;
                            continue;
                        }
                        break;
                    }
                    self.affix_idx += 1;
                    self.emit_rich_segments(
                        &aff.segments,
                        byte_pos,
                        char_pos,
                        &default_st,
                        false,
                        span_fp,
                    );
                }
            }

            #[inline]
            fn advance_affix_past(&mut self, byte_pos: usize) {
                let Some(a) = self.assets else {
                    return;
                };
                while self.affix_idx < a.point_affixes.len()
                    && a.point_affixes[self.affix_idx].byte_pos < byte_pos
                {
                    self.affix_idx += 1;
                }
            }
        }

        let initial_affix_idx = assets.map_or(0, |a| {
            let mut idx = a.point_affixes.partition_point(|x| x.byte_pos < start_b);
            if start_b > 0 {
                while idx < a.point_affixes.len()
                    && a.point_affixes[idx].byte_pos == start_b
                    && a.point_affixes[idx].phase == 0
                {
                    idx += 1;
                }
            }
            idx
        });

        let mut layouter = ChunkLayouter {
            palette,
            assets,
            wrap_w,
            char_w,
            base_line_h,
            base_ascent,
            base_descent,
            tab_w,
            default_bg,
            wrap_mode: ctx.wrap_mode,
            base_row_hash,
            total_buf_bytes,
            active: ActiveVisualRow::new(start_b, start_char_0, false, base_row_hash),
            lines: Vec::new(),
            logical_lines: 0,
            total_visual_rows: 0,
            total_height_px: 0.0,
            max_width_px: 0.0,
            cur_logical_line: initial_line_1based,
            row_has_content: false,
            row_min_x: 0.0,
            skip_to_newline: false,
            affix_idx: initial_affix_idx,
            last_invisible_emitted: None,
            active_display_owner: None,
        };
        layouter.init_row_prefix(start_b, false, false);

        let mut buf_chars = 0usize;
        let mut last_byte = start_b;
        let mut last_char = start_char_0;
        let mut last_style = palette.default_style;

        for span in snap.span_scan(
            range,
            ctx.window_bits,
            PropDomainMask::DISPLAY_ALL.union(PropDomainMask::FONTIFIED),
            OvlDomainMask::RENDER_ALL,
        ) {
            let span_chars = span.char_end - span.char_start;
            buf_chars += span_chars;
            let span_start_b = span.byte_range.start().get();
            let span_end_b = span.byte_range.end().get();
            last_byte = span_end_b;
            last_char = span.char_end;

            scratch.overlay_faces_buf.clear();
            let mut winning_display_owner: Option<DisplayRunOwner> = None;
            for ov in &span.active_overlays {
                if ov.face_bits != 0 {
                    scratch.overlay_faces_buf.push(ov.face_bits);
                }
                if winning_display_owner.is_none() && ov.has_display && ov.display_bits != 0 {
                    winning_display_owner = Some(DisplayRunOwner::Overlay {
                        serial: ov.serial,
                        display_bits: ov.display_bits,
                    });
                }
            }
            if winning_display_owner.is_none() && span.prop_style.display_bits != 0 {
                winning_display_owner = Some(DisplayRunOwner::TextProp(span.prop_style.display_bits));
            }

            let fallback_byte_style = assets.and_then(|a| a.find_extra_byte_face(span_start_b));
            let mut style = palette.resolve_span_style_with_assets(
                span.prop_style.face_bits,
                &scratch.overlay_faces_buf,
                fallback_byte_style,
                assets,
            );
            last_style = style;

            let span_fp = span.prop_style.face_bits
                ^ span.prop_style.display_bits.rotate_left(13)
                ^ scratch
                    .overlay_faces_buf
                    .first()
                    .copied()
                    .unwrap_or(0)
                    .rotate_left(29);
            layouter.active.style_fp ^= span_fp;

            // 检查不可见性：若存在主线程基于 `buffer-invisibility-spec` 解析的精确规则则严格遵循；
            // 否则沿用轻量无资产快路径。
            let use_precise_invis = assets.is_some_and(|a| a.has_invisibility_rules);
            if !use_precise_invis {
                let invisible = span.prop_style.invisible
                    || span.active_overlays.iter().any(|ov| ov.invisible);
                if invisible {
                    layouter.active_display_owner = None;
                    if !layouter.skip_to_newline {
                        layouter.emit_affixes_at(
                            span_start_b,
                            span.char_start,
                            span_start_b > start_b,
                            true,
                            span_fp,
                        );
                    }
                    continue;
                }
            }

            // 检查是否命中替换型 `'display` 属性（图片、切片、(space :align-to ...)、替换字符串）
            let resolved_display = winning_display_owner
                .and_then(|owner| assets.and_then(|a| a.displays.get(&owner.display_bits())));
            match resolved_display {
                Some(ResolvedDisplayItem::Modifiers {
                    raise_factor,
                    height_factor,
                    space_width_factor: _,
                }) => {
                    layouter.active_display_owner = None;
                    if let Some(hf) = height_factor {
                        let (_, eff_asc, eff_lh) = effective_style_metrics(&style, palette);
                        let base_fs = if style.font_size > 0.0 {
                            style.font_size
                        } else {
                            palette.font_size
                        };
                        style.font_size = (base_fs * hf).max(6.0);
                        style.line_height = (eff_lh * hf).max(1.0);
                        style.ascent = (eff_asc * hf).max(1.0);
                    }
                    if let Some(rf) = raise_factor {
                        let (_, _, eff_lh) = effective_style_metrics(&style, palette);
                        style.raise_px += rf * eff_lh;
                    }
                }
                Some(replacement) => {
                    // 若起点处于精确不可见区间内，优先按不可见跳过
                    let hidden_by_invis = use_precise_invis
                        && assets.is_some_and(|a| a.find_invisible_range(span_start_b).is_some());
                    if !hidden_by_invis && !layouter.skip_to_newline {
                        layouter.emit_affixes_at(
                            span_start_b,
                            span.char_start,
                            span_start_b > start_b,
                            true,
                            span_fp,
                        );
                        if layouter.active_display_owner != winning_display_owner {
                            layouter.active_display_owner = winning_display_owner;
                            let first_ch = decode_one_char(span.bytes, 0, encoding)
                                .and_then(|(c, _)| char::from_u32(c));
                            match replacement {
                                ResolvedDisplayItem::Image(img) => {
                                    layouter.row_has_content = true;
                                    let total_w = (img.width + img.h_margin * 2.0).max(1.0);
                                    if layouter.active.x + total_w > layouter.wrap_w
                                        && layouter.active.x > layouter.row_min_x
                                    {
                                        if layouter.wrap_mode == LineWrapMode::Truncate {
                                            layouter.active.truncated = true;
                                            layouter.skip_to_newline = true;
                                        } else {
                                            layouter.finish_and_start_row(
                                                span_start_b,
                                                span.char_start,
                                                false,
                                                true,
                                                false,
                                                None,
                                                span_fp,
                                            );
                                            layouter.row_has_content = true;
                                        }
                                    }
                                    if !layouter.skip_to_newline {
                                        layouter.active.emit_image(
                                            img,
                                            span.char_start,
                                            &style,
                                            default_bg,
                                            true,
                                        );
                                    }
                                }
                                ResolvedDisplayItem::Space(spec) => {
                                    layouter.row_has_content = true;
                                    layouter.active.emit_space(
                                        spec,
                                        span.char_start,
                                        &style,
                                        palette,
                                        assets,
                                        first_ch,
                                        default_bg,
                                        true,
                                    );
                                }
                                ResolvedDisplayItem::String(segs) => {
                                    layouter.emit_rich_segments(
                                        segs,
                                        span_start_b,
                                        span.char_start,
                                        &style,
                                        true,
                                        span_fp,
                                    );
                                }
                                ResolvedDisplayItem::Empty => {
                                    let rel_c =
                                        span.char_start.saturating_sub(layouter.active.char_start)
                                            as u32;
                                    layouter.active.anchors.push((rel_c, layouter.active.x, 0.0));
                                }
                                ResolvedDisplayItem::Modifiers { .. } => unreachable!(),
                            }
                        }
                    }
                    // 计入被替换片段内的逻辑换行以保持行号统计准确
                    if assets.and_then(|a| a.line_numbers).is_some() {
                        let nls = memchr::memchr_iter(b'\n', span.bytes).count();
                        layouter.cur_logical_line += nls;
                    }
                    continue;
                }
                None => {
                    layouter.active_display_owner = None;
                }
            }

            let bytes = span.bytes;
            let mut local_b = 0usize;
            let mut cur_c = span.char_start;
            while local_b < bytes.len() {
                if layouter.skip_to_newline {
                    if let Some(nl) = memchr::memchr(b'\n', &bytes[local_b..]) {
                        let nl_b = span_start_b + local_b + nl + 1;
                        let nl_c = if encoding == TextEncoding::Unibyte
                            || bytes[local_b..local_b + nl + 1].is_ascii()
                        {
                            cur_c + nl + 1
                        } else {
                            let mut c_adv = 0usize;
                            let mut p = local_b;
                            let lim = local_b + nl + 1;
                            while p < lim {
                                let (_, clen) =
                                    decode_one_char(bytes, p, encoding).unwrap_or((0, 1));
                                p += clen.max(1);
                                c_adv += 1;
                            }
                            cur_c + c_adv
                        };
                        layouter.advance_affix_past(nl_b);
                        layouter.finish_and_start_row(
                            nl_b,
                            nl_c,
                            true,
                            false,
                            false,
                            Some(&style),
                            span_fp,
                        );
                        layouter.skip_to_newline = false;
                        local_b += nl + 1;
                        cur_c = nl_c;
                        continue;
                    } else {
                        layouter.advance_affix_past(span_end_b);
                        break;
                    }
                }

                let char_abs_b = span_start_b + local_b;

                // 精确不可见区间检查（先在区间起点触发 before/after affix，再输出可选省略号并跳过）
                if use_precise_invis
                    && let Some(a) = assets
                    && let Some((inv_idx, inv_rng)) = a.find_invisible_range(char_abs_b)
                {
                    if char_abs_b == inv_rng.start_byte {
                        layouter.emit_affixes_at(
                            char_abs_b,
                            cur_c,
                            char_abs_b > start_b,
                            true,
                            span_fp,
                        );
                    }
                    if layouter.last_invisible_emitted != Some(inv_idx) {
                        layouter.last_invisible_emitted = Some(inv_idx);
                        if let Some(ell) = inv_rng.ellipsis.as_deref() {
                            layouter.row_has_content = true;
                            for (ei, ech) in ell.chars().enumerate() {
                                let adv = measure_char_advance(palette, assets, &style, ech);
                                if layouter.active.x + adv > layouter.wrap_w
                                    && layouter.active.x > layouter.row_min_x
                                {
                                    if layouter.wrap_mode == LineWrapMode::Truncate {
                                        layouter.active.truncated = true;
                                        layouter.skip_to_newline = true;
                                        break;
                                    }
                                    layouter.finish_and_start_row(
                                        char_abs_b,
                                        cur_c,
                                        false,
                                        true,
                                        false,
                                        None,
                                        span_fp,
                                    );
                                    layouter.row_has_content = true;
                                }
                                layouter.active.emit_glyph(
                                    ech,
                                    cur_c,
                                    adv,
                                    &style,
                                    palette,
                                    default_bg,
                                    ei == 0,
                                );
                            }
                        }
                    }
                    let skip_until_local = (inv_rng.end_byte.min(span_end_b)) - span_start_b;
                    let mut p = local_b;
                    while p < skip_until_local {
                        let (c_code, clen) = decode_one_char(bytes, p, encoding).unwrap_or((0, 1));
                        if c_code == b'\n' as u32 {
                            layouter.cur_logical_line += 1;
                        }
                        p += clen.max(1);
                        cur_c += 1;
                    }
                    local_b = skip_until_local;
                    continue;
                }

                // 在绘制本字节前发射挂接在 `char_abs_b` 的 Overlay `after-string` / 零宽 / `before-string`
                layouter.emit_affixes_at(
                    char_abs_b,
                    cur_c,
                    char_abs_b > start_b,
                    true,
                    span_fp,
                );

                let (code, clen) = match decode_one_char(bytes, local_b, encoding) {
                    Some(pair) => pair,
                    None => break,
                };
                let next_b = char_abs_b + clen;
                let next_c = cur_c + 1;

                if code == b'\n' as u32 {
                    layouter.finish_and_start_row(
                        next_b,
                        next_c,
                        true,
                        false,
                        false,
                        Some(&style),
                        span_fp,
                    );
                    local_b += clen;
                    cur_c = next_c;
                    continue;
                }

                layouter.row_has_content = true;

                // 计算该字符（或控制符/原始字节转义）的总前进宽度
                if code == b'\t' as u32 {
                    let content_x = (layouter.active.x - layouter.row_min_x).max(0.0);
                    let next_stop = layouter.row_min_x + ((content_x / tab_w).floor() + 1.0) * tab_w;
                    let adv = (next_stop - layouter.active.x).max(char_w);
                    if layouter.active.x + adv > layouter.wrap_w
                        && layouter.active.x > layouter.row_min_x
                    {
                        if layouter.wrap_mode == LineWrapMode::Truncate {
                            layouter.active.truncated = true;
                            layouter.skip_to_newline = true;
                            local_b += clen;
                            cur_c = next_c;
                            continue;
                        }
                        layouter.finish_and_start_row(
                            char_abs_b,
                            cur_c,
                            false,
                            true,
                            false,
                            None,
                            span_fp,
                        );
                        layouter.row_has_content = true;
                    }
                    let content_x2 = (layouter.active.x - layouter.row_min_x).max(0.0);
                    let next_stop2 =
                        layouter.row_min_x + ((content_x2 / tab_w).floor() + 1.0) * tab_w;
                    let adv2 = (next_stop2 - layouter.active.x).max(char_w);
                    layouter.active.emit_glyph(
                        ' ',
                        cur_c,
                        adv2,
                        &style,
                        palette,
                        default_bg,
                        true,
                    );
                } else if let Some(raw_b) = is_raw_byte_code(code, encoding) {
                    let esc = [
                        '\\',
                        (b'0' + ((raw_b >> 6) & 7)) as char,
                        (b'0' + ((raw_b >> 3) & 7)) as char,
                        (b'0' + (raw_b & 7)) as char,
                    ];
                    let total_adv: f32 = esc
                        .iter()
                        .map(|&c| measure_char_advance(palette, assets, &style, c))
                        .sum();
                    if layouter.active.x + total_adv > layouter.wrap_w
                        && layouter.active.x > layouter.row_min_x
                    {
                        if layouter.wrap_mode == LineWrapMode::Truncate {
                            layouter.active.truncated = true;
                            layouter.skip_to_newline = true;
                            local_b += clen;
                            cur_c = next_c;
                            continue;
                        }
                        layouter.finish_and_start_row(
                            char_abs_b,
                            cur_c,
                            false,
                            true,
                            false,
                            None,
                            span_fp,
                        );
                        layouter.row_has_content = true;
                    }
                    for (ei, &ech) in esc.iter().enumerate() {
                        let a = measure_char_advance(palette, assets, &style, ech);
                        layouter.active.emit_glyph(
                            ech,
                            cur_c,
                            a,
                            &style,
                            palette,
                            default_bg,
                            ei == 0,
                        );
                    }
                } else if code < 0x20 || code == 0x7F {
                    let second = if code == 0x7F {
                        '?'
                    } else {
                        ((code as u8) + b'@') as char
                    };
                    let a0 = measure_char_advance(palette, assets, &style, '^');
                    let a1 = measure_char_advance(palette, assets, &style, second);
                    if layouter.active.x + a0 + a1 > layouter.wrap_w
                        && layouter.active.x > layouter.row_min_x
                    {
                        if layouter.wrap_mode == LineWrapMode::Truncate {
                            layouter.active.truncated = true;
                            layouter.skip_to_newline = true;
                            local_b += clen;
                            cur_c = next_c;
                            continue;
                        }
                        layouter.finish_and_start_row(
                            char_abs_b,
                            cur_c,
                            false,
                            true,
                            false,
                            None,
                            span_fp,
                        );
                        layouter.row_has_content = true;
                    }
                    layouter
                        .active
                        .emit_glyph('^', cur_c, a0, &style, palette, default_bg, true);
                    layouter.active.emit_glyph(
                        second,
                        cur_c,
                        a1,
                        &style,
                        palette,
                        default_bg,
                        false,
                    );
                } else {
                    let ch = char::from_u32(code).unwrap_or('\u{FFFD}');
                    let adv = measure_char_advance(palette, assets, &style, ch);
                    if layouter.active.x + adv > layouter.wrap_w
                        && layouter.active.x > layouter.row_min_x
                    {
                        if layouter.wrap_mode == LineWrapMode::Truncate {
                            layouter.active.truncated = true;
                            layouter.skip_to_newline = true;
                            local_b += clen;
                            cur_c = next_c;
                            continue;
                        }
                        layouter.finish_and_start_row(
                            char_abs_b,
                            cur_c,
                            false,
                            true,
                            false,
                            None,
                            span_fp,
                        );
                        layouter.row_has_content = true;
                    }
                    layouter
                        .active
                        .emit_glyph(ch, cur_c, adv, &style, palette, default_bg, true);
                }

                local_b += clen;
                cur_c = next_c;
            }
        }

        // 块尾发射边界 affix：
        // - phase 0（非空 overlay 的 after-string 结束于 end_b）归当前块发射；
        // - 若 end_b == total_buf_bytes（缓冲末尾 EOB），同步发射零宽 overlay 与 EOB before-string。
        if !layouter.skip_to_newline {
            let at_eob = end_b >= layouter.total_buf_bytes;
            layouter.emit_affixes_at(end_b, last_char, true, at_eob, 0);
        }

        if layouter.row_has_content || layouter.lines.is_empty() {
            layouter.logical_lines += 1;
            let finished = layouter.active.finish(
                last_byte.max(end_b),
                last_char,
                false,
                wrap_w,
                base_line_h,
                base_ascent,
                base_descent,
                Some(&last_style),
                default_bg,
            );
            layouter.total_visual_rows += 1;
            layouter.total_height_px += finished.height_px;
            if finished.width_px > layouter.max_width_px {
                layouter.max_width_px = finished.width_px;
            }
            layouter.lines.push(finished);
        }

        let block = Arc::new(SceneBlock {
            block_id: NEXT_SCENE_BLOCK_ID.fetch_add(1, Ordering::Relaxed),
            base_byte: start_b,
            base_char: start_char_0,
            buf_bytes: end_b - start_b,
            buf_chars,
            logical_lines: layouter.logical_lines,
            visual_rows: layouter.total_visual_rows,
            height_px: layouter.total_height_px,
            max_width_px: layouter.max_width_px,
            lines: layouter.lines,
        });
        let mut out = SmallVec::new();
        out.push(BlockSlot::Measured(block));
        MvStep::Ready(out)
    }
}

/// 窗口主文本区持久化增量物化视图类型。
pub type BodyView = SumTreeView<BodyBlockModel>;
/// 托管 [`BodyView`] 的传统单作业驱动槽。
pub type BodyViewSlot = MvSlot<BodyView>;
/// 面向 [`neomacs_inc::FocusView`] 的不可变 Rope-Spine 聚焦视图（保持持久化 `SumTree<BlockSlot>` 纯不可变）。
pub type BodyFocusView = TreeFocusView<BodyBlockModel>;
/// 托管 [`BodyFocusView`] 的新一代外侧区间停泊槽（实现 `ParkSlot`，直连 CML 三大策略解释器）。
pub type BodyParkSlot = MvParkSlot<BodyBlockModel>;

/// [`BodyView`] 专用几何查询扩展方法。
pub trait BodyViewExt {
    fn total_height_px(&self) -> f32;
    fn max_width_px(&self) -> f32;
    fn total_visual_rows(&self) -> usize;
    fn measured_block_count(&self) -> usize;
    fn unmeasured_block_count(&self) -> usize;
    /// $O(\log N)$ 按纵向像素偏移定位命中的叶子索引与前驱字节偏移（滚动条秒跳）。
    fn seek_y_px(&self, target_y_px: f32) -> Option<(usize, usize, f32)>;
}

impl BodyViewExt for BodyView {
    #[inline]
    fn total_height_px(&self) -> f32 {
        (self.tree.summary().height_milli_px as f32) / 1000.0
    }

    #[inline]
    fn max_width_px(&self) -> f32 {
        (self.tree.summary().max_width_milli_px as f32) / 1000.0
    }

    #[inline]
    fn total_visual_rows(&self) -> usize {
        self.tree.summary().visual_rows
    }

    #[inline]
    fn measured_block_count(&self) -> usize {
        self.tree.summary().measured_blocks
    }

    #[inline]
    fn unmeasured_block_count(&self) -> usize {
        self.tree.summary().unmeasured_blocks
    }

    fn seek_y_px(&self, target_y_px: f32) -> Option<(usize, usize, f32)> {
        let target = BodyHeightDim(px_to_milli(target_y_px));
        let (idx, prefix, _) = self.tree.seek(target, Bias::Right)?;
        Some((idx, prefix.buf_bytes, (prefix.height_milli_px as f32) / 1000.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neovm_core::Context;
    use neovm_core::buffer::{Buffer, BufferId};
    use neovm_core::mv::{MaterializedView, SyncStatus, TreeDemand};
    use neovm_core::mv_pool::{CancelToken, MvComputePool};
    use neovm_core::Value;
    use std::time::Duration;

    fn make_context_with_buffer(content: &str) -> (Context, BufferId) {
        let mut eval = Context::new(
            neovm_core::emacs_core::eval_hook_installers::install_eval_hooks(),
        );
        let id = eval.edit.buffers.create_buffer("*body-view-test*");
        let buf = eval.edit.buffers.get_mut(id).expect("buffer exists");
        buf.insert(content);
        (eval, id)
    }

    #[test]
    fn body_view_virtualizes_large_buffer_reuses_untouched_blocks_and_parallelizes_on_rayon() {
        // 1. 构造 64 KiB 多行文本（~32 个 2KiB 块），验证冷建 O(1) 懒虚拟化（仅 1 个 Unmeasured 占位叶）
        let line = "fn example_line(x: usize) -> usize { x + 1 }\n"; // 45 bytes
        let text = line.repeat(1500); // 67,500 bytes
        let (mut eval, buf_id) = make_context_with_buffer(&text);
        let snap1 = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();

        let pool = MvComputePool::with_threads(2);
        let ctx = BodyLayoutContext::default();
        let cancel = CancelToken::never();
        let mut view = BodyView::rebuild(&snap1, &ctx, &pool, &cancel).unwrap();
        assert_eq!(view.measured_block_count(), 0);
        assert_eq!(view.unmeasured_block_count(), 1);

        // 2. 仅填实前 16 KiB 视口（8 块 >= PAR_THRESHOLD_BLOCKS=4 走 Rayon 并行排版！）
        let vp = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(16 * 1024),
        ));
        assert_eq!(view.materialize(&snap1, &ctx, &vp, &pool, &cancel), MvStep::Ready(()));
        assert_eq!(view.measured_block_count(), 8);
        assert_eq!(view.unmeasured_block_count(), 1); // 后方 51 KiB 仍保持单个冷占位叶！
        assert!(view.total_visual_rows() > 300);

        // 记录第 2..8 块的不可变 block_id
        let ids_before: Vec<u64> = (2..8)
            .map(|i| view.tree.get(i).unwrap().measured_block().unwrap().block_id)
            .collect();

        // 3. 在第 0 块（字节 10）插入 12 字节（ABCD -> AFBCDE），通过 WAL 增量标脏并重新物化视口
        let (snap2, entries) = {
            let buf: &mut Buffer = eval.edit.buffers.get_mut(buf_id).unwrap();
            let l0 = buf.wal_lsn();
            buf.goto_emacs_byte_pos(EmacsBytePos::new(10));
            buf.insert("INSERTED_12!");
            let snap2 = buf.capture_snapshot();
            let entries = match buf.wal_slice_since(l0) {
                neovm_core::buffer::OwnedWalSlice::Incremental(v) => v,
                other => panic!("expected incremental WAL, got {other:?}"),
            };
            (snap2, entries)
        };
        assert_eq!(
            view.apply_wal(&snap2, &ctx, &entries),
            neovm_core::mv::WalApplyOutcome::Applied
        );
        assert_eq!(view.materialize(&snap2, &ctx, &vp, &pool, &cancel), MvStep::Ready(()));

        // 断言第 2..8 块 100% 沿用旧 Arc<SceneBlock>（block_id 零变化，未重排）！
        let ids_after: Vec<u64> = view
            .tree
            .iter()
            .filter_map(|slot| slot.measured_block().map(|b| b.block_id))
            .filter(|id| ids_before.contains(id))
            .collect();
        assert_eq!(ids_after, ids_before, "untouched blocks must reuse Arc<SceneBlock>");

        // 4. 验证 O(log N) seek_y_px 滚动条定位
        let mid_y = view.total_height_px() * 0.25;
        let (idx, byte_off, y_off) = view.seek_y_px(mid_y).expect("seek_y_px must hit");
        assert!(idx > 0 && byte_off > 0 && y_off <= mid_y);
    }

    #[test]
    fn body_view_emits_need_fontify_and_resumes_after_fontification() {
        let (mut eval, buf_id) = make_context_with_buffer(&"hello world line\n".repeat(40));
        let snap1 = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();
        let pool = MvComputePool::with_threads(2);
        let ctx = BodyLayoutContext {
            require_fontified: true,
            ..BodyLayoutContext::default()
        };
        let cancel = CancelToken::never();
        let mut view = BodyView::rebuild(&snap1, &ctx, &pool, &cancel).unwrap();
        let vp = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(snap1.total_bytes()),
        ));

        // 未着色时应立刻返回 NeedHostEffect(NeedFontify)
        let step = view.materialize(&snap1, &ctx, &vp, &pool, &cancel);
        assert!(matches!(step, MvStep::NeedHostEffect(HostEffectReq::NeedFontify(_))));

        // 主线程对整段着色后再同步，应一次性 Ready
        let fontified = Value::symbol("fontified");
        let snap2 = {
            let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
            buf.text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(snap1.total_bytes())),
                fontified,
                Value::T,
            );
            buf.capture_snapshot()
        };
        let mut slot = BodyViewSlot::new(snap2.lsn, ctx.clone(), view);
        let st = slot.sync(
            &snap2,
            snap2.lsn,
            &neovm_core::buffer::RingWal::new(),
            &ctx,
            &vp,
            &pool,
            Duration::ZERO,
        );
        assert_eq!(st, SyncStatus::UpToDate);
        assert_eq!(slot.committed().unmeasured_block_count(), 0);
        assert!(slot.committed().measured_block_count() >= 1);
    }

    // -----------------------------------------------------------------------
    // Phase C2 / Stage D2：真实 BodyView × ParkSlot × CML 三策略端到端验收（C7–C11）
    // -----------------------------------------------------------------------

    /// 确定性门栓（用于真实 `MvComputePool` Rayon 线程中精准复现预算超时停泊与接管）。
    #[derive(Default)]
    struct TestGate {
        state: std::sync::Mutex<bool>,
        cvar: std::sync::Condvar,
    }

    impl TestGate {
        fn new() -> Arc<Self> {
            Arc::new(Self::default())
        }

        fn open(&self) {
            let mut g = self.state.lock().unwrap();
            *g = true;
            self.cvar.notify_all();
        }

        fn wait(&self) {
            let mut g = self.state.lock().unwrap();
            while !*g {
                g = self.cvar.wait(g).unwrap();
            }
        }
    }

    /// 包装真实 `MvComputePool` 的门控执行器：对指定派发序号挂门栓，其余全速在 Rayon 池中并发运行。
    struct GatedMvExecutor {
        pool: MvComputePool,
        counter: std::sync::atomic::AtomicUsize,
        gated_indices: std::sync::Mutex<std::collections::HashMap<usize, Arc<TestGate>>>,
    }

    impl GatedMvExecutor {
        fn new(pool: MvComputePool) -> Self {
            Self {
                pool,
                counter: std::sync::atomic::AtomicUsize::new(0),
                gated_indices: std::sync::Mutex::new(std::collections::HashMap::new()),
            }
        }

        fn gate_dispatch(&self, dispatch_idx: usize, gate: Arc<TestGate>) {
            self.gated_indices.lock().unwrap().insert(dispatch_idx, gate);
        }
    }

    impl neomacs_inc::ChunkExecutor for GatedMvExecutor {
        fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
            let idx = self.counter.fetch_add(1, Ordering::AcqRel);
            let maybe_gate = self.gated_indices.lock().unwrap().get(&idx).cloned();
            self.pool.spawn_chunk(Box::new(move || {
                if let Some(gate) = maybe_gate {
                    gate.wait();
                }
                task();
            }));
        }
    }

    /// 暂停执行器：把任务暂存在队列中不运行，确保 `BudgetedFrameInterp` 确定性进入 CML 仲裁。
    #[derive(Default)]
    struct DeferredExecutor {
        tasks: std::sync::Mutex<Vec<Box<dyn FnOnce() + Send + 'static>>>,
    }

    impl neomacs_inc::ChunkExecutor for DeferredExecutor {
        fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
            self.tasks.lock().unwrap().push(task);
        }
    }

    #[test]
    fn body_view_c7_budgeted_park_then_immediate_takeover_zero_double_dispatch() {
        use neomacs_inc::{
            BudgetedFrameInterp, ImmediateInterp, Inc, IncError, IncSignal, ParkSlot, StabilizeRev,
            StepOps, SystemClock,
        };
        use neovm_core::tagged::watch::DepGuard;
        use std::time::Instant;

        let text = "fn c7_body_view_line(x: usize) -> usize { x + 1 }\n".repeat(160); // ~8 KiB
        let (eval, buf_id) = make_context_with_buffer(&text);
        let snap = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();
        let ctx = BodyLayoutContext::default();
        let demand = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(4096), // 精确 2 个 2048B 块
        ));

        let gate_block1 = TestGate::new();
        let exec = Arc::new(GatedMvExecutor::new(MvComputePool::with_threads(2)));
        exec.gate_dispatch(1, Arc::clone(&gate_block1));
        let clock = Arc::new(SystemClock);

        let mut park = BodyParkSlot::new(snap.clone(), snap.lsn, ctx.clone());

        // 1. BudgetedFrameInterp（15ms 预算）：块 0 在 Rayon 池算完入树，块 1 卡门栓超时停泊于 ParkSlot。
        let mut budgeted =
            BudgetedFrameInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
                StabilizeRev(1),
                Instant::now() + Duration::from_millis(15),
                exec.clone(),
                clock.clone(),
                None,
            );
        let c_b = Inc::<BudgetedFrameInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let snap_b = snap.clone();
        let ctx_b = ctx.clone();
        let frame_sig = budgeted.eval(c_b.focus_parked(&mut park, demand, move || {
            BodyFocusView::unmeasured_full(snap_b, snap.lsn, ctx_b)
        }));

        let block0_arc = match frame_sig {
            IncSignal::Degraded {
                value: Some(half),
                in_flight: true,
            } => {
                assert_eq!(half.view.measured_block_count(), 1, "块 0 应已合入半物化 BodyView");
                assert_eq!(half.view.unmeasured_block_count(), 1, "块 1 与尾部应仍未测");
                Arc::clone(half.view.tree.get(0).unwrap().measured_block().unwrap())
            }
            other => panic!("期望 Degraded(Some(half), in_flight=true)，实际: {other:?}"),
        };
        assert_eq!(park.in_flight_count(), 1);
        assert_eq!(park.total_dispatched(), 2);

        // 2. 延迟 20ms 放行块 1，立刻切 ImmediateInterp 接管在途块（验证跨解释器 ParkWakeRelay 无死锁 + 0 双发）。
        let gate_delayed = Arc::clone(&gate_block1);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            gate_delayed.open();
        });
        let mut immediate = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(2),
            exec,
            clock,
            None,
        );
        let c_i = Inc::<ImmediateInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let snap_i = snap.clone();
        let ctx_i = ctx.clone();
        let exact_sig = immediate.eval(c_i.focus_parked(&mut park, demand, move || {
            BodyFocusView::unmeasured_full(snap_i, snap.lsn, ctx_i)
        }));
        releaser.join().unwrap();

        match exact_sig {
            IncSignal::Ready(full) => {
                assert_eq!(full.view.measured_block_count(), 2);
                let kept_block0 = full.view.tree.get(0).unwrap().measured_block().unwrap();
                assert!(
                    Arc::ptr_eq(&block0_arc, kept_block0),
                    "已测块 0 必须零重排直接复用原 Arc<SceneBlock>"
                );
                assert_eq!(kept_block0.block_id, block0_arc.block_id);
                park.commit_focus_view(&full);
            }
            other => panic!("期望 Ready(full)，实际: {other:?}"),
        }
        assert_eq!(park.total_dispatched(), 2, "块 1 绝不得二次派发");
        assert_eq!(park.in_flight_count(), 0);
        assert_eq!(park.committed().measured_block_count(), 2);
    }

    #[test]
    fn body_view_c8_p0_upstream_watch_guard_dirty_beats_p3_budget_same_tick() {
        use neomacs_cml::WaitStatus;
        use neomacs_inc::{
            BudgetedFrameInterp, ConcClock, CondvarWakeNotifier, CoreExprExt, Inc, IncAbort,
            IncError, IncOps, IncSignal, NackReason, ParkSlot, StabilizeRev, StepOps,
        };
        use neovm_core::tagged::watch::{DepGuard, WatchSignal};
        use std::sync::atomic::AtomicU64;

        /// 确定性同拍竞争时钟：首次 `wait_until` 同时令时钟到达预算 deadline 且推脏上游 `WatchSignal`，
        /// 令 `P0 Critical` 与 `P3 Timer` 在 `neomacs_cml::EventSync` 同一拍同时就绪。
        struct SameTickWatchClock {
            now: AtomicU64,
            upstream_sig: WatchSignal,
        }
        impl ConcClock for SameTickWatchClock {
            type Time = u64;
            fn now(&self) -> u64 {
                self.now.load(Ordering::Acquire)
            }
            fn wait_until(
                &self,
                min_deadline: Option<u64>,
                _wake: &CondvarWakeNotifier,
            ) -> WaitStatus {
                if let Some(dl) = min_deadline {
                    self.now.store(dl, Ordering::Release);
                }
                self.upstream_sig.bump();
                WaitStatus::DeadlineElapsed
            }
        }

        let text = "fn c8_same_tick_contention(v: i32) -> i32 { v * 2 }\n".repeat(160);
        let (eval, buf_id) = make_context_with_buffer(&text);
        let snap = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();
        let ctx = BodyLayoutContext::default();
        let demand = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(4096),
        ));

        let upstream_sig = WatchSignal::new();
        let dep_guard = DepGuard::from_signal(upstream_sig.clone());
        let clock = Arc::new(SameTickWatchClock {
            now: AtomicU64::new(0),
            upstream_sig,
        });
        let exec = Arc::new(DeferredExecutor::default());

        let mut park = BodyParkSlot::new(snap.clone(), snap.lsn, ctx.clone())
            .with_dep_guard(dep_guard.clone());
        let mut budgeted = BudgetedFrameInterp::<
            DepGuard,
            HostEffectReq,
            IncError<()>,
            SameTickWatchClock,
        >::new(StabilizeRev(1), 10, exec, clock, None);
        let c = Inc::<
            BudgetedFrameInterp<DepGuard, HostEffectReq, IncError<()>, SameTickWatchClock>,
        >::NEW;

        let snap_lsn = snap.lsn;
        let park_ref = &mut park;
        let out = budgeted.eval(c.depend(dep_guard).bind(move |()| {
            c.focus_parked(park_ref, demand, move || {
                BodyFocusView::unmeasured_full(snap, snap_lsn, ctx)
            })
        }));

        assert_eq!(
            out,
            IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
            "P0 UpstreamDirty 与 P3 SyncBudget 同拍就绪时，P0 必须绝对击败 P3 取消后台"
        );
        assert_eq!(park.in_flight_count(), 0);
        assert_eq!(park.last_cancel_reason(), Some(NackReason::Cancelled));
        assert_eq!(
            budgeted.last_cml_chunk_nack(),
            Some(NackReason::LostChoice),
            "neomacs-cml 必须对落败的 ChunkReady 臂执行 with_nack(LostChoice)"
        );
    }

    #[test]
    fn body_view_c9_multi_round_need_fontify_retry_preserves_measured_chunks() {
        use neomacs_inc::{
            ImmediateInterp, Inc, IncAbort, IncError, IncSignal, ParkSlot, StabilizeRev, StepOps,
            SystemClock,
        };
        use neovm_core::tagged::watch::DepGuard;

        // 构造精确 4 KiB 文本（每行 64B，2048B 精确落在行首边界，覆盖 2 个 2048B 逻辑块）。
        let line = "(defun c9-fontify-round-line-0123456789abcdef0123456789abcdef0)\n";
        assert_eq!(line.len(), 64);
        let text = line.repeat(64); // 4096 bytes = 2 * 2048 bytes
        let (mut eval, buf_id) = make_context_with_buffer(&text);
        let snap1 = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();
        let total = snap1.total_bytes();
        assert!(total > 2048);

        let ctx = BodyLayoutContext {
            require_fontified: true,
            ..BodyLayoutContext::default()
        };
        let demand = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(total),
        ));
        let pool = Arc::new(MvComputePool::with_threads(2));
        let clock = Arc::new(SystemClock);
        let mut park = BodyParkSlot::new(snap1.clone(), snap1.lsn, ctx.clone());

        // Round 1：两块均未着色，外层 plan_focus 立即秒检 NeedFontify([0..2048))（零后台派发）。
        let mut imm1 = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(1),
            pool.clone(),
            clock.clone(),
            None,
        );
        let c1 = Inc::<ImmediateInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let s1 = snap1.clone();
        let ctx1 = ctx.clone();
        let r1 = imm1.eval(c1.focus_parked(&mut park, demand, move || {
            BodyFocusView::unmeasured_full(s1, snap1.lsn, ctx1)
        }));
        let range0 = match r1 {
            IncSignal::Abort(IncAbort::NeedHostEffect(HostEffectReq::NeedFontify(r))) => r,
            other => panic!("Round 1 期望 NeedFontify，实际: {other:?}"),
        };
        assert_eq!(range0.start().get(), 0);
        assert_eq!(park.total_dispatched(), 0, "外层 precheck 秒检不应启动后台线程");

        // 主线程仅给块 0 写入 fontified=t，并通过真实 WAL 增量推进停泊槽。
        let fontified = Value::symbol("fontified");
        let snap2 = {
            let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
            buf.text_props_put_property_in_emacs_byte_range(range0, fontified, Value::T);
            let snap2 = buf.capture_snapshot();
            let _ = buf
                .with_wal(|wal| park.sync_wal_snapshot(snap2.clone(), snap2.lsn, wal, ctx.clone()));
            snap2
        };

        // Round 2：先仅聚焦块 0 使其物化，再聚焦全视口触发块 1 的 NeedFontify（验证块 0 已保留不丢）。
        let demand0 = TreeDemand::ByteRange(range0);
        let mut imm2a = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(2),
            pool.clone(),
            clock.clone(),
            None,
        );
        let c2a = Inc::<ImmediateInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let s2a = snap2.clone();
        let ctx2a = ctx.clone();
        let r2a = imm2a.eval(c2a.focus_parked(&mut park, demand0, move || {
            BodyFocusView::unmeasured_full(s2a, snap2.lsn, ctx2a)
        }));
        assert!(matches!(r2a, IncSignal::Ready(_)));
        let block0_id = park
            .working_view()
            .unwrap()
            .view
            .tree
            .get(0)
            .unwrap()
            .measured_block()
            .unwrap()
            .block_id;

        let mut imm2b = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(3),
            pool.clone(),
            clock.clone(),
            None,
        );
        let c2b = Inc::<ImmediateInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let s2b = snap2.clone();
        let ctx2b = ctx.clone();
        let r2b = imm2b.eval(c2b.focus_parked(&mut park, demand, move || {
            BodyFocusView::unmeasured_full(s2b, snap2.lsn, ctx2b)
        }));
        let range1 = match r2b {
            IncSignal::Abort(IncAbort::NeedHostEffect(HostEffectReq::NeedFontify(r))) => r,
            other => panic!("Round 2b 期望块 1 触发 NeedFontify，实际: {other:?}"),
        };
        assert_eq!(range1.start().get(), range0.end().get());

        // 主线程给剩余未着色段（[range1.start..total)）补齐 fontified=t，同步 WAL（仅标脏块 1）。
        let snap3 = {
            let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
            let rest = EmacsByteRange::new(range1.start(), EmacsBytePos::new(total));
            buf.text_props_put_property_in_emacs_byte_range(rest, fontified, Value::T);
            let snap3 = buf.capture_snapshot();
            let _ = buf
                .with_wal(|wal| park.sync_wal_snapshot(snap3.clone(), snap3.lsn, wal, ctx.clone()));
            snap3
        };

        // Round 3：一次性 Ready，且块 0 保持原 block_id 零重排！
        let mut imm3 = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(4),
            pool,
            clock,
            None,
        );
        let c3 = Inc::<ImmediateInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let s3 = snap3.clone();
        let ctx3 = ctx.clone();
        let r3 = imm3.eval(c3.focus_parked(&mut park, demand, move || {
            BodyFocusView::unmeasured_full(s3, snap3.lsn, ctx3)
        }));
        match r3 {
            IncSignal::Ready(full) => {
                assert_eq!(full.view.unmeasured_block_count(), 0);
                assert_eq!(full.view.measured_block_count(), 2);
                assert_eq!(
                    full.view.tree.get(0).unwrap().measured_block().unwrap().block_id,
                    block0_id,
                    "多轮 NeedFontify 重试期间，已合并的块 0 必须保留原 block_id 不重算"
                );
            }
            other => panic!("Round 3 期望 Ready，实际: {other:?}"),
        }
    }

    #[test]
    fn body_view_c10_join_launches_both_windows_concurrently_and_degrades_half_materialized() {
        use neomacs_inc::{
            BudgetedFrameInterp, CoreOps, ImmediateInterp, Inc, IncError, IncSignal, ParkSlot,
            StabilizeRev, StepOps, SystemClock,
        };
        use neovm_core::tagged::watch::DepGuard;
        use std::time::Instant;

        let text_a = "window_a_code_line(alpha, beta, gamma) -> usize;\n".repeat(160);
        let text_b = "window_b_agent_shell_output: streaming chunk ok\n".repeat(160);
        let (mut eval, buf_a) = make_context_with_buffer(&text_a);
        let buf_b = eval.edit.buffers.create_buffer("*body-view-c10-b*");
        eval.edit.buffers.get_mut(buf_b).unwrap().insert(&text_b);

        let snap_a = eval.edit.buffers.get(buf_a).unwrap().capture_snapshot();
        let snap_b = eval.edit.buffers.get(buf_b).unwrap().capture_snapshot();
        let ctx_a = BodyLayoutContext {
            window_id: 1,
            ..BodyLayoutContext::default()
        };
        let ctx_b = BodyLayoutContext {
            window_id: 2,
            ..BodyLayoutContext::default()
        };
        let demand = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(4096), // 每窗 2 块，共 4 块
        ));

        // 派发序号 0/2（窗 A 块 0、窗 B 块 0）立即放行；1/3（两窗各自的块 1）卡住门栓。
        let gate_a1 = TestGate::new();
        let gate_b1 = TestGate::new();
        let exec = Arc::new(GatedMvExecutor::new(MvComputePool::with_threads(2)));
        exec.gate_dispatch(1, Arc::clone(&gate_a1));
        exec.gate_dispatch(3, Arc::clone(&gate_b1));
        let clock = Arc::new(SystemClock);

        let mut park_a = BodyParkSlot::new(snap_a.clone(), snap_a.lsn, ctx_a.clone());
        let mut park_b = BodyParkSlot::new(snap_b.clone(), snap_b.lsn, ctx_b.clone());

        // 1. BudgetedFrameInterp 20ms 预算：join 先令两窗独立块并发起飞，超时返回双半物化 Degraded！
        let mut budgeted =
            BudgetedFrameInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
                StabilizeRev(1),
                Instant::now() + Duration::from_millis(20),
                exec.clone(),
                clock.clone(),
                None,
            );
        let c_b = Inc::<BudgetedFrameInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let (sa1, sb1, ca1, cb1) = (snap_a.clone(), snap_b.clone(), ctx_a.clone(), ctx_b.clone());
        let sig = budgeted.eval(c_b.join(
            c_b.focus_parked(&mut park_a, demand, move || {
                BodyFocusView::unmeasured_full(sa1, snap_a.lsn, ca1)
            }),
            c_b.focus_parked(&mut park_b, demand, move || {
                BodyFocusView::unmeasured_full(sb1, snap_b.lsn, cb1)
            }),
        ));

        match sig {
            IncSignal::Degraded {
                value: Some((half_a, half_b)),
                in_flight: true,
            } => {
                assert_eq!(half_a.view.measured_block_count(), 1, "窗 A 块 0 应已合入");
                assert_eq!(half_b.view.measured_block_count(), 1, "窗 B 块 0 应已合入");
            }
            other => panic!("期望双窗半物化 Degraded，实际: {other:?}"),
        }
        assert_eq!(park_a.in_flight_count(), 1, "超时后窗 A 在途块不得被取消");
        assert_eq!(park_b.in_flight_count(), 1, "超时后窗 B 在途块不得被取消");
        assert_eq!(park_a.total_dispatched(), 2);
        assert_eq!(park_b.total_dispatched(), 2);

        // 2. 放行两窗门栓，ImmediateInterp 接管双窗零双发收敛。
        gate_a1.open();
        gate_b1.open();
        let mut imm = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(2),
            exec,
            clock,
            None,
        );
        let c_i = Inc::<ImmediateInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let snap_a_lsn = snap_a.lsn;
        let snap_b_lsn = snap_b.lsn;
        let sig2 = imm.eval(c_i.join(
            c_i.focus_parked(&mut park_a, demand, move || {
                BodyFocusView::unmeasured_full(snap_a, snap_a_lsn, ctx_a)
            }),
            c_i.focus_parked(&mut park_b, demand, move || {
                BodyFocusView::unmeasured_full(snap_b, snap_b_lsn, ctx_b)
            }),
        ));
        match sig2 {
            IncSignal::Ready((full_a, full_b)) => {
                assert_eq!(full_a.view.measured_block_count(), 2);
                assert_eq!(full_b.view.measured_block_count(), 2);
            }
            other => panic!("期望双窗 Ready，实际: {other:?}"),
        }
        assert_eq!(park_a.total_dispatched(), 2, "窗 A 绝不得双发");
        assert_eq!(park_b.total_dispatched(), 2, "窗 B 绝不得双发");
    }

    #[test]
    fn body_view_c11_viewport_switch_wal_splice_block_id_and_early_cutoff() {
        use neomacs_inc::{
            BudgetedFrameInterp, CoalescedBgInterp, FocusView, ImmediateInterp, Inc, IncAbort,
            IncError, IncSignal, NackReason, NeverCancel, ParkSlot, StabilizeRev, StepOps,
            SystemClock,
        };
        use neovm_core::mv::TreeChunkInput;
        use neovm_core::tagged::watch::DepGuard;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        // 构造 ~24 KiB 多行 Buffer（覆盖 12 个 2048B 块）。
        let line = "fn c11_rope_spine_block(idx: usize) -> usize { idx + 7 }\n"; // 57 bytes
        let text = line.repeat(430); // ~24,510 bytes
        let (mut eval, buf_id) = make_context_with_buffer(&text);
        let snap1 = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();
        let ctx = BodyLayoutContext::default();

        // --- 子场景 A：中途视口热切换（离屏块取消，重合块保留不双发，新增块派发） ---
        let gate_all = TestGate::new();
        let exec = Arc::new(GatedMvExecutor::new(MvComputePool::with_threads(2)));
        for idx in 0..4 {
            exec.gate_dispatch(idx, Arc::clone(&gate_all));
        }
        let clock = Arc::new(SystemClock);
        let mut park = BodyParkSlot::new(snap1.clone(), snap1.lsn, ctx.clone());

        let vp1 = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(8192), // 4 块: [0..2K), [2K..4K), [4K..6K), [6K..8K)
        ));
        let mut bud1 = BudgetedFrameInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(1),
            Instant::now() + Duration::from_millis(12),
            exec.clone(),
            clock.clone(),
            None,
        );
        let cb1 = Inc::<BudgetedFrameInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let s_a = snap1.clone();
        let c_a = ctx.clone();
        let r_vp1 = bud1.eval(cb1.focus_parked(&mut park, vp1, move || {
            BodyFocusView::unmeasured_full(s_a, snap1.lsn, c_a)
        }));
        assert!(matches!(r_vp1, IncSignal::Degraded { in_flight: true, .. }));
        assert_eq!(park.total_dispatched(), 4);
        assert_eq!(park.in_flight_count(), 4);

        // 热切换到新视口 [4096..12288)：[0..4096) 2 块必须精准取消，[4096..8192) 2 块保留不双发，新增 [8192..12288) 2 块！
        let vp2 = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(4096),
            EmacsBytePos::new(12288),
        ));
        gate_all.open();
        let mut imm_vp2 = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(2),
            exec.clone(),
            clock.clone(),
            None,
        );
        let ci2 = Inc::<ImmediateInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let s_b = snap1.clone();
        let c_b = ctx.clone();
        let r_vp2 = imm_vp2.eval(ci2.focus_parked(&mut park, vp2, move || {
            BodyFocusView::unmeasured_full(s_b, snap1.lsn, c_b)
        }));
        assert!(matches!(r_vp2, IncSignal::Ready(_)));
        assert_eq!(park.total_cancelled(), 2, "离屏旧块 [0..4096) 必须被精准取消 2 块");
        assert_eq!(
            park.total_dispatched(),
            6,
            "重合块 [4096..8192) 不得双发，总派发应为 4 + 2 = 6"
        );

        // --- 子场景 B：中段 WAL splice 保留未触碰块原 block_id + 块级 Early Cutoff ---
        let pool = Arc::new(MvComputePool::with_threads(2));
        let vp_head = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(16384),
        ));
        let mut imm_head = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(3),
            pool.clone(),
            clock.clone(),
            None,
        );
        let cih = Inc::<ImmediateInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let s_h = snap1.clone();
        let c_h = ctx.clone();
        let full_head = match imm_head.eval(cih.focus_parked(&mut park, vp_head, move || {
            BodyFocusView::unmeasured_full(s_h, snap1.lsn, c_h)
        })) {
            IncSignal::Ready(v) => v,
            other => panic!("期望 Ready，实际: {other:?}"),
        };
        assert_eq!(full_head.view.measured_block_count(), 8);

        let untouched_before: Vec<(u64, Arc<SceneBlock>)> = (2..8)
            .map(|i| {
                let b = Arc::clone(full_head.view.tree.get(i).unwrap().measured_block().unwrap());
                (b.block_id, b)
            })
            .collect();

        // 在第 0 块（字节 10）插入 12 字节并经 WAL 增量同步，验证第 2..8 块保留原 Arc 与 block_id！
        let snap2 = {
            let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
            buf.goto_emacs_byte_pos(EmacsBytePos::new(10));
            buf.insert("EDIT_HEAD12!");
            let snap2 = buf.capture_snapshot();
            let outcome = buf
                .with_wal(|wal| park.sync_wal_snapshot(snap2.clone(), snap2.lsn, wal, ctx.clone()));
            assert_eq!(outcome, neovm_core::mv::WalSyncOutcome::IncrementalSpliced);
            snap2
        };
        let mut imm_after_edit = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(4),
            pool.clone(),
            clock.clone(),
            None,
        );
        let cie = Inc::<ImmediateInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let s_e = snap2.clone();
        let c_e = ctx.clone();
        let edited_focus = match imm_after_edit.eval(cie.focus_parked(&mut park, vp_head, move || {
            BodyFocusView::unmeasured_full(s_e, snap2.lsn, c_e)
        })) {
            IncSignal::Ready(v) => v,
            other => panic!("编辑后期望 Ready，实际: {other:?}"),
        };
        let kept_ids_after: Vec<u64> = edited_focus
            .view
            .tree
            .iter()
            .filter_map(|slot| slot.measured_block().map(|b| b.block_id))
            .filter(|id| untouched_before.iter().any(|(old_id, _)| old_id == id))
            .collect();
        let expected_ids: Vec<u64> = untouched_before.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            kept_ids_after, expected_ids,
            "中段 WAL splice 后未触碰块必须 100% 沿用原 block_id"
        );

        // 对已测块执行等价内容重算并调用 merge_chunk：验证块级 Early Cutoff 保留原 Arc<SceneBlock>！
        let mut block_offset = 0usize;
        let mut target_idx = None;
        for (idx, slot) in edited_focus.view.tree.iter().enumerate() {
            if let Some(b) = slot.measured_block()
                && b.block_id == expected_ids[0]
            {
                target_idx = Some((idx, block_offset, block_offset + b.buf_bytes, Arc::clone(b)));
                break;
            }
            block_offset += slot.buf_bytes();
        }
        let (idx, lo, hi, old_arc) = target_idx.expect("must locate preserved measured block");
        let recomputed = BodyFocusView::compute_chunk(
            TreeChunkInput {
                lsn: edited_focus.lsn,
                snap: edited_focus.snap.clone(),
                ctx: edited_focus.ctx.clone(),
                range: EmacsByteRange::new(EmacsBytePos::new(lo), EmacsBytePos::new(hi)),
            },
            &NeverCancel,
        )
        .unwrap();
        let (after_cutoff, changed) = edited_focus.merge_chunk(recomputed);
        assert!(!changed, "语义等价块必须命中块级 Early Cutoff 返回 changed=false");
        assert_eq!(after_cutoff.version(), edited_focus.version());
        let kept_arc = after_cutoff.view.tree.get(idx).unwrap().measured_block().unwrap();
        assert!(
            Arc::ptr_eq(&old_arc, kept_arc),
            "命中块级 Early Cutoff 时必须保留原 Arc<SceneBlock>（原 block_id 不变）"
        );

        // --- 子场景 C：CoalescedBgInterp 遭 P1 UserInput 抢占立即让核取消离屏预热 ---
        let input_preempt = Arc::new(AtomicBool::new(true));
        let bg_exec = Arc::new(DeferredExecutor::default());
        let mut bg_park = BodyParkSlot::new(snap2.clone(), snap2.lsn, ctx.clone());
        let mut bg = CoalescedBgInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            StabilizeRev(5),
            None,
            input_preempt,
            bg_exec,
            clock,
            None,
        );
        let cbg = Inc::<CoalescedBgInterp<DepGuard, HostEffectReq, IncError<()>>>::NEW;
        let snap2_lsn = snap2.lsn;
        let snap2_total = snap2.total_bytes();
        let bg_res = bg.eval(cbg.focus_parked(
            &mut bg_park,
            TreeDemand::ByteRange(EmacsByteRange::new(
                EmacsBytePos::new(16384),
                EmacsBytePos::new(snap2_total),
            )),
            move || BodyFocusView::unmeasured_full(snap2, snap2_lsn, ctx),
        ));
        assert_eq!(
            bg_res,
            IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
            "CoalescedBgInterp 遇 P1 UserInput 抢占必须立即取消离屏后台预热"
        );
        assert_eq!(bg_park.in_flight_count(), 0);
    }

    #[test]
    fn body_view_transient_align_to_and_compact_separator() {
        // 构造类似 `cm/agent-shell-menu` 的中文多列 Transient 缓冲：
        // 行 0：1px 彩色分隔线（`__` 带 `(space :height (1))` + `:extend t` 背景）
        // 行 1/2：不同长度中英文首列 + `(space :align-to (240))` + 第二列 `v 粘贴图片`
        let text = "__\nn 新建（new） v 粘贴图片\ng 新建 Antigravity s 追加\n";
        let (mut eval, buf_id) = make_context_with_buffer(text);

        let sym_display = Value::symbol("display");
        let sym_face = Value::symbol("face");
        let sep_disp_val = Value::symbol("mock-sep-space");
        let align_disp_val = Value::symbol("mock-align-240");
        let sep_face_val = Value::symbol("mock-sep-face");

        let line1_start = "__\n".len();
        let line1_align_b = line1_start + "n 新建（new）".len();
        let line2_start = "__\nn 新建（new） v 粘贴图片\n".len();
        let line2_align_b = line2_start + "g 新建 Antigravity".len();

        let snap = {
            let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
            buf.text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(2)),
                sym_display,
                sep_disp_val,
            );
            buf.text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(3)),
                sym_face,
                sep_face_val,
            );
            buf.text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(
                    EmacsBytePos::new(line1_align_b),
                    EmacsBytePos::new(line1_align_b + 1),
                ),
                sym_display,
                align_disp_val,
            );
            buf.text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(
                    EmacsBytePos::new(line2_align_b),
                    EmacsBytePos::new(line2_align_b + 1),
                ),
                sym_display,
                align_disp_val,
            );
            buf.capture_snapshot()
        };

        let mut assets = WindowRenderAssets {
            semantic_hash: 0x1122_3344,
            ..WindowRenderAssets::default()
        };
        let sep_color = Color::from_pixel(0x0051_AFEF);
        assets.extra_faces.insert(
            sep_face_val.bits() as u64,
            BodyStyleEntry {
                bg: sep_color,
                has_bg: true,
                extend: true,
                ..BodyStyleEntry::default()
            },
        );
        assets.displays.insert(
            sep_disp_val.bits() as u64,
            ResolvedDisplayItem::Space(ResolvedSpaceSpec {
                width_px: Some(8.0),
                align_to_px: None,
                relative_width: None,
                height_px: Some(1.0),
                ascent_px: Some(1.0),
                zero_width_ok: false,
            }),
        );
        assets.displays.insert(
            align_disp_val.bits() as u64,
            ResolvedDisplayItem::Space(ResolvedSpaceSpec {
                width_px: None,
                align_to_px: Some(240.0),
                relative_width: None,
                height_px: None,
                ascent_px: None,
                zero_width_ok: true,
            }),
        );

        let ctx = BodyLayoutContext {
            text_area_width_px_bits: 640.0f32.to_bits(),
            assets: Some(Arc::new(assets)),
            ..BodyLayoutContext::default()
        };
        let mut scratch = BodyWorkerScratch::default();
        let step = BodyBlockModel::compute_chunk(
            &snap,
            &ctx,
            EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(snap.total_bytes())),
            &mut scratch,
        );
        let MvStep::Ready(slots) = step else {
            panic!("expected Ready");
        };
        let block = slots[0].measured_block().unwrap();
        assert_eq!(block.lines.len(), 3, "应产出分隔线 + 两行菜单");

        // 行 0：紧凑 1px 分隔线且背景延伸至整窗宽度 640px
        let sep_row = &block.lines[0];
        assert!(
            (sep_row.height_px - 1.0).abs() < 0.01,
            "Transient 分隔线应为 1px 高度，实际 {}",
            sep_row.height_px
        );
        let max_bg_right = sep_row
            .local_primitives
            .bg_quads
            .iter()
            .map(|q| q.bounds.right())
            .fold(0.0f32, f32::max);
        assert!(
            (max_bg_right - 640.0).abs() < 0.5,
            "带 :extend t 的分隔线背景应延伸到 wrap_w=640，实际 {max_bg_right}"
        );

        // 行 1 与行 2：第二列首字符 'v' 与 's' 均必须精确落在 x = 240.0px！
        let v_x = block.lines[1]
            .local_primitives
            .text_glyphs
            .iter()
            .find(|g| g.ch == 'v')
            .expect("行 1 应包含 'v'")
            .x;
        let s_x = block.lines[2]
            .local_primitives
            .text_glyphs
            .iter()
            .find(|g| g.ch == 's')
            .expect("行 2 应包含 's'")
            .x;
        assert!(
            (v_x - 240.0).abs() < 0.01 && (s_x - 240.0).abs() < 0.01,
            "Transient 第二列必须像素级对齐到 240.0px：v_x={v_x}, s_x={s_x}"
        );
    }

    #[test]
    fn body_view_contiguous_image_display_emits_once_and_expands_row_height() {
        let text = "before [IMG_PLACEHOLDER] after\n";
        let (mut eval, buf_id) = make_context_with_buffer(text);
        let sym_display = Value::symbol("display");
        let img_disp = Value::symbol("mock-img-display");
        let img_start = "before ".len();
        let img_end = img_start + "[IMG_PLACEHOLDER]".len();

        let snap = {
            let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
            buf.text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(EmacsBytePos::new(img_start), EmacsBytePos::new(img_end)),
                sym_display,
                img_disp,
            );
            buf.capture_snapshot()
        };

        let mut assets = WindowRenderAssets {
            semantic_hash: 0x2233_4455,
            ..WindowRenderAssets::default()
        };
        assets.displays.insert(
            img_disp.bits() as u64,
            ResolvedDisplayItem::Image(ResolvedImageRun {
                image_id: ImageId::new(77),
                source_rect: ImageSourceRect::FULL,
                width: 64.0,
                height: 48.0,
                ascent: 40.0,
                h_margin: 2.0,
                v_margin: 2.0,
                fallback_bg: Color::TRANSPARENT,
                presentation: ImageGlyphPresentation::Texture,
                animated: true,
            }),
        );

        let ctx = BodyLayoutContext {
            assets: Some(Arc::new(assets)),
            ..BodyLayoutContext::default()
        };
        let mut scratch = BodyWorkerScratch::default();
        let MvStep::Ready(slots) = BodyBlockModel::compute_chunk(
            &snap,
            &ctx,
            EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(snap.total_bytes())),
            &mut scratch,
        ) else {
            panic!("expected Ready");
        };
        let row = &slots[0].measured_block().unwrap().lines[0];
        assert_eq!(
            row.local_primitives.images.len(),
            1,
            "连续同 display 占位符区间必须合并发射单张图片"
        );
        assert_eq!(row.local_primitives.images[0].image_id, ImageId::new(77));
        assert!(
            row.height_px >= 52.0,
            "图片高度(48+2*2)应自动撑开整行高度，实际 {}",
            row.height_px
        );
        assert_eq!(row.animated_images.as_slice(), &[ImageId::new(77)]);
        // 后续文字 'a'（来自 " after"）应紧跟在图片(64 + 4 margin = 68)之后
        let after_a = row
            .local_primitives
            .text_glyphs
            .iter()
            .find(|g| g.ch == 'a')
            .expect("应保留图片后的 'after'");
        assert!(
            after_a.x >= 7.0 * 8.0 + 68.0,
            "图片后文本横坐标应越过图片宽，实际 {}",
            after_a.x
        );
    }

    #[test]
    fn body_view_zero_width_multiline_overlay_affix_and_invisible_ellipsis() {
        let text = "head hidden_body tail\n";
        let (eval, buf_id) = make_context_with_buffer(text);
        let snap = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();

        let hide_start = "head ".len();
        let hide_end = hide_start + "hidden_body".len();

        let mut assets = WindowRenderAssets {
            semantic_hash: 0x3344_5566,
            has_invisibility_rules: true,
            ..WindowRenderAssets::default()
        };
        // 零宽 overlay 在字节 0 处插入带换行的横幅（模拟 agent-shell 休眠提示条）
        assets.point_affixes.push(PointAffix {
            byte_pos: 0,
            phase: 1,
            segments: Arc::from(vec![RichSegment::Text {
                text: Box::from("BANNER\n"),
                style: None,
            }]),
        });
        // 折叠区间后跟 after-string
        assets.point_affixes.push(PointAffix {
            byte_pos: hide_end,
            phase: 0,
            segments: Arc::from(vec![RichSegment::Text {
                text: Box::from("[FOLDED]"),
                style: None,
            }]),
        });
        assets.invisible_ranges.push(InvisibleByteRange {
            start_byte: hide_start,
            end_byte: hide_end,
            ellipsis: Some(Box::from("...")),
        });

        let ctx = BodyLayoutContext {
            assets: Some(Arc::new(assets)),
            ..BodyLayoutContext::default()
        };
        let mut scratch = BodyWorkerScratch::default();
        let MvStep::Ready(slots) = BodyBlockModel::compute_chunk(
            &snap,
            &ctx,
            EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(snap.total_bytes())),
            &mut scratch,
        ) else {
            panic!("expected Ready");
        };
        let lines = &slots[0].measured_block().unwrap().lines;
        assert_eq!(lines.len(), 2, "多行 before-string 应切分为横幅行 + 正文行");
        let banner_str: String = lines[0]
            .local_primitives
            .text_glyphs
            .iter()
            .map(|g| g.ch)
            .collect();
        assert_eq!(banner_str, "BANNER");
        let body_str: String = lines[1]
            .local_primitives
            .text_glyphs
            .iter()
            .map(|g| g.ch)
            .collect();
        assert_eq!(body_str, "head...[FOLDED]tail");
    }

    #[test]
    fn body_view_line_numbers_and_line_wrap_prefixes() {
        let text = "abcdefghij\n12345\n";
        let (eval, buf_id) = make_context_with_buffer(text);
        let snap = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();

        let mut assets = WindowRenderAssets {
            semantic_hash: 0x4455_6677,
            line_numbers: Some(LineNumberConfig {
                mode: 1,
                width_px: 32.0,
                current_line: 2,
                normal_style: BodyStyleEntry::default(),
                current_style: BodyStyleEntry {
                    bold: true,
                    ..BodyStyleEntry::default()
                },
            }),
            ..WindowRenderAssets::default()
        };
        assets.line_prefixes.push(ByteRangeSegments {
            start_byte: 0,
            end_byte: snap.total_bytes(),
            segments: Arc::from(vec![RichSegment::Text {
                text: Box::from("> "),
                style: None,
            }]),
        });
        assets.wrap_prefixes.push(ByteRangeSegments {
            start_byte: 0,
            end_byte: snap.total_bytes(),
            segments: Arc::from(vec![RichSegment::Text {
                text: Box::from("| "),
                style: None,
            }]),
        });

        // 行宽 88px = 32(行号) + 16(前缀) + 40(5字符) -> 第一行 10 字符自动折成 2 行
        let ctx = BodyLayoutContext {
            text_area_width_px_bits: 88.0f32.to_bits(),
            assets: Some(Arc::new(assets)),
            ..BodyLayoutContext::default()
        };
        let mut scratch = BodyWorkerScratch::default();
        let MvStep::Ready(slots) = BodyBlockModel::compute_chunk(
            &snap,
            &ctx,
            EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(snap.total_bytes())),
            &mut scratch,
        ) else {
            panic!("expected Ready");
        };
        let lines = &slots[0].measured_block().unwrap().lines;
        assert_eq!(lines.len(), 3, "第 1 行折成 2 个视觉行 + 第 2 行 = 3 行");
        // 行 0 首字符 'a' 锚点必须位于 行号槽(32) + line-prefix(16) = 48px
        let (a_x, _) = lines[0].locate_rel_char_x(0, 8.0).unwrap();
        assert!((a_x - 48.0).abs() < 0.01, "正文首字符应在 x=48px，实际 {a_x}");
        // 行 1（续行）含 wrap-prefix '|'，且不含逻辑行号数字
        assert!(lines[1].wrapped);
        let row1_chars: String = lines[1]
            .local_primitives
            .text_glyphs
            .iter()
            .map(|g| g.ch)
            .collect();
        assert!(row1_chars.starts_with("|f"), "续行应带 wrap-prefix '| '，实际 {row1_chars}");
        // 行 2（第 2 行）行号为 '2' 且使用 current_style (overstrike=bold)
        let num2 = lines[2]
            .local_primitives
            .text_glyphs
            .iter()
            .find(|g| g.ch == '2' && g.x < 32.0)
            .expect("第 2 行行号槽应显示 '2'");
        assert!(num2.overstrike, "当前行行号应应用 current_style");
    }
}
