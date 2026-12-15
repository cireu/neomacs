//! 新一代 Layout 引擎第 1 层：文本源、强类型编码与 `stop_charpos` 事件地平线。
//!
//! 严格对齐 GNU Emacs `dispextern.h:275-372` 与 `xdisp.c:4330-4500`：
//! 1. 字符位置 `charpos` 与字节位置 `bytepos` 始终封装在 [`TextPos`] 中成对演进；
//! 2. 编码模式使用强类型 [`TextEncoding::{Multibyte, Unibyte}`]，彻底消灭 unibyte 误走 UTF-8 解码的游标错位；
//! 3. 属性/Overlay/显示替换/不可见折叠统一通过 [`PropertyHorizon`] 计算下一个事件地平线 `stop_charpos`，
//!    在无事件区间内热循环零查表高速扫描。

use neomacs_display_protocol::types::{Color, ImageId, XwidgetId};
use neovm_core::buffer::{Buffer, SharedRopeSnapshot};
use std::sync::Arc;

/// 缓冲区或字符串的显式文本编码模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextEncoding {
    /// Emacs 多字节 UTF-8 扩展编码（ASCII 1 字节，非 ASCII 按前导字节解码）。
    Multibyte,
    /// 单字节原始字节编码（严格 1 字节 = 1 字符，0x80..=0xFF 不按 UTF-8 解码）。
    Unibyte,
}

/// 字符位置与字节位置严格成对绑定（对应 GNU `struct text_pos`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextPos {
    pub charpos: usize,
    pub bytepos: usize,
}

impl TextPos {
    pub const ZERO: Self = Self {
        charpos: 0,
        bytepos: 0,
    };

    #[inline]
    pub const fn new(charpos: usize, bytepos: usize) -> Self {
        Self { charpos, bytepos }
    }

    #[inline]
    pub const fn advance(self, nchars: usize, nbytes: usize) -> Self {
        Self {
            charpos: self.charpos + nchars,
            bytepos: self.bytepos + nbytes,
        }
    }
}

/// 完整可恢复显示坐标（对应 GNU `struct display_pos`）。
///
/// 每行 `XdispRow` 的 `start` 与 `end` 均记录此坐标，允许 `try_window_id` 与
/// `try_window_reusing_current_matrix` 从任意行边界（即便处于 overlay string 或 dpvec 中途）无损续排。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DisplayPos {
    pub pos: TextPos,
    /// `>= 0` 表示位于当前位置的第几个 overlay string；`-1` 表示不在 overlay string 中。
    pub overlay_string_index: i32,
    /// overlay string 或 display 替换字符串内的偏移位置。
    pub string_pos: TextPos,
    /// `>= 0` 表示位于 display-vector / 控制字符转义序列中的索引；`-1` 表示不在 dpvec 中。
    pub dpvec_index: i32,
}

impl Default for DisplayPos {
    fn default() -> Self {
        Self::at_buffer(TextPos::ZERO)
    }
}

impl DisplayPos {
    #[inline]
    pub const fn at_buffer(pos: TextPos) -> Self {
        Self {
            pos,
            overlay_string_index: -1,
            string_pos: TextPos::ZERO,
            dpvec_index: -1,
        }
    }
}

/// 按 `TextEncoding` 解码当前字节位置的单个字符及其字节长度（单源真相，绝不撕裂）。
#[inline]
pub fn decode_one_char(bytes: &[u8], bytepos: usize, encoding: TextEncoding) -> Option<(u32, usize)> {
    let &b0 = bytes.get(bytepos)?;
    match encoding {
        TextEncoding::Unibyte => Some((b0 as u32, 1)),
        TextEncoding::Multibyte => {
            if b0 < 0x80 {
                return Some((b0 as u32, 1));
            }
            // 按 UTF-8 解码；遇到 Emacs 内部 raw-byte / 非法延续字节时安全退化为单字节 raw-byte（0x3FFF00 + b0），
            // 保证永不返回 len=0 导致死循环，也不吃掉有效后续字节。
            let rest = &bytes[bytepos..];
            if let Ok(s) = std::str::from_utf8(&rest[..rest.len().min(4)])
                && let Some(ch) = s.chars().next()
            {
                return Some((ch as u32, ch.len_utf8()));
            }
            // 精确检查 2/3/4 字节 UTF-8 前缀
            for len in [2usize, 3, 4] {
                if rest.len() >= len
                    && let Ok(s) = std::str::from_utf8(&rest[..len])
                    && let Some(ch) = s.chars().next()
                {
                    return Some((ch as u32, len));
                }
            }
            // 非法/原始字节：映射到 Emacs raw-byte 空间，严格推进 1 字节。
            Some((0x3F_FF00 + (b0 as u32), 1))
        }
    }
}

/// 判断字符码位是否为 Emacs 原始字节（0x3FFF80..=0x3FFFFF 或 Unibyte >= 0x80）。
#[inline]
pub const fn is_raw_byte_code(code: u32, encoding: TextEncoding) -> Option<u8> {
    match encoding {
        TextEncoding::Unibyte if code >= 0x80 && code <= 0xFF => Some(code as u8),
        TextEncoding::Multibyte if code >= 0x3F_FF80 && code <= 0x3F_FFFF => {
            Some((code - 0x3F_FF00) as u8)
        }
        _ => None,
    }
}

/// `SharedTextSnapshot` 的底层只读存储介质。
#[derive(Clone, Debug)]
enum SharedTextBacking {
    /// 紧凑字节切片（适用于单元测试、合成字符串或离线夹具）。
    Bytes(Arc<[u8]>),
    /// 永久锁定的 Chunked B+ Rope 持久化 CoW 快照（`O(1)` 递增 `Arc` 引用计数，0 字节文本拷贝）。
    Rope(SharedRopeSnapshot),
}

/// 跨线程零拷贝只读文本快照（由 Chunked Rope `Arc` 或不可变字节切片支撑）。
///
/// 布局工作线程持有此句柄期间，主线程的 Process Filter / Elisp 可以随时 CoW 修改原 Buffer，
/// 双方完全无锁、零撕裂。
#[derive(Clone, Debug)]
pub struct SharedTextSnapshot {
    backing: SharedTextBacking,
    encoding: TextEncoding,
    begv: TextPos,
    zv: TextPos,
    content_epoch: u64,
}

impl SharedTextSnapshot {
    /// 从字节切片构造（自动校验并计算精确 `char_len`）。
    pub fn from_bytes(bytes: Arc<[u8]>, encoding: TextEncoding, content_epoch: u64) -> Self {
        let total_chars = count_chars(&bytes, encoding);
        let zv = TextPos::new(total_chars, bytes.len());
        Self {
            backing: SharedTextBacking::Bytes(bytes),
            encoding,
            begv: TextPos::ZERO,
            zv,
            content_epoch,
        }
    }

    pub fn from_str(text: &str, content_epoch: u64) -> Self {
        let bytes: Arc<[u8]> = Arc::from(text.as_bytes());
        let zv = TextPos::new(text.chars().count(), bytes.len());
        Self {
            backing: SharedTextBacking::Bytes(bytes),
            encoding: TextEncoding::Multibyte,
            begv: TextPos::ZERO,
            zv,
            content_epoch,
        }
    }

    /// 从 Chunked B+ Rope 拍取 `O(1)` 零拷贝跨线程快照（仅递增根 `Arc` 引用计数）。
    #[inline]
    pub fn from_rope(
        rope: SharedRopeSnapshot,
        begv: TextPos,
        zv: TextPos,
        content_epoch: u64,
    ) -> Self {
        let encoding = if rope.is_multibyte() {
            TextEncoding::Multibyte
        } else {
            TextEncoding::Unibyte
        };
        Self {
            backing: SharedTextBacking::Rope(rope),
            encoding,
            begv,
            zv,
            content_epoch,
        }
    }

    /// 直接从活体 Emacs [`Buffer`] 拍取 `O(1)` 零拷贝快照（保留 narrowing 与 `modified_tick`）。
    pub fn from_buffer(buffer: &Buffer) -> Self {
        let rope = buffer.shared_rope_snapshot();
        let begv_byte = buffer.point_min_emacs_byte_pos().get();
        let zv_byte = buffer.point_max_emacs_byte_pos().get();
        let begv_char = buffer.point_min_char_pos().get();
        let zv_char = buffer.point_max_char_pos().get();
        let epoch = buffer.modified_tick().max(0) as u64;
        Self::from_rope(
            rope,
            TextPos::new(begv_char, begv_byte),
            TextPos::new(zv_char, zv_byte),
            epoch,
        )
    }

    /// 设置 narrowing 可访问边界 `[begv, zv]`。
    pub fn with_narrowing(mut self, begv: TextPos, zv: TextPos) -> Self {
        self.begv = begv;
        self.zv = zv;
        self
    }

    #[inline]
    pub fn encoding(&self) -> TextEncoding {
        self.encoding
    }

    #[inline]
    pub fn begv(&self) -> TextPos {
        self.begv
    }

    #[inline]
    pub fn zv(&self) -> TextPos {
        self.zv
    }

    #[inline]
    pub fn content_epoch(&self) -> u64 {
        self.content_epoch
    }

    #[inline]
    pub fn is_zero_copy_rope(&self) -> bool {
        matches!(self.backing, SharedTextBacking::Rope(_))
    }

    #[inline]
    pub fn decode_at(&self, pos: TextPos) -> Option<(u32, usize)> {
        if pos.bytepos >= self.zv.bytepos || pos.charpos >= self.zv.charpos {
            return None;
        }
        match &self.backing {
            SharedTextBacking::Bytes(bytes) => decode_one_char(bytes, pos.bytepos, self.encoding),
            SharedTextBacking::Rope(rope) => {
                let b0 = rope.byte_at(pos.bytepos)?;
                match self.encoding {
                    TextEncoding::Unibyte => Some((b0 as u32, 1)),
                    TextEncoding::Multibyte => {
                        if b0 < 0x80 {
                            return Some((b0 as u32, 1));
                        }
                        let mut small = Vec::with_capacity(4);
                        let end = (pos.bytepos + 4).min(self.zv.bytepos);
                        rope.copy_byte_range(pos.bytepos, end, &mut small);
                        decode_one_char(&small, 0, TextEncoding::Multibyte)
                    }
                }
            }
        }
    }

    /// 按字符位置查找对应的精确 `TextPos`（Unibyte O(1)，Rope Multibyte O(log N)）。
    pub fn text_pos_at_char(&self, target_charpos: usize) -> TextPos {
        let clamped = target_charpos.clamp(self.begv.charpos, self.zv.charpos);
        if self.encoding == TextEncoding::Unibyte {
            return TextPos::new(clamped, clamped);
        }
        match &self.backing {
            SharedTextBacking::Rope(rope) => TextPos::new(clamped, rope.char_to_byte(clamped)),
            SharedTextBacking::Bytes(bytes) => {
                let mut pos = self.begv;
                while pos.charpos < clamped && pos.bytepos < self.zv.bytepos {
                    if let Some((_, len)) = decode_one_char(bytes, pos.bytepos, self.encoding) {
                        pos = pos.advance(1, len);
                    } else {
                        break;
                    }
                }
                pos
            }
        }
    }

    /// 快速跳到当前行尾 `\n` 之后的下一逻辑行起点（尊重 `encoding` 与 `zv` 边界）。
    ///
    /// Rope 后端直接走 B+ 树 `O(log N)` 原生换行索引，绝不扫描中间字节。
    pub fn find_next_line_start(&self, from: TextPos) -> (TextPos, bool) {
        if from.bytepos >= self.zv.bytepos {
            return (self.zv, false);
        }
        match &self.backing {
            SharedTextBacking::Rope(rope) => {
                if let Some(nl_byte) = rope.next_newline(from.bytepos, self.zv.bytepos) {
                    let next_byte = (nl_byte + 1).min(self.zv.bytepos);
                    let next_char = match self.encoding {
                        TextEncoding::Unibyte => next_byte,
                        TextEncoding::Multibyte => rope.byte_to_char(next_byte),
                    };
                    (TextPos::new(next_char, next_byte), true)
                } else {
                    (self.zv, false)
                }
            }
            SharedTextBacking::Bytes(bytes) => {
                let slice = &bytes[from.bytepos..self.zv.bytepos];
                if let Some(nl_off) = memchr::memchr(b'\n', slice) {
                    let span_bytes = nl_off + 1;
                    let span_chars = match self.encoding {
                        TextEncoding::Unibyte => span_bytes,
                        TextEncoding::Multibyte => {
                            let prefix = &slice[..span_bytes];
                            if prefix.is_ascii() {
                                span_bytes
                            } else {
                                count_chars(prefix, TextEncoding::Multibyte)
                            }
                        }
                    };
                    (from.advance(span_chars, span_bytes), true)
                } else {
                    (self.zv, false)
                }
            }
        }
    }

    /// 向前查找包含 `from` 的逻辑行起点（尊重 `begv` 边界，Rope 走 `O(log N)` 原生索引）。
    pub fn find_line_start_before(&self, from: TextPos) -> TextPos {
        if from.bytepos <= self.begv.bytepos {
            return self.begv;
        }
        match &self.backing {
            SharedTextBacking::Rope(rope) => {
                if let Some(nl_byte) = rope.prev_newline(from.bytepos, self.begv.bytepos) {
                    let line_start_byte = nl_byte + 1;
                    let line_start_char = match self.encoding {
                        TextEncoding::Unibyte => line_start_byte,
                        TextEncoding::Multibyte => rope.byte_to_char(line_start_byte),
                    };
                    TextPos::new(line_start_char, line_start_byte)
                } else {
                    self.begv
                }
            }
            SharedTextBacking::Bytes(bytes) => {
                let slice = &bytes[self.begv.bytepos..from.bytepos];
                if let Some(nl_off) = memchr::memrchr(b'\n', slice) {
                    let line_start_byte = self.begv.bytepos + nl_off + 1;
                    let back_bytes = from.bytepos - line_start_byte;
                    let back_chars = match self.encoding {
                        TextEncoding::Unibyte => back_bytes,
                        TextEncoding::Multibyte => {
                            let tail = &bytes[line_start_byte..from.bytepos];
                            if tail.is_ascii() {
                                back_bytes
                            } else {
                                count_chars(tail, TextEncoding::Multibyte)
                            }
                        }
                    };
                    TextPos::new(from.charpos.saturating_sub(back_chars), line_start_byte)
                } else {
                    self.begv
                }
            }
        }
    }
}

fn count_chars(bytes: &[u8], encoding: TextEncoding) -> usize {
    if encoding == TextEncoding::Unibyte || bytes.is_ascii() {
        return bytes.len();
    }
    let mut i = 0;
    let mut chars = 0;
    while i < bytes.len() {
        if let Some((_, len)) = decode_one_char(bytes, i, TextEncoding::Multibyte) {
            i += len;
            chars += 1;
        } else {
            break;
        }
    }
    chars
}

// ============================================================================
// 显示属性与 Overlay 不可变快照（供纯 Rust DisplayIterator 零 Lisp 依赖消费）
// ============================================================================

/// 单段渲染样式（Face 解析结果，无 GC 句柄）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedStyle {
    pub face_id: u32,
    pub fg: Color,
    pub bg: Color,
    pub font_size: f32,
    pub char_width: f32,
    pub ascent: f32,
    pub descent: f32,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    pub box_border: Option<Color>,
    pub box_line_width: f32,
    pub extend: bool,
}

impl Default for ResolvedStyle {
    fn default() -> Self {
        Self {
            face_id: 0,
            fg: Color::BLACK,
            bg: Color::WHITE,
            font_size: 14.0,
            char_width: 8.0,
            ascent: 12.0,
            descent: 4.0,
            bold: false,
            italic: false,
            underline: false,
            box_border: None,
            box_line_width: 0.0,
            extend: false,
        }
    }
}

impl ResolvedStyle {
    #[inline]
    pub fn line_height(&self) -> f32 {
        (self.ascent + self.descent).max(1.0)
    }
}

/// 不可变 `display` 属性替换规范（覆盖 `customize` widget、图片、伸缩空白与字符串替换）。
#[derive(Clone, Debug, PartialEq)]
pub enum DisplaySpec {
    /// 用指定字符串替换原文本区间（如 widget 图标、button 标签、prettify-symbols）。
    ReplaceString {
        text: Arc<str>,
        style: Option<ResolvedStyle>,
    },
    /// 行内图片替换（如 telega 头像/贴纸、customize 图标）。
    Image {
        image_id: ImageId,
        width: f32,
        height: f32,
        ascent: f32,
    },
    /// 伸缩空白（对应 `(space :width ...)` 或 `(space :align-to ...)`）。
    Stretch {
        width: Option<f32>,
        align_to_x: Option<f32>,
        height: f32,
        ascent: f32,
    },
    /// 外部嵌入式控件。
    Xwidget {
        xwidget_id: XwidgetId,
        width: f32,
        height: f32,
    },
}

/// 已展平的不可变属性区间 `[start_char, end_char)`。
#[derive(Clone, Debug)]
pub struct PropertyRun {
    pub start_char: usize,
    pub end_char: usize,
    pub fontified: bool,
    pub style: Option<ResolvedStyle>,
    pub display: Option<DisplaySpec>,
    /// 不可见折叠标志（`Some(true)` 显示省略号 `...`，`Some(false)` 纯隐藏）。
    pub invisible_ellipsis: Option<bool>,
    pub line_prefix: Option<Arc<str>>,
    pub wrap_prefix: Option<Arc<str>>,
}

/// 已排序的不可变 Overlay 装饰记录（用于 `ewoc` 节点样式与 `customize` editable-field/button）。
#[derive(Clone, Debug)]
pub struct OverlayRecord {
    pub start_char: usize,
    pub end_char: usize,
    pub priority: i64,
    pub style: Option<ResolvedStyle>,
    pub before_string: Option<(Arc<str>, Option<ResolvedStyle>)>,
    pub after_string: Option<(Arc<str>, Option<ResolvedStyle>)>,
    pub invisible_ellipsis: Option<bool>,
    pub display: Option<DisplaySpec>,
}

/// 合并后的只读属性与 Overlay 视图，支持 $O(\log K)$ 事件地平线查询 `compute_stop_pos`。
#[derive(Clone, Debug, Default)]
pub struct DisplayPropertySnapshot {
    /// 按 `start_char` 升序排列的非重叠区间列表。
    pub runs: Arc<[PropertyRun]>,
    /// 按 `(start_char, -priority)` 排列的 Overlay 列表。
    pub overlays: Arc<[OverlayRecord]>,
    /// 是否启用 `fontification-functions` 按需着色暂停检查。
    pub fontification_enabled: bool,
}

impl DisplayPropertySnapshot {
    /// 查询覆盖 `charpos` 的属性区间。
    pub fn run_at(&self, charpos: usize) -> Option<&PropertyRun> {
        let idx = self
            .runs
            .partition_point(|r| r.end_char <= charpos);
        self.runs
            .get(idx)
            .filter(|r| r.start_char <= charpos && charpos < r.end_char)
    }

    /// 收集起点正好在 `charpos` 的 overlay `before-string`（按优先级升序/GNU 顺序）。
    pub fn before_strings_at(&self, charpos: usize) -> Vec<(Arc<str>, Option<ResolvedStyle>)> {
        let mut out = Vec::new();
        for ov in self.overlays.iter() {
            if ov.start_char == charpos
                && let Some(ref bs) = ov.before_string
            {
                out.push(bs.clone());
            }
        }
        out
    }

    /// 收集终点正好在 `charpos` 的 overlay `after-string`。
    pub fn after_strings_at(&self, charpos: usize) -> Vec<(Arc<str>, Option<ResolvedStyle>)> {
        let mut out = Vec::new();
        for ov in self.overlays.iter() {
            if ov.end_char == charpos
                && let Some(ref as_) = ov.after_string
            {
                out.push(as_.clone());
            }
        }
        out
    }

    /// 合并覆盖 `charpos` 的 text-property + 最高优先级 overlay 样式。
    pub fn effective_style_at(&self, charpos: usize, base: ResolvedStyle) -> ResolvedStyle {
        let mut style = self
            .run_at(charpos)
            .and_then(|r| r.style)
            .unwrap_or(base);
        let mut best_prio = i64::MIN;
        for ov in self.overlays.iter() {
            if ov.start_char <= charpos
                && charpos < ov.end_char
                && ov.priority >= best_prio
                && let Some(ov_style) = ov.style
            {
                best_prio = ov.priority;
                style = ov_style;
            }
        }
        style
    }

    /// 查询覆盖 `charpos` 的有效 `display` 替换及其结束字符位置（overlay 优先于 text-property）。
    pub fn effective_display_at(&self, charpos: usize) -> Option<(DisplaySpec, usize)> {
        let mut best_prio = i64::MIN;
        let mut ov_hit: Option<(DisplaySpec, usize)> = None;
        for ov in self.overlays.iter() {
            if ov.start_char <= charpos
                && charpos < ov.end_char
                && ov.priority >= best_prio
                && let Some(ref spec) = ov.display
            {
                best_prio = ov.priority;
                ov_hit = Some((spec.clone(), ov.end_char));
            }
        }
        if ov_hit.is_some() {
            return ov_hit;
        }
        self.run_at(charpos)
            .and_then(|r| r.display.as_ref().map(|d| (d.clone(), r.end_char)))
    }

    /// 查询覆盖 `charpos` 的不可见区间（返回 `(end_char, show_ellipsis)`）。
    pub fn invisible_at(&self, charpos: usize) -> Option<(usize, bool)> {
        for ov in self.overlays.iter() {
            if ov.start_char <= charpos
                && charpos < ov.end_char
                && let Some(ellipsis) = ov.invisible_ellipsis
            {
                return Some((ov.end_char, ellipsis));
            }
        }
        self.run_at(charpos)
            .and_then(|r| r.invisible_ellipsis.map(|el| (r.end_char, el)))
    }

    /// 对应 GNU `compute_stop_pos(it)`：返回严格大于 `charpos` 且不超过 `end_charpos` 的最近事件地平线。
    pub fn next_stop_after(&self, charpos: usize, end_charpos: usize) -> usize {
        let mut stop = end_charpos;

        // 1. PropertyRun 边界（二分查找，O(log R)）
        let idx = self.runs.partition_point(|r| r.end_char <= charpos);
        if let Some(run) = self.runs.get(idx) {
            if run.start_char > charpos {
                stop = stop.min(run.start_char);
            } else {
                stop = stop.min(run.end_char);
            }
        }

        // 2. Overlay 边界（起点与终点）
        for ov in self.overlays.iter() {
            if ov.start_char > charpos {
                stop = stop.min(ov.start_char);
            }
            if ov.end_char > charpos {
                stop = stop.min(ov.end_char);
            }
        }

        stop.max(charpos + 1).min(end_charpos)
    }
}
