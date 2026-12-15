//! 新一代 Layout 引擎第 2 层：GNU `struct it` 显示迭代器与零分配运动模拟。
//!
//! 忠实映射 GNU Emacs `dispextern.h:2430-2935` 与 `xdisp.c:4132-11550`：
//! 1. **值对象可克隆**：`DisplayIterator` 整体 `#[derive(Clone)]`，支撑 `word-wrap` 回退
//!    (`SAVE_IT`/`RESTORE_IT`) 与行高试探，零全局静态状态；
//! 2. **7 种数据源 + 8 层 `SourceStack`**：`Buffer` / `String` / `DisplayVector` / `CString` /
//!    `Image` / `Stretch` / `Xwidget`，`push_it`/`pop_it` 精确保存并恢复上下文；
//! 3. **非重入着色暂停**：遇到 `fontified == nil` 时返回 [`StepStatus::NeedFontify`]，绝不持锁回调 Lisp；
//! 4. **一套迭代器通吃排版与查询**：[`move_it_in_display_line_to`] / [`move_it_to`] /
//!    [`move_it_by_lines`] / [`move_it_vertically`] 全程 $O(1)$ 内存、零 `GlyphRow` 分配、严格单调推进。

use super::text_source::{
    DisplayPos, DisplayPropertySnapshot, DisplaySpec, ResolvedStyle, SharedTextSnapshot,
    TextEncoding, TextPos, decode_one_char, is_raw_byte_code,
};
use neomacs_display_protocol::types::{ImageId, XwidgetId};
use std::sync::Arc;

/// 固定深度嵌套栈上限（GNU `IT_STACK_SIZE = 5`，放宽到 8 以容忍多重 widget/overlay/prefix 嵌套）。
const IT_STACK_CAPACITY: usize = 8;

/// 7 种显示数据源（对应 GNU `enum it_method`）。
#[derive(Clone, Debug, PartialEq)]
pub enum ItMethod {
    Buffer,
    DisplayVector {
        chars: [char; 16],
        len: u8,
        index: u8,
        /// 耗尽后底层缓冲区要跳过的字节与字符数。
        underlying_chars: usize,
        underlying_bytes: usize,
        saved_style: ResolvedStyle,
    },
    String {
        text: Arc<str>,
        pos: TextPos,
        /// `>= 0` 表示位于 overlay string 序列下标。
        overlay_index: i32,
        /// 从 Buffer 进入 display 替换时，弹出后应跳到的 Buffer 目标字符位置。
        resume_buffer_charpos: Option<usize>,
    },
    Image {
        image_id: ImageId,
        width: f32,
        height: f32,
        ascent: f32,
        emitted: bool,
        resume_buffer_charpos: Option<usize>,
    },
    Stretch {
        width: Option<f32>,
        align_to_x: Option<f32>,
        height: f32,
        ascent: f32,
        emitted: bool,
        resume_buffer_charpos: Option<usize>,
    },
    Xwidget {
        xwidget_id: XwidgetId,
        width: f32,
        height: f32,
        emitted: bool,
        resume_buffer_charpos: Option<usize>,
    },
}

/// 压入 `SourceStack` 的父层帧（对应 GNU `struct it_stack_entry`）。
#[derive(Clone, Debug)]
struct StackFrame {
    method: ItMethod,
    pos: TextPos,
    stop_charpos: usize,
    style: ResolvedStyle,
}

/// 折行与截断策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineWrapMode {
    WindowWrap,
    WordWrap,
    Truncate,
}

/// 当前产出的逻辑显示元素（`get_next_element` 的结构化输出）。
#[derive(Clone, Debug, PartialEq)]
pub enum DisplayElement {
    /// 普通字符或转义字符。
    Char {
        ch: char,
        charpos: Option<usize>,
        style: ResolvedStyle,
        /// 在多字符转义（如 `^A` / `\345`）中标记是否属于非首字形。
        from_dpvec: bool,
        /// 底层消费步长（仅对 `ItMethod::Buffer` 有效）。
        byte_len: usize,
    },
    /// TAB 伸缩空白。
    Tab {
        charpos: Option<usize>,
        style: ResolvedStyle,
    },
    /// 行内图片。
    Image {
        image_id: ImageId,
        charpos: Option<usize>,
        width: f32,
        height: f32,
        ascent: f32,
        style: ResolvedStyle,
    },
    /// 显式伸缩空白（`(space :width ... / :align-to ...)`）。
    Stretch {
        charpos: Option<usize>,
        width: f32,
        height: f32,
        ascent: f32,
        style: ResolvedStyle,
    },
    /// 外部嵌入式控件。
    Xwidget {
        xwidget_id: XwidgetId,
        charpos: Option<usize>,
        width: f32,
        height: f32,
        style: ResolvedStyle,
    },
}

/// `get_next_element` 的三态返回值（包含非重入 `NeedFontify` 暂停）。
#[derive(Clone, Debug, PartialEq)]
pub enum StepStatus {
    /// 产出下一个显示元素。
    Element(DisplayElement),
    /// 抵达逻辑末尾（EOB / ZV）。
    EndOfBuffer,
    /// 可见位置尚未着色：向调度层请求执行 `fontification-functions`（不重入 Lisp）。
    NeedFontify { charpos: usize },
}

/// 单行模拟运动结果（对应 GNU `enum move_it_result`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveLineResult {
    PosMatchOrZv,
    XReached,
    NewlineOrCr,
    LineTruncated,
    LineContinued,
    NeedFontify(usize),
}

/// `move_it_to` 停止条件位掩码（对应 GNU `MOVE_TO_*`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoveToMask(u8);

impl MoveToMask {
    pub const POS: Self = Self(1 << 0);
    pub const X: Self = Self(1 << 1);
    pub const Y: Self = Self(1 << 2);
    pub const VPOS: Self = Self(1 << 3);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) != 0
    }
}

/// 字符宽度度量回调抽象（允许生产态接 `FontMetricsService`、单测态用零依赖确定性度量）。
pub trait GlyphMeasurer {
    /// 返回 `(pixel_width, ascent, descent)`。
    fn measure_char(&self, ch: char, style: &ResolvedStyle) -> (f32, f32, f32);
}

/// 默认等宽 + CJK 双宽确定性度量器（离线单测与快速模拟用）。
#[derive(Clone, Copy, Debug, Default)]
pub struct MonospaceMeasurer;

impl GlyphMeasurer for MonospaceMeasurer {
    #[inline]
    fn measure_char(&self, ch: char, style: &ResolvedStyle) -> (f32, f32, f32) {
        let cols = if is_wide_cjk(ch) { 2.0 } else { 1.0 };
        (style.char_width * cols, style.ascent, style.descent)
    }
}

#[inline]
fn is_wide_cjk(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x1100..=0x115F
            | 0x2E80..=0x303E
            | 0x3041..=0x33FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE6F
            | 0xFF01..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x20000..=0x2FFFD
    )
}

/// 窗口级布局配置参数（不可变值对象，供 `DisplayIterator` 读取）。
#[derive(Clone, Debug)]
pub struct WindowLayoutParams {
    pub text_area_width: f32,
    pub text_area_height: f32,
    pub first_visible_x: f32,
    pub tab_width: usize,
    pub line_wrap: LineWrapMode,
    pub default_style: ResolvedStyle,
    pub show_line_numbers: bool,
    pub extra_line_spacing: f32,
}

impl Default for WindowLayoutParams {
    fn default() -> Self {
        Self {
            text_area_width: 640.0,
            text_area_height: 480.0,
            first_visible_x: 0.0,
            tab_width: 8,
            line_wrap: LineWrapMode::WindowWrap,
            default_style: ResolvedStyle::default(),
            show_line_numbers: false,
            extra_line_spacing: 0.0,
        }
    }
}

/// 新一代核心显示迭代器（对应 GNU `struct it`）。
///
/// 完全无 `&mut Context`、无全局静态变量，可任意 `Clone` 与在后台线程并发执行。
#[derive(Clone, Debug)]
pub struct DisplayIterator {
    pub text: SharedTextSnapshot,
    pub props: DisplayPropertySnapshot,
    pub params: WindowLayoutParams,

    pub method: ItMethod,
    pub pos: TextPos,
    pub stop_charpos: usize,
    pub style: ResolvedStyle,

    stack: Vec<StackFrame>,
    /// 待在当前 Buffer 位置依次排出的 overlay string 队列。
    pending_overlay_strings: Vec<(Arc<str>, Option<ResolvedStyle>, i32)>,
    /// 记录已处理过 `before-string` / `after-string` 的位置，防止同一位置重复入栈导致死循环。
    last_overlay_handled_pos: Option<usize>,

    // ---- 当前视觉行几何累加状态 ----
    pub current_x: f32,
    pub current_y: f32,
    pub vpos: usize,
    pub hpos: usize,
    pub max_ascent: f32,
    pub max_descent: f32,
    pub continuation_lines_width: f32,
}

impl DisplayIterator {
    /// 从给定缓冲区 `TextPos` 初始化迭代器（对应 GNU `init_iterator`）。
    pub fn new(
        text: SharedTextSnapshot,
        props: DisplayPropertySnapshot,
        params: WindowLayoutParams,
        start: TextPos,
    ) -> Self {
        let base_style = params.default_style;
        Self {
            text,
            props,
            params,
            method: ItMethod::Buffer,
            pos: start,
            // 令 stop_charpos == start.charpos，强制首个字符触发 `handle_stop` 装载初始 face/overlay。
            stop_charpos: start.charpos,
            style: base_style,
            stack: Vec::with_capacity(IT_STACK_CAPACITY),
            pending_overlay_strings: Vec::new(),
            last_overlay_handled_pos: None,
            current_x: 0.0,
            current_y: 0.0,
            vpos: 0,
            hpos: 0,
            max_ascent: base_style.ascent,
            max_descent: base_style.descent,
            continuation_lines_width: 0.0,
        }
    }

    /// 导出当前完整可恢复显示坐标（`struct display_pos`）。
    pub fn display_pos(&self) -> DisplayPos {
        match &self.method {
            ItMethod::Buffer => DisplayPos::at_buffer(self.pos),
            ItMethod::DisplayVector { index, .. } => DisplayPos {
                pos: self.buffer_pos(),
                overlay_string_index: -1,
                string_pos: TextPos::ZERO,
                dpvec_index: *index as i32,
            },
            ItMethod::String {
                pos, overlay_index, ..
            } => DisplayPos {
                pos: self.buffer_pos(),
                overlay_string_index: *overlay_index,
                string_pos: *pos,
                dpvec_index: -1,
            },
            ItMethod::Image { .. } | ItMethod::Stretch { .. } | ItMethod::Xwidget { .. } => {
                DisplayPos::at_buffer(self.buffer_pos())
            }
        }
    }

    /// 获取最底层 Buffer 位置（即使当前在 overlay string / display 替换内）。
    pub fn buffer_pos(&self) -> TextPos {
        if matches!(self.method, ItMethod::Buffer) {
            return self.pos;
        }
        for frame in &self.stack {
            if matches!(frame.method, ItMethod::Buffer) {
                return frame.pos;
            }
        }
        self.pos
    }

    /// 重置视觉行局部几何（每条新视觉行起点调用）。
    #[inline]
    pub fn begin_visual_line(&mut self) {
        self.current_x = 0.0;
        self.hpos = 0;
        self.max_ascent = self.params.default_style.ascent;
        self.max_descent = self.params.default_style.descent;
    }

    #[inline]
    pub fn current_line_height(&self) -> f32 {
        (self.max_ascent + self.max_descent + self.params.extra_line_spacing).max(1.0)
    }

    #[inline]
    pub fn last_visible_x(&self) -> f32 {
        self.params.first_visible_x + self.params.text_area_width
    }

    fn push_source(&mut self, next_method: ItMethod, next_style: ResolvedStyle) {
        if self.stack.len() < IT_STACK_CAPACITY {
            let saved = StackFrame {
                method: std::mem::replace(&mut self.method, next_method),
                pos: self.pos,
                stop_charpos: self.stop_charpos,
                style: self.style,
            };
            self.stack.push(saved);
            self.style = next_style;
        }
    }

    fn pop_source(&mut self, resume_buffer_charpos: Option<usize>) -> bool {
        if let Some(frame) = self.stack.pop() {
            self.method = frame.method;
            self.pos = frame.pos;
            self.stop_charpos = frame.stop_charpos;
            self.style = frame.style;
            if let Some(target_char) = resume_buffer_charpos
                && matches!(self.method, ItMethod::Buffer)
                && target_char > self.pos.charpos
            {
                self.pos = self.text.text_pos_at_char(target_char);
                self.stop_charpos = self.pos.charpos;
                self.last_overlay_handled_pos = None;
            }
            true
        } else {
            false
        }
    }

    /// 排空下一个待处理的 overlay string，或回到父源。
    fn pop_or_next_overlay(&mut self, resume_buffer_charpos: Option<usize>) -> bool {
        if let Some((text, style_opt, ov_idx)) = self.pending_overlay_strings.pop() {
            let style = style_opt.unwrap_or(self.style);
            self.method = ItMethod::String {
                text,
                pos: TextPos::ZERO,
                overlay_index: ov_idx,
                resume_buffer_charpos,
            };
            self.style = style;
            return true;
        }
        self.pop_source(resume_buffer_charpos)
    }

    /// 对应 GNU `handle_stop(it)`（按固定 5 项顺序处理：`fontified` → `face` → `display` → `invisible` → `overlay`）。
    fn handle_stop(&mut self) -> Result<(), usize> {
        let charpos = self.pos.charpos;
        let zv_char = self.text.zv().charpos;

        // 先处理停在当前位置（包括 ZV）的 overlay after/before-string（防止重复触发）
        if self.last_overlay_handled_pos != Some(charpos) {
            self.last_overlay_handled_pos = Some(charpos);
            let mut strings = self.props.after_strings_at(charpos);
            strings.extend(self.props.before_strings_at(charpos));
            if !strings.is_empty() {
                // 反序压入 pending，使 pop() 按顺序排出
                let total = strings.len();
                let mut iter = strings.into_iter().enumerate().rev();
                while let Some((idx, (s, st))) = iter.next() {
                    if !s.is_empty() {
                        self.pending_overlay_strings.push((s, st, idx as i32));
                    }
                }
                if let Some((first_s, first_st, first_idx)) = self.pending_overlay_strings.pop() {
                    let style = first_st.unwrap_or(self.style);
                    let _ = total;
                    self.push_source(
                        ItMethod::String {
                            text: first_s,
                            pos: TextPos::ZERO,
                            overlay_index: first_idx,
                            resume_buffer_charpos: None,
                        },
                        style,
                    );
                    return Ok(());
                }
            }
        }

        if charpos >= zv_char {
            self.stop_charpos = zv_char;
            return Ok(());
        }

        // 1. handle_fontified_prop（首位，早于 face/display/invisible）
        if self.props.fontification_enabled
            && let Some(run) = self.props.run_at(charpos)
            && !run.fontified
        {
            return Err(charpos);
        }

        // 2. handle_face_prop
        self.style = self
            .props
            .effective_style_at(charpos, self.params.default_style);

        // 3. handle_invisible_prop
        if let Some((end_char, show_ellipsis)) = self.props.invisible_at(charpos) {
            let skip_to = end_char.min(zv_char).max(charpos + 1);
            let next_pos = self.text.text_pos_at_char(skip_to);
            if show_ellipsis {
                let mut chars = [' '; 16];
                chars[0] = '.';
                chars[1] = '.';
                chars[2] = '.';
                let saved_style = self.style;
                self.push_source(
                    ItMethod::DisplayVector {
                        chars,
                        len: 3,
                        index: 0,
                        underlying_chars: next_pos.charpos - self.pos.charpos,
                        underlying_bytes: next_pos.bytepos - self.pos.bytepos,
                        saved_style,
                    },
                    saved_style,
                );
                return Ok(());
            } else {
                self.pos = next_pos;
                self.stop_charpos = self.pos.charpos;
                self.last_overlay_handled_pos = None;
                return Ok(());
            }
        }

        // 4. handle_display_prop
        if let Some((spec, end_char)) = self.props.effective_display_at(charpos) {
            let resume = Some(end_char.min(zv_char).max(charpos + 1));
            match spec {
                DisplaySpec::ReplaceString { text, style } => {
                    let st = style.unwrap_or(self.style);
                    self.push_source(
                        ItMethod::String {
                            text,
                            pos: TextPos::ZERO,
                            overlay_index: -1,
                            resume_buffer_charpos: resume,
                        },
                        st,
                    );
                    return Ok(());
                }
                DisplaySpec::Image {
                    image_id,
                    width,
                    height,
                    ascent,
                } => {
                    let st = self.style;
                    self.push_source(
                        ItMethod::Image {
                            image_id,
                            width,
                            height,
                            ascent,
                            emitted: false,
                            resume_buffer_charpos: resume,
                        },
                        st,
                    );
                    return Ok(());
                }
                DisplaySpec::Stretch {
                    width,
                    align_to_x,
                    height,
                    ascent,
                } => {
                    let st = self.style;
                    self.push_source(
                        ItMethod::Stretch {
                            width,
                            align_to_x,
                            height,
                            ascent,
                            emitted: false,
                            resume_buffer_charpos: resume,
                        },
                        st,
                    );
                    return Ok(());
                }
                DisplaySpec::Xwidget {
                    xwidget_id,
                    width,
                    height,
                } => {
                    let st = self.style;
                    self.push_source(
                        ItMethod::Xwidget {
                            xwidget_id,
                            width,
                            height,
                            emitted: false,
                            resume_buffer_charpos: resume,
                        },
                        st,
                    );
                    return Ok(());
                }
            }
        }

        // 5. 更新下一个事件地平线 `stop_charpos`
        self.stop_charpos = self.props.next_stop_after(charpos, zv_char);
        Ok(())
    }

    /// 拍 1：取出当前位置的下一个显示元素（对应 GNU `get_next_display_element`）。
    pub fn get_next_element(&mut self) -> StepStatus {
        // 有界循环防止任何恶意/嵌套空字符串死循环
        for _ in 0..64 {
            match &self.method {
                ItMethod::Buffer => {
                    if self.pos.charpos >= self.stop_charpos {
                        if let Err(need_pos) = self.handle_stop() {
                            return StepStatus::NeedFontify { charpos: need_pos };
                        }
                        if !matches!(self.method, ItMethod::Buffer) {
                            continue;
                        }
                        if self.pos.charpos >= self.stop_charpos
                            && self.pos.charpos < self.text.zv().charpos
                        {
                            // invisible 跳过推进了 pos，继续重检
                            continue;
                        }
                    }

                    let Some((code, byte_len)) = self.text.decode_at(self.pos) else {
                        return StepStatus::EndOfBuffer;
                    };

                    // Unibyte 原始字节（0x80..=0xFF）或 Multibyte raw-byte：转义为 `\345` 四字符 DisplayVector
                    if let Some(raw_byte) = is_raw_byte_code(code, self.text.encoding()) {
                        let mut chars = [' '; 16];
                        let oct = format!("\\{:03o}", raw_byte);
                        for (i, ch) in oct.chars().take(16).enumerate() {
                            chars[i] = ch;
                        }
                        let saved_style = self.style;
                        self.push_source(
                            ItMethod::DisplayVector {
                                chars,
                                len: oct.len() as u8,
                                index: 0,
                                underlying_chars: 1,
                                underlying_bytes: byte_len,
                                saved_style,
                            },
                            saved_style,
                        );
                        continue;
                    }

                    // TAB 特殊处理
                    if code == b'\t' as u32 {
                        return StepStatus::Element(DisplayElement::Tab {
                            charpos: Some(self.pos.charpos),
                            style: self.style,
                        });
                    }

                    // 控制字符（除 \n 外 0x00..=0x1F 与 0x7F）转义为 `^A` / `^?`
                    if (code < 0x20 && code != b'\n' as u32) || code == 0x7F {
                        let mut chars = [' '; 16];
                        chars[0] = '^';
                        chars[1] = if code == 0x7F {
                            '?'
                        } else {
                            ((code as u8) + b'@') as char
                        };
                        let saved_style = self.style;
                        self.push_source(
                            ItMethod::DisplayVector {
                                chars,
                                len: 2,
                                index: 0,
                                underlying_chars: 1,
                                underlying_bytes: byte_len,
                                saved_style,
                            },
                            saved_style,
                        );
                        continue;
                    }

                    let ch = char::from_u32(code).unwrap_or('\u{FFFD}');
                    return StepStatus::Element(DisplayElement::Char {
                        ch,
                        charpos: Some(self.pos.charpos),
                        style: self.style,
                        from_dpvec: false,
                        byte_len,
                    });
                }

                ItMethod::DisplayVector {
                    chars,
                    len,
                    index,
                    underlying_chars,
                    underlying_bytes,
                    ..
                } => {
                    if *index < *len {
                        let ch = chars[*index as usize];
                        return StepStatus::Element(DisplayElement::Char {
                            ch,
                            charpos: Some(self.buffer_pos().charpos),
                            style: self.style,
                            from_dpvec: true,
                            byte_len: 0,
                        });
                    }
                    let u_chars = *underlying_chars;
                    let u_bytes = *underlying_bytes;
                    let _ = self.pop_source(None);
                    if matches!(self.method, ItMethod::Buffer) {
                        self.pos = self.pos.advance(u_chars, u_bytes);
                        self.last_overlay_handled_pos = None;
                    }
                    continue;
                }

                ItMethod::String {
                    text,
                    pos,
                    resume_buffer_charpos,
                    ..
                } => {
                    let bytes = text.as_bytes();
                    if let Some((code, byte_len)) =
                        decode_one_char(bytes, pos.bytepos, TextEncoding::Multibyte)
                    {
                        if code == b'\t' as u32 {
                            return StepStatus::Element(DisplayElement::Tab {
                                charpos: None,
                                style: self.style,
                            });
                        }
                        let ch = char::from_u32(code).unwrap_or('\u{FFFD}');
                        return StepStatus::Element(DisplayElement::Char {
                            ch,
                            charpos: None,
                            style: self.style,
                            from_dpvec: false,
                            byte_len,
                        });
                    }
                    let resume = *resume_buffer_charpos;
                    if !self.pop_or_next_overlay(resume) {
                        return StepStatus::EndOfBuffer;
                    }
                    continue;
                }

                ItMethod::Image {
                    image_id,
                    width,
                    height,
                    ascent,
                    emitted,
                    resume_buffer_charpos,
                } => {
                    if !*emitted {
                        return StepStatus::Element(DisplayElement::Image {
                            image_id: *image_id,
                            charpos: Some(self.buffer_pos().charpos),
                            width: *width,
                            height: *height,
                            ascent: *ascent,
                            style: self.style,
                        });
                    }
                    let resume = *resume_buffer_charpos;
                    if !self.pop_source(resume) {
                        return StepStatus::EndOfBuffer;
                    }
                    continue;
                }

                ItMethod::Stretch {
                    width,
                    align_to_x,
                    height,
                    ascent,
                    emitted,
                    resume_buffer_charpos,
                } => {
                    if !*emitted {
                        let resolved_w = if let Some(target_x) = align_to_x {
                            (*target_x - self.current_x).max(0.0)
                        } else {
                            width.unwrap_or(self.style.char_width)
                        };
                        return StepStatus::Element(DisplayElement::Stretch {
                            charpos: Some(self.buffer_pos().charpos),
                            width: resolved_w,
                            height: *height,
                            ascent: *ascent,
                            style: self.style,
                        });
                    }
                    let resume = *resume_buffer_charpos;
                    if !self.pop_source(resume) {
                        return StepStatus::EndOfBuffer;
                    }
                    continue;
                }

                ItMethod::Xwidget {
                    xwidget_id,
                    width,
                    height,
                    emitted,
                    resume_buffer_charpos,
                } => {
                    if !*emitted {
                        return StepStatus::Element(DisplayElement::Xwidget {
                            xwidget_id: *xwidget_id,
                            charpos: Some(self.buffer_pos().charpos),
                            width: *width,
                            height: *height,
                            style: self.style,
                        });
                    }
                    let resume = *resume_buffer_charpos;
                    if !self.pop_source(resume) {
                        return StepStatus::EndOfBuffer;
                    }
                    continue;
                }
            }
        }
        StepStatus::EndOfBuffer
    }

    /// 拍 2：度量单个元素的 `(pixel_width, ascent, descent)`。
    pub fn measure_element(
        &self,
        elem: &DisplayElement,
        measurer: &dyn GlyphMeasurer,
    ) -> (f32, f32, f32) {
        match elem {
            DisplayElement::Char { ch, style, .. } => {
                if *ch == '\n' {
                    (0.0, style.ascent, style.descent)
                } else {
                    measurer.measure_char(*ch, style)
                }
            }
            DisplayElement::Tab { style, .. } => {
                let tab_px = (self.params.tab_width.max(1) as f32) * self.params.default_style.char_width;
                let next_stop = ((self.current_x / tab_px).floor() + 1.0) * tab_px;
                let w = (next_stop - self.current_x).max(style.char_width);
                (w, style.ascent, style.descent)
            }
            DisplayElement::Image {
                width,
                height,
                ascent,
                ..
            } => (*width, *ascent, (*height - *ascent).max(0.0)),
            DisplayElement::Stretch {
                width,
                height,
                ascent,
                ..
            } => (*width, *ascent, (*height - *ascent).max(0.0)),
            DisplayElement::Xwidget { width, height, .. } => (*width, *height, 0.0),
        }
    }

    /// 拍 3：推进迭代器到下一个元素（对应 GNU `set_iterator_to_next`）。
    pub fn advance(&mut self, elem: &DisplayElement) {
        match &mut self.method {
            ItMethod::Buffer => {
                let byte_len = match elem {
                    DisplayElement::Char { byte_len, .. } => (*byte_len).max(1),
                    DisplayElement::Tab { .. } => 1,
                    _ => 1,
                };
                self.pos = self.pos.advance(1, byte_len);
                self.last_overlay_handled_pos = None;
            }
            ItMethod::DisplayVector { index, .. } => {
                *index = index.saturating_add(1);
            }
            ItMethod::String { pos, .. } => {
                let byte_len = match elem {
                    DisplayElement::Char { byte_len, .. } => (*byte_len).max(1),
                    DisplayElement::Tab { .. } => 1,
                    _ => 1,
                };
                *pos = pos.advance(1, byte_len);
            }
            ItMethod::Image { emitted, .. }
            | ItMethod::Stretch { emitted, .. }
            | ItMethod::Xwidget { emitted, .. } => {
                *emitted = true;
            }
        }
    }

    /// 跳过截断行剩余部分直达下一逻辑行起点（尊重编码与 narrowing 边界，零字形分配）。
    pub fn reseat_to_next_line_start(&mut self) -> bool {
        // 弹出一切嵌套子源回到 Buffer 层
        while !matches!(self.method, ItMethod::Buffer) {
            if !self.pop_source(None) {
                break;
            }
        }
        self.pending_overlay_strings.clear();
        let (next_pos, found) = self.text.find_next_line_start(self.pos);
        self.pos = next_pos;
        self.stop_charpos = self.pos.charpos;
        self.last_overlay_handled_pos = None;
        self.continuation_lines_width = 0.0;
        found
    }

    /// 对应 GNU `move_it_in_display_line_to`：在单条视觉行内模拟推进，零 `GlyphRow` 分配。
    pub fn move_it_in_display_line_to(
        &mut self,
        to_charpos: usize,
        to_x: f32,
        op: MoveToMask,
        measurer: &dyn GlyphMeasurer,
    ) -> MoveLineResult {
        let last_x = self.last_visible_x();
        let mut wrap_snapshot: Option<Self> = None;

        loop {
            if op.contains(MoveToMask::POS)
                && matches!(self.method, ItMethod::Buffer)
                && self.pos.charpos >= to_charpos
            {
                return MoveLineResult::PosMatchOrZv;
            }

            let elem = match self.get_next_element() {
                StepStatus::Element(e) => e,
                StepStatus::EndOfBuffer => return MoveLineResult::PosMatchOrZv,
                StepStatus::NeedFontify { charpos } => return MoveLineResult::NeedFontify(charpos),
            };

            // 硬换行符结束当前视觉行
            if matches!(elem, DisplayElement::Char { ch: '\n', .. }) {
                let (_, asc, desc) = self.measure_element(&elem, measurer);
                self.max_ascent = self.max_ascent.max(asc);
                self.max_descent = self.max_descent.max(desc);
                self.advance(&elem);
                self.continuation_lines_width = 0.0;
                return MoveLineResult::NewlineOrCr;
            }

            let (w, asc, desc) = self.measure_element(&elem, measurer);

            // Word-Wrap 记录合法断点快照（空白之后）
            if self.params.line_wrap == LineWrapMode::WordWrap
                && matches!(elem, DisplayElement::Char { ch, .. } if ch == ' ' || ch == '\t')
                && self.current_x + w <= last_x
            {
                let mut after = self.clone();
                after.current_x += w;
                after.max_ascent = after.max_ascent.max(asc);
                after.max_descent = after.max_descent.max(desc);
                after.hpos += 1;
                after.advance(&elem);
                wrap_snapshot = Some(after);
            }

            if op.contains(MoveToMask::X) && self.current_x + w > to_x {
                return MoveLineResult::XReached;
            }

            // 溢出右边界裁决（保证行首至少放入 1 个元素防零进展死循环）
            if self.hpos > 0 && self.current_x + w > last_x {
                match self.params.line_wrap {
                    LineWrapMode::Truncate => return MoveLineResult::LineTruncated,
                    LineWrapMode::WordWrap => {
                        if let Some(saved) = wrap_snapshot.take() {
                            let saved_max_asc = self.max_ascent;
                            let saved_max_desc = self.max_descent;
                            *self = saved;
                            self.max_ascent = self.max_ascent.max(saved_max_asc);
                            self.max_descent = self.max_descent.max(saved_max_desc);
                        }
                        self.continuation_lines_width += self.current_x;
                        return MoveLineResult::LineContinued;
                    }
                    LineWrapMode::WindowWrap => {
                        self.continuation_lines_width += self.current_x;
                        return MoveLineResult::LineContinued;
                    }
                }
            }

            self.current_x += w;
            self.max_ascent = self.max_ascent.max(asc);
            self.max_descent = self.max_descent.max(desc);
            self.hpos += 1;
            self.advance(&elem);
        }
    }

    /// 对应 GNU `move_it_to`：跨多条视觉行模拟移动，严格单调进展保护、O(1) 内存。
    pub fn move_it_to(
        &mut self,
        to_charpos: usize,
        to_x: f32,
        to_y: f32,
        to_vpos: usize,
        op: MoveToMask,
        measurer: &dyn GlyphMeasurer,
    ) -> MoveLineResult {
        loop {
            if op.contains(MoveToMask::VPOS) && self.vpos >= to_vpos {
                return MoveLineResult::PosMatchOrZv;
            }
            if op.contains(MoveToMask::POS)
                && matches!(self.method, ItMethod::Buffer)
                && self.pos.charpos >= to_charpos
            {
                return MoveLineResult::PosMatchOrZv;
            }

            let before_pos = self.display_pos();
            let line_op = if op.contains(MoveToMask::Y) {
                MoveToMask::POS
            } else {
                op
            };
            let res = self.move_it_in_display_line_to(to_charpos, to_x, line_op, measurer);

            match res {
                MoveLineResult::NeedFontify(p) => return MoveLineResult::NeedFontify(p),
                MoveLineResult::PosMatchOrZv => return MoveLineResult::PosMatchOrZv,
                MoveLineResult::XReached => return MoveLineResult::XReached,
                MoveLineResult::LineTruncated => {
                    let line_h = self.current_line_height();
                    if op.contains(MoveToMask::Y) && self.current_y + line_h > to_y {
                        return MoveLineResult::PosMatchOrZv;
                    }
                    self.current_y += line_h;
                    self.vpos += 1;
                    self.begin_visual_line();
                    if !self.reseat_to_next_line_start() {
                        return MoveLineResult::PosMatchOrZv;
                    }
                }
                MoveLineResult::NewlineOrCr | MoveLineResult::LineContinued => {
                    let line_h = self.current_line_height();
                    if op.contains(MoveToMask::Y) && self.current_y + line_h > to_y {
                        return MoveLineResult::PosMatchOrZv;
                    }
                    self.current_y += line_h;
                    self.vpos += 1;
                    self.begin_visual_line();
                }
            }

            // 严格单调进展守卫：绝不允许任何异常属性导致零进展死循环
            if self.display_pos() == before_pos {
                return MoveLineResult::PosMatchOrZv;
            }
        }
    }

    /// 对应 GNU `move_it_by_lines(it, dvpos)`（仅向前模拟，向后由窗口居中回溯驱动）。
    pub fn move_it_by_lines(
        &mut self,
        dvpos: usize,
        measurer: &dyn GlyphMeasurer,
    ) -> MoveLineResult {
        let target_vpos = self.vpos.saturating_add(dvpos);
        let zv = self.text.zv().charpos;
        self.move_it_to(zv, 0.0, 0.0, target_vpos, MoveToMask::VPOS, measurer)
    }

    /// 对应 GNU `move_it_vertically(it, dy)`：向下推进指定像素高度。
    pub fn move_it_vertically(&mut self, dy: f32, measurer: &dyn GlyphMeasurer) -> MoveLineResult {
        let target_y = self.current_y + dy.max(0.0);
        let zv = self.text.zv().charpos;
        self.move_it_to(zv, 0.0, target_y, 0, MoveToMask::Y, measurer)
    }
}
