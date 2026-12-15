//! 新一代 Layout 引擎第 3 层：单行排版器（对应 GNU `display_line`）与 Scene IR 零摊平投影。
//!
//! 特点：
//! 1. 直接驱动 [`DisplayIterator`] 产出结构化 [`XdispRow`]，自带精确 `start`/`end` [`DisplayPos`] 断点；
//! 2. 完整支持 `WordWrap`（基于 `DisplayIterator::clone()` 快照回退）、`WindowWrap` 与 `Truncate`（`memchr` 快跳行尾）；
//! 3. 忠实保留 widget/button 的 `box_border`、伸缩空白 `Stretch`、行内图片 `Image` 与行级内容寻址哈希 `content_hash`；
//! 4. 提供 [`XdispRow::to_row_scene_node`]，可直接投递到 Scene IR 渲染管线与无头 Offscreen 后端。

use super::iterator::{
    DisplayElement, DisplayIterator, GlyphMeasurer, LineWrapMode, MoveToMask, StepStatus,
};
use super::text_source::{DisplayPos, ResolvedStyle};
use neomacs_display_protocol::frame_glyphs::{DisplaySlotId, GlyphRowRole};
use neomacs_display_protocol::image::{ImageGlyphPresentation, ImageSourceRect};
use neomacs_display_protocol::scene_ir::{
    ImagePrimitive, QuadKind, QuadPrimitive, RowPrimitives, RowSceneId, RowSceneNode,
    SceneTextGlyph,
};
use neomacs_display_protocol::types::{Color, DisplayWindowId, FaceId, ImageId, Rect};
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// 单行内的一个已排版字形项。
#[derive(Clone, Debug, PartialEq)]
pub enum XdispGlyph {
    Char {
        ch: char,
        charpos: Option<usize>,
        x: f32,
        width: f32,
        ascent: f32,
        descent: f32,
        style: ResolvedStyle,
    },
    Stretch {
        charpos: Option<usize>,
        x: f32,
        width: f32,
        height: f32,
        ascent: f32,
        style: ResolvedStyle,
    },
    Image {
        image_id: ImageId,
        charpos: Option<usize>,
        x: f32,
        width: f32,
        height: f32,
        ascent: f32,
        style: ResolvedStyle,
    },
}

impl XdispGlyph {
    #[inline]
    pub fn charpos(&self) -> Option<usize> {
        match self {
            Self::Char { charpos, .. }
            | Self::Stretch { charpos, .. }
            | Self::Image { charpos, .. } => *charpos,
        }
    }

    #[inline]
    pub fn x(&self) -> f32 {
        match self {
            Self::Char { x, .. } | Self::Stretch { x, .. } | Self::Image { x, .. } => *x,
        }
    }

    #[inline]
    pub fn width(&self) -> f32 {
        match self {
            Self::Char { width, .. } | Self::Stretch { width, .. } | Self::Image { width, .. } => {
                *width
            }
        }
    }
}

/// 一条已排版完成的视觉行（对应 GNU `struct glyph_row`）。
#[derive(Clone, Debug)]
pub struct XdispRow {
    pub vpos: usize,
    pub y: f32,
    pub height: f32,
    pub ascent: f32,
    pub descent: f32,
    pub start: DisplayPos,
    pub end: DisplayPos,
    /// 行内覆盖的 Buffer 最小/最大字符位置（供快速判断光标归属与 `try_window_id` 边界对齐）。
    pub min_charpos: usize,
    pub max_charpos: usize,
    pub continued: bool,
    pub truncated_right: bool,
    pub ends_at_zv: bool,
    pub glyphs: Vec<XdispGlyph>,
    pub content_hash: u64,
}

impl XdispRow {
    /// 当视口上方插入/删除文本时，按 `char_delta` / `byte_delta` 零重排平移本行位置元数据（GNU `increment_matrix_positions`）。
    pub fn shift_buffer_positions(&mut self, char_delta: isize, byte_delta: isize, y_delta: f32, vpos_delta: isize) {
        let shift_usize = |v: usize, d: isize| -> usize {
            if d >= 0 {
                v.saturating_add(d as usize)
            } else {
                v.saturating_sub(d.unsigned_abs())
            }
        };
        self.vpos = shift_usize(self.vpos, vpos_delta);
        self.y += y_delta;
        self.start.pos.charpos = shift_usize(self.start.pos.charpos, char_delta);
        self.start.pos.bytepos = shift_usize(self.start.pos.bytepos, byte_delta);
        self.end.pos.charpos = shift_usize(self.end.pos.charpos, char_delta);
        self.end.pos.bytepos = shift_usize(self.end.pos.bytepos, byte_delta);
        self.min_charpos = shift_usize(self.min_charpos, char_delta);
        self.max_charpos = shift_usize(self.max_charpos, char_delta);
        for g in &mut self.glyphs {
            match g {
                XdispGlyph::Char { charpos, .. }
                | XdispGlyph::Stretch { charpos, .. }
                | XdispGlyph::Image { charpos, .. } => {
                    if let Some(p) = charpos {
                        *p = shift_usize(*p, char_delta);
                    }
                }
            }
        }
    }

    /// 抽取行内可读文本（便于测试断言与 Scene IR JSON 核验）。
    pub fn plain_text(&self) -> String {
        let mut s = String::with_capacity(self.glyphs.len());
        for g in &self.glyphs {
            if let XdispGlyph::Char { ch, .. } = g {
                s.push(*ch);
            }
        }
        s
    }

    /// 直接投影为不可变 Scene IR [`RowSceneNode`]（零 `FrameGlyphBuffer` 摊平）。
    pub fn to_row_scene_node(
        &self,
        window_id: DisplayWindowId,
        origin_x: f32,
        origin_y: f32,
        row_width: f32,
        clip_rect: Option<Rect>,
        window_bg: Color,
    ) -> Arc<RowSceneNode> {
        let abs_y = origin_y + self.y;
        let bounds = Rect::new(origin_x, abs_y, row_width.max(1.0), self.height.max(1.0));
        let mut primitives = RowPrimitives::default();
        let baseline = abs_y + self.ascent;

        for (col_idx, g) in self.glyphs.iter().enumerate() {
            match g {
                XdispGlyph::Char {
                    ch,
                    x,
                    width,
                    style,
                    ..
                } => {
                    let gx = origin_x + *x;
                    if style.bg != window_bg && style.bg.a > 0.0 {
                        primitives.bg_quads.push(QuadPrimitive::solid(
                            Rect::new(gx, abs_y, *width, self.height),
                            clip_rect,
                            style.bg,
                        ));
                    }
                    if let Some(border_color) = style.box_border {
                        let bw = style.box_line_width.max(1.0);
                        primitives.border_quads.push(QuadPrimitive {
                            bounds: Rect::new(gx, abs_y, *width, self.height),
                            clip_rect,
                            fill_color: Color::TRANSPARENT,
                            border_color,
                            border_widths: [bw, bw, bw, bw],
                            corner_radii: [0.0; 4],
                            kind: QuadKind::RoundedBox,
                            wave_params: [0.0; 3],
                        });
                    }
                    primitives.text_glyphs.push(SceneTextGlyph {
                        slot_id: DisplaySlotId {
                            window_id,
                            row: self.vpos as u32,
                            col: col_idx.min(u16::MAX as usize) as u16,
                        },
                        ch: *ch,
                        composed: None,
                        x: gx,
                        y: abs_y,
                        baseline,
                        width: *width,
                        height: self.height,
                        face_id: FaceId::new(style.face_id),
                        fg: style.fg,
                        bg: style.bg,
                        font_size: style.font_size,
                        overstrike: style.bold,
                        clip_rect,
                    });
                    if style.underline {
                        primitives.decoration_quads.push(QuadPrimitive::solid(
                            Rect::new(gx, baseline + 1.0, *width, 1.0),
                            clip_rect,
                            style.fg,
                        ));
                    }
                }
                XdispGlyph::Stretch {
                    x, width, style, ..
                } => {
                    if *width > 0.0 && style.bg != window_bg && style.bg.a > 0.0 {
                        primitives.bg_quads.push(QuadPrimitive::solid(
                            Rect::new(origin_x + *x, abs_y, *width, self.height),
                            clip_rect,
                            style.bg,
                        ));
                    }
                }
                XdispGlyph::Image {
                    image_id,
                    x,
                    width,
                    height,
                    ascent,
                    style,
                    ..
                } => {
                    let img_y = baseline - *ascent;
                    primitives.images.push(ImagePrimitive {
                        image_id: *image_id,
                        dst_rect: Rect::new(origin_x + *x, img_y, *width, *height),
                        source_rect: ImageSourceRect::new(0.0, 0.0, 1.0, 1.0)
                            .expect("unit image source rect"),
                        clip_rect,
                        fallback_bg: style.bg,
                        presentation: ImageGlyphPresentation::default(),
                    });
                }
            }
        }

        Arc::new(RowSceneNode {
            id: RowSceneId {
                window_id,
                role: GlyphRowRole::Text,
                row_slot: self.vpos as u32,
            },
            content_hash: self.content_hash,
            bounds,
            clip_rect,
            primitives,
        })
    }
}

/// 单行排版返回结果。
#[derive(Clone, Debug)]
pub enum BuildRowOutcome {
    Row(XdispRow),
    /// 遇未着色区间暂停（绝不重入 Lisp）。
    NeedFontify { charpos: usize },
}

/// 对应 GNU `display_line`：驱动 `DisplayIterator` 构建一条完整视觉行并推进迭代器到下一行起点。
pub fn display_line(
    it: &mut DisplayIterator,
    measurer: &dyn GlyphMeasurer,
) -> BuildRowOutcome {
    it.begin_visual_line();
    let row_vpos = it.vpos;
    let row_y = it.current_y;
    let row_start = it.display_pos();
    let mut min_charpos = row_start.pos.charpos;
    let mut max_charpos = row_start.pos.charpos;

    // 水平滚动跳过左侧不可见区域（不产字形，仅推进迭代器）
    if it.params.first_visible_x > 0.0 {
        let res = it.move_it_in_display_line_to(
            it.text.zv().charpos,
            it.params.first_visible_x,
            MoveToMask::X,
            measurer,
        );
        if let super::iterator::MoveLineResult::NeedFontify(p) = res {
            return BuildRowOutcome::NeedFontify { charpos: p };
        }
    }

    let first_vis_x = it.params.first_visible_x;
    let last_vis_x = it.last_visible_x();
    let mut glyphs: Vec<XdispGlyph> = Vec::with_capacity(64);
    let mut continued = false;
    let mut truncated_right = false;
    let mut ends_at_zv = false;

    // Word-Wrap 快照：(断点后的迭代器快照, 断点时 glyphs 数量, 断点时 max_ascent/descent, max_charpos)
    let mut wrap_point: Option<(DisplayIterator, usize, f32, f32, usize)> = None;

    loop {
        let elem = match it.get_next_element() {
            StepStatus::Element(e) => e,
            StepStatus::EndOfBuffer => {
                ends_at_zv = true;
                break;
            }
            StepStatus::NeedFontify { charpos } => {
                return BuildRowOutcome::NeedFontify { charpos };
            }
        };

        // 硬换行符结束本行
        if matches!(elem, DisplayElement::Char { ch: '\n', .. }) {
            let (_, asc, desc) = it.measure_element(&elem, measurer);
            it.max_ascent = it.max_ascent.max(asc);
            it.max_descent = it.max_descent.max(desc);
            if let DisplayElement::Char {
                charpos: Some(cp), ..
            } = elem
            {
                min_charpos = min_charpos.min(cp);
                max_charpos = max_charpos.max(cp + 1);
            }
            it.advance(&elem);
            it.continuation_lines_width = 0.0;
            break;
        }

        let (w, asc, desc) = it.measure_element(&elem, measurer);

        // 溢出右边界裁决（保证行首至少放入 1 个元素避免零进展死循环）
        if it.hpos > 0 && it.current_x + w > last_vis_x {
            match it.params.line_wrap {
                LineWrapMode::Truncate => {
                    truncated_right = true;
                    let found_nl = it.reseat_to_next_line_start();
                    if !found_nl {
                        ends_at_zv = true;
                    }
                    max_charpos = max_charpos.max(it.buffer_pos().charpos);
                    break;
                }
                LineWrapMode::WordWrap => {
                    continued = true;
                    if let Some((saved_it, saved_len, saved_asc, saved_desc, saved_max_cp)) =
                        wrap_point.take()
                    {
                        glyphs.truncate(saved_len);
                        *it = saved_it;
                        it.max_ascent = saved_asc;
                        it.max_descent = saved_desc;
                        max_charpos = saved_max_cp;
                    }
                    it.continuation_lines_width += it.current_x;
                    break;
                }
                LineWrapMode::WindowWrap => {
                    continued = true;
                    it.continuation_lines_width += it.current_x;
                    break;
                }
            }
        }

        let draw_x = (it.current_x - first_vis_x).max(0.0);
        match &elem {
            DisplayElement::Char {
                ch, charpos, style, ..
            } => {
                if let Some(cp) = charpos {
                    min_charpos = min_charpos.min(*cp);
                    max_charpos = max_charpos.max(*cp + 1);
                }
                glyphs.push(XdispGlyph::Char {
                    ch: *ch,
                    charpos: *charpos,
                    x: draw_x,
                    width: w,
                    ascent: asc,
                    descent: desc,
                    style: *style,
                });
            }
            DisplayElement::Tab { charpos, style } => {
                if let Some(cp) = charpos {
                    min_charpos = min_charpos.min(*cp);
                    max_charpos = max_charpos.max(*cp + 1);
                }
                glyphs.push(XdispGlyph::Stretch {
                    charpos: *charpos,
                    x: draw_x,
                    width: w,
                    height: asc + desc,
                    ascent: asc,
                    style: *style,
                });
            }
            DisplayElement::Stretch {
                charpos,
                width,
                height,
                ascent,
                style,
            } => {
                if let Some(cp) = charpos {
                    min_charpos = min_charpos.min(*cp);
                    max_charpos = max_charpos.max(*cp + 1);
                }
                glyphs.push(XdispGlyph::Stretch {
                    charpos: *charpos,
                    x: draw_x,
                    width: *width,
                    height: *height,
                    ascent: *ascent,
                    style: *style,
                });
            }
            DisplayElement::Image {
                image_id,
                charpos,
                width,
                height,
                ascent,
                style,
            } => {
                if let Some(cp) = charpos {
                    min_charpos = min_charpos.min(*cp);
                    max_charpos = max_charpos.max(*cp + 1);
                }
                glyphs.push(XdispGlyph::Image {
                    image_id: *image_id,
                    charpos: *charpos,
                    x: draw_x,
                    width: *width,
                    height: *height,
                    ascent: *ascent,
                    style: *style,
                });
            }
            DisplayElement::Xwidget {
                charpos,
                width,
                height,
                style,
                ..
            } => {
                if let Some(cp) = charpos {
                    min_charpos = min_charpos.min(*cp);
                    max_charpos = max_charpos.max(*cp + 1);
                }
                glyphs.push(XdispGlyph::Stretch {
                    charpos: *charpos,
                    x: draw_x,
                    width: *width,
                    height: *height,
                    ascent: *height,
                    style: *style,
                });
            }
        }

        it.current_x += w;
        it.max_ascent = it.max_ascent.max(asc);
        it.max_descent = it.max_descent.max(desc);
        it.hpos += 1;
        it.advance(&elem);

        // Word-Wrap 在空格/TAB 后记录合法回退快照
        if it.params.line_wrap == LineWrapMode::WordWrap
            && matches!(elem, DisplayElement::Char { ch: ' ', .. } | DisplayElement::Tab { .. })
        {
            wrap_point = Some((
                it.clone(),
                glyphs.len(),
                it.max_ascent,
                it.max_descent,
                max_charpos,
            ));
        }
    }

    let row_height = it.current_line_height();
    let row_ascent = it.max_ascent;
    let row_descent = it.max_descent;
    let row_end = it.display_pos();
    max_charpos = max_charpos.max(row_end.pos.charpos);

    let content_hash = compute_row_content_hash(
        &glyphs,
        row_height,
        row_ascent,
        continued,
        truncated_right,
    );

    it.current_y += row_height;
    it.vpos += 1;

    BuildRowOutcome::Row(XdispRow {
        vpos: row_vpos,
        y: row_y,
        height: row_height,
        ascent: row_ascent,
        descent: row_descent,
        start: row_start,
        end: row_end,
        min_charpos,
        max_charpos,
        continued,
        truncated_right,
        ends_at_zv,
        glyphs,
        content_hash,
    })
}

fn compute_row_content_hash(
    glyphs: &[XdispGlyph],
    height: f32,
    ascent: f32,
    continued: bool,
    truncated_right: bool,
) -> u64 {
    let mut h = FxHasher::default();
    height.to_bits().hash(&mut h);
    ascent.to_bits().hash(&mut h);
    continued.hash(&mut h);
    truncated_right.hash(&mut h);
    glyphs.len().hash(&mut h);
    for g in glyphs {
        match g {
            XdispGlyph::Char {
                ch,
                x,
                width,
                style,
                ..
            } => {
                0u8.hash(&mut h);
                (*ch as u32).hash(&mut h);
                x.to_bits().hash(&mut h);
                width.to_bits().hash(&mut h);
                style.face_id.hash(&mut h);
                style.fg.r.to_bits().hash(&mut h);
                style.fg.g.to_bits().hash(&mut h);
                style.fg.b.to_bits().hash(&mut h);
                style.bg.r.to_bits().hash(&mut h);
                style.bg.g.to_bits().hash(&mut h);
                style.bg.b.to_bits().hash(&mut h);
                style.box_border.is_some().hash(&mut h);
                style.underline.hash(&mut h);
            }
            XdispGlyph::Stretch {
                x,
                width,
                height,
                style,
                ..
            } => {
                1u8.hash(&mut h);
                x.to_bits().hash(&mut h);
                width.to_bits().hash(&mut h);
                height.to_bits().hash(&mut h);
                style.face_id.hash(&mut h);
            }
            XdispGlyph::Image {
                image_id,
                x,
                width,
                height,
                ..
            } => {
                2u8.hash(&mut h);
                image_id.get().hash(&mut h);
                x.to_bits().hash(&mut h);
                width.to_bits().hash(&mut h);
                height.to_bits().hash(&mut h);
            }
        }
    }
    h.finish()
}
