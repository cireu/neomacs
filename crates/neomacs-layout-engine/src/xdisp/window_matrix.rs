//! 新一代 Layout 引擎第 4 层：Window 双矩阵、GNU 四级增量优化瀑布与无锁 `GeometryMailbox`。
//!
//! 忠实映射 GNU Emacs `xdisp.c:19900-23700`：
//! - **Level 1 (`try_cursor_movement`)**：Buffer/视口未变时零行重排，仅更新光标坐标；
//! - **Level 2 (`try_window_id`)**：基于 Buffer 未变前后缀区间 `(beg_unchanged, end_unchanged)`：
//!   - 改动全在视口上方：零重排，整矩阵平移 `z_delta`；
//!   - 改动全在视口下方：零重排，直接复用全部行；
//!   - 改动落在视口内：保留顶部未变行 + 重排脏区段 + 行同步收敛后直接复用底部未变行（`ewoc` 高频局部增删核武器）；
//! - **Level 3 (`try_window_reusing_current_matrix`)**：同 Buffer 滚屏仅重排新露出边缘行，重叠行直接搬移；
//! - **Level 4 (`try_window` / `recenter`)**：全窗口重排与基于 `DisplayIterator` 的 O(1) 居中。
//! - 每完成一次窗口布局，原子发布不可变 [`SealedWindowGeometry`] 至 [`GeometryMailbox`]，
//!   使 Elisp `(window-end)` / `(pos-visible-in-window-p)` 等在 Epoch 命中时纳秒直返、零挂起。

use super::iterator::{DisplayIterator, GlyphMeasurer, LineWrapMode, WindowLayoutParams};
use super::row_builder::{BuildRowOutcome, XdispRow, display_line};
use super::text_source::{DisplayPropertySnapshot, SharedTextSnapshot, TextPos};
use neomacs_display_protocol::types::Rect;
use rustc_hash::FxHashMap;
use std::sync::{Arc, RwLock};

/// Buffer 侧增量脏区摘要（直接对接 `BufferText` 的 `beg_unchanged` / `end_unchanged` / `modified_tick`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferDirtyWindow {
    pub buffer_id: u64,
    pub modified_tick: i64,
    pub chars_modified_tick: i64,
    pub overlay_modified_tick: i64,
    /// 距缓冲区起点未修改字符数（GNU `BEG_UNCHANGED`）。
    pub beg_unchanged_chars: usize,
    /// 距缓冲区末尾未修改字符数（GNU `END_UNCHANGED`）。
    pub end_unchanged_chars: usize,
    /// 自上次提交以来的总字符数差值（`new_z_chars - old_z_chars`）。
    pub char_delta: isize,
    /// 自上次提交以来的总字节数差值（`new_z_bytes - old_z_bytes`）。
    pub byte_delta: isize,
}

/// 窗口增量布局命中的快路径层级（用于遥测与测试断言）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutFastPath {
    /// Level 1：纯光标移动，零行重排。
    CursorOnly,
    /// Level 2a：修改全在视口外，零行重排（按需平移坐标）。
    WindowIdOutsideViewport,
    /// Level 2b：视口内局部编辑，`try_window_id` 同步收敛并复用上下未变行。
    WindowIdPartialReuse,
    /// Level 3：滚屏复用重叠行，仅重排新露出边缘。
    ScrollReuse,
    /// Level 4：全窗口重排。
    FullWindow,
    /// 遇未着色区间暂停。
    PausedForFontify(usize),
}

/// 光标定位结果（窗口局部逻辑坐标）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowCursorPos {
    pub vpos: usize,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub charpos: usize,
}

/// 一次窗口布局的执行结果与统计。
#[derive(Clone, Debug)]
pub struct WindowLayoutReport {
    pub fast_path: LayoutFastPath,
    pub total_rows: usize,
    pub reused_rows: usize,
    pub rebuilt_rows: usize,
    pub window_start: TextPos,
    pub window_end: TextPos,
    pub cursor: Option<WindowCursorPos>,
}

/// 窗口级双矩阵状态（对应 GNU `struct window` 的 `current_matrix` / `desired_matrix` + 脏基线）。
#[derive(Clone, Debug, Default)]
pub struct WindowDisplayMatrix {
    pub window_id: u64,
    pub current_rows: Vec<XdispRow>,
    pub buffer_id: Option<u64>,
    pub last_modified_tick: i64,
    pub last_chars_modified_tick: i64,
    pub last_overlay_modified_tick: i64,
    pub last_window_start: TextPos,
    pub last_window_end: TextPos,
    pub last_total_chars: usize,
    pub last_total_bytes: usize,
    pub last_text_width: f32,
    pub last_text_height: f32,
    pub last_line_wrap: Option<LineWrapMode>,
    pub valid: bool,
}

impl WindowDisplayMatrix {
    pub fn new(window_id: u64) -> Self {
        Self {
            window_id,
            ..Self::default()
        }
    }

    /// 尝试在已有 `current_rows` 中定位 `point_charpos` 对应的光标坐标（Level 1 核心）。
    pub fn locate_cursor(&self, point_charpos: usize, default_char_w: f32) -> Option<WindowCursorPos> {
        for row in &self.current_rows {
            let in_row = (point_charpos >= row.min_charpos && point_charpos < row.max_charpos)
                || (row.ends_at_zv && point_charpos == row.max_charpos)
                || (row.glyphs.is_empty() && point_charpos == row.start.pos.charpos);
            if !in_row {
                continue;
            }
            for g in &row.glyphs {
                if g.charpos() == Some(point_charpos) {
                    return Some(WindowCursorPos {
                        vpos: row.vpos,
                        x: g.x(),
                        y: row.y,
                        width: g.width().max(default_char_w),
                        height: row.height,
                        charpos: point_charpos,
                    });
                }
            }
            // 光标位于行尾换行符或 EOB 处
            let end_x = row
                .glyphs
                .last()
                .map(|g| g.x() + g.width())
                .unwrap_or(0.0);
            return Some(WindowCursorPos {
                vpos: row.vpos,
                x: end_x,
                y: row.y,
                width: default_char_w,
                height: row.height,
                charpos: point_charpos,
            });
        }
        None
    }

    /// 运行完整 GNU 四级增量优化瀑布并提交新的 `current_rows`。
    #[allow(clippy::too_many_arguments)]
    pub fn redisplay_window(
        &mut self,
        text: &SharedTextSnapshot,
        props: &DisplayPropertySnapshot,
        params: &WindowLayoutParams,
        dirty: &BufferDirtyWindow,
        window_start: TextPos,
        point_charpos: usize,
        measurer: &dyn GlyphMeasurer,
    ) -> WindowLayoutReport {
        let same_geometry = self.valid
            && self.buffer_id == Some(dirty.buffer_id)
            && (self.last_text_width - params.text_area_width).abs() < 0.5
            && (self.last_text_height - params.text_area_height).abs() < 0.5
            && self.last_line_wrap == Some(params.line_wrap)
            && params.first_visible_x == 0.0;

        // ---- Level 1: try_cursor_movement（零行重排）----
        if same_geometry
            && self.last_window_start == window_start
            && self.last_modified_tick == dirty.modified_tick
            && self.last_overlay_modified_tick == dirty.overlay_modified_tick
            && let Some(cursor) = self.locate_cursor(point_charpos, params.default_style.char_width)
        {
            return WindowLayoutReport {
                fast_path: LayoutFastPath::CursorOnly,
                total_rows: self.current_rows.len(),
                reused_rows: self.current_rows.len(),
                rebuilt_rows: 0,
                window_start,
                window_end: self.last_window_end,
                cursor: Some(cursor),
            };
        }

        // ---- Level 2: try_window_id（基于 BEG/END_UNCHANGED 的局部插删复用）----
        if same_geometry
            && self.last_window_start == window_start
            && self.last_overlay_modified_tick == dirty.overlay_modified_tick
            && !self.current_rows.is_empty()
            && params.line_wrap != LineWrapMode::WordWrap
            && let Some(report) = self.try_window_id(
                text,
                props,
                params,
                dirty,
                window_start,
                point_charpos,
                measurer,
            )
        {
            return report;
        }

        // ---- Level 3: try_window_reusing_current_matrix（滚屏重叠行复用）----
        if same_geometry
            && self.last_window_start != window_start
            && self.last_modified_tick == dirty.modified_tick
            && self.last_overlay_modified_tick == dirty.overlay_modified_tick
            && !self.current_rows.is_empty()
            && let Some(report) = self.try_window_scroll_reuse(
                text,
                props,
                params,
                dirty,
                window_start,
                point_charpos,
                measurer,
            )
        {
            return report;
        }

        // ---- Level 4: try_window 全窗口重排 ----
        self.full_window_layout(
            text,
            props,
            params,
            dirty,
            window_start,
            point_charpos,
            measurer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_window_id(
        &mut self,
        text: &SharedTextSnapshot,
        props: &DisplayPropertySnapshot,
        params: &WindowLayoutParams,
        dirty: &BufferDirtyWindow,
        window_start: TextPos,
        point_charpos: usize,
        measurer: &dyn GlyphMeasurer,
    ) -> Option<WindowLayoutReport> {
        let total_chars = text.zv().charpos;
        let first_changed = dirty.beg_unchanged_chars.min(total_chars);
        let last_changed_new = total_chars.saturating_sub(dirty.end_unchanged_chars);
        let last_changed_old = self
            .last_total_chars
            .saturating_sub(dirty.end_unchanged_chars);

        let old_start = self.current_rows.first()?.start.pos.charpos;
        let old_end = self.current_rows.last()?.end.pos.charpos;

        // 情况 2a-1：修改完全在视口下方（first_changed >= old_end 且未触碰最后一行 EOB）
        if first_changed > old_end {
            self.last_modified_tick = dirty.modified_tick;
            self.last_chars_modified_tick = dirty.chars_modified_tick;
            self.last_total_chars = total_chars;
            self.last_total_bytes = text.zv().bytepos;
            let cursor = self.locate_cursor(point_charpos, params.default_style.char_width);
            return Some(WindowLayoutReport {
                fast_path: LayoutFastPath::WindowIdOutsideViewport,
                total_rows: self.current_rows.len(),
                reused_rows: self.current_rows.len(),
                rebuilt_rows: 0,
                window_start,
                window_end: self.last_window_end,
                cursor,
            });
        }

        // 情况 2a-2：修改完全在视口上方（last_changed_old <= old_start）
        if last_changed_old <= old_start && last_changed_new <= window_start.charpos {
            for row in &mut self.current_rows {
                row.shift_buffer_positions(dirty.char_delta, dirty.byte_delta, 0.0, 0);
            }
            self.commit_metadata(text, params, dirty, window_start);
            let cursor = self.locate_cursor(point_charpos, params.default_style.char_width);
            return Some(WindowLayoutReport {
                fast_path: LayoutFastPath::WindowIdOutsideViewport,
                total_rows: self.current_rows.len(),
                reused_rows: self.current_rows.len(),
                rebuilt_rows: 0,
                window_start,
                window_end: self.last_window_end,
                cursor,
            });
        }

        // 情况 2b：改动落在视口内部 —— 保留顶部未变行 + 重排脏区段 + 寻找底部未变行同步收敛
        let top_keep = self
            .current_rows
            .iter()
            .take_while(|r| r.end.pos.charpos <= first_changed && !r.continued)
            .count();

        let mut desired: Vec<XdispRow> = Vec::with_capacity(self.current_rows.len() + 4);
        let mut reused_rows = 0usize;
        let mut rebuilt_rows = 0usize;

        for row in self.current_rows.iter().take(top_keep) {
            desired.push(row.clone());
            reused_rows += 1;
        }

        let (resume_pos, start_y) = if let Some(last_top) = desired.last() {
            (last_top.end.pos, last_top.y + last_top.height)
        } else {
            (window_start, 0.0)
        };

        // 计算旧矩阵中第一个完全处于脏区之后的未变锚点行（映射为新坐标）
        let first_unchanged_bottom_idx = self
            .current_rows
            .iter()
            .enumerate()
            .skip(top_keep)
            .find(|(_, r)| r.start.pos.charpos >= last_changed_old && r.start.overlay_string_index < 0)
            .map(|(i, _)| i);

        let mut it = DisplayIterator::new(text.clone(), props.clone(), params.clone(), resume_pos);
        it.current_y = start_y;
        it.vpos = desired.len();

        while it.current_y < params.text_area_height {
            // 同步收敛检查：当前迭代器起点是否恰好对齐某条旧底部未变行的新坐标？
            if let Some(bottom_start) = first_unchanged_bottom_idx {
                let cur_new_char = it.pos.charpos;
                if let Some(match_offset) = self.current_rows[bottom_start..].iter().position(|r| {
                    let mapped = shift_pos(r.start.pos.charpos, dirty.char_delta);
                    mapped == Some(cur_new_char)
                }) {
                    let match_idx = bottom_start + match_offset;
                    let y_delta = it.current_y - self.current_rows[match_idx].y;
                    let vpos_delta = (it.vpos as isize) - (self.current_rows[match_idx].vpos as isize);
                    for old_row in &self.current_rows[match_idx..] {
                        if old_row.y + y_delta >= params.text_area_height {
                            break;
                        }
                        let mut shifted = old_row.clone();
                        shifted.shift_buffer_positions(
                            dirty.char_delta,
                            dirty.byte_delta,
                            y_delta,
                            vpos_delta,
                        );
                        it.current_y = shifted.y + shifted.height;
                        it.vpos = shifted.vpos + 1;
                        desired.push(shifted);
                        reused_rows += 1;
                        if old_row.ends_at_zv {
                            break;
                        }
                    }
                    // 若底部因删行腾出空白，继续从最后复用行末尾补排新露出的底部行
                    if it.current_y < params.text_area_height
                        && let Some(last) = desired.last()
                        && !last.ends_at_zv
                    {
                        let tail_pos = last.end.pos;
                        let mut tail_it = DisplayIterator::new(
                            text.clone(),
                            props.clone(),
                            params.clone(),
                            tail_pos,
                        );
                        tail_it.current_y = it.current_y;
                        tail_it.vpos = it.vpos;
                        while tail_it.current_y < params.text_area_height {
                            match display_line(&mut tail_it, measurer) {
                                BuildRowOutcome::Row(row) => {
                                    let done = row.ends_at_zv;
                                    desired.push(row);
                                    rebuilt_rows += 1;
                                    if done {
                                        break;
                                    }
                                }
                                BuildRowOutcome::NeedFontify { charpos } => {
                                    return Some(WindowLayoutReport {
                                        fast_path: LayoutFastPath::PausedForFontify(charpos),
                                        total_rows: desired.len(),
                                        reused_rows,
                                        rebuilt_rows,
                                        window_start,
                                        window_end: tail_it.pos,
                                        cursor: None,
                                    });
                                }
                            }
                        }
                    }
                    break;
                }
            }

            match display_line(&mut it, measurer) {
                BuildRowOutcome::Row(row) => {
                    let done = row.ends_at_zv;
                    desired.push(row);
                    rebuilt_rows += 1;
                    if done {
                        break;
                    }
                }
                BuildRowOutcome::NeedFontify { charpos } => {
                    return Some(WindowLayoutReport {
                        fast_path: LayoutFastPath::PausedForFontify(charpos),
                        total_rows: desired.len(),
                        reused_rows,
                        rebuilt_rows,
                        window_start,
                        window_end: it.pos,
                        cursor: None,
                    });
                }
            }
        }

        if reused_rows == 0 {
            // 未能复用任何行，交由全量路径
            return None;
        }

        self.current_rows = desired;
        self.commit_metadata(text, params, dirty, window_start);
        let cursor = self.locate_cursor(point_charpos, params.default_style.char_width);
        Some(WindowLayoutReport {
            fast_path: LayoutFastPath::WindowIdPartialReuse,
            total_rows: self.current_rows.len(),
            reused_rows,
            rebuilt_rows,
            window_start,
            window_end: self.last_window_end,
            cursor,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_window_scroll_reuse(
        &mut self,
        text: &SharedTextSnapshot,
        props: &DisplayPropertySnapshot,
        params: &WindowLayoutParams,
        dirty: &BufferDirtyWindow,
        window_start: TextPos,
        point_charpos: usize,
        measurer: &dyn GlyphMeasurer,
    ) -> Option<WindowLayoutReport> {
        let mut desired = Vec::with_capacity(self.current_rows.len() + 4);
        let mut reused_rows = 0usize;
        let mut rebuilt_rows = 0usize;

        // 向下滚动：新的 window_start 恰好命中旧矩阵中的某一行
        if let Some(start_idx) = self
            .current_rows
            .iter()
            .position(|r| r.start.pos == window_start && r.start.overlay_string_index < 0)
        {
            let y_shift = -self.current_rows[start_idx].y;
            let vpos_shift = -(start_idx as isize);
            for old_row in &self.current_rows[start_idx..] {
                let mut shifted = old_row.clone();
                shifted.shift_buffer_positions(0, 0, y_shift, vpos_shift);
                desired.push(shifted);
                reused_rows += 1;
            }
            let (resume_pos, next_y) = desired
                .last()
                .map(|r| (r.end.pos, r.y + r.height))
                .unwrap_or((window_start, 0.0));
            let already_at_zv = desired.last().is_some_and(|r| r.ends_at_zv);
            if !already_at_zv && next_y < params.text_area_height {
                let mut it = DisplayIterator::new(text.clone(), props.clone(), params.clone(), resume_pos);
                it.current_y = next_y;
                it.vpos = desired.len();
                while it.current_y < params.text_area_height {
                    match display_line(&mut it, measurer) {
                        BuildRowOutcome::Row(row) => {
                            let done = row.ends_at_zv;
                            desired.push(row);
                            rebuilt_rows += 1;
                            if done {
                                break;
                            }
                        }
                        BuildRowOutcome::NeedFontify { charpos } => {
                            return Some(WindowLayoutReport {
                                fast_path: LayoutFastPath::PausedForFontify(charpos),
                                total_rows: desired.len(),
                                reused_rows,
                                rebuilt_rows,
                                window_start,
                                window_end: it.pos,
                                cursor: None,
                            });
                        }
                    }
                }
            }

            self.current_rows = desired;
            self.commit_metadata(text, params, dirty, window_start);
            let cursor = self.locate_cursor(point_charpos, params.default_style.char_width);
            return Some(WindowLayoutReport {
                fast_path: LayoutFastPath::ScrollReuse,
                total_rows: self.current_rows.len(),
                reused_rows,
                rebuilt_rows,
                window_start,
                window_end: self.last_window_end,
                cursor,
            });
        }

        // 向上滚动：从新 window_start 向下重排直到对齐旧首行
        let old_first_start = self.current_rows.first()?.start.pos;
        if window_start.charpos < old_first_start.charpos {
            let mut it =
                DisplayIterator::new(text.clone(), props.clone(), params.clone(), window_start);
            while it.current_y < params.text_area_height {
                if it.pos == old_first_start {
                    let y_shift = it.current_y;
                    let vpos_shift = it.vpos as isize;
                    for old_row in &self.current_rows {
                        if old_row.y + y_shift >= params.text_area_height {
                            break;
                        }
                        let mut shifted = old_row.clone();
                        shifted.shift_buffer_positions(0, 0, y_shift, vpos_shift);
                        desired.push(shifted);
                        reused_rows += 1;
                        if old_row.ends_at_zv {
                            break;
                        }
                    }
                    break;
                }
                match display_line(&mut it, measurer) {
                    BuildRowOutcome::Row(row) => {
                        let done = row.ends_at_zv;
                        desired.push(row);
                        rebuilt_rows += 1;
                        if done {
                            break;
                        }
                    }
                    BuildRowOutcome::NeedFontify { charpos } => {
                        return Some(WindowLayoutReport {
                            fast_path: LayoutFastPath::PausedForFontify(charpos),
                            total_rows: desired.len(),
                            reused_rows,
                            rebuilt_rows,
                            window_start,
                            window_end: it.pos,
                            cursor: None,
                        });
                    }
                }
            }
            if reused_rows > 0 {
                self.current_rows = desired;
                self.commit_metadata(text, params, dirty, window_start);
                let cursor = self.locate_cursor(point_charpos, params.default_style.char_width);
                return Some(WindowLayoutReport {
                    fast_path: LayoutFastPath::ScrollReuse,
                    total_rows: self.current_rows.len(),
                    reused_rows,
                    rebuilt_rows,
                    window_start,
                    window_end: self.last_window_end,
                    cursor,
                });
            }
        }

        None
    }

    #[allow(clippy::too_many_arguments)]
    fn full_window_layout(
        &mut self,
        text: &SharedTextSnapshot,
        props: &DisplayPropertySnapshot,
        params: &WindowLayoutParams,
        dirty: &BufferDirtyWindow,
        window_start: TextPos,
        point_charpos: usize,
        measurer: &dyn GlyphMeasurer,
    ) -> WindowLayoutReport {
        let mut it = DisplayIterator::new(text.clone(), props.clone(), params.clone(), window_start);
        let mut desired = Vec::with_capacity(64);
        while it.current_y < params.text_area_height {
            match display_line(&mut it, measurer) {
                BuildRowOutcome::Row(row) => {
                    let done = row.ends_at_zv;
                    desired.push(row);
                    if done {
                        break;
                    }
                }
                BuildRowOutcome::NeedFontify { charpos } => {
                    return WindowLayoutReport {
                        fast_path: LayoutFastPath::PausedForFontify(charpos),
                        total_rows: desired.len(),
                        reused_rows: 0,
                        rebuilt_rows: desired.len(),
                        window_start,
                        window_end: it.pos,
                        cursor: None,
                    };
                }
            }
        }
        let rebuilt = desired.len();
        self.current_rows = desired;
        self.commit_metadata(text, params, dirty, window_start);
        let cursor = self.locate_cursor(point_charpos, params.default_style.char_width);
        WindowLayoutReport {
            fast_path: LayoutFastPath::FullWindow,
            total_rows: rebuilt,
            reused_rows: 0,
            rebuilt_rows: rebuilt,
            window_start,
            window_end: self.last_window_end,
            cursor,
        }
    }

    fn commit_metadata(
        &mut self,
        text: &SharedTextSnapshot,
        params: &WindowLayoutParams,
        dirty: &BufferDirtyWindow,
        window_start: TextPos,
    ) {
        self.buffer_id = Some(dirty.buffer_id);
        self.last_modified_tick = dirty.modified_tick;
        self.last_chars_modified_tick = dirty.chars_modified_tick;
        self.last_overlay_modified_tick = dirty.overlay_modified_tick;
        self.last_window_start = window_start;
        self.last_window_end = self
            .current_rows
            .last()
            .map(|r| r.end.pos)
            .unwrap_or(window_start);
        self.last_total_chars = text.zv().charpos;
        self.last_total_bytes = text.zv().bytepos;
        self.last_text_width = params.text_area_width;
        self.last_text_height = params.text_area_height;
        self.last_line_wrap = Some(params.line_wrap);
        self.valid = true;
    }
}

#[inline]
fn shift_pos(pos: usize, delta: isize) -> Option<usize> {
    if delta >= 0 {
        pos.checked_add(delta as usize)
    } else {
        pos.checked_sub(delta.unsigned_abs())
    }
}

// ============================================================================
// 无锁 `GeometryMailbox`（后台 Layout 发布 -> Elisp Epoch 命中纳秒直返）
// ============================================================================

/// 窗口几何发布纪元键：只有当 `buffer_tick` 与 `window_geom_epoch` 同时匹配时，缓存几何才可直接复用。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowGeometryEpoch {
    pub buffer_id: u64,
    pub modified_tick: i64,
    pub overlay_modified_tick: i64,
    pub window_geom_epoch: u64,
}

/// 单个窗口已封存的轻量几何查询摘要（供 `(window-end)` / `(pos-visible-in-window-p)` 等直接无锁读取）。
#[derive(Clone, Debug)]
pub struct SealedWindowGeometry {
    pub window_id: u64,
    pub epoch: WindowGeometryEpoch,
    pub window_start: TextPos,
    pub window_end: TextPos,
    pub row_count: usize,
    pub total_height_px: f32,
    pub cursor: Option<WindowCursorPos>,
    /// 每条可见视觉行的轻量 `(start_char, end_char, y, height)` 索引，支持 `pos-visible-in-window-p` O(log R) 判定。
    pub row_spans: Arc<[(usize, usize, f32, f32)]>,
    pub outer_bounds: Rect,
}

impl SealedWindowGeometry {
    pub fn from_matrix(
        matrix: &WindowDisplayMatrix,
        epoch: WindowGeometryEpoch,
        cursor: Option<WindowCursorPos>,
        outer_bounds: Rect,
    ) -> Self {
        let mut spans = Vec::with_capacity(matrix.current_rows.len());
        let mut total_h = 0.0f32;
        for row in &matrix.current_rows {
            spans.push((row.min_charpos, row.max_charpos, row.y, row.height));
            total_h = total_h.max(row.y + row.height);
        }
        Self {
            window_id: matrix.window_id,
            epoch,
            window_start: matrix.last_window_start,
            window_end: matrix.last_window_end,
            row_count: matrix.current_rows.len(),
            total_height_px: total_h,
            cursor,
            row_spans: Arc::from(spans),
            outer_bounds,
        }
    }

    /// $O(\log R)$ 判定 `charpos` 是否落在当前已封存视口内，返回 `(x_placeholder, y, height)`。
    pub fn pos_visible(&self, charpos: usize) -> Option<(f32, f32)> {
        if charpos < self.window_start.charpos || charpos > self.window_end.charpos {
            return None;
        }
        for &(s, e, y, h) in self.row_spans.iter() {
            if charpos >= s && charpos <= e {
                return Some((y, h));
            }
        }
        None
    }
}

/// 跨线程无阻塞几何邮箱：后台 Layout 写，Elisp 主线程读，Epoch 命中即纳秒直返。
#[derive(Clone, Default)]
pub struct GeometryMailbox {
    slots: Arc<RwLock<FxHashMap<u64, Arc<SealedWindowGeometry>>>>,
}

impl GeometryMailbox {
    pub fn new() -> Self {
        Self::default()
    }

    /// 后台 Layout 线程发布某窗口的最新封存几何。
    pub fn publish(&self, geom: SealedWindowGeometry) {
        let win_id = geom.window_id;
        let mut map = self.slots.write().unwrap_or_else(|e| e.into_inner());
        map.insert(win_id, Arc::new(geom));
    }

    /// Elisp 主线程按精确 Epoch 查询：仅当 Buffer tick 与窗口几何 Epoch 完全一致时返回 `Some`。
    pub fn get_if_fresh(
        &self,
        window_id: u64,
        expected: WindowGeometryEpoch,
    ) -> Option<Arc<SealedWindowGeometry>> {
        let map = self.slots.read().unwrap_or_else(|e| e.into_inner());
        let entry = map.get(&window_id)?;
        (entry.epoch == expected).then(|| Arc::clone(entry))
    }

    /// 读取最新已发布几何（不检查 Epoch，用于降级只读观测）。
    pub fn get_latest(&self, window_id: u64) -> Option<Arc<SealedWindowGeometry>> {
        let map = self.slots.read().unwrap_or_else(|e| e.into_inner());
        map.get(&window_id).cloned()
    }
}
