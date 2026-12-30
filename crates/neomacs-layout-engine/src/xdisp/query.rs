//! 新一代直出 Scene IR 管线的同步窗口几何查询（`query_window`）与共享快照导出器。
//!
//! 将 `window-end`、`vertical-motion`、`line-move-visual`、`pos-visible-in-window-p`、
//! `posn-at-point`、`posn-at-x-y`、`window-text-pixel-size` 与像素/行翻页等全部 11 种
//! [`WindowLayoutQueryScope`] 统一收口到 [`BodyBlockModel`] + [`XdispSceneComposer`]，
//! 与主 GUI 渲染帧共用同一套折行、截断、overlay、`'display`、不可见折叠与逐字符锚点口径，
//! 彻底消除双引擎几何分歧。

use std::sync::Arc;

use neomacs_display_protocol::font::FontCatalogGeneration;
use neomacs_display_protocol::frame_glyphs::{
    PresentedCellOrigin, PresentedWindowRegions,
};
use neomacs_display_protocol::posn_object_extent::PosnPointRole;
use neomacs_display_protocol::types::{DisplayFrameId, DisplayWindowId, Rect};
use neovm_core::buffer::position::{CharPos0, LispCharPos1};
use neovm_core::buffer::{BufferId, EmacsBytePos, EmacsByteRange};
use neovm_core::emacs_core::eval::Context;
use neovm_core::emacs_core::intern::intern;
use neovm_core::emacs_core::Value;
use neovm_core::mv::MvStep;
use neovm_core::window::display::WindowDisplayContextExt;
use neovm_core::window::{
    DisplayPointSnapshot, DisplayRowSnapshot, FrameId, MatrixRow0, PresentedBodyRowSnapshot,
    SnapshotContentKind, WindowDisplaySnapshot, WindowEndRecord, WindowId, WindowLayoutBackend,
    WindowLayoutQuery, WindowLayoutQueryFailure, WindowLayoutQueryScope,
};

use crate::font::metrics::FontMetricsService;
use crate::font::sizing::FontSizing;
use crate::neovm_bridge::{frame_params_from_neovm, visible_display_value};

use super::body_view::{
    BlockSlot, BodyLayoutContext, BodyVisualLine, layout_byte_range_blocks,
};
use super::iterator::LineWrapMode;
use super::scene_assets::collect_window_render_assets;
use super::scene_composer::{
    CachedFramePalette, FrameMetaSnapshot, PaletteCacheKey, XdispSceneComposer,
    build_empty_buffer_affix_rows, build_frame_palette, expand_viewport_end_aligned,
    seek_start_leaf,
};
use super::window_manager::WindowManager;

/// 共享的 [`WindowDisplaySnapshot`] 行与逐字符点位导出器。
///
/// 由主渲染帧（[`XdispSceneComposer::prepare_frame_scene`]）与同步几何查询（[`query_window_layout`]）
/// 共用，确保 `DisplayRowSnapshot`、`PresentedBodyRowSnapshot`、`DisplayPointSnapshot` 遵循完全一致的
/// GNU Emacs 坐标与位置契约：
/// - `DisplayRowSnapshot::y` 与 `DisplayPointSnapshot::y` 均为**相对窗口顶边**像素偏移；
/// - `PresentedBodyRowSnapshot::body_y` 为相对正文区顶边像素偏移；
/// - `DisplayPointSnapshot::x` 为相对正文区左边像素偏移；
/// - `start_buffer_pos` / `end_buffer_pos` 遵循 1-based 闭区间语义（换行行末停在 `\n` 上，
///   软折行末停在本行最后一个源字符，截断行末停在最后可见字符且由 `truncated_end_buffer_pos`
///   记录截断逻辑行尾，EOB 无尾换行行包含 `InsertionBoundary`）。
pub(super) struct SnapshotRowBuilder {
    window_top: f32,
    text_body_y: f32,
    char_w: f32,
    emit_points: bool,
    pub(super) body_rows: Vec<PresentedBodyRowSnapshot>,
    pub(super) rows: Vec<DisplayRowSnapshot>,
    pub(super) points: Vec<DisplayPointSnapshot>,
    pub(super) trailing_newline_ascent: Option<i64>,
}

impl SnapshotRowBuilder {
    pub(super) fn new(window_top: f32, text_body_y: f32, char_w: f32, emit_points: bool) -> Self {
        Self {
            window_top,
            text_body_y,
            char_w: char_w.max(1.0),
            emit_points,
            body_rows: Vec::new(),
            rows: Vec::new(),
            points: Vec::new(),
            trailing_newline_ascent: None,
        }
    }

    #[inline]
    fn push_point(&mut self, pt: DisplayPointSnapshot) {
        if !self.emit_points {
            return;
        }
        // 同位置同坐标去重，保持 `points` 按 `buffer_pos` 单调非减，满足 `point_for_buffer_pos` 二分查找。
        if let Some(last) = self.points.last()
            && last.buffer_pos == pt.buffer_pos
            && last.row == pt.row
            && last.x == pt.x
        {
            return;
        }
        self.points.push(pt);
    }

    /// 导出单条 [`BodyVisualLine`] 到快照行与逐字符点位表。
    ///
    /// - `line_abs_c0..line_abs_c1`：本行在缓冲区中的 0-based 半开字符区间；
    /// - `walk_end_char`：本次遍历的可访问字符上界（普通查询为 `zv_char`，`TextExtent` 为 `end - 1`）；
    /// - `clamp_end_char`：若为 `Some(e)`，丢弃 `abs_c >= e` 的锚点，确保所有点 `<= e + 1`（`TextExtent`）。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_visual_line(
        &mut self,
        row_slot: u32,
        cur_y: f32,
        row_h: f32,
        line: &BodyVisualLine,
        line_abs_c0: usize,
        line_abs_c1: usize,
        walk_end_char: usize,
        clamp_end_char: Option<usize>,
    ) {
        let row_i64 = row_slot as i64;
        let y_win = (cur_y - self.window_top).round() as i64;
        let body_y = (cur_y - self.text_body_y).round() as i64;
        let row_h_i64 = row_h.round().max(1.0) as i64;
        let end_x_i64 = line.width_px.round() as i64;
        let end_col_i64 = (line.width_px / self.char_w).round().max(0.0) as i64;

        let effective_c1 = clamp_end_char.map_or(line_abs_c1, |e| line_abs_c1.min(e));
        let start_lisp = LispCharPos1::from_one_based_usize(line_abs_c0 + 1);
        let reached_walk_end = !line.ends_at_newline && effective_c1 >= walk_end_char;

        let mut last_visible_anchor_c: Option<usize> = None;

        // 1. 导出逐字符/替换段锚点
        for a in line.char_anchors.iter() {
            let abs_c = line_abs_c0 + a.rel_start as usize;
            if clamp_end_char.is_some_and(|e| abs_c >= e) {
                break;
            }
            let anchor_last_c = line_abs_c0
                + a.rel_end.saturating_sub(1).max(a.rel_start) as usize;
            let anchor_last_c = clamp_end_char
                .map_or(anchor_last_c, |e| anchor_last_c.min(e.saturating_sub(1).max(abs_c)));
            last_visible_anchor_c = Some(anchor_last_c);

            if self.emit_points {
                let x_i64 = a.x.round() as i64;
                let w_i64 = a.cursor_w.max(0.0).round() as i64;
                let col_i64 = (a.x / self.char_w).round().max(0.0) as i64;
                self.push_point(DisplayPointSnapshot {
                    buffer_pos: LispCharPos1::from_one_based_usize(abs_c + 1),
                    role: PosnPointRole::Glyph,
                    x: x_i64,
                    y: y_win,
                    width: w_i64,
                    height: row_h_i64,
                    row: row_i64,
                    col: col_i64,
                });
            }
        }

        // 2. 导出行尾换行符 terminator 点或可访问结尾（EOB / TextExtent::end）插入边界点
        let mut emitted_eob_boundary = false;
        if !line.truncated && line.ends_at_newline && effective_c1 > line_abs_c0 {
            let nl_c = effective_c1 - 1;
            if clamp_end_char.is_none_or(|e| nl_c < e) {
                self.trailing_newline_ascent = Some(line.ascent_px.round().max(1.0) as i64);
                let nl_lisp = LispCharPos1::from_one_based_usize(nl_c + 1);
                if self.emit_points {
                    self.push_point(DisplayPointSnapshot {
                        buffer_pos: nl_lisp,
                        role: PosnPointRole::Glyph,
                        x: end_x_i64,
                        y: y_win,
                        width: self.char_w.round().max(1.0) as i64,
                        height: row_h_i64,
                        row: row_i64,
                        col: end_col_i64,
                    });
                }
            }
        } else if !line.truncated && reached_walk_end {
            let eob_lisp = LispCharPos1::from_one_based_usize(walk_end_char + 1);
            emitted_eob_boundary = true;
            if self.emit_points {
                self.push_point(DisplayPointSnapshot {
                    buffer_pos: eob_lisp,
                    role: PosnPointRole::InsertionBoundary,
                    x: end_x_i64,
                    y: y_win,
                    width: self.char_w.round().max(1.0) as i64,
                    height: row_h_i64,
                    row: row_i64,
                    col: end_col_i64,
                });
            }
        }

        // 3. 计算 GNU 契约的 `end_buffer_pos` 与 `truncated_end_buffer_pos`
        let (end_lisp, truncated_end_lisp) = if line.truncated {
            let vis_c = last_visible_anchor_c.unwrap_or(line_abs_c0);
            let trunc_c = if effective_c1 > line_abs_c0 {
                effective_c1 - 1
            } else {
                line_abs_c0
            };
            (
                LispCharPos1::from_one_based_usize(vis_c + 1),
                Some(LispCharPos1::from_one_based_usize(trunc_c + 1)),
            )
        } else if emitted_eob_boundary {
            (LispCharPos1::from_one_based_usize(walk_end_char + 1), None)
        } else if effective_c1 > line_abs_c0 {
            // 无论换行结束（`\n` 在 `effective_c1 - 1`）还是软折行（末字符在 `effective_c1 - 1`），
            // 1-based 闭区间末位置都精确为 `(effective_c1 - 1) + 1 = effective_c1`。
            (LispCharPos1::from_one_based_usize(effective_c1), None)
        } else {
            (start_lisp, None)
        };

        self.body_rows.push(PresentedBodyRowSnapshot {
            output_row: row_i64,
            body_row: row_i64,
            body_y,
        });
        self.rows.push(DisplayRowSnapshot {
            row: row_i64,
            y: y_win,
            height: row_h_i64,
            extra_line_spacing: 0,
            start_x: 0,
            start_col: 0,
            end_x: end_x_i64,
            end_col: end_col_i64,
            start_buffer_pos: Some(start_lisp),
            end_buffer_pos: Some(end_lisp),
            truncated_end_buffer_pos: truncated_end_lisp,
            ..DisplayRowSnapshot::default()
        });
    }

    /// 导出空缓冲或末尾换行后 EOB 处（或 `TextExtent` 零长区间）的插入边界行。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_eob_empty_row(
        &mut self,
        row_slot: u32,
        cur_y: f32,
        row_h: f32,
        line_number_width_px: f32,
        pos_lisp: LispCharPos1,
    ) {
        let row_i64 = row_slot as i64;
        let y_win = (cur_y - self.window_top).round() as i64;
        let body_y = (cur_y - self.text_body_y).round() as i64;
        let row_h_i64 = row_h.round().max(1.0) as i64;
        let x_i64 = line_number_width_px.round().max(0.0) as i64;
        let col_i64 = (line_number_width_px / self.char_w).round().max(0.0) as i64;

        self.body_rows.push(PresentedBodyRowSnapshot {
            output_row: row_i64,
            body_row: row_i64,
            body_y,
        });
        self.rows.push(DisplayRowSnapshot {
            row: row_i64,
            y: y_win,
            height: row_h_i64,
            extra_line_spacing: 0,
            start_x: 0,
            start_col: 0,
            end_x: x_i64,
            end_col: col_i64,
            start_buffer_pos: Some(pos_lisp),
            end_buffer_pos: Some(pos_lisp),
            truncated_end_buffer_pos: None,
            ..DisplayRowSnapshot::default()
        });
        self.push_point(DisplayPointSnapshot {
            buffer_pos: pos_lisp,
            role: PosnPointRole::InsertionBoundary,
            x: x_i64,
            y: y_win,
            width: self.char_w.round().max(1.0) as i64,
            height: row_h_i64,
            row: row_i64,
            col: col_i64,
        });
    }

    /// 导出空缓冲零宽 overlay `before-string`/`after-string` 虚拟行。
    pub(super) fn push_virtual_affix_row(
        &mut self,
        row_slot: u32,
        cur_y: f32,
        row_h: f32,
        row_w: f32,
        anchor_lisp: LispCharPos1,
    ) {
        let row_i64 = row_slot as i64;
        let y_win = (cur_y - self.window_top).round() as i64;
        let body_y = (cur_y - self.text_body_y).round() as i64;
        let row_h_i64 = row_h.round().max(1.0) as i64;
        let end_x_i64 = row_w.round() as i64;
        let end_col_i64 = (row_w / self.char_w).round().max(0.0) as i64;

        self.body_rows.push(PresentedBodyRowSnapshot {
            output_row: row_i64,
            body_row: row_i64,
            body_y,
        });
        self.rows.push(DisplayRowSnapshot {
            row: row_i64,
            y: y_win,
            height: row_h_i64,
            extra_line_spacing: 0,
            start_x: 0,
            start_col: 0,
            end_x: end_x_i64,
            end_col: end_col_i64,
            start_buffer_pos: Some(anchor_lisp),
            end_buffer_pos: Some(anchor_lisp),
            truncated_end_buffer_pos: None,
            ..DisplayRowSnapshot::default()
        });
        if row_slot == 0 {
            self.push_point(DisplayPointSnapshot {
                buffer_pos: anchor_lisp,
                role: PosnPointRole::InsertionBoundary,
                x: 0,
                y: y_win,
                width: self.char_w.round().max(1.0) as i64,
                height: row_h_i64,
                row: row_i64,
                col: 0,
            });
        }
    }

    /// 检查已导出的最后一行是否已覆盖目标 1-based 字符位置 `target`（严格匹配 GNU `has_covered_target`）。
    #[inline]
    pub(super) fn has_covered_target(&self, target: LispCharPos1) -> bool {
        self.rows.last().is_some_and(|row| {
            row.truncated_end_buffer_pos
                .or(row.end_buffer_pos)
                .is_some_and(|end| end >= target)
                || row.start_buffer_pos.is_some_and(|start| start > target)
        })
    }
}

/// 标准化后的同步查询预算与范围参数。
struct NormalizedQueryPlan {
    target_buffer_id: BufferId,
    is_text_extent: bool,
    is_viewport_like: bool,
    explicit_start: Option<LispCharPos1>,
    explicit_end: Option<LispCharPos1>,
    explicit_width: Option<f32>,
    max_rows: Option<usize>,
    max_height_px: Option<f32>,
    stop_after: Option<LispCharPos1>,
    content_kind: SnapshotContentKind,
}

impl NormalizedQueryPlan {
    fn from_scope(live_buffer_id: BufferId, scope: WindowLayoutQueryScope) -> Self {
        let content_kind = scope.content_kind(WindowLayoutBackend::GraphicalPixels);
        match scope {
            WindowLayoutQueryScope::Viewport => Self {
                target_buffer_id: live_buffer_id,
                is_text_extent: false,
                is_viewport_like: true,
                explicit_start: None,
                explicit_end: None,
                explicit_width: None,
                max_rows: None,
                max_height_px: None, // 运行时填充为 text_body.height
                stop_after: None,
                content_kind,
            },
            WindowLayoutQueryScope::Position { target } => Self {
                target_buffer_id: live_buffer_id,
                is_text_extent: false,
                is_viewport_like: true,
                explicit_start: None,
                explicit_end: None,
                explicit_width: None,
                max_rows: None,
                max_height_px: None, // 运行时填充为 text_body.height
                stop_after: Some(target),
                content_kind,
            },
            WindowLayoutQueryScope::TextExtent {
                buffer,
                start,
                end,
                width,
                height,
            } => Self {
                target_buffer_id: buffer,
                is_text_extent: true,
                is_viewport_like: false,
                explicit_start: Some(start),
                explicit_end: Some(end),
                explicit_width: Some(width.map_or(i32::MAX as f32, |w| (w as f32).max(0.0))),
                max_rows: None,
                max_height_px: height.map(|h| h.get() as f32),
                stop_after: None,
                content_kind,
            },
            WindowLayoutQueryScope::Rows { start, count }
            | WindowLayoutQueryScope::RowGeometry { start, count } => Self {
                target_buffer_id: live_buffer_id,
                is_text_extent: false,
                is_viewport_like: false,
                explicit_start: Some(start),
                explicit_end: None,
                explicit_width: None,
                max_rows: Some(count.get()),
                max_height_px: None,
                stop_after: None,
                content_kind,
            },
            WindowLayoutQueryScope::RowsUntil {
                start,
                count,
                stop_after,
            }
            | WindowLayoutQueryScope::RowGeometryUntil {
                start,
                count,
                stop_after,
            } => Self {
                target_buffer_id: live_buffer_id,
                is_text_extent: false,
                is_viewport_like: false,
                explicit_start: Some(start),
                explicit_end: None,
                explicit_width: None,
                max_rows: Some(count.get()),
                max_height_px: None,
                stop_after: Some(stop_after),
                content_kind,
            },
            WindowLayoutQueryScope::Pixels { start, height }
            | WindowLayoutQueryScope::PixelsGeometry { start, height } => Self {
                target_buffer_id: live_buffer_id,
                is_text_extent: false,
                is_viewport_like: false,
                explicit_start: Some(start),
                explicit_end: None,
                explicit_width: None,
                max_rows: None,
                max_height_px: Some(height.get() as f32),
                stop_after: None,
                content_kind,
            },
            WindowLayoutQueryScope::PixelsUntil {
                start,
                height,
                stop_after,
            }
            | WindowLayoutQueryScope::PixelsGeometryUntil {
                start,
                height,
                stop_after,
            } => Self {
                target_buffer_id: live_buffer_id,
                is_text_extent: false,
                is_viewport_like: false,
                explicit_start: Some(start),
                explicit_end: None,
                explicit_width: None,
                max_rows: None,
                max_height_px: Some(height.get() as f32),
                stop_after: Some(stop_after),
                content_kind,
            },
        }
    }
}

impl XdispSceneComposer {
    /// 新一代直出 Scene IR 管线的同步单窗几何查询入口（复现热调色板与热 `BodyView` 块缓存）。
    ///
    /// 严格遵守只读观测契约：
    /// - 绝不修改 `window-start`、`window-point`、`vscroll`、`hscroll`；
    /// - 绝不发布 frame presentation，也不覆盖 `Frame::redisplay_snapshot`；
    /// - 绝不污染 `WindowManager` 主渲染槽的 `demand` 与已提交块缓存。
    #[allow(clippy::too_many_arguments)]
    pub fn query_window_layout(
        &mut self,
        evaluator: &mut Context,
        wm: Option<&WindowManager>,
        font_metrics: Option<&mut FontMetricsService>,
        font_sizing: FontSizing,
        frame_id: FrameId,
        window_id: WindowId,
        scope: WindowLayoutQueryScope,
    ) -> Result<WindowLayoutQuery, WindowLayoutQueryFailure> {
        query_window_layout_impl(
            Some(self),
            evaluator,
            wm,
            font_metrics,
            font_sizing,
            frame_id,
            window_id,
            scope,
        )
    }

    /// 无状态同步单窗几何查询入口（供外层 `prepare_frame_inc_scene_ir` 处于 `InPass` 重入回调期间调用）。
    ///
    /// 不借用任何持久化 `WindowManager` 或 `XdispSceneComposer` 状态，完全消除重入借用冲突与误报 `LayoutBusy`。
    #[allow(clippy::too_many_arguments)]
    pub fn query_window_layout_stateless(
        evaluator: &mut Context,
        font_metrics: Option<&mut FontMetricsService>,
        font_sizing: FontSizing,
        frame_id: FrameId,
        window_id: WindowId,
        scope: WindowLayoutQueryScope,
    ) -> Result<WindowLayoutQuery, WindowLayoutQueryFailure> {
        query_window_layout_impl(
            None,
            evaluator,
            None,
            font_metrics,
            font_sizing,
            frame_id,
            window_id,
            scope,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn query_window_layout_impl(
    mut composer: Option<&mut XdispSceneComposer>,
    evaluator: &mut Context,
    wm: Option<&WindowManager>,
    mut font_metrics: Option<&mut FontMetricsService>,
    font_sizing: FontSizing,
    frame_id: FrameId,
    window_id: WindowId,
    scope: WindowLayoutQueryScope,
) -> Result<WindowLayoutQuery, WindowLayoutQueryFailure> {
    // 1. 读取帧几何与 Face 调色板（有 composer 时直接 O(1) 复用热调色板；无 composer 时按需现建）
    evaluator.sync_runtime_faces_for_frame(frame_id);
    let has_font_metrics = font_metrics.is_some();

    let Some(frame_snapshot) = ({
        let frame = evaluator.frame_manager().get(frame_id);
        frame.map(|frame| {
            let vars = evaluator.variables();
            let params = frame_params_from_neovm(frame, evaluator.face_table(), vars);
            FrameMetaSnapshot {
                width_px: (frame.width as f32).max(1.0),
                height_px: (frame.height as f32).max(1.0),
                char_width: frame.char_width.max(1.0),
                char_height: frame.char_height.max(1.0),
                font_pixel_size: if has_font_metrics {
                    frame.font_pixel_size.max(6.0)
                } else {
                    frame.font_pixel_size.max(1.0)
                },
                selected_window: frame.selected_window,
                window_system: frame
                    .effective_window_system()
                    .and_then(|v| v.as_bare_symbol_name().map(str::to_owned)),
                parent_frame: frame.parent_frame.as_frame_id().map(DisplayFrameId::new),
                left_pos: frame.left_pos as f32,
                top_pos: frame.top_pos as f32,
                z_order: frame.z_order,
                default_bg_pixel: params.background,
                default_fg_pixel: evaluator
                    .face_table()
                    .get_fixed(&crate::fixed_symbols::DEFAULT_FACE)
                    .and_then(|f| f.foreground)
                    .map(|c| ((c.r as u32) << 16) | ((c.g as u32) << 8) | (c.b as u32))
                    .unwrap_or(0x0000_0000),
                vertical_border_fg: params.vertical_border_fg,
                zero_width_vertical_border_edge: params.zero_width_vertical_border_edge,
                near_same_threshold: params.face_near_same_color_threshold,
                image_scale_environment: params.image_scale_environment,
            }
        })
    }) else {
        return Ok(WindowLayoutQuery::new(LispCharPos1::ONE, None));
    };

    let face_change_count = evaluator.frame_face_change_count(frame_id);
    let font_catalog_gen = font_metrics
        .as_deref()
        .map_or(FontCatalogGeneration::default(), |fm| {
            fm.font_catalog_generation()
        });
    let palette_key = PaletteCacheKey {
        face_change_count,
        font_catalog_gen,
        font_pixel_size_bits: frame_snapshot.font_pixel_size.to_bits(),
        char_width_bits: frame_snapshot.char_width.to_bits(),
        char_height_bits: frame_snapshot.char_height.to_bits(),
        default_bg: frame_snapshot.default_bg_pixel,
        default_fg: frame_snapshot.default_fg_pixel,
        has_font_metrics,
    };

    let mut ephemeral_palette: Option<CachedFramePalette> = None;
    let cached_palette: &mut CachedFramePalette = if let Some(comp) = composer.as_deref_mut() {
        let need_rebuild = comp
            .palette_cache
            .get(&frame_id)
            .is_none_or(|c| c.key != palette_key);
        if need_rebuild {
            let built = build_frame_palette(
                evaluator,
                font_metrics.as_deref_mut(),
                font_sizing,
                &frame_snapshot,
                palette_key,
                comp.palette_cache.get(&frame_id),
            );
            comp.palette_cache.insert(frame_id, built);
        }
        comp.palette_cache
            .get_mut(&frame_id)
            .expect("palette just inserted")
    } else {
        ephemeral_palette.insert(build_frame_palette(
            evaluator,
            font_metrics.as_deref_mut(),
            font_sizing,
            &frame_snapshot,
            palette_key,
            None,
        ))
    };

    let palette_arc = Arc::clone(&cached_palette.registry.palette);
    let palette_hash = cached_palette.registry.palette.semantic_hash;
    let default_bg = cached_palette.default_bg;
    let line_number_style = cached_palette.line_number_style;
    let line_number_current_style = cached_palette.line_number_current_style;
    let line_h = cached_palette.registry.palette.line_height.max(1.0);
    let char_w = cached_palette.registry.palette.char_width.max(1.0);

    // 2. 提取目标窗口的几何与显示配置
    let Some((
        is_minibuffer,
        is_selected,
        outer_bounds,
        live_buf_id,
        raw_start_char,
        raw_win_point,
        left_fringe_px,
        right_fringe_px,
        left_margin_cols,
        right_margin_cols,
        fringes_outside_margins,
    )) = ({
        let frame = evaluator.frame_manager().get(frame_id);
        frame.and_then(|frame| {
            let win = frame.find_window(window_id)?;
            let is_mini = frame.minibuffer_window == Some(window_id);
            let is_sel = frame.selected_window == window_id;
            let b = win.bounds();
            let bid = win.buffer_id()?;
            let start_c = win
                .window_start()
                .map(|p| p.to_one_based_usize().saturating_sub(1))
                .unwrap_or(0);
            let (wpt, lm_cols, rm_cols) = match win {
                neovm_core::window::Window::Leaf { point, margins, .. } => (
                    point.to_one_based_usize().saturating_sub(1),
                    if is_mini { 0 } else { margins.left() },
                    if is_mini { 0 } else { margins.right() },
                ),
                _ => (0, 0, 0),
            };
            let (lf, rf, outside) = if is_mini {
                (0.0f32, 0.0f32, true)
            } else {
                let disp = win.display();
                let raw_l = disp.map_or(-1, |d| d.left_fringe_width);
                let raw_r = disp.map_or(-1, |d| d.right_fringe_width);
                let outside = disp.map_or(true, |d| d.fringes_outside_margins);
                let def_l = frame
                    .known_parameter(neovm_core::window::FrameParam::LeftFringe)
                    .and_then(|v| v.as_fixnum())
                    .map_or(8, |n| n.max(0) as i32);
                let def_r = frame
                    .known_parameter(neovm_core::window::FrameParam::RightFringe)
                    .and_then(|v| v.as_fixnum())
                    .map_or(8, |n| n.max(0) as i32);
                let l = if raw_l < 0 { def_l } else { raw_l } as f32;
                let r = if raw_r < 0 { def_r } else { raw_r } as f32;
                (l, r, outside)
            };
            Some((
                is_mini,
                is_sel,
                Rect::new(
                    b.x.max(0.0),
                    b.y.max(0.0),
                    b.width.max(0.0),
                    b.height.max(0.0),
                ),
                bid,
                start_c,
                wpt,
                lf,
                rf,
                lm_cols,
                rm_cols,
                outside,
            ))
        })
    }) else {
        return Ok(WindowLayoutQuery::new(LispCharPos1::ONE, None));
    };

    let plan = NormalizedQueryPlan::from_scope(live_buf_id, scope);
    let buf_id = plan.target_buffer_id;

    // 窗口 chrome 与正文几何划区（与 prepare_frame_scene 100% 同口径）
    let tab_line_format_sym = intern("tab-line-format");
    let header_line_format_sym = intern("header-line-format");
    let mode_line_format_sym = intern("mode-line-format");
    let truncate_lines_sym = intern("truncate-lines");
    let word_wrap_sym = intern("word-wrap");
    let word_wrap_by_category_sym = intern("word-wrap-by-category");
    let tab_width_sym = intern("tab-width");

    let has_tab_line = if is_minibuffer || plan.is_text_extent {
        false
    } else {
        let fmt = visible_display_value(evaluator, buf_id, tab_line_format_sym)
            .unwrap_or(Value::NIL);
        !fmt.is_nil() && outer_bounds.height >= line_h * 3.0
    };
    let tab_line_h = if has_tab_line { line_h } else { 0.0 };
    let rem_after_tab = (outer_bounds.height - tab_line_h).max(0.0);

    let has_header_line = if is_minibuffer || plan.is_text_extent {
        false
    } else {
        let fmt = visible_display_value(evaluator, buf_id, header_line_format_sym)
            .unwrap_or(Value::NIL);
        !fmt.is_nil() && rem_after_tab >= line_h * 2.5
    };
    let header_line_h = if has_header_line { line_h } else { 0.0 };
    let rem_after_top = (rem_after_tab - header_line_h).max(0.0);

    let has_mode_line = if is_minibuffer || plan.is_text_extent {
        false
    } else {
        let fmt = evaluator
            .buffer_manager()
            .get(buf_id)
            .and_then(|b| b.buffer_local_value_id(mode_line_format_sym))
            .or_else(|| visible_display_value(evaluator, buf_id, mode_line_format_sym))
            .unwrap_or(Value::NIL);
        !fmt.is_nil() && rem_after_top >= line_h * 1.5
    };
    let mode_line_h = if has_mode_line {
        line_h.min(rem_after_top)
    } else {
        0.0
    };
    let body_h = (rem_after_top - mode_line_h).max(0.0);
    let body_y = outer_bounds.y + tab_line_h + header_line_h;

    let (lf_w, rf_w) = if !is_minibuffer
        && !plan.is_text_extent
        && outer_bounds.width > left_fringe_px + right_fringe_px + char_w * 2.0
    {
        (left_fringe_px, right_fringe_px)
    } else {
        (0.0, 0.0)
    };
    let raw_lm_w = (left_margin_cols as f32) * char_w;
    let raw_rm_w = (right_margin_cols as f32) * char_w;
    let avail_after_fringes = (outer_bounds.width - lf_w - rf_w).max(0.0);
    let (lm_w, rm_w) = if !is_minibuffer
        && !plan.is_text_extent
        && raw_lm_w + raw_rm_w + char_w * 2.0 <= avail_after_fringes
    {
        (raw_lm_w, raw_rm_w)
    } else if !is_minibuffer && !plan.is_text_extent && (raw_lm_w > 0.0 || raw_rm_w > 0.0) {
        let budget = (avail_after_fringes - char_w * 2.0).max(0.0);
        let lm = raw_lm_w.min(budget);
        let rm = raw_rm_w.min((budget - lm).max(0.0));
        (lm, rm)
    } else {
        (0.0, 0.0)
    };

    let (left_fringe_rect, left_margin_rect, text_body, right_margin_rect, right_fringe_rect) =
        if fringes_outside_margins {
            let lf_r = (lf_w > 0.0 && body_h > 0.0)
                .then(|| Rect::new(outer_bounds.x, body_y, lf_w, body_h));
            let lm_r = (lm_w > 0.0 && body_h > 0.0)
                .then(|| Rect::new(outer_bounds.x + lf_w, body_y, lm_w, body_h));
            let tb = Rect::new(
                outer_bounds.x + lf_w + lm_w,
                body_y,
                (outer_bounds.width - lf_w - rf_w - lm_w - rm_w).max(0.0),
                body_h,
            );
            let rm_r = (rm_w > 0.0 && body_h > 0.0)
                .then(|| Rect::new(tb.right(), body_y, rm_w, body_h));
            let rf_r = (rf_w > 0.0 && body_h > 0.0)
                .then(|| Rect::new(tb.right() + rm_w, body_y, rf_w, body_h));
            (lf_r, lm_r, tb, rm_r, rf_r)
        } else {
            let lm_r = (lm_w > 0.0 && body_h > 0.0)
                .then(|| Rect::new(outer_bounds.x, body_y, lm_w, body_h));
            let lf_r = (lf_w > 0.0 && body_h > 0.0)
                .then(|| Rect::new(outer_bounds.x + lm_w, body_y, lf_w, body_h));
            let tb = Rect::new(
                outer_bounds.x + lm_w + lf_w,
                body_y,
                (outer_bounds.width - lf_w - rf_w - lm_w - rm_w).max(0.0),
                body_h,
            );
            let rf_r = (rf_w > 0.0 && body_h > 0.0)
                .then(|| Rect::new(tb.right(), body_y, rf_w, body_h));
            let rm_r = (rm_w > 0.0 && body_h > 0.0)
                .then(|| Rect::new(tb.right() + rf_w, body_y, rm_w, body_h));
            (lf_r, lm_r, tb, rm_r, rf_r)
        };
    let tab_line_rect = (tab_line_h > 0.0)
        .then(|| Rect::new(outer_bounds.x, outer_bounds.y, outer_bounds.width, tab_line_h));
    let header_line_rect = (header_line_h > 0.0).then(|| {
        Rect::new(
            outer_bounds.x,
            outer_bounds.y + tab_line_h,
            outer_bounds.width,
            header_line_h,
        )
    });
    let mode_line_rect = (mode_line_h > 0.0).then(|| {
        Rect::new(
            outer_bounds.x,
            body_y + body_h,
            outer_bounds.width,
            mode_line_h,
        )
    });

    let effective_width_px = plan
        .explicit_width
        .unwrap_or_else(|| text_body.width.max(1.0));
    let effective_text_body = if plan.is_text_extent {
        Rect::new(
            text_body.x,
            text_body.y,
            effective_width_px,
            plan.max_height_px.unwrap_or(i32::MAX as f32),
        )
    } else {
        text_body
    };

    let truncate_lines = visible_display_value(evaluator, buf_id, truncate_lines_sym)
        .is_some_and(|v| !v.is_nil());
    let word_wrap =
        visible_display_value(evaluator, buf_id, word_wrap_sym).is_some_and(|v| !v.is_nil());
    let word_wrap_by_category = word_wrap
        && visible_display_value(evaluator, buf_id, word_wrap_by_category_sym)
            .is_some_and(|v| !v.is_nil());
    let wrap_mode = if truncate_lines {
        LineWrapMode::Truncate
    } else if word_wrap {
        LineWrapMode::WordWrap
    } else {
        LineWrapMode::WindowWrap
    };
    let tab_width = visible_display_value(evaluator, buf_id, tab_width_sym)
        .and_then(|v| v.as_fixnum())
        .map(|n| n.clamp(1, 64) as u16)
        .unwrap_or(8);

    // 3. 读取目标缓冲区边界、起止位置与快照
    let Some((
        _begv_char,
        begv_byte,
        zv_char,
        zv_byte,
        walk_end_char,
        walk_end_byte,
        start_char,
        start_byte,
        point_byte,
        buf_modiff,
        buf_wal_lsn,
        mut snap,
    )) = ({
        evaluator.edit.buffers.get(buf_id).map(|buf| {
            let total_bytes = buf.total_emacs_byte_end_pos().get();
            let total_chars = buf.total_char_end_pos().get();
            let begv_b = buf.point_min_emacs_byte_pos().get().min(total_bytes);
            let zv_b = buf.point_max_emacs_byte_pos().get().clamp(begv_b, total_bytes);
            let begv_c = buf.point_min_char_pos().get().min(total_chars);
            let zv_c = buf.point_max_char_pos().get().clamp(begv_c, total_chars);

            let walk_end_c = plan
                .explicit_end
                .map(|e| e.to_one_based_usize().saturating_sub(1).clamp(begv_c, zv_c))
                .unwrap_or(zv_c);
            let walk_end_b = buf
                .char_pos_to_emacs_byte_pos_clamped_no_alloc(CharPos0::new(walk_end_c))
                .get()
                .clamp(begv_b, zv_b);

            let start_c = plan
                .explicit_start
                .map(|s| s.to_one_based_usize().saturating_sub(1))
                .unwrap_or(raw_start_char)
                .clamp(begv_c, walk_end_c);
            let start_b = buf
                .char_pos_to_emacs_byte_pos_clamped_no_alloc(CharPos0::new(start_c))
                .get()
                .clamp(begv_b, walk_end_b);

            let pt_c = if !plan.is_text_extent && is_selected {
                buf.point_char_pos().get().clamp(begv_c, zv_c)
            } else {
                raw_win_point.clamp(begv_c, zv_c)
            };
            let pt_b = buf
                .char_pos_to_emacs_byte_pos_clamped_no_alloc(CharPos0::new(pt_c))
                .get()
                .clamp(begv_b, zv_b);

            (
                begv_c,
                begv_b,
                zv_c,
                zv_b,
                walk_end_c,
                walk_end_b,
                start_c,
                start_b,
                pt_b,
                buf.modified_tick() as u64,
                buf.wal_lsn(),
                buf.capture_snapshot(),
            )
        })
    }) else {
        return Ok(WindowLayoutQuery::new(LispCharPos1::ONE, None));
    };

    let height_budget_px = if plan.is_viewport_like {
        Some(text_body.height)
    } else {
        plan.max_height_px
    };

    // 0 高度视口：遵循 GNU 契约，零行直接返回 start 位置
    if plan.is_viewport_like && text_body.height <= 0.0 {
        let start_lisp = LispCharPos1::from_one_based_usize(start_char + 1);
        let z_lisp = LispCharPos1::from_one_based_usize(zv_char + 1);
        let regions = PresentedWindowRegions {
            outer: outer_bounds,
            tab_line: tab_line_rect,
            header_line: header_line_rect,
            left_fringe: left_fringe_rect,
            left_margin: left_margin_rect,
            text_body,
            right_margin: right_margin_rect,
            right_fringe: right_fringe_rect,
            left_margin_columns: left_margin_cols as i64,
            right_margin_columns: right_margin_cols as i64,
            left_scroll_bar: None,
            right_scroll_bar: None,
            horizontal_scroll_bar: None,
            mode_line: mode_line_rect,
            right_divider: None,
            bottom_divider: None,
        };
        let freshness = evaluator.window_display_snapshot_freshness(frame_id, window_id, buf_id);
        let snapshot = WindowDisplaySnapshot {
            window_id,
            content_kind: plan.content_kind,
            cell_origin: neovm_core::window::geometry::CellOrigin::new(
                (outer_bounds.x / char_w).floor().max(0.0) as i64,
                (outer_bounds.y / line_h).floor().max(0.0) as i64,
            ),
            regions,
            regions_materialized: true,
            text_area_left_offset: (text_body.x - outer_bounds.x).round() as i64,
            mode_line_height: mode_line_rect.map_or(0, |r| r.height.round() as i64),
            header_line_height: header_line_rect.map_or(0, |r| r.height.round() as i64),
            tab_line_height: tab_line_rect.map_or(0, |r| r.height.round() as i64),
            buffer_modiff: Some(buf_modiff as i64),
            layout_freshness: freshness,
            window_end_record: Some(WindowEndRecord::from_positions(
                z_lisp,
                EmacsBytePos::new(zv_byte),
                start_lisp,
                EmacsBytePos::new(start_byte),
                MatrixRow0::new(0),
            )),
            ..WindowDisplaySnapshot::default()
        };
        return Ok(WindowLayoutQuery::new(start_lisp, Some(snapshot)));
    }

    // 4. 构造基础查询循环参数与按需安全点着色探测
    let has_fontify_hooks = !plan.is_text_extent
        && visible_display_value(
            evaluator,
            buf_id,
            crate::fixed_symbols::FONTIFICATION_FUNCTIONS.id(),
        )
        .is_some_and(|v| !v.is_nil());

    let mut snap_builder = SnapshotRowBuilder::new(
        outer_bounds.y,
        text_body.y,
        char_w,
        plan.content_kind.has_points(),
    );

    let mut cur_y = text_body.y;
    let max_bottom_y = height_budget_px.map(|h| text_body.y + h);
    let mut row_count = 0usize;
    let mut last_consumed_char = start_char;
    let mut last_consumed_byte = start_byte;
    let mut last_row_ended_with_nl = false;
    let mut reached_walk_end = start_byte >= walk_end_byte;
    let mut line_number_width_px = 0.0f32;
    let mut stopped_early = false;
    let clamp_end_char = plan.is_text_extent.then_some(walk_end_char);

    let check_budget_exhausted = |row_count: usize, cur_y: f32, builder: &SnapshotRowBuilder| -> bool {
        if let Some(max_r) = plan.max_rows
            && row_count >= max_r
        {
            return true;
        }
        if let Some(max_b) = max_bottom_y
            && cur_y >= max_b
        {
            return true;
        }
        if let Some(target) = plan.stop_after
            && builder.has_covered_target(target)
        {
            return true;
        }
        false
    };

    // 5. 尝试零副作用只读快路径：命中 WindowManager 中已提交的热 BodyView 块
    let mut cur_b = start_byte;
    let can_try_hot_cache = !plan.is_text_extent
        && plan.explicit_width.is_none()
        && (start_byte == begv_byte || snap.text.byte_at(start_byte - 1) == Some(b'\n'));

    if can_try_hot_cache
        && cur_b < walk_end_byte
        && let Some(wm_ref) = wm
        && let Some(win_state) = wm_ref.window(window_id)
        && win_state.buffer_id == buf_id
        && win_state.applied_lsn() == buf_wal_lsn
    {
        let focus = win_state.working_body();
        let ctx_matches = (focus.ctx.text_area_width_px() - effective_width_px).abs() <= 0.5
            && focus.ctx.wrap_mode == wrap_mode
            && focus.ctx.word_wrap_by_category == word_wrap_by_category
            && focus.ctx.tab_width == tab_width
            && focus.ctx.font_epoch == palette_hash
            && focus.ctx.display_vars_hash == palette_hash;
        if ctx_matches {
            if let Some(lnum) = focus.ctx.assets.as_ref().and_then(|a| a.line_numbers) {
                line_number_width_px = lnum.width_px;
            }
            let tree = &focus.view.tree;
            if let Some((start_leaf_idx, prefix, _)) = seek_start_leaf(tree, start_byte) {
                let mut block_abs_byte = prefix.buf_bytes;
                let mut block_abs_char = if snap.is_all_ascii() || !snap.is_multibyte() {
                    block_abs_byte
                } else {
                    snap.text.byte_to_char(block_abs_byte)
                };

                'hot_blocks: for leaf_idx in start_leaf_idx..tree.len() {
                    let Some(leaf) = tree.get(leaf_idx) else {
                        break 'hot_blocks;
                    };
                    match leaf {
                        BlockSlot::Measured(block) => {
                            let block_end_b = block_abs_byte + block.buf_bytes;
                            for line in &block.lines {
                                let rel_b0 = line.byte_start.saturating_sub(block.base_byte);
                                let rel_b1 = line.byte_end.saturating_sub(block.base_byte);
                                let line_abs_b0 = block_abs_byte + rel_b0;
                                let line_abs_b1 = block_abs_byte + rel_b1;
                                let rel_c0 = line.char_start.saturating_sub(block.base_char);
                                let rel_c1 = line.char_end.saturating_sub(block.base_char);
                                let line_abs_c0 = block_abs_char + rel_c0;
                                let line_abs_c1 = block_abs_char + rel_c1;

                                if line_abs_b1 <= start_byte
                                    && !(line_abs_b0 == start_byte && line_abs_b1 == start_byte)
                                {
                                    continue;
                                }
                                if line_abs_b0 >= walk_end_byte
                                    && !(line_abs_b0 == walk_end_byte
                                        && line_abs_b1 == walk_end_byte)
                                {
                                    reached_walk_end = true;
                                    break 'hot_blocks;
                                }
                                if check_budget_exhausted(row_count, cur_y, &snap_builder) {
                                    stopped_early = true;
                                    break 'hot_blocks;
                                }

                                let row_h = line.height_px.max(1.0);
                                snap_builder.push_visual_line(
                                    row_count as u32,
                                    cur_y,
                                    row_h,
                                    line,
                                    line_abs_c0,
                                    line_abs_c1,
                                    walk_end_char,
                                    clamp_end_char,
                                );
                                row_count += 1;
                                cur_y += row_h;
                                last_consumed_char = line_abs_c1.min(walk_end_char);
                                last_consumed_byte = line_abs_b1.min(walk_end_byte);
                                last_row_ended_with_nl = line.ends_at_newline;
                                cur_b = last_consumed_byte;

                                if line_abs_b1 >= walk_end_byte {
                                    reached_walk_end = true;
                                }
                                if check_budget_exhausted(row_count, cur_y, &snap_builder) {
                                    stopped_early = true;
                                    break 'hot_blocks;
                                }
                            }
                            if block_end_b >= walk_end_byte {
                                reached_walk_end = true;
                                break 'hot_blocks;
                            }
                            block_abs_byte = block_end_b;
                            block_abs_char += block.buf_chars;
                        }
                        BlockSlot::Unmeasured { .. } => {
                            // 遇到未测冷块，立即交由下方按需分块器从 `cur_b` 接力
                            break 'hot_blocks;
                        }
                    }
                }
            }
        }
    }

    // 6. 无状态按需分块步进（处理离屏 TextExtent、行中起点、冷块接力与 InPass 重入查询）
    //    每次推进一小段（初始 4KiB，若折叠块跨越更远则自动跳到折叠尾的下一个可见换行），
    //    一旦满足行数/像素/stop_after/walk_end 立即早停，绝不铺满整个大文件。
    let mut chunk_step_bytes: usize = if let Some(max_r) = plan.max_rows {
        (max_r.saturating_mul(160)).clamp(1024, 16 * 1024)
    } else if let Some(max_h) = height_budget_px {
        let est_rows = (max_h / line_h).ceil().max(1.0) as usize;
        (est_rows.saturating_mul(160)).clamp(1024, 16 * 1024)
    } else {
        8 * 1024
    };

    let mut chunk_iters = 0usize;
    const MAX_QUERY_CHUNK_ITERS: usize = 4096;

    while !stopped_early && !reached_walk_end && cur_b < walk_end_byte {
        if check_budget_exhausted(row_count, cur_y, &snap_builder) {
            stopped_early = true;
            break;
        }
        chunk_iters += 1;
        if chunk_iters > MAX_QUERY_CHUNK_ITERS {
            return Err(WindowLayoutQueryFailure::DidNotConverge);
        }

        // 先按行边界确定本轮 chunk 终点（不超过 walk_end_byte）
        let mut chunk_end_b =
            expand_viewport_end_aligned(&snap, cur_b, chunk_step_bytes, walk_end_byte);
        if chunk_end_b <= cur_b {
            chunk_end_b = walk_end_byte;
        }

        // 如开启 fontification-functions，确保本段已着色
        if has_fontify_hooks {
            let s_c = if snap.is_all_ascii() || !snap.is_multibyte() {
                cur_b
            } else {
                snap.text.byte_to_char(cur_b)
            };
            let e_c = if snap.is_all_ascii() || !snap.is_multibyte() {
                chunk_end_b
            } else {
                snap.text.byte_to_char(chunk_end_b)
            };
            if s_c < e_c && snap.first_unfontified_char_pos(s_c, e_c).is_some() {
                match neovm_core::emacs_core::xdisp::ensure_fontified_for_redisplay(
                    evaluator,
                    buf_id,
                    s_c as i64,
                    e_c as i64,
                ) {
                    Ok(_) => {
                        if let Some(buf) = evaluator.edit.buffers.get(buf_id) {
                            snap = buf.capture_snapshot();
                        }
                    }
                    Err(flow) => {
                        evaluator.defer_redisplay_hook_flow(flow);
                        return Err(WindowLayoutQueryFailure::DidNotConverge);
                    }
                }
            }
        }

        // 提取本段富渲染资产（TextExtent 禁用行号槽，与 GNU window_text_pixel_size 一致）
        let mut win_assets = collect_window_render_assets(
            evaluator,
            &mut cached_palette.registry,
            font_metrics.as_deref_mut(),
            window_id,
            buf_id,
            &snap,
            begv_byte,
            zv_byte,
            cur_b,
            chunk_end_b,
            effective_text_body,
            lf_w,
            rf_w,
            lm_w,
            rm_w,
            fringes_outside_margins,
            point_byte,
            frame_snapshot.image_scale_environment,
            frame_snapshot.window_system.clone(),
            font_sizing,
            frame_snapshot.near_same_threshold,
            line_number_style,
            line_number_current_style,
        );
        if plan.is_text_extent
            && let Some(ref mut a) = win_assets
            && a.line_numbers.is_some()
        {
            let mut cloned = (**a).clone();
            cloned.line_numbers = None;
            *a = Arc::new(cloned);
        }

        // 若 chunk 终点恰好落在折叠 `invisible` 区间内部，向后延展到折叠尾之后的第一个可见换行，
        // 避免把单条带 "..." 省略号的折叠行劈成两行。
        if let Some(assets_ref) = win_assets.as_deref()
            && chunk_end_b < walk_end_byte
            && let Some((_, inv)) = assets_ref.find_invisible_range(chunk_end_b.saturating_sub(1))
            && inv.end_byte > chunk_end_b
        {
            let past_inv = inv.end_byte.min(walk_end_byte);
            let aligned_after = snap
                .text
                .next_newline(past_inv, walk_end_byte)
                .map_or(walk_end_byte, |nl| (nl + 1).min(walk_end_byte));
            if aligned_after > chunk_end_b {
                chunk_end_b = aligned_after;
                win_assets = collect_window_render_assets(
                    evaluator,
                    &mut cached_palette.registry,
                    font_metrics.as_deref_mut(),
                    window_id,
                    buf_id,
                    &snap,
                    begv_byte,
                    zv_byte,
                    cur_b,
                    chunk_end_b,
                    effective_text_body,
                    lf_w,
                    rf_w,
                    lm_w,
                    rm_w,
                    fringes_outside_margins,
                    point_byte,
                    frame_snapshot.image_scale_environment,
                    frame_snapshot.window_system.clone(),
                    font_sizing,
                    frame_snapshot.near_same_threshold,
                    line_number_style,
                    line_number_current_style,
                );
                if plan.is_text_extent
                    && let Some(ref mut a) = win_assets
                    && a.line_numbers.is_some()
                {
                    let mut cloned = (**a).clone();
                    cloned.line_numbers = None;
                    *a = Arc::new(cloned);
                }
            }
        }

        if let Some(lnum) = win_assets.as_ref().and_then(|a| a.line_numbers) {
            line_number_width_px = lnum.width_px;
        }

        let ctx = BodyLayoutContext {
            window_id: window_id.0,
            window_bits: (!plan.is_text_extent)
                .then(|| Value::make_window(window_id.0).bits() as u64),
            text_area_width_px_bits: effective_width_px.to_bits(),
            char_width_px_bits: char_w.to_bits(),
            line_height_px_bits: line_h.to_bits(),
            wrap_mode,
            word_wrap_by_category,
            tab_width,
            font_epoch: palette_hash,
            display_vars_hash: palette_hash,
            require_fontified: false,
            palette: Some(Arc::clone(&palette_arc)),
            assets: win_assets,
        };

        let blocks = match layout_byte_range_blocks(
            &snap,
            &ctx,
            EmacsByteRange::new(EmacsBytePos::new(cur_b), EmacsBytePos::new(chunk_end_b)),
        ) {
            MvStep::Ready(blks) => blks,
            MvStep::NeedHostEffect(_) | MvStep::Cancelled => Vec::new(),
        };

        let mut block_abs_byte = cur_b;
        let mut block_abs_char = if snap.is_all_ascii() || !snap.is_multibyte() {
            cur_b
        } else {
            snap.text.byte_to_char(cur_b)
        };

        'chunk_blocks: for block in blocks {
            for line in &block.lines {
                let rel_b0 = line.byte_start.saturating_sub(block.base_byte);
                let rel_b1 = line.byte_end.saturating_sub(block.base_byte);
                let line_abs_b0 = block_abs_byte + rel_b0;
                let line_abs_b1 = block_abs_byte + rel_b1;
                let rel_c0 = line.char_start.saturating_sub(block.base_char);
                let rel_c1 = line.char_end.saturating_sub(block.base_char);
                let line_abs_c0 = block_abs_char + rel_c0;
                let line_abs_c1 = block_abs_char + rel_c1;

                if line_abs_b0 >= walk_end_byte
                    && !(line_abs_b0 == walk_end_byte && line_abs_b1 == walk_end_byte)
                {
                    reached_walk_end = true;
                    break 'chunk_blocks;
                }
                if check_budget_exhausted(row_count, cur_y, &snap_builder) {
                    stopped_early = true;
                    break 'chunk_blocks;
                }

                let row_h = line.height_px.max(1.0);
                snap_builder.push_visual_line(
                    row_count as u32,
                    cur_y,
                    row_h,
                    line,
                    line_abs_c0,
                    line_abs_c1,
                    walk_end_char,
                    clamp_end_char,
                );
                row_count += 1;
                cur_y += row_h;
                last_consumed_char = line_abs_c1.min(walk_end_char);
                last_consumed_byte = line_abs_b1.min(walk_end_byte);
                last_row_ended_with_nl = line.ends_at_newline;

                if line_abs_b1 >= walk_end_byte {
                    reached_walk_end = true;
                }
                if check_budget_exhausted(row_count, cur_y, &snap_builder) {
                    stopped_early = true;
                    break 'chunk_blocks;
                }
            }
            block_abs_byte += block.buf_bytes;
            block_abs_char += block.buf_chars;
        }

        cur_b = chunk_end_b;
        if cur_b >= walk_end_byte {
            reached_walk_end = true;
        }
        // 大范围查询逐轮倍增步长（封顶 32KiB）以减少资产扫描轮次
        chunk_step_bytes = (chunk_step_bytes * 2).min(32 * 1024);
    }

    // 7. 空缓冲零宽 overlay 或空区间 / 尾随换行后 EOB 空行收尾
    if row_count == 0 && start_byte == walk_end_byte && walk_end_byte == 0 {
        let empty_assets = collect_window_render_assets(
            evaluator,
            &mut cached_palette.registry,
            font_metrics.as_deref_mut(),
            window_id,
            buf_id,
            &snap,
            begv_byte,
            zv_byte,
            0,
            0,
            effective_text_body,
            lf_w,
            rf_w,
            lm_w,
            rm_w,
            fringes_outside_margins,
            point_byte,
            frame_snapshot.image_scale_environment,
            frame_snapshot.window_system.clone(),
            font_sizing,
            frame_snapshot.near_same_threshold,
            line_number_style,
            line_number_current_style,
        );
        if let Some(assets) = empty_assets.as_deref()
            && !assets.point_affixes.is_empty()
        {
            if !plan.is_text_extent
                && let Some(lnum) = assets.line_numbers
            {
                line_number_width_px = lnum.width_px;
            }
            let mut dummy_anims = Vec::new();
            let empty_rows = build_empty_buffer_affix_rows(
                DisplayWindowId::new(window_id.0 as i64),
                effective_text_body,
                cur_y,
                max_bottom_y.unwrap_or(cur_y + line_h * 64.0),
                &assets.point_affixes,
                &palette_arc,
                assets,
                default_bg,
                &mut dummy_anims,
            );
            let anchor_lisp = LispCharPos1::from_one_based_usize(start_char + 1);
            for (_, rh, _, rw, _) in empty_rows {
                if check_budget_exhausted(row_count, cur_y, &snap_builder) {
                    break;
                }
                snap_builder.push_virtual_affix_row(row_count as u32, cur_y, rh, rw, anchor_lisp);
                row_count += 1;
                cur_y += rh;
            }
        }
    }

    let need_eob_empty_row = !stopped_early
        && (row_count == 0 || (last_row_ended_with_nl && reached_walk_end))
        && plan.max_rows.is_none_or(|m| row_count < m)
        && max_bottom_y.is_none_or(|b| cur_y < b);
    if need_eob_empty_row {
        let pos_c = if row_count == 0 {
            start_char
        } else {
            walk_end_char
        };
        let pos_lisp = LispCharPos1::from_one_based_usize(pos_c + 1);
        let row_h = max_bottom_y
            .map_or(line_h, |b| line_h.min((b - cur_y).max(1.0)))
            .max(1.0);
        snap_builder.push_eob_empty_row(
            row_count as u32,
            cur_y,
            row_h,
            line_number_width_px,
            pos_lisp,
        );
        row_count += 1;
        last_consumed_char = pos_c;
        last_consumed_byte = if row_count == 1 && start_byte == walk_end_byte {
            start_byte
        } else {
            walk_end_byte
        };
    }

    // 8. 组装最终 `WindowLayoutQuery`（`end` + `WindowDisplaySnapshot`）
    let query_end_char = if row_count == 0 {
        start_char
    } else if reached_walk_end && !stopped_early {
        walk_end_char
    } else {
        last_consumed_char.min(walk_end_char)
    };
    let query_end_byte = if row_count == 0 {
        start_byte
    } else if reached_walk_end && !stopped_early {
        walk_end_byte
    } else {
        last_consumed_byte.min(walk_end_byte)
    };
    let end_lisp = LispCharPos1::from_one_based_usize(query_end_char + 1);
    let z_lisp = LispCharPos1::from_one_based_usize(zv_char + 1);

    let line_number_cols = if line_number_width_px > 0.0 {
        (line_number_width_px / char_w).round().max(0.0) as i64
    } else {
        0
    };
    let cell_origin = PresentedCellOrigin {
        column: (outer_bounds.x / char_w).floor().max(0.0) as i64,
        line: (outer_bounds.y / line_h).floor().max(0.0) as i64,
    };
    let regions = PresentedWindowRegions {
        outer: outer_bounds,
        tab_line: tab_line_rect,
        header_line: header_line_rect,
        left_fringe: left_fringe_rect,
        left_margin: left_margin_rect,
        text_body,
        right_margin: right_margin_rect,
        right_fringe: right_fringe_rect,
        left_margin_columns: left_margin_cols as i64,
        right_margin_columns: right_margin_cols as i64,
        left_scroll_bar: None,
        right_scroll_bar: None,
        horizontal_scroll_bar: None,
        mode_line: mode_line_rect,
        right_divider: None,
        bottom_divider: None,
    };
    let layout_freshness = (!plan.is_text_extent)
        .then(|| evaluator.window_display_snapshot_freshness(frame_id, window_id, buf_id))
        .flatten();
    let last_matrix_row = snap_builder.rows.len().saturating_sub(1);

    let snapshot = WindowDisplaySnapshot {
        window_id,
        content_kind: plan.content_kind,
        cell_origin: neovm_core::window::geometry::CellOrigin::new(
            cell_origin.column,
            cell_origin.line,
        ),
        regions,
        regions_materialized: true,
        body_rows: snap_builder.body_rows,
        text_area_left_offset: (text_body.x - outer_bounds.x).round() as i64,
        mode_line_height: mode_line_rect.map_or(0, |r| r.height.round() as i64),
        header_line_height: header_line_rect.map_or(0, |r| r.height.round() as i64),
        tab_line_height: tab_line_rect.map_or(0, |r| r.height.round() as i64),
        points: snap_builder.points,
        rows: snap_builder.rows,
        trailing_newline_ascent: snap_builder.trailing_newline_ascent,
        line_number_cols,
        line_number_row_capacity: row_count as i64,
        buffer_modiff: Some(buf_modiff as i64),
        layout_freshness,
        window_end_record: Some(WindowEndRecord::from_positions(
            z_lisp,
            EmacsBytePos::new(zv_byte),
            end_lisp,
            EmacsBytePos::new(query_end_byte),
            MatrixRow0::new(last_matrix_row),
        )),
        ..WindowDisplaySnapshot::default()
    };

    Ok(WindowLayoutQuery::new(end_lisp, Some(snapshot)))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::num::NonZeroUsize;
    use std::rc::Rc;

    use neovm_core::buffer::LispCharPos1;
    use neovm_core::emacs_core::{Context, Value};
    use neovm_core::window::display::WindowDisplayContextExt;
    use neovm_core::window::{
        DisplayFrameManagerExt, SnapshotContentKind, WindowLayoutQueryOutcome,
        WindowLayoutQueryScope,
    };

    use crate::font::sizing::FontSizing;
    use crate::xdisp::XdispSceneComposer;

    fn make_unit_gui_frame(
        width: u32,
        height: u32,
        char_w: f32,
        char_h: f32,
    ) -> (Context, neovm_core::window::FrameId, neovm_core::window::WindowId) {
        let mut eval = neovm_core::emacs_core::eval_hook_installers::new_context();
        let buf = eval.buffer_manager().current_buffer().unwrap().id();
        let frame = eval
            .frame_manager_mut()
            .create_frame("xdisp-query-test", width, height, buf);
        {
            let f = eval.frame_manager_mut().get_mut(frame).unwrap();
            f.char_width = char_w;
            f.char_height = char_h;
            f.font_pixel_size = char_h;
            f.set_window_system(Some(Value::symbol("neomacs")));
        }
        let win = eval.frame_manager().get(frame).unwrap().selected_window;
        (eval, frame, win)
    }

    #[test]
    fn xdisp_query_viewport_and_position_emit_per_char_points_and_window_top_y() {
        let (mut eval, frame, win) = make_unit_gui_frame(200, 120, 8.0, 16.0);
        let buf = eval.buffer_manager().current_buffer().unwrap().id();
        eval.buffer_manager_mut()
            .get_mut(buf)
            .unwrap()
            .insert("abc\ndef\nghi\njkl\nmno\npqr\nstu\nvwx\nyz");
        // 开启 header-line 以验证 DisplayPointSnapshot::y 相对窗口顶边（含 header_line_height）
        eval.eval_str("(progn (make-local-variable 'header-line-format) (setq header-line-format \"HDR\"))")
            .expect("set header-line");
        let mut composer = XdispSceneComposer::new();

        let vp = composer
            .query_window_layout(
                &mut eval,
                None,
                None,
                FontSizing::native_gui(),
                frame,
                win,
                WindowLayoutQueryScope::Viewport,
            )
            .expect("viewport query");
        let snap = vp.geometry().expect("viewport geometry");
        assert_eq!(snap.header_line_height, 16);
        assert!(snap.rows.len() >= 4, "expected multiple rows, got {}", snap.rows.len());
        // Row 0: "abc\n" -> start=1, end=4 ('\n'), y=16 (相对窗口顶边)
        assert_eq!(snap.rows[0].y, 16);
        assert_eq!(snap.rows[0].start_buffer_pos, Some(LispCharPos1::new(1)));
        assert_eq!(snap.rows[0].end_buffer_pos, Some(LispCharPos1::new(4)));
        // Row 1: "def\n" -> start=5, end=8 ('\n'), y=32
        assert_eq!(snap.rows[1].y, 32);
        assert_eq!(snap.rows[1].start_buffer_pos, Some(LispCharPos1::new(5)));
        assert_eq!(snap.rows[1].end_buffer_pos, Some(LispCharPos1::new(8)));

        // 逐字符点位：'b' 在 pos=2, x=8, y=16；'e' 在 pos=6, x=8, y=32；'\n' 在 pos=4, x=24, y=16
        let pt_b = snap.point_for_buffer_pos(LispCharPos1::new(2)).expect("pos 2");
        assert_eq!((pt_b.x, pt_b.y, pt_b.row), (8, 16, 0));
        let pt_nl = snap.point_for_buffer_pos(LispCharPos1::new(4)).expect("pos 4 newline");
        assert_eq!((pt_nl.x, pt_nl.y, pt_nl.row), (24, 16, 0));
        let pt_e = snap.point_for_buffer_pos(LispCharPos1::new(6)).expect("pos 6");
        assert_eq!((pt_e.x, pt_e.y, pt_e.row), (8, 32, 1));
        assert!(snap.layout_freshness.is_some());
        assert!(snap.window_end_record.is_some());

        // Position 查询应在覆盖目标行后早停
        let pos_q = composer
            .query_window_layout(
                &mut eval,
                None,
                None,
                FontSizing::native_gui(),
                frame,
                win,
                WindowLayoutQueryScope::Position {
                    target: LispCharPos1::new(6),
                },
            )
            .expect("position query");
        let pos_snap = pos_q.geometry().expect("pos geometry");
        assert_eq!(pos_snap.rows.len(), 2, "Position(6) 应在覆盖第 2 行后立即早停");
        assert_eq!(pos_q.end(), LispCharPos1::new(9));
        let pt_e2 = pos_snap
            .point_for_buffer_pos(LispCharPos1::new(6))
            .expect("pos 6 in Position");
        assert_eq!((pt_e2.x, pt_e2.y, pt_e2.row), (8, 32, 1));

        // 零副作用：不发布 presentation，也不修改 redisplay_snapshot
        assert!(eval.frame_manager().get(frame).unwrap().redisplay_snapshot(win).is_none());
    }

    #[test]
    fn xdisp_query_rows_pixels_truncate_and_geometry_only() {
        let (mut eval, frame, win) = make_unit_gui_frame(80, 120, 10.0, 10.0);
        let buf = eval.buffer_manager().current_buffer().unwrap().id();
        eval.buffer_manager_mut()
            .get_mut(buf)
            .unwrap()
            .insert("0123456789abcdef\nline2\nline3\nline4\nline5\n");
        eval.eval_str("(setq truncate-lines t)")
            .expect("set truncate-lines");
        let mut composer = XdispSceneComposer::new();

        // 截断行：宽度 80 - fringe(16) = 64 -> 显示 6 字符 "012345"，后段截断到 '\n' (pos=17)
        let r_q = composer
            .query_window_layout(
                &mut eval,
                None,
                None,
                FontSizing::native_gui(),
                frame,
                win,
                WindowLayoutQueryScope::Rows {
                    start: LispCharPos1::ONE,
                    count: NonZeroUsize::new(2).unwrap(),
                },
            )
            .expect("rows query");
        let r_snap = r_q.geometry().expect("rows geometry");
        assert_eq!(r_snap.rows.len(), 2);
        assert_eq!(r_snap.rows[0].start_buffer_pos, Some(LispCharPos1::new(1)));
        assert_eq!(r_snap.rows[0].end_buffer_pos, Some(LispCharPos1::new(6)));
        assert_eq!(
            r_snap.rows[0].truncated_end_buffer_pos,
            Some(LispCharPos1::new(17))
        );
        assert_eq!(r_snap.rows[1].start_buffer_pos, Some(LispCharPos1::new(18)));
        assert_eq!(r_snap.rows[1].end_buffer_pos, Some(LispCharPos1::new(23)));

        // RowsUntil 早停在覆盖第 1 行截断区间内的目标 (pos=12)
        let ru_q = composer
            .query_window_layout(
                &mut eval,
                None,
                None,
                FontSizing::native_gui(),
                frame,
                win,
                WindowLayoutQueryScope::RowsUntil {
                    start: LispCharPos1::ONE,
                    count: NonZeroUsize::new(10).unwrap(),
                    stop_after: LispCharPos1::new(12),
                },
            )
            .expect("rows_until query");
        assert_eq!(ru_q.geometry().unwrap().rows.len(), 1);

        // PixelsGeometry 仅产出行几何（不产 points），且行数与 Pixels 一致
        let px_full = composer
            .query_window_layout(
                &mut eval,
                None,
                None,
                FontSizing::native_gui(),
                frame,
                win,
                WindowLayoutQueryScope::Pixels {
                    start: LispCharPos1::ONE,
                    height: NonZeroUsize::new(25).unwrap(),
                },
            )
            .expect("pixels query");
        let px_geom = composer
            .query_window_layout(
                &mut eval,
                None,
                None,
                FontSizing::native_gui(),
                frame,
                win,
                WindowLayoutQueryScope::PixelsGeometry {
                    start: LispCharPos1::ONE,
                    height: NonZeroUsize::new(25).unwrap(),
                },
            )
            .expect("pixels geometry query");
        let g_full = px_full.geometry().unwrap();
        let g_only = px_geom.geometry().unwrap();
        assert_eq!(g_only.content_kind, SnapshotContentKind::GUI_ROW_GEOMETRY_ONLY);
        assert!(g_only.points.is_empty());
        assert!(!g_full.points.is_empty());
        assert_eq!(g_only.rows.len(), g_full.rows.len());
        assert_eq!(px_geom.end(), px_full.end());

        // 无状态重入路径与带 composer 路径结果严格逐字段一致
        let stateless = XdispSceneComposer::query_window_layout_stateless(
            &mut eval,
            None,
            FontSizing::native_gui(),
            frame,
            win,
            WindowLayoutQueryScope::Pixels {
                start: LispCharPos1::ONE,
                height: NonZeroUsize::new(25).unwrap(),
            },
        )
        .expect("stateless query");
        assert_eq!(stateless.end(), px_full.end());
        assert_eq!(stateless.geometry().unwrap().rows, g_full.rows);
        assert_eq!(stateless.geometry().unwrap().points, g_full.points);
    }

    #[test]
    fn xdisp_query_text_extent_and_window_text_pixel_size_gnu_parity() {
        // 1. 离屏 TextExtent 截断与超视口高度测量
        let (mut eval, frame, win) = make_unit_gui_frame(400, 240, 8.0, 16.0);
        let live = eval.buffer_manager().current_buffer().unwrap().id();
        eval.buffer_manager_mut()
            .get_mut(live)
            .unwrap()
            .insert(&"live-window\n".repeat(20));
        let source = eval.buffer_manager_mut().create_buffer("xdisp-offscreen");
        eval.buffer_manager_mut()
            .get_mut(source)
            .unwrap()
            .insert("abcd efgh ijkl");
        let before = eval
            .eval_str(
                "(list (window-buffer) (window-start) (window-point) (window-hscroll) (window-vscroll nil t))",
            )
            .unwrap();
        let mut composer = XdispSceneComposer::new();
        let end = LispCharPos1::new(5);
        let q = composer
            .query_window_layout(
                &mut eval,
                None,
                None,
                FontSizing::native_gui(),
                frame,
                win,
                WindowLayoutQueryScope::TextExtent {
                    buffer: source,
                    start: LispCharPos1::ONE,
                    end,
                    width: None,
                    height: None,
                },
            )
            .expect("offscreen text extent");
        assert_eq!(q.end(), end);
        let snap = q.geometry().expect("offscreen geometry");
        assert!(!snap.rows.is_empty());
        assert!(snap.iter_points().all(|p| p.buffer_pos <= end));
        assert_eq!(
            eval.eval_str(
                "(list (window-buffer) (window-start) (window-point) (window-hscroll) (window-vscroll nil t))",
            )
            .unwrap(),
            before
        );

        let tall_buf = eval.buffer_manager_mut().create_buffer("xdisp-tall");
        eval.buffer_manager_mut()
            .get_mut(tall_buf)
            .unwrap()
            .insert(&"a\n".repeat(30));
        let tall_end = LispCharPos1::new(61);
        let tall = composer
            .query_window_layout(
                &mut eval,
                None,
                None,
                FontSizing::native_gui(),
                frame,
                win,
                WindowLayoutQueryScope::TextExtent {
                    buffer: tall_buf,
                    start: LispCharPos1::ONE,
                    end: tall_end,
                    width: None,
                    height: None,
                },
            )
            .expect("tall offscreen");
        assert_eq!(tall.end(), tall_end);
        assert!(tall.geometry().unwrap().rows.len() >= 30);
        // 释放当前线程 GC 堆，以便后续独立子测试新建 Context
        drop(eval);

        // 2. 端到端 Lisp `(window-text-pixel-size ...)` 验证（对齐 tests/text_extent.rs GNU 契约）
        let run_wtps = |text: &str,
                        truncate: bool,
                        from: i64,
                        to: Option<i64>,
                        x_limit: Option<i64>,
                        y_limit: Option<i64>|
         -> (i64, i64) {
            let (mut eval, frame, _win) = make_unit_gui_frame(80, 24, 1.0, 1.0);
            let buf = eval.buffer_manager().current_buffer().unwrap().id();
            eval.buffer_manager_mut().get_mut(buf).unwrap().insert(text);
            if truncate {
                eval.eval_str("(setq truncate-lines t)").unwrap();
            }
            let comp = Rc::new(RefCell::new(XdispSceneComposer::new()));
            let calls = Rc::new(std::cell::Cell::new(0usize));
            let comp_cb = Rc::clone(&comp);
            let calls_cb = Rc::clone(&calls);
            eval.install_window_layout_query(move |ctx, fid, wid, scope| {
                calls_cb.set(calls_cb.get() + 1);
                match comp_cb.borrow_mut().query_window_layout(
                    ctx,
                    None,
                    None,
                    FontSizing::native_gui(),
                    fid,
                    wid,
                    scope,
                ) {
                    Ok(q) => WindowLayoutQueryOutcome::Ready(q),
                    Err(e) => WindowLayoutQueryOutcome::Failed(e),
                }
            })
            .expect("install xdisp query");
            let to_arg = to.map_or_else(|| "nil".to_string(), |v| v.to_string());
            let xlim_arg = x_limit.map_or_else(|| "nil".to_string(), |v| v.to_string());
            let ylim_arg = y_limit.map_or_else(|| "nil".to_string(), |v| v.to_string());
            let res = eval
                .eval_str(&format!(
                    "(window-text-pixel-size nil {from} {to_arg} {xlim_arg} {ylim_arg})"
                ))
                .expect("window-text-pixel-size");
            assert!(calls.get() > 0);
            let _ = frame;
            (
                res.cons_car().as_int().expect("w"),
                res.cons_cdr().as_int().expect("h"),
            )
        };

        assert_eq!(run_wtps("abcdefghij", true, 6, None, Some(4), None), (-1, 1));
        assert_eq!(run_wtps("abcdefghij\nxy", true, 6, None, Some(4), None), (4, 2));
        assert_eq!(run_wtps("abcdefghij", false, 6, None, Some(4), None), (4, 3));
        assert_eq!(run_wtps("abcdefghij", false, 6, Some(7), Some(4), None), (4, 2));
        assert_eq!(run_wtps("abcdefgh\nxy", false, 9, None, Some(4), Some(1)), (2, 1));
        assert_eq!(run_wtps("abcdefgh\nxy", false, 9, None, Some(4), Some(2)), (2, 2));
    }

    #[test]
    fn xdisp_query_lisp_vertical_motion_window_end_and_posn_end_to_end() {
        let (mut eval, _frame, _win) = make_unit_gui_frame(160, 120, 8.0, 16.0);
        let buf = eval.buffer_manager().current_buffer().unwrap().id();
        // 宽 160 - fringe(16) = 144 -> 每行 18 列；构造长软折行 + 多行文本
        eval.buffer_manager_mut()
            .get_mut(buf)
            .unwrap()
            .insert("0123456789abcdefghABCDEFGHIJ\nsecond-line\nthird-line\nfourth-line\n");
        eval.eval_str("(setq noninteractive nil)").unwrap();

        let comp = Rc::new(RefCell::new(XdispSceneComposer::new()));
        let comp_cb = Rc::clone(&comp);
        eval.install_window_layout_query(move |ctx, fid, wid, scope| {
            match comp_cb.borrow_mut().query_window_layout(
                ctx,
                None,
                None,
                FontSizing::native_gui(),
                fid,
                wid,
                scope,
            ) {
                Ok(q) => WindowLayoutQueryOutcome::Ready(q),
                Err(e) => WindowLayoutQueryOutcome::Failed(e),
            }
        })
        .expect("install xdisp query");

        // vertical-motion 向下 1 个视觉行，应落在折行第 2 行首字符 'A' (pos=19)
        let vm = eval
            .eval_str("(progn (goto-char 1) (list (vertical-motion 1) (point)))")
            .expect("vertical-motion 1");
        assert_eq!(vm.cons_car().as_int(), Some(1));
        assert_eq!(vm.cons_cdr().cons_car().as_int(), Some(19));

        // window-end 带 UPDATE=t 应走新查询并返回完整缓冲末端
        let wend = eval.eval_str("(window-end nil t)").expect("window-end");
        assert!(wend.as_int().unwrap() > 19);

        // pos-visible-in-window-p 查询折行第 2 行上的 'A' (pos=19)
        let vis = eval
            .eval_str("(pos-visible-in-window-p 19 nil t)")
            .expect("pos-visible-in-window-p");
        assert!(vis.is_cons(), "pos 19 should be visible: {vis:?}");
        assert_eq!(vis.cons_car().as_int(), Some(0)); // x = 0（折行第 2 行首列）
        assert_eq!(vis.cons_cdr().cons_car().as_int(), Some(16)); // y = 16（第 2 行）
    }

    #[test]
    fn xdisp_query_hot_window_manager_cache_and_folded_invisible_block() {
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        use neovm_core::buffer::{EmacsBytePos, EmacsByteRange, Lsn};
        use neovm_core::mv::TreeDemand;

        use crate::xdisp::body_view::BodyLayoutContext;
        use crate::xdisp::iterator::LineWrapMode;
        use crate::xdisp::window_manager::{FrameSharedInput, WindowEvalInput, WindowManager};

        let (mut eval, frame, win) = make_unit_gui_frame(320, 160, 8.0, 16.0);
        let buf_id = eval.buffer_manager().current_buffer().unwrap().id();
        let (fold_start, fold_end) = {
            let buf = eval.buffer_manager_mut().get_mut(buf_id).unwrap();
            let mut body = String::from("HEADER\n");
            let fold_start = body.len();
            for i in 0..80 {
                body.push_str(&format!(
                    "folded-line-{i:03}: payload text inside hidden region\n"
                ));
            }
            let fold_end = body.len();
            body.push_str("TAIL-1\nTAIL-2\nTAIL-3\n");
            buf.insert(&body);
            (fold_start, fold_end)
        };
        // 用 Lisp make-overlay / overlay-put 折叠中间 80 行（带 "..." 省略号）
        eval.eval_str(&format!(
            "(progn (setq buffer-invisibility-spec '((t . t))) (let ((ov (make-overlay {} {}))) (overlay-put ov 'invisible t)))",
            fold_start + 1,
            fold_end
        ))
        .unwrap();

        let mut composer = XdispSceneComposer::new();
        // 1. 预热 WindowManager（同几何下应命中只读热块路径）
        let mut wm = WindowManager::new(None);
        {
            let buf = eval.edit.buffers.get(buf_id).unwrap();
            let total_b = buf.total_emacs_byte_end_pos().get();
            let ctx = BodyLayoutContext {
                window_id: win.0,
                window_bits: Some(Value::make_window(win.0).bits() as u64),
                text_area_width_px_bits: (304.0f32).to_bits(),
                char_width_px_bits: (8.0f32).to_bits(),
                line_height_px_bits: (16.0f32).to_bits(),
                wrap_mode: LineWrapMode::WindowWrap,
                word_wrap_by_category: false,
                tab_width: 8,
                font_epoch: eval.face_change_count(),
                display_vars_hash: 0,
                require_fontified: false,
                palette: None,
                assets: None,
            };
            let input = WindowEvalInput::capture_from_buffer(
                frame,
                buf,
                Lsn::default(),
                ctx,
                TreeDemand::ByteRange(EmacsByteRange::new(
                    EmacsBytePos::new(0),
                    EmacsBytePos::new(total_b),
                )),
            );
            let _ = wm.eval_window_budgeted(
                win,
                &FrameSharedInput::default(),
                &input,
                Instant::now(),
                Duration::from_millis(50),
            );
        }

        let q_hot = composer
            .query_window_layout(
                &mut eval,
                Some(&wm),
                None,
                FontSizing::native_gui(),
                frame,
                win,
                WindowLayoutQueryScope::Viewport,
            )
            .expect("hot viewport query");
        let q_stateless = XdispSceneComposer::query_window_layout_stateless(
            &mut eval,
            None,
            FontSizing::native_gui(),
            frame,
            win,
            WindowLayoutQueryScope::Viewport,
        )
        .expect("stateless viewport query");

        let snap_hot = q_hot.geometry().unwrap();
        let snap_sl = q_stateless.geometry().unwrap();
        assert_eq!(q_hot.end(), q_stateless.end());
        assert_eq!(snap_hot.rows, snap_sl.rows);
        assert_eq!(snap_hot.points, snap_sl.points);
        // 折叠 80 行后应只剩下 HEADER + "..." + TAIL-1 + TAIL-2 + TAIL-3 + EOB（共 6 行，绝不劈裂多余 "..."）
        assert_eq!(
            snap_hot.rows.len(),
            6,
            "80 folded lines should collapse into 6 rows (HEADER + ... + 3 tails + EOB), got {} rows: {:?}",
            snap_hot.rows.len(),
            snap_hot.rows
        );
        // 确认尾部 TAIL-1 精确落在第 3 行（索引 2，y = 32），未被切出额外 "..." 幻影行
        let tail1_pos = LispCharPos1::new(fold_end as i64 + 1);
        let tail1_pt = snap_hot
            .point_for_buffer_pos(tail1_pos)
            .expect("TAIL-1 start should be visible");
        assert_eq!((tail1_pt.row, tail1_pt.y), (2, 32));
        let _ = Arc::new(());
    }
}
