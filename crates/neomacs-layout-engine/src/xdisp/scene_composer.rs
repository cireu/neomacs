//! 新一代直出 Scene IR 帧组装器（[`XdispSceneComposer`]）。
//!
//! 彻底绕过 16 万行旧 `LayoutEngine`、`GlyphMatrix` 双矩阵与 `FrameDisplayState::to_scene()`，
//! 直接由 [`WindowManager`]（CML 三桶增量状态 + `BodyView` 并行 Rayon `Arc<SubScene>`）
//! 组装不可变 [`Arc<FrameScene>`] 并通过 [`SealedFramePresentation::seal_with_scene`] 直通 GPU。

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use neomacs_display_protocol::cursor::CursorStyle;
use neomacs_display_protocol::face::{BasicFaceId, FrameFaceMap};
use neomacs_display_protocol::font::{
    CharFontTable, FontCatalogGeneration, ResolvedFontTable, ShapedClusterTable,
};
use neomacs_display_protocol::frame_chrome::PresentationId;
use neomacs_display_protocol::frame_glyphs::{
    DisplaySlotId, FringeBitmapData, FringeBitmapKind, FringeSide, GlyphRowRole,
    LineNumberFieldWidth, PhysCursor, PresentedCellOrigin, PresentedWindowGeometry,
    PresentedWindowRegions, WindowCursor, WindowInfo,
};
use neomacs_display_protocol::glyph_matrix::{
    CursorItem, CursorItemRole, FrameDisplayState, FringeBitmapTable,
};
use neomacs_display_protocol::presentation_origin::BufferModiff;
use neomacs_display_protocol::presented_frame::{ParentFrameRect, PresentedFramePlacement};
use neomacs_display_protocol::presented_pointer::PresentedResizeEdge;
use neomacs_display_protocol::scene_ir::{
    ActiveDynamicSurfaces, DecorationPrimitive, DecorationStyle, FrameScene, FrameSceneResources,
    FringePrimitive, ImagePrimitive, QuadKind, QuadPrimitive, RowPrimitives, RowSceneId,
    RowSceneNode, SceneBuildStats, SceneTextGlyph, WindowSceneNode,
};
use neomacs_display_protocol::types::{
    Color, DisplayFrameId, DisplayWindowId, FaceId, ImageId, Point, Rect, Size,
};
use neomacs_display_protocol::SealedFramePresentation;
use neomacs_inc::IncSignal;
use neovm_core::buffer::position::{CharPos0, LispCharPos1};
use neovm_core::buffer::{BufferId, BufferSnapshot, EmacsBytePos, EmacsByteRange, Lsn};
use neovm_core::emacs_core::eval::Context;
use neovm_core::emacs_core::image_catalog::ImageScaleEnvironment;
use neovm_core::emacs_core::intern::intern;
use neovm_core::emacs_core::Value;
use neovm_core::mv::TreeDemand;
use neovm_core::sum_tree::Bias;
use neovm_core::window::display::WindowDisplayContextExt;
use neovm_core::window::{
    DisplayFrameExt, DisplayFrameManagerExt, FrameId, LogicalCursorDimensions, MatrixRow0,
    WindowCursorKind, WindowCursorPos, WindowCursorSnapshot, WindowDisplaySnapshot,
    WindowEndRecord, WindowId, WindowPresentationSnapshot,
};
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};

use crate::display_pixel_calc::PixelCalcContext;
use crate::display_row::face_state::resolved_display_row_face;
use crate::font::metrics::{
    FontMetricsService, realize_face_map_primary_fonts, realize_scene_char_fonts,
    service_desktop_font_render_options,
};
use crate::font::sizing::FontSizing;
use crate::incremental_layout::LayoutStats;
use crate::neovm_bridge::{
    FaceResolver, ResolvedFace, frame_params_from_neovm, visible_display_value,
};
use crate::types::SharedImageCatalog;

use super::body_view::{
    BlockSlot, BodyByteDim, BodyLayoutContext, BodyStyleEntry, BodyStylePalette, RichSegment,
    WindowRenderAssets, merge_body_style,
};
use super::iterator::LineWrapMode;
use super::query::SnapshotRowBuilder;
use super::scene_assets::{
    DisplayResolveEnv, FrameFaceRegistry, collect_window_render_assets,
    compute_assets_semantic_hash, flatten_lisp_string_to_segments, hash_body_style_entry,
    hash_resolved_display_item,
};
use super::window_manager::{
    FrameSharedInput, WindowEvalInput, WindowEvalOutput, WindowIncStats, WindowManager,
};

/// 单帧直出 Scene IR 制备结果（供 [`RedisplayRuntime::prepare_frame`] 包装为 `PreparedFrameDisplay`）。
pub struct PreparedSceneFrame {
    pub sealed: SealedFramePresentation,
    pub selected_window_chrome_generated: bool,
    pub stats: LayoutStats,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PaletteCacheKey {
    pub(super) face_change_count: u64,
    pub(super) font_catalog_gen: FontCatalogGeneration,
    pub(super) font_pixel_size_bits: u32,
    pub(super) char_width_bits: u32,
    pub(super) char_height_bits: u32,
    pub(super) default_bg: u32,
    pub(super) default_fg: u32,
    pub(super) has_font_metrics: bool,
}

/// 每 Frame 跨帧共享的字体、Face 映射与只读调色板缓存（仅在主题/字号/字体目录变更时重建）。
pub(super) struct CachedFramePalette {
    pub(super) key: PaletteCacheKey,
    pub(super) registry: FrameFaceRegistry,
    pub(super) default_bg: Color,
    pub(super) default_fg: Color,
    pub(super) fringe_bg: Color,
    pub(super) cursor_bg: Color,
    pub(super) cursor_fg: Color,
    pub(super) mode_line_active_style: BodyStyleEntry,
    pub(super) mode_line_inactive_style: BodyStyleEntry,
    pub(super) mode_line_active_resolved: ResolvedFace,
    pub(super) mode_line_inactive_resolved: ResolvedFace,
    pub(super) header_line_active_style: BodyStyleEntry,
    pub(super) header_line_inactive_style: BodyStyleEntry,
    pub(super) header_line_active_resolved: ResolvedFace,
    pub(super) header_line_inactive_resolved: ResolvedFace,
    pub(super) tab_line_style: BodyStyleEntry,
    pub(super) tab_line_resolved: ResolvedFace,
    pub(super) line_number_style: BodyStyleEntry,
    pub(super) line_number_current_style: BodyStyleEntry,
    pub(super) border_color: Color,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ChromeCacheKey {
    window_id: DisplayWindowId,
    role: u8,
    content_hash: u64,
    is_selected: bool,
    width_bits: u32,
    y_bits: u32,
    palette_hash: u64,
}

/// 跨帧记录单个窗口曾观测到的 `display` / 匿名 `face` / `category` 语义值指纹，
/// 防止同一 `Value::bits()` 对应的异步图片尺寸或符号 plist 变化时旧块残留过期渲染结果。
#[derive(Default)]
struct WindowAssetEpochState {
    buffer_id: Option<BufferId>,
    palette_hash: u64,
    display_value_epoch: u64,
    seen_displays: FxHashMap<u64, u64>,
    seen_extra_faces: FxHashMap<u64, u64>,
    seen_categories: FxHashMap<u64, u64>,
}

/// 直出 Scene IR 帧组装器（由 `RedisplayRuntime` 独占持有，跨帧复用调色板、字体表与 Chrome 缓存）。
pub struct XdispSceneComposer {
    pub(super) palette_cache: FxHashMap<FrameId, CachedFramePalette>,
    chrome_row_cache: FxHashMap<ChromeCacheKey, Arc<RowSceneNode>>,
    /// 按窗口记忆已扩张后的视口结束字节 `(buffer_id, start_byte, zv_byte, demand_end_byte)`，
    /// 跨 `buf_modiff` 递增稳定保持折叠视口跨度，避免流式追加时反复塌缩并触发 Step 4.5 级联重排。
    last_viewport_end: FxHashMap<WindowId, (BufferId, usize, usize, usize)>,
    /// 按窗口记忆跨帧异步 `display` / 匿名 `face` / `category` 值变化纪元。
    window_asset_epochs: FxHashMap<WindowId, WindowAssetEpochState>,
    /// 按窗口记忆上一帧已见可见 `SceneBlock::block_id`，如实区分复用行与重排行。
    last_window_block_ids: FxHashMap<WindowId, FxHashSet<u64>>,
    /// 按窗口记忆上一帧实际展示的 `start_byte`（用于如实归类 `scroll_windows` 与 `cursor_only_windows`）。
    last_window_start: FxHashMap<WindowId, usize>,
    last_layout_stats: LayoutStats,
    frame_seq: u64,
}

impl Default for XdispSceneComposer {
    fn default() -> Self {
        Self::new()
    }
}

impl XdispSceneComposer {
    pub fn new() -> Self {
        Self {
            palette_cache: FxHashMap::default(),
            chrome_row_cache: FxHashMap::default(),
            last_viewport_end: FxHashMap::default(),
            window_asset_epochs: FxHashMap::default(),
            last_window_block_ids: FxHashMap::default(),
            last_window_start: FxHashMap::default(),
            last_layout_stats: LayoutStats::default(),
            frame_seq: 0,
        }
    }

    #[inline]
    pub fn last_layout_stats(&self) -> &LayoutStats {
        &self.last_layout_stats
    }

    /// 校验并盖章单窗跨帧 `display` / 匿名 `face` / `category` 值变化纪元：
    /// 仅当相同键的历史观测值发生实质变化（如异步图片解码就绪尺寸改变）时才递增 `display_value_epoch`。
    fn stamp_window_asset_epoch(
        &mut self,
        wid: WindowId,
        buffer_id: BufferId,
        palette_hash: u64,
        assets: &mut Option<Arc<WindowRenderAssets>>,
    ) {
        let state = self.window_asset_epochs.entry(wid).or_default();
        if state.buffer_id != Some(buffer_id) || state.palette_hash != palette_hash {
            state.buffer_id = Some(buffer_id);
            state.palette_hash = palette_hash;
            state.display_value_epoch = 0;
            state.seen_displays.clear();
            state.seen_extra_faces.clear();
            state.seen_categories.clear();
        }
        let Some(a_arc) = assets.as_mut() else {
            return;
        };
        if state.seen_displays.len() > 4096
            || state.seen_extra_faces.len() > 4096
            || state.seen_categories.len() > 4096
        {
            state.seen_displays.clear();
            state.seen_extra_faces.clear();
            state.seen_categories.clear();
            state.display_value_epoch = state.display_value_epoch.wrapping_add(1).max(1);
        }
        let mut bumped = false;
        for (&k, item) in &a_arc.displays {
            let h = hash_resolved_display_item(item);
            if let Some(prev) = state.seen_displays.insert(k, h)
                && prev != h
            {
                bumped = true;
            }
        }
        for (&k, st) in &a_arc.extra_faces {
            let h = hash_body_style_entry(st);
            if let Some(prev) = state.seen_extra_faces.insert(k, h)
                && prev != h
            {
                bumped = true;
            }
        }
        for (&k, &h) in &a_arc.category_plists {
            if let Some(prev) = state.seen_categories.insert(k, h)
                && prev != h
            {
                bumped = true;
            }
        }
        if bumped {
            state.display_value_epoch = state.display_value_epoch.wrapping_add(1).max(1);
        }
        if state.display_value_epoch != 0 && a_arc.display_value_epoch != state.display_value_epoch {
            let a_mut = Arc::make_mut(a_arc);
            a_mut.display_value_epoch = state.display_value_epoch;
            a_mut.semantic_hash = compute_assets_semantic_hash(a_mut);
        }
    }

    /// 清理已关闭 Frame 的调色板与 Chrome 行缓存。
    pub fn retain_live_frames(&mut self, live_frames: &[FrameId]) {
        self.palette_cache.retain(|fid, _| live_frames.contains(fid));
        if self.chrome_row_cache.len() > 256 {
            self.chrome_row_cache.clear();
        }
        if self.last_viewport_end.len() > 256 {
            self.last_viewport_end.clear();
        }
        if self.window_asset_epochs.len() > 256 {
            self.window_asset_epochs.clear();
        }
        if self.last_window_block_ids.len() > 256 {
            self.last_window_block_ids.clear();
        }
        if self.last_window_start.len() > 256 {
            self.last_window_start.clear();
        }
    }

    /// 执行一次完整 GUI 帧制备：
    /// 1. 同步帧 Face / 字体调色板（稳态 O(1) 缓存命中）；
    /// 2. 经 `WindowManager::eval_frame`（1ms 预算 + Rayon 多核）并行产出所有叶窗口 `BodyView`；
    /// 3. 直接零拷贝挂载 Rayon 预构建的 `Arc<SubScene>` 组装 [`FrameScene`]；
    /// 4. 格式化并缓存 mode-line，回写 `window-start`/`window-end` 并登记 `presentation_id`；
    /// 5. 通过 [`SealedFramePresentation::seal_with_scene`] 封装直通 GPU。
    pub fn prepare_frame_scene(
        &mut self,
        evaluator: &mut Context,
        wm: &mut WindowManager,
        font_metrics: &mut FontMetricsService,
        font_sizing: FontSizing,
        frame_id: FrameId,
    ) -> Option<PreparedSceneFrame> {
        let t_start = Instant::now();
        let mut stats = LayoutStats::default();

        // 1. 同步运行时 Face 表，检查帧存活性并读取帧基础几何
        evaluator.sync_runtime_faces_for_frame(frame_id);
        let frame_snapshot = {
            let frame = evaluator.frame_manager().get(frame_id)?;
            if frame.effective_window_system().is_none() {
                return None;
            }
            let vars = evaluator.variables();
            let params = frame_params_from_neovm(frame, evaluator.face_table(), vars);
            FrameMetaSnapshot {
                width_px: (frame.width as f32).max(1.0),
                height_px: (frame.height as f32).max(1.0),
                char_width: frame.char_width.max(1.0),
                char_height: frame.char_height.max(1.0),
                font_pixel_size: frame.font_pixel_size.max(6.0),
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
        };

        // 2. 构建或复用该 Frame 的字体度量与只读 Face 调色板（按帧隔离 face_change_count）
        let face_change_count = evaluator.frame_face_change_count(frame_id);
        let font_catalog_gen = font_metrics.font_catalog_generation();
        let palette_key = PaletteCacheKey {
            face_change_count,
            font_catalog_gen,
            font_pixel_size_bits: frame_snapshot.font_pixel_size.to_bits(),
            char_width_bits: frame_snapshot.char_width.to_bits(),
            char_height_bits: frame_snapshot.char_height.to_bits(),
            default_bg: frame_snapshot.default_bg_pixel,
            default_fg: frame_snapshot.default_fg_pixel,
            has_font_metrics: true,
        };
        let need_rebuild_palette = self
            .palette_cache
            .get(&frame_id)
            .is_none_or(|c| c.key != palette_key);
        if need_rebuild_palette {
            let built = build_frame_palette(
                evaluator,
                Some(font_metrics),
                font_sizing,
                &frame_snapshot,
                palette_key,
                self.palette_cache.get(&frame_id),
            );
            self.palette_cache.insert(frame_id, built);
        }

        let (
            palette_arc,
            palette_hash,
            default_bg,
            default_fg,
            fringe_bg,
            cursor_bg,
            cursor_fg,
            mode_line_active_style,
            mode_line_inactive_style,
            header_line_active_style,
            header_line_inactive_style,
            tab_line_style,
            line_number_style,
            line_number_current_style,
            border_color,
            line_h,
            char_w,
            ascent,
        ) = {
            let cached = self.palette_cache.get(&frame_id)?;
            (
                Arc::clone(&cached.registry.palette),
                cached.registry.palette.semantic_hash,
                cached.default_bg,
                cached.default_fg,
                cached.fringe_bg,
                cached.cursor_bg,
                cached.cursor_fg,
                cached.mode_line_active_style,
                cached.mode_line_inactive_style,
                cached.header_line_active_style,
                cached.header_line_inactive_style,
                cached.tab_line_style,
                cached.line_number_style,
                cached.line_number_current_style,
                cached.border_color,
                cached.registry.palette.line_height.max(1.0),
                cached.registry.palette.char_width.max(1.0),
                cached.registry.palette.ascent.max(1.0),
            )
        };

        // 3. 收集全部活体叶窗口，并收割死帧/死窗/死缓冲防止后台 Rayon 泄漏
        let live_frame_ids: Vec<FrameId> = evaluator.frame_manager().frame_list();
        self.retain_live_frames(&live_frame_ids);
        wm.retain_live_frames(&live_frame_ids);
        wm.retain_live_buffers(|bid| evaluator.edit.buffers.get(bid).is_some());

        let leaf_ids: Vec<WindowId> = evaluator
            .frame_manager()
            .leaf_window_paths(frame_id)
            .map(|paths| paths.into_iter().map(|(wid, _)| wid).collect())
            .unwrap_or_else(|| vec![frame_snapshot.selected_window]);
        wm.retain_live_windows_for_frame(frame_id, &leaf_ids);

        // 若有待展示的 echo message，确保 echo 缓冲区已准备就绪
        let has_current_message = evaluator.has_current_message();
        if has_current_message {
            evaluator.ensure_echo_area_buffers();
        }
        let echo_display_buf = if has_current_message {
            evaluator.echo_area_display_buffer()
        } else {
            None
        };

        // 收集各叶窗口元数据并构造 `WindowEvalInput`
        let mode_line_format_sym = intern("mode-line-format");
        let header_line_format_sym = intern("header-line-format");
        let tab_line_format_sym = intern("tab-line-format");
        let truncate_lines_sym = intern("truncate-lines");
        let word_wrap_sym = intern("word-wrap");
        let word_wrap_by_category_sym = intern("word-wrap-by-category");
        let tab_width_sym = intern("tab-width");

        let mut win_specs: Vec<WindowSpec> = Vec::with_capacity(leaf_ids.len());
        let mut eval_inputs: Vec<(WindowId, WindowEvalInput)> = Vec::with_capacity(leaf_ids.len());

        let t_snap0 = Instant::now();
        for &wid in &leaf_ids {
            let (
                is_minibuffer,
                is_selected,
                win_bounds,
                raw_buf_id,
                raw_start_char,
                raw_win_point,
                left_fringe_px,
                right_fringe_px,
                left_margin_cols,
                right_margin_cols,
                fringes_outside_margins,
            ) = {
                let Some(frame) = evaluator.frame_manager().get(frame_id) else {
                    return None;
                };
                let is_mini = frame.minibuffer_window == Some(wid);
                let is_sel = frame.selected_window == wid;
                let Some(win) = frame.find_window(wid) else {
                    continue;
                };
                let Some(bid) = win.buffer_id() else {
                    continue;
                };
                let b = win.bounds();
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
                let (lf, rf, f_outside) = if is_mini {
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
                (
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
                    f_outside,
                )
            };

            let mini_active = is_minibuffer && evaluator.minibuffer_window_is_active(wid);
            let is_echo_display = is_minibuffer && !mini_active && echo_display_buf.is_some();
            let buf_id = if is_echo_display {
                echo_display_buf.unwrap_or(raw_buf_id)
            } else {
                raw_buf_id
            };

            // 判断是否显示 tab-line / header-line / mode-line（严格自顶向下无重叠划区）
            let has_tab_line = if is_minibuffer {
                false
            } else {
                let fmt = visible_display_value(evaluator, buf_id, tab_line_format_sym)
                    .unwrap_or(Value::NIL);
                !fmt.is_nil() && win_bounds.height >= line_h * 3.0
            };
            let tab_line_h = if has_tab_line { line_h } else { 0.0 };
            let rem_after_tab = (win_bounds.height - tab_line_h).max(0.0);

            let has_header_line = if is_minibuffer {
                false
            } else {
                let fmt = visible_display_value(evaluator, buf_id, header_line_format_sym)
                    .unwrap_or(Value::NIL);
                !fmt.is_nil() && rem_after_tab >= line_h * 2.5
            };
            let header_line_h = if has_header_line { line_h } else { 0.0 };
            let rem_after_top = (rem_after_tab - header_line_h).max(0.0);

            let has_mode_line = if is_minibuffer {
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
            let tab_line_rect = (tab_line_h > 0.0).then(|| {
                Rect::new(win_bounds.x, win_bounds.y, win_bounds.width, tab_line_h)
            });
            let header_line_rect = (header_line_h > 0.0).then(|| {
                Rect::new(
                    win_bounds.x,
                    win_bounds.y + tab_line_h,
                    win_bounds.width,
                    header_line_h,
                )
            });
            let body_y = win_bounds.y + tab_line_h + header_line_h;
            let (lf_w, rf_w) = if !is_minibuffer
                && win_bounds.width > left_fringe_px + right_fringe_px + char_w * 2.0
            {
                (left_fringe_px, right_fringe_px)
            } else {
                (0.0, 0.0)
            };
            let raw_lm_w = (left_margin_cols as f32) * char_w;
            let raw_rm_w = (right_margin_cols as f32) * char_w;
            let avail_after_fringes = (win_bounds.width - lf_w - rf_w).max(0.0);
            let (lm_w, rm_w) = if !is_minibuffer
                && raw_lm_w + raw_rm_w + char_w * 2.0 <= avail_after_fringes
            {
                (raw_lm_w, raw_rm_w)
            } else if !is_minibuffer && (raw_lm_w > 0.0 || raw_rm_w > 0.0) {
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
                        .then(|| Rect::new(win_bounds.x, body_y, lf_w, body_h));
                    let lm_r = (lm_w > 0.0 && body_h > 0.0)
                        .then(|| Rect::new(win_bounds.x + lf_w, body_y, lm_w, body_h));
                    let tb = Rect::new(
                        win_bounds.x + lf_w + lm_w,
                        body_y,
                        (win_bounds.width - lf_w - rf_w - lm_w - rm_w).max(0.0),
                        body_h,
                    );
                    let rm_r = (rm_w > 0.0 && body_h > 0.0)
                        .then(|| Rect::new(tb.right(), body_y, rm_w, body_h));
                    let rf_r = (rf_w > 0.0 && body_h > 0.0)
                        .then(|| Rect::new(tb.right() + rm_w, body_y, rf_w, body_h));
                    (lf_r, lm_r, tb, rm_r, rf_r)
                } else {
                    let lm_r = (lm_w > 0.0 && body_h > 0.0)
                        .then(|| Rect::new(win_bounds.x, body_y, lm_w, body_h));
                    let lf_r = (lf_w > 0.0 && body_h > 0.0)
                        .then(|| Rect::new(win_bounds.x + lm_w, body_y, lf_w, body_h));
                    let tb = Rect::new(
                        win_bounds.x + lm_w + lf_w,
                        body_y,
                        (win_bounds.width - lf_w - rf_w - lm_w - rm_w).max(0.0),
                        body_h,
                    );
                    let rf_r = (rf_w > 0.0 && body_h > 0.0)
                        .then(|| Rect::new(tb.right(), body_y, rf_w, body_h));
                    let rm_r = (rm_w > 0.0 && body_h > 0.0)
                        .then(|| Rect::new(tb.right() + rf_w, body_y, rm_w, body_h));
                    (lf_r, lm_r, tb, rm_r, rf_r)
                };
            let mode_line_rect = (mode_line_h > 0.0).then(|| {
                Rect::new(
                    win_bounds.x,
                    body_y + body_h,
                    win_bounds.width,
                    mode_line_h,
                )
            });

            // 读取折行与 Tab 宽度设置
            let truncate_lines = visible_display_value(evaluator, buf_id, truncate_lines_sym)
                .is_some_and(|v| !v.is_nil());
            let word_wrap = visible_display_value(evaluator, buf_id, word_wrap_sym)
                .is_some_and(|v| !v.is_nil());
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

            let Some(buf) = evaluator.edit.buffers.get(buf_id) else {
                continue;
            };
            let total_bytes = buf.total_emacs_byte_end_pos().get();
            let total_chars = buf.total_char_end_pos().get();
            let begv_byte = if is_echo_display {
                0
            } else {
                buf.point_min_emacs_byte_pos().get().min(total_bytes)
            };
            let zv_byte = if is_echo_display {
                total_bytes
            } else {
                buf.point_max_emacs_byte_pos().get().clamp(begv_byte, total_bytes)
            };
            let begv_char = if is_echo_display {
                0
            } else {
                buf.point_min_char_pos().get().min(total_chars)
            };
            let zv_char = if is_echo_display {
                total_chars
            } else {
                buf.point_max_char_pos().get().clamp(begv_char, total_chars)
            };
            let buf_modiff = buf.modified_tick() as u64;
            let buf_name = buf.name_runtime_string_owned();
            let buf_file_name = buf
                .file_name_runtime_string_owned()
                .unwrap_or_default();
            let buf_modified = buf.modified_tick() > 0;

            // 选中窗使用 buffer 的 live point，非选中窗使用窗口记录的 point（echo 区无光标）
            let point_char = if is_echo_display {
                begv_char
            } else if is_selected {
                buf.point_char_pos().get().clamp(begv_char, zv_char)
            } else {
                raw_win_point.clamp(begv_char, zv_char)
            };
            let point_byte = if is_echo_display {
                begv_byte
            } else {
                buf.char_pos_to_emacs_byte_pos_clamped_no_alloc(CharPos0::new(point_char))
                    .get()
                    .clamp(begv_byte, zv_byte)
            };

            let mut start_char = if is_echo_display {
                begv_char
            } else {
                raw_start_char.clamp(begv_char, zv_char)
            };
            let mut start_byte = buf
                .char_pos_to_emacs_byte_pos_clamped_no_alloc(CharPos0::new(start_char))
                .get()
                .clamp(begv_byte, zv_byte);

            // 若 point 跑到 window_start 之前，立即按行首回拉（避免光标滚出视口上方）
            let mut start_adjusted = false;
            if !is_echo_display && point_byte < start_byte {
                let snap_tmp = buf.capture_snapshot();
                start_byte = snap_tmp
                    .text
                    .prev_newline(point_byte, begv_byte)
                    .map_or(begv_byte, |nl| (nl + 1).max(begv_byte));
                start_char = if snap_tmp.is_all_ascii() || !snap_tmp.is_multibyte() {
                    start_byte
                } else {
                    snap_tmp.text.byte_to_char(start_byte)
                };
                start_adjusted = true;
            }

            let visible_rows_est = ((text_body.height / line_h).ceil() as usize).max(1) + 4;
            let snap_preview = buf.capture_snapshot();
            let base_demand =
                compute_viewport_demand(&snap_preview, start_byte, zv_byte, visible_rows_est);
            let demand = match base_demand {
                TreeDemand::ByteRange(rng) => {
                    let mut end_b = rng.end().get().clamp(start_byte, zv_byte);
                    // 若上一帧因折叠块扩张过视口，同 (buffer, start_byte) 跨 `buf_modiff` 稳定复用已扩张终点
                    // （并在 EOB 流式追加时顺势延展至新尾端），避免流式输出每次改写都塌缩重走 Step 4.5！
                    if let Some(&(prev_bid, prev_start, prev_zv, prev_end)) =
                        self.last_viewport_end.get(&wid)
                        && prev_bid == buf_id
                        && prev_start == start_byte
                        && prev_end > end_b
                    {
                        let carried = if prev_end >= prev_zv && zv_byte > prev_zv {
                            zv_byte.min(prev_end.saturating_add(16 * 1024))
                        } else {
                            prev_end.min(zv_byte)
                        };
                        let aligned = if carried >= zv_byte {
                            zv_byte
                        } else {
                            snap_preview
                                .text
                                .next_newline(carried, zv_byte)
                                .map_or(zv_byte, |nl| nl + 1)
                        };
                        end_b = aligned.clamp(end_b, zv_byte);
                    }
                    TreeDemand::ByteRange(EmacsByteRange::new(
                        EmacsBytePos::new(start_byte),
                        EmacsBytePos::new(end_b),
                    ))
                }
                other => other,
            };

            // 若当前 buffer 开启了 fontification-functions（如 jit-lock / font-lock-mode），
            // 利用 TextPropsSnapshot 的 O(log N) all_fontified 幺半群秒检视口内是否存在未着色文本；
            // 已着色区间 0 开销直接跳过，仅首次未着色区按需在安全点触发一次着色。
            let has_fontify_hooks = visible_display_value(
                evaluator,
                buf_id,
                crate::fixed_symbols::FONTIFICATION_FUNCTIONS.id(),
            )
            .is_some_and(|v| !v.is_nil());
            let mut did_fontify = false;
            if has_fontify_hooks {
                if let TreeDemand::ByteRange(rng) = demand {
                    let s_b = rng.start().get().min(snap_preview.total_bytes());
                    let e_b = rng.end().get().min(snap_preview.total_bytes());
                    let s_c = if snap_preview.is_all_ascii() || !snap_preview.is_multibyte() {
                        s_b
                    } else {
                        snap_preview.text.byte_to_char(s_b)
                    };
                    let e_c = if snap_preview.is_all_ascii() || !snap_preview.is_multibyte() {
                        e_b
                    } else {
                        snap_preview.text.byte_to_char(e_b)
                    };
                    if s_c < e_c && snap_preview.first_unfontified_char_pos(s_c, e_c).is_some() {
                        let _ = neovm_core::emacs_core::xdisp::ensure_fontified_for_redisplay(
                            evaluator,
                            buf_id,
                            s_c as i64,
                            e_c as i64,
                        );
                        if evaluator.has_mode_line_display_flow()
                            || evaluator.redisplay_hook_flow_pending()
                        {
                            return None;
                        }
                        did_fontify = true;
                    }
                }
            }

            let Some(buf) = evaluator.edit.buffers.get(buf_id) else {
                continue;
            };
            let snap_for_assets = if did_fontify {
                buf.capture_snapshot()
            } else {
                snap_preview
            };
            let zv_byte = if is_echo_display {
                snap_for_assets.total_bytes()
            } else {
                buf.point_max_emacs_byte_pos()
                    .get()
                    .clamp(begv_byte, snap_for_assets.total_bytes())
            };
            let mut demand = if did_fontify {
                compute_viewport_demand(
                    &snap_for_assets,
                    start_byte.min(zv_byte),
                    zv_byte,
                    visible_rows_est,
                )
            } else {
                demand
            };
            let mut demand_end_byte = match demand {
                TreeDemand::ByteRange(rng) => rng.end().get().min(zv_byte),
                _ => zv_byte,
            };

            // 采集当前视口内的富渲染资产（Overlay 前后缀、图片/切片/动图、(space :align-to ...)、
            // 匿名 Face、非 ASCII 与异字体精确字宽、行号槽）；纯 ASCII 代码窗走零分配快路径返回 None。
            let mut win_assets = {
                let cached = self.palette_cache.get_mut(&frame_id)?;
                collect_window_render_assets(
                    evaluator,
                    &mut cached.registry,
                    Some(font_metrics),
                    wid,
                    buf_id,
                    &snap_for_assets,
                    begv_byte,
                    zv_byte,
                    start_byte,
                    demand_end_byte,
                    text_body,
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
                )
            };

            // 折叠 `invisible` 块前瞻预扩张：若初始估算窗口内已探到超长折叠区间，
            // 直接在 Step 4 派发前一次性跨过折叠终点并预留尾行，消除 Step 4.5 二次重采与取消重排！
            if !is_echo_display
                && demand_end_byte < zv_byte
                && let Some(a_ref) = win_assets.as_deref()
                && !a_ref.invisible_ranges.is_empty()
            {
                let mut hidden_bytes = 0usize;
                let mut max_inv_end = demand_end_byte;
                for r in &a_ref.invisible_ranges {
                    if r.end_byte <= start_byte {
                        continue;
                    }
                    if r.start_byte >= demand_end_byte {
                        break;
                    }
                    let ov_s = r.start_byte.max(start_byte);
                    let ov_e = r.end_byte.min(zv_byte);
                    hidden_bytes = hidden_bytes.saturating_add(ov_e.saturating_sub(ov_s));
                    if ov_e > max_inv_end {
                        max_inv_end = ov_e;
                    }
                }
                let span_len = demand_end_byte.saturating_sub(start_byte);
                if max_inv_end > demand_end_byte || (span_len > 0 && hidden_bytes * 2 >= span_len) {
                    let pre_end = expand_viewport_end_aligned(
                        &snap_for_assets,
                        max_inv_end.max(demand_end_byte),
                        hidden_bytes.clamp(8192, 65536),
                        zv_byte,
                    );
                    if pre_end > demand_end_byte {
                        demand_end_byte = pre_end;
                        demand = TreeDemand::ByteRange(EmacsByteRange::new(
                            EmacsBytePos::new(start_byte),
                            EmacsBytePos::new(demand_end_byte),
                        ));
                        let cached = self.palette_cache.get_mut(&frame_id)?;
                        win_assets = collect_window_render_assets(
                            evaluator,
                            &mut cached.registry,
                            Some(font_metrics),
                            wid,
                            buf_id,
                            &snap_for_assets,
                            begv_byte,
                            zv_byte,
                            start_byte,
                            demand_end_byte,
                            text_body,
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
                    }
                }
            }
            self.stamp_window_asset_epoch(wid, buf_id, palette_hash, &mut win_assets);

            let line_number_width_px = win_assets
                .as_ref()
                .and_then(|a| a.line_numbers)
                .map_or(0.0, |l| l.width_px);

            let ctx = BodyLayoutContext {
                window_id: wid.0,
                window_bits: Some(Value::make_window(wid.0).bits() as u64),
                text_area_width_px_bits: text_body.width.max(16.0).to_bits(),
                char_width_px_bits: char_w.to_bits(),
                line_height_px_bits: line_h.to_bits(),
                wrap_mode,
                word_wrap_by_category,
                tab_width,
                // 以语义调色板哈希作为 `font_epoch`：无关帧或无实质属性变化的 `face_change_count` 递增零重置！
                font_epoch: palette_hash,
                display_vars_hash: palette_hash,
                require_fontified: false,
                palette: Some(Arc::clone(&palette_arc)),
                assets: win_assets,
            };

            let since_lsn = wm
                .window(wid)
                .map_or(Lsn::default(), |w| w.applied_lsn());

            // 选中窗零节流实时出帧；非选中窗若有活跃进程输出则启用 16ms 合帧防刷屏抢核；
            // 交互窗口同步快路径放宽至 4 块，使单行滚动/2 行行号更新/小范围流式输出 0 Rayon 往返直出。
            wm.set_window_fast_path_max_blocks(wid, 4);
            if is_selected {
                wm.set_window_coalesce_interval(wid, None);
            } else {
                let has_live_proc = evaluator.processes().find_by_buffer_id(buf_id).is_some();
                wm.set_window_coalesce_interval(
                    wid,
                    if has_live_proc {
                        Some(Duration::from_millis(16))
                    } else {
                        None
                    },
                );
            }

            let Some(buf) = evaluator.edit.buffers.get(buf_id) else {
                continue;
            };
            let eval_in =
                WindowEvalInput::capture_from_buffer(frame_id, buf, since_lsn, ctx.clone(), demand);
            let snap = eval_in.snap.clone();
            eval_inputs.push((wid, eval_in));
            stats.buffer_snapshots_built += 1;

            win_specs.push(WindowSpec {
                window_id: wid,
                display_window_id: DisplayWindowId::new(wid.0 as i64),
                buffer_id: buf_id,
                is_minibuffer,
                is_selected,
                is_echo_display,
                outer_bounds: win_bounds,
                tab_line_rect,
                header_line_rect,
                left_fringe_rect,
                left_margin_rect,
                text_body,
                right_margin_rect,
                right_fringe_rect,
                mode_line_rect,
                left_fringe_w: lf_w,
                right_fringe_w: rf_w,
                left_margin_w: lm_w,
                right_margin_w: rm_w,
                left_margin_cols,
                right_margin_cols,
                fringes_outside_margins,
                line_number_width_px,
                begv_byte,
                zv_char,
                zv_byte,
                start_char,
                start_byte,
                demand_end_byte,
                start_adjusted,
                point_char,
                point_byte,
                total_chars,
                total_bytes,
                buf_modiff,
                buf_name,
                buf_file_name,
                buf_modified,
                visible_rows_est,
                snap,
                ctx,
            });
        }
        let snap_us = t_snap0.elapsed().as_micros() as u64;

        // 4. 由 WindowManager 批量求值全部活体窗口（1ms 预算 + Rayon 多核）
        let prev_win_stats: Vec<Option<WindowIncStats>> = win_specs
            .iter()
            .map(|spec| wm.window(spec.window_id).map(|w| w.stats))
            .collect();
        let frame_input = FrameSharedInput {
            active_faces_hash: palette_hash,
            active_face_count: self
                .palette_cache
                .get(&frame_id)
                .map_or(1, |c| c.registry.faces.len()),
            total_face_entries: self
                .palette_cache
                .get(&frame_id)
                .map_or(1, |c| c.registry.faces.len()),
            display_vars_hash: palette_hash,
        };

        let t_eval0 = Instant::now();
        let now = Instant::now();
        let eval_results = wm.eval_frame(
            &frame_input,
            &eval_inputs,
            now,
            Duration::from_millis(1),
        );
        let eval_us = t_eval0.elapsed().as_micros() as u64;

        // 新建窗口也在首帧后补设交互快路径上限（4 块），确保第 2 帧起即可走零 Rayon 往返直出
        for spec in &win_specs {
            wm.set_window_fast_path_max_blocks(spec.window_id, 4);
        }

        // 将求值结果映射到窗口索引，缺失时安全回退上次快照（永不闪屏），并记录是否发生预算降级
        let mut window_outputs: Vec<Option<WindowEvalOutput>> = Vec::with_capacity(win_specs.len());
        let mut window_was_degraded: Vec<bool> = Vec::with_capacity(win_specs.len());
        for (idx, (_, sig)) in eval_results.into_iter().enumerate() {
            let wid = win_specs[idx].window_id;
            let (out, degraded) = match sig {
                IncSignal::Ready(o) => (Some(o), false),
                IncSignal::Degraded { value: Some(o), .. } => (Some(o), true),
                IncSignal::Degraded { value: None, .. } | IncSignal::Abort(_) => (
                    wm.window(wid).and_then(|w| w.peek_last_output().cloned()),
                    true,
                ),
            };
            window_outputs.push(out);
            window_was_degraded.push(degraded);
        }

        // 4.5 折叠 `invisible` 块自适应视口填满：
        // 若某窗口因存在折叠块（如 `agent-shell-ui` 上百行隐藏工具输出）导致初始估算字节段
        // 产出的可见行高不足填满视口，按几何步长扩张 `demand_end_byte` 直至填满视口或抵达 `zv_byte`，
        // 彻底避免视口截断与后续 `point_is_below_viewport` 误判导致光标移动时频繁跳动 `window-start`！
        const EXPAND_STEPS: [usize; 6] = [
            16 * 1024,
            64 * 1024,
            256 * 1024,
            1024 * 1024,
            4 * 1024 * 1024,
            usize::MAX,
        ];
        for idx in 0..win_specs.len() {
            // 若 Step 4 因 1ms 预算降级（仍有在途 Rayon 块），绝不误判为折叠块而继续扩张取消在途任务！
            if window_was_degraded[idx]
                || win_specs[idx].is_echo_display
                || win_specs[idx].text_body.height < line_h
            {
                continue;
            }
            for &step in &EXPAND_STEPS {
                let Some(out) = window_outputs[idx].as_ref() else {
                    break;
                };
                let (filled_h, frontier_b, hit_unmeasured) =
                    measure_viewport_coverage(&win_specs[idx], out);
                // 仅当前沿已抵达当前 `demand_end_byte` 仍未填满视口时才扩张；
                // 若 `frontier_b < demand_end_byte` 说明当前需求区间尚未算完，立即止步防雪崩。
                if filled_h >= win_specs[idx].text_body.height
                    || !hit_unmeasured
                    || frontier_b >= win_specs[idx].zv_byte
                    || frontier_b < win_specs[idx].demand_end_byte
                {
                    break;
                }
                let next_end = expand_viewport_end_aligned(
                    &win_specs[idx].snap,
                    frontier_b.max(win_specs[idx].demand_end_byte),
                    step,
                    win_specs[idx].zv_byte,
                );
                if next_end <= win_specs[idx].demand_end_byte {
                    break;
                }
                let expanded_demand = TreeDemand::ByteRange(EmacsByteRange::new(
                    EmacsBytePos::new(win_specs[idx].start_byte),
                    EmacsBytePos::new(next_end),
                ));
                let mut refreshed_assets = self.palette_cache.get_mut(&frame_id).and_then(|cached| {
                    let spec = &win_specs[idx];
                    collect_window_render_assets(
                        evaluator,
                        &mut cached.registry,
                        Some(font_metrics),
                        spec.window_id,
                        spec.buffer_id,
                        &spec.snap,
                        spec.begv_byte,
                        spec.zv_byte,
                        spec.start_byte,
                        next_end,
                        spec.text_body,
                        spec.left_fringe_w,
                        spec.right_fringe_w,
                        spec.left_margin_w,
                        spec.right_margin_w,
                        spec.fringes_outside_margins,
                        spec.point_byte,
                        frame_snapshot.image_scale_environment,
                        frame_snapshot.window_system.clone(),
                        font_sizing,
                        frame_snapshot.near_same_threshold,
                        line_number_style,
                        line_number_current_style,
                    )
                });
                self.stamp_window_asset_epoch(
                    win_specs[idx].window_id,
                    win_specs[idx].buffer_id,
                    palette_hash,
                    &mut refreshed_assets,
                );
                let mut exp_ctx = win_specs[idx].ctx.clone();
                exp_ctx.assets = refreshed_assets;
                if let Some(buf) = evaluator.edit.buffers.get(win_specs[idx].buffer_id) {
                    let since_lsn = wm
                        .window(win_specs[idx].window_id)
                        .map_or(Lsn::default(), |w| w.applied_lsn());
                    let exp_in = WindowEvalInput::capture_from_buffer(
                        frame_id,
                        buf,
                        since_lsn,
                        exp_ctx.clone(),
                        expanded_demand,
                    );
                    let exp_sig = wm.eval_window_budgeted(
                        win_specs[idx].window_id,
                        &frame_input,
                        &exp_in,
                        Instant::now(),
                        Duration::from_millis(4),
                    );
                    match exp_sig {
                        IncSignal::Ready(o) => {
                            window_outputs[idx] = Some(o);
                            win_specs[idx].demand_end_byte = next_end;
                            win_specs[idx].snap = exp_in.snap;
                            win_specs[idx].ctx = exp_ctx;
                        }
                        IncSignal::Degraded { value: Some(o), .. } => {
                            window_outputs[idx] = Some(o);
                            win_specs[idx].demand_end_byte = next_end;
                            win_specs[idx].snap = exp_in.snap;
                            win_specs[idx].ctx = exp_ctx;
                            window_was_degraded[idx] = true;
                            break;
                        }
                        IncSignal::Degraded { value: None, .. } | IncSignal::Abort(_) => {
                            window_was_degraded[idx] = true;
                            break;
                        }
                    }
                } else {
                    break;
                }
            }
        }

        // 5. 若某选中窗的 point 滚出了视口底部，自动重定位 window_start（跳过折叠不可见区）并单窗复算一次
        for idx in 0..win_specs.len() {
            if win_specs[idx].is_echo_display || win_specs[idx].text_body.height < line_h {
                continue;
            }
            let Some(out) = window_outputs[idx].as_ref() else {
                continue;
            };
            let spec = &win_specs[idx];
            // 若当前窗因预算降级仍有块未算完，且光标位于已请求的 `demand_end_byte` 之内，
            // 绝不因未测占位而误跳 `window-start`！
            if window_was_degraded[idx] && spec.point_byte <= spec.demand_end_byte {
                continue;
            }
            if !point_is_below_viewport(spec, out, line_h) {
                continue;
            }
            let target_lines_above = (spec.visible_rows_est / 2).max(1);
            let new_start_byte = rewind_lines_from_byte_visible(
                evaluator,
                spec.buffer_id,
                &spec.snap,
                spec.begv_byte,
                spec.point_byte,
                target_lines_above,
            );
            if new_start_byte == spec.start_byte {
                continue;
            }
            let new_start_char = if spec.snap.is_all_ascii() || !spec.snap.is_multibyte() {
                new_start_byte
            } else {
                spec.snap.text.byte_to_char(new_start_byte)
            };
            let base_new_demand = compute_viewport_demand(
                &spec.snap,
                new_start_byte,
                spec.zv_byte,
                spec.visible_rows_est,
            );
            let new_demand_end_byte = match base_new_demand {
                TreeDemand::ByteRange(rng) => {
                    let pt_line_end = spec
                        .snap
                        .text
                        .next_newline(spec.point_byte.min(spec.zv_byte), spec.zv_byte)
                        .map_or(spec.zv_byte, |nl| nl + 1);
                    rng.end().get().max(pt_line_end).min(spec.zv_byte)
                }
                _ => spec.zv_byte,
            };
            let new_demand = TreeDemand::ByteRange(EmacsByteRange::new(
                EmacsBytePos::new(new_start_byte),
                EmacsBytePos::new(new_demand_end_byte),
            ));
            let mut refreshed_assets = self.palette_cache.get_mut(&frame_id).and_then(|cached| {
                collect_window_render_assets(
                    evaluator,
                    &mut cached.registry,
                    Some(font_metrics),
                    spec.window_id,
                    spec.buffer_id,
                    &spec.snap,
                    spec.begv_byte,
                    spec.zv_byte,
                    new_start_byte,
                    new_demand_end_byte,
                    spec.text_body,
                    spec.left_fringe_w,
                    spec.right_fringe_w,
                    spec.left_margin_w,
                    spec.right_margin_w,
                    spec.fringes_outside_margins,
                    spec.point_byte,
                    frame_snapshot.image_scale_environment,
                    frame_snapshot.window_system.clone(),
                    font_sizing,
                    frame_snapshot.near_same_threshold,
                    line_number_style,
                    line_number_current_style,
                )
            });
            self.stamp_window_asset_epoch(
                spec.window_id,
                spec.buffer_id,
                palette_hash,
                &mut refreshed_assets,
            );
            let mut retry_ctx = spec.ctx.clone();
            retry_ctx.assets = refreshed_assets;
            if let Some(buf) = evaluator.edit.buffers.get(spec.buffer_id) {
                let since_lsn = wm
                    .window(spec.window_id)
                    .map_or(Lsn::default(), |w| w.applied_lsn());
                let retry_in = WindowEvalInput::capture_from_buffer(
                    frame_id,
                    buf,
                    since_lsn,
                    retry_ctx.clone(),
                    new_demand,
                );
                let retry_sig = wm.eval_window_budgeted(
                    spec.window_id,
                    &frame_input,
                    &retry_in,
                    Instant::now(),
                    Duration::from_millis(2),
                );
                if let IncSignal::Ready(o) | IncSignal::Degraded { value: Some(o), .. } = retry_sig
                {
                    window_outputs[idx] = Some(o);
                    win_specs[idx].start_byte = new_start_byte;
                    win_specs[idx].start_char = new_start_char;
                    win_specs[idx].demand_end_byte = new_demand_end_byte;
                    win_specs[idx].start_adjusted = true;
                    win_specs[idx].snap = retry_in.snap;
                    win_specs[idx].ctx = retry_ctx;
                }
            }
        }

        // 记录本帧各窗最终视口终点，供下帧稳态零重排复用
        for spec in &win_specs {
            if !spec.is_echo_display {
                self.last_viewport_end.insert(
                    spec.window_id,
                    (
                        spec.buffer_id,
                        spec.start_byte,
                        spec.zv_byte,
                        spec.demand_end_byte,
                    ),
                );
            }
        }

        // 6. 直接零拷贝组装 `FrameScene` 窗口节点、光标、分隔线、并收集新增字符字体
        let presentation_raw = evaluator.begin_interaction_presentation();
        let presentation_id = PresentationId::new(presentation_raw);

        let mut background_quads: Vec<QuadPrimitive> = Vec::with_capacity(win_specs.len() + 1);
        let mut scene_windows: Vec<WindowSceneNode> = Vec::with_capacity(win_specs.len());
        let mut frame_borders: Vec<QuadPrimitive> = Vec::new();
        let mut scene_cursors: Vec<WindowCursor> = Vec::with_capacity(win_specs.len());
        let mut state_cursors: Vec<CursorItem> = Vec::with_capacity(win_specs.len());
        let mut phys_cursor: Option<PhysCursor> = None;
        let mut window_infos: Vec<WindowInfo> = Vec::with_capacity(win_specs.len());
        let mut window_snapshots: Vec<WindowPresentationSnapshot> =
            Vec::with_capacity(win_specs.len());
        let mut accepted_window_ids: Vec<WindowId> = Vec::with_capacity(win_specs.len());
        let mut window_end_updates: Vec<(WindowId, usize, usize, usize, usize, usize)> =
            Vec::with_capacity(win_specs.len());

        let mut new_ascii_by_face: Vec<(FaceId, [u64; 2])> = Vec::new();
        let mut new_non_ascii: Vec<(FaceId, char)> = Vec::new();
        let mut seen_new_non_ascii: FxHashSet<(FaceId, char)> = FxHashSet::default();
        let mut active_animated_images: Vec<ImageId> = Vec::new();
        let mut total_rows_scene = 0u32;
        let mut reused_rows_scene = 0u32;
        let mut relaid_body_rows_scene = 0u32;
        let mut selected_window_chrome_generated = false;

        let t_walk0 = Instant::now();
        for (idx, spec) in win_specs.iter().enumerate() {
            // 窗口背景填充与左右 Fringe 边栏底色
            background_quads.push(QuadPrimitive::solid(
                spec.outer_bounds,
                Some(spec.outer_bounds),
                default_bg,
            ));
            if let Some(lf) = spec.left_fringe_rect {
                background_quads.push(QuadPrimitive::solid(lf, Some(spec.outer_bounds), fringe_bg));
            }
            if let Some(rf) = spec.right_fringe_rect {
                background_quads.push(QuadPrimitive::solid(rf, Some(spec.outer_bounds), fringe_bg));
            }

            // 窗口之间右侧分割线
            if !spec.is_minibuffer && spec.outer_bounds.right() + 0.5 < frame_snapshot.width_px {
                let divider_x = (spec.outer_bounds.right() - 1.0).max(spec.outer_bounds.x);
                frame_borders.push(QuadPrimitive::solid(
                    Rect::new(divider_x, spec.outer_bounds.y, 1.0, spec.outer_bounds.height),
                    None,
                    border_color,
                ));
            }

            // 挂载 BodyView 行（零 SubScene 重建！）并经共享 SnapshotRowBuilder 导出完整逐字符语义快照
            let mut body_rows: Vec<Arc<RowSceneNode>> = Vec::new();
            let mut snap_builder = SnapshotRowBuilder::new(
                spec.outer_bounds.y,
                spec.text_body.y,
                char_w,
                true,
            );
            let mut cur_y = spec.text_body.y;
            let body_bottom = spec.text_body.y + spec.text_body.height;
            let mut last_visible_char = spec.start_char;
            let mut last_visible_byte = spec.start_byte;
            let mut found_cursor: Option<(f32, f32, f32, f32, f32, u32, u16)> = None; // (x, y, w, h, ascent, row_slot, col)
            let mut last_row_ended_with_nl = false;
            let mut last_row_char_end = spec.start_char;
            let mut cur_win_block_ids: FxHashSet<u64> = FxHashSet::default();
            let mut win_relaid_rows = 0u32;

            if let Some(out) = window_outputs[idx].as_ref() {
                let prev_block_ids = self.last_window_block_ids.get(&spec.window_id);
                let tree = &out.body.value.focus.view.tree;
                if let Some((start_leaf_idx, prefix, _)) = seek_start_leaf(tree, spec.start_byte) {
                    let mut block_abs_byte = prefix.buf_bytes;
                    let mut block_abs_char = if spec.snap.is_all_ascii() || !spec.snap.is_multibyte()
                    {
                        block_abs_byte
                    } else {
                        spec.snap.text.byte_to_char(block_abs_byte)
                    };

                    'walk_blocks: for leaf_idx in start_leaf_idx..tree.len() {
                        let Some(leaf) = tree.get(leaf_idx) else {
                            break 'walk_blocks;
                        };
                        match leaf {
                            BlockSlot::Measured(block) => {
                                let block_reused =
                                    prev_block_ids.is_some_and(|set| set.contains(&block.block_id));
                                cur_win_block_ids.insert(block.block_id);
                                for line in &block.lines {
                                    let rel_b0 = line.byte_start.saturating_sub(block.base_byte);
                                    let rel_b1 = line.byte_end.saturating_sub(block.base_byte);
                                    let line_abs_b0 = block_abs_byte + rel_b0;
                                    let line_abs_b1 = block_abs_byte + rel_b1;
                                    let rel_c0 = line.char_start.saturating_sub(block.base_char);
                                    let rel_c1 = line.char_end.saturating_sub(block.base_char);
                                    let line_abs_c0 = block_abs_char + rel_c0;
                                    let line_abs_c1 = block_abs_char + rel_c1;

                                    // 跳过 start_byte 之前已经结束的行；越过窄化上界 zv_byte 立即止步
                                    if line_abs_b1 <= spec.start_byte
                                        && !(line_abs_b0 == spec.start_byte
                                            && line_abs_b1 == spec.start_byte)
                                    {
                                        continue;
                                    }
                                    if line_abs_b0 >= spec.zv_byte
                                        && !(line_abs_b0 == spec.zv_byte
                                            && line_abs_b1 == spec.zv_byte)
                                    {
                                        break 'walk_blocks;
                                    }

                                    let row_h = line.height_px.max(1.0);
                                    if cur_y >= body_bottom {
                                        break 'walk_blocks;
                                    }

                                    let row_slot = body_rows.len() as u32;
                                    let row_bounds = Rect::new(
                                        spec.text_body.x,
                                        cur_y,
                                        spec.text_body.width,
                                        row_h,
                                    );
                                    let mut row_node = RowSceneNode::from_local_subscene(
                                        RowSceneId {
                                            window_id: spec.display_window_id,
                                            role: GlyphRowRole::Text,
                                            row_slot,
                                        },
                                        line.content_hash,
                                        row_bounds,
                                        Some(spec.text_body),
                                        &line.local_primitives,
                                        Arc::clone(&line.sub_scene),
                                    );
                                    if line.left_fringe.is_some() || line.right_fringe.is_some() {
                                        let fringe_clip = Some(Rect::new(
                                            spec.outer_bounds.x,
                                            spec.text_body.y,
                                            spec.outer_bounds.width,
                                            spec.text_body.height,
                                        ));
                                        if let Some(lf) = line.left_fringe
                                            && let Some(lf_rect) = spec.left_fringe_rect
                                        {
                                            row_node.primitives.fringes.push(FringePrimitive {
                                                bounds: Rect::new(
                                                    lf_rect.x,
                                                    cur_y,
                                                    lf_rect.width,
                                                    row_h,
                                                ),
                                                clip_rect: fringe_clip,
                                                bitmap_index: lf.bitmap_index,
                                                fg: lf.fg,
                                                bg: lf.bg,
                                                side: FringeSide::Left,
                                                kind: FringeBitmapKind::RowBitmap,
                                            });
                                        }
                                        if let Some(rf) = line.right_fringe
                                            && let Some(rf_rect) = spec.right_fringe_rect
                                        {
                                            row_node.primitives.fringes.push(FringePrimitive {
                                                bounds: Rect::new(
                                                    rf_rect.x,
                                                    cur_y,
                                                    rf_rect.width,
                                                    row_h,
                                                ),
                                                clip_rect: fringe_clip,
                                                bitmap_index: rf.bitmap_index,
                                                fg: rf.fg,
                                                bg: rf.bg,
                                                side: FringeSide::Right,
                                                kind: FringeBitmapKind::RowBitmap,
                                            });
                                        }
                                    }

                                    // 收集本行活跃动图 ID
                                    for &img_id in &line.animated_images {
                                        if !active_animated_images.contains(&img_id) {
                                            active_animated_images.push(img_id);
                                        }
                                    }

                                    // 仅收集尚未登记过的新字符（稳态几乎 0 工作量）
                                    if let Some(cached) = self.palette_cache.get(&frame_id) {
                                        collect_missing_row_chars(
                                            &line.local_primitives.text_glyphs,
                                            line.has_non_ascii,
                                            &cached.registry,
                                            &mut new_ascii_by_face,
                                            &mut new_non_ascii,
                                            &mut seen_new_non_ascii,
                                        );
                                    }

                                    snap_builder.push_visual_line(
                                        row_slot,
                                        cur_y,
                                        row_h,
                                        line,
                                        line_abs_c0,
                                        line_abs_c1,
                                        spec.zv_char,
                                        None,
                                    );

                                    // 检查光标是否落在本视觉行内
                                    // 跳过由零宽 `before-string` 拆出的纯虚拟前导行，确保光标落在真正的缓冲正文行上。
                                    let is_pure_virtual_leading_row = line_abs_c0 == line_abs_c1
                                        && line_abs_b0 == line_abs_b1
                                        && !line.ends_at_newline
                                        && line.char_anchors.is_empty()
                                        && line_abs_c1 < spec.zv_char;
                                    if !spec.is_echo_display
                                        && !is_pure_virtual_leading_row
                                        && found_cursor.is_none()
                                        && spec.point_char >= line_abs_c0
                                    {
                                        // 只有缓冲/窄化真正末尾行（`!ends_at_newline && line_abs_c1 >= zv_char`）
                                        // 才允许接收 `point_char == line_abs_c1`；普通折行或 `display "\n"` 尾行的
                                        // `line_abs_c1` 属于下一视觉行的首字符，绝不能被前一行右边界截胡！
                                        let is_eob_row =
                                            !line.ends_at_newline && line_abs_c1 >= spec.zv_char;
                                        let fits_this_row = if is_eob_row {
                                            spec.point_char <= line_abs_c1
                                        } else {
                                            spec.point_char < line_abs_c1
                                        };
                                        if fits_this_row {
                                            let rel = spec.point_char - line_abs_c0;
                                            let (cx, cw) = line
                                                .locate_rel_char_x(rel, char_w)
                                                .unwrap_or((line.content_start_x, char_w));
                                            let col = ((cx / char_w).round().max(0.0) as u16)
                                                .min(u16::MAX);
                                            let cw_clamped = cw.max(char_w * 0.5);
                                            found_cursor = Some((
                                                spec.text_body.x + cx,
                                                cur_y,
                                                cw_clamped,
                                                row_h,
                                                line.ascent_px.max(1.0),
                                                row_slot,
                                                col,
                                            ));
                                        }
                                    }

                                    body_rows.push(Arc::new(row_node));
                                    total_rows_scene += 1;
                                    if block_reused {
                                        reused_rows_scene += 1;
                                    } else {
                                        relaid_body_rows_scene += 1;
                                        win_relaid_rows += 1;
                                    }
                                    cur_y += row_h;
                                    last_visible_char = line_abs_c1;
                                    last_visible_byte = line_abs_b1;
                                    last_row_ended_with_nl = line.ends_at_newline;
                                    last_row_char_end = line_abs_c1;
                                }
                                block_abs_byte += block.buf_bytes;
                                block_abs_char += block.buf_chars;
                            }
                            BlockSlot::Unmeasured { .. } => {
                                // 视口外未测冷块（或后台仍在算的块），立刻止步
                                break 'walk_blocks;
                            }
                        }
                    }
                }
            }

            // 空缓冲但存在挂在字节 0 处的零宽 overlay `before-string`/`after-string` 时，发射虚拟行
            if body_rows.is_empty()
                && spec.total_bytes == 0
                && let Some(assets) = spec.ctx.assets.as_deref()
                && !assets.point_affixes.is_empty()
                && cur_y < body_bottom
            {
                let empty_rows = build_empty_buffer_affix_rows(
                    spec.display_window_id,
                    spec.text_body,
                    cur_y,
                    body_bottom,
                    &assets.point_affixes,
                    &palette_arc,
                    assets,
                    default_bg,
                    &mut active_animated_images,
                );
                for (row_node, row_h, row_ascent, row_w, has_non_ascii) in empty_rows {
                    let row_slot = body_rows.len() as u32;
                    if let Some(cached) = self.palette_cache.get(&frame_id) {
                        collect_missing_row_chars(
                            &row_node.primitives.text_glyphs,
                            has_non_ascii,
                            &cached.registry,
                            &mut new_ascii_by_face,
                            &mut new_non_ascii,
                            &mut seen_new_non_ascii,
                        );
                    }
                    snap_builder.push_virtual_affix_row(
                        row_slot,
                        cur_y,
                        row_h,
                        row_w,
                        LispCharPos1::from_one_based_usize(1),
                    );
                    if found_cursor.is_none() && !spec.is_echo_display {
                        found_cursor = Some((
                            spec.text_body.x + spec.line_number_width_px,
                            cur_y,
                            char_w,
                            row_h,
                            row_ascent,
                            row_slot,
                            0,
                        ));
                    }
                    body_rows.push(Arc::new(row_node));
                    total_rows_scene += 1;
                    cur_y += row_h;
                }
            }

            // 空缓冲或末尾换行后 EOB 处的光标与快照空行放置：
            // 无论当前光标是否位于 EOB，末尾换行后可见的空行均写入 `snap_builder`，
            // 确保鼠标点击该行与同步查询均能精确命中 `zv + 1`。
            let need_eob_empty_row = !spec.is_echo_display
                && spec.text_body.height >= 1.0
                && cur_y < body_bottom
                && (body_rows.is_empty()
                    || (last_row_ended_with_nl && last_row_char_end >= spec.zv_char));
            if need_eob_empty_row {
                let row_slot = body_rows.len() as u32;
                let ch = line_h.min((body_bottom - cur_y).max(1.0));
                let eob_c = if body_rows.is_empty() {
                    spec.start_char.min(spec.zv_char)
                } else {
                    spec.zv_char
                };
                let eob_lisp = LispCharPos1::from_one_based_usize(eob_c + 1);
                if found_cursor.is_none()
                    && (body_rows.is_empty() || spec.point_char >= last_row_char_end)
                {
                    let cursor_x = spec.text_body.x + spec.line_number_width_px;
                    found_cursor = Some((cursor_x, cur_y, char_w, ch, ascent, row_slot, 0));
                }
                snap_builder.push_eob_empty_row(
                    row_slot,
                    cur_y,
                    ch,
                    spec.line_number_width_px,
                    eob_lisp,
                );
            }

            // 发射光标（严格遵循 `cursor-type` 与 `cursor-in-non-selected-windows`）并同步填写入 WindowDisplaySnapshot
            let mut snap_phys_cursor: Option<WindowCursorSnapshot> = None;
            let mut snap_logical_cursor: Option<WindowCursorPos> = None;
            let mut snap_logical_dims: Option<LogicalCursorDimensions> = None;
            let resolved_cursor_style = resolve_window_cursor_style(
                evaluator,
                spec.buffer_id,
                spec.is_selected,
            );
            if let Some((cx, cy, cw, ch, cur_ascent, row_slot, col)) = found_cursor
                && let Some((style, cursor_kind)) = resolved_cursor_style
            {
                let slot_id = DisplaySlotId {
                    window_id: spec.display_window_id,
                    row: row_slot,
                    col,
                };
                let cur_snap = WindowCursorSnapshot {
                    kind: cursor_kind,
                    x: (cx - spec.text_body.x).round() as i64,
                    y: (cy - spec.text_body.y).round() as i64,
                    width: cw.round().max(1.0) as i64,
                    height: ch.round().max(1.0) as i64,
                    ascent: cur_ascent.round() as i64,
                    row: row_slot as i64,
                    col: col as i64,
                };
                snap_logical_cursor = Some(WindowCursorPos::from_snapshot(&cur_snap));
                snap_logical_dims = Some(LogicalCursorDimensions {
                    width: cw.round().max(1.0) as u32,
                    height: ch.round().max(1.0) as u32,
                });
                snap_phys_cursor = Some(cur_snap);

                let active_cursor = WindowCursor {
                    window_id: spec.display_window_id,
                    slot_id,
                    x: cx,
                    y: cy,
                    width: cw,
                    height: ch,
                    style,
                    color: cursor_bg,
                    cursor_fg,
                    ascent: cur_ascent,
                    active: spec.is_selected,
                    clip_window_id: Some(spec.display_window_id),
                };
                scene_cursors.push(active_cursor);
                if spec.is_selected {
                    phys_cursor = Some(PhysCursor {
                        window_id: spec.display_window_id,
                        charpos: spec.point_char,
                        row: row_slot as usize,
                        col,
                        slot_id,
                        x: cx,
                        y: cy,
                        width: cw,
                        height: ch,
                        ascent: cur_ascent,
                        style,
                        color: cursor_bg,
                        cursor_fg,
                    });
                } else {
                    state_cursors.push(CursorItem {
                        window_id: spec.display_window_id,
                        role: CursorItemRole::WindowCaret {
                            charpos: spec.point_char,
                        },
                        slot_id,
                        x: cx,
                        y: cy,
                        width: cw,
                        height: ch,
                        style,
                        color: cursor_bg,
                        cursor_fg,
                        ascent: cur_ascent,
                        clip_window_id: Some(spec.display_window_id),
                    });
                }
            }

            // 若有更新的 window_start，在 mode-line 展开前写回以让 %p/%l 精确反映最新视口
            if spec.start_adjusted {
                let _ = evaluator.publish_redisplay_window_start(
                    frame_id,
                    spec.window_id,
                    LispCharPos1::from_one_based_usize(spec.start_char + 1),
                );
            }
            window_end_updates.push((
                spec.window_id,
                spec.zv_char,
                spec.zv_byte,
                last_visible_char.min(spec.zv_char),
                last_visible_byte.min(spec.zv_byte),
                body_rows.len(),
            ));

            // 渲染富文本 tab-line / header-line / mode-line（完整支持多 Face、图片/SVG 条与 `(space :align-to ...)`）
            let mut chrome_rows: Vec<Arc<RowSceneNode>> = Vec::new();
            let chrome_bands = [
                (
                    spec.tab_line_rect,
                    tab_line_format_sym,
                    GlyphRowRole::TabLine,
                    2u8,
                    tab_line_style,
                    false,
                ),
                (
                    spec.header_line_rect,
                    header_line_format_sym,
                    GlyphRowRole::HeaderLine,
                    1u8,
                    if spec.is_selected {
                        header_line_active_style
                    } else {
                        header_line_inactive_style
                    },
                    false,
                ),
                (
                    spec.mode_line_rect,
                    mode_line_format_sym,
                    GlyphRowRole::ModeLine,
                    0u8,
                    if spec.is_selected {
                        mode_line_active_style
                    } else {
                        mode_line_inactive_style
                    },
                    true,
                ),
            ];
            for (band_rect_opt, fmt_sym, role, role_code, base_style, is_mode_line) in chrome_bands {
                let Some(band_rect) = band_rect_opt else {
                    continue;
                };
                let target_cols = (band_rect.width / char_w).floor().max(1.0) as usize;
                let format_val = evaluator
                    .buffer_manager()
                    .get(spec.buffer_id)
                    .and_then(|b| b.buffer_local_value_id(fmt_sym))
                    .or_else(|| visible_display_value(evaluator, spec.buffer_id, fmt_sym))
                    .unwrap_or(Value::NIL);
                if format_val.is_nil() {
                    continue;
                }
                let rendered =
                    neovm_core::emacs_core::xdisp::format_mode_line_for_display_with_sources(
                        evaluator,
                        format_val,
                        Value::make_window(spec.window_id.0),
                        Value::make_buffer(spec.buffer_id),
                        target_cols,
                    );
                // 严守 GNU 非局部退出契约：若 mode/header/tab-line 求值触发 Flow，立刻安全中止本帧
                if evaluator.has_mode_line_display_flow()
                    || evaluator.redisplay_hook_flow_pending()
                {
                    evaluator.retire_interaction_presentation(presentation_raw);
                    return None;
                }
                if is_mode_line && spec.is_selected {
                    selected_window_chrome_generated = true;
                }

                let rendered_val = rendered.value();
                let mut newly_registered = false;
                let segments = {
                    let cached = self.palette_cache.get_mut(&frame_id)?;
                    let resolver = FaceResolver::new_with_font_sizing_and_threshold(
                        evaluator.face_table(),
                        cached.registry.default_resolved.fg,
                        cached.registry.default_resolved.bg,
                        cached.registry.palette.font_size,
                        frame_snapshot.window_system.clone(),
                        font_sizing,
                        frame_snapshot.near_same_threshold,
                    );
                    let base_resolved = match role_code {
                        2 => cached.tab_line_resolved.clone(),
                        1 => {
                            if spec.is_selected {
                                cached.header_line_active_resolved.clone()
                            } else {
                                cached.header_line_inactive_resolved.clone()
                            }
                        }
                        _ => {
                            if spec.is_selected {
                                cached.mode_line_active_resolved.clone()
                            } else {
                                cached.mode_line_inactive_resolved.clone()
                            }
                        }
                    };
                    let mut pctx = PixelCalcContext::for_chrome_row(
                        band_rect.width,
                        char_w,
                        band_rect.height,
                        HashMap::new(),
                    );
                    pctx.left_fringe_width = spec.left_fringe_w as f64;
                    pctx.right_fringe_width = spec.right_fringe_w as f64;
                    let catalog = evaluator
                        .local_display_host_ref()
                        .and_then(|h| h.image_catalog_shared())
                        .map(SharedImageCatalog);
                    let env = DisplayResolveEnv {
                        evaluator,
                        buffer_id: spec.buffer_id,
                        resolver: &resolver,
                        catalog,
                        platform_colors: resolver.platform_colors_arc(),
                        image_scale_env: frame_snapshot.image_scale_environment,
                        frame_fg: cached.registry.default_resolved.fg,
                        frame_bg: cached.registry.default_resolved.bg,
                        base_pctx: pctx,
                        default_ascent: ascent,
                        default_line_h: band_rect.height,
                        default_char_w: char_w,
                        default_font_size: cached.registry.palette.font_size,
                    };
                    let segs = flatten_lisp_string_to_segments(
                        rendered_val,
                        &env,
                        &mut cached.registry,
                        Some(font_metrics),
                        &base_resolved,
                        &mut newly_registered,
                        true,
                        0,
                    );
                    if newly_registered {
                        cached.registry.flush_new_primary_fonts(Some(font_metrics));
                    }
                    segs
                };

                let seg_hash = hash_chrome_segments(&segments, &base_style);
                let cache_key = ChromeCacheKey {
                    window_id: spec.display_window_id,
                    role: role_code,
                    content_hash: seg_hash,
                    is_selected: spec.is_selected,
                    width_bits: band_rect.width.to_bits(),
                    y_bits: band_rect.y.to_bits(),
                    palette_hash,
                };
                let chrome_node = if let Some(hit) = self.chrome_row_cache.get(&cache_key) {
                    stats.reused_chrome_rows += 1;
                    stats.chrome_memo_hits += 1;
                    Arc::clone(hit)
                } else {
                    stats.relaid_chrome_rows += 1;
                    let cached = self.palette_cache.get_mut(&frame_id)?;
                    let (built, has_non_ascii) = build_rich_chrome_row_node(
                        spec.display_window_id,
                        role,
                        band_rect,
                        &segments,
                        &base_style,
                        &mut cached.registry,
                        font_metrics,
                        border_color,
                        is_mode_line,
                        seg_hash,
                        &mut active_animated_images,
                    );
                    collect_missing_row_chars(
                        &built.primitives.text_glyphs,
                        has_non_ascii,
                        &cached.registry,
                        &mut new_ascii_by_face,
                        &mut new_non_ascii,
                        &mut seen_new_non_ascii,
                    );
                    let arc_node = Arc::new(built);
                    self.chrome_row_cache
                        .insert(cache_key, Arc::clone(&arc_node));
                    arc_node
                };
                chrome_rows.push(chrome_node);
                total_rows_scene += 1;
            }

            let regions = PresentedWindowRegions {
                outer: spec.outer_bounds,
                text_body: spec.text_body,
                left_margin_columns: spec.left_margin_cols as i64,
                right_margin_columns: spec.right_margin_cols as i64,
                left_margin: spec.left_margin_rect,
                right_margin: spec.right_margin_rect,
                left_fringe: spec.left_fringe_rect,
                right_fringe: spec.right_fringe_rect,
                left_scroll_bar: None,
                right_scroll_bar: None,
                horizontal_scroll_bar: None,
                tab_line: spec.tab_line_rect,
                header_line: spec.header_line_rect,
                mode_line: spec.mode_line_rect,
                right_divider: None,
                bottom_divider: None,
            };

            let cell_origin = PresentedCellOrigin {
                column: (spec.outer_bounds.x / char_w).round() as i64,
                line: (spec.outer_bounds.y / line_h).round() as i64,
            };

            window_infos.push(WindowInfo {
                window_id: spec.display_window_id,
                buffer_id: spec.buffer_id.0,
                window_start: (spec.start_char + 1) as i64,
                window_end: (last_visible_char.min(spec.total_chars) + 1) as i64,
                buffer_size: spec.total_chars as i64,
                buffer_modiff: BufferModiff::new(spec.buf_modiff),
                bounds: spec.outer_bounds,
                geometry: PresentedWindowGeometry::Complete {
                    cell_origin,
                    regions,
                },
                line_number_field: (spec.line_number_width_px > 0.0)
                    .then(|| LineNumberFieldWidth::measured(spec.line_number_width_px))
                    .flatten(),
                mode_line_height: spec.mode_line_rect.map_or(0.0, |r| r.height),
                header_line_height: spec.header_line_rect.map_or(0.0, |r| r.height),
                tab_line_height: spec.tab_line_rect.map_or(0.0, |r| r.height),
                selected: spec.is_selected,
                is_minibuffer: spec.is_minibuffer,
                char_height: line_h,
                buffer_name: spec.buf_name.clone(),
                buffer_file_name: spec.buf_file_name.clone(),
                modified: spec.buf_modified,
            });

            let line_number_cols = if spec.line_number_width_px > 0.0 {
                (spec.line_number_width_px / char_w).round().max(0.0) as i64
            } else {
                0
            };
            let end_char_clamped = last_visible_char.min(spec.zv_char);
            let end_byte_clamped = last_visible_byte.min(spec.zv_byte);
            let end_lisp = LispCharPos1::from_one_based_usize(end_char_clamped + 1);
            let z_lisp = LispCharPos1::from_one_based_usize(spec.zv_char + 1);
            let last_matrix_row = snap_builder.rows.len().saturating_sub(1);
            let row_capacity = snap_builder.rows.len() as i64;
            let layout_freshness = (!spec.is_echo_display)
                .then(|| {
                    evaluator.window_display_snapshot_freshness(
                        frame_id,
                        spec.window_id,
                        spec.buffer_id,
                    )
                })
                .flatten();

            let mut snapshot_pub = WindowPresentationSnapshot::live(WindowDisplaySnapshot {
                window_id: spec.window_id,
                cell_origin: neovm_core::window::geometry::CellOrigin::new(
                    cell_origin.column,
                    cell_origin.line,
                ),
                regions,
                regions_materialized: true,
                body_rows: snap_builder.body_rows,
                text_area_left_offset: (spec.text_body.x - spec.outer_bounds.x).round() as i64,
                mode_line_height: spec.mode_line_rect.map_or(0, |r| r.height.round() as i64),
                header_line_height: spec.header_line_rect.map_or(0, |r| r.height.round() as i64),
                tab_line_height: spec.tab_line_rect.map_or(0, |r| r.height.round() as i64),
                logical_cursor: snap_logical_cursor,
                logical_cursor_dimensions: snap_logical_dims,
                phys_cursor: snap_phys_cursor,
                points: snap_builder.points,
                rows: snap_builder.rows,
                trailing_newline_ascent: snap_builder.trailing_newline_ascent,
                line_number_cols,
                line_number_row_capacity: row_capacity,
                buffer_modiff: Some(spec.buf_modiff as i64),
                layout_freshness,
                window_end_record: Some(WindowEndRecord::from_positions(
                    z_lisp,
                    EmacsBytePos::new(spec.zv_byte),
                    end_lisp,
                    EmacsBytePos::new(end_byte_clamped),
                    MatrixRow0::new(last_matrix_row),
                )),
                ..WindowDisplaySnapshot::default()
            });
            if spec.is_echo_display {
                snapshot_pub.retain_as_geometry_only();
            }
            window_snapshots.push(snapshot_pub);
            accepted_window_ids.push(spec.window_id);

            scene_windows.push(WindowSceneNode {
                window_id: spec.display_window_id,
                outer_bounds: spec.outer_bounds,
                body_clip: spec.text_body,
                scroll_offset_px: Point::ZERO,
                is_selected: spec.is_selected,
                body_rows,
                chrome_rows,
                native_views: Vec::new(),
                layer_effect: None,
            });

            // 按 WindowIncStats 增量与可见块复用情况如实统计窗口分类（杜绝绿命中误计为 full）
            let prev_start_b = self.last_window_start.insert(spec.window_id, spec.start_byte);
            self.last_window_block_ids
                .insert(spec.window_id, cur_win_block_ids);
            let cur_w_stats = wm.window(spec.window_id).map(|w| w.stats).unwrap_or_default();
            match prev_win_stats[idx] {
                None => stats.full_windows += 1,
                Some(prev) if cur_w_stats.resets > prev.resets => stats.full_windows += 1,
                Some(_) if win_relaid_rows == 0 => {
                    if prev_start_b != Some(spec.start_byte) {
                        stats.scroll_windows += 1;
                    } else {
                        stats.cursor_only_windows += 1;
                    }
                }
                Some(prev) if cur_w_stats.incremental_splices > prev.incremental_splices => {
                    stats.edit_windows += 1;
                }
                Some(_) if prev_start_b != Some(spec.start_byte) => {
                    stats.scroll_windows += 1;
                }
                Some(_) => {
                    stats.edit_windows += 1;
                }
            }

            stats.prepared_windows += 1;
        }
        let walk_us = t_walk0.elapsed().as_micros() as u64;
        stats.reused_rows = reused_rows_scene as usize;
        stats.relaid_body_rows = relaid_body_rows_scene as usize;

        // 7. 增量补齐本帧新出现的 ASCII / CJK / Emoji 精确字体表项（稳态帧 0 开销），并导出用户 Fringe 位图
        let mut fringe_bitmaps = FringeBitmapTable::default();
        for (index, bitmap) in evaluator.fringe_bitmap_registry().iter_indexed() {
            if index > u32::from(u16::MAX) {
                continue;
            }
            fringe_bitmaps.insert(
                index as u16,
                FringeBitmapData {
                    bits: bitmap.bits.clone(),
                    width: bitmap.width,
                    height: bitmap.height,
                    period: bitmap.period,
                    align: bitmap.align.as_u8(),
                },
            );
        }
        let (resources, faces_clone, fonts_clone, char_fonts_clone) = {
            let cached = self.palette_cache.get_mut(&frame_id)?;
            if !new_ascii_by_face.is_empty() || !new_non_ascii.is_empty() {
                realize_scene_char_fonts(
                    &cached.registry.faces,
                    &new_ascii_by_face,
                    &new_non_ascii,
                    &mut cached.registry.fonts,
                    &mut cached.registry.char_fonts,
                    font_metrics,
                );
                for &(fid, mask) in &new_ascii_by_face {
                    let entry = cached
                        .registry
                        .known_ascii_masks
                        .entry(fid)
                        .or_insert([0u64; 2]);
                    entry[0] |= mask[0];
                    entry[1] |= mask[1];
                }
                for pair in &new_non_ascii {
                    cached.registry.known_non_ascii.insert(*pair);
                }
            }
            let faces_c = cached.registry.faces.clone();
            let fonts_c = cached.registry.fonts.clone();
            let char_fonts_c = cached.registry.char_fonts.clone();
            let res = Arc::new(FrameSceneResources {
                faces: faces_c.clone(),
                fonts: fonts_c.clone(),
                char_fonts: char_fonts_c.clone(),
                shaped_clusters: ShapedClusterTable::default(),
                fringe_bitmaps: fringe_bitmaps.clone(),
            });
            (res, faces_c, fonts_c, char_fonts_c)
        };

        // 8. 构造最终不可变 `FrameScene` 与极简元数据 `FrameDisplayState`
        let display_frame_id = DisplayFrameId::new(frame_id.0);
        let (px, py) = if frame_snapshot.parent_frame.is_some() {
            (frame_snapshot.left_pos, frame_snapshot.top_pos)
        } else {
            (0.0, 0.0)
        };
        let frame_placement = PresentedFramePlacement::new(
            display_frame_id,
            presentation_id,
            frame_snapshot.parent_frame,
            ParentFrameRect::new(
                px,
                py,
                frame_snapshot.width_px,
                frame_snapshot.height_px,
            )
            .expect("xdisp frame placement rect is valid"),
            frame_snapshot.z_order,
        );

        let frame_scene = FrameScene {
            presentation_id,
            frame_id: display_frame_id,
            size_px: Size::new(frame_snapshot.width_px, frame_snapshot.height_px),
            char_width: char_w,
            char_height: line_h,
            font_pixel_size: frame_snapshot.font_pixel_size,
            background: default_bg,
            background_alpha: 1.0,
            font_catalog_generation: font_catalog_gen,
            desktop_font_render_options: service_desktop_font_render_options(font_metrics),
            resources,
            background_quads,
            frame_chrome: Vec::new(),
            windows: scene_windows,
            frame_borders,
            scroll_bars: Vec::new(),
            cursors: scene_cursors,
            active_dynamic_surfaces: ActiveDynamicSurfaces {
                animated_images: active_animated_images,
                ..ActiveDynamicSurfaces::default()
            },
            build_stats: SceneBuildStats {
                total_rows: total_rows_scene,
                reused_rows: reused_rows_scene,
                rebuilt_rows: total_rows_scene.saturating_sub(reused_rows_scene),
            },
            input_checkpoint: Vec::new(),
        };

        let frame_cols = (frame_snapshot.width_px / char_w).floor().max(1.0) as usize;
        let frame_rows = (frame_snapshot.height_px / line_h).floor().max(1.0) as usize;
        let mut meta_state = FrameDisplayState::new(frame_cols, frame_rows, char_w, line_h);
        meta_state.presentation_id = presentation_id;
        meta_state.frame_placement = frame_placement;
        meta_state.frame_pixel_width = frame_snapshot.width_px;
        meta_state.frame_pixel_height = frame_snapshot.height_px;
        meta_state.font_pixel_size = frame_snapshot.font_pixel_size;
        meta_state.background = default_bg;
        meta_state.background_alpha = 1.0;
        meta_state.font_catalog_generation = font_catalog_gen;
        meta_state.desktop_font_render_options = service_desktop_font_render_options(font_metrics);
        meta_state.faces = faces_clone;
        meta_state.fonts = fonts_clone;
        meta_state.char_fonts = char_fonts_clone;
        meta_state.fringe_bitmaps = fringe_bitmaps;
        meta_state.window_infos = window_infos;
        meta_state.cursors = state_cursors;
        meta_state.phys_cursor = phys_cursor;

        // 通过标准空间索引编译器组装完整 PresentedHitIndex（含全部窗口区域、零宽竖向分隔条
        // 拖拽手柄与共享 WindowDisplaySnapshot 的延迟文本命中表，稳态非点击帧零额外开销）。
        let spatial = match crate::presentation::spatial::PresentationSpatialPlan::compile(
            &meta_state,
            &window_snapshots,
            frame_snapshot.zero_width_vertical_border_edge,
        ) {
            Ok(plan) => plan,
            Err(err) => {
                tracing::warn!(?err, "xdisp spatial plan compile failed");
                evaluator.retire_interaction_presentation(presentation_raw);
                return None;
            }
        };
        spatial.install_for_seal(&mut meta_state);

        // 9. 回写 window-end、登记本帧 presentation 与 GNU redisplay accuracy（消除 sit-for 冗余空闲重绘）
        let accepted_accuracy: Vec<_> = win_specs
            .iter()
            .filter_map(|spec| {
                Some((
                    spec.window_id,
                    evaluator.gnu_window_accuracy(frame_id, spec.window_id, spec.buffer_id)?,
                ))
            })
            .collect();

        if let Some(frame) = evaluator.frame_manager_mut().get_mut(frame_id) {
            for (wid, total_c, total_b, end_c, end_b, row_cnt) in window_end_updates {
                if let Some(win) = frame.find_window_mut(wid) {
                    win.set_window_end_from_positions(
                        LispCharPos1::from_one_based_usize(total_c + 1),
                        EmacsBytePos::new(total_b),
                        LispCharPos1::from_one_based_usize(end_c + 1),
                        EmacsBytePos::new(end_b),
                        row_cnt,
                    );
                }
            }
            if let Err(err) = frame.prepare_display_presentation(
                neovm_core::window::geometry::PresentationId::new(presentation_raw),
                window_snapshots,
            ) {
                tracing::warn!(?err, "xdisp prepare_display_presentation failed");
                evaluator.retire_interaction_presentation(presentation_raw);
                return None;
            }
            evaluator.note_gnu_frame_display_accepted(frame_id, accepted_window_ids);
        }
        for (wid, accuracy) in accepted_accuracy {
            let stamped = evaluator
                .frame_manager_mut()
                .get_mut(frame_id)
                .and_then(|frame| frame.find_window_mut(wid))
                .is_some_and(|win| {
                    win.set_gnu_redisplay_accuracy(
                        neovm_core::window::geometry::PresentationId::new(presentation_raw),
                        accuracy,
                    )
                });
            if stamped
                && let Some(buf) = evaluator.buffer_manager().get(accuracy.buffer_id)
            {
                buf.acknowledge_mode_line_clip();
            }
        }

        // 10. 封装直通 Scene IR 帧并输出可选基准遥测日志
        let sealed = match SealedFramePresentation::seal_with_scene(meta_state, Arc::new(frame_scene))
        {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(?err, "xdisp direct scene seal failed");
                evaluator.retire_interaction_presentation(presentation_raw);
                return None;
            }
        };
        self.frame_seq = self.frame_seq.wrapping_add(1);
        self.last_layout_stats = stats.clone();

        let total_layout_us = t_start.elapsed().as_micros() as u64;
        if neomacs_display_protocol::slow_frame_trace::is_enabled() {
            let relaid_rows = stats.relaid_rows() as u32;
            let reused_rows = (stats.reused_rows + stats.reused_chrome_rows) as u32;
            neomacs_display_protocol::slow_frame_trace::record_layout(
                presentation_id,
                neomacs_display_protocol::slow_frame_trace::LayoutFrameTiming {
                    layout_us: total_layout_us,
                    snap_us,
                    comp_us: eval_us,
                    walk_us,
                    relaid_rows,
                    reused_rows,
                    started_at: Some(t_start),
                    finished_at: Some(Instant::now()),
                    ..neomacs_display_protocol::slow_frame_trace::LayoutFrameTiming::default()
                },
            );
        }

        append_scene_layout_stats(
            &stats,
            snap_us,
            eval_us,
            walk_us,
            total_layout_us,
        );

        let _ = default_fg;
        Some(PreparedSceneFrame {
            sealed,
            selected_window_chrome_generated,
            stats,
        })
    }
}

pub(super) struct FrameMetaSnapshot {
    pub(super) width_px: f32,
    pub(super) height_px: f32,
    pub(super) char_width: f32,
    pub(super) char_height: f32,
    pub(super) font_pixel_size: f32,
    pub(super) selected_window: WindowId,
    pub(super) window_system: Option<String>,
    pub(super) parent_frame: Option<DisplayFrameId>,
    pub(super) left_pos: f32,
    pub(super) top_pos: f32,
    pub(super) z_order: i32,
    pub(super) default_bg_pixel: u32,
    pub(super) default_fg_pixel: u32,
    pub(super) vertical_border_fg: u32,
    pub(super) zero_width_vertical_border_edge: PresentedResizeEdge,
    pub(super) near_same_threshold: i64,
    pub(super) image_scale_environment: ImageScaleEnvironment,
}

struct WindowSpec {
    window_id: WindowId,
    display_window_id: DisplayWindowId,
    buffer_id: BufferId,
    is_minibuffer: bool,
    is_selected: bool,
    is_echo_display: bool,
    outer_bounds: Rect,
    tab_line_rect: Option<Rect>,
    header_line_rect: Option<Rect>,
    left_fringe_rect: Option<Rect>,
    left_margin_rect: Option<Rect>,
    text_body: Rect,
    right_margin_rect: Option<Rect>,
    right_fringe_rect: Option<Rect>,
    mode_line_rect: Option<Rect>,
    left_fringe_w: f32,
    right_fringe_w: f32,
    left_margin_w: f32,
    right_margin_w: f32,
    left_margin_cols: usize,
    right_margin_cols: usize,
    fringes_outside_margins: bool,
    line_number_width_px: f32,
    begv_byte: usize,
    zv_char: usize,
    zv_byte: usize,
    start_char: usize,
    start_byte: usize,
    demand_end_byte: usize,
    start_adjusted: bool,
    point_char: usize,
    point_byte: usize,
    total_chars: usize,
    total_bytes: usize,
    buf_modiff: u64,
    buf_name: String,
    buf_file_name: String,
    buf_modified: bool,
    visible_rows_est: usize,
    snap: BufferSnapshot,
    ctx: BodyLayoutContext,
}

/// 将 Emacs sRGB 像素值 (`0x00RRGGBB`) 经官方 `SRGB_U8_TO_LINEAR` 查表转换为线性协议 [`Color`]。
#[inline]
fn pixel_to_color(pixel: u32) -> Color {
    Color::from_pixel(pixel)
}

/// 一次性解析当前帧的全部命名 Face 与基础字体度量，构造零 GC 根、跨线程共享的 [`CachedFramePalette`]。
/// 传入 `prev_palette` 时，对字体族/字重/斜体/字号未变的命名 Face 复用原 `FaceId`，
/// 确保定义无关新 Face 时已渲染行的 `content_hash` 保持稳定，不污染 GPU `node_cache`。
pub(super) fn build_frame_palette(
    evaluator: &Context,
    mut font_metrics: Option<&mut FontMetricsService>,
    font_sizing: FontSizing,
    frame: &FrameMetaSnapshot,
    key: PaletteCacheKey,
    prev_palette: Option<&CachedFramePalette>,
) -> CachedFramePalette {
    let face_table = evaluator.face_table();
    let resolver = FaceResolver::new_with_font_sizing_and_threshold(
        face_table,
        frame.default_fg_pixel,
        frame.default_bg_pixel,
        frame.font_pixel_size,
        frame.window_system.clone(),
        font_sizing,
        frame.near_same_threshold,
    );
    let default_resolved = resolver.default_face().clone();
    let primary_family = if default_resolved.font_family.is_empty() {
        "monospace"
    } else {
        default_resolved.font_family.as_ref()
    };
    let (font_size, default_metrics, mut ascii_advances, char_width, wide_char_advance, line_height, ascent, descent) =
        if let Some(fm) = font_metrics.as_deref_mut() {
            let font_size = default_resolved.font_size.max(frame.font_pixel_size).max(6.0);
            let default_metrics = fm.font_metrics(
                primary_family,
                default_resolved.font_weight,
                default_resolved.font_slant.is_italic(),
                font_size,
            );
            let mut ascii_advances = fm.fill_ascii_widths(
                primary_family,
                default_resolved.font_weight,
                default_resolved.font_slant.is_italic(),
                font_size,
            );
            let char_width = default_metrics.char_width.max(frame.char_width).max(1.0);
            for w in &mut ascii_advances {
                if !w.is_finite() || *w <= 0.0 {
                    *w = char_width;
                }
            }
            let wide_raw = fm.char_width(
                '中',
                primary_family,
                default_resolved.font_weight,
                default_resolved.font_slant.is_italic(),
                font_size,
            );
            let wide_char_advance = if wide_raw.is_finite() && wide_raw > char_width * 0.8 {
                wide_raw
            } else {
                char_width * 2.0
            };
            let line_height = frame.char_height.max(default_metrics.line_height).max(1.0);
            let ascent = if default_metrics.ascent > 1.0 && default_metrics.ascent < line_height {
                default_metrics.ascent
            } else {
                (line_height * 0.78).max(1.0)
            };
            let descent = (line_height - ascent).max(1.0);
            (
                font_size,
                default_metrics,
                ascii_advances,
                char_width,
                wide_char_advance,
                line_height,
                ascent,
                descent,
            )
        } else {
            let char_width = frame.char_width.max(1.0);
            let line_height = frame.char_height.max(1.0);
            let font_size = frame.font_pixel_size.max(1.0);
            let ascent = if line_height <= 1.0 {
                line_height
            } else {
                (line_height * 0.78).clamp(1.0, line_height)
            };
            let descent = (line_height - ascent).max(0.0);
            let default_metrics = crate::font::metrics::FontMetrics {
                char_width,
                line_height,
                ascent,
                descent,
                space_width: char_width,
            };
            (
                font_size,
                default_metrics,
                [char_width; 128],
                char_width,
                char_width * 2.0,
                line_height,
                ascent,
                descent,
            )
        };
    let _ = &mut ascii_advances;

    let default_style = BodyStyleEntry {
        face_id: FaceId::from(BasicFaceId::Default),
        fg: pixel_to_color(default_resolved.fg),
        bg: pixel_to_color(default_resolved.bg),
        has_fg: true,
        has_bg: true,
        has_font: false,
        bold: default_resolved.font_weight >= 700,
        italic: default_resolved.font_slant.is_italic(),
        underline: default_resolved.underline_style != 0,
        underline_style: default_resolved.underline_style,
        underline_color: (default_resolved.underline_style != 0
            && default_resolved.underline_color != 0)
            .then(|| pixel_to_color(default_resolved.underline_color)),
        strike_through: default_resolved.strike_through,
        overline: default_resolved.overline,
        extend: default_resolved.extend,
        box_color: None,
        box_width: 0.0,
        font_size: 0.0,
        line_height: 0.0,
        ascent: 0.0,
        char_width: 0.0,
        raise_px: 0.0,
        space_width_factor: 1.0,
    };

    let mut semantic_hasher = FxHasher::default();
    key.font_catalog_gen.hash(&mut semantic_hasher);
    font_size.to_bits().hash(&mut semantic_hasher);
    char_width.to_bits().hash(&mut semantic_hasher);
    line_height.to_bits().hash(&mut semantic_hasher);
    ascent.to_bits().hash(&mut semantic_hasher);
    descent.to_bits().hash(&mut semantic_hasher);
    default_resolved.fg.hash(&mut semantic_hasher);
    default_resolved.bg.hash(&mut semantic_hasher);
    default_resolved.font_family.as_ref().hash(&mut semantic_hasher);
    default_resolved.font_weight.hash(&mut semantic_hasher);
    (default_resolved.font_slant as u8).hash(&mut semantic_hasher);
    default_resolved.underline_style.hash(&mut semantic_hasher);
    default_resolved.underline_color.hash(&mut semantic_hasher);
    default_resolved.strike_through.hash(&mut semantic_hasher);
    default_resolved.overline.hash(&mut semantic_hasher);
    default_resolved.extend.hash(&mut semantic_hasher);

    let can_reuse_fids = prev_palette.is_some_and(|prev| {
        prev.key.font_catalog_gen == key.font_catalog_gen
            && prev.registry.next_dynamic_face_id <= 0x00FF_0000
    });
    let initial_next_dynamic_face_id = if can_reuse_fids {
        prev_palette
            .map_or(BasicFaceId::SENTINEL, |p| p.registry.next_dynamic_face_id)
            .max(BasicFaceId::SENTINEL)
    } else {
        BasicFaceId::SENTINEL
    };

    let mut faces = FrameFaceMap::default();
    let default_proto_face = resolved_display_row_face(
        FaceId::from(BasicFaceId::Default),
        &default_resolved,
        Some(default_metrics),
    )
    .render_face();
    faces.insert(FaceId::from(BasicFaceId::Default), default_proto_face);

    let mut registry = FrameFaceRegistry {
        palette: Arc::new(BodyStylePalette {
            semantic_hash: 0,
            default_style,
            font_size,
            char_width,
            ascent,
            descent,
            line_height,
            ascii_advances,
            wide_char_advance,
            by_face_bits: FxHashMap::default(),
            char_advances: FxHashMap::default(),
        }),
        faces,
        fonts: ResolvedFontTable::default(),
        char_fonts: CharFontTable::default(),
        default_resolved: default_resolved.clone(),
        default_metrics,
        default_image_font: None,
        next_dynamic_face_id: initial_next_dynamic_face_id,
        extra_face_cache: FxHashMap::default(),
        dynamic_style_dedup: FxHashMap::default(),
        face_font_specs: FxHashMap::default(),
        face_ascii_advances: FxHashMap::default(),
        measured_char_advances: FxHashMap::default(),
        measured_char_verticals: FxHashMap::default(),
        known_ascii_masks: FxHashMap::default(),
        known_non_ascii: FxHashSet::default(),
    };

    let mut by_face_bits: FxHashMap<u64, BodyStyleEntry> = FxHashMap::default();

    let mut register_basic = |basic: BasicFaceId,
                              name: &'static str,
                              reg: &mut FrameFaceRegistry,
                              fm: Option<&mut FontMetricsService>|
     -> (BodyStyleEntry, ResolvedFace) {
        let sym = Value::symbol(name);
        let fid = FaceId::from(basic);
        let resolved = resolver
            .resolve_face_from_value(&sym)
            .unwrap_or_else(|| default_resolved.clone());
        let entry = reg.build_style_entry(fid, &resolved, true, true, fm);
        by_face_bits.insert(sym.bits() as u64, entry);
        (sym.bits() as u64).hash(&mut semantic_hasher);
        hash_body_style_entry(&entry).hash(&mut semantic_hasher);
        resolved.font_family.as_ref().hash(&mut semantic_hasher);
        (entry, resolved)
    };

    let (mode_line_active_style, mode_line_active_resolved) = register_basic(
        BasicFaceId::ModeLineActive,
        "mode-line-active",
        &mut registry,
        font_metrics.as_deref_mut(),
    );
    let (mode_line_inactive_style, mode_line_inactive_resolved) = register_basic(
        BasicFaceId::ModeLineInactive,
        "mode-line-inactive",
        &mut registry,
        font_metrics.as_deref_mut(),
    );
    let (fringe_style, _) = register_basic(
        BasicFaceId::Fringe,
        "fringe",
        &mut registry,
        font_metrics.as_deref_mut(),
    );
    let (header_line_active_style, header_line_active_resolved) = register_basic(
        BasicFaceId::HeaderLineActive,
        "header-line-active",
        &mut registry,
        font_metrics.as_deref_mut(),
    );
    let (header_line_inactive_style, header_line_inactive_resolved) = register_basic(
        BasicFaceId::HeaderLineInactive,
        "header-line-inactive",
        &mut registry,
        font_metrics.as_deref_mut(),
    );
    let (cursor_style, _) = register_basic(
        BasicFaceId::Cursor,
        "cursor",
        &mut registry,
        font_metrics.as_deref_mut(),
    );
    let _ = register_basic(
        BasicFaceId::VerticalBorder,
        "vertical-border",
        &mut registry,
        font_metrics.as_deref_mut(),
    );
    let _ = register_basic(
        BasicFaceId::WindowDivider,
        "window-divider",
        &mut registry,
        font_metrics.as_deref_mut(),
    );

    // 2. 遍历 FaceTable 中所有命名 Face，稳定排序后分配动态 FaceId（异字体/缩放 Face 自动实测真实度量）
    let mut named_entries: Vec<(u64, Value, bool, bool)> = face_table
        .faces
        .map
        .iter()
        .map(|(&sym_val, neo_face)| {
            (
                sym_val.bits() as u64,
                sym_val,
                neo_face.foreground.is_some(),
                neo_face.background.is_some(),
            )
        })
        .collect();
    named_entries.sort_unstable_by_key(|(bits, _, _, _)| *bits);

    for (bits, sym_val, explicit_fg, explicit_bg) in named_entries {
        if by_face_bits.contains_key(&bits) {
            continue;
        }
        let Some(resolved) = resolver.resolve_face_from_value(&sym_val) else {
            continue;
        };
        let resolved_family = if resolved.font_family.is_empty() {
            primary_family
        } else {
            resolved.font_family.as_ref()
        };
        let resolved_fsize = if resolved.font_size.is_finite() && resolved.font_size > 0.0 {
            if font_metrics.is_some() {
                resolved.font_size.max(6.0)
            } else {
                resolved.font_size.max(1.0)
            }
        } else {
            font_size
        };
        // 字体族/字重/斜体/字号未变的已有命名 Face 沿用旧 `FaceId`，
        // 字体发生实质变化的 Face 分配新 `FaceId`（自动令引用它的行哈希失配，防 GPU 字形缓存陈旧）。
        let reused_fid = if can_reuse_fids {
            prev_palette.and_then(|prev| {
                let prev_entry = prev.registry.palette.by_face_bits.get(&bits)?;
                if prev_entry.face_id.get() < BasicFaceId::SENTINEL {
                    return None;
                }
                let prev_spec = prev.registry.face_font_specs.get(&prev_entry.face_id)?;
                let same_font = prev_spec.family.as_ref() == resolved_family
                    && prev_spec.weight == resolved.font_weight
                    && prev_spec.italic == resolved.font_slant.is_italic()
                    && (prev_spec.font_size - resolved_fsize).abs() <= 0.25;
                same_font.then_some(prev_entry.face_id)
            })
        } else {
            None
        };
        let fid = match reused_fid {
            Some(old_fid) => old_fid,
            None => {
                let f = FaceId::new(registry.next_dynamic_face_id);
                registry.next_dynamic_face_id = registry.next_dynamic_face_id.saturating_add(1);
                f
            }
        };
        let entry = registry.build_style_entry(
            fid,
            &resolved,
            explicit_fg,
            explicit_bg,
            font_metrics.as_deref_mut(),
        );
        by_face_bits.insert(bits, entry);
        bits.hash(&mut semantic_hasher);
        hash_body_style_entry(&entry).hash(&mut semantic_hasher);
        resolved_family.hash(&mut semantic_hasher);
    }

    // 读取 tab-line / line-number / line-number-current-line 样式（若主题未定义则优雅回退）
    let tab_line_sym = Value::symbol("tab-line");
    let tab_line_resolved = resolver
        .resolve_face_from_value(&tab_line_sym)
        .unwrap_or_else(|| mode_line_inactive_resolved.clone());
    let tab_line_style = by_face_bits
        .get(&(tab_line_sym.bits() as u64))
        .copied()
        .unwrap_or(mode_line_inactive_style);

    let line_number_sym = Value::symbol("line-number");
    let line_number_style = by_face_bits
        .get(&(line_number_sym.bits() as u64))
        .copied()
        .unwrap_or(default_style);
    let line_number_cur_sym = Value::symbol("line-number-current-line");
    let line_number_current_style = by_face_bits
        .get(&(line_number_cur_sym.bits() as u64))
        .copied()
        .unwrap_or(line_number_style);

    // 3. 一次性解析所有已登记 Face 的主字体到 ResolvedFontTable
    if let Some(fm) = font_metrics.as_deref_mut() {
        realize_face_map_primary_fonts(&mut registry.faces, &mut registry.fonts, fm);
    }

    let default_bg = pixel_to_color(default_resolved.bg);
    let default_fg = pixel_to_color(default_resolved.fg);
    let cursor_bg = if cursor_style.bg != default_bg {
        cursor_style.bg
    } else {
        default_fg
    };
    let cursor_fg = default_bg;
    let border_color = pixel_to_color(frame.vertical_border_fg);

    registry.palette = Arc::new(BodyStylePalette {
        semantic_hash: semantic_hasher.finish(),
        default_style,
        font_size,
        char_width,
        ascent,
        descent,
        line_height,
        ascii_advances,
        wide_char_advance,
        by_face_bits,
        char_advances: FxHashMap::default(),
    });

    CachedFramePalette {
        key,
        registry,
        default_bg,
        default_fg,
        fringe_bg: fringe_style.bg,
        cursor_bg,
        cursor_fg,
        mode_line_active_style,
        mode_line_inactive_style,
        mode_line_active_resolved,
        mode_line_inactive_resolved,
        header_line_active_style,
        header_line_inactive_style,
        header_line_active_resolved,
        header_line_inactive_resolved,
        tab_line_style,
        tab_line_resolved,
        line_number_style,
        line_number_current_style,
        border_color,
    }
}

/// 从 `start_byte` 起按逻辑行数快速估算紧致视口字节需求（严格对齐到 `\n + 1` 或 `zv_byte`，绝不截断单行/多字节字符）。
fn compute_viewport_demand(
    snap: &BufferSnapshot,
    start_byte: usize,
    zv_byte: usize,
    target_lines: usize,
) -> TreeDemand {
    let limit = zv_byte.min(snap.total_bytes());
    let start = start_byte.min(limit);
    if start >= limit {
        return TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(limit),
            EmacsBytePos::new(limit),
        ));
    }
    let max_scan_bytes = (target_lines.saturating_mul(512)).clamp(8192, 65536);
    let scan_limit = (start + max_scan_bytes).min(limit);
    let mut cur = start;
    let mut lines_seen = 0usize;
    while lines_seen < target_lines && cur < scan_limit {
        match snap.text.next_newline(cur, scan_limit) {
            Some(nl) => {
                cur = nl + 1;
                lines_seen += 1;
            }
            None => {
                // 对齐到该行真正的 `\n + 1`（或 `limit`），避免长行被腰斩。
                cur = snap.text.next_newline(scan_limit, limit).map_or(limit, |nl| nl + 1);
                break;
            }
        }
    }
    let min_end = (start + 2048).min(limit);
    let end = if cur >= min_end {
        cur.min(limit)
    } else {
        snap.text
            .next_newline(min_end, limit)
            .map_or(limit, |nl| nl + 1)
    };
    TreeDemand::ByteRange(EmacsByteRange::new(
        EmacsBytePos::new(start),
        EmacsBytePos::new(end),
    ))
}

/// 扩张视口终点字节并严格对齐至 `\n + 1` 或 `zv_byte`。
pub(super) fn expand_viewport_end_aligned(
    snap: &BufferSnapshot,
    from_byte: usize,
    step_bytes: usize,
    zv_byte: usize,
) -> usize {
    let limit = zv_byte.min(snap.total_bytes());
    let target = from_byte.saturating_add(step_bytes).min(limit);
    if target >= limit {
        return limit;
    }
    snap.text
        .next_newline(target, limit)
        .map_or(limit, |nl| nl + 1)
}

/// 测量当前已物化块覆盖的可见像素高度，以及首个未测冷块边界（供折叠块自适应扩张使用）。
fn measure_viewport_coverage(spec: &WindowSpec, out: &WindowEvalOutput) -> (f32, usize, bool) {
    let tree = &out.body.value.focus.view.tree;
    let Some((start_leaf_idx, prefix, _)) = seek_start_leaf(tree, spec.start_byte) else {
        return (0.0, spec.start_byte, false);
    };
    let mut block_abs_byte = prefix.buf_bytes;
    let mut filled_h = 0.0f32;
    for leaf_idx in start_leaf_idx..tree.len() {
        let Some(leaf) = tree.get(leaf_idx) else {
            break;
        };
        match leaf {
            BlockSlot::Measured(block) => {
                for line in &block.lines {
                    let line_abs_b0 = block_abs_byte + line.byte_start.saturating_sub(block.base_byte);
                    let line_abs_b1 = block_abs_byte + line.byte_end.saturating_sub(block.base_byte);
                    if line_abs_b1 <= spec.start_byte
                        && !(line_abs_b0 == spec.start_byte && line_abs_b1 == spec.start_byte)
                    {
                        continue;
                    }
                    if line_abs_b0 >= spec.zv_byte {
                        return (filled_h, spec.zv_byte, false);
                    }
                    filled_h += line.height_px.max(1.0);
                    if filled_h >= spec.text_body.height {
                        return (filled_h, line_abs_b1.min(spec.zv_byte), false);
                    }
                }
                block_abs_byte += block.buf_bytes;
                if block_abs_byte >= spec.zv_byte {
                    return (filled_h, spec.zv_byte, false);
                }
            }
            BlockSlot::Unmeasured { .. } => {
                return (filled_h, block_abs_byte.min(spec.zv_byte), true);
            }
        }
    }
    (filled_h, block_abs_byte.min(spec.zv_byte), false)
}

/// 从 `byte_pos` 向前倒退至多 `lines_back` 个**可见**逻辑行首（自动跳过折叠 `invisible` 块，避免 `window-start` 落入折叠内部）。
fn rewind_lines_from_byte_visible(
    evaluator: &Context,
    buffer_id: BufferId,
    snap: &BufferSnapshot,
    begv_byte: usize,
    byte_pos: usize,
    lines_back: usize,
) -> usize {
    let min_b = begv_byte.min(snap.total_bytes());
    let mut cur = snap
        .text
        .prev_newline(byte_pos.clamp(min_b, snap.total_bytes()), min_b)
        .map_or(min_b, |nl| (nl + 1).max(min_b));
    let Some(buf) = evaluator.edit.buffers.get(buffer_id) else {
        for _ in 0..lines_back {
            if cur <= min_b {
                break;
            }
            cur = snap
                .text
                .prev_newline(cur - 1, min_b)
                .map_or(min_b, |nl| (nl + 1).max(min_b));
        }
        return cur;
    };
    let sym_invisible = Value::symbol("invisible");
    let has_invis_prop = !buf.text_props_is_empty() && buf.text_props_has_property_anywhere(sym_invisible);
    let has_overlays = !buf.overlays().is_empty();
    if !has_invis_prop && !has_overlays {
        for _ in 0..lines_back {
            if cur <= min_b {
                break;
            }
            cur = snap
                .text
                .prev_newline(cur - 1, min_b)
                .map_or(min_b, |nl| (nl + 1).max(min_b));
        }
        return cur;
    }

    let invis_spec =
        visible_display_value(evaluator, buffer_id, intern("buffer-invisibility-spec"))
            .unwrap_or(Value::T);
    let is_byte_invisible = |bpos: usize| -> Option<usize> {
        // 若 `bpos` 落在不可见区间内，返回该不可见区间的起点字节（供 O(1) 跳过整个折叠块）。
        if has_invis_prop {
            let cpos = if snap.is_all_ascii() || !snap.is_multibyte() {
                bpos
            } else {
                snap.text.byte_to_char(bpos)
            };
            let (val_opt, run_start, _) =
                buf.get_property_run_at_char_pos(CharPos0::new(cpos), sym_invisible);
            if let Some(inv_val) = val_opt
                && !inv_val.is_nil()
                && !matches!(
                    neovm_core::emacs_core::invisibility::text_prop_means_invisible(
                        inv_val, invis_spec
                    ),
                    neovm_core::emacs_core::invisibility::Invisibility::Visible
                )
            {
                let rs_b = if snap.is_all_ascii() || !snap.is_multibyte() {
                    run_start.get()
                } else {
                    snap.text.char_to_byte(run_start.get())
                };
                return Some(rs_b.max(min_b));
            }
        }
        if has_overlays {
            let ovs = buf
                .overlays()
                .overlays_at_emacs_byte_pos(EmacsBytePos::new(bpos));
            let mut earliest: Option<usize> = None;
            for ov in ovs {
                if let Some(inv_val) = buf.overlays().overlay_get_named(ov, sym_invisible)
                    && !inv_val.is_nil()
                    && !matches!(
                        neovm_core::emacs_core::invisibility::text_prop_means_invisible(
                            inv_val, invis_spec
                        ),
                        neovm_core::emacs_core::invisibility::Invisibility::Visible
                    )
                    && let Some(s) = buf.overlays().overlay_start_emacs_byte_pos(ov)
                    && let Some(e) = buf.overlays().overlay_end_emacs_byte_pos(ov)
                    && s.get() < e.get()
                    && bpos >= s.get()
                    && bpos < e.get()
                {
                    let sb = s.get().max(min_b);
                    earliest = Some(earliest.map_or(sb, |prev| prev.min(sb)));
                }
            }
            if earliest.is_some() {
                return earliest;
            }
        }
        None
    };

    // 若初始 `cur` 就陷在折叠块内部，先跳出到折叠块所在可见行的行首
    let mut guard = 0usize;
    while cur > min_b && guard < 128 {
        guard += 1;
        if let Some(inv_start) = is_byte_invisible(cur) {
            cur = snap
                .text
                .prev_newline(inv_start, min_b)
                .map_or(min_b, |nl| (nl + 1).max(min_b));
        } else {
            break;
        }
    }

    let mut counted = 0usize;
    while counted < lines_back && cur > min_b && guard < 512 {
        guard += 1;
        let prev_line = snap
            .text
            .prev_newline(cur - 1, min_b)
            .map_or(min_b, |nl| (nl + 1).max(min_b));
        if let Some(inv_start) = is_byte_invisible(prev_line) {
            let escaped = snap
                .text
                .prev_newline(inv_start, min_b)
                .map_or(min_b, |nl| (nl + 1).max(min_b));
            if escaped >= cur {
                break;
            }
            cur = escaped;
            // 折叠块跨过的隐藏行不计入可见行数，仅在到达可见行头时计 1 行
            if is_byte_invisible(cur).is_none() {
                counted += 1;
            }
        } else {
            cur = prev_line;
            counted += 1;
        }
    }
    cur
}

/// 精确按 `start_byte` 定位首个包含该字节的叶子槽位：
/// 优先使用 `Bias::Right` 避免落在前驱 `Unmeasured` 块的右边界上导致早退，
/// 当 `start_byte == total_bytes` 时安全回退 `Bias::Left`。
#[inline]
pub(super) fn seek_start_leaf(
    tree: &neovm_core::sum_tree::SumTree<BlockSlot>,
    start_byte: usize,
) -> Option<(usize, super::body_view::LayoutSummary, &BlockSlot)> {
    tree.seek(BodyByteDim(start_byte), Bias::Right)
        .or_else(|| tree.seek(BodyByteDim(start_byte), Bias::Left))
}

/// 判定光标是否落在了当前已排可视行之后（需要下滚视口跟随）。
fn point_is_below_viewport(spec: &WindowSpec, out: &WindowEvalOutput, line_h: f32) -> bool {
    let tree = &out.body.value.focus.view.tree;
    let Some((start_leaf_idx, prefix, _)) = seek_start_leaf(tree, spec.start_byte) else {
        return false;
    };
    let mut block_abs_byte = prefix.buf_bytes;
    let mut block_abs_char = if spec.snap.is_all_ascii() || !spec.snap.is_multibyte() {
        block_abs_byte
    } else {
        spec.snap.text.byte_to_char(block_abs_byte)
    };
    let mut cur_y = spec.text_body.y;
    let body_bottom = spec.text_body.y + spec.text_body.height;
    let mut last_end_char = spec.start_char;
    let mut last_ended_nl = false;

    'outer: for leaf_idx in start_leaf_idx..tree.len() {
        let Some(leaf) = tree.get(leaf_idx) else {
            break 'outer;
        };
        let BlockSlot::Measured(block) = leaf else {
            return spec.point_char > last_end_char;
        };
        for line in &block.lines {
            let line_abs_b0 = block_abs_byte + line.byte_start.saturating_sub(block.base_byte);
            let line_abs_b1 = block_abs_byte + line.byte_end.saturating_sub(block.base_byte);
            if line_abs_b1 <= spec.start_byte
                && !(line_abs_b0 == spec.start_byte && line_abs_b1 == spec.start_byte)
            {
                continue;
            }
            if line_abs_b0 >= spec.zv_byte
                && !(line_abs_b0 == spec.zv_byte && line_abs_b1 == spec.zv_byte)
            {
                break 'outer;
            }
            let row_h = line.height_px.max(1.0);
            if cur_y >= body_bottom {
                break 'outer;
            }
            cur_y += row_h;
            last_end_char = block_abs_char + line.char_end.saturating_sub(block.base_char);
            last_ended_nl = line.ends_at_newline;
        }
        block_abs_byte += block.buf_bytes;
        block_abs_char += block.buf_chars;
    }

    if spec.point_char > last_end_char {
        return true;
    }
    if last_ended_nl && spec.point_char == last_end_char && cur_y + line_h > body_bottom {
        return true;
    }
    false
}

/// 收集尚未登记在 `registry` 中的新字符（ASCII 走 128-bit 掩码，非 ASCII 仅当 `has_non_ascii` 时扫描）。
fn collect_missing_row_chars(
    glyphs: &[SceneTextGlyph],
    has_non_ascii: bool,
    registry: &FrameFaceRegistry,
    out_ascii: &mut Vec<(FaceId, [u64; 2])>,
    out_non_ascii: &mut Vec<(FaceId, char)>,
    seen_non_ascii: &mut FxHashSet<(FaceId, char)>,
) {
    let mut last_face: Option<(FaceId, [u64; 2])> = None;
    for g in glyphs {
        let cp = g.ch as u32;
        if cp < 128 {
            let known_mask = match last_face {
                Some((fid, m)) if fid == g.face_id => m,
                _ => {
                    let m = registry
                        .known_ascii_masks
                        .get(&g.face_id)
                        .copied()
                        .unwrap_or([0u64; 2]);
                    last_face = Some((g.face_id, m));
                    m
                }
            };
            let word = (cp as usize) >> 6;
            let bit = 1u64 << (cp & 63);
            if (known_mask[word] & bit) == 0 {
                if let Some((_, m)) = out_ascii.iter_mut().find(|(fid, _)| *fid == g.face_id) {
                    m[word] |= bit;
                } else {
                    let mut m = [0u64; 2];
                    m[word] |= bit;
                    out_ascii.push((g.face_id, m));
                }
            }
        } else if has_non_ascii {
            let pair = (g.face_id, g.ch);
            if !registry.known_non_ascii.contains(&pair) && seen_non_ascii.insert(pair) {
                out_non_ascii.push(pair);
            }
        }
    }
}

fn hash_chrome_segments(segments: &[RichSegment], base_style: &BodyStyleEntry) -> u64 {
    let mut h = FxHasher::default();
    base_style.face_id.get().hash(&mut h);
    base_style.fg.r.to_bits().hash(&mut h);
    base_style.bg.r.to_bits().hash(&mut h);
    segments.len().hash(&mut h);
    for seg in segments {
        match seg {
            RichSegment::Text { text, style } => {
                1u8.hash(&mut h);
                text.hash(&mut h);
                if let Some(st) = style {
                    st.face_id.get().hash(&mut h);
                    st.fg.r.to_bits().hash(&mut h);
                    st.fg.g.to_bits().hash(&mut h);
                    st.fg.b.to_bits().hash(&mut h);
                    st.bg.r.to_bits().hash(&mut h);
                    st.bg.g.to_bits().hash(&mut h);
                    st.bg.b.to_bits().hash(&mut h);
                    st.font_size.to_bits().hash(&mut h);
                }
            }
            RichSegment::Image(img) => {
                2u8.hash(&mut h);
                img.image_id.get().hash(&mut h);
                img.width.to_bits().hash(&mut h);
                img.height.to_bits().hash(&mut h);
                (img.presentation as u8).hash(&mut h);
            }
            RichSegment::Space { spec, style } => {
                3u8.hash(&mut h);
                spec.width_px.map(f32::to_bits).hash(&mut h);
                spec.align_to_px.map(f32::to_bits).hash(&mut h);
                if let Some(st) = style {
                    st.face_id.get().hash(&mut h);
                    st.bg.r.to_bits().hash(&mut h);
                }
            }
            RichSegment::Fringe(mark) => {
                4u8.hash(&mut h);
                (mark.side as u8).hash(&mut h);
                mark.bitmap_index.hash(&mut h);
            }
        }
    }
    h.finish()
}

/// 渲染空缓冲（`total_bytes == 0`）上挂接在字节 0 处的零宽 Overlay `before-string`/`after-string`。
#[allow(clippy::too_many_arguments)]
pub(super) fn build_empty_buffer_affix_rows(
    window_id: DisplayWindowId,
    text_body: Rect,
    start_y: f32,
    body_bottom: f32,
    affixes: &[super::body_view::PointAffix],
    palette: &BodyStylePalette,
    assets: &super::body_view::WindowRenderAssets,
    default_bg: Color,
    animated_images: &mut Vec<ImageId>,
) -> Vec<(RowSceneNode, f32, f32, f32, bool)> {
    let mut rows = Vec::new();
    let lnum_w = assets.line_numbers.map_or(0.0, |l| l.width_px);
    let base_line_h = palette.line_height.max(1.0);
    let base_ascent = palette.ascent.max(1.0);
    let default_st = palette.default_style;
    let mut cur_y = start_y;
    let mut prims = RowPrimitives::default();
    let mut x = lnum_w;
    let mut row_h = base_line_h;
    let mut row_ascent = base_ascent;
    let mut has_non_ascii = false;
    let mut col = 0u16;
    let mut row_slot = 0u32;

    let flush_row = |prims: &mut RowPrimitives,
                     x: &mut f32,
                     row_h: &mut f32,
                     row_ascent: &mut f32,
                     has_non_ascii: &mut bool,
                     col: &mut u16,
                     cur_y: &mut f32,
                     row_slot: &mut u32,
                     rows: &mut Vec<(RowSceneNode, f32, f32, f32, bool)>| {
        if *cur_y >= body_bottom {
            return;
        }
        let h = (*row_h).max(base_line_h);
        let bounds = Rect::new(text_body.x, *cur_y, text_body.width, h);
        let mut hsh = FxHasher::default();
        (*row_slot).hash(&mut hsh);
        (*x).to_bits().hash(&mut hsh);
        let taken = std::mem::take(prims);
        let node = RowSceneNode::new(
            RowSceneId {
                window_id,
                role: GlyphRowRole::Text,
                row_slot: *row_slot,
            },
            hsh.finish(),
            bounds,
            Some(text_body),
            taken,
        );
        rows.push((node, h, *row_ascent, *x, *has_non_ascii));
        *cur_y += h;
        *row_slot += 1;
        *x = lnum_w;
        *row_h = base_line_h;
        *row_ascent = base_ascent;
        *has_non_ascii = false;
        *col = 0;
    };

    for aff in affixes {
        if aff.byte_pos != 0 {
            continue;
        }
        for seg in aff.segments.iter() {
            match seg {
                RichSegment::Text { text, style } => {
                    let eff = style.map_or(default_st, |s| merge_body_style(default_st, s));
                    let fsize = if eff.font_size > 0.0 {
                        eff.font_size
                    } else {
                        palette.font_size
                    };
                    for ch in text.chars() {
                        if ch == '\n' {
                            flush_row(
                                &mut prims,
                                &mut x,
                                &mut row_h,
                                &mut row_ascent,
                                &mut has_non_ascii,
                                &mut col,
                                &mut cur_y,
                                &mut row_slot,
                                &mut rows,
                            );
                            continue;
                        }
                        if ch == '\r' {
                            continue;
                        }
                        let adv = assets
                            .char_advances
                            .get(&(eff.face_id, ch))
                            .copied()
                            .unwrap_or_else(|| palette.char_advance(ch));
                        if eff.bg != default_bg && eff.bg.a > 0.0 {
                            prims.bg_quads.push(QuadPrimitive::solid(
                                Rect::new(text_body.x + x, cur_y, adv, base_line_h),
                                Some(text_body),
                                eff.bg,
                            ));
                        }
                        if ch != ' ' {
                            if ch as u32 >= 128 {
                                has_non_ascii = true;
                            }
                            prims.text_glyphs.push(SceneTextGlyph {
                                slot_id: DisplaySlotId {
                                    window_id,
                                    row: row_slot,
                                    col,
                                },
                                ch,
                                composed: None,
                                x: text_body.x + x,
                                y: cur_y,
                                baseline: cur_y + row_ascent,
                                width: adv,
                                height: base_line_h,
                                face_id: eff.face_id,
                                fg: eff.fg,
                                bg: eff.bg,
                                font_size: fsize,
                                overstrike: eff.bold,
                                clip_rect: Some(text_body),
                            });
                            col = col.saturating_add(1);
                        }
                        x += adv;
                    }
                }
                RichSegment::Image(img) => {
                    let total_h = (img.height + img.v_margin * 2.0).max(base_line_h);
                    row_h = row_h.max(total_h);
                    row_ascent = row_ascent.max(img.ascent + img.v_margin);
                    prims.images.push(ImagePrimitive {
                        image_id: img.image_id,
                        dst_rect: Rect::new(
                            text_body.x + x + img.h_margin,
                            cur_y + (row_ascent - img.ascent).max(0.0),
                            img.width,
                            img.height,
                        ),
                        source_rect: img.source_rect,
                        clip_rect: Some(text_body),
                        fallback_bg: img.fallback_bg,
                        presentation: img.presentation,
                    });
                    if img.animated && !animated_images.contains(&img.image_id) {
                        animated_images.push(img.image_id);
                    }
                    x += img.width + img.h_margin * 2.0;
                }
                RichSegment::Space { spec, style } => {
                    let eff = style.map_or(default_st, |s| merge_body_style(default_st, s));
                    let adv = if let Some(tx) = spec.align_to_px {
                        (tx - x).max(0.0)
                    } else {
                        spec.width_px.unwrap_or(palette.char_width).max(0.0)
                    };
                    if eff.bg != default_bg && eff.bg.a > 0.0 && adv > 0.0 {
                        prims.bg_quads.push(QuadPrimitive::solid(
                            Rect::new(text_body.x + x, cur_y, adv, base_line_h),
                            Some(text_body),
                            eff.bg,
                        ));
                    }
                    x += adv;
                }
                RichSegment::Fringe(_) => {}
            }
        }
    }
    if !prims.text_glyphs.is_empty()
        || !prims.images.is_empty()
        || !prims.bg_quads.is_empty()
        || rows.is_empty()
    {
        flush_row(
            &mut prims,
            &mut x,
            &mut row_h,
            &mut row_ascent,
            &mut has_non_ascii,
            &mut col,
            &mut cur_y,
            &mut row_slot,
            &mut rows,
        );
    }
    rows
}

/// 将富文本格式化后的 mode-line / header-line / tab-line 直接构造为单行 [`RowSceneNode`]
/// （完整支持多 Face 彩色区段、`(space :align-to ...)` 右对齐、行内图片/SVG 条、合并 `:box`/下划线与精准非 ASCII/图标字宽）。
#[allow(clippy::too_many_arguments)]
fn build_rich_chrome_row_node(
    window_id: DisplayWindowId,
    role: GlyphRowRole,
    bounds: Rect,
    segments: &[RichSegment],
    base_style: &BodyStyleEntry,
    registry: &mut FrameFaceRegistry,
    font_metrics: &mut FontMetricsService,
    _border_color: Color,
    _draw_top_border: bool,
    seg_hash: u64,
    animated_images: &mut Vec<ImageId>,
) -> (RowSceneNode, bool) {
    let mut prims = RowPrimitives::default();
    prims
        .bg_quads
        .push(QuadPrimitive::solid(bounds, Some(bounds), base_style.bg));

    let mut x = 0.0f32;
    let max_x = bounds.width;
    let base_ascent = registry.palette.ascent.min(bounds.height - 1.0).max(1.0);
    let base_font_size = registry.palette.font_size.max(6.0);
    let char_w = registry.palette.char_width.max(1.0);
    let mut col = 0u16;
    let mut has_non_ascii = false;

    let mut bg_run: Option<(f32, f32, Color)> = None;
    let mut box_run: Option<(f32, f32, Color, f32)> = None;
    let mut ul_run: Option<(f32, f32, f32, Color)> = None;

    let flush_bg = |run: &mut Option<(f32, f32, Color)>, prims: &mut RowPrimitives| {
        if let Some((x0, x1, col)) = run.take()
            && x1 > x0
        {
            prims.bg_quads.push(QuadPrimitive::solid(
                Rect::new(x0, bounds.y, x1 - x0, bounds.height),
                Some(bounds),
                col,
            ));
        }
    };
    let flush_box = |run: &mut Option<(f32, f32, Color, f32)>, prims: &mut RowPrimitives| {
        if let Some((x0, x1, bc, bw)) = run.take()
            && x1 > x0
        {
            let bw = bw.max(1.0);
            prims.border_quads.push(QuadPrimitive {
                bounds: Rect::new(x0, bounds.y, (x1 - x0).max(1.0), bounds.height),
                clip_rect: Some(bounds),
                fill_color: Color::TRANSPARENT,
                border_color: bc,
                border_widths: [bw, bw, bw, bw],
                corner_radii: [0.0; 4],
                kind: QuadKind::RoundedBox,
                wave_params: [0.0; 3],
            });
        }
    };
    let flush_ul = |run: &mut Option<(f32, f32, f32, Color)>, prims: &mut RowPrimitives| {
        if let Some((x0, x1, y, color)) = run.take()
            && x1 > x0
        {
            prims.decorations.push(DecorationPrimitive {
                x0,
                x1,
                y,
                thickness: 1.0,
                color,
                style: DecorationStyle::Line,
                clip_rect: Some(bounds),
            });
        }
    };

    for seg in segments {
        if x >= max_x {
            break;
        }
        match seg {
            RichSegment::Text { text, style } => {
                let eff = style.map_or(*base_style, |s| merge_body_style(*base_style, s));
                let fsize = if eff.font_size > 0.0 {
                    eff.font_size
                } else {
                    base_font_size
                };
                let baseline = bounds.y + (base_ascent - eff.raise_px).clamp(1.0, bounds.height);
                for ch in text.chars() {
                    if ch == '\n' || ch == '\r' {
                        continue;
                    }
                    let adv = registry.measure_char_advance(eff.face_id, ch, Some(font_metrics));
                    if x + adv > max_x && x > 0.0 {
                        break;
                    }
                    let gx = bounds.x + x;
                    if eff.bg != base_style.bg && eff.bg.a > 0.0 {
                        match &mut bg_run {
                            Some((_, rx1, rcol)) if *rcol == eff.bg && (*rx1 - gx).abs() <= 0.5 => {
                                *rx1 = gx + adv;
                            }
                            _ => {
                                flush_bg(&mut bg_run, &mut prims);
                                bg_run = Some((gx, gx + adv, eff.bg));
                            }
                        }
                    } else {
                        flush_bg(&mut bg_run, &mut prims);
                    }
                    if eff.underline || eff.underline_style != 0 {
                        let uy = (baseline + 2.0).min(bounds.bottom() - 1.0);
                        let uc = eff.underline_color.unwrap_or(eff.fg);
                        match &mut ul_run {
                            Some((_, rx1, ry, rcol))
                                if *rcol == uc
                                    && (*ry - uy).abs() < 0.5
                                    && (*rx1 - gx).abs() <= 0.5 =>
                            {
                                *rx1 = gx + adv;
                            }
                            _ => {
                                flush_ul(&mut ul_run, &mut prims);
                                ul_run = Some((gx, gx + adv, uy, uc));
                            }
                        }
                    } else {
                        flush_ul(&mut ul_run, &mut prims);
                    }
                    if let Some(bc) = eff.box_color {
                        let bw = eff.box_width.max(1.0);
                        match &mut box_run {
                            Some((_, rx1, rcol, rbw))
                                if *rcol == bc
                                    && (*rbw - bw).abs() < 0.01
                                    && (*rx1 - gx).abs() <= 0.5 =>
                            {
                                *rx1 = gx + adv;
                            }
                            _ => {
                                flush_box(&mut box_run, &mut prims);
                                box_run = Some((gx, gx + adv, bc, bw));
                            }
                        }
                    } else {
                        flush_box(&mut box_run, &mut prims);
                    }
                    if ch != ' ' {
                        if ch as u32 >= 128 {
                            has_non_ascii = true;
                        }
                        prims.text_glyphs.push(SceneTextGlyph {
                            slot_id: DisplaySlotId {
                                window_id,
                                row: 0,
                                col,
                            },
                            ch,
                            composed: None,
                            x: gx,
                            y: bounds.y,
                            baseline,
                            width: adv,
                            height: bounds.height,
                            face_id: eff.face_id,
                            fg: eff.fg,
                            bg: eff.bg,
                            font_size: fsize,
                            overstrike: eff.bold,
                            clip_rect: Some(bounds),
                        });
                        col = col.saturating_add(1);
                    }
                    x += adv;
                }
            }
            RichSegment::Image(img) => {
                flush_bg(&mut bg_run, &mut prims);
                flush_ul(&mut ul_run, &mut prims);
                let total_w = (img.width + img.h_margin * 2.0).max(1.0);
                if x + total_w > max_x && x > 0.0 {
                    break;
                }
                let iy = bounds.y + ((bounds.height - img.height) * 0.5).max(0.0);
                prims.images.push(ImagePrimitive {
                    image_id: img.image_id,
                    dst_rect: Rect::new(bounds.x + x + img.h_margin, iy, img.width, img.height),
                    source_rect: img.source_rect,
                    clip_rect: Some(bounds),
                    fallback_bg: img.fallback_bg,
                    presentation: img.presentation,
                });
                if img.animated && !animated_images.contains(&img.image_id) {
                    animated_images.push(img.image_id);
                }
                x += total_w;
            }
            RichSegment::Space { spec, style } => {
                let eff = style.map_or(*base_style, |s| merge_body_style(*base_style, s));
                let mut adv = if let Some(tx) = spec.align_to_px {
                    (tx - x).max(0.0)
                } else if let Some(w) = spec.width_px {
                    w.max(0.0)
                } else {
                    char_w
                };
                if !spec.zero_width_ok && adv <= 0.0 {
                    adv = char_w;
                }
                let clamped_adv = adv.min((max_x - x).max(0.0));
                let gx = bounds.x + x;
                if clamped_adv > 0.0 && eff.bg != base_style.bg && eff.bg.a > 0.0 {
                    match &mut bg_run {
                        Some((_, rx1, rcol)) if *rcol == eff.bg && (*rx1 - gx).abs() <= 0.5 => {
                            *rx1 = gx + clamped_adv;
                        }
                        _ => {
                            flush_bg(&mut bg_run, &mut prims);
                            bg_run = Some((gx, gx + clamped_adv, eff.bg));
                        }
                    }
                } else {
                    flush_bg(&mut bg_run, &mut prims);
                }
                if clamped_adv > 0.0
                    && let Some(bc) = eff.box_color
                {
                    let bw = eff.box_width.max(1.0);
                    match &mut box_run {
                        Some((_, rx1, rcol, rbw))
                            if *rcol == bc
                                && (*rbw - bw).abs() < 0.01
                                && (*rx1 - gx).abs() <= 0.5 =>
                        {
                            *rx1 = gx + clamped_adv;
                        }
                        _ => {
                            flush_box(&mut box_run, &mut prims);
                            box_run = Some((gx, gx + clamped_adv, bc, bw));
                        }
                    }
                }
                x += clamped_adv;
            }
            RichSegment::Fringe(_) => {}
        }
    }

    // 若整条 chrome 行带有基础 `:box`（例如默认 `mode-line-inactive`），将边框延伸至行尾
    if x < max_x
        && let Some(bc) = base_style.box_color
    {
        let bw = base_style.box_width.max(1.0);
        let gx = bounds.x + x;
        match &mut box_run {
            Some((_, rx1, rcol, rbw))
                if *rcol == bc && (*rbw - bw).abs() < 0.01 && (*rx1 - gx).abs() <= 0.5 =>
            {
                *rx1 = bounds.right();
            }
            _ => {
                flush_box(&mut box_run, &mut prims);
                box_run = Some((gx, bounds.right(), bc, bw));
            }
        }
    }
    flush_bg(&mut bg_run, &mut prims);
    flush_box(&mut box_run, &mut prims);
    flush_ul(&mut ul_run, &mut prims);

    let mut h = FxHasher::default();
    seg_hash.hash(&mut h);
    base_style.face_id.get().hash(&mut h);
    bounds.width.to_bits().hash(&mut h);
    let node = RowSceneNode::new(
        RowSceneId {
            window_id,
            role,
            row_slot: 0,
        },
        h.finish(),
        bounds,
        Some(bounds),
        prims,
    );
    (node, has_non_ascii)
}

/// 按 GNU `cursor-type` 与 `cursor-in-non-selected-windows` 解析窗口光标样式（`None` 表示隐藏光标）。
fn resolve_window_cursor_style(
    evaluator: &Context,
    buffer_id: BufferId,
    is_selected: bool,
) -> Option<(CursorStyle, WindowCursorKind)> {
    let val = if is_selected {
        visible_display_value(evaluator, buffer_id, intern("cursor-type")).unwrap_or(Value::T)
    } else {
        visible_display_value(
            evaluator,
            buffer_id,
            intern("cursor-in-non-selected-windows"),
        )
        .unwrap_or(Value::T)
    };
    if val.is_nil() {
        return None;
    }
    if val.is_t() {
        return Some(if is_selected {
            (CursorStyle::FilledBox, WindowCursorKind::FilledBox)
        } else {
            (CursorStyle::Hollow, WindowCursorKind::HollowBox)
        });
    }
    let sym_name = if val.is_cons() {
        val.cons_car().as_bare_symbol_name()
    } else {
        val.as_bare_symbol_name()
    };
    let width_arg = if val.is_cons() {
        val.cons_cdr()
            .as_fixnum()
            .map(|n| n.clamp(1, 32) as f32)
            .unwrap_or(2.0)
    } else {
        2.0
    };
    match sym_name {
        Some("hollow") => Some((CursorStyle::Hollow, WindowCursorKind::HollowBox)),
        Some("bar") => Some((CursorStyle::Bar(width_arg), WindowCursorKind::Bar)),
        Some("hbar") => Some((CursorStyle::Hbar(width_arg), WindowCursorKind::Hbar)),
        Some("box") => Some(if is_selected {
            (CursorStyle::FilledBox, WindowCursorKind::FilledBox)
        } else {
            (CursorStyle::Hollow, WindowCursorKind::HollowBox)
        }),
        _ => Some(if is_selected {
            (CursorStyle::FilledBox, WindowCursorKind::FilledBox)
        } else {
            (CursorStyle::Hollow, WindowCursorKind::HollowBox)
        }),
    }
}

/// 当配置 `NEOMACS_LAYOUT_STATS_FILE` 时，追加与旧引擎同口径的一行帧统计，兼容全套 A/B 基准脚本。
fn append_scene_layout_stats(
    s: &LayoutStats,
    snap_us: u64,
    eval_us: u64,
    walk_us: u64,
    total_us: u64,
) {
    static STATS_PATH: OnceLock<Option<String>> = OnceLock::new();
    let Some(path) = STATS_PATH
        .get_or_init(|| std::env::var("NEOMACS_LAYOUT_STATS_FILE").ok())
        .as_deref()
        .filter(|p| !p.is_empty())
    else {
        return;
    };
    use std::io::Write as _;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(
            f,
            "full={} cursor_only={} scroll={} edit={} relaid_body={} relaid_chrome={} reused={} reused_shifted={} reused_chrome={} snapshots={} compose_bytes={} text_cow_copies={} mini_still={} chrome_memo={} prepared={} ov_fast=0 ov_full=0 prof_snap_us={} prof_comp_us={} prof_walk_us={} prof_total_us={} r_meas=0 r_pt=0 r_mis=0 r_other=0",
            s.full_windows,
            s.cursor_only_windows,
            s.scroll_windows,
            s.edit_windows,
            s.relaid_body_rows,
            s.relaid_chrome_rows,
            s.reused_rows,
            s.reused_shifted_rows,
            s.reused_chrome_rows,
            s.buffer_snapshots_built,
            s.composition_bytes_scanned,
            s.buffer_text_cow_copies,
            s.mini_window_still,
            s.chrome_memo_hits,
            s.prepared_windows,
            snap_us,
            eval_us,
            walk_us,
            total_us,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xdisp::body_view::{BodyBlockModel, BodyWorkerScratch};
    use neomacs_display_protocol::presented_pointer::PresentedRegionKind;
    use neovm_core::mv::{MvStep, TreeBlockModel};

    fn dummy_frame_meta() -> FrameMetaSnapshot {
        FrameMetaSnapshot {
            width_px: 800.0,
            height_px: 600.0,
            char_width: 8.0,
            char_height: 16.0,
            font_pixel_size: 14.0,
            selected_window: WindowId(1),
            window_system: Some("w32".to_owned()),
            parent_frame: None,
            left_pos: 0.0,
            top_pos: 0.0,
            z_order: 0,
            default_bg_pixel: 0x00FF_FFFF,
            default_fg_pixel: 0x0000_0000,
            vertical_border_fg: 0x0080_8080,
            zero_width_vertical_border_edge: PresentedResizeEdge::Trailing,
            near_same_threshold: 0,
            image_scale_environment: ImageScaleEnvironment::default(),
        }
    }

    #[test]
    fn build_frame_palette_preserves_face_ids_and_row_hash_across_unrelated_defface_and_noop_bump() {
        let mut eval = Context::new(
            neovm_core::emacs_core::eval_hook_installers::install_eval_hooks(),
        );
        let sym_stable = Value::symbol("my-stable-face");
        {
            let mut f = neovm_core::face::Face::new("my-stable-face");
            f.foreground = Some(neovm_core::face::Color::rgb(0x11, 0x22, 0x33));
            std::rc::Rc::make_mut(&mut eval.face_table_mut().faces)
                .map
                .insert(sym_stable, f);
        }
        let meta = dummy_frame_meta();
        let key1 = PaletteCacheKey {
            face_change_count: 1,
            font_catalog_gen: FontCatalogGeneration::default(),
            font_pixel_size_bits: meta.font_pixel_size.to_bits(),
            char_width_bits: meta.char_width.to_bits(),
            char_height_bits: meta.char_height.to_bits(),
            default_bg: meta.default_bg_pixel,
            default_fg: meta.default_fg_pixel,
            has_font_metrics: false,
        };
        let p1 = build_frame_palette(&eval, None, FontSizing::native_gui(), &meta, key1, None);
        let fid1 = p1.registry.palette.by_face_bits[&(sym_stable.bits() as u64)].face_id;

        // 1) 无实质变化的 face_change_count 递增：semantic_hash 必须保持严格一致！
        let key_noop = PaletteCacheKey {
            face_change_count: 2,
            ..key1
        };
        let p_noop =
            build_frame_palette(&eval, None, FontSizing::native_gui(), &meta, key_noop, Some(&p1));
        assert_eq!(
            p1.registry.palette.semantic_hash, p_noop.registry.palette.semantic_hash,
            "仅 face_change_count 递增但无任何 Face 属性变化时，palette.semantic_hash 必须恒定"
        );
        assert_eq!(
            p_noop.registry.palette.by_face_bits[&(sym_stable.bits() as u64)].face_id,
            fid1
        );

        // 2) 定义一个全新的无关 Face：已有 Face 的 FaceId 与未引用新 Face 的行 content_hash 保持完全稳定！
        {
            let sym_new = Value::symbol("my-unrelated-new-face");
            let mut f = neovm_core::face::Face::new("my-unrelated-new-face");
            f.foreground = Some(neovm_core::face::Color::rgb(0x44, 0x55, 0x66));
            std::rc::Rc::make_mut(&mut eval.face_table_mut().faces)
                .map
                .insert(sym_new, f);
        }
        let key2 = PaletteCacheKey {
            face_change_count: 3,
            ..key1
        };
        let p2 = build_frame_palette(&eval, None, FontSizing::native_gui(), &meta, key2, Some(&p1));
        let fid2 = p2.registry.palette.by_face_bits[&(sym_stable.bits() as u64)].face_id;
        assert_eq!(
            fid1, fid2,
            "定义无关新 Face 后，既有 Face 的 FaceId 不得发生整体漂移"
        );

        // 验证使用 my-stable-face 的正文行 content_hash 在 p1 与 p2 之间 100% 一致
        let buf_id = eval.buffer_manager_mut().create_buffer("*palette-hash*");
        {
            let buf = eval.edit.buffers.get_mut(buf_id).unwrap();
            buf.insert("hello stable face\n");
            buf.text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(17)),
                Value::symbol("face"),
                sym_stable,
            );
        }
        let snap = eval.edit.buffers.get(buf_id).unwrap().capture_snapshot();
        let rng = EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(snap.total_bytes()));
        let mut scratch = BodyWorkerScratch::default();
        let ctx1 = BodyLayoutContext {
            font_epoch: p1.registry.palette.semantic_hash,
            display_vars_hash: p1.registry.palette.semantic_hash,
            palette: Some(Arc::clone(&p1.registry.palette)),
            ..BodyLayoutContext::default()
        };
        let ctx2 = BodyLayoutContext {
            font_epoch: p2.registry.palette.semantic_hash,
            display_vars_hash: p2.registry.palette.semantic_hash,
            palette: Some(Arc::clone(&p2.registry.palette)),
            ..BodyLayoutContext::default()
        };
        let MvStep::Ready(s1) = BodyBlockModel::compute_chunk(&snap, &ctx1, rng, &mut scratch)
        else {
            panic!("expected Ready");
        };
        let MvStep::Ready(s2) = BodyBlockModel::compute_chunk(&snap, &ctx2, rng, &mut scratch)
        else {
            panic!("expected Ready");
        };
        assert_eq!(
            s1[0].measured_block().unwrap().lines[0].content_hash,
            s2[0].measured_block().unwrap().lines[0].content_hash,
            "新增无关 defface 后，未受影响行的 content_hash 必须 100% 稳定以直通 GPU node_cache"
        );
    }

    fn hit_query(
        presentation: PresentationId,
        x: f32,
        y: f32,
    ) -> neomacs_display_protocol::PresentedHitQuery {
        let point = neomacs_display_protocol::InteractionProjection::settled(presentation)
            .map(
                neomacs_display_protocol::GeometryPoint::<
                    neomacs_display_protocol::RootSurfaceSpace,
                    neomacs_display_protocol::LogicalPixels,
                >::from_px(x, y)
                .expect("finite point"),
            )
            .expect("settled projection");
        neomacs_display_protocol::PresentedHitQuery::new(point)
    }

    #[test]
    fn prepare_frame_scene_presented_hit_index_resolves_body_chars_eol_eob_and_split_windows() {
        let mut eval = neovm_core::emacs_core::eval_hook_installers::new_context();
        let buf1 = eval.buffer_manager_mut().create_buffer("*hit-left*");
        let buf2 = eval.buffer_manager_mut().create_buffer("*hit-right*");
        eval.buffer_manager_mut()
            .get_mut(buf1)
            .unwrap()
            .insert("alpha\nbeta\ngamma\n");
        eval.buffer_manager_mut()
            .get_mut(buf2)
            .unwrap()
            .insert("one\ntwo\n");
        let _ = eval.switch_current_buffer(buf2);
        eval.eval_str("(goto-char 1)").expect("goto-char 1 buf2");
        let _ = eval.switch_current_buffer(buf1);
        eval.eval_str("(goto-char 1)").expect("goto-char 1 buf1");

        let frame_id = eval
            .frame_manager_mut()
            .create_frame("xdisp-hit-test", 400, 200, buf1);
        {
            let f = eval.frame_manager_mut().get_mut(frame_id).unwrap();
            f.char_width = 8.0;
            f.char_height = 16.0;
            f.font_pixel_size = 16.0;
            f.set_window_system(Some(Value::symbol("neomacs")));
            f.set_parameter(Value::symbol("left-fringe"), Value::fixnum(0));
            f.set_parameter(Value::symbol("right-fringe"), Value::fixnum(0));
        }
        let win1 = eval.frame_manager().get(frame_id).unwrap().selected_window;
        let win2 = eval
            .frame_manager_mut()
            .split_window(
                frame_id,
                win1,
                neovm_core::window::SplitDirection::Horizontal,
                buf2,
                None,
                neovm_core::window::SplitPlacement::AfterTarget,
            )
            .expect("split horizontally");

        // 给左窗挂上 header-line，验证 TextBody 命中坐标精确扣除 header-line 偏移
        let _ = eval.switch_current_buffer(buf1);
        eval.eval_str(
            "(progn (make-local-variable 'header-line-format) (setq header-line-format \"HDR\"))",
        )
        .expect("set header-line");
        eval.eval_str("(goto-char 1)").expect("goto-char 1");

        let mut wm = WindowManager::new(None);
        let mut composer = XdispSceneComposer::new();
        let mut font_metrics = FontMetricsService::new();

        let prepared = composer
            .prepare_frame_scene(
                &mut eval,
                &mut wm,
                &mut font_metrics,
                FontSizing::native_gui(),
                frame_id,
            )
            .expect("prepare_frame_scene should succeed");

        let state = prepared.sealed.state();
        let pres = state.presentation_id;
        // 默认采用懒求值文本索引，避免非点击帧产生任何逐字符命中桶构建开销
        assert!(
            state.presented_hit_index.text_deferred(),
            "prepare_frame_scene 应启用延迟文本命中索引以保持稳态帧零开销"
        );

        // 通过渲染线程实际消费的 materialize_metadata_only() 校验完整命中链路
        let rendered = state.materialize_metadata_only();
        let w1_info = rendered
            .window_infos
            .iter()
            .find(|w| w.window_id == DisplayWindowId::new(win1.0 as i64))
            .expect("win1 WindowInfo");
        let w2_info = rendered
            .window_infos
            .iter()
            .find(|w| w.window_id == DisplayWindowId::new(win2.0 as i64))
            .expect("win2 WindowInfo");
        let PresentedWindowGeometry::Complete { regions: r1, .. } = w1_info.geometry else {
            panic!("win1 geometry must be Complete");
        };
        let PresentedWindowGeometry::Complete { regions: r2, .. } = w2_info.geometry else {
            panic!("win2 geometry must be Complete");
        };
        let line_h = state.char_height;
        let char_w = state.char_width;
        let hl1 = r1.header_line.expect("win1 header_line");
        let ml1 = r1.mode_line.expect("win1 mode_line");

        // 1. 点击左窗 header-line
        let hit_hl = rendered
            .resolve_presented_hit(hit_query(pres, hl1.x + 4.0, hl1.y + 4.0))
            .expect("hl hit ok")
            .and_then(|u| u.semantic())
            .expect("hl semantic");
        assert_eq!(hit_hl.region().kind(), PresentedRegionKind::HeaderLine);
        assert_eq!(hit_hl.region().window(), Some(w1_info.window_id));
        assert!(hit_hl.text_position().is_none());

        // 2. 点击左窗第 0 行第 2 列 ('p', pos=3)
        let hit_p = rendered
            .resolve_presented_hit(hit_query(
                pres,
                r1.text_body.x + char_w * 2.0 + 2.0,
                r1.text_body.y + 4.0,
            ))
            .expect("char p hit ok")
            .and_then(|u| u.semantic())
            .expect("char p semantic");
        assert_eq!(hit_p.region().kind(), PresentedRegionKind::TextBody);
        assert_eq!(hit_p.region().window(), Some(w1_info.window_id));
        let pos_p = hit_p.text_position().expect("char p must have text_position");
        assert_eq!(pos_p.buffer_position(), 3);
        assert_eq!(pos_p.row(), 0);
        assert_eq!(pos_p.column(), 2);

        // 3. 点击左窗第 1 行第 2 列 ('t' in "beta\n", pos=9)
        let hit_t = rendered
            .resolve_presented_hit(hit_query(
                pres,
                r1.text_body.x + char_w * 2.0 + 2.0,
                r1.text_body.y + line_h + 4.0,
            ))
            .expect("char t hit ok")
            .and_then(|u| u.semantic())
            .expect("char t semantic");
        let pos_t = hit_t.text_position().expect("char t must have text_position");
        assert_eq!(pos_t.buffer_position(), 9);
        assert_eq!(pos_t.row(), 1);
        assert_eq!(pos_t.column(), 2);

        // 4. 点击左窗第 0 行行尾右侧空白区（避开右边界 1 字符宽的分隔条拖拽手柄）-> 应落在 '\n' (pos=6)
        let hit_eol = rendered
            .resolve_presented_hit(hit_query(
                pres,
                r1.text_body.x + char_w * 10.0,
                r1.text_body.y + 4.0,
            ))
            .expect("eol hit ok")
            .and_then(|u| u.semantic())
            .expect("eol semantic");
        let pos_eol = hit_eol.text_position().expect("eol blank must have text_position");
        assert_eq!(pos_eol.buffer_position(), 6);
        assert_eq!(pos_eol.row(), 0);

        // 5. 即使当前光标在第 0 行，点击末尾换行后的第 3 行空 EOB 行 -> 应落在 point-max (pos=18)
        let hit_eob = rendered
            .resolve_presented_hit(hit_query(
                pres,
                r1.text_body.x + 4.0,
                r1.text_body.y + line_h * 3.0 + 4.0,
            ))
            .expect("eob hit ok")
            .and_then(|u| u.semantic())
            .expect("eob semantic");
        let pos_eob = hit_eob.text_position().expect("trailing eob row must have text_position");
        assert_eq!(pos_eob.buffer_position(), 18);
        assert_eq!(pos_eob.row(), 3);

        // 6. 点击左窗 mode-line
        let hit_ml = rendered
            .resolve_presented_hit(hit_query(pres, ml1.x + 4.0, ml1.y + 4.0))
            .expect("ml hit ok")
            .and_then(|u| u.semantic())
            .expect("ml semantic");
        assert_eq!(hit_ml.region().kind(), PresentedRegionKind::ModeLine);
        assert!(hit_ml.text_position().is_none());

        // 7. 点击右窗第 1 行第 1 列 ('w' in "two\n", pos=6)
        let hit_w2 = rendered
            .resolve_presented_hit(hit_query(
                pres,
                r2.text_body.x + char_w + 2.0,
                r2.text_body.y + line_h + 4.0,
            ))
            .expect("win2 hit ok")
            .and_then(|u| u.semantic())
            .expect("win2 semantic");
        assert_eq!(hit_w2.region().kind(), PresentedRegionKind::TextBody);
        assert_eq!(hit_w2.region().window(), Some(w2_info.window_id));
        let pos_w2 = hit_w2.text_position().expect("win2 text_position");
        assert_eq!(pos_w2.buffer_position(), 6);
        assert_eq!(pos_w2.row(), 1);
        assert_eq!(pos_w2.column(), 1);

        // 8. 点击右窗最右侧行尾空白（无右侧邻窗，不存在 RightDivider 手柄）-> 应落在 '\n' (pos=4)
        let hit_w2_eol = rendered
            .resolve_presented_hit(hit_query(
                pres,
                r2.text_body.x + r2.text_body.width - 2.0,
                r2.text_body.y + 4.0,
            ))
            .expect("win2 eol hit ok")
            .and_then(|u| u.semantic())
            .expect("win2 eol semantic");
        assert_eq!(hit_w2_eol.region().kind(), PresentedRegionKind::TextBody);
        let pos_w2_eol = hit_w2_eol.text_position().expect("win2 eol text_position");
        assert_eq!(pos_w2_eol.buffer_position(), 4);
        assert_eq!(pos_w2_eol.row(), 0);

        // 9. 点击左右分屏共享竖向边界 -> 命中零宽竖向分隔拖拽手柄 (RightDivider)
        let hit_div = rendered
            .resolve_presented_hit(hit_query(
                pres,
                r1.outer.right() - 1.0,
                r1.text_body.y + 4.0,
            ))
            .expect("divider hit ok")
            .and_then(|u| u.semantic())
            .expect("divider semantic");
        assert_eq!(hit_div.region().kind(), PresentedRegionKind::RightDivider);
        assert_eq!(hit_div.region().window(), Some(w1_info.window_id));

        // 10. 激活本帧 presentation 后，确认主窗为 LiveWindow 且与命中索引一致
        {
            let frame = eval.frame_manager_mut().get_mut(frame_id).unwrap();
            frame
                .activate_display_presentation(neovm_core::window::geometry::PresentationId::new(
                    pres.get(),
                ))
                .expect("activate presentation");
            assert!(matches!(
                frame.active_window_presentation(win1),
                Some(WindowPresentationSnapshot::LiveWindow(_))
            ));
            assert!(matches!(
                frame.active_window_presentation(win2),
                Some(WindowPresentationSnapshot::LiveWindow(_))
            ));
        }
    }

    #[test]
    fn prepare_frame_scene_inactive_echo_minibuffer_retains_geometry_only_snapshot() {
        let mut eval = neovm_core::emacs_core::eval_hook_installers::new_context();
        let buf = eval.buffer_manager_mut().create_buffer("*echo-hit-test*");
        eval.buffer_manager_mut()
            .get_mut(buf)
            .unwrap()
            .insert("hello\n");
        let _ = eval.switch_current_buffer(buf);
        let frame_id = eval
            .frame_manager_mut()
            .create_frame("xdisp-echo-test", 320, 160, buf);
        {
            let f = eval.frame_manager_mut().get_mut(frame_id).unwrap();
            f.char_width = 8.0;
            f.char_height = 16.0;
            f.font_pixel_size = 16.0;
            f.set_window_system(Some(Value::symbol("neomacs")));
        }
        let mini_win = eval
            .frame_manager()
            .get(frame_id)
            .unwrap()
            .minibuffer_window
            .expect("minibuffer window");
        eval.eval_str("(let ((noninteractive nil)) (message \"echo status\"))")
            .expect("set echo message");
        assert!(eval.has_current_message(), "echo message should be active");

        let mut wm = WindowManager::new(None);
        let mut composer = XdispSceneComposer::new();
        let mut font_metrics = FontMetricsService::new();
        let prepared = composer
            .prepare_frame_scene(
                &mut eval,
                &mut wm,
                &mut font_metrics,
                FontSizing::native_gui(),
                frame_id,
            )
            .expect("prepare_frame_scene with echo message");
        let pres = prepared.sealed.state().presentation_id;
        let frame = eval.frame_manager_mut().get_mut(frame_id).unwrap();
        frame
            .activate_display_presentation(neovm_core::window::geometry::PresentationId::new(
                pres.get(),
            ))
            .expect("activate presentation");
        assert!(
            matches!(
                frame.active_window_presentation(mini_win),
                Some(WindowPresentationSnapshot::GeometryOnly(_))
            ),
            "非活跃 echo minibuffer 必须以 GeometryOnly 登记，避免点击 echo 区误映射到 minibuffer 缓冲位置"
        );
    }

    #[test]
    fn prepare_frame_scene_magit_section_highlight_fringe_and_collapsed_child_isolation() {
        let mut eval = neovm_core::emacs_core::eval_hook_installers::new_context();
        let buf = eval.buffer_manager_mut().create_buffer("*magit-sec-test*");
        let _ = eval.switch_current_buffer(buf);
        let frame_id = eval
            .frame_manager_mut()
            .create_frame("xdisp-magit-test", 480, 240, buf);
        {
            let f = eval.frame_manager_mut().get_mut(frame_id).unwrap();
            f.char_width = 8.0;
            f.char_height = 16.0;
            f.font_pixel_size = 16.0;
            f.set_window_system(Some(Value::symbol("neomacs")));
        }

        // 模拟真实 magit-section 渲染模式：
        // - text-property `font-lock-face` 用于标题(bold)与 diff(+行带 :extend t)
        // - overlay `font-lock-face` 用于高亮当前节(:background :extend t，无 :foreground/:weight)
        // - 高优先级 cons priority `(nil . 9)` selection overlay 仅改前景色
        // - `before-string` 带 `(left-fringe BITMAP fringe)` 渲染折叠/展开箭头
        // - 折叠父节以 `invisible t` 隐藏其子节；子节起点自带 `before-string` fringe 箭头不得泄漏
        eval.eval_str(
            r##"(progn
                 (internal-make-lisp-face 'test-magit-heading)
                 (internal-set-lisp-face-attribute 'test-magit-heading :foreground "#b8860b" 0)
                 (internal-set-lisp-face-attribute 'test-magit-heading :weight 'bold 0)
                 (internal-make-lisp-face 'test-magit-diff-add)
                 (internal-set-lisp-face-attribute 'test-magit-diff-add :foreground "#228b22" 0)
                 (internal-set-lisp-face-attribute 'test-magit-diff-add :background "#eeffee" 0)
                 (internal-set-lisp-face-attribute 'test-magit-diff-add :extend t 0)
                 (internal-make-lisp-face 'test-magit-hl)
                 (internal-set-lisp-face-attribute 'test-magit-hl :background "#ebebeb" 0)
                 (internal-set-lisp-face-attribute 'test-magit-hl :extend t 0)
                 (internal-make-lisp-face 'test-magit-sel)
                 (internal-set-lisp-face-attribute 'test-magit-sel :foreground "#8b4c39" 0)
                 (define-fringe-bitmap 'test-magit-right [#b01000000 #b01100000 #b01110000 #b01100000 #b01000000])
                 (define-fringe-bitmap 'test-magit-down  [#b00000000 #b11111000 #b01110000 #b00100000 #b00000000])
                 (make-local-variable 'buffer-invisibility-spec)
                 (setq buffer-invisibility-spec t)
                 (erase-buffer)
                 (let ((p0 (point)))
                   (insert (propertize "Unstaged changes (1)\n" 'font-lock-face 'test-magit-heading))
                   (let ((p1 (point)))
                     (insert (propertize "+added line\n" 'font-lock-face 'test-magit-diff-add))
                     (let ((p2 (point)))
                       (insert (propertize "Staged changes (1)\n" 'font-lock-face 'test-magit-heading))
                       (let ((p3 (point)))
                         (insert "  hidden-child.rs\n")
                         (let ((p4 (point)))
                           (insert (propertize "Recent commits\n" 'font-lock-face 'test-magit-heading))
                           (let ((p5 (point)))
                             (setq test-magit-r4-start p4
                                   test-magit-r4-end p5)
                             ;; 展开节行0 + 行1 的 highlight overlay（使用 font-lock-face）
                             (setq test-magit-ov-hl (make-overlay p0 p2))
                             (overlay-put test-magit-ov-hl 'font-lock-face 'test-magit-hl)
                             ;; 标题选中叠加 overlay（cons 优先级）
                             (let ((ov-sel (make-overlay p0 p1)))
                               (overlay-put ov-sel 'priority '(nil . 9))
                               (overlay-put ov-sel 'font-lock-face 'test-magit-sel))
                             ;; 展开节行0 的下箭头 fringe indicator
                             (let ((ov-f0 (make-overlay p0 p1)))
                               (overlay-put ov-f0 'before-string
                                            (propertize "fringe" 'display '(left-fringe test-magit-down fringe))))
                             ;; 折叠节行2 的右箭头 fringe indicator
                             (let ((ov-f2 (make-overlay p2 p3)))
                               (overlay-put ov-f2 'before-string
                                            (propertize "fringe" 'display '(left-fringe test-magit-right fringe))))
                             ;; 折叠节内容行3 不可见 overlay
                             (let ((ov-inv (make-overlay p3 p4)))
                               (overlay-put ov-inv 'invisible t))
                             ;; 被隐藏的子节行3 起点带有下箭头 fringe（折叠时绝对禁止泄漏）
                             (let ((ov-child-f (make-overlay p3 p4)))
                               (overlay-put ov-child-f 'before-string
                                            (propertize "fringe" 'display '(left-fringe test-magit-down fringe))))))))))
                 (goto-char (point-min)))"##,
        )
        .expect("setup magit section buffer");

        let idx_right = eval
            .fringe_bitmap_for_symbol(Value::symbol("test-magit-right"))
            .expect("test-magit-right registered")
            .0 as u16;
        let idx_down = eval
            .fringe_bitmap_for_symbol(Value::symbol("test-magit-down"))
            .expect("test-magit-down registered")
            .0 as u16;

        let mut wm = WindowManager::new(None);
        let mut composer = XdispSceneComposer::new();
        let mut font_metrics = FontMetricsService::new();
        let prepared = composer
            .prepare_frame_scene(
                &mut eval,
                &mut wm,
                &mut font_metrics,
                FontSizing::native_gui(),
                frame_id,
            )
            .expect("prepare_frame_scene for magit section");
        let scene = prepared.sealed.prebuilt_scene().expect("prebuilt FrameScene");

        // A. FrameSceneResources 必须导出自定义 fringe 位图
        assert!(
            scene.resources.fringe_bitmaps.contains_key(&idx_right)
                && scene.resources.fringe_bitmaps.contains_key(&idx_down),
            "FrameSceneResources.fringe_bitmaps 必须包含 define-fringe-bitmap 注册的位图"
        );

        let main_win = &scene.windows[0];
        let row_text = |r: &RowSceneNode| -> String {
            r.primitives.text_glyphs.iter().map(|g| g.ch).collect()
        };
        assert_eq!(
            main_win.body_rows.len(),
            4,
            "折叠后应渲染 4 个可见正文行，实际 rows={:?}",
            main_win
                .body_rows
                .iter()
                .map(|r| row_text(r))
                .collect::<Vec<_>>()
        );
        assert!(row_text(&main_win.body_rows[0]).starts_with("Unstaged"));
        assert!(row_text(&main_win.body_rows[1]).starts_with("+added"));
        assert!(row_text(&main_win.body_rows[2]).starts_with("Staged"));
        assert!(row_text(&main_win.body_rows[3]).starts_with("Recent"));

        let hl_color = Color::from_pixel(0x00EB_EBEB);
        let sel_fg = Color::from_pixel(0x008B_4C39);
        let diff_fg = Color::from_pixel(0x0022_8B22);
        let diff_bg = Color::from_pixel(0x00EE_FFEE);
        let approx_col = |a: Color, b: Color| -> bool {
            (a.r - b.r).abs() < 0.02
                && (a.g - b.g).abs() < 0.02
                && (a.b - b.b).abs() < 0.02
        };

        // B1. 行 0：highlight 背景延展至右边界 + selection 前景 + 标题 bold 字重不被冲掉
        let r0 = &main_win.body_rows[0];
        assert!(
            r0.primitives.bg_quads.iter().any(|q| {
                approx_col(q.fill_color, hl_color)
                    && q.bounds.right() >= main_win.body_clip.right() - 1.0
            }),
            "行 0 必须带 #ebebeb 且 :extend t 铺满整行，bg_quads={:?}",
            r0.primitives.bg_quads
        );
        let g0 = &r0.primitives.text_glyphs[0];
        assert!(
            approx_col(g0.fg, sel_fg),
            "行 0 前景色应为高优先级 selection overlay 的 #8b4c39，实际={:?}",
            g0.fg
        );
        assert!(
            g0.overstrike,
            "行 0 标题必须保留 bold 标记"
        );
        let f0 = scene
            .resources
            .faces
            .get(&g0.face_id)
            .expect("row 0 face exists");
        assert!(
            f0.font_weight >= 700,
            "行 0 标题 face_id={:?} 的字重必须保持 >= 700，不得被无字重的高亮/选区 overlay 覆写为 regular (实际={})",
            g0.face_id,
            f0.font_weight
        );

        // B2. 行 1：highlight 背景覆写 diff 原背景并延展至右边界，但保留 diff 绿色前景
        let r1 = &main_win.body_rows[1];
        assert!(
            r1.primitives.bg_quads.iter().any(|q| {
                approx_col(q.fill_color, hl_color)
                    && q.bounds.right() >= main_win.body_clip.right() - 1.0
            }),
            "行 1 必须被高亮 overlay 的 #ebebeb 覆写并延展至右边界，bg_quads={:?}",
            r1.primitives.bg_quads
        );
        let g1 = &r1.primitives.text_glyphs[0];
        assert!(
            approx_col(g1.fg, diff_fg),
            "行 1 diff 前景色必须保留绿色 #228b22，实际={:?}",
            g1.fg
        );

        // C. Fringe 位图及折叠子节隔离
        assert_eq!(
            r0.primitives.fringes.len(),
            1,
            "展开节行 0 应有 1 个左侧下箭头 fringe"
        );
        assert_eq!(r0.primitives.fringes[0].bitmap_index, idx_down);
        assert_eq!(
            r0.primitives.fringes[0].side,
            neomacs_display_protocol::frame_glyphs::FringeSide::Left
        );
        assert!(
            r0.primitives.fringes[0].bounds.x < main_win.body_clip.x,
            "左 fringe 应位于 body_clip 左侧 fringe 列中"
        );

        let r2 = &main_win.body_rows[2];
        assert_eq!(
            r2.primitives.fringes.len(),
            1,
            "折叠父节行 2 应仅有自身的右箭头 fringe，不得被隐藏子节覆盖"
        );
        assert_eq!(r2.primitives.fringes[0].bitmap_index, idx_right);

        let r3 = &main_win.body_rows[3];
        assert!(
            r3.primitives.fringes.is_empty(),
            "折叠区之后的可见行 3 不得泄漏隐藏子节的 fringe，实际={:?}",
            r3.primitives.fringes
        );

        // D. 将 highlight overlay 移动到行 3 (Recent commits)，验证 WAL OvlDomainMask::FACE 增量更新
        eval.eval_str("(move-overlay test-magit-ov-hl test-magit-r4-start test-magit-r4-end)")
            .expect("move highlight overlay");
        let prepared2 = composer
            .prepare_frame_scene(
                &mut eval,
                &mut wm,
                &mut font_metrics,
                FontSizing::native_gui(),
                frame_id,
            )
            .expect("prepare_frame_scene after moving highlight");
        let win2 = &prepared2
            .sealed
            .prebuilt_scene()
            .expect("prebuilt FrameScene 2")
            .windows[0];
        let r1_after = &win2.body_rows[1];
        assert!(
            r1_after
                .primitives
                .bg_quads
                .iter()
                .any(|q| approx_col(q.fill_color, diff_bg)),
            "移走高亮 overlay 后，行 1 应恢复 diff 浅绿背景 #eeffee，实际={:?}",
            r1_after.primitives.bg_quads
        );
        let r3_after = &win2.body_rows[3];
        assert!(
            r3_after.primitives.bg_quads.iter().any(|q| {
                approx_col(q.fill_color, hl_color)
                    && q.bounds.right() >= win2.body_clip.right() - 1.0
            }),
            "移入高亮 overlay 后，行 3 应获得 #ebebeb 整行高亮背景，实际={:?}",
            r3_after.primitives.bg_quads
        );
    }
}
