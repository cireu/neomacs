//! Scene IR 渲染调试屏状态机（类 `GTK_DEBUG=updates` damage 区域高亮 + 实时分段耗时 HUD）。
//!
//! 职责边界：
//! - 仅服务 Scene IR 渲染路径；未开启 `NEOMACS_RENDER_DEBUG` 时不分配状态、不触发额外帧。
//! - 通过 `last_recorded_scene_generation` 与 `DemandReason::DebugOverlay` 严格区分
//!   “真实帧更新”与“淡出动画帧”：纯淡出帧绝不重复录入旧 damage，也不污染 HUD 摘要与耗时日志。
//! - 挂接在 `render_pass/mod.rs` 尾段（`frame_post` 之后、`native_placement` 之前），
//!   不计入 `window_has_active_overlays`，对主路径保持零观察者效应。

use crate::render_thread::frame_sched::{DemandReason, DemandReasonSet};
use neomacs_display_protocol::frame_time::EventTime;
use neomacs_display_protocol::glyph_matrix::RowDamage;
use neomacs_display_protocol::render_debug::RenderDebugConfig;
use neomacs_display_protocol::scene_ir::{FrameScene, RowSceneId, RowSceneNode};
use neomacs_display_protocol::types::{AnimatedCursor, Rect};
use neomacs_renderer_wgpu::FrameRowDamage;
use neomacs_renderer_wgpu::scene_debug::{SceneDebugKind, SceneDebugRect};
use neomacs_renderer_wgpu::scene_renderer::SceneRenderStats;
use rustc_hash::FxHashSet;
use std::time::Duration;

/// 单窗口活跃高亮槽位上限，防止异常突发重绘导致内存膨胀。
const MAX_ACTIVE_FLASHES: usize = 512;

#[derive(Clone, Copy, Debug)]
struct ActiveFlash {
    bounds: Rect,
    kind: SceneDebugKind,
    created_at: EventTime,
}

/// 渲染线程向调试屏提供的本帧分段耗时输入（微秒）。
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::render_thread) struct SceneDebugTimingInputs {
    pub layout_us: u64,
    pub prep_us: u64,
    pub acquire_us: u64,
    pub render_cpu_us: u64,
    pub chrome_us: u64,
}

/// 最近一次真实 Scene IR 帧的调试摘要（在纯淡出帧期间保持稳定，不被覆盖）。
#[derive(Clone, Debug, Default)]
pub(in crate::render_thread) struct SceneDebugFrameSummary {
    pub real_frame_seq: u64,
    pub presentation_id: u64,
    pub reasons: String,
    pub damaged_rows: u32,
    pub cache_miss_rows: u32,
    pub shifted_rows: u32,
    pub reused_rows: u32,
    pub total_rows: u32,
    pub gpu_compiled_rows: u32,
    pub gpu_total_rows: u32,
    pub draw_calls: u32,
    pub layout_us: u64,
    pub prep_us: u64,
    pub acquire_us: u64,
    pub render_cpu_us: u64,
    pub compile_us: u64,
    pub pack_upload_us: u64,
    pub encode_submit_us: u64,
    pub chrome_us: u64,
    pub present_us: u64,
}

/// 挂在单顶层窗口 `OverlayState` 上的 Scene IR 调试屏状态。
#[derive(Default)]
pub(crate) struct SceneDebugOverlayState {
    flashes: Vec<ActiveFlash>,
    last_recorded_scene_generation: Option<u64>,
    last_summary: Option<SceneDebugFrameSummary>,
    real_frame_count: u64,
    /// 上一帧真实 `queue.present` 耗时（微秒），供当前帧 HUD 在 present 前补齐展示。
    last_present_us: u64,
    /// 当前帧累计 Chrome + frame_post 耗时（微秒，帧首清零）。
    pub(in crate::render_thread) current_frame_chrome_us: u64,
}

/// 判断本帧是否仅由调试屏淡出动画驱动（无真实编辑器/光标/系统重绘）。
#[inline]
pub(in crate::render_thread) fn is_debug_decay_only(reasons: DemandReasonSet) -> bool {
    reasons == DemandReasonSet::only(DemandReason::DebugOverlay)
}

/// 将 `DemandReasonSet` 格式化为紧凑逗号分隔标签（供日志与 HUD 展示）。
pub(in crate::render_thread) fn format_reasons(reasons: DemandReasonSet) -> String {
    let mut out = String::new();
    for reason in reasons.iter() {
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str(reason.name());
    }
    if out.is_empty() {
        out.push('-');
    }
    out
}

fn intersect_rect(a: Rect, b: Rect) -> Option<Rect> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(Rect::new(x0, y0, x1 - x0, y1 - y0))
}

fn visible_row_rect(row: &RowSceneNode, scroll_y: f32, window_clip: Rect) -> Option<Rect> {
    let mut rect = row.bounds;
    rect.y += scroll_y;
    if let Some(clip) = row.clip_rect {
        rect = intersect_rect(rect, clip)?;
    }
    intersect_rect(rect, window_clip)
}

fn same_flash_box(a: Rect, b: Rect) -> bool {
    (a.x - b.x).abs() < 0.5
        && (a.y - b.y).abs() < 0.5
        && (a.width - b.width).abs() < 0.5
        && (a.height - b.height).abs() < 0.5
}

fn active_cursor_rect(scene: &FrameScene, animated_cursor: Option<AnimatedCursor>) -> Option<Rect> {
    let cursor = scene.cursors.iter().find(|c| c.active).or_else(|| scene.cursors.first())?;
    let (x, y, w, h) = if cursor.active
        && let Some(anim) = animated_cursor
        && anim.window_id == cursor.window_id
    {
        (anim.x, anim.y, anim.width.max(1.0), anim.height.max(1.0))
    } else {
        (cursor.x, cursor.y, cursor.width.max(1.0), cursor.height.max(1.0))
    };
    Some(Rect::new(x, y, w, h))
}

impl SceneDebugOverlayState {
    /// 帧首重置单帧暂存计时。
    #[inline]
    pub(in crate::render_thread) fn begin_frame(&mut self) {
        self.current_frame_chrome_us = 0;
    }

    /// 累加本帧 Chrome / 覆盖层 / frame_post 耗时（微秒）。
    #[inline]
    pub(in crate::render_thread) fn add_chrome_us(&mut self, us: u64) {
        self.current_frame_chrome_us = self.current_frame_chrome_us.saturating_add(us);
    }

    /// 回写刚完成的真实 `queue.present` 耗时（微秒）。
    #[inline]
    pub(in crate::render_thread) fn set_last_present_us(&mut self, us: u64) {
        self.last_present_us = us;
    }

    /// 判断给定 `scene_generation` 是否尚未录入调试屏（用于按需在首次真实上屏时计算场景行差分）。
    #[inline]
    pub(in crate::render_thread) fn is_new_scene_generation(&self, scene_generation: u64) -> bool {
        self.last_recorded_scene_generation != Some(scene_generation)
    }

    /// 是否仍有未完全淡出的高亮块（用于 `lifecycle.rs` 决定是否继续请求 `DebugOverlay` 淡出帧）。
    pub(in crate::render_thread) fn has_active_flashes(
        &self,
        now: EventTime,
        cfg: RenderDebugConfig,
    ) -> bool {
        if !cfg.show_damage || cfg.fade_duration_ms == 0 {
            return false;
        }
        let lifetime = Duration::from_millis(u64::from(cfg.fade_duration_ms));
        self.flashes
            .iter()
            .any(|f| now.saturating_since(f.created_at) < lifetime)
    }

    fn push_flash(&mut self, bounds: Rect, kind: SceneDebugKind, now: EventTime) {
        if !bounds.x.is_finite()
            || !bounds.y.is_finite()
            || !bounds.width.is_finite()
            || !bounds.height.is_finite()
            || bounds.width <= 0.0
            || bounds.height <= 0.0
        {
            return;
        }
        // 同位置同类型高亮直接刷新时间戳，避免高频打字把半透明红块叠成实心遮字
        if let Some(existing) = self
            .flashes
            .iter_mut()
            .find(|f| f.kind == kind && same_flash_box(f.bounds, bounds))
        {
            existing.bounds = bounds;
            existing.created_at = now;
            return;
        }
        if self.flashes.len() >= MAX_ACTIVE_FLASHES {
            self.flashes.remove(0);
        }
        self.flashes.push(ActiveFlash {
            bounds,
            kind,
            created_at: now,
        });
    }

    /// 在一次 Scene IR 渲染完成后记录本帧 damage、缓存未命中与分段耗时摘要。
    #[allow(clippy::too_many_arguments)]
    pub(in crate::render_thread) fn record_scene_frame(
        &mut self,
        cfg: RenderDebugConfig,
        now: EventTime,
        scene_generation: u64,
        reasons: DemandReasonSet,
        scene: &FrameScene,
        row_damage: Option<&FrameRowDamage>,
        compiled_rows: &[RowSceneId],
        scene_stats: SceneRenderStats,
        animated_cursor: Option<AnimatedCursor>,
        child_frame_rects: &[Rect],
        timing: SceneDebugTimingInputs,
    ) {
        if is_debug_decay_only(reasons) {
            return;
        }

        if cfg.fade_duration_ms == 0 {
            self.flashes.clear();
        }

        self.real_frame_count = self.real_frame_count.saturating_add(1);
        let is_new_gen = self.last_recorded_scene_generation != Some(scene_generation);
        let compiled_set: FxHashSet<RowSceneId> = compiled_rows.iter().copied().collect();

        let mut damaged_rows: u32 = 0;
        let mut cache_miss_rows: u32 = 0;
        let mut shifted_rows: u32 = 0;
        let mut reused_rows: u32 = 0;
        let mut total_rows: u32 = 0;

        let frame_clip = Rect::new(0.0, 0.0, scene.size_px.width.max(1.0), scene.size_px.height.max(1.0));

        if is_new_gen {
            self.last_recorded_scene_generation = Some(scene_generation);

            // 1. 帧级 Chrome 行（菜单栏/Tab-bar）
            for row in &scene.frame_chrome {
                total_rows += 1;
                if compiled_set.contains(&row.id) {
                    damaged_rows += 1;
                    if cfg.show_damage
                        && let Some(rect) = visible_row_rect(row, 0.0, frame_clip)
                    {
                        self.push_flash(rect, SceneDebugKind::Damage, now);
                    }
                } else {
                    reused_rows += 1;
                }
            }

            // 2. 逐窗口正文行与窗口 Chrome 行（交叉核对 Layout RowDamage 与 GPU CompiledRowCache）
            for win in &scene.windows {
                let row_groups: [(&[std::sync::Arc<RowSceneNode>], f32, Rect, bool); 2] = [
                    (&win.body_rows, win.scroll_offset_px.y, win.body_clip, false),
                    (&win.chrome_rows, 0.0, win.outer_bounds, true),
                ];
                for (rows, scroll_y, clip, is_chrome) in row_groups {
                    for (local_idx, row) in rows.iter().enumerate() {
                        total_rows += 1;
                        let gpu_compiled = compiled_set.contains(&row.id);
                        let layout_dmg = row_damage
                            .and_then(|d| d.windows.get(&row.id.window_id.get()))
                            .and_then(|w| {
                                let lookup_idx = if is_chrome
                                    && row.id.row_slot == 0
                                    && win.body_rows.len() + local_idx < w.rows.len()
                                {
                                    win.body_rows.len() + local_idx
                                } else {
                                    row.id.row_slot as usize
                                };
                                w.rows.get(lookup_idx)
                            })
                            .map(|info| info.damage);

                        let kind_opt = match layout_dmg {
                            Some(RowDamage::New) => {
                                damaged_rows += 1;
                                Some(SceneDebugKind::Damage)
                            }
                            Some(RowDamage::ReusedShifted { .. }) => {
                                if gpu_compiled {
                                    cache_miss_rows += 1;
                                    Some(SceneDebugKind::CacheMiss)
                                } else {
                                    shifted_rows += 1;
                                    Some(SceneDebugKind::Shifted)
                                }
                            }
                            Some(RowDamage::Reused) => {
                                if gpu_compiled {
                                    cache_miss_rows += 1;
                                    Some(SceneDebugKind::CacheMiss)
                                } else {
                                    reused_rows += 1;
                                    None
                                }
                            }
                            None => {
                                if gpu_compiled {
                                    damaged_rows += 1;
                                    Some(SceneDebugKind::Damage)
                                } else {
                                    reused_rows += 1;
                                    None
                                }
                            }
                        };

                        if cfg.show_damage
                            && let Some(kind) = kind_opt
                            && let Some(rect) = visible_row_rect(row, scroll_y, clip)
                        {
                            self.push_flash(rect, kind, now);
                        }
                    }
                }
            }
        } else {
            // 同场景代数复绘（光标闪烁/平滑移动/滚动偏移/过渡动画/系统重绘）
            total_rows = scene.frame_chrome.len() as u32
                + scene
                    .windows
                    .iter()
                    .map(|w| (w.body_rows.len() + w.chrome_rows.len()) as u32)
                    .sum::<u32>();

            if !compiled_set.is_empty() {
                for row in &scene.frame_chrome {
                    if compiled_set.contains(&row.id) {
                        cache_miss_rows += 1;
                        if cfg.show_damage
                            && let Some(rect) = visible_row_rect(row, 0.0, frame_clip)
                        {
                            self.push_flash(rect, SceneDebugKind::CacheMiss, now);
                        }
                    }
                }
                for win in &scene.windows {
                    for (rows, scroll_y, clip) in [
                        (&win.body_rows, win.scroll_offset_px.y, win.body_clip),
                        (&win.chrome_rows, 0.0, win.outer_bounds),
                    ] {
                        for row in rows {
                            if compiled_set.contains(&row.id) {
                                cache_miss_rows += 1;
                                if cfg.show_damage
                                    && let Some(rect) = visible_row_rect(row, scroll_y, clip)
                                {
                                    self.push_flash(rect, SceneDebugKind::CacheMiss, now);
                                }
                            }
                        }
                    }
                }
                reused_rows = total_rows.saturating_sub(cache_miss_rows);
            } else {
                reused_rows = total_rows;
                let cursor_only = reasons.contains(DemandReason::CursorAnimation)
                    || reasons.contains(DemandReason::CursorMotion)
                    || reasons.contains(DemandReason::CursorColorCycle);
                let full_redraw = reasons.contains(DemandReason::PlatformRedraw)
                    || reasons.contains(DemandReason::Expose)
                    || reasons.contains(DemandReason::Transition)
                    || reasons.contains(DemandReason::PaneMotion);
                if cfg.show_damage {
                    if cursor_only && !full_redraw {
                        if let Some(rect) = active_cursor_rect(scene, animated_cursor) {
                            self.push_flash(rect, SceneDebugKind::CursorOnly, now);
                        }
                    } else if full_redraw {
                        self.push_flash(frame_clip, SceneDebugKind::Damage, now);
                    }
                }
            }
        }

        if cfg.show_damage {
            for &child_rect in child_frame_rects {
                self.push_flash(child_rect, SceneDebugKind::ChildFrameBox, now);
            }
        }

        self.last_summary = Some(SceneDebugFrameSummary {
            real_frame_seq: self.real_frame_count,
            presentation_id: scene.presentation_id.get(),
            reasons: format_reasons(reasons),
            damaged_rows,
            cache_miss_rows,
            shifted_rows,
            reused_rows,
            total_rows,
            gpu_compiled_rows: scene_stats.compiled_rows,
            gpu_total_rows: scene_stats.total_rows,
            draw_calls: scene_stats.draw_calls,
            layout_us: timing.layout_us,
            prep_us: timing.prep_us,
            acquire_us: timing.acquire_us,
            render_cpu_us: timing.render_cpu_us,
            compile_us: scene_stats.compile_us,
            pack_upload_us: scene_stats.pack_upload_us,
            encode_submit_us: scene_stats.encode_submit_us,
            chrome_us: timing.chrome_us,
            present_us: self.last_present_us,
        });
    }

    /// 裁剪过期高亮并生成当前帧要提交给 GPU 的矩形列表与 HUD 文本行。
    pub(in crate::render_thread) fn collect_draw_list(
        &mut self,
        cfg: RenderDebugConfig,
        now: EventTime,
        scene: &FrameScene,
    ) -> (Vec<SceneDebugRect>, Vec<String>) {
        let mut rects = Vec::new();

        if cfg.show_damage {
            if cfg.fade_duration_ms == 0 {
                for f in &self.flashes {
                    rects.push(SceneDebugRect {
                        bounds: f.bounds,
                        kind: f.kind,
                        intensity: 1.0,
                    });
                }
            } else {
                let fade_ms = cfg.fade_duration_ms as f32;
                let lifetime = Duration::from_millis(u64::from(cfg.fade_duration_ms));
                self.flashes
                    .retain(|f| now.saturating_since(f.created_at) < lifetime);
                for f in &self.flashes {
                    let elapsed_ms = now.saturating_since(f.created_at).as_secs_f32() * 1000.0;
                    let intensity = (1.0 - elapsed_ms / fade_ms).clamp(0.0, 1.0);
                    if intensity > 0.0 {
                        rects.push(SceneDebugRect {
                            bounds: f.bounds,
                            kind: f.kind,
                            intensity,
                        });
                    }
                }
            }
        }

        if cfg.show_boxes {
            for win in &scene.windows {
                rects.push(SceneDebugRect {
                    bounds: win.outer_bounds,
                    kind: SceneDebugKind::WindowBox,
                    intensity: 1.0,
                });
                rects.push(SceneDebugRect {
                    bounds: win.body_clip,
                    kind: SceneDebugKind::BodyClipBox,
                    intensity: 1.0,
                });
            }
        }

        let hud_lines = if cfg.show_hud
            && let Some(s) = &self.last_summary
        {
            vec![
                format!(
                    "[SCENE-IR] #{} pres={} | why: {}",
                    s.real_frame_seq, s.presentation_id, s.reasons
                ),
                format!(
                    "L:{:.2} P:{:.2} R:{:.2}(acq:{:.2} cmp:{:.2} pk:{:.2} enc:{:.2} ch:{:.2}) Pr:{:.2}ms",
                    s.layout_us as f64 / 1000.0,
                    s.prep_us as f64 / 1000.0,
                    s.render_cpu_us as f64 / 1000.0,
                    s.acquire_us as f64 / 1000.0,
                    s.compile_us as f64 / 1000.0,
                    s.pack_upload_us as f64 / 1000.0,
                    s.encode_submit_us as f64 / 1000.0,
                    s.chrome_us as f64 / 1000.0,
                    s.present_us as f64 / 1000.0,
                ),
                format!(
                    "rows dmg:{} miss:{} shf:{} ok:{}/{} | gpu:{}/{} {}dc",
                    s.damaged_rows,
                    s.cache_miss_rows,
                    s.shifted_rows,
                    s.reused_rows,
                    s.total_rows,
                    s.gpu_compiled_rows,
                    s.gpu_total_rows,
                    s.draw_calls,
                ),
                "RED=dmg MAG=miss ORG=shift CYN=cur".to_string(),
            ]
        } else {
            Vec::new()
        };

        (rects, hud_lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neomacs_display_protocol::frame_chrome::PresentationId;
    use neomacs_display_protocol::frame_glyphs::{
        CursorStyle, DisplaySlotId, GlyphRowRole, WindowCursor,
    };
    use neomacs_display_protocol::glyph_matrix::Px;
    use neomacs_display_protocol::scene_ir::{
        ActiveDynamicSurfaces, FrameSceneResources, RowPrimitives, SceneBuildStats, WindowSceneNode,
    };
    use neomacs_display_protocol::types::{
        Color, DisplayFrameId, DisplayWindowId, Point, Size,
    };
    use neomacs_renderer_wgpu::{RowDamageInfo, WindowRowDamage};
    use std::collections::HashMap;
    use std::sync::Arc;

    fn make_test_scene(pres: u64, row_count: u32) -> FrameScene {
        let win_id = DisplayWindowId::new(1);
        let body_clip = Rect::new(0.0, 0.0, 400.0, 300.0);
        let body_rows = (0..row_count)
            .map(|r| {
                Arc::new(RowSceneNode {
                    id: RowSceneId {
                        window_id: win_id,
                        role: GlyphRowRole::Text,
                        row_slot: r,
                    },
                    content_hash: u64::from(r) + 1,
                    bounds: Rect::new(0.0, r as f32 * 20.0, 400.0, 20.0),
                    clip_rect: Some(body_clip),
                    primitives: RowPrimitives::default(),
                })
            })
            .collect();

        FrameScene {
            presentation_id: PresentationId::new(pres),
            frame_id: DisplayFrameId::new(1),
            size_px: Size::new(400.0, 300.0),
            char_width: 8.0,
            char_height: 20.0,
            font_pixel_size: 14.0,
            background: Color::BLACK,
            background_alpha: 1.0,
            font_catalog_generation: Default::default(),
            desktop_font_render_options: None,
            resources: Arc::new(FrameSceneResources {
                faces: Default::default(),
                fonts: Default::default(),
                char_fonts: Default::default(),
                shaped_clusters: Default::default(),
                fringe_bitmaps: Default::default(),
            }),
            background_quads: Vec::new(),
            frame_chrome: Vec::new(),
            windows: vec![WindowSceneNode {
                window_id: win_id,
                outer_bounds: body_clip,
                body_clip,
                scroll_offset_px: Point::ZERO,
                is_selected: true,
                body_rows,
                chrome_rows: Vec::new(),
                native_views: Vec::new(),
                layer_effect: None,
            }],
            frame_borders: Vec::new(),
            scroll_bars: Vec::new(),
            cursors: vec![WindowCursor {
                window_id: win_id,
                slot_id: DisplaySlotId {
                    window_id: win_id,
                    row: 0,
                    col: 0,
                },
                x: 16.0,
                y: 20.0,
                width: 8.0,
                height: 20.0,
                ascent: 15.0,
                style: CursorStyle::FilledBox,
                color: Color::WHITE,
                cursor_fg: Color::BLACK,
                active: true,
                clip_window_id: None,
            }],
            active_dynamic_surfaces: ActiveDynamicSurfaces::default(),
            build_stats: SceneBuildStats::default(),
            input_checkpoint: Vec::new(),
        }
    }

    #[test]
    fn classifies_damage_miss_shifted_and_skips_decay_frames() {
        let cfg = RenderDebugConfig::parse("updates,hud,fade=300");
        let t0 = neomacs_display_protocol::frame_time::observe_platform_now();
        let scene = make_test_scene(10, 4);
        let win_id = DisplayWindowId::new(1);

        let mut windows = HashMap::new();
        windows.insert(
            1,
            WindowRowDamage {
                rows: vec![
                    RowDamageInfo { damage: RowDamage::New, row_hash: 1 },
                    RowDamageInfo { damage: RowDamage::Reused, row_hash: 2 },
                    RowDamageInfo {
                        damage: RowDamage::ReusedShifted { dvpos: Px(20.0) },
                        row_hash: 3,
                    },
                    RowDamageInfo { damage: RowDamage::Reused, row_hash: 4 },
                ],
            },
        );
        let damage = FrameRowDamage { windows };

        // Row 0 is New+compiled (Damage/RED), Row 1 is Reused+compiled (CacheMiss/MAGENTA),
        // Row 2 is ReusedShifted+cached (Shifted/ORANGE), Row 3 is Reused+cached (clean).
        let compiled = [
            RowSceneId { window_id: win_id, role: GlyphRowRole::Text, row_slot: 0 },
            RowSceneId { window_id: win_id, role: GlyphRowRole::Text, row_slot: 1 },
        ];
        let stats = SceneRenderStats {
            total_rows: 4,
            cached_rows: 2,
            compiled_rows: 2,
            draw_calls: 3,
            compile_us: 120,
            pack_upload_us: 80,
            encode_submit_us: 90,
            ..Default::default()
        };

        let mut state = SceneDebugOverlayState::default();
        state.record_scene_frame(
            cfg,
            t0,
            1,
            DemandReasonSet::only(DemandReason::Redisplay),
            &scene,
            Some(&damage),
            &compiled,
            stats,
            None,
            &[],
            SceneDebugTimingInputs {
                layout_us: 500,
                prep_us: 150,
                acquire_us: 30,
                render_cpu_us: 320,
                chrome_us: 30,
            },
        );

        let (rects, hud) = state.collect_draw_list(cfg, t0, &scene);
        assert_eq!(rects.len(), 3);
        assert_eq!(rects[0].kind, SceneDebugKind::Damage);
        assert_eq!(rects[1].kind, SceneDebugKind::CacheMiss);
        assert_eq!(rects[2].kind, SceneDebugKind::Shifted);
        assert_eq!(hud.len(), 4);
        assert!(hud[0].contains("pres=10"));
        assert!(hud[2].contains("dmg:1 miss:1 shf:1 ok:1/4"));

        // 衰减帧（仅 DebugOverlay 原因）不应录入新 damage，且强度按时间线性下降
        let t_mid = t0.plus(Duration::from_millis(150));
        state.record_scene_frame(
            cfg,
            t_mid,
            1,
            DemandReasonSet::only(DemandReason::DebugOverlay),
            &scene,
            Some(&damage),
            &compiled,
            stats,
            None,
            &[],
            SceneDebugTimingInputs::default(),
        );
        assert!(state.has_active_flashes(t_mid, cfg));
        let (rects_mid, hud_mid) = state.collect_draw_list(cfg, t_mid, &scene);
        assert_eq!(rects_mid.len(), 3);
        assert!((rects_mid[0].intensity - 0.5).abs() < 0.02);
        assert!(hud_mid[0].contains("why: redisplay"));

        // 超出淡出时长后自动清空且不再请求新帧
        let t_end = t0.plus(Duration::from_millis(350));
        assert!(!state.has_active_flashes(t_end, cfg));
        let (rects_end, _) = state.collect_draw_list(cfg, t_end, &scene);
        assert!(rects_end.is_empty());
    }

    #[test]
    fn same_generation_cursor_blink_highlights_only_cursor() {
        let cfg = RenderDebugConfig::parse("updates,fade=300");
        let t0 = neomacs_display_protocol::frame_time::observe_platform_now();
        let scene = make_test_scene(11, 2);

        let mut windows = HashMap::new();
        windows.insert(
            1,
            WindowRowDamage {
                rows: vec![
                    RowDamageInfo { damage: RowDamage::New, row_hash: 1 },
                    RowDamageInfo { damage: RowDamage::Reused, row_hash: 2 },
                ],
            },
        );
        let damage = FrameRowDamage { windows };

        let mut state = SceneDebugOverlayState::default();
        state.record_scene_frame(
            cfg,
            t0,
            7,
            DemandReasonSet::only(DemandReason::Redisplay),
            &scene,
            Some(&damage),
            &[],
            SceneRenderStats::default(),
            None,
            &[],
            SceneDebugTimingInputs::default(),
        );
        // 等淡出结束后触发同 generation 的光标闪烁（0 编译行）
        let t_blink = t0.plus(Duration::from_millis(500));
        let _ = state.collect_draw_list(cfg, t_blink, &scene);

        state.record_scene_frame(
            cfg,
            t_blink,
            7,
            DemandReasonSet::only(DemandReason::CursorAnimation),
            &scene,
            Some(&damage),
            &[],
            SceneRenderStats::default(),
            None,
            &[],
            SceneDebugTimingInputs::default(),
        );
        let (rects, _) = state.collect_draw_list(cfg, t_blink, &scene);
        assert_eq!(rects.len(), 1);
        assert_eq!(rects[0].kind, SceneDebugKind::CursorOnly);
        assert_eq!(rects[0].bounds, Rect::new(16.0, 20.0, 8.0, 20.0));
    }
}
