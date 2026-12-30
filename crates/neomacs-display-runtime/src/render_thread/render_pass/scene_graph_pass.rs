//! 15 节点 Compositional Scene Graph 统一单 Encoder 渲染通道。
//!
//! 将 Root `FrameScene`、背景渐变、`idle_dim`、全部活跃与淡出中的 Child Frame
//! （`corfu` / `pyim` / `posframe`）组装进同一棵扁平 Arena [`SceneGraph`]，
//! 并通过单个 `wgpu::CommandEncoder` 直画至目标视图（无 `frame_post` 时直接画 Swapchain），
//! 彻底绕过旧的 `composition_ring`、`retained_static`、`retained_scroll` 与多 Pass 子帧提交。

use super::{FrameDrawInputs, NativeDrawContext, RenderPassTiming, chrome, scene_debug};
use crate::render_thread::frame_sched::{Damage, DemandReasonSet, LayerMask, RenderWork};
use crate::render_thread::frame_stats;
use crate::render_thread::frame_windows::GuiFrameRenderState;
use crate::render_thread::state::ChildFrameStyle;
use neomacs_display_protocol::scene_graph::{
    ChildFrameCompositeSpec, SceneGraph, SceneGraphBuilder, Volatility,
};
use neomacs_display_protocol::scene_ir::FrameScene;
use neomacs_display_protocol::types::{Color, Point, Rect};
use neomacs_renderer_wgpu::WgpuRenderer;
use std::sync::Arc;

/// 构造统一 `SceneGraph` 时顺带采样出的子帧生命周期动画状态（渲染完成后回写）。
struct ChildFrameMotionOutcome {
    animation_active: bool,
    finished_animations: Vec<u64>,
    drift_drawn: Vec<(u64, f32, f32, f32)>,
    drift_finished: bool,
    crossfade_finished: bool,
}

fn child_font_environment_matches(
    child: &crate::core::frame_glyphs::FrameGlyphBuffer,
    root: &crate::core::frame_glyphs::FrameGlyphBuffer,
) -> bool {
    child.font_catalog_generation == root.font_catalog_generation
        && child.desktop_font_render_options == root.desktop_font_render_options
}

fn build_unified_scene_graph(
    root_scene: &FrameScene,
    frame: &crate::core::frame_glyphs::FrameGlyphBuffer,
    render: &mut GuiFrameRenderState,
    sample: neomacs_display_protocol::frame_time::FrameSample,
    bg_gradient: Option<((f32, f32, f32), (f32, f32, f32))>,
    child_frame_style: &ChildFrameStyle,
    cursor_visible: bool,
    scale_factor: f32,
) -> (SceneGraph, ChildFrameMotionOutcome) {
    let mut builder = SceneGraphBuilder::with_allocator(&mut render.compositor.transform_allocator);
    let frame_rect = Rect::new(0.0, 0.0, root_scene.size_px.width, root_scene.size_px.height);
    let mut top_nodes = Vec::with_capacity(1 + render.compositor.child_frames.frames.len());

    let grad_colors = bg_gradient.map(|((tr, tg, tb), (br, bg, bb))| {
        (Color::new(tr, tg, tb, 1.0), Color::new(br, bg, bb, 1.0))
    });
    let idle_dim = render.overlays.idle_dim.current_alpha;
    let root_node = builder.emit_frame_scene_subtree(
        root_scene,
        grad_colors,
        idle_dim,
        cursor_visible,
    );
    top_nodes.push(root_node);

    let mut outcome = ChildFrameMotionOutcome {
        animation_active: false,
        finished_animations: Vec::new(),
        drift_drawn: Vec::new(),
        drift_finished: false,
        crossfade_finished: false,
    };

    let merged = render.compositor.child_frames.merged_render_order();
    for (child_id, dying) in merged {
        let (child_scene, child_frame_buf, base_x, base_y, clip_in_root, alpha, offset_y, scale) =
            if dying {
                let Some(dying_entry) = render.compositor.child_frames.dying_entry(child_id) else {
                    continue;
                };
                let Some(ref child_scene) = dying_entry.entry.scene else {
                    continue;
                };
                if !child_font_environment_matches(&dying_entry.entry.frame, frame) {
                    continue;
                }
                let progress = dying_entry.animation.motion.sample(sample);
                if progress.finished {
                    continue;
                }
                outcome.animation_active = true;
                let alpha = 1.0 - progress.content_mix.get();
                if alpha <= 0.0 {
                    continue;
                }
                let offset_y = dying_entry.animation.slide_pixels * progress.progress;
                let scale = 1.0 - (1.0 - dying_entry.animation.scale_from) * progress.progress;
                let neomacs_display_protocol::PresentedClip::Rect(clip_in_root) =
                    dying_entry.entry.clip_in_root
                else {
                    continue;
                };
                (
                    child_scene,
                    &dying_entry.entry.frame,
                    dying_entry.entry.abs_x,
                    dying_entry.entry.abs_y,
                    clip_in_root,
                    alpha * dying_entry.entry.applied_frame_alpha,
                    offset_y,
                    scale,
                )
            } else {
                let Some(child_entry) = render.compositor.child_frames.frames.get(&child_id) else {
                    continue;
                };
                let Some(ref child_scene) = child_entry.scene else {
                    continue;
                };
                if !child_font_environment_matches(&child_entry.frame, frame) {
                    continue;
                }
                let (alpha, offset_y, scale, finished) = child_entry
                    .animation
                    .as_ref()
                    .map_or((1.0, 0.0, 1.0, true), |animation| {
                        let progress = animation.motion.sample(sample);
                        if progress.finished {
                            (1.0, 0.0, 1.0, true)
                        } else {
                            outcome.animation_active = true;
                            let scale = if animation.closing {
                                1.0 - (1.0 - animation.scale_from) * progress.progress
                            } else {
                                animation.scale_from
                                    + (1.0 - animation.scale_from) * progress.progress
                            };
                            if animation.closing {
                                (
                                    1.0 - progress.content_mix.get(),
                                    animation.slide_pixels * progress.progress,
                                    scale,
                                    false,
                                )
                            } else {
                                (
                                    progress.content_mix.get(),
                                    animation.slide_pixels * (1.0 - progress.progress),
                                    scale,
                                    false,
                                )
                            }
                        }
                    });
                if finished && child_entry.animation.is_some() {
                    outcome.finished_animations.push(child_id);
                }
                if let Some(crossfade) = child_entry.crossfade.as_ref()
                    && crossfade.motion.sample(sample).finished
                {
                    outcome.crossfade_finished = true;
                }
                let mut drawn_x = child_entry.abs_x;
                let mut drawn_y = child_entry.abs_y;
                if let Some(drift) = child_entry.drift.as_ref() {
                    let progress = drift.motion.sample(sample);
                    if progress.finished {
                        outcome.drift_finished = true;
                    } else {
                        outcome.animation_active = true;
                        drawn_x = drift.from_x + (drawn_x - drift.from_x) * progress.progress;
                        drawn_y = drift.from_y + (drawn_y - drift.from_y) * progress.progress;
                        outcome
                            .drift_drawn
                            .push((child_id, drawn_x, drawn_y, progress.rate));
                    }
                }
                let effective_alpha = alpha * child_entry.applied_frame_alpha;
                if effective_alpha <= 0.0 {
                    continue;
                }
                let neomacs_display_protocol::PresentedClip::Rect(clip_in_root) =
                    child_entry.clip_in_root
                else {
                    continue;
                };
                (
                    child_scene,
                    &child_entry.frame,
                    drawn_x,
                    drawn_y,
                    clip_in_root,
                    effective_alpha,
                    offset_y,
                    scale,
                )
            };

        let clip_rect = Rect::new(
            clip_in_root.x(),
            clip_in_root.y(),
            clip_in_root.width(),
            clip_in_root.height(),
        );
        let shadow_blur_px = if child_frame_style.shadow_enabled && child_frame_style.shadow_layers > 0
        {
            (child_frame_style.shadow_layers as f32 * 2.5).clamp(2.0, 24.0)
        } else {
            0.0
        };
        let shadow_color = Color::new(0.0, 0.0, 0.0, child_frame_style.shadow_opacity.clamp(0.0, 1.0));
        let border_w = child_frame_buf.border_width;
        let border_color = child_frame_buf.border_color;
        let child_node = builder.emit_child_frame(ChildFrameCompositeSpec {
            child_id,
            scene: child_scene,
            abs_origin: Point::new(base_x, base_y + offset_y),
            clip_in_root: clip_rect,
            scale,
            opacity: alpha,
            corner_radius: child_frame_style.corner_radius.max(0.0),
            border_width: border_w,
            border_color,
            shadow_color,
            shadow_blur_px,
            shadow_offset: Point::new(
                child_frame_style.shadow_offset,
                child_frame_style.shadow_offset,
            ),
            backdrop_blur_px: 0.0,
            cursor_visible,
        });
        top_nodes.push(child_node);
    }

    let graph_root = builder.group(frame_rect, &top_nodes, Volatility::Static);
    let graph = builder.finish_with_scale(
        root_scene,
        graph_root,
        render.compositor.current_scene_generation,
        scale_factor,
    );
    (graph, outcome)
}

/// 统一 15 节点 `SceneGraph` 单 Encoder 渲染执行主入口。
#[allow(clippy::too_many_arguments)]
pub(super) fn render_unified_scene_graph(
    renderer: &mut WgpuRenderer,
    native_draw: NativeDrawContext<'_>,
    render: &mut GuiFrameRenderState,
    composition_view: &wgpu::TextureView,
    surface_view: &wgpu::TextureView,
    frame: &crate::core::frame_glyphs::FrameGlyphBuffer,
    inputs: &FrameDrawInputs<'_>,
    cursor_visible: bool,
    frame_post_active: bool,
    mouse_pos: (f32, f32),
    frame_reasons: DemandReasonSet,
    acquire_us: u64,
    render_pass_t0: Option<std::time::Instant>,
    timing_on: bool,
) -> RenderPassTiming {
    render.begin_presentable_render(RenderWork::RepaintLayers {
        layers: LayerMask::all(),
        damage: Damage::FullLayer,
    });
    frame_stats::count(&frame_stats::ROOT_GLYPH_PASSES);

    let Some(root_scene): Option<Arc<FrameScene>> = render.compositor.current_scene.clone() else {
        chrome::render_window_chrome_only(
            renderer,
            native_draw,
            render,
            composition_view,
            frame,
            inputs.toolbar,
        );
        return RenderPassTiming {
            used_scene_ir: true,
            acquire_us,
            ..Default::default()
        };
    };
    let sample = renderer.frame_sample();

    let (graph, outcome) = build_unified_scene_graph(
        &root_scene,
        frame,
        render,
        sample,
        inputs.bg_gradient,
        inputs.child_frame_style,
        cursor_visible,
        renderer.scale_factor(),
    );

    // 单一 CommandEncoder 录制整棵 SceneGraph（含主帧 + 所有 ChildFrame + 局部离屏 Opacity/Filter）
    let mut encoder = renderer
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Neomacs Unified SceneGraph Encoder"),
        });

    let scene_stats = if let Some(atlas) = render.compositor.glyph_atlas.as_mut() {
        renderer.encode_scene_graph(
            &mut encoder,
            composition_view,
            &graph,
            atlas,
            inputs.present_mapping,
            cursor_visible,
            inputs.root_animated_cursor,
            true,
        )
    } else {
        Default::default()
    };

    // 采样真实主渲染指标（在录制任何调试 HUD 前采样，避免观察者效应）
    let (atlas_misses, atlas_raster_us, atlas_upload_us, atlas_upload_calls) = if timing_on {
        render
            .compositor
            .glyph_atlas
            .as_ref()
            .map(|atlas| atlas.frame_timing_stats())
            .unwrap_or((0, 0, 0, 0))
    } else {
        (0, 0, 0, 0)
    };

    let dbg_cfg = neomacs_display_protocol::render_debug::config();
    let debug_enabled = dbg_cfg.overlay_enabled();
    let mut debug_overlay_us: u64 = 0;

    // 若未开启 frame_post 且开启了调试屏，直接把调试屏录制进同一个 CommandEncoder，整帧严格 1 次 submit！
    if !frame_post_active && debug_enabled {
        let debug_t0 = std::time::Instant::now();
        let (debug_rects, hud_lines, hud_top_offset) = collect_debug_overlay(
            renderer,
            render,
            frame,
            &root_scene,
            frame_reasons,
            scene_stats,
            inputs.root_animated_cursor,
            acquire_us,
            render_pass_t0,
            dbg_cfg,
        );
        renderer.encode_scene_debug_overlay(
            &mut encoder,
            surface_view,
            &debug_rects,
            &hud_lines,
            hud_top_offset,
            render.compositor.glyph_atlas.as_mut(),
            native_draw.content_size.0,
            native_draw.content_size.1,
        );
        debug_overlay_us = debug_t0.elapsed().as_micros() as u64;
    }

    renderer.submit_encoder(encoder);

    // 回写子帧生命周期动画与漂移状态
    for (child_id, drawn_x, drawn_y, rate) in outcome.drift_drawn {
        render
            .compositor
            .child_frames
            .record_drift_drawn(child_id, drawn_x, drawn_y, rate);
    }
    for child_id in outcome.finished_animations {
        render
            .compositor
            .child_frames
            .clear_finished_animation(child_id);
    }
    let pruned_dying = render.compositor.child_frames.prune_dying(sample);
    let pruned_drifts = render.compositor.child_frames.clear_finished_drifts(sample);
    let pruned_crossfades = render.compositor.child_frames.prune_crossfades(sample);
    if outcome.animation_active
        || outcome.drift_finished
        || outcome.crossfade_finished
        || pruned_dying
        || pruned_drifts
        || pruned_crossfades
    {
        if pruned_dying || pruned_drifts || pruned_crossfades {
            render.compositor.current_scene_generation =
                crate::render_thread::frame_state::next_scene_generation();
            // 子帧动画收尾不代表父帧重排，同步清空父帧旧行脏区，防止调试屏假阳性重放。
            render.compositor.current_row_damage = None;
        }
        render.mark_dirty();
    }

    // 仅在窗口配置了自绘标题栏/菜单栏/工具栏/圆角遮罩或瞬态覆盖层（IME/Popup/Tooltip/FPS）时按需叠加
    chrome::render_window_chrome_only(
        renderer,
        native_draw,
        render,
        composition_view,
        frame,
        inputs.toolbar,
    );

    if frame_post_active {
        let post_t0 = timing_on.then(std::time::Instant::now);
        renderer.frame_post_to_view(
            composition_view,
            surface_view,
            native_draw.content_size.0,
            native_draw.content_size.1,
            mouse_pos,
        );
        if let Some(t0) = post_t0 {
            render
                .overlays
                .scene_debug
                .add_chrome_us(t0.elapsed().as_micros() as u64);
        }
        if debug_enabled {
            let debug_t0 = std::time::Instant::now();
            let (debug_rects, hud_lines, hud_top_offset) = collect_debug_overlay(
                renderer,
                render,
                frame,
                &root_scene,
                frame_reasons,
                scene_stats,
                inputs.root_animated_cursor,
                acquire_us,
                render_pass_t0,
                dbg_cfg,
            );
            renderer.render_scene_debug_overlay(
                surface_view,
                &debug_rects,
                &hud_lines,
                hud_top_offset,
                render.compositor.glyph_atlas.as_mut(),
                native_draw.content_size.0,
                native_draw.content_size.1,
            );
            debug_overlay_us = debug_t0.elapsed().as_micros() as u64;
        }
    }

    RenderPassTiming {
        used_scene_ir: true,
        acquire_us,
        compile_us: scene_stats.compile_us,
        pack_upload_us: scene_stats.pack_upload_us,
        encode_submit_us: scene_stats.encode_submit_us,
        chrome_us: render.overlays.scene_debug.current_frame_chrome_us,
        debug_overlay_us,
        atlas_misses,
        atlas_raster_us,
        atlas_upload_us,
        atlas_upload_calls,
        scene_compiled_rows: scene_stats.compiled_rows,
        scene_cached_rows: scene_stats.cached_rows,
        draw_calls: scene_stats.draw_calls,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_debug_overlay(
    renderer: &WgpuRenderer,
    render: &mut GuiFrameRenderState,
    frame: &crate::core::frame_glyphs::FrameGlyphBuffer,
    scene: &FrameScene,
    frame_reasons: DemandReasonSet,
    scene_stats: neomacs_renderer_wgpu::scene_renderer::SceneRenderStats,
    root_animated_cursor: Option<crate::core::types::AnimatedCursor>,
    acquire_us: u64,
    render_pass_t0: Option<std::time::Instant>,
    dbg_cfg: neomacs_display_protocol::render_debug::RenderDebugConfig,
) -> (
    Vec<neomacs_renderer_wgpu::scene_debug::SceneDebugRect>,
    Vec<String>,
    f32,
) {
    let chrome_us = render.overlays.scene_debug.current_frame_chrome_us;
    let render_cpu_us = render_pass_t0
        .map_or(0, |t0| t0.elapsed().as_micros() as u64)
        .saturating_sub(acquire_us);
    let pre = neomacs_display_protocol::slow_frame_trace::peek_pre_render(frame.presentation_id);
    let child_rects: Vec<Rect> = render
        .compositor
        .child_frames
        .frames
        .values()
        .map(|entry| Rect::new(entry.abs_x, entry.abs_y, entry.frame.width, entry.frame.height))
        .collect();
    let now = renderer.frame_sample().frame_time();
    if !scene_debug::is_debug_decay_only(frame_reasons)
        && render
            .overlays
            .scene_debug
            .is_new_scene_generation(render.compositor.current_scene_generation)
    {
        if render.compositor.current_row_damage.is_none() {
            // 直出 `FrameScene` 严格在真正上屏时相对“上一实际渲染帧”计算逐行 New/Reused/ReusedShifted，
            // 避免后台准备线程合批/跳过中间帧时拿未上屏帧当基线导致真实脏行与平移行被吞。
            render.compositor.current_row_damage =
                Some(render.compositor.scene_damage_tracker.diff_scene(scene));
        } else {
            // 旧路径已提供 `FrameRowDamage` 时同步推进基线，避免子帧动画收尾清空脏区后误判首帧全脏。
            let _ = render.compositor.scene_damage_tracker.diff_scene(scene);
        }
    }
    render.overlays.scene_debug.record_scene_frame(
        dbg_cfg,
        now,
        render.compositor.current_scene_generation,
        frame_reasons,
        scene,
        render.compositor.current_row_damage.as_ref(),
        renderer.last_scene_compiled_rows(),
        scene_stats,
        root_animated_cursor,
        &child_rects,
        scene_debug::SceneDebugTimingInputs {
            layout_us: pre.layout.map_or(0, |l| l.layout_us),
            prep_us: pre.prepare.map_or(0, |p| p.prep_us),
            acquire_us,
            render_cpu_us,
            chrome_us,
        },
    );
    let (debug_rects, hud_lines) =
        render
            .overlays
            .scene_debug
            .collect_draw_list(dbg_cfg, now, scene);
    let hud_top_offset = if render.overlays.fps.enabled { 48.0 } else { 6.0 };
    (debug_rects, hud_lines, hud_top_offset)
}
