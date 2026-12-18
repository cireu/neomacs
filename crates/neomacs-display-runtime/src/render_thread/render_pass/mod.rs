//! 单帧 GPU 渲染主调度（全仓唯一渲染通道：15 节点 Compositional Scene Graph + 单 Encoder 直画）。
//!
//! 流程清晰极简：
//! 1. 准备必要的离屏辅助目标（仅在开启全帧 `frame_post` 或窗口非不透明/有内容边距时申请）；
//! 2. 获取 Swapchain Surface；
//! 3. 调用 [`scene_graph_pass::render_unified_scene_graph`] 将 Root Frame + 全部 Child Frame
//!    （`corfu` / `pyim` / `posframe`）+ 背景渐变 + `idle_dim` + 可选同 Encoder 调试屏
//!    合并录制进单个 `CommandEncoder` 并单次提交；
//! 4. 返回 [`RenderedFrameSurface`] 交由 `present` 提交展示。

#![allow(clippy::type_complexity)]

pub(in crate::render_thread) mod chrome;
mod composition_targets;
mod present;
pub(super) mod scene_debug;
mod scene_graph_pass;
pub(in crate::render_thread) use scene_debug::SceneDebugOverlayState;
pub(in crate::render_thread) mod surface;

use self::surface::FrameRenderFailure;
use super::RenderApp;
use super::frame_sched::DemandReasonSet;
use super::frame_windows::{
    FrameLifecycle, GuiFrameNativeWindowState, GuiFrameRenderState, GuiFrameWindowState,
};
use super::state::{ChildFrameStyle, ToolbarResources};
use crate::core::types::DisplayFrameId;
use neomacs_renderer_wgpu::{SnapshotSize, WgpuRenderer};

/// 单次渲染 pass 内部各子阶段耗时与统计快照（供 `present.rs` 写入分段耗时日志）。
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RenderPassTiming {
    pub used_scene_ir: bool,
    pub acquire_us: u64,
    pub compile_us: u64,
    pub pack_upload_us: u64,
    pub encode_submit_us: u64,
    pub chrome_us: u64,
    pub debug_overlay_us: u64,
    pub atlas_misses: u32,
    pub atlas_raster_us: u64,
    pub atlas_upload_us: u64,
    pub atlas_upload_calls: u32,
    pub scene_compiled_rows: u32,
    pub scene_cached_rows: u32,
    pub draw_calls: u32,
}

struct RenderedFrameSurface {
    output: wgpu::SurfaceTexture,
    frame: crate::core::frame_glyphs::FrameGlyphBuffer,
    projection: Option<neomacs_display_protocol::InteractionProjection>,
    last_presented_frame: neomacs_display_protocol::LastPresentedFrameSummary,
    pass_timing: RenderPassTiming,
}

fn build_last_presented_frame_summary(
    render: &GuiFrameRenderState,
    native: &GuiFrameNativeWindowState,
    frame: &crate::core::frame_glyphs::FrameGlyphBuffer,
    inputs: &FrameDrawInputs<'_>,
    cursor_visible: bool,
    render_path: neomacs_display_protocol::PresentedRenderPath,
    next_frame_seq: u64,
) -> neomacs_display_protocol::LastPresentedFrameSummary {
    let (surface_width, surface_height) = native.content_size();
    let input_scroll_proj = render.compositor.input_scroll.staged_projection();
    let input_scroll_active = render.compositor.input_scroll.active();
    let input_scroll_offset = input_scroll_proj.map_or(0.0, |(_, offset)| offset);
    let active = frame.active_cursor();
    let animated_cursor_rect = active.and_then(|c| match inputs.root_animated_cursor {
        Some(anim) if anim.window_id == c.window_id => {
            Some(neomacs_display_protocol::DisplayDebugRect::from_array([
                anim.x,
                anim.y,
                anim.width,
                anim.height,
            ]))
        }
        _ => None,
    });
    neomacs_display_protocol::LastPresentedFrameSummary {
        presentation_id: frame.presentation_id,
        frame_seq: next_frame_seq,
        render_path,
        scale_factor: native.scale_factor,
        surface_width,
        surface_height,
        logical_width: frame.width,
        logical_height: frame.height,
        has_active_cursor: active.is_some(),
        cursor_visible,
        blink_enabled: render.cursor.blink_enabled,
        inverse_video_active: cursor_visible
            && active.is_some_and(|c| {
                matches!(c.style, neomacs_display_protocol::CursorStyle::FilledBox)
            }),
        is_animating: render.cursor.animating,
        animated_cursor_rect,
        input_scroll_active,
        input_scroll_offset,
    }
}

struct FrameDrawInputs<'a> {
    present_mapping: neomacs_display_protocol::PresentMapping,
    root_animated_cursor: Option<crate::core::types::AnimatedCursor>,
    bg_gradient: Option<((f32, f32, f32), (f32, f32, f32))>,
    child_frame_style: &'a ChildFrameStyle,
    toolbar: &'a ToolbarResources,
}

#[derive(Clone, Copy)]
pub(super) struct NativeDrawContext<'a> {
    pub(super) content_size: (u32, u32),
    pub(super) scale_factor: f64,
    pub(super) chrome: &'a super::state::WindowChrome,
}

impl<'a> NativeDrawContext<'a> {
    pub(super) fn from_native(native: &'a GuiFrameNativeWindowState) -> Self {
        Self {
            content_size: native.content_size(),
            scale_factor: native.scale_factor,
            chrome: &native.chrome,
        }
    }
}

fn composition_surface(
    render: &mut GuiFrameRenderState,
    surface_state: neomacs_display_protocol::SurfaceState,
) -> Result<neomacs_display_protocol::DrawableSurface, FrameRenderFailure> {
    render.set_surface_state(surface_state);
    if matches!(
        surface_state,
        neomacs_display_protocol::SurfaceState::Suspended
    ) {
        return Err(FrameRenderFailure::WindowNotReady);
    }
    render
        .present_mapping()
        .map(|mapping| mapping.surface())
        .ok_or(FrameRenderFailure::AwaitingContent)
}

#[allow(clippy::too_many_arguments)]
fn render_frame_window_contents_to_surface(
    renderer: &mut WgpuRenderer,
    window_state: &mut GuiFrameWindowState,
    bg_gradient: Option<((f32, f32, f32), (f32, f32, f32))>,
    child_frame_style: &ChildFrameStyle,
    _scroll_indicators_enabled: bool,
    toolbar: &ToolbarResources,
    extra_line_spacing: f32,
    extra_letter_spacing: f32,
    _compositor_only_hint: bool,
    frame_reasons: DemandReasonSet,
    render_policy: &crate::render_thread::render_quality::RenderQualityPolicy,
    device_lost: &mut crate::render_thread::device_loss::DeviceLossDetector,
) -> Result<RenderedFrameSurface, FrameRenderFailure> {
    let FrameLifecycle::Active { native, .. } = &window_state.lifecycle else {
        return Err(FrameRenderFailure::WindowNotReady);
    };
    let surface = composition_surface(&mut window_state.render, native.surface_state())?;
    let frame_has_theme_transition = window_state
        .render
        .pending_theme_change()
        .ok_or(FrameRenderFailure::AwaitingContent)?;
    let feature_plan =
        render_policy.plan_frame(frame_has_theme_transition, renderer.has_frame_post());
    let targets = composition_targets::prepare_frame_targets_for_scene(
        renderer,
        &mut window_state.render,
        surface,
        &feature_plan,
    )?;
    render_frame_window_contents_reserved(
        renderer,
        window_state,
        bg_gradient,
        child_frame_style,
        toolbar,
        extra_line_spacing,
        extra_letter_spacing,
        frame_reasons,
        feature_plan,
        device_lost,
        targets.native,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_frame_window_contents_reserved(
    renderer: &mut WgpuRenderer,
    window_state: &mut GuiFrameWindowState,
    bg_gradient: Option<((f32, f32, f32), (f32, f32, f32))>,
    child_frame_style: &ChildFrameStyle,
    toolbar: &ToolbarResources,
    extra_line_spacing: f32,
    extra_letter_spacing: f32,
    frame_reasons: DemandReasonSet,
    feature_plan: crate::render_thread::render_quality::RenderFeaturePlan,
    device_lost: &mut crate::render_thread::device_loss::DeviceLossDetector,
    native_content: Option<neomacs_renderer_wgpu::SnapshotLease>,
) -> Result<RenderedFrameSurface, FrameRenderFailure> {
    let timing_on = neomacs_display_protocol::slow_frame_trace::is_enabled();
    let render_pass_t0 = timing_on.then(std::time::Instant::now);
    let render = &mut window_state.render;
    render.overlays.scene_debug.begin_frame();
    let native = match &mut window_state.lifecycle {
        FrameLifecycle::Active { native, .. } => native,
        _ => return Err(FrameRenderFailure::WindowNotReady),
    };
    let surface_state = native.surface_state();
    render.set_surface_state(surface_state);
    if matches!(
        surface_state,
        neomacs_display_protocol::SurfaceState::Suspended
    ) {
        return Err(FrameRenderFailure::WindowNotReady);
    }
    RenderApp::begin_fps_cpu_span(&mut render.overlays.fps);
    RenderApp::update_fps_counter(&mut render.overlays.fps, renderer.frame_sample());

    let animated_cursor = render.cursor.animated_cursor();
    let root_animated_cursor = animated_cursor.filter(|cursor| {
        cursor.frame_id == DisplayFrameId::new(render.emacs_frame_id)
            && !render.compositor.input_scroll.active()
    });

    let native_mapping = render
        .present_mapping()
        .ok_or(FrameRenderFailure::AwaitingContent)?;
    let content_surface = native_mapping
        .surface()
        .content_surface()
        .ok_or(FrameRenderFailure::WindowNotReady)?;

    let present_mapping = neomacs_display_protocol::PresentMapping::top_left_clip(
        content_surface,
        neomacs_display_protocol::PresentationExtent::new(
            native_mapping.presentation(),
            native_mapping.content_logical_size(),
        ),
    );
    let acquire_t0 = timing_on.then(std::time::Instant::now);
    let surface::AcquiredSurface { output, acquired } =
        surface::acquire_current_texture(&native.surface, device_lost, render.emacs_frame_id)?;
    let acquire_us = acquire_t0.map_or(0, |t0| t0.elapsed().as_micros() as u64);

    let composition = render.sample_pane_layout(
        &acquired,
        renderer.frame_sample(),
        crate::render_thread::frame_compositor::continuity::pane_layout::PixelGrid::new(
            native.scale_factor,
        ),
    );
    let pane_projection = composition.projection.clone();

    let mut frame = render
        .take_current_frame_for_render(&acquired)
        .ok_or(FrameRenderFailure::AwaitingContent)?;
    feature_plan.prepare_frame(&mut frame);
    if extra_line_spacing != 0.0 || extra_letter_spacing != 0.0 {
        RenderApp::apply_extra_spacing(
            &mut frame.glyphs,
            &mut frame.window_cursors,
            extra_line_spacing,
            extra_letter_spacing,
        );
    }

    let native_surface_view = output
        .texture
        .create_view(&wgpu::TextureViewDescriptor::default());
    let surface_view = native_content
        .as_ref()
        .map_or_else(|| native_surface_view.clone(), |lease| lease.view().clone());
    let native_placement = native_content
        .as_ref()
        .map(|content| {
            neomacs_renderer_wgpu::renderer::NativeContentPlacement::new(
                neomacs_renderer_wgpu::renderer::RenderTarget::new(
                    &native_surface_view,
                    native_mapping.surface(),
                ),
                content,
            )
        })
        .transpose()
        .map_err(|error| {
            tracing::error!(?error, "native content placement rejected");
            FrameRenderFailure::WindowNotReady
        })?;

    let surface_size = SnapshotSize::new(native.content_size().0, native.content_size().1);
    let frame_post_src = feature_plan
        .apply_frame_post
        .then(|| {
            surface_size
                .and_then(|size| composition_targets::ensure_frame_post_src(renderer, render, size))
        })
        .flatten();
    let frame_post_active = frame_post_src.is_some();
    let composition_view = frame_post_src.unwrap_or_else(|| surface_view.clone());

    let old_scale_factor = renderer.scale_factor();
    let old_width = renderer.width();
    let old_height = renderer.height();
    renderer.set_scale_factor(native.scale_factor as f32);
    renderer.resize(native.content_size().0, native.content_size().1);
    let cursor_visible = render.cursor.blink_on;
    composition_targets::report_unpooled_gpu_textures(renderer, render);

    let inputs = FrameDrawInputs {
        present_mapping,
        root_animated_cursor,
        bg_gradient,
        child_frame_style,
        toolbar,
    };

    let mouse_pos = render
        .root_frame_point_from_surface(render.mouse_pos.0, render.mouse_pos.1)
        .unwrap_or((-1.0, -1.0));
    let native_draw = NativeDrawContext::from_native(native);

    let pass_timing = scene_graph_pass::render_unified_scene_graph(
        renderer,
        native_draw,
        render,
        &composition_view,
        &surface_view,
        &frame,
        &inputs,
        cursor_visible,
        frame_post_active,
        mouse_pos,
        frame_reasons,
        acquire_us,
        render_pass_t0,
        timing_on,
    );

    render.finish_pointer_paint_render();
    if let Some(placement) = native_placement {
        renderer.place_native_content_with_opacity(
            placement,
            frame.background,
            render.applied_frame_alpha,
        );
    }
    let next_frame_seq = render.presented_frame_seq.wrapping_add(1);
    let last_presented_frame = build_last_presented_frame_summary(
        render,
        native,
        &frame,
        &inputs,
        cursor_visible,
        neomacs_display_protocol::PresentedRenderPath::FullRender,
        next_frame_seq,
    );
    renderer.set_scale_factor(old_scale_factor);
    renderer.resize(old_width, old_height);
    Ok(RenderedFrameSurface {
        output,
        frame,
        projection: pane_projection,
        last_presented_frame,
        pass_timing,
    })
}
