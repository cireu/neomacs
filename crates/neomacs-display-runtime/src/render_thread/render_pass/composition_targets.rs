//! 帧级离屏辅助纹理（仅按需服务 `native_content` 与 `frame_post` 后处理）及 GPU 预算上报。
//!
//! 旧的全屏 `retained_static`、`retained_scroll`、`composition_ring` 与子帧全屏离屏预留均已剥离，
//! 重叠半透明与滤镜子树改由 `SceneGraph` 渲染器内部的 `LocalOffscreenPool` 按局部包围盒按需分配。

use crate::render_thread::frame_stats;
use crate::render_thread::frame_windows::GuiFrameRenderState;
use neomacs_renderer_wgpu::{
    BudgetExceeded, GpuBudgetOwner, SnapshotLease, SnapshotSize, UnpooledTexture, WgpuGlyphAtlas,
    WgpuRenderer,
};

fn native_content_required(
    render: &GuiFrameRenderState,
    surface: neomacs_display_protocol::DrawableSurface,
) -> bool {
    surface.content_insets() != Default::default()
        || render.applied_frame_alpha != 1.0
        || render
            .compositor
            .current_frame
            .as_ref()
            .is_some_and(|frame| frame.background_alpha != 1.0)
}

/// 当窗口存在透明或非零内容边距时，申请一张原生内容转换目标纹理。
pub(super) fn native_content_target(
    renderer: &mut WgpuRenderer,
    render: &mut GuiFrameRenderState,
    surface: neomacs_display_protocol::DrawableSurface,
) -> Result<Option<SnapshotLease>, super::surface::FrameRenderFailure> {
    if !native_content_required(render, surface) {
        render.native_content_src = None;
        return Ok(None);
    }
    let content = surface
        .content_surface()
        .ok_or(super::surface::FrameRenderFailure::WindowNotReady)?;
    let size =
        SnapshotSize::new(content.device_width().get(), content.device_height().get()).unwrap();
    if !render
        .native_content_src
        .as_ref()
        .is_some_and(|lease| lease.size() == size)
    {
        render.native_content_src = None;
        render.native_content_src = Some(renderer.acquire_snapshot(size).map_err(|exceeded| {
            note_refused_full_frame_texture(&exceeded, "native content viewport");
            super::surface::FrameRenderFailure::WindowNotReady
        })?);
    }
    Ok(render.native_content_src.clone())
}

/// 按需为全帧后处理着色器（`frame_post`）借出中间源纹理；预算不足时返回 `None` 降级直画。
pub(super) fn ensure_frame_post_src(
    renderer: &mut WgpuRenderer,
    render: &mut GuiFrameRenderState,
    size: SnapshotSize,
) -> Option<wgpu::TextureView> {
    if !render
        .frame_post_src
        .as_ref()
        .is_some_and(|lease| lease.size() == size)
    {
        render.frame_post_src = None;
        match renderer.acquire_snapshot(size) {
            Ok(lease) => render.frame_post_src = Some(lease),
            Err(exceeded) => {
                note_refused_full_frame_texture(&exceeded, "frame post source");
                return None;
            }
        }
    }
    render
        .frame_post_src
        .as_ref()
        .map(|lease| lease.view().clone())
}

fn note_refused_full_frame_texture(exceeded: &BudgetExceeded, what: &'static str) {
    frame_stats::count(&frame_stats::FULL_FRAME_TEXTURE_REFUSALS);
    tracing::debug!(
        %exceeded,
        what,
        "GPU budget refused a full-frame texture; composing without it"
    );
}

/// 上报当前窗口的 GlyphAtlas 常驻字节数并清理已退出的静态全屏预算占位。
pub(super) fn report_unpooled_gpu_textures(
    renderer: &mut WgpuRenderer,
    render: &GuiFrameRenderState,
) {
    let owner = GpuBudgetOwner::FrameWindow(render.emacs_frame_id);
    renderer.retire_full_frame_texture(owner, UnpooledTexture::RetainedStaticScene);
    let atlas_bytes = render
        .compositor
        .glyph_atlas
        .as_ref()
        .map_or(0, WgpuGlyphAtlas::resident_bytes);
    renderer.record_glyph_atlas_bytes(owner, atlas_bytes);
    let budget = renderer.gpu_budget();
    tracing::trace!(
        ?owner,
        pooled_bytes = budget.pooled_bytes(),
        unpooled_bytes = budget.unpooled_bytes(),
        limit_bytes = budget.limit_bytes().get(),
        "full-frame GPU texture accounting"
    );
}

pub(super) struct FrameTargets {
    pub(super) native: Option<SnapshotLease>,
}

pub(super) fn prepare_frame_targets_for_scene(
    renderer: &mut WgpuRenderer,
    render: &mut GuiFrameRenderState,
    surface: neomacs_display_protocol::DrawableSurface,
    plan: &crate::render_thread::render_quality::RenderFeaturePlan,
) -> Result<FrameTargets, super::surface::FrameRenderFailure> {
    let content = surface
        .content_surface()
        .ok_or(super::surface::FrameRenderFailure::WindowNotReady)?;
    let size =
        SnapshotSize::new(content.device_width().get(), content.device_height().get()).unwrap();
    let sample = renderer.frame_sample();
    if render
        .compositor
        .child_frames
        .reclaim_finished_composition(sample)
    {
        render.compositor.current_scene_generation =
            crate::render_thread::frame_state::next_scene_generation();
        render.compositor.current_row_damage = None;
        render.mark_dirty();
    }
    let grid = crate::render_thread::frame_compositor::continuity::pane_layout::PixelGrid::new(
        surface.device_scale().get() as f64,
    );
    render.compositor.transitions.reclaim_finished(sample);
    render
        .compositor
        .layout
        .reclaim_finished_outgoing(sample, grid);
    if !plan.apply_frame_post
        || render
            .frame_post_src
            .as_ref()
            .is_some_and(|lease| lease.size() != size)
    {
        render.frame_post_src = None;
    }
    report_unpooled_gpu_textures(renderer, render);
    if !native_content_required(render, surface)
        || render
            .native_content_src
            .as_ref()
            .is_some_and(|lease| lease.size() != size)
    {
        render.native_content_src = None;
    }
    let native = native_content_target(renderer, render, surface)?;
    Ok(FrameTargets { native })
}
