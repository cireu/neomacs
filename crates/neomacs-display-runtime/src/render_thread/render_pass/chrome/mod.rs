//! 窗口级外框装饰与瞬态覆盖层（自绘标题栏/菜单栏/工具栏/圆角遮罩/弹窗/IME/Visual Bell/FPS）。
//!
//! 所有正文内容与浮动子帧（`ChildFrame`）均已在统一 15 节点 [`SceneGraph`] 单 Encoder
//! 渲染通道内完成绘制；本模块仅在窗口实际启用了外框装饰或存在活跃瞬态覆盖层时按需叠加。

mod frame_bands;
mod transient_overlays;

#[cfg(test)]
pub(in crate::render_thread) use frame_bands::frame_chrome_toolbar_bounds;

use super::NativeDrawContext;
use crate::render_thread::frame_windows::GuiFrameRenderState;
use crate::render_thread::state::ToolbarResources;
use neomacs_renderer_wgpu::WgpuRenderer;

/// 仅绘制窗口级外框装饰与瞬态覆盖层（不重复绘制已编入统一 15 节点 `SceneGraph` 的 Child Frame）。
#[allow(clippy::too_many_arguments)]
pub(in crate::render_thread::render_pass) fn render_window_chrome_only(
    renderer: &mut WgpuRenderer,
    native: NativeDrawContext<'_>,
    render: &mut GuiFrameRenderState,
    surface_view: &wgpu::TextureView,
    frame: &crate::core::frame_glyphs::FrameGlyphBuffer,
    toolbar: &ToolbarResources,
) {
    let chrome_t0 = neomacs_display_protocol::slow_frame_trace::is_enabled()
        .then(std::time::Instant::now);
    frame_bands::draw(renderer, native, render, surface_view, frame, toolbar);
    transient_overlays::draw_panels(
        renderer,
        render,
        surface_view,
        native.content_size.0,
        native.content_size.1,
    );
    transient_overlays::draw_visual_bell(
        renderer,
        render,
        surface_view,
        native.content_size.0,
        native.content_size.1,
    );
    frame_bands::draw_corner_mask(
        renderer,
        surface_view,
        native.chrome,
        native.content_size.0,
        native.content_size.1,
    );
    transient_overlays::draw_fps(
        renderer,
        render,
        surface_view,
        frame,
        native.content_size.0,
        native.content_size.1,
    );
    transient_overlays::draw_typing_speed(renderer, render, surface_view, frame);
    if let Some(t0) = chrome_t0 {
        render
            .overlays
            .scene_debug
            .add_chrome_us(t0.elapsed().as_micros() as u64);
    }
}
