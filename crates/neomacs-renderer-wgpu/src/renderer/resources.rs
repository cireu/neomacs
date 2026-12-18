//! `WgpuRenderer` 持有的核心 GPU 管线、媒体缓存与每帧顶点 Arena。
//!
//! 25 个仅服务旧即时模式与子帧 Stencil 裁切的废弃 WGSL 管线及全屏 `StencilTargets`
//! 已随即时模式后端剥离；主渲染管线由 `ScenePipelines`（5 个 Instanced WGSL 管线）承担，
//! 此处仅保留窗口 Chrome/叠加层/媒体合成必需的最小管线集合。

use super::super::image_cache::ImageCache;
use super::super::shader_surface_cache::ShaderSurfaceCache;
#[cfg(feature = "video")]
use super::super::video_cache::VideoCache;
#[cfg(all(feature = "webview", target_os = "linux"))]
use super::super::webview_cache::WgpuWebViewCache;
use super::dynamic_buffer::FrameVertexArena;
use crate::vertex::{CoverageGlyphVertex, GlyphVertex, RectVertex, RoundedRectVertex};

/// 精简后的基础渲染管线集合（仅服务 SceneGraph 媒体纹理、窗口 Chrome、Tooltip/Menu 与原生复制）。
pub(crate) struct Pipelines {
    pub(crate) rect: wgpu::RenderPipeline,
    pub(crate) corner_mask: wgpu::RenderPipeline,
    pub(crate) glyph: wgpu::RenderPipeline,
    pub(crate) image: wgpu::RenderPipeline,
    pub(super) surface_copy: wgpu::RenderPipeline,
    pub(super) native_copy: wgpu::RenderPipeline,
    #[cfg(feature = "video")]
    pub(crate) packed_video_copy: wgpu::RenderPipeline,
    #[cfg(feature = "video")]
    pub(crate) bi_planar_video_copy: wgpu::RenderPipeline,
    pub(crate) opaque_image: wgpu::RenderPipeline,
}

/// 纹理与外部媒体缓存总成。
pub(crate) struct RenderCaches {
    pub(crate) image: ImageCache,
    #[cfg(feature = "video")]
    pub(crate) video: VideoCache,
    #[cfg(all(feature = "webview", target_os = "linux"))]
    pub(crate) webview: WgpuWebViewCache,
    pub(crate) surface: ShaderSurfaceCache,
}

/// 每帧可复用顶点上传 Arena（稳态零 GPU Buffer 分配）。
pub(crate) struct VertexArenas {
    pub(crate) glyph: FrameVertexArena<GlyphVertex>,
    pub(crate) coverage: FrameVertexArena<CoverageGlyphVertex>,
    pub(crate) image: FrameVertexArena<GlyphVertex>,
    pub(crate) rect: FrameVertexArena<RectVertex>,
    pub(crate) rounded: FrameVertexArena<RoundedRectVertex>,
    created_snapshot: u64,
}

impl VertexArenas {
    pub(crate) fn new() -> Self {
        Self {
            glyph: FrameVertexArena::new("Glyph Vertex Arena"),
            coverage: FrameVertexArena::new("Coverage Glyph Vertex Arena"),
            image: FrameVertexArena::new("Image Vertex Arena"),
            rect: FrameVertexArena::new("Rect Vertex Arena"),
            rounded: FrameVertexArena::new("Rounded Rect Vertex Arena"),
            created_snapshot: 0,
        }
    }

    pub(crate) fn begin_frame(&mut self) {
        self.glyph.begin_frame();
        self.coverage.begin_frame();
        self.image.begin_frame();
        self.rect.begin_frame();
        self.rounded.begin_frame();
    }

    fn buffers_created_total(&self) -> u64 {
        self.glyph.buffers_created()
            + self.coverage.buffers_created()
            + self.image.buffers_created()
            + self.rect.buffers_created()
            + self.rounded.buffers_created()
    }

    pub(crate) fn buffers_created_since_snapshot(&mut self) -> u64 {
        let total = self.buffers_created_total();
        let delta = total - self.created_snapshot;
        self.created_snapshot = total;
        delta
    }
}
