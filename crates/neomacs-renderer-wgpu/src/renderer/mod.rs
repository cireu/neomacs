//! wgpu GPU-accelerated scene renderer.

use std::sync::Arc;

use neomacs_display_protocol::face::BoxVerticalEdges;
use neomacs_display_protocol::types::Color;

use super::image_cache::ImageCache;
use super::vertex::{GlyphVertex, RectVertex, RoundedRectVertex};
#[cfg(feature = "video")]
use super::video_cache::VideoCache;
#[cfg(all(feature = "webview", target_os = "linux"))]
use super::webview_cache::WgpuWebViewCache;

mod composition_ring;
pub use composition_ring::CompositionRing;
mod cursor_presentation;
pub(crate) mod draw;
mod dynamic_buffer;
pub use draw::{DeviceLost, DrawContext};
mod paint;
mod target;
pub use target::{NativeContentPlacement, NativePlacementError, RenderTarget, SnapshotRegion};
mod effects_state;
pub(crate) mod fringe_paint;
mod full_frame_texture;
pub use full_frame_texture::FullFrameTexture;
mod fx_state;
mod gpu_budget;
pub use gpu_budget::{BudgetExceeded, GpuBudget, GpuBudgetOwner, UnpooledTexture};
mod layout_pass;
pub use layout_pass::{PaneBlit, PaneSource};
mod media;
mod resources;
mod row_reuse;
mod snapshot_pool;
pub use snapshot_pool::{
    SnapshotId, SnapshotLease, SnapshotPool, SnapshotResources, SnapshotSize, texture_bytes,
};
mod stats;
mod tooltip;
mod ui_overlays;

pub use fx_state::RendererFrameEffects;
pub(crate) use fx_state::*;
pub(crate) use resources::*;
pub use row_reuse::{
    FrameRowDamage, RowDamageInfo, RowReuseStats, SceneDamageTracker, WindowRowDamage,
};
pub use stats::*;

#[cfg(feature = "video")]
fn create_video_copy_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_copy"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        cache: None,
        multiview_mask: None,
    })
}

/// GPU-accelerated renderer using wgpu.
pub struct WgpuRenderer {
    pub(crate) device: Arc<wgpu::Device>,
    pub(crate) queue: Arc<wgpu::Queue>,
    pub(super) surface: Option<wgpu::Surface<'static>>,
    pub(super) surface_config: Option<wgpu::SurfaceConfiguration>,
    pub(super) surface_format: wgpu::TextureFormat,
    /// 精简后的基础渲染管线（主渲染由 `scene_renderer.pipelines` 承担）
    pub(super) pipelines: Pipelines,
    pub(super) glyph_bind_group_layout: wgpu::BindGroupLayout,
    draw_parameters: draw::DrawParameterCache,
    /// Texture/media caches
    pub(super) caches: RenderCaches,
    /// Bounded asynchronous timestamp queries for frame-content passes.
    #[cfg(feature = "video")]
    pub(super) gpu_frame_timer: crate::gpu_frame_timing::GpuFrameTimer,
    /// Per-frame reusable vertex upload arenas
    pub(super) arenas: VertexArenas,
    pub(super) width: u32,
    pub(super) height: u32,
    /// Display scale factor (physical pixels / logical pixels)
    pub(super) scale_factor: f32,
    /// User full-frame post shader (docs/display-engine/SHADER_SURFACES.md).
    pub(super) frame_post: Option<crate::frame_post::FramePost>,
    /// Unified media memory accounting + surface eviction (media_budget.rs).
    pub(super) media_budget: crate::media_budget::MediaBudget,
    /// The single owner of every pooled full-frame texture, and the one
    /// ceiling every full-frame texture the render thread owns is measured
    /// against (snapshot_pool.rs, gpu_budget.rs).
    pub(super) snapshots: SnapshotPool,
    /// Which shader surfaces the eviction driver may free (declarative specs
    /// re-resolve on the next redisplay walk; imperative handles cannot).
    pub(super) surface_recreatable: std::collections::HashMap<u32, bool>,

    // All visual effect configurations
    pub effects: crate::effect_config::EffectsConfig,
    /// Grouped per-effect animation state (transferred by frame-effects swaps)
    pub(super) fx: EffectsState,
    /// Free-running animation clocks (transferred with preserve-if-unset semantics)
    pub(super) clocks: EffectClocks,
    /// Ambient clocks shared by every frame context (not transferred)
    pub(super) ambient: AmbientClocks,
    pub glyph_stats: GlyphRenderStats,
    /// Absolute time this frame's animation samples target (the frame tick's
    /// target presentation time). Set by the runtime before each render so
    /// time-driven effects sample one consistent instant instead of reading
    /// the wall clock mid-draw.
    /// The one time sample every effect in this frame dates itself to.
    ///
    /// Set once per frame from the scheduler's tick, so two effects drawn in
    /// the same frame cannot disagree about what time it is.
    pub(super) frame_sample: neomacs_display_protocol::frame_time::FrameSample,
    /// Monotonic frame counter, advanced with [`Self::set_frame_sample`].
    ///
    /// Effects that need pseudo-random per-entity values used to reach for
    /// `Instant::now().elapsed().subsec_nanos()`, entropy disguised as a clock
    /// read. The frame's time sample cannot replace that — it is constant
    /// across a frame, so it would collapse a scatter to a single value. This
    /// counter is the entropy input instead: mixed with an entity index by
    /// `effect_common::effect_entity_seed`, it gives every entity in a frame a
    /// different seed and the same entity a different seed each frame, and
    /// unlike the clock it replays identically.
    pub(super) frame_seq: u64,
    /// Monotonic count of `wgpu::Queue::submit` calls issued by this renderer.
    pub(super) queue_submits: std::sync::atomic::AtomicU64,
    /// 惰性挂载的 Scene IR Instanced 渲染器状态（`renderer-scene-ir`）。
    pub(crate) scene_renderer: Option<crate::scene_renderer::SceneRendererState>,
}

impl WgpuRenderer {
    /// Create a new WgpuRenderer with its own GPU device.
    ///
    /// Returns an error if GPU initialization fails.
    /// Prefer `with_device()` when you already have a device/queue.
    pub fn new(
        surface: Option<wgpu::Surface<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        pollster::block_on(Self::new_async(surface, width, height))
    }

    /// Create a new WgpuRenderer using an existing device and queue.
    ///
    /// This is useful when you need to share the wgpu device with other components,
    /// such as when surfaces are created with a specific device.
    ///
    /// The `surface_format` parameter specifies the texture format for render pipelines.
    /// This must match the format of the surface being rendered to.
    pub fn with_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        width: u32,
        height: u32,
        surface_format: wgpu::TextureFormat,
        scale_factor: f32,
    ) -> Self {
        Self::create_renderer_internal(
            device,
            queue,
            None,
            Some(surface_format),
            width,
            height,
            scale_factor,
            crate::ImageDecoder::new(),
            #[cfg(feature = "video")]
            neomacs_video::GpuGeneration::INITIAL,
            #[cfg(feature = "video")]
            neomacs_video::VideoWake::noop(),
        )
    }

    /// Create a renderer whose native video adapters share this render
    /// thread's wake source and device generation.
    #[cfg(feature = "video")]
    #[allow(clippy::too_many_arguments)]
    pub fn with_device_and_video_runtime(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        width: u32,
        height: u32,
        surface_format: wgpu::TextureFormat,
        scale_factor: f32,
        generation: neomacs_video::GpuGeneration,
        wake: neomacs_video::VideoWake,
    ) -> Self {
        Self::create_renderer_internal(
            device,
            queue,
            None,
            Some(surface_format),
            width,
            height,
            scale_factor,
            crate::ImageDecoder::new(),
            generation,
            wake,
        )
    }

    /// Attach an existing CPU image decoder without replacing its jobs or pixels.
    pub fn with_device_and_image_decoder(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        width: u32,
        height: u32,
        surface_format: wgpu::TextureFormat,
        scale_factor: f32,
        image_decoder: crate::ImageDecoder,
    ) -> Self {
        Self::create_renderer_internal(
            device,
            queue,
            None,
            Some(surface_format),
            width,
            height,
            scale_factor,
            image_decoder,
            #[cfg(feature = "video")]
            neomacs_video::GpuGeneration::INITIAL,
            #[cfg(feature = "video")]
            neomacs_video::VideoWake::noop(),
        )
    }

    /// Attach the CPU image decoder alongside the native video runtime.
    #[cfg(feature = "video")]
    pub fn with_device_and_video_runtime_and_image_decoder(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        width: u32,
        height: u32,
        surface_format: wgpu::TextureFormat,
        scale_factor: f32,
        generation: neomacs_video::GpuGeneration,
        wake: neomacs_video::VideoWake,
        image_decoder: crate::ImageDecoder,
    ) -> Self {
        Self::create_renderer_internal(
            device,
            queue,
            None,
            Some(surface_format),
            width,
            height,
            scale_factor,
            image_decoder,
            generation,
            wake,
        )
    }

    /// Consume this GPU renderer while preserving CPU jobs and generated image
    /// identities for the replacement renderer.
    pub fn into_image_decoder(self) -> crate::ImageDecoder {
        self.caches.image.into_decoder()
    }

    /// Leak this renderer and return the CPU image decoder.
    ///
    /// Device-loss recovery must not drop wgpu objects into a wedged driver.
    pub fn abandon_keeping_decoder(self) -> crate::ImageDecoder {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: the renderer is leaked, so its wgpu fields are not dropped.
        // The image cache is read out once. `take_decoder_and_leak_gpu` moves
        // the decoder and leaks that cache's GPU objects. The bitwise copy
        // left inside the leaked renderer is never dropped.
        unsafe { std::ptr::read(&this.caches.image) }.take_decoder_and_leak_gpu()
    }

    /// Internal helper that creates the renderer with the given device/queue.
    ///
    /// This handles pipeline and buffer creation, and is used by both `new_async`
    /// and `with_device`.
    ///
    /// The `surface_format` parameter specifies the texture format for render pipelines.
    /// If None, defaults to Bgra8UnormSrgb.
    fn create_renderer_internal(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        surface: Option<wgpu::Surface<'static>>,
        surface_format: Option<wgpu::TextureFormat>,
        width: u32,
        height: u32,
        scale_factor: f32,
        image_decoder: crate::ImageDecoder,
        #[cfg(feature = "video")] video_generation: neomacs_video::GpuGeneration,
        #[cfg(feature = "video")] video_wake: neomacs_video::VideoWake,
    ) -> Self {
        // Create bind group layout
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Uniform Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        // Load rect shader
        let rect_shader_source = include_str!("../shaders/rect.wgsl");
        let rect_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Rect Shader"),
            source: wgpu::ShaderSource::Wgsl(rect_shader_source.into()),
        });

        // Create pipeline layout
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Rect Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        // Determine the target format
        let target_format = surface_format.unwrap_or(wgpu::TextureFormat::Bgra8UnormSrgb);

        // Create rect pipeline
        let make_rect_pipeline = |label, blend, depth_stencil| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &rect_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(RectVertex::desc())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &rect_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                cache: None,
                multiview_mask: None,
            })
        };
        let rect_pipeline = make_rect_pipeline("rect", wgpu::BlendState::ALPHA_BLENDING, None);

        // Load rounded rect shader (used solely by the optional window corner mask)
        let rounded_rect_shader_source = include_str!("../shaders/rounded_rect.wgsl");
        let rounded_rect_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Rounded Rect Shader"),
            source: wgpu::ShaderSource::Wgsl(rounded_rect_shader_source.into()),
        });

        // Corner mask pipeline: multiplies destination by source alpha to clip window corners.
        let corner_mask_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Corner Mask Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &rounded_rect_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(RoundedRectVertex::desc())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &rounded_rect_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState {
                        // dst = dst * src_alpha (mask mode)
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::SrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::SrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            cache: None,
            multiview_mask: None,
        });

        // Load glyph shader (overlay chrome text)
        let glyph_shader_source = include_str!("../shaders/glyph.wgsl");
        let glyph_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Glyph Shader"),
            source: wgpu::ShaderSource::Wgsl(glyph_shader_source.into()),
        });

        // Glyph bind group layout (for per-glyph texture)
        let glyph_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Glyph Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        // Glyph pipeline layout (uniform + glyph texture)
        let glyph_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Glyph Pipeline Layout"),
                bind_group_layouts: &[Some(&bind_group_layout), Some(&glyph_bind_group_layout)],
                immediate_size: 0,
            });

        // Create glyph pipeline
        let glyph_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Glyph Pipeline"),
            layout: Some(&glyph_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &glyph_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(GlyphVertex::desc())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &glyph_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            cache: None,
            multiview_mask: None,
        });

        let image_cache = ImageCache::with_decoder(&device, image_decoder);

        // Create video cache
        #[cfg(feature = "video")]
        let gpu_frame_timer = crate::gpu_frame_timing::GpuFrameTimer::new(&device, &queue);
        #[cfg(feature = "video")]
        let mut video_cache = VideoCache::new(
            &device,
            &queue,
            image_cache.bind_group_layout(),
            image_cache.sampler(),
            video_generation,
            video_wake,
        );
        #[cfg(feature = "video")]
        video_cache.set_gpu_timing_status(gpu_frame_timer.status());

        // Create the WebView texture cache.
        #[cfg(all(feature = "webview", target_os = "linux"))]
        let webview_cache = WgpuWebViewCache::new(&device);

        // Create shader-surface cache
        let shader_surface_cache = crate::shader_surface_cache::ShaderSurfaceCache::new(&device);

        // Load image shader
        let image_shader_source = include_str!("../shaders/image.wgsl");
        let image_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Image Shader"),
            source: wgpu::ShaderSource::Wgsl(image_shader_source.into()),
        });

        // Image pipeline layout (uniform + image texture)
        let image_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Image Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&bind_group_layout),
                    Some(image_cache.bind_group_layout()),
                ],
                immediate_size: 0,
            });

        // Create image pipeline (similar to glyph but for RGBA textures)
        let make_image_pipeline_with = |blend, entry_point, depth_stencil| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Image Pipeline"),
                layout: Some(&image_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &image_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(GlyphVertex::desc())], // Reuse glyph vertex format
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &image_shader,
                    entry_point: Some(entry_point),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                cache: None,
                multiview_mask: None,
            })
        };
        let make_image_pipeline =
            |blend, entry_point| make_image_pipeline_with(blend, entry_point, None);

        let image_pipeline = make_image_pipeline(Some(wgpu::BlendState::ALPHA_BLENDING), "fs_main");
        let surface_copy_pipeline = make_image_pipeline(None, "fs_copy");
        let native_copy_pipeline = make_image_pipeline(
            None,
            if target_format.is_srgb() {
                "fs_native"
            } else {
                "fs_copy"
            },
        );

        #[cfg(feature = "video")]
        let bi_planar_video_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Bi-planar Video Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/video_biplanar.wgsl").into()),
        });
        #[cfg(feature = "video")]
        let bi_planar_video_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Bi-planar Video Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&bind_group_layout),
                    Some(video_cache.bi_planar_bind_group_layout()),
                ],
                immediate_size: 0,
            });
        #[cfg(feature = "video")]
        let packed_video_copy_pipeline = create_video_copy_pipeline(
            &device,
            &image_shader,
            &image_pipeline_layout,
            crate::video_cache::VIDEO_CHANNEL_FORMAT,
            "Packed Video Shader-channel Copy Pipeline",
        );
        #[cfg(feature = "video")]
        let bi_planar_video_copy_pipeline = create_video_copy_pipeline(
            &device,
            &bi_planar_video_shader,
            &bi_planar_video_pipeline_layout,
            crate::video_cache::VIDEO_CHANNEL_FORMAT,
            "Bi-planar Video Shader-channel Copy Pipeline",
        );

        // Opaque image pipeline — for XRGB/BGRX DMA-BUF textures where alpha=0x00.
        // Uses fs_main_opaque which ignores texture alpha and uses vertex alpha instead.
        let opaque_image_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Opaque Image Pipeline"),
                layout: Some(&image_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &image_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(GlyphVertex::desc())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &image_shader,
                    entry_point: Some("fs_main_opaque"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                cache: None,
                multiview_mask: None,
            });

        // Create surface_config from format if we have a surface
        let surface_config = if let Some(ref s) = surface {
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: target_format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width,
                height,
                present_mode: wgpu::PresentMode::Fifo, // VSync
                alpha_mode: wgpu::CompositeAlphaMode::Auto,
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            s.configure(&device, &config);
            Some(config)
        } else {
            None
        };

        Self {
            device,
            queue,
            surface,
            surface_config,
            surface_format: target_format,
            pipelines: Pipelines {
                rect: rect_pipeline,
                corner_mask: corner_mask_pipeline,
                glyph: glyph_pipeline,
                image: image_pipeline,
                surface_copy: surface_copy_pipeline,
                native_copy: native_copy_pipeline,
                #[cfg(feature = "video")]
                packed_video_copy: packed_video_copy_pipeline,
                #[cfg(feature = "video")]
                bi_planar_video_copy: bi_planar_video_copy_pipeline,
                opaque_image: opaque_image_pipeline,
            },
            glyph_bind_group_layout,
            draw_parameters: draw::DrawParameterCache::new(bind_group_layout),
            caches: RenderCaches {
                image: image_cache,
                #[cfg(feature = "video")]
                video: video_cache,
                #[cfg(all(feature = "webview", target_os = "linux"))]
                webview: webview_cache,
                surface: shader_surface_cache,
            },
            #[cfg(feature = "video")]
            gpu_frame_timer,
            arenas: VertexArenas::new(),
            frame_post: None,
            media_budget: crate::media_budget::MediaBudget::new(),
            snapshots: SnapshotPool::new(GpuBudget::new()),
            surface_recreatable: std::collections::HashMap::new(),
            width,
            height,
            scale_factor,
            effects: crate::effect_config::EffectsConfig::default(),
            fx: EffectsState::default(),
            clocks: EffectClocks::default(),
            ambient: AmbientClocks::default(),
            glyph_stats: GlyphRenderStats::new(),
            frame_seq: 0,
            queue_submits: std::sync::atomic::AtomicU64::new(0),
            scene_renderer: None,
            frame_sample: neomacs_display_protocol::frame_time::FrameSample::new(
                neomacs_display_protocol::frame_time::observe_platform_now(),
                std::time::Duration::from_millis(16),
            ),
        }
    }

    async fn new_async(
        surface: Option<wgpu::Surface<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        // Create wgpu instance
        let instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        let instance = wgpu::Instance::new(instance_descriptor);

        // Request adapter
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: crate::gpu_power_preference(),
                compatible_surface: surface.as_ref(),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| format!("Failed to find a suitable GPU adapter: {}", e))?;

        // Request device and queue
        let (device, queue) = crate::request_renderer_device(&adapter, "Neomacs Device").await?;

        let device = Arc::new(device);
        let queue = Arc::new(queue);

        // Configure surface if provided and extract format
        let surface_format = surface.as_ref().map(|s| {
            let caps = s.get_capabilities(&adapter);
            caps.formats
                .iter()
                .copied()
                .find(|f| f.is_srgb())
                .unwrap_or(caps.formats[0])
        });

        // Use the internal helper for pipeline/buffer creation (1.0 scale for standalone usage)
        Ok(Self::create_renderer_internal(
            device,
            queue,
            surface,
            surface_format,
            width,
            height,
            1.0,
            crate::ImageDecoder::new(),
            #[cfg(feature = "video")]
            neomacs_video::GpuGeneration::INITIAL,
            #[cfg(feature = "video")]
            neomacs_video::VideoWake::noop(),
        ))
    }

    /// Resize the render target, reapplying only what the new geometry
    /// actually invalidates.
    ///
    /// One renderer is shared across every frame window, so each window render
    /// brackets itself with `resize(that window)` ... `resize(previous)` —
    /// meaning this runs twice per present, and on the common single-window
    /// path both calls pass the dimensions already in effect. Every step here
    /// is idempotent for unchanged inputs, so each is guarded by what it
    /// depends on: the swapchain configuration and stencil texture on geometry,
    /// the uniform buffer on geometry *and* scale (`set_scale_factor` only
    /// stores the scale; this is what uploads it). A surface is only ever
    /// installed by the constructor — device loss builds a whole new renderer —
    /// so skipping a redundant `configure` can never leave a fresh surface
    /// unconfigured.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        let geometry_changed = self.width != width || self.height != height;
        self.width = width;
        self.height = height;

        if geometry_changed {
            // Update surface configuration
            if let (Some(surface), Some(config)) = (&self.surface, &mut self.surface_config) {
                config.width = width;
                config.height = height;
                surface.configure(&self.device, config);
            }

        }
    }

    /// Update the display scale factor (for multi-monitor DPI changes)
    pub fn set_scale_factor(&mut self, scale_factor: f32) {
        // Threshold above float noise but well below any real DPI step
        // (1.0 → 1.25 → 2.0 …); avoids needless texture recreation.
        let changed = (scale_factor - self.scale_factor).abs() > 0.001;
        self.scale_factor = scale_factor;
        if !changed {
            return;
        }
        // A monitor/DPI change: existing shader surfaces froze their physical
        // size at create, so resample them to the new scale to stay crisp,
        // then re-account MediaBudget for each surface whose byte cost changed
        // (image cache owns the composite layout/sampler these surfaces use).
        let rescaled = self.caches.surface.rescale(
            &self.device,
            self.caches.image.bind_group_layout(),
            self.caches.image.sampler(),
            self.surface_format,
            scale_factor,
        );
        for (id, width_px, height_px) in rescaled {
            let recreatable = self.surface_recreatable.get(&id).copied().unwrap_or(false);
            self.register_surface_bytes(id, width_px, height_px, recreatable);
        }
    }

    /// Set the absolute time this frame's animation samples target
    /// (the frame tick's target presentation time).
    /// The time sample this frame's effects must date themselves to.
    #[must_use]
    pub fn frame_sample(&self) -> neomacs_display_protocol::frame_time::FrameSample {
        self.frame_sample
    }

    pub fn set_frame_sample(&mut self, sample: neomacs_display_protocol::frame_time::FrameSample) {
        self.frame_sample = sample;
        // A new sample is a new frame, and `frame_seq` is what effect seeds
        // vary on from frame to frame (see the field's doc comment).
        self.frame_seq = self.frame_seq.wrapping_add(1);
    }

    /// Get the glyph bind group layout for creating glyph bind groups
    pub fn glyph_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.glyph_bind_group_layout
    }

    /// Monotonic count of `wgpu::Queue::submit` calls issued by this renderer.
    ///
    /// Production-safe relaxed atomic read: performs no GPU fence, flush, or
    /// device synchronization. Read by `retained_static::draw` to record
    /// `RETAINED_COMPOSITE_QUEUE_SUBMITS` and by render-pass regression tests.
    pub fn queue_submit_count(&self) -> u64 {
        self.queue_submits
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Submit command buffers to the renderer's GPU queue and record the
    /// submission count for render-pass diagnostics (#607 Stage 2B).
    pub(super) fn submit_command_buffers<I: IntoIterator<Item = wgpu::CommandBuffer>>(
        &self,
        command_buffers: I,
    ) -> wgpu::SubmissionIndex {
        self.queue_submits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.queue.submit(command_buffers)
    }

    /// Add a rectangle to the vertex list (6 vertices = 2 triangles).
    fn add_rect(
        &self,
        vertices: &mut Vec<RectVertex>,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        color: &Color,
    ) {
        let color_arr = [color.r, color.g, color.b, color.a];

        let x0 = x;
        let y0 = y;
        let x1 = x + width;
        let y1 = y + height;

        // First triangle (top-left, top-right, bottom-left)
        vertices.push(RectVertex {
            position: [x0, y0],
            color: color_arr,
        });
        vertices.push(RectVertex {
            position: [x1, y0],
            color: color_arr,
        });
        vertices.push(RectVertex {
            position: [x0, y1],
            color: color_arr,
        });

        // Second triangle (top-right, bottom-right, bottom-left)
        vertices.push(RectVertex {
            position: [x1, y0],
            color: color_arr,
        });
        vertices.push(RectVertex {
            position: [x1, y1],
            color: color_arr,
        });
        vertices.push(RectVertex {
            position: [x0, y1],
            color: color_arr,
        });
    }

    /// Emit a solid rounded rectangle as one oversized quad.
    fn add_rounded_rect(
        &self,
        vertices: &mut Vec<RoundedRectVertex>,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        border_width: f32,
        corner_radius: f32,
        color: &Color,
    ) {
        self.add_rounded_rect_with_box_vertical_edges(
            vertices,
            x,
            y,
            width,
            height,
            border_width,
            corner_radius,
            color,
            BoxVerticalEdges::Both,
        );
    }

    /// Emit a solid rounded box while honoring GNU's independently owned
    /// left/right box-run sides.
    #[allow(clippy::too_many_arguments)]
    fn add_rounded_rect_with_box_vertical_edges(
        &self,
        vertices: &mut Vec<RoundedRectVertex>,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        border_width: f32,
        corner_radius: f32,
        color: &Color,
        box_vertical_edges: BoxVerticalEdges,
    ) {
        self.add_rounded_rect_styled_with_box_vertical_edges(
            vertices,
            x,
            y,
            width,
            height,
            border_width,
            corner_radius,
            color,
            0,
            1.0,
            &Color::TRANSPARENT,
            box_vertical_edges,
        );
    }

    /// Emit a styled rounded box with explicit vertical terminal ownership.
    ///
    /// An unowned side is represented by extending the SDF's logical box past
    /// that side while clipping the emitted quad at the layout boundary.  The
    /// result retains square-ended top/bottom rails and the background fill,
    /// but neither a vertical cap nor a rounded corner is rasterized there.
    #[allow(clippy::too_many_arguments)]
    fn add_rounded_rect_styled_with_box_vertical_edges(
        &self,
        vertices: &mut Vec<RoundedRectVertex>,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        border_width: f32,
        corner_radius: f32,
        color: &Color,
        style_id: u32,
        speed: f32,
        color2: &Color,
        box_vertical_edges: BoxVerticalEdges,
    ) {
        // Extra padding: glow/neon effects need more room for falloff
        let padding = match style_id {
            4 | 5 => 12.0,
            10 => border_width + 2.0, // heartbeat expands border
            _ => 1.0,
        };
        let open_extension = corner_radius + padding + 2.0;
        let rect_x = if box_vertical_edges.owns_left() {
            x
        } else {
            x - open_extension
        };
        let rect_right = if box_vertical_edges.owns_right() {
            x + width
        } else {
            x + width + open_extension
        };
        let x0 = if box_vertical_edges.owns_left() {
            x - padding
        } else {
            x
        };
        let y0 = y - padding;
        let x1 = if box_vertical_edges.owns_right() {
            x + width + padding
        } else {
            x + width
        };
        let y1 = y + height + padding;

        let rect_min = [rect_x, y];
        let rect_max = [rect_right, y + height];
        let params = [border_width, corner_radius];
        let color_arr = [color.r, color.g, color.b, color.a];
        let style_params = [style_id as f32, speed, 0.0, 0.0];
        let color2_arr = [color2.r, color2.g, color2.b, color2.a];

        let v = |px: f32, py: f32| RoundedRectVertex {
            position: [px, py],
            color: color_arr,
            rect_min,
            rect_max,
            params,
            style_params,
            color2: color2_arr,
        };

        // Two triangles forming the quad
        vertices.push(v(x0, y0));
        vertices.push(v(x1, y0));
        vertices.push(v(x0, y1));
        vertices.push(v(x1, y0));
        vertices.push(v(x1, y1));
        vertices.push(v(x0, y1));
    }

    /// Get the wgpu device.
    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    /// Get the wgpu queue.
    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    /// Get the current width.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Get the current height.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Get the current display scale factor.
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    // =========== Image Loading Methods ===========

    // =========== Video Loading Methods ===========

    // ========================================================================
    // Offscreen texture management (for transitions)
    // ========================================================================

    /// Get the surface format
    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.surface_format
    }

    pub(crate) fn draw_parameters_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        self.draw_parameters.layout()
    }

    pub(crate) fn scene_uniform_bind_group(
        &self,
        width: f32,
        height: f32,
        content_alpha: f32,
    ) -> Result<draw::DrawParameters, draw::DeviceLost> {
        self.draw_parameters.get(
            &self.device,
            [width, height],
            0.0,
            content_alpha,
            1.0,
            [0.0, 0.0],
        )
    }

    /// 重置 overlay glyph arena 游标，供独立叠加渲染 pass（如 Scene IR 调试屏 HUD）安全复用。
    pub(crate) fn reset_glyph_arena(&mut self) {
        self.arenas.glyph.begin_frame();
    }

    /// The image cache, for a caller that needs a texture's own state rather
    /// than the draw path's view of it — how much of it holds pixels, say, or
    /// the texture itself.
    pub fn image_cache(&self) -> &ImageCache {
        &self.caches.image
    }

    /// Get the image bind group layout (for creating bind groups for offscreen textures)
    pub fn image_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        self.caches.image.bind_group_layout()
    }

    /// Get the image sampler (for creating bind groups for offscreen textures)
    pub fn image_sampler(&self) -> &wgpu::Sampler {
        self.caches.image.sampler()
    }

    fn parameters(
        &self,
        size: [f32; 2],
        time: f32,
    ) -> Result<draw::DrawParameters, draw::DeviceLost> {
        self.parameters_with_alpha(size, time, 1.0)
    }

    /// Draw parameters carrying a global content-alpha multiplier.
    ///
    /// Only the child-frame composition path passes anything other than 1.0:
    /// a child frame appearing or fading out scales every color it draws --
    /// background, border, shadow and glyphs alike -- by one value, and
    /// carrying that in the shared uniform snapshot is what keeps the
    /// multiply out of every vertex builder.
    fn parameters_with_alpha(
        &self,
        size: [f32; 2],
        time: f32,
        alpha: f32,
    ) -> Result<draw::DrawParameters, draw::DeviceLost> {
        self.parameters_for(size, time, alpha, 1.0, [0.0; 2])
    }

    /// Draw parameters carrying the full child-frame picture transform:
    /// alpha, scale and its anchor.
    fn parameters_for(
        &self,
        size: [f32; 2],
        time: f32,
        alpha: f32,
        scale: f32,
        pivot: [f32; 2],
    ) -> Result<draw::DrawParameters, draw::DeviceLost> {
        self.draw_parameters
            .get(&self.device, size, time, alpha, scale, pivot)
    }

    pub fn take_frame_device_lost(&self) -> bool {
        self.draw_parameters.take_lost()
    }

    fn frame_parameters(&self) -> Result<draw::DrawParameters, draw::DeviceLost> {
        let time = self
            .frame_sample
            .since_at_presentation(self.ambient.render_start_time)
            .as_secs_f32();
        self.parameters(
            [
                self.width as f32 / self.scale_factor,
                self.height as f32 / self.scale_factor,
            ],
            time,
        )
    }

    /// Get the image pipeline (needed for blit and scroll slide)
    pub fn image_pipeline(&self) -> &wgpu::RenderPipeline {
        &self.pipelines.image
    }

    /// Lease a full-frame texture from the snapshot pool.
    ///
    /// This is the only way to allocate one. A raw `create_texture` helper
    /// beside it would be a hole in the accounting, which is what
    /// `create_offscreen_texture` used to be.
    pub fn acquire_snapshot(
        &mut self,
        size: SnapshotSize,
    ) -> Result<SnapshotLease, BudgetExceeded> {
        let device = &self.device;
        let layout = self.caches.image.bind_group_layout();
        let sampler = self.caches.image.sampler();
        let format = self.surface_format;
        self.snapshots.acquire(size, format, || {
            SnapshotResources::create(device, layout, sampler, size, format)
        })
    }

    /// What every full-frame GPU texture the render thread owns costs, and
    /// the ceiling it is measured against.
    pub fn gpu_budget(&self) -> &GpuBudget {
        self.snapshots.budget()
    }

    /// Report what one full-frame texture the pool does not hand out costs
    /// its owner right now. Re-reporting replaces the previous figure, so
    /// this is meant to be called from live state once per frame.
    ///
    /// Takes the texture rather than a category and a byte count: both come
    /// from the allocation itself, so a reporter cannot charge the wrong
    /// number to a category or keep charging a size the texture no longer has.
    pub fn record_full_frame_texture(&mut self, owner: GpuBudgetOwner, texture: &FullFrameTexture) {
        self.snapshots
            .budget_mut()
            .record_full_frame_texture(owner, texture);
    }

    /// Retire `owner`'s census entry for a full-frame texture it no longer
    /// holds, so a released allocation stops counting against the ceiling.
    pub fn retire_full_frame_texture(&mut self, owner: GpuBudgetOwner, kind: UnpooledTexture) {
        self.snapshots
            .budget_mut()
            .retire_full_frame_texture(owner, kind);
    }

    /// Report what every resident glyph-atlas page of one frame window costs.
    ///
    /// The atlas is bytes rather than a [`FullFrameTexture`] because it is a
    /// page count, not one allocation — see
    /// [`UnpooledTexture::GlyphAtlas`].
    pub fn record_glyph_atlas_bytes(&mut self, owner: GpuBudgetOwner, bytes: u64) {
        self.snapshots
            .budget_mut()
            .record_glyph_atlas_bytes(owner, bytes);
    }

    /// Retire every census entry for a frame window that no longer exists.
    pub fn forget_gpu_budget_frame_window(&mut self, frame_window: u64) {
        self.snapshots
            .budget_mut()
            .forget_frame_window(frame_window);
    }

    /// Create a bind group for a texture view (usable with image_pipeline)
    pub fn create_texture_bind_group(&self, view: &wgpu::TextureView) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Offscreen Bind Group"),
            layout: self.caches.image.bind_group_layout(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(self.caches.image.sampler()),
                },
            ],
        })
    }

    // ── Scroll Effect Implementations ─────────────────────────────────────
}

/// Device-pixel grid placement for an overlay glyph texture's top-left.
///
/// Chrome text (menu-bar labels, popup menu items, tooltips) is drawn from
/// pre-rasterized whole-label or per-glyph textures at a *logical* position
/// whose fractional part comes from centering the label in a chrome band and
/// from accumulated advances.  Drawing such a texture at a fractional device
/// position makes the linear sampler resample every stem into a soft edge.
/// The row/text pipeline solves the same problem by placing whole-pixel glyph
/// origins (`content::snap_glyph_origin`, bins forced to `Zero` — whole-pixel
/// placement is GNU's behavior and avoids per-position atlas variants), so
/// overlay text uses the same rule: round the final physical origin and return
/// it in logical units.
///
/// `bearing_*` and `font_ascent`-scaled values are physical pixels; the result
/// is within half a physical pixel of the unsnapped origin.
pub fn snap_overlay_glyph_origin(
    x: f32,
    y: f32,
    bearing_x: f32,
    bearing_y: f32,
    font_ascent: f32,
    scale: f32,
) -> (f32, f32) {
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let physical_x = (x * scale + bearing_x).round();
    let physical_y = (y * scale + font_ascent * scale - bearing_y).round();
    (physical_x / scale, physical_y / scale)
}
