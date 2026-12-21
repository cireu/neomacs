//! 纯无头 WGPU 离屏 Scene IR 消费后端（`NEOMACS_SCENE_BACKEND=offscreen`）。
//!
//! 特点：
//! - 零窗口系统依赖：通过 `wgpu::InstanceDescriptor::new_without_display_handle_from_env()` 初始化，
//!   在无 X11/Wayland/Win32 窗口的 CI 容器中直接运行；
//! - 自动软光栅回退：优先请求常规适配器，失败（或显式开启 `NEOMACS_OFFSCREEN_SOFTWARE=1`）时
//!   自动回退 `force_fallback_adapter: true`（Linux Mesa `lavapipe` / Windows Direct3D12 `WARP`）；
//! - 原生消费 `FrameScene`：直接调用 `WgpuRenderer::render_frame_scene` 绘制到持久离屏纹理
//!   （`Bgra8UnormSrgb` + `RENDER_ATTACHMENT | COPY_SRC`），并按 256B 行对齐读回保存 PNG。

use super::{SceneIrBackend, ScenePresentSummary};
use crate::render_thread::SharedImageRenderState;
use crate::thread_comm::{AssetCommand, ImageStateEvent};
use image::{Rgba, RgbaImage};
use neomacs_display_protocol::geometry::{DeviceScale, GeometrySize, LogicalPixels};
use neomacs_display_protocol::present_mapping::{DrawableSurface, PresentMapping, PresentationExtent};
use neomacs_display_protocol::scene_graph::TransformSlotAllocator;
use neomacs_display_protocol::scene_ir::FrameScene;
use neomacs_renderer_wgpu::{FrameRowDamage, ImageDecoder, WgpuGlyphAtlas, WgpuRenderer};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

pub struct WgpuOffscreenSceneBackend {
    renderer: WgpuRenderer,
    glyph_atlas: WgpuGlyphAtlas,
    transform_allocator: TransformSlotAllocator,
    frame_gen: u64,
    target_texture: wgpu::Texture,
    target_view: wgpu::TextureView,
    physical_width: u32,
    physical_height: u32,
    logical_width: u32,
    logical_height: u32,
    scale_factor: f32,
    adapter_label: String,
    has_rendered_frame: bool,
}

impl WgpuOffscreenSceneBackend {
    /// 初始化无头 WGPU 设备、离屏渲染纹理与 `WgpuRenderer`。
    pub fn new(
        logical_width: u32,
        logical_height: u32,
        scale_factor: f32,
        force_software: bool,
        image_decoder: ImageDecoder,
    ) -> Result<Self, String> {
        let logical_width = logical_width.max(1);
        let logical_height = logical_height.max(1);
        let scale_factor = scale_factor.clamp(0.25, 8.0);
        let (physical_width, physical_height) =
            compute_physical_size(logical_width, logical_height, scale_factor);

        let (adapter_info, device, queue) = create_headless_wgpu_device(force_software)?;
        let adapter_label = format!(
            "{} ({:?}, {:?})",
            adapter_info.name, adapter_info.backend, adapter_info.device_type
        );
        tracing::info!(
            target: "neomacs::scene_backend",
            adapter = %adapter_label,
            logical_width,
            logical_height,
            physical_width,
            physical_height,
            scale_factor,
            "Initialized WgpuOffscreenSceneBackend"
        );

        let renderer = WgpuRenderer::with_device_and_image_decoder(
            device,
            queue,
            physical_width,
            physical_height,
            OFFSCREEN_FORMAT,
            scale_factor,
            image_decoder,
        );
        let glyph_atlas = WgpuGlyphAtlas::new(renderer.device());
        let (target_texture, target_view) =
            create_offscreen_target(renderer.device(), physical_width, physical_height);

        Ok(Self {
            renderer,
            glyph_atlas,
            transform_allocator: TransformSlotAllocator::new(),
            frame_gen: 0,
            target_texture,
            target_view,
            physical_width,
            physical_height,
            logical_width,
            logical_height,
            scale_factor,
            adapter_label,
            has_rendered_frame: false,
        })
    }

    fn rebuild_target_if_needed(&mut self, logical_width: u32, logical_height: u32, scale_factor: f32) {
        let logical_width = logical_width.max(1);
        let logical_height = logical_height.max(1);
        let scale_factor = scale_factor.clamp(0.25, 8.0);
        let (pw, ph) = compute_physical_size(logical_width, logical_height, scale_factor);

        self.logical_width = logical_width;
        self.logical_height = logical_height;
        if (self.scale_factor - scale_factor).abs() > f32::EPSILON {
            self.scale_factor = scale_factor;
            self.renderer.set_scale_factor(scale_factor);
        }

        if pw != self.physical_width || ph != self.physical_height {
            self.physical_width = pw;
            self.physical_height = ph;
            self.renderer.resize(pw, ph);
            let (tex, view) = create_offscreen_target(self.renderer.device(), pw, ph);
            self.target_texture = tex;
            self.target_view = view;
        }
    }

    fn publish_image_cache_usage(&self, image_metadata: &SharedImageRenderState) {
        image_metadata.publish_cache_usage(self.renderer.emacs_image_cache_usage());
    }
}

impl SceneIrBackend for WgpuOffscreenSceneBackend {
    fn name(&self) -> &'static str {
        "offscreen"
    }

    fn supports_png(&self) -> bool {
        true
    }

    fn adapter_label(&self) -> Option<String> {
        Some(self.adapter_label.clone())
    }

    fn resize(&mut self, logical_width: u32, logical_height: u32, scale_factor: f32) {
        self.rebuild_target_if_needed(logical_width, logical_height, scale_factor);
    }

    fn present_scene(
        &mut self,
        scene: &FrameScene,
        cursor_visible: bool,
        _row_damage: Option<&FrameRowDamage>,
    ) -> Result<ScenePresentSummary, String> {
        // 严格对齐本帧 `FrameScene` 逻辑尺寸，防止投影矩阵与 scissor 不一致导致的拉伸或裁切。
        let scene_logical_w = scene.size_px.width.round().max(1.0) as u32;
        let scene_logical_h = scene.size_px.height.round().max(1.0) as u32;
        self.rebuild_target_if_needed(scene_logical_w, scene_logical_h, self.scale_factor);

        let device_w = NonZeroU32::new(self.physical_width.max(1))
            .ok_or_else(|| "offscreen physical width is zero".to_string())?;
        let device_h = NonZeroU32::new(self.physical_height.max(1))
            .ok_or_else(|| "offscreen physical height is zero".to_string())?;
        let device_scale = DeviceScale::new(self.scale_factor).unwrap_or(DeviceScale::ONE);
        let surface = DrawableSurface::new(device_w, device_h, device_scale)
            .map_err(|e| format!("invalid offscreen DrawableSurface: {e:?}"))?;

        let content_w = scene.size_px.width.max(1.0);
        let content_h = scene.size_px.height.max(1.0);
        let content_size = GeometrySize::<LogicalPixels>::from_px(content_w, content_h)
            .map_err(|e| format!("invalid FrameScene logical size: {e:?}"))?;
        let extent = PresentationExtent::new(scene.presentation_id, content_size);
        let present_mapping = PresentMapping::top_left_clip(surface, extent);

        self.frame_gen = self.frame_gen.saturating_add(1);
        let graph = scene.to_scene_graph_with_allocator(
            &mut self.transform_allocator,
            None,
            0.0,
            cursor_visible,
            self.frame_gen,
            self.scale_factor,
        );
        let stats = self.renderer.render_scene_graph(
            &self.target_view,
            &graph,
            &mut self.glyph_atlas,
            present_mapping,
            cursor_visible,
            None,
        );
        self.has_rendered_frame = true;

        Ok(ScenePresentSummary {
            total_rows: stats.total_rows,
            compiled_rows: stats.compiled_rows,
            cached_rows: stats.cached_rows,
            gpu_adapter: Some(self.adapter_label.clone()),
        })
    }

    fn save_png(&mut self, path: &Path) -> Result<(), String> {
        if !self.has_rendered_frame {
            return Err("cannot export PNG before any FrameScene has been rendered".to_string());
        }
        readback_texture_to_png(
            self.renderer.device(),
            self.renderer.queue(),
            &self.target_texture,
            self.physical_width,
            self.physical_height,
            OFFSCREEN_FORMAT,
            path,
        )
    }

    fn handle_asset_command(&mut self, cmd: AssetCommand, image_metadata: &SharedImageRenderState) {
        match cmd {
            AssetCommand::ImageLoadFile {
                load,
                path,
                size,
                rotation,
                realization,
                colors,
                font,
                color_symbols,
                platform_colors,
                mask,
                animation,
                frame,
                sequence,
                limit,
                identity,
            } => {
                image_metadata.begin_image_load(load);
                self.renderer.load_image_file_with_id(
                    load,
                    &path,
                    size,
                    rotation,
                    realization,
                    colors,
                    font,
                    color_symbols,
                    platform_colors,
                    mask,
                    animation,
                    frame,
                    sequence,
                    identity,
                    limit,
                );
                self.publish_image_cache_usage(image_metadata);
            }
            AssetCommand::ImageLoadData {
                load,
                data,
                size,
                rotation,
                realization,
                colors,
                font,
                color_symbols,
                platform_colors,
                mask,
                animation,
                frame,
                sequence,
                limit,
                identity,
            } => {
                image_metadata.begin_image_load(load);
                let (data, resources) = match data {
                    neovm_core::emacs_core::image_catalog::ImageDataSource::Isolated(data) => {
                        (data, neomacs_renderer_wgpu::SvgResourceContext::Isolated)
                    }
                    neovm_core::emacs_core::image_catalog::ImageDataSource::WithBaseUri {
                        data,
                        base_uri,
                    } => (
                        data,
                        neomacs_renderer_wgpu::SvgResourceContext::BaseUri(
                            base_uri.as_utf8_str().unwrap_or_default().to_owned(),
                        ),
                    ),
                };
                self.renderer.load_image_data_with_id(
                    load,
                    data,
                    size,
                    rotation,
                    realization,
                    colors,
                    font,
                    color_symbols,
                    platform_colors,
                    mask,
                    animation,
                    frame,
                    sequence,
                    resources,
                    identity,
                    limit,
                );
                self.publish_image_cache_usage(image_metadata);
            }
            AssetCommand::ImageLoadArgb32 {
                load,
                data,
                width,
                height,
                stride,
            } => {
                image_metadata.begin_image_load(load);
                self.renderer
                    .load_image_argb32_with_id(load, &data, width, height, stride);
                self.publish_image_cache_usage(image_metadata);
            }
            AssetCommand::ImageLoadRgb24 {
                load,
                data,
                width,
                height,
                stride,
            } => {
                image_metadata.begin_image_load(load);
                self.renderer
                    .load_image_rgb24_with_id(load, &data, width, height, stride);
                self.publish_image_cache_usage(image_metadata);
            }
            AssetCommand::ImageRetire { image } => {
                image_metadata.clear_image_terminals(image);
                self.renderer.retire_image(image);
                self.publish_image_cache_usage(image_metadata);
            }
            AssetCommand::ImageFlush { image } => {
                image_metadata.clear_image_terminals(image);
                self.renderer.flush_image(image);
                self.publish_image_cache_usage(image_metadata);
            }
            AssetCommand::ClearImageCache { through, .. } => {
                self.renderer.clear_image_cache(through);
                self.publish_image_cache_usage(image_metadata);
            }
            AssetCommand::PublishImageCacheUsage { ack } => {
                self.publish_image_cache_usage(image_metadata);
                let _ = ack.send(());
            }
            AssetCommand::ImageSequenceRetire { retirement } => {
                self.renderer.retire_image_sequence(retirement);
            }
            _ => {}
        }
    }

    fn process_pending_assets(
        &mut self,
        image_metadata: &SharedImageRenderState,
    ) -> Vec<ImageStateEvent> {
        let events = self.renderer.process_pending_images();
        if events.is_empty() {
            return Vec::new();
        }
        let mut forwarded = Vec::new();
        for event in events {
            if let Some(state_event) =
                crate::render_thread::media::publish_image_cache_event(image_metadata, event)
            {
                forwarded.push(state_event);
            }
        }
        self.publish_image_cache_usage(image_metadata);
        forwarded
    }
}

fn compute_physical_size(logical_w: u32, logical_h: u32, scale_factor: f32) -> (u32, u32) {
    let pw = ((logical_w as f32) * scale_factor).round().max(1.0) as u32;
    let ph = ((logical_h as f32) * scale_factor).round().max(1.0) as u32;
    (pw, ph)
}

fn create_offscreen_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Neomacs Scene Offscreen Target"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// 创建纯无头 wgpu Device/Queue：默认硬件优先并在失败时自动回退软件光栅（lavapipe / WARP）。
fn create_headless_wgpu_device(
    force_software: bool,
) -> Result<(wgpu::AdapterInfo, Arc<wgpu::Device>, Arc<wgpu::Queue>), String> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());

    let adapter = if force_software {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
        .map_err(|e| format!("failed to find software fallback wgpu adapter: {e}"))?
    } else {
        match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: crate::gpu_power_preference(),
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })) {
            Ok(adapter) => adapter,
            Err(hw_err) => {
                tracing::info!(
                    target: "neomacs::scene_backend",
                    error = %hw_err,
                    "No hardware headless wgpu adapter available, falling back to software adapter"
                );
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                    ..Default::default()
                }))
                .map_err(|sw_err| {
                    format!(
                        "failed to find headless wgpu adapter (hw: {hw_err}; software fallback: {sw_err})"
                    )
                })?
            }
        }
    };

    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Neomacs Offscreen Scene Device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| format!("failed to create headless wgpu device ({}): {e}", info.name))?;

    Ok((info, Arc::new(device), Arc::new(queue)))
}

#[inline]
fn align_up(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment).saturating_mul(alignment)
}

/// 将 2D 离屏纹理按 256B 对齐读回 CPU 并编码为标准 RGBA PNG。
fn readback_texture_to_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    path: &Path,
) -> Result<(), String> {
    let bytes_per_pixel = 4u32;
    let unpadded_bytes_per_row = width.saturating_mul(bytes_per_pixel);
    let padded_bytes_per_row = align_up(
        unpadded_bytes_per_row,
        wgpu::COPY_BYTES_PER_ROW_ALIGNMENT,
    );
    let buffer_size = padded_bytes_per_row as u64 * height as u64;

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Neomacs Offscreen PNG Readback"),
        size: buffer_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Neomacs Offscreen PNG Readback Encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let submission = queue.submit(Some(encoder.finish()));

    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(std::time::Duration::from_secs(10)),
        })
        .map_err(|e| format!("offscreen readback poll failed: {e:?}"))?;
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .map_err(|e| format!("offscreen readback map channel failed: {e}"))?
        .map_err(|e| format!("offscreen readback map failed: {e}"))?;

    let is_bgra = matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    );
    let mut img = RgbaImage::new(width, height);
    {
        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .map_err(|e| format!("offscreen readback get_mapped_range failed: {e}"))?;
        let stride = padded_bytes_per_row as usize;
        for y in 0..height {
            let row = &mapped[y as usize * stride..y as usize * stride + unpadded_bytes_per_row as usize];
            for x in 0..width {
                let off = x as usize * 4;
                let px = if is_bgra {
                    Rgba([row[off + 2], row[off + 1], row[off], row[off + 3]])
                } else {
                    Rgba([row[off], row[off + 1], row[off + 2], row[off + 3]])
                };
                img.put_pixel(x, y, px);
            }
        }
    }
    readback.unmap();

    img.save(path)
        .map_err(|e| format!("failed to save offscreen PNG {}: {e}", path.display()))
}
