//! 纯 CPU SIMD Scene Graph IR v3 离屏消费后端（`NEOMACS_SCENE_BACKEND=cpu`）。
//!
//! 特点：
//! - **零 WGPU、零显卡、零显示服务器依赖**：完全基于 `neomacs-renderer-cpu`（`tiny-skia 0.12` SIMD + `wide::f32x4` + `rayon`）；
//! - 消费与 `WgpuOffscreenSceneBackend` 100% 相同的 Scene Graph IR v3，支持直接保存 PNG 并用于 GPU vs CPU 同帧像素对比验收。

use super::{SceneIrBackend, ScenePresentSummary};
use crate::render_thread::SharedImageRenderState;
use crate::thread_comm::AssetCommand;
use neomacs_display_protocol::scene_graph::TransformSlotAllocator;
use neomacs_display_protocol::scene_ir::FrameScene;
use neomacs_renderer_cpu::SceneCpuRenderer;
use neomacs_renderer_wgpu::FrameRowDamage;
use std::path::Path;

pub struct CpuRasterSceneBackend {
    renderer: SceneCpuRenderer,
    transform_allocator: TransformSlotAllocator,
    scale_factor: f32,
    frame_gen: u64,
    has_rendered_frame: bool,
}

impl CpuRasterSceneBackend {
    pub fn new(logical_width: u32, logical_height: u32, scale_factor: f32) -> Self {
        let sf = scale_factor.clamp(0.25, 8.0);
        tracing::info!(
            target: "neomacs::scene_backend",
            logical_width,
            logical_height,
            scale_factor = sf,
            "Initialized CpuRasterSceneBackend (zero-WGPU SIMD)"
        );
        Self {
            renderer: SceneCpuRenderer::new(logical_width.max(1), logical_height.max(1), sf),
            transform_allocator: TransformSlotAllocator::new(),
            scale_factor: sf,
            frame_gen: 0,
            has_rendered_frame: false,
        }
    }
}

impl SceneIrBackend for CpuRasterSceneBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn supports_png(&self) -> bool {
        true
    }

    fn adapter_label(&self) -> Option<String> {
        Some("CPU SIMD (tiny-skia 0.12 + wide f32x4)".to_string())
    }

    fn resize(&mut self, logical_width: u32, logical_height: u32, scale_factor: f32) {
        self.scale_factor = scale_factor.clamp(0.25, 8.0);
        self.renderer
            .resize(logical_width.max(1), logical_height.max(1), self.scale_factor);
    }

    fn present_scene(
        &mut self,
        scene: &FrameScene,
        cursor_visible: bool,
        _row_damage: Option<&FrameRowDamage>,
    ) -> Result<ScenePresentSummary, String> {
        let lw = scene.size_px.width.round().max(1.0) as u32;
        let lh = scene.size_px.height.round().max(1.0) as u32;
        self.renderer.resize(lw, lh, self.scale_factor);
        self.frame_gen = self.frame_gen.saturating_add(1);

        let graph = scene.to_scene_graph_with_allocator(
            &mut self.transform_allocator,
            None,
            0.0,
            cursor_visible,
            self.frame_gen,
            self.scale_factor,
        );
        let stats = self.renderer.render_scene_graph(&graph, None);
        self.has_rendered_frame = true;

        Ok(ScenePresentSummary {
            total_rows: stats.total_rows,
            compiled_rows: stats.compiled_rows,
            cached_rows: stats.cached_rows,
            gpu_adapter: self.adapter_label(),
        })
    }

    fn save_png(&mut self, path: &Path) -> Result<(), String> {
        if !self.has_rendered_frame {
            return Err("cannot export CPU PNG before any FrameScene has been rendered".to_string());
        }
        self.renderer.save_png(path)
    }

    fn handle_asset_command(&mut self, cmd: AssetCommand, image_metadata: &SharedImageRenderState) {
        match cmd {
            AssetCommand::ImageLoadFile { load, path, .. } => {
                image_metadata.begin_image_load(load);
                if let Ok(bytes) = neomacs_renderer_wgpu::ImageAssetManager::global()
                    .read_encoded_file(Path::new(&path))
                {
                    self.renderer
                        .images
                        .insert_encoded_bytes(load.image(), bytes.as_slice());
                }
            }
            AssetCommand::ImageLoadData { load, data, .. } => {
                image_metadata.begin_image_load(load);
                let bytes = match data {
                    neovm_core::emacs_core::image_catalog::ImageDataSource::Isolated(b)
                    | neovm_core::emacs_core::image_catalog::ImageDataSource::WithBaseUri {
                        data: b,
                        ..
                    } => b,
                };
                self.renderer.images.insert_encoded_bytes(load.image(), &bytes);
            }
            AssetCommand::ImageLoadArgb32 {
                load,
                data,
                width,
                height,
                stride,
            } => {
                image_metadata.begin_image_load(load);
                let w = width as usize;
                let h = height as usize;
                let s = stride as usize;
                let mut rgba = vec![0u8; w * h * 4];
                for y in 0..h {
                    for x in 0..w {
                        let si = y * s + x * 4;
                        let di = (y * w + x) * 4;
                        if si + 3 < data.len() {
                            rgba[di] = data[si + 2];
                            rgba[di + 1] = data[si + 1];
                            rgba[di + 2] = data[si];
                            rgba[di + 3] = data[si + 3];
                        }
                    }
                }
                self.renderer
                    .images
                    .insert_rgba8(load.image(), width, height, &rgba);
            }
            AssetCommand::ImageLoadRgb24 {
                load,
                data,
                width,
                height,
                stride,
            } => {
                image_metadata.begin_image_load(load);
                let w = width as usize;
                let h = height as usize;
                let s = stride as usize;
                let mut rgba = vec![255u8; w * h * 4];
                for y in 0..h {
                    for x in 0..w {
                        let si = y * s + x * 3;
                        let di = (y * w + x) * 4;
                        if si + 2 < data.len() {
                            rgba[di] = data[si];
                            rgba[di + 1] = data[si + 1];
                            rgba[di + 2] = data[si + 2];
                        }
                    }
                }
                self.renderer
                    .images
                    .insert_rgba8(load.image(), width, height, &rgba);
            }
            AssetCommand::ImageRetire { image } => {
                image_metadata.clear_image_terminals(image);
                self.renderer.images.remove(image);
            }
            AssetCommand::ImageFlush { image } => {
                image_metadata.clear_image_terminals(image);
                self.renderer.images.remove(image);
            }
            AssetCommand::ClearImageCache { .. } => {
                self.renderer.images.clear();
                let _ = neomacs_renderer_wgpu::ImageAssetManager::global().release_critical();
            }
            _ => {}
        }
    }
}
