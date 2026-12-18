//! Scene IR 可插拔消费后端（环境变量驱动，与窗口系统彻底解耦）。
//!
//! 架构分层：
//! ```text
//! Elisp / Layout ──► SealedFramePresentation ──► FrameScene (Scene IR) ──► SceneIrBackend
//!                                                                            ├─ Native (winit + swapchain)
//!                                                                            ├─ WgpuOffscreen (无头离屏纹理 -> PNG + JSON)
//!                                                                            └─ SceneDump (零 GPU -> JSON)
//! ```

mod cpu_raster;
mod host;
mod json_dump;
mod wgpu_offscreen;

pub use cpu_raster::CpuRasterSceneBackend;
pub use host::{SceneBackendHostError, run_scene_backend_loop};
pub use json_dump::JsonDumpSceneBackend;
pub use wgpu_offscreen::WgpuOffscreenSceneBackend;

use crate::render_thread::SharedImageRenderState;
use crate::thread_comm::{AssetCommand, ImageStateEvent};
use neomacs_display_protocol::scene_backend::{
    FrameOutputPaths, SceneBackendConfig, SceneBackendKind, SceneIrJsonSnapshot,
};
use neomacs_display_protocol::scene_ir::FrameScene;
use neomacs_renderer_wgpu::{FrameRowDamage, ImageDecoder};
use std::path::Path;

/// Scene IR 帧消费结果摘要（供宿主记录遥测与触发落盘）。
#[derive(Clone, Debug, Default)]
pub struct ScenePresentSummary {
    pub total_rows: u32,
    pub compiled_rows: u32,
    pub cached_rows: u32,
    pub gpu_adapter: Option<String>,
}

/// 面向不可变 `FrameScene` 的统一消费后端抽象。
///
/// 实现者不感知 `winit`、X11、Wayland、Win32 或 AppKit，仅按需消费 `FrameScene`
/// 并将结果渲染到离屏目标或导出为结构化产物。
pub trait SceneIrBackend {
    /// 后端标识名称（如 `"offscreen"`、`"dump"`）。
    fn name(&self) -> &'static str;

    /// 是否支持导出像素级 PNG 图像。
    fn supports_png(&self) -> bool {
        false
    }

    /// 后端使用的适配器描述（如 WGPU 适配器名 + 后端类型）。
    fn adapter_label(&self) -> Option<String> {
        None
    }

    /// 调整逻辑画布尺寸与缩放因子。
    fn resize(&mut self, logical_width: u32, logical_height: u32, scale_factor: f32);

    /// 消费一帧不可变 `FrameScene`。
    fn present_scene(
        &mut self,
        scene: &FrameScene,
        cursor_visible: bool,
        row_damage: Option<&FrameRowDamage>,
    ) -> Result<ScenePresentSummary, String>;

    /// 将当前离屏画布读回为 PNG 并写入指定路径（若后端支持）。
    fn save_png(&mut self, _path: &Path) -> Result<(), String> {
        Err(format!("scene backend '{}' does not support PNG export", self.name()))
    }

    /// 处理图像/资产加载命令（默认空实现；WGPU 离屏后端将其转发到内部图像缓存）。
    fn handle_asset_command(
        &mut self,
        _cmd: AssetCommand,
        _image_metadata: &SharedImageRenderState,
    ) {
    }

    /// 泵取后台解码完成但尚未上传 GPU 的图像。
    fn process_pending_assets(
        &mut self,
        _image_metadata: &SharedImageRenderState,
    ) -> Vec<ImageStateEvent> {
        Vec::new()
    }
}

/// 按 `SceneBackendConfig` 构造具体的无头 Scene IR 消费后端实例。
pub fn create_headless_scene_backend(
    config: &SceneBackendConfig,
    logical_width: u32,
    logical_height: u32,
    image_decoder: ImageDecoder,
) -> Result<Box<dyn SceneIrBackend>, String> {
    match config.kind {
        SceneBackendKind::WgpuOffscreen => {
            let backend = WgpuOffscreenSceneBackend::new(
                logical_width,
                logical_height,
                config.scale_factor,
                config.force_software_adapter,
                image_decoder,
            )?;
            Ok(Box::new(backend))
        }
        SceneBackendKind::CpuRaster => Ok(Box::new(CpuRasterSceneBackend::new(
            logical_width,
            logical_height,
            config.scale_factor,
        ))),
        SceneBackendKind::SceneDump => Ok(Box::new(JsonDumpSceneBackend::new(
            logical_width,
            logical_height,
            config.scale_factor,
        ))),
        SceneBackendKind::Native => Err(
            "create_headless_scene_backend called with SceneBackendKind::Native".to_string(),
        ),
    }
}

/// 确保目标文件父目录存在。
pub(crate) fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    Ok(())
}

/// 按已解析路径写出当前帧的 PNG 与结构化 Scene IR JSON（含可选 `latest.*` 副本）。
pub(crate) fn write_frame_artifacts(
    backend: &mut dyn SceneIrBackend,
    scene: &FrameScene,
    frame_index: u64,
    scale_factor: f32,
    paths: &FrameOutputPaths,
) -> Result<(), String> {
    if let Some(png_path) = paths.png.as_deref()
        && backend.supports_png()
    {
        ensure_parent_dir(png_path)?;
        backend.save_png(png_path)?;
        if let Some(latest_png) = paths.latest_png.as_deref() {
            ensure_parent_dir(latest_png)?;
            std::fs::copy(png_path, latest_png).map_err(|e| {
                format!(
                    "failed to update latest PNG {}: {e}",
                    latest_png.display()
                )
            })?;
        }
    }

    if let Some(json_path) = paths.json.as_deref() {
        ensure_parent_dir(json_path)?;
        let snapshot = SceneIrJsonSnapshot::from_scene(
            scene,
            backend.name(),
            backend.adapter_label(),
            frame_index,
            scale_factor,
        );
        let json = snapshot.to_json_pretty()?;
        std::fs::write(json_path, &json)
            .map_err(|e| format!("failed to write {}: {e}", json_path.display()))?;
        if let Some(latest_json) = paths.latest_json.as_deref() {
            ensure_parent_dir(latest_json)?;
            std::fs::write(latest_json, &json)
                .map_err(|e| format!("failed to write {}: {e}", latest_json.display()))?;
        }
    }

    Ok(())
}
