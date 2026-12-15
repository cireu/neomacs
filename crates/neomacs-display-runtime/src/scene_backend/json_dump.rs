//! 零 GPU 纯 CPU Scene IR 消费后端（`NEOMACS_SCENE_BACKEND=dump`）。
//!
//! 不初始化任何图形驱动，直接消费 `FrameScene` 并由宿主输出结构化 `.scene.json`，
//! 适合极速 CI 布局回归断言与无 GPU/软件 Vulkan 的容器环境。

use super::{SceneIrBackend, ScenePresentSummary};
use neomacs_display_protocol::scene_ir::FrameScene;
use neomacs_renderer_wgpu::FrameRowDamage;

pub struct JsonDumpSceneBackend {
    logical_width: u32,
    logical_height: u32,
    scale_factor: f32,
}

impl JsonDumpSceneBackend {
    pub fn new(logical_width: u32, logical_height: u32, scale_factor: f32) -> Self {
        Self {
            logical_width: logical_width.max(1),
            logical_height: logical_height.max(1),
            scale_factor: scale_factor.max(0.25),
        }
    }
}

impl SceneIrBackend for JsonDumpSceneBackend {
    fn name(&self) -> &'static str {
        "dump"
    }

    fn supports_png(&self) -> bool {
        false
    }

    fn resize(&mut self, logical_width: u32, logical_height: u32, scale_factor: f32) {
        self.logical_width = logical_width.max(1);
        self.logical_height = logical_height.max(1);
        self.scale_factor = scale_factor.max(0.25);
    }

    fn present_scene(
        &mut self,
        scene: &FrameScene,
        _cursor_visible: bool,
        _row_damage: Option<&FrameRowDamage>,
    ) -> Result<ScenePresentSummary, String> {
        let total_rows = scene.build_stats.total_rows;
        let cached_rows = scene.build_stats.reused_rows;
        let compiled_rows = scene.build_stats.rebuilt_rows;
        tracing::debug!(
            target: "neomacs::scene_backend",
            width = self.logical_width,
            height = self.logical_height,
            scale = self.scale_factor,
            pres = scene.presentation_id.get(),
            total_rows,
            cached_rows,
            "SceneDump backend consumed FrameScene"
        );
        Ok(ScenePresentSummary {
            total_rows,
            compiled_rows,
            cached_rows,
            gpu_adapter: None,
        })
    }
}
