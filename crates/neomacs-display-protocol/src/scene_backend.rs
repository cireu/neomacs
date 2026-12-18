//! Scene IR 消费后端配置（环境变量驱动，类似 Qt 的 `QT_QPA_PLATFORM`）
//! 以及面向自动化/LLM 视觉测试的结构化 Scene IR JSON 投影。
//!
//! 环境变量清单：
//! - `NEOMACS_SCENE_BACKEND`：
//!   - 未设置 / `native` / `window`：默认原生窗口后端（winit + swapchain）
//!   - `offscreen` / `wgpu-offscreen`：纯无头 WGPU 离屏 Scene IR 后端（零显示服务器）
//!   - `dump` / `scene-dump` / `null`：零 GPU 纯 CPU Scene IR 后端（仅消费并导出 JSON）
//! - `NEOMACS_OFFSCREEN_SIZE`：逻辑尺寸 `WxH` 或 `WxH@SCALE`（如 `1280x800`、`1280x800@2.0`）
//! - `NEOMACS_OFFSCREEN_SCALE`：DPI 缩放因子（如 `1.0` / `2.0`，覆盖默认 `1.0`）
//! - `NEOMACS_OFFSCREEN_OUTPUT`：输出 `.png` / `.json` 文件路径，或目录路径（按帧号递增落盘 + `latest.*`）
//! - `NEOMACS_OFFSCREEN_JSON`：是否在落盘 PNG 时同步导出结构化 `.scene.json`（默认开启，`0`/`false`/`off` 关闭）
//! - `NEOMACS_OFFSCREEN_SOFTWARE`：强制使用软件光栅回退适配器（Linux lavapipe / Windows DX12 WARP）
//! - `NEOMACS_OFFSCREEN_EXIT_AFTER_FRAMES`：可选，渲染满 N 帧后自动请求退出（便于零 `--eval` 截取首屏）

use crate::frame_glyphs::{CursorStyle, GlyphRowRole};
use crate::scene_ir::{FrameScene, RowSceneNode, WindowSceneNode};
use crate::types::{Color, Rect};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// 默认离屏逻辑宽度（像素）。
pub const DEFAULT_OFFSCREEN_WIDTH: u32 = 1280;
/// 默认离屏逻辑高度（像素）。
pub const DEFAULT_OFFSCREEN_HEIGHT: u32 = 800;

/// Scene IR 消费后端类型。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SceneBackendKind {
    /// 原生窗口后端（winit + swapchain）。
    #[default]
    Native,
    /// 纯无头 WGPU 离屏纹理渲染后端（不创建任何 OS 窗口）。
    WgpuOffscreen,
    /// 零 GPU 纯 CPU 软件光栅化渲染后端（直接消费 Scene Graph IR v3 输出像素 PNG）。
    CpuRaster,
    /// 零 GPU 纯 CPU Scene IR 消费后端（仅导出结构化 JSON，供 CI/LLM 断言）。
    SceneDump,
}

impl SceneBackendKind {
    /// 后端标准名称（用于日志与导出元数据）。
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::WgpuOffscreen => "offscreen",
            Self::CpuRaster => "cpu",
            Self::SceneDump => "dump",
        }
    }

    /// 是否为无头 Scene IR 后端（跳过 winit / 显示服务器初始化）。
    pub const fn is_headless(self) -> bool {
        !matches!(self, Self::Native)
    }
}

/// 离屏帧产物落盘目标。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SceneOutputTarget {
    /// 不自动落盘（仅驻留内存，等待显式快照调用）。
    #[default]
    None,
    /// 单文件模式：每次覆盖写出指定路径（以及同前缀 `.scene.json`）。
    SingleFile(PathBuf),
    /// 目录模式：按帧序号写出 `frame-0001.png`/`frame-0001.scene.json` 与 `latest.*`。
    Directory(PathBuf),
}

impl SceneOutputTarget {
    /// 计算第 `frame_index` 帧（1-based）对应的主输出路径与可选 `latest` 路径。
    pub fn resolve_paths(
        &self,
        frame_index: u64,
        want_png: bool,
        want_json: bool,
    ) -> FrameOutputPaths {
        match self {
            Self::None => FrameOutputPaths::default(),
            Self::SingleFile(path) => {
                let is_json_only = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("json"));
                let png = if want_png && !is_json_only {
                    Some(path.clone())
                } else {
                    None
                };
                let json = if !want_json && !is_json_only {
                    None
                } else if is_json_only {
                    Some(path.clone())
                } else {
                    Some(sidecar_scene_json_path(path))
                };
                FrameOutputPaths {
                    png,
                    json,
                    latest_png: None,
                    latest_json: None,
                }
            }
            Self::Directory(dir) => FrameOutputPaths {
                png: want_png.then(|| dir.join(format!("frame-{frame_index:04}.png"))),
                json: want_json.then(|| dir.join(format!("frame-{frame_index:04}.scene.json"))),
                latest_png: want_png.then(|| dir.join("latest.png")),
                latest_json: want_json.then(|| dir.join("latest.scene.json")),
            },
        }
    }
}

/// 单帧解析出的产物落盘路径集合。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameOutputPaths {
    pub png: Option<PathBuf>,
    pub json: Option<PathBuf>,
    pub latest_png: Option<PathBuf>,
    pub latest_json: Option<PathBuf>,
}

/// 给定主截图路径（如 `shot.png`），生成伴生 Scene IR JSON 路径（`shot.scene.json`）。
pub fn sidecar_scene_json_path(base: &Path) -> PathBuf {
    let mut name = base
        .file_stem()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("frame"));
    name.push(".scene.json");
    match base.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// 进程级 Scene IR 后端配置。
#[derive(Clone, Debug, PartialEq)]
pub struct SceneBackendConfig {
    pub kind: SceneBackendKind,
    /// 逻辑画布宽度（像素）。
    pub width: u32,
    /// 逻辑画布高度（像素）。
    pub height: u32,
    /// 用户是否显式指定了画布尺寸（为 true 时锁定并通知 Emacs 重排到该尺寸）。
    pub explicit_size: bool,
    /// 显示缩放因子（物理像素 / 逻辑像素）。
    pub scale_factor: f32,
    /// 自动落盘目标。
    pub output: SceneOutputTarget,
    /// 是否伴随导出结构化 `.scene.json`。
    pub export_json: bool,
    /// 是否强制使用 WGPU 软件光栅回退适配器。
    pub force_software_adapter: bool,
    /// 可选：渲染满 N 帧后自动触发退出。
    pub exit_after_frames: Option<u64>,
}

impl Default for SceneBackendConfig {
    fn default() -> Self {
        Self {
            kind: SceneBackendKind::Native,
            width: DEFAULT_OFFSCREEN_WIDTH,
            height: DEFAULT_OFFSCREEN_HEIGHT,
            explicit_size: false,
            scale_factor: 1.0,
            output: SceneOutputTarget::None,
            export_json: true,
            force_software_adapter: false,
            exit_after_frames: None,
        }
    }
}

impl SceneBackendConfig {
    /// 纯函数解析配置（便于单元测试覆盖，不读取全局环境）。
    pub fn parse(
        backend_raw: Option<&str>,
        size_raw: Option<&str>,
        scale_raw: Option<&str>,
        output_raw: Option<&str>,
        json_raw: Option<&str>,
        software_raw: Option<&str>,
        exit_after_raw: Option<&str>,
    ) -> Self {
        let mut cfg = Self::default();

        if let Some(raw) = backend_raw.map(str::trim).filter(|s| !s.is_empty()) {
            let lower = raw.to_ascii_lowercase();
            cfg.kind = match lower.as_str() {
                "native" | "window" | "winit" | "default" => SceneBackendKind::Native,
                "offscreen" | "wgpu-offscreen" | "headless" => SceneBackendKind::WgpuOffscreen,
                "cpu" | "software" | "cpu-raster" | "soft" => SceneBackendKind::CpuRaster,
                "dump" | "scene-dump" | "json" | "null" => SceneBackendKind::SceneDump,
                _ => SceneBackendKind::Native,
            };
        }

        if let Some(raw) = size_raw.map(str::trim).filter(|s| !s.is_empty())
            && let Some((w, h, inline_scale)) = parse_size_spec(raw)
        {
            cfg.width = w;
            cfg.height = h;
            cfg.explicit_size = true;
            if let Some(s) = inline_scale {
                cfg.scale_factor = s;
            }
        }

        if let Some(raw) = scale_raw.map(str::trim).filter(|s| !s.is_empty())
            && let Ok(scale) = raw.parse::<f32>()
            && scale.is_finite()
            && scale > 0.0
        {
            cfg.scale_factor = scale.clamp(0.25, 8.0);
        }

        if let Some(raw) = output_raw.map(str::trim).filter(|s| !s.is_empty()) {
            let path = PathBuf::from(raw);
            let is_file = path.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
                ext.eq_ignore_ascii_case("png") || ext.eq_ignore_ascii_case("json")
            });
            cfg.output = if is_file {
                SceneOutputTarget::SingleFile(path)
            } else {
                SceneOutputTarget::Directory(path)
            };
        }

        if let Some(raw) = json_raw.map(str::trim).filter(|s| !s.is_empty()) {
            cfg.export_json = parse_bool_flag(raw, true);
        }

        if let Some(raw) = software_raw.map(str::trim).filter(|s| !s.is_empty()) {
            cfg.force_software_adapter = parse_bool_flag(raw, false);
        }

        if let Some(raw) = exit_after_raw.map(str::trim).filter(|s| !s.is_empty())
            && let Ok(n) = raw.parse::<u64>()
            && n > 0
        {
            cfg.exit_after_frames = Some(n);
        }

        cfg
    }

    /// 获取进程全局缓存的环境变量配置。
    pub fn from_env() -> &'static Self {
        static CONFIG: OnceLock<SceneBackendConfig> = OnceLock::new();
        CONFIG.get_or_init(|| {
            let backend = std::env::var("NEOMACS_SCENE_BACKEND").ok();
            let size = std::env::var("NEOMACS_OFFSCREEN_SIZE").ok();
            let scale = std::env::var("NEOMACS_OFFSCREEN_SCALE").ok();
            let output = std::env::var("NEOMACS_OFFSCREEN_OUTPUT").ok();
            let json = std::env::var("NEOMACS_OFFSCREEN_JSON").ok();
            let software = std::env::var("NEOMACS_OFFSCREEN_SOFTWARE").ok();
            let exit_after = std::env::var("NEOMACS_OFFSCREEN_EXIT_AFTER_FRAMES").ok();
            Self::parse(
                backend.as_deref(),
                size.as_deref(),
                scale.as_deref(),
                output.as_deref(),
                json.as_deref(),
                software.as_deref(),
                exit_after.as_deref(),
            )
        })
    }

    /// 返回当前逻辑尺寸与缩放比对应的物理像素宽高（至少 1x1）。
    pub fn physical_size(&self) -> (u32, u32) {
        let pw = ((self.width as f32) * self.scale_factor).round().max(1.0) as u32;
        let ph = ((self.height as f32) * self.scale_factor).round().max(1.0) as u32;
        (pw, ph)
    }
}

fn parse_bool_flag(raw: &str, default: bool) -> bool {
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => default,
    }
}

fn parse_size_spec(raw: &str) -> Option<(u32, u32, Option<f32>)> {
    let (dims, scale) = match raw.split_once('@') {
        Some((d, s)) => {
            let parsed = s
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v.clamp(0.25, 8.0));
            (d.trim(), parsed)
        }
        None => (raw, None),
    };
    let (w_str, h_str) = dims.split_once('x').or_else(|| dims.split_once('X'))?;
    let w = w_str.trim().parse::<u32>().ok()?.clamp(64, 16384);
    let h = h_str.trim().parse::<u32>().ok()?.clamp(64, 16384);
    Some((w, h, scale))
}

// ============================================================================
// 结构化 Scene IR JSON 投影（供 CI / LLM 视觉与几何双模态验收）
// ============================================================================

/// 矩形几何 JSON 投影（逻辑像素，保留 2 位小数以提升可读性）。
#[derive(Clone, Debug, Serialize)]
pub struct SceneRectJson {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl From<Rect> for SceneRectJson {
    fn from(r: Rect) -> Self {
        Self {
            x: round2(r.x),
            y: round2(r.y),
            width: round2(r.width),
            height: round2(r.height),
        }
    }
}

/// 颜色十六进制编码（`#RRGGBB` 或 `#RRGGBBAA`）。
fn format_color_hex(c: Color) -> String {
    let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = (c.a.clamp(0.0, 1.0) * 255.0).round() as u8;
    if a == 255 {
        format!("#{r:02x}{g:02x}{b:02x}")
    } else {
        format!("#{r:02x}{g:02x}{b:02x}{a:02x}")
    }
}

#[inline]
fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn row_role_str(role: GlyphRowRole) -> &'static str {
    match role {
        GlyphRowRole::Text => "text",
        GlyphRowRole::ModeLine => "mode-line",
        GlyphRowRole::HeaderLine => "header-line",
        GlyphRowRole::TabLine => "tab-line",
        GlyphRowRole::Minibuffer => "minibuffer",
        GlyphRowRole::TabBar => "tab-bar",
    }
}

fn cursor_style_str(style: CursorStyle) -> &'static str {
    match style {
        CursorStyle::FilledBox => "box",
        CursorStyle::Bar(_) => "bar",
        CursorStyle::Hbar(_) => "hbar",
        CursorStyle::Hollow => "hollow",
    }
}

/// 单行 Scene IR 投影：保留逻辑角色、边界框、可读文本、字形与行内媒体几何。
#[derive(Clone, Debug, Serialize)]
pub struct SceneRowJson {
    pub role: &'static str,
    pub row_slot: u32,
    pub content_hash: u64,
    pub bounds: SceneRectJson,
    pub text: String,
    pub glyph_count: usize,
    pub bg_quad_count: usize,
    pub border_quad_count: usize,
    pub decoration_quad_count: usize,
    pub fringe_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<SceneImageJson>,
}

/// 行内图片原语投影。
#[derive(Clone, Debug, Serialize)]
pub struct SceneImageJson {
    pub image_id: u32,
    pub dst_rect: SceneRectJson,
}

/// 单个窗口 Scene IR 投影。
#[derive(Clone, Debug, Serialize)]
pub struct SceneWindowJson {
    pub window_id: i64,
    pub is_selected: bool,
    pub outer_bounds: SceneRectJson,
    pub body_clip: SceneRectJson,
    pub scroll_offset_x: f32,
    pub scroll_offset_y: f32,
    pub body_rows: Vec<SceneRowJson>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub chrome_rows: Vec<SceneRowJson>,
}

/// 光标投影。
#[derive(Clone, Debug, Serialize)]
pub struct SceneCursorJson {
    pub window_id: i64,
    pub active: bool,
    pub style: &'static str,
    pub bounds: SceneRectJson,
    pub color: String,
}

/// 场景构建复用统计投影。
#[derive(Clone, Debug, Serialize)]
pub struct SceneBuildStatsJson {
    pub total_rows: u32,
    pub reused_rows: u32,
    pub rebuilt_rows: u32,
}

/// 顶层 Scene IR 结构化快照（与离屏 PNG 一一对应）。
#[derive(Clone, Debug, Serialize)]
pub struct SceneIrJsonSnapshot {
    pub schema_version: u32,
    pub backend: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_adapter: Option<String>,
    pub frame_index: u64,
    pub presentation_id: u64,
    pub frame_id: u64,
    pub logical_size: [f32; 2],
    pub scale_factor: f32,
    pub char_width: f32,
    pub char_height: f32,
    pub font_pixel_size: f32,
    pub background: String,
    pub background_alpha: f32,
    pub build_stats: SceneBuildStatsJson,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub frame_chrome: Vec<SceneRowJson>,
    pub windows: Vec<SceneWindowJson>,
    pub cursors: Vec<SceneCursorJson>,
}

impl SceneIrJsonSnapshot {
    /// 从不可变 `FrameScene` 构建结构化 JSON 快照。
    pub fn from_scene(
        scene: &FrameScene,
        backend: &str,
        gpu_adapter: Option<String>,
        frame_index: u64,
        scale_factor: f32,
    ) -> Self {
        Self {
            schema_version: 1,
            backend: backend.to_string(),
            gpu_adapter,
            frame_index,
            presentation_id: scene.presentation_id.get(),
            frame_id: scene.frame_id.get(),
            logical_size: [round2(scene.size_px.width), round2(scene.size_px.height)],
            scale_factor,
            char_width: round2(scene.char_width),
            char_height: round2(scene.char_height),
            font_pixel_size: round2(scene.font_pixel_size),
            background: format_color_hex(scene.background),
            background_alpha: round2(scene.background_alpha),
            build_stats: SceneBuildStatsJson {
                total_rows: scene.build_stats.total_rows,
                reused_rows: scene.build_stats.reused_rows,
                rebuilt_rows: scene.build_stats.rebuilt_rows,
            },
            frame_chrome: scene
                .frame_chrome
                .iter()
                .map(|r| project_row(r))
                .collect(),
            windows: scene.windows.iter().map(project_window).collect(),
            cursors: scene
                .cursors
                .iter()
                .map(|c| SceneCursorJson {
                    window_id: c.window_id.get(),
                    active: c.active,
                    style: cursor_style_str(c.style),
                    bounds: SceneRectJson::from(Rect::new(c.x, c.y, c.width, c.height)),
                    color: format_color_hex(c.color),
                })
                .collect(),
        }
    }

    /// 序列化为格式化 JSON 文本。
    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("serialize SceneIrJsonSnapshot: {e}"))
    }
}

fn project_window(win: &WindowSceneNode) -> SceneWindowJson {
    SceneWindowJson {
        window_id: win.window_id.get(),
        is_selected: win.is_selected,
        outer_bounds: SceneRectJson::from(win.outer_bounds),
        body_clip: SceneRectJson::from(win.body_clip),
        scroll_offset_x: round2(win.scroll_offset_px.x),
        scroll_offset_y: round2(win.scroll_offset_px.y),
        body_rows: win.body_rows.iter().map(|r| project_row(r)).collect(),
        chrome_rows: win.chrome_rows.iter().map(|r| project_row(r)).collect(),
    }
}

fn project_row(row: &RowSceneNode) -> SceneRowJson {
    let mut text = String::with_capacity(row.primitives.text_glyphs.len());
    for g in &row.primitives.text_glyphs {
        if let Some(composed) = g.composed.as_deref() {
            text.push_str(composed);
        } else {
            text.push(g.ch);
        }
    }
    let images = row
        .primitives
        .images
        .iter()
        .map(|img| SceneImageJson {
            image_id: img.image_id.get(),
            dst_rect: SceneRectJson::from(img.dst_rect),
        })
        .collect();
    SceneRowJson {
        role: row_role_str(row.id.role),
        row_slot: row.id.row_slot,
        content_hash: row.content_hash,
        bounds: SceneRectJson::from(row.bounds),
        text,
        glyph_count: row.primitives.text_glyphs.len(),
        bg_quad_count: row.primitives.bg_quads.len(),
        border_quad_count: row.primitives.border_quads.len(),
        decoration_quad_count: row.primitives.decoration_quads.len(),
        fringe_count: row.primitives.fringes.len(),
        images,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_backend_variants_and_defaults() {
        let def = SceneBackendConfig::parse(None, None, None, None, None, None, None);
        assert_eq!(def.kind, SceneBackendKind::Native);
        assert!(!def.kind.is_headless());
        assert_eq!((def.width, def.height), (1280, 800));
        assert!(!def.explicit_size);
        assert_eq!(def.scale_factor, 1.0);
        assert!(def.export_json);

        let off = SceneBackendConfig::parse(
            Some("offscreen"),
            Some("1440x900@2.0"),
            None,
            Some("/tmp/shot.png"),
            Some("1"),
            Some("true"),
            Some("3"),
        );
        assert_eq!(off.kind, SceneBackendKind::WgpuOffscreen);
        assert!(off.kind.is_headless());
        assert_eq!((off.width, off.height), (1440, 900));
        assert!(off.explicit_size);
        assert_eq!(off.scale_factor, 2.0);
        assert_eq!(off.physical_size(), (2880, 1800));
        assert!(off.force_software_adapter);
        assert_eq!(off.exit_after_frames, Some(3));
        assert_eq!(
            off.output,
            SceneOutputTarget::SingleFile(PathBuf::from("/tmp/shot.png"))
        );

        let dump = SceneBackendConfig::parse(
            Some("scene-dump"),
            None,
            Some("1.5"),
            Some("/tmp/out_dir"),
            Some("0"),
            None,
            None,
        );
        assert_eq!(dump.kind, SceneBackendKind::SceneDump);
        assert_eq!(dump.scale_factor, 1.5);
        assert!(!dump.export_json);
        assert_eq!(
            dump.output,
            SceneOutputTarget::Directory(PathBuf::from("/tmp/out_dir"))
        );
    }

    #[test]
    fn output_target_resolves_single_file_and_directory_paths() {
        let single = SceneOutputTarget::SingleFile(PathBuf::from("artifacts/ci_shot.png"));
        let p = single.resolve_paths(1, true, true);
        assert_eq!(p.png, Some(PathBuf::from("artifacts/ci_shot.png")));
        assert_eq!(p.json, Some(PathBuf::from("artifacts/ci_shot.scene.json")));
        assert_eq!(p.latest_png, None);

        let dir = SceneOutputTarget::Directory(PathBuf::from("artifacts/shots"));
        let p2 = dir.resolve_paths(7, true, true);
        assert_eq!(p2.png, Some(PathBuf::from("artifacts/shots/frame-0007.png")));
        assert_eq!(
            p2.json,
            Some(PathBuf::from("artifacts/shots/frame-0007.scene.json"))
        );
        assert_eq!(p2.latest_png, Some(PathBuf::from("artifacts/shots/latest.png")));
        assert_eq!(
            p2.latest_json,
            Some(PathBuf::from("artifacts/shots/latest.scene.json"))
        );
    }
}
