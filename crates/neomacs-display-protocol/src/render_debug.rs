//! Scene IR 渲染调试屏与分段耗时日志配置（通过环境变量 `NEOMACS_RENDER_DEBUG` 控制）。
//!
//! 未设置或关闭时全部为 `false`，运行时仅做一次 `OnceLock` 缓存读取，稳态零开销。
//!
//! 支持语法（逗号、冒号、分号或空白分隔，大小写不敏感）：
//! - `0` / `false` / `off` / `none` / 空：关闭全部调试能力
//! - `1` / `true` / `on`：默认启用 `damage + hud + log`
//! - `all`：启用 `damage + hud + boxes + log`
//! - `updates` / `damage` / `redraw` / `paint`：类 GTK 红色 damage 区域高亮
//! - `hud` / `stats` / `info`：右上角紧凑调试屏（含实时各阶段耗时与行缓存命中统计）
//! - `log` / `timing` / `time`：每帧分段耗时 debug 日志（layout / prepare / render / present）
//! - `boxes` / `windows` / `bounds`：叠加窗口 `outer_bounds` 与 `body_clip` 线框
//! - `-damage` / `no-damage`、`-hud` / `no-hud`、`-log` / `no-log`、`-boxes` / `no-boxes`：反向关闭单项
//! - `fade=<ms>`：高亮淡出时长（默认 350ms，范围 `0..=5000`）
//! - `no-fade` / `nofade` / `hold` / `instant`：等价于 `fade=0`（不触发淡出动画帧）
//! - `min_ms=<ms>` / `threshold=<ms>`：耗时日志最小触发阈值（默认 `0`，即每帧输出）

use std::sync::OnceLock;

/// 默认 damage 高亮淡出时长（毫秒），足以让肉眼看清单帧 16ms 局部刷新。
pub const DEFAULT_FADE_DURATION_MS: u32 = 350;
/// 允许配置的最大淡出时长（毫秒）。
pub const MAX_FADE_DURATION_MS: u32 = 5_000;

/// 渲染调试总配置（进程期通过环境变量一次性解析）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderDebugConfig {
    /// 是否绘制 Scene IR 行级 damage / 缓存未命中 / 平移 / 光标高亮框。
    pub show_damage: bool,
    /// 是否绘制右上角调试信息 HUD（路径、耗时、脏行/缓存统计、触发原因）。
    pub show_hud: bool,
    /// 是否叠加窗口外框与 `body_clip` 线框。
    pub show_boxes: bool,
    /// 是否输出每帧 Layout / Prepare / Render / Present 分段耗时 debug 日志。
    pub log_timing: bool,
    /// damage 高亮淡出时长（毫秒）；`0` 表示静态保留最近一帧，不额外请求淡出帧。
    pub fade_duration_ms: u32,
    /// 分段耗时日志的最小总耗时阈值（毫秒）；`0` 表示每帧均输出。
    pub log_min_ms: u64,
}

impl RenderDebugConfig {
    /// 全关闭配置。
    pub const fn disabled() -> Self {
        Self {
            show_damage: false,
            show_hud: false,
            show_boxes: false,
            log_timing: false,
            fade_duration_ms: DEFAULT_FADE_DURATION_MS,
            log_min_ms: 0,
        }
    }

    /// 是否启用了任意一项视觉调试屏覆盖层。
    #[inline(always)]
    pub const fn overlay_enabled(self) -> bool {
        self.show_damage || self.show_hud || self.show_boxes
    }

    /// 是否需要采集各阶段微秒耗时（日志或 HUD 展示任一开启即需采集）。
    #[inline(always)]
    pub const fn timing_needed(self) -> bool {
        self.log_timing || self.show_hud
    }

    /// 是否启用了任意调试功能。
    #[inline(always)]
    pub const fn any_enabled(self) -> bool {
        self.overlay_enabled() || self.log_timing
    }

    /// 纯函数解析 `NEOMACS_RENDER_DEBUG` 字符串，便于单元测试覆盖。
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Self::disabled();
        }

        let mut cfg = Self::disabled();
        let mut saw_any_enable = false;

        for token in trimmed.split(|c: char| c == ',' || c == ':' || c == ';' || c.is_whitespace())
        {
            if token.is_empty() {
                continue;
            }
            let lower = token.to_ascii_lowercase();
            match lower.as_str() {
                "0" | "false" | "off" | "none" => {
                    cfg = Self::disabled();
                    saw_any_enable = false;
                }
                "1" | "true" | "on" => {
                    cfg.show_damage = true;
                    cfg.show_hud = true;
                    cfg.log_timing = true;
                    saw_any_enable = true;
                }
                "all" => {
                    cfg.show_damage = true;
                    cfg.show_hud = true;
                    cfg.show_boxes = true;
                    cfg.log_timing = true;
                    saw_any_enable = true;
                }
                "updates" | "damage" | "redraw" | "paint" => {
                    cfg.show_damage = true;
                    saw_any_enable = true;
                }
                "-updates" | "-damage" | "no-updates" | "no-damage" => {
                    cfg.show_damage = false;
                }
                "hud" | "stats" | "info" => {
                    cfg.show_hud = true;
                    saw_any_enable = true;
                }
                "-hud" | "no-hud" => {
                    cfg.show_hud = false;
                }
                "boxes" | "windows" | "bounds" | "layout-boxes" => {
                    cfg.show_boxes = true;
                    saw_any_enable = true;
                }
                "-boxes" | "no-boxes" => {
                    cfg.show_boxes = false;
                }
                "log" | "timing" | "time" | "perf" => {
                    cfg.log_timing = true;
                    saw_any_enable = true;
                }
                "-log" | "no-log" | "-timing" | "no-timing" => {
                    cfg.log_timing = false;
                }
                "no-fade" | "nofade" | "hold" | "instant" => {
                    cfg.fade_duration_ms = 0;
                }
                _ => {
                    if let Some(val) = lower.strip_prefix("fade=") {
                        if let Ok(ms) = val.parse::<u32>() {
                            cfg.fade_duration_ms = ms.min(MAX_FADE_DURATION_MS);
                        }
                    } else if let Some(val) = lower
                        .strip_prefix("min_ms=")
                        .or_else(|| lower.strip_prefix("min-ms="))
                        .or_else(|| lower.strip_prefix("threshold="))
                        && let Ok(ms) = val.parse::<u64>()
                    {
                        cfg.log_min_ms = ms;
                        cfg.log_timing = true;
                        saw_any_enable = true;
                    }
                }
            }
        }

        if !saw_any_enable {
            return Self::disabled();
        }
        cfg
    }
}

static RENDER_DEBUG_CONFIG: OnceLock<RenderDebugConfig> = OnceLock::new();

/// 获取进程全局缓存的 `NEOMACS_RENDER_DEBUG` 解析结果。
#[inline(always)]
pub fn config() -> RenderDebugConfig {
    *RENDER_DEBUG_CONFIG.get_or_init(|| match std::env::var("NEOMACS_RENDER_DEBUG") {
        Ok(raw) => RenderDebugConfig::parse(&raw),
        Err(_) => RenderDebugConfig::disabled(),
    })
}

/// 零开销检查是否开启了视觉调试屏覆盖层。
#[inline(always)]
pub fn overlay_enabled() -> bool {
    config().overlay_enabled()
}

/// 零开销检查是否需要采集全链路分段耗时（日志或 HUD 任一开启）。
#[inline(always)]
pub fn timing_needed() -> bool {
    config().timing_needed()
}

/// 零开销检查是否开启了每帧耗时日志输出。
#[inline(always)]
pub fn log_enabled() -> bool {
    config().log_timing
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_disabled_values() {
        for raw in ["", "   ", "0", "false", "off", "none", "OFF"] {
            let cfg = RenderDebugConfig::parse(raw);
            assert!(!cfg.any_enabled(), "expected disabled for {raw:?}");
        }
    }

    #[test]
    fn parse_gtk_style_updates() {
        let cfg = RenderDebugConfig::parse("updates");
        assert!(cfg.show_damage);
        assert!(!cfg.show_hud);
        assert!(!cfg.show_boxes);
        assert!(!cfg.log_timing);
        assert_eq!(cfg.fade_duration_ms, DEFAULT_FADE_DURATION_MS);
    }

    #[test]
    fn parse_default_on_and_overrides() {
        let cfg = RenderDebugConfig::parse("1");
        assert!(cfg.show_damage && cfg.show_hud && cfg.log_timing && !cfg.show_boxes);

        let cfg_nolog = RenderDebugConfig::parse("1,no-log,fade=500");
        assert!(cfg_nolog.show_damage && cfg_nolog.show_hud && !cfg_nolog.log_timing);
        assert_eq!(cfg_nolog.fade_duration_ms, 500);
    }

    #[test]
    fn parse_all_and_log_threshold() {
        let cfg = RenderDebugConfig::parse("all,no-fade,min_ms=8");
        assert!(cfg.show_damage && cfg.show_hud && cfg.show_boxes && cfg.log_timing);
        assert_eq!(cfg.fade_duration_ms, 0);
        assert_eq!(cfg.log_min_ms, 8);

        let log_only = RenderDebugConfig::parse("log:min_ms=2");
        assert!(!log_only.overlay_enabled());
        assert!(log_only.log_timing);
        assert_eq!(log_only.log_min_ms, 2);
    }

    #[test]
    fn fade_duration_is_clamped() {
        let cfg = RenderDebugConfig::parse("damage,fade=999999");
        assert_eq!(cfg.fade_duration_ms, MAX_FADE_DURATION_MS);
    }
}
