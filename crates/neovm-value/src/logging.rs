//! 进程级日志初始化透传层。
//!
//! 实际实现已统一下沉至独立叶子 crate [`neomacs_logging`]，使 `neovm-*`、`neomacs-display-*`、
//! `neomacs-diagnostics` 与顶层 `neomacs` 共享同一套中心化 target 注册表、预设别名、
//! 结构化 JSONL 格式化、热更新过滤与轻量内存黑匣子环形缓冲。
//!
//! 本模块保留原有全部公开符号与 `init_for_tests` 测试可见性契约，保证全仓既有调用点零破坏。

pub use neomacs_logging::{
    CURSOR_GEOMETRY_TARGET, LogFormat, LogTarget, LoggingGuard, RingLogRecord,
    clear_cursor_geometry_lines, clear_recent_logs, current_filter_spec, current_log_format,
    cursor_geometry_capture_enabled, env_filter_spec, expand_presets, init, recent_logs_capacity,
    reload_filter, set_cursor_geometry_capture, snapshot_cursor_geometry_lines,
    snapshot_recent_logs, targets,
};

/// 供单元/集成测试调用的日志初始化入口（保留 B3 `test-support` 可见性门控）。
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn init_for_tests() {
    neomacs_logging::init_for_tests();
}
