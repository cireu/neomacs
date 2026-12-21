//! Neomacs 统一工业级日志与轻量内存黑匣子底座。
//!
//! 两个初始化入口：
//! - [`init`]：供可执行程序（GUI / TUI / daemon / batch）在 `main` 入口调用，返回必须存活至退出的 [`LoggingGuard`]；
//! - [`init_for_tests`]：供单元与集成测试使用，接入 `TestWriter`（仅测试失败时输出）。
//!
//! 核心能力：
//! - **中心化 Target 与 `@preset` 预设**：见 [`targets`]，统一通过 `NEOMACS_LOG`（优先）或 `RUST_LOG` 控制；
//! - **过渡期旧环境变量集中映射**：无需在热路径重复 `env::var`；
//! - **双格式输出**：`NEOMACS_LOG_FORMAT=compact|json`（默认 `compact`）；
//! - **运行期动态热更新**：[`reload_filter`] 与 [`current_filter_spec`]；
//! - **有界大小轮转**：`NEOMACS_LOG_MAX_BYTES` / `NEOMACS_LOG_ROTATE_MB` 配合 `non_blocking` 后台线程异步写盘；
//! - **常驻内存环形黑匣子**：[`snapshot_recent_logs`] 零磁盘 I/O 捕获最近 `WARN`/`ERROR` 事件；
//! - **限流宏**：[`warn_once!`]、[`error_once!`]、[`warn_every_n!`]。

#![cfg_attr(not(test), warn(clippy::print_stderr, clippy::print_stdout))]

pub mod filter;
pub mod format;
pub mod ratelimit;
pub mod ring;
pub mod targets;
mod writer;

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use tracing_subscriber::Layer;
use tracing_subscriber::Registry;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::reload;
use tracing_subscriber::util::SubscriberInitExt;

pub use filter::{current_filter_spec, env_filter_spec, expand_presets, reload_filter};
pub use format::LogFormat;
pub use ring::{
    CURSOR_GEOMETRY_TARGET, RingLogRecord, clear_cursor_geometry_lines, clear_recent_logs,
    cursor_geometry_capture_enabled, recent_logs_capacity, set_cursor_geometry_capture,
    snapshot_cursor_geometry_lines, snapshot_recent_logs,
};

/// 进程默认日志输出目标策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogTarget {
    /// 写往 stdout（GUI / 构建工具）；若同时设置 `NEOMACS_LOG_FILE`，则 stdout 与文件双写。
    Stdout,
    /// 仅写往文件，永不写 stdout/stderr（避免破坏 TUI 终端屏幕）。未设 `NEOMACS_LOG_FILE` 时保持静默。
    File,
    /// 测试捕获写器（仅在测试失败时显现）；若设置 `NEOMACS_LOG_FILE` 则同时落盘。
    Test,
}

/// 进程级日志守卫：必须持有至 `main` 退出前，确保所有后台异步文件写器刷空队列。
#[must_use = "drop the LoggingGuard only at process exit; dropping early loses file log lines"]
pub struct LoggingGuard {
    _workers: Vec<tracing_appender::non_blocking::WorkerGuard>,
}

type BoxedLayer = Box<dyn Layer<Registry> + Send + Sync + 'static>;

static ACTIVE_FORMAT: OnceLock<LogFormat> = OnceLock::new();

/// 返回当前进程生效的日志格式。
pub fn current_log_format() -> LogFormat {
    *ACTIVE_FORMAT.get().unwrap_or(&LogFormat::Compact)
}

/// 为二进制入口初始化全进程 `tracing` 订阅器（幂等，仅首次调用生效）。
pub fn init(target: LogTarget) -> LoggingGuard {
    static INIT: OnceLock<()> = OnceLock::new();
    let mut workers: Vec<tracing_appender::non_blocking::WorkerGuard> = Vec::new();
    INIT.get_or_init(|| {
        install_first_panic_capture();
        workers = init_inner(target);
    });
    LoggingGuard { _workers: workers }
}

/// 为单元/集成测试初始化日志（幂等）。
pub fn init_for_tests() {
    let _ = init(LogTarget::Test);
}

/// 解析跨平台首条 panic 落盘路径（默认落入系统临时目录，可通过 `NEOMACS_PANIC_LOG` 覆盖）。
fn resolve_panic_log_path() -> PathBuf {
    if let Some(custom) = std::env::var_os("NEOMACS_PANIC_LOG")
        && !custom.is_empty()
    {
        return PathBuf::from(custom);
    }
    std::env::temp_dir().join("neomacs-first-panic.txt")
}

/// 安装首条 panic 裸写盘钩子（完全绕过 `tracing`，防止 unwind 期间二次 panic 遮蔽原始现场）。
fn install_first_panic_capture() {
    use std::io::Write as _;
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let panic_path = resolve_panic_log_path();
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&panic_path)
        {
            let loc = info
                .location()
                .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
                .unwrap_or_else(|| "<unknown>".to_string());
            let payload = info
                .payload()
                .downcast_ref::<&'static str>()
                .map(|s| (*s).to_string())
                .or_else(|| info.payload().downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "<non-string payload>".to_string());
            let thread_name = std::thread::current()
                .name()
                .unwrap_or("<unnamed>")
                .to_string();
            let _ = writeln!(
                f,
                "=== PANIC (pid={}, thread={}) ===\nAT: {}\nPAYLOAD: {}\nBACKTRACE:\n{}\n",
                std::process::id(),
                thread_name,
                loc,
                payload,
                std::backtrace::Backtrace::force_capture()
            );
            let _ = f.flush();
        }
        default_hook(info);
    }));
}

/// 解析主日志文件路径：`NEOMACS_LOG_FILE` 优先，其次兼容旧 `NEOMACS_LOG_TO_FILE=1`。
fn resolve_env_log_file() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("NEOMACS_LOG_FILE") {
        let path = PathBuf::from(path);
        if path.as_os_str().is_empty() {
            return None;
        }
        return Some(path);
    }
    let legacy = std::env::var("NEOMACS_LOG_TO_FILE")
        .map(|v| v == "1")
        .unwrap_or(false);
    if legacy {
        let pid = std::process::id();
        return Some(PathBuf::from(format!("neomacs-{pid}.log")));
    }
    None
}

/// 解析过渡期独立慢帧日志文件路径（`NEOMACS_RENDER_DEBUG_LOG` / `NEOMACS_SLOW_FRAME_LOG`）。
fn resolve_legacy_frame_log_file() -> Option<PathBuf> {
    std::env::var_os("NEOMACS_RENDER_DEBUG_LOG")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("NEOMACS_SLOW_FRAME_LOG").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
}

/// 解析单文件轮转字节上限（`NEOMACS_LOG_MAX_BYTES` 优先，其次 `NEOMACS_LOG_ROTATE_MB`；0 表示不截断）。
fn resolve_max_file_bytes() -> u64 {
    if let Ok(raw) = std::env::var("NEOMACS_LOG_MAX_BYTES")
        && let Ok(bytes) = raw.trim().parse::<u64>()
    {
        return bytes;
    }
    if let Ok(raw) = std::env::var("NEOMACS_LOG_ROTATE_MB")
        && let Ok(mb) = raw.trim().parse::<u64>()
    {
        return mb.saturating_mul(1024 * 1024);
    }
    0
}

fn make_reloadable_filter(
    initial: tracing_subscriber::EnvFilter,
) -> reload::Layer<tracing_subscriber::EnvFilter, Registry> {
    let (layer, handle) = reload::Layer::new(initial);
    filter::register_reload_handle(Box::new(move |new_filter| {
        handle
            .reload(new_filter.clone())
            .map_err(|err| format!("热更新日志过滤层失败: {err}"))
    }));
    layer
}

fn default_layer(
    target: LogTarget,
    fmt_kind: LogFormat,
    initial_filter: tracing_subscriber::EnvFilter,
) -> Option<BoxedLayer> {
    match target {
        LogTarget::Stdout => {
            let reload_filter = make_reloadable_filter(initial_filter);
            let layer = match fmt_kind {
                LogFormat::Compact => tracing_subscriber::fmt::layer()
                    .with_writer(std::io::stdout)
                    .with_ansi(std::io::stdout().is_terminal())
                    .with_filter(reload_filter)
                    .boxed(),
                LogFormat::Json => format::JsonEventLayer::new(std::io::stdout)
                    .with_filter(reload_filter)
                    .boxed(),
            };
            Some(layer)
        }
        LogTarget::File => None,
        LogTarget::Test => {
            let reload_filter = make_reloadable_filter(initial_filter);
            Some(
                tracing_subscriber::fmt::layer()
                    .with_test_writer()
                    .with_filter(reload_filter)
                    .boxed(),
            )
        }
    }
}

#[allow(clippy::print_stderr)] // 仅在日志文件本身无法打开时的启动告警，此时尚无文件层可用
fn open_async_file_layer(
    path: &Path,
    fmt_kind: LogFormat,
    initial_filter: tracing_subscriber::EnvFilter,
    max_bytes: u64,
) -> (
    Option<BoxedLayer>,
    Option<tracing_appender::non_blocking::WorkerGuard>,
) {
    match writer::SizeCappedRollingWriter::open(path, max_bytes) {
        Ok(rolling) => {
            let (nb_writer, worker_guard) = tracing_appender::non_blocking(rolling);
            let reload_filter = make_reloadable_filter(initial_filter);
            let layer = match fmt_kind {
                LogFormat::Compact => tracing_subscriber::fmt::layer()
                    .with_writer(nb_writer)
                    .with_ansi(false)
                    .with_filter(reload_filter)
                    .boxed(),
                LogFormat::Json => format::JsonEventLayer::new(nb_writer)
                    .with_filter(reload_filter)
                    .boxed(),
            };
            (Some(layer), Some(worker_guard))
        }
        Err(e) => {
            eprintln!(
                "warning: could not open log file {}: {e}; continuing without file output",
                path.display(),
            );
            (None, None)
        }
    }
}

/// 过渡期兼容层：若用户显式设置了 `NEOMACS_SLOW_FRAME_LOG` 或 `NEOMACS_RENDER_DEBUG_LOG`，
/// 使用独立异步 `non_blocking` 写线程仅接收 `neomacs::render::frame` 事件，彻底消灭渲染线程同步写盘抖动。
#[allow(clippy::print_stderr)]
fn open_legacy_frame_log_layer(
    path: &Path,
    fmt_kind: LogFormat,
    max_bytes: u64,
) -> (
    Option<BoxedLayer>,
    Option<tracing_appender::non_blocking::WorkerGuard>,
) {
    match writer::SizeCappedRollingWriter::open(path, max_bytes) {
        Ok(rolling) => {
            let (nb_writer, worker_guard) = tracing_appender::non_blocking(rolling);
            let want_trace = std::env::var("NEOMACS_RENDER_DEBUG")
                .ok()
                .is_some_and(|raw| targets::LegacyMatchRule::ContainsToken("log").matches(&raw));
            let level = if want_trace { "trace" } else { "info" };
            let spec = format!("off,{}={level}", targets::RENDER_FRAME);
            let frame_filter = tracing_subscriber::EnvFilter::new(spec);
            let layer = match fmt_kind {
                LogFormat::Compact => tracing_subscriber::fmt::layer()
                    .with_writer(nb_writer)
                    .with_ansi(false)
                    .with_filter(frame_filter)
                    .boxed(),
                LogFormat::Json => format::JsonEventLayer::new(nb_writer)
                    .with_filter(frame_filter)
                    .boxed(),
            };
            (Some(layer), Some(worker_guard))
        }
        Err(e) => {
            eprintln!(
                "warning: could not open frame trace log file {}: {e}",
                path.display(),
            );
            (None, None)
        }
    }
}

#[allow(clippy::print_stderr)] // 订阅器初始化失败时的兜底提示
fn init_inner(target: LogTarget) -> Vec<tracing_appender::non_blocking::WorkerGuard> {
    let fmt_kind = LogFormat::from_env();
    let _ = ACTIVE_FORMAT.set(fmt_kind);

    let (initial_filter, spec) = filter::build_initial_env_filter();
    filter::set_current_filter_spec(spec.clone());

    let max_bytes = resolve_max_file_bytes();
    let mut workers = Vec::new();
    let mut layers: Vec<BoxedLayer> = Vec::new();

    if let Some(layer) = default_layer(target, fmt_kind, initial_filter.clone()) {
        layers.push(layer);
    }

    let main_log_path = resolve_env_log_file();
    if let Some(path) = main_log_path.as_deref() {
        let (layer, guard) = open_async_file_layer(path, fmt_kind, initial_filter, max_bytes);
        if let Some(layer) = layer {
            layers.push(layer);
        }
        if let Some(guard) = guard {
            workers.push(guard);
        }
    }

    if let Some(frame_path) = resolve_legacy_frame_log_file()
        && main_log_path.as_deref() != Some(frame_path.as_path())
    {
        let (layer, guard) = open_legacy_frame_log_layer(&frame_path, fmt_kind, max_bytes);
        if let Some(layer) = layer {
            layers.push(layer);
        }
        if let Some(guard) = guard {
            workers.push(guard);
        }
    }

    // 常驻轻量内存黑匣子：零磁盘 I/O 收纳 WARN/ERROR 事件，供诊断服务与崩溃/卡顿现场拉取。
    layers.push(
        ring::FlightRingLayer
            .with_filter(ring::FlightRingFilter)
            .boxed(),
    );

    // 零开销按需捕获层：服务 `M-x neomacs-dump-display-state`。
    if filter::read_primary_log_env()
        .as_deref()
        .is_some_and(filter::spec_enables_cursor_geometry)
    {
        let _ = ring::set_cursor_geometry_capture(true);
    }
    layers.push(
        ring::CursorGeometryCaptureLayer
            .with_filter(ring::CursorGeometryCaptureFilter)
            .boxed(),
    );

    // 保留 `NEOVM_GC_TRACE=1` 独立 stderr 兼容层（列零格式不变，确保既有 GC pause 解析器零回归）。
    if std::env::var("NEOVM_GC_TRACE").as_deref() == Ok("1") {
        let layer = tracing_subscriber::fmt::layer()
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .without_time()
            .with_level(false)
            .with_target(false)
            .with_filter(tracing_subscriber::filter::filter_fn(|metadata| {
                metadata.is_event()
                    && ((metadata.target() == targets::GC
                        && metadata.fields().field("kind").is_some()
                        && metadata.fields().field("cycle").is_some())
                        || (metadata.target() == targets::GC_INCREMENTAL
                            && metadata.fields().field("kind").is_some()))
            }))
            .boxed();
        layers.push(layer);
    }

    let result = tracing_subscriber::registry().with(layers).try_init();
    if let Err(e) = result {
        eprintln!("warning: tracing subscriber init failed: {e}");
    }
    let _ = Ordering::Relaxed;
    workers
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::{CRANELIFT_CRATES, collect_legacy_directives_from, env_filter_spec_with_legacy, spec_enables_cursor_geometry};
    use crate::targets::LEGACY_ENV_MAPPINGS;
    use tracing_subscriber::EnvFilter;

    #[test]
    fn cursor_geometry_capture_is_off_by_default_and_toggles_live() {
        let subscriber = tracing_subscriber::registry()
            .with(
                tracing_subscriber::fmt::layer()
                    .with_test_writer()
                    .with_filter(EnvFilter::new("warn")),
            )
            .with(
                ring::CursorGeometryCaptureLayer
                    .with_filter(ring::CursorGeometryCaptureFilter),
            );

        tracing::subscriber::with_default(subscriber, || {
            set_cursor_geometry_capture(false);
            clear_cursor_geometry_lines();
            assert!(!cursor_geometry_capture_enabled());
            assert!(
                !tracing::enabled!(target: CURSOR_GEOMETRY_TARGET, tracing::Level::DEBUG),
                "默认 warn 过滤且未开启捕获时，cursor_geometry 必须处于关闭状态"
            );

            tracing::debug!(
                target: CURSOR_GEOMETRY_TARGET,
                "frame=1 stage=draw presentation=0 skipped=true"
            );
            assert!(snapshot_cursor_geometry_lines().is_empty());

            let prev = set_cursor_geometry_capture(true);
            assert!(!prev);
            assert!(cursor_geometry_capture_enabled());
            assert!(tracing::enabled!(
                target: CURSOR_GEOMETRY_TARGET,
                tracing::Level::DEBUG
            ));

            tracing::debug!(
                target: CURSOR_GEOMETRY_TARGET,
                "frame=1 stage=layout presentation=7 window=3 hscroll=0 vscroll=0"
            );
            tracing::debug!(
                target: CURSOR_GEOMETRY_TARGET,
                "frame=1 stage=draw presentation=7 window=3 drawn_in_row=true"
            );

            let lines = snapshot_cursor_geometry_lines();
            assert_eq!(lines.len(), 2);
            assert!(lines[0].contains("stage=layout presentation=7"));
            assert!(lines[1].contains("stage=draw presentation=7"));

            let was_enabled = set_cursor_geometry_capture(false);
            assert!(was_enabled);
            assert!(!cursor_geometry_capture_enabled());
            assert!(!tracing::enabled!(
                target: CURSOR_GEOMETRY_TARGET,
                tracing::Level::DEBUG
            ));
        });
    }

    #[test]
    fn rust_log_parser_detects_cursor_geometry_directives() {
        assert!(!spec_enables_cursor_geometry("warn"));
        assert!(!spec_enables_cursor_geometry(
            "info,neomacs::cursor_geometry=warn"
        ));
        assert!(spec_enables_cursor_geometry(
            "warn,neomacs::cursor_geometry=debug"
        ));
        assert!(spec_enables_cursor_geometry(
            "neomacs::cursor_geometry=trace"
        ));
        assert!(spec_enables_cursor_geometry("debug"));
        assert!(spec_enables_cursor_geometry("@all-debug"));
    }

    #[test]
    fn cranelift_targets_default_to_warn_under_a_plain_rust_log() {
        let spec = env_filter_spec(Some("info"));
        assert!(spec.starts_with("info"), "{spec}");
        for crate_name in CRANELIFT_CRATES {
            assert!(spec.contains(&format!("{crate_name}=warn")), "{spec}");
        }
    }

    #[test]
    fn absent_rust_log_is_warn_with_fontdb_at_error() {
        assert_eq!(env_filter_spec(None), "warn,fontdb=error");
    }

    #[test]
    fn fontdb_defaults_to_error_unless_rust_log_names_it() {
        let spec = env_filter_spec(Some("info"));
        assert!(spec.starts_with("info,"), "{spec}");
        assert!(spec.ends_with(",fontdb=error"), "{spec}");
        for named in [
            "fontdb=warn",
            "info,fontdb=warn",
            "info,fontdb::loader=debug",
            "info,-fontdb",
        ] {
            let spec = env_filter_spec(Some(named));
            assert!(!spec.contains("fontdb=error"), "{spec}");
            assert!(spec.starts_with(named), "{spec}");
        }
    }

    #[test]
    fn an_explicit_cranelift_directive_is_used_verbatim() {
        for spec in [
            "info,cranelift_jit=debug",
            "cranelift_codegen=trace",
            "warn,cranelift_jit::backend=info",
            "info,cranelift-jit=debug",
            "info,-cranelift_jit",
            "-cranelift_codegen",
        ] {
            assert_eq!(env_filter_spec(Some(spec)), format!("{spec},fontdb=error"));
        }
    }

    #[test]
    fn preset_expansion_and_legacy_mapping_work() {
        assert_eq!(expand_presets("@frame"), "warn,neomacs::render::frame=debug");
        assert_eq!(expand_presets("info,@gc"), "info,neovm::gc=debug");

        let legacy = collect_legacy_directives_from(LEGACY_ENV_MAPPINGS, |name| match name {
            "NEOMACS_OSR_DEBUG" => Some("1".to_string()),
            "NEOMACS_SLOW_FRAME_MS" => Some("16".to_string()),
            "NEOMACS_RENDER_DEBUG" => Some("hud,log".to_string()),
            _ => None,
        });
        assert!(legacy.contains(&"neovm::jit::osr=debug"));
        assert!(legacy.contains(&"neomacs::render::frame=info"));
        assert!(legacy.contains(&"neomacs::render::frame=trace"));

        let spec = env_filter_spec_with_legacy(Some("warn,neovm::jit::osr=off"), &legacy);
        assert!(spec.contains("neovm::jit::osr=off"));
        assert!(!spec.contains("neovm::jit::osr=debug"));
        assert!(spec.contains("neomacs::render::frame=info"));
    }

    #[test]
    fn flight_ring_captures_warn_and_error_with_typed_fields() {
        let subscriber = tracing_subscriber::registry()
            .with(ring::FlightRingLayer.with_filter(ring::FlightRingFilter));

        tracing::subscriber::with_default(subscriber, || {
            clear_recent_logs();
            tracing::info!(target: targets::RENDER_FRAME, e2e_us = 1234u64, "ignored info");
            tracing::warn!(target: targets::RENDER_FRAME, e2e_us = 24500u64, draws = 7u32, "slow frame");
            tracing::error!(target: targets::GC_PAUSE, pause_us = 5100u64, "long gc pause");

            let all = snapshot_recent_logs(0, None, None);
            assert_eq!(all.len(), 2);
            assert_eq!(all[0].level, "WARN");
            assert_eq!(all[0].target, targets::RENDER_FRAME);
            assert_eq!(all[0].fields.get("e2e_us"), Some(&serde_json::json!(24500)));
            assert_eq!(all[1].level, "ERROR");

            let only_err = snapshot_recent_logs(0, Some("error"), None);
            assert_eq!(only_err.len(), 1);
            assert_eq!(only_err[0].target, targets::GC_PAUSE);

            let only_render = snapshot_recent_logs(0, None, Some("neomacs::render"));
            assert_eq!(only_render.len(), 1);
            assert_eq!(only_render[0].target, targets::RENDER_FRAME);
        });
    }

    #[test]
    fn json_event_layer_emits_typed_jsonl() {
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct SharedBuf(Arc<Mutex<Vec<u8>>>);

        struct BufGuard(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for BufGuard {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for SharedBuf {
            type Writer = BufGuard;
            fn make_writer(&'a self) -> Self::Writer {
                BufGuard(Arc::clone(&self.0))
            }
        }

        let buf = SharedBuf::default();
        let subscriber = tracing_subscriber::registry()
            .with(format::JsonEventLayer::new(buf.clone()).with_filter(EnvFilter::new("debug")));

        tracing::subscriber::with_default(subscriber, || {
            tracing::warn!(
                target: targets::RENDER_FRAME,
                pres = 42u64,
                total_cpu_us = 18500u64,
                ok = true,
                "frame slow"
            );
        });

        let raw = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        let doc: serde_json::Value = serde_json::from_str(raw.trim()).unwrap();
        assert_eq!(doc["level"], "WARN");
        assert_eq!(doc["target"], targets::RENDER_FRAME);
        assert_eq!(doc["message"], "frame slow");
        assert_eq!(doc["fields"]["pres"], 42);
        assert_eq!(doc["fields"]["total_cpu_us"], 18500);
        assert_eq!(doc["fields"]["ok"], true);
    }

    #[test]
    fn rate_limit_macros_throttle_repeated_events() {
        let subscriber = tracing_subscriber::registry()
            .with(ring::FlightRingLayer.with_filter(ring::FlightRingFilter));

        tracing::subscriber::with_default(subscriber, || {
            clear_recent_logs();
            for _ in 0..5 {
                crate::warn_once!(target: targets::RENDER_ATLAS, "once-only");
            }
            for _ in 0..10 {
                crate::warn_every_n!(4, target: targets::RENDER_ATLAS, "periodic");
            }
            let logs = snapshot_recent_logs(0, None, Some(targets::RENDER_ATLAS));
            let once_cnt = logs
                .iter()
                .filter(|r| r.message.as_deref() == Some("once-only"))
                .count();
            let periodic_cnt = logs
                .iter()
                .filter(|r| r.message.as_deref() == Some("periodic"))
                .count();
            assert_eq!(once_cnt, 1);
            // seq = 0, 4, 8 -> 3 次
            assert_eq!(periodic_cnt, 3);
        });
    }

    #[test]
    fn size_capped_rolling_writer_rotates_and_bounds_disk_usage() {
        let dir = std::env::temp_dir().join(format!(
            "neomacs-logging-rot-test-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let main_file = dir.join("test.log");
        let backup_file = dir.join("test.log.1");
        let _ = std::fs::remove_file(&main_file);
        let _ = std::fs::remove_file(&backup_file);

        {
            use std::io::Write as _;
            let mut w = writer::SizeCappedRollingWriter::open(&main_file, 64).unwrap();
            for i in 0..10 {
                writeln!(w, "line-{i:02}-0123456789abcdef").unwrap();
            }
            w.flush().unwrap();
        }

        assert!(main_file.exists());
        assert!(backup_file.exists());
        let main_len = std::fs::metadata(&main_file).unwrap().len();
        assert!(main_len <= 64, "主日志文件应受限于上限: {main_len}");

        let _ = std::fs::remove_file(&main_file);
        let _ = std::fs::remove_file(&backup_file);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn cranelift_crate_list_covers_cargo_lock() {
        const LOCK: &str = include_str!("../../../Cargo.lock");
        let mut missing = Vec::new();
        for line in LOCK.lines() {
            let Some(name) = line.strip_prefix("name = \"cranelift-") else {
                continue;
            };
            let Some(name) = name.strip_suffix('"') else {
                continue;
            };
            let module = format!("cranelift_{}", name.replace('-', "_"));
            if !CRANELIFT_CRATES.contains(&module.as_str()) {
                missing.push(format!("cranelift-{name} -> {module}"));
            }
        }
        assert!(
            missing.is_empty(),
            "Cargo.lock has Cranelift crates missing from CRANELIFT_CRATES: {missing:?}"
        );
    }
}
