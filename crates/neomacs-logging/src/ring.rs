//! 进程内有界内存环形日志缓冲（轻量黑匣子底座）与光标几何零开销捕获层。
//!
//! 包含两条职责清晰的内存捕获能力：
//! 1. **通用黑匣子环形缓冲（`FlightRing`）**：常驻内存、零磁盘 I/O，默认只收纳 `WARN`/`ERROR` 事件
//!    （可通过 `NEOMACS_LOG_RING_CAP` 调节容量，默认 256，上限 8192），供 `neomacs-diagnostics`
//!    的 `/logs/recent` 端点及外部黑匣子在异常发生时瞬间拉取最近现场；
//! 2. **光标几何按需捕获（`CursorGeometryCapture`）**：100% 保留原有 `neomacs::cursor_geometry`
//!    零开销开关与 `VecDeque<String>` 快照语义，确保 `M-x neomacs-dump-display-state` 与 GUI 测试零回归。

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use parking_lot::Mutex;
use serde::Serialize;
use tracing::{Level, Subscriber};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::{Context, Filter};

use crate::format::{JsonFieldVisitor, current_thread_label, now_epoch_ms};
use crate::targets::CURSOR_GEOMETRY;

/// 保留原常量名，向后兼容 `neovm_value::logging::CURSOR_GEOMETRY_TARGET`。
pub const CURSOR_GEOMETRY_TARGET: &str = CURSOR_GEOMETRY;

// ============================================================================
// 1. 通用进程内黑匣子环形缓冲（FlightRing）
// ============================================================================

const DEFAULT_RING_CAP: usize = 256;
const MAX_RING_CAP: usize = 8192;

/// 内存环形缓冲中的单条结构化日志事件。
#[derive(Debug, Clone, Serialize)]
pub struct RingLogRecord {
    pub seq: u64,
    pub ts_epoch_ms: u64,
    pub mono_us: u64,
    pub level: String,
    pub target: String,
    pub thread: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, serde_json::Value>,
}

struct FlightRingState {
    cap: usize,
    entries: VecDeque<RingLogRecord>,
}

static PROCESS_START: OnceLock<Instant> = OnceLock::new();
static RING_SEQ: AtomicU64 = AtomicU64::new(1);
static FLIGHT_RING: OnceLock<Mutex<FlightRingState>> = OnceLock::new();

fn process_start() -> Instant {
    *PROCESS_START.get_or_init(Instant::now)
}

fn resolved_ring_cap() -> usize {
    std::env::var("NEOMACS_LOG_RING_CAP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(32, MAX_RING_CAP))
        .unwrap_or(DEFAULT_RING_CAP)
}

fn flight_ring() -> &'static Mutex<FlightRingState> {
    FLIGHT_RING.get_or_init(|| {
        let cap = resolved_ring_cap();
        Mutex::new(FlightRingState {
            cap,
            entries: VecDeque::with_capacity(cap),
        })
    })
}

/// 读取最近落入进程内环形缓冲的日志事件（按时间从旧到新排序）。
///
/// - `limit`：最多返回最近多少条（0 表示返回当前全部）；
/// - `min_level`：可选最低级别过滤（`"error"` / `"warn"` / `"info"` / `"debug"` / `"trace"`）；
/// - `target_prefix`：可选 target 前缀过滤（例如 `"neomacs::render"`）。
pub fn snapshot_recent_logs(
    limit: usize,
    min_level: Option<&str>,
    target_prefix: Option<&str>,
) -> Vec<RingLogRecord> {
    let min_rank = min_level.and_then(level_rank);
    let guard = flight_ring().lock();
    let mut matched: Vec<RingLogRecord> = guard
        .entries
        .iter()
        .filter(|rec| {
            if let Some(rank) = min_rank
                && level_rank(&rec.level).unwrap_or(0) < rank
            {
                return false;
            }
            if let Some(prefix) = target_prefix
                && !prefix.is_empty()
                && !rec.target.starts_with(prefix)
            {
                return false;
            }
            true
        })
        .cloned()
        .collect();
    if limit > 0 && matched.len() > limit {
        let drop_n = matched.len() - limit;
        matched.drain(0..drop_n);
    }
    matched
}

/// 清空进程内环形缓冲（主要用于单元测试与手动重置）。
pub fn clear_recent_logs() {
    flight_ring().lock().entries.clear();
}

/// 返回环形缓冲的当前配置容量。
pub fn recent_logs_capacity() -> usize {
    flight_ring().lock().cap
}

fn level_rank(level: &str) -> Option<u8> {
    match level.trim().to_ascii_lowercase().as_str() {
        "error" => Some(5),
        "warn" => Some(4),
        "info" => Some(3),
        "debug" => Some(2),
        "trace" => Some(1),
        _ => None,
    }
}

/// `FlightRing` 的零开销过滤器：常驻放行 `WARN`/`ERROR`，避免把 `DEBUG`/`TRACE` 热路径拉入锁内。
pub(crate) struct FlightRingFilter;

impl<S: Subscriber> Filter<S> for FlightRingFilter {
    fn enabled(&self, metadata: &tracing::Metadata<'_>, _ctx: &Context<'_, S>) -> bool {
        !metadata.is_span()
            && *metadata.level() <= Level::WARN
            && !metadata.target().starts_with("fontdb")
    }

    fn callsite_enabled(
        &self,
        metadata: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        if !metadata.is_span()
            && *metadata.level() <= Level::WARN
            && !metadata.target().starts_with("fontdb")
        {
            tracing::subscriber::Interest::always()
        } else {
            tracing::subscriber::Interest::never()
        }
    }

    fn max_level_hint(&self) -> Option<tracing::metadata::LevelFilter> {
        Some(tracing::metadata::LevelFilter::WARN)
    }
}

/// 写入有界内存环形缓冲的 `tracing_subscriber::Layer`。
pub(crate) struct FlightRingLayer;

impl<S: Subscriber> Layer<S> for FlightRingLayer {
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        let mut visitor = JsonFieldVisitor::default();
        event.record(&mut visitor);

        let fields: BTreeMap<String, serde_json::Value> = visitor.fields.into_iter().collect();
        let record = RingLogRecord {
            seq: RING_SEQ.fetch_add(1, Ordering::Relaxed),
            ts_epoch_ms: now_epoch_ms(),
            mono_us: process_start().elapsed().as_micros() as u64,
            level: meta.level().as_str().to_string(),
            target: meta.target().to_string(),
            thread: current_thread_label(),
            message: visitor.message,
            fields,
        };

        let mut ring = flight_ring().lock();
        if ring.entries.len() >= ring.cap {
            ring.entries.pop_front();
        }
        ring.entries.push_back(record);
    }
}

// ============================================================================
// 2. 光标几何按需零开销捕获层（向后兼容既有 API）
// ============================================================================

const CURSOR_GEOMETRY_RING_CAP: usize = 64;

static CURSOR_GEOMETRY_CAPTURE: AtomicBool = AtomicBool::new(false);
static CURSOR_GEOMETRY_RING: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();

fn cursor_geometry_ring() -> &'static Mutex<VecDeque<String>> {
    CURSOR_GEOMETRY_RING
        .get_or_init(|| Mutex::new(VecDeque::with_capacity(CURSOR_GEOMETRY_RING_CAP)))
}

/// 开启或关闭 `neomacs::cursor_geometry` DEBUG 事件的内存环形捕获。
pub fn set_cursor_geometry_capture(enabled: bool) -> bool {
    let previous = CURSOR_GEOMETRY_CAPTURE.swap(enabled, Ordering::SeqCst);
    if previous != enabled {
        tracing::callsite::rebuild_interest_cache();
    }
    previous
}

/// 查询 `neomacs::cursor_geometry` 捕获是否处于开启状态。
pub fn cursor_geometry_capture_enabled() -> bool {
    CURSOR_GEOMETRY_CAPTURE.load(Ordering::Relaxed)
}

/// 返回最近捕获的最多 64 条 `neomacs::cursor_geometry` 日志行（从旧到新）。
pub fn snapshot_cursor_geometry_lines() -> Vec<String> {
    cursor_geometry_ring().lock().iter().cloned().collect()
}

/// 清空 `neomacs::cursor_geometry` 捕获缓冲（供测试使用）。
pub fn clear_cursor_geometry_lines() {
    cursor_geometry_ring().lock().clear();
}

#[derive(Default)]
struct CursorGeometryMessageVisitor {
    message: Option<String>,
    extras: Vec<String>,
}

impl tracing::field::Visit for CursorGeometryMessageVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message = Some(format!("{value:?}"));
        } else {
            self.extras.push(format!("{}={value:?}", field.name()));
        }
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        } else {
            self.extras.push(format!("{}={value}", field.name()));
        }
    }
}

pub(crate) struct CursorGeometryCaptureFilter;

impl<S: Subscriber> Filter<S> for CursorGeometryCaptureFilter {
    fn enabled(&self, metadata: &tracing::Metadata<'_>, _ctx: &Context<'_, S>) -> bool {
        !metadata.is_span()
            && metadata.target() == CURSOR_GEOMETRY_TARGET
            && CURSOR_GEOMETRY_CAPTURE.load(Ordering::Relaxed)
    }

    fn callsite_enabled(
        &self,
        metadata: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        if !metadata.is_span()
            && metadata.target() == CURSOR_GEOMETRY_TARGET
            && CURSOR_GEOMETRY_CAPTURE.load(Ordering::Relaxed)
        {
            tracing::subscriber::Interest::always()
        } else {
            tracing::subscriber::Interest::never()
        }
    }

    fn max_level_hint(&self) -> Option<tracing::metadata::LevelFilter> {
        Some(tracing::metadata::LevelFilter::DEBUG)
    }
}

pub(crate) struct CursorGeometryCaptureLayer;

impl<S: Subscriber> Layer<S> for CursorGeometryCaptureLayer {
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
        if event.metadata().target() != CURSOR_GEOMETRY_TARGET {
            return;
        }
        let mut visitor = CursorGeometryMessageVisitor::default();
        event.record(&mut visitor);
        let line = match (visitor.message, visitor.extras.is_empty()) {
            (Some(msg), true) => msg,
            (Some(msg), false) => format!("{msg} {}", visitor.extras.join(" ")),
            (None, false) => visitor.extras.join(" "),
            (None, true) => return,
        };
        let mut ring = cursor_geometry_ring().lock();
        if ring.len() >= CURSOR_GEOMETRY_RING_CAP {
            ring.pop_front();
        }
        ring.push_back(line);
    }
}
