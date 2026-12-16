//! 全链路帧对齐时序性能剖析器（`timeline-profiler`）。
//!
//! 通过编译特性 `--features timeline-profiler` 启用，并在运行时由环境变量
//! `NEOMACS_PROF_OUT=<path.html>`（或 `NEOMACS_PROF_ENABLE=1`）激活。
//! 未开启该编译特性时，所有接口均内联为空操作（零运行时开销）。

use crate::slow_frame_trace::{LayoutFrameTiming, PrepareFrameTiming, RenderFrameTiming};

/// Span 所属高层阶段类别。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanCategory {
    Eval,
    Gc,
    JitCompile,
    Layout,
    Prepare,
    Render,
    Gpu,
    Io,
}

impl SpanCategory {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eval => "eval",
            Self::Gc => "gc",
            Self::JitCompile => "jit_compile",
            Self::Layout => "layout",
            Self::Prepare => "prepare",
            Self::Render => "render",
            Self::Gpu => "gpu",
            Self::Io => "io",
        }
    }
}

/// 由宿主注入的只读 Lisp GC 状态快照，避免底层协议 crate 反向依赖 `neovm-*`。
#[derive(Debug, Clone, Copy, Default)]
pub struct LispGcStatus {
    pub collections: u64,
    pub live_bytes: u64,
    pub total_allocated_bytes: u64,
}

/// Lisp GC 状态读取回调类型。
pub type LispGcProvider = fn() -> LispGcStatus;

#[cfg(feature = "timeline-profiler")]
mod engine;
#[cfg(feature = "timeline-profiler")]
pub mod html_report;
#[cfg(feature = "timeline-profiler")]
pub mod sampler;
#[cfg(feature = "timeline-profiler")]
pub mod symbols;

#[cfg(not(feature = "timeline-profiler"))]
mod noop {
    use std::path::PathBuf;

    use super::{
        LayoutFrameTiming, LispGcProvider, PrepareFrameTiming, RenderFrameTiming, SpanCategory,
    };

    pub struct SpanGuard;

    impl SpanGuard {
        #[inline(always)]
        pub fn set_detail(&mut self, _detail: impl Into<String>) {}
    }

    #[inline(always)]
    pub fn init_from_env() {}

    #[inline(always)]
    pub const fn is_enabled() -> bool {
        false
    }

    #[inline(always)]
    pub fn now_us() -> u64 {
        0
    }

    #[inline(always)]
    pub fn register_current_thread(_role: &'static str) {}

    #[inline(always)]
    pub fn set_lisp_gc_provider(_provider: LispGcProvider) {}

    #[inline(always)]
    pub fn enter_span(_cat: SpanCategory, _label: &str, _pres_id: u64) -> SpanGuard {
        SpanGuard
    }

    #[inline(always)]
    pub fn record_instant_span(
        _cat: SpanCategory,
        _label: &str,
        _detail: &str,
        _start_us: u64,
        _end_us: u64,
        _pres_id: u64,
    ) {
    }

    #[inline(always)]
    pub fn record_gc_cycle(
        _duration_us: u64,
        _collections: u64,
        _live_bytes: u64,
        _total_allocated_bytes: u64,
    ) {
    }

    #[inline(always)]
    pub fn register_jit_code(_start_addr: usize, _code_len: usize, _tier: &str, _label: &str) {}

    #[inline(always)]
    pub fn record_aligned_frame(
        _pres_id: u64,
        _layout: Option<LayoutFrameTiming>,
        _prepare: Option<PrepareFrameTiming>,
        _render: &RenderFrameTiming,
    ) {
    }

    #[inline(always)]
    pub fn render_current_html() -> Result<String, String> {
        Err("binary built without `--features timeline-profiler`".to_string())
    }

    #[inline(always)]
    pub fn render_current_json() -> Result<String, String> {
        Err("binary built without `--features timeline-profiler`".to_string())
    }

    #[inline(always)]
    pub fn export_snapshot() -> Result<(PathBuf, PathBuf), String> {
        Err("binary built without `--features timeline-profiler`".to_string())
    }

    #[inline(always)]
    pub fn shutdown_and_export() {}
}

#[cfg(feature = "timeline-profiler")]
pub use engine::{
    SpanGuard, enter_span, export_snapshot, init_from_env, is_enabled, now_us,
    record_aligned_frame, record_gc_cycle, record_instant_span, register_current_thread,
    register_jit_code, render_current_html, render_current_json, set_lisp_gc_provider,
    shutdown_and_export,
};

#[cfg(not(feature = "timeline-profiler"))]
pub use noop::{
    SpanGuard, enter_span, export_snapshot, init_from_env, is_enabled, now_us,
    record_aligned_frame, record_gc_cycle, record_instant_span, register_current_thread,
    register_jit_code, render_current_html, render_current_json, set_lisp_gc_provider,
    shutdown_and_export,
};
