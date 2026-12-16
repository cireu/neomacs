//! 导出结构化时序 JSON 与零依赖单文件交互式 HTML 性能工作台。

use serde::Serialize;

use super::symbols::ResolvedSymbol;

/// 报告顶层摘要元数据。
#[derive(Debug, Clone, Serialize)]
pub struct ReportMeta {
    pub pid: u32,
    pub platform: &'static str,
    pub arch: &'static str,
    pub duration_us: u64,
    pub sample_hz: u32,
    pub alloc_stride_kb: u64,
    pub total_frames: usize,
    pub jank_16ms_frames: usize,
    pub jank_33ms_frames: usize,
    pub avg_fps: f64,
    pub frame_cpu_p50_us: u64,
    pub frame_cpu_p95_us: u64,
    pub frame_cpu_p99_us: u64,
    pub frame_cpu_max_us: u64,
    pub frame_e2e_p50_us: u64,
    pub frame_e2e_p95_us: u64,
    pub frame_e2e_p99_us: u64,
    pub frame_e2e_max_us: u64,
    pub cpu_intervals_count: usize,
    pub cpu_total_samples: u64,
    pub on_cpu_samples: u64,
    pub alloc_samples_count: usize,
    pub peak_rss_bytes: u64,
    pub peak_commit_bytes: u64,
    pub peak_rust_live_bytes: u64,
    pub total_rust_alloc_bytes: u64,
    pub total_rust_alloc_count: u64,
    pub gc_count: usize,
    pub gc_total_us: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ThreadSummary {
    pub tid: u32,
    pub role: String,
    pub order: u32,
    pub span_max_depth: u16,
    pub cpu_max_depth: u16,
    pub on_cpu_samples: u64,
    pub total_samples: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportAlignedFrame {
    pub seq: u64,
    pub pres_id: u64,
    pub mode: String,
    pub reasons: String,
    pub layout_start_us: Option<u64>,
    pub layout_end_us: Option<u64>,
    pub prepare_start_us: Option<u64>,
    pub prepare_end_us: Option<u64>,
    pub render_start_us: u64,
    pub present_end_us: u64,
    pub layout_us: u64,
    pub walk_us: u64,
    pub fontify_us: u64,
    pub fonts_pre_us: u64,
    pub phase_a_us: u64,
    pub gui_chrome_us: u64,
    pub display_when_us: u64,
    pub motion_hook_us: u64,
    pub finish_fonts_us: u64,
    pub commit_us: u64,
    pub q_lp_us: u64,
    pub prep_us: u64,
    pub scene_build_us: u64,
    pub q_pr_us: u64,
    pub acquire_us: u64,
    pub compile_us: u64,
    pub atlas_raster_us: u64,
    pub atlas_upload_us: u64,
    pub atlas_misses: u32,
    pub pack_upload_us: u64,
    pub encode_submit_us: u64,
    pub chrome_us: u64,
    pub present_us: u64,
    pub render_cpu_us: u64,
    pub total_cpu_us: u64,
    pub e2e_us: u64,
    pub draw_calls: u32,
    pub relaid_rows: u32,
    pub reused_rows: u32,
    pub retries: u32,
    pub rss_bytes: u64,
    pub rust_live_bytes: u64,
    pub lisp_live_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportMetricPoint {
    pub t_us: u64,
    pub proc_cpu_pct: f32,
    pub eval_cpu_pct: f32,
    pub render_cpu_pct: f32,
    pub rss_bytes: u64,
    pub commit_bytes: u64,
    pub rust_live_bytes: u64,
    pub rust_alloc_rate_mb_s: f32,
    pub lisp_live_bytes: u64,
    pub gc_collections: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportGcEvent {
    pub start_us: u64,
    pub end_us: u64,
    pub collections: u64,
    pub live_bytes: u64,
    pub total_allocated_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportSpan {
    pub tid: u32,
    pub cat: &'static str,
    pub depth: u16,
    pub s: u64,
    pub e: u64,
    pub pres: u64,
    pub alloc_b: u64,
    pub net_b: i64,
    pub alloc_n: u64,
    pub label: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportCpuInterval {
    pub tid: u32,
    pub s: u64,
    pub e: u64,
    pub n: u32,
    pub on_cpu: bool,
    pub stack: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportAllocSample {
    pub tid: u32,
    pub t: u64,
    pub bytes: u64,
    pub live: u64,
    pub stack: Vec<u32>,
}

/// 完整导出数据包（同时用于 `.json` 落盘和 `.html` 内嵌驱动前端画布）。
#[derive(Debug, Clone, Serialize)]
pub struct TimelineReportPayload {
    pub meta: ReportMeta,
    pub symbols: Vec<ResolvedSymbol>,
    pub threads: Vec<ThreadSummary>,
    pub frames: Vec<ExportAlignedFrame>,
    pub metrics: Vec<ExportMetricPoint>,
    pub gc_events: Vec<ExportGcEvent>,
    pub spans: Vec<ExportSpan>,
    pub cpu_intervals: Vec<ExportCpuInterval>,
    pub alloc_samples: Vec<ExportAllocSample>,
}

const HTML_TEMPLATE: &str = include_str!("timeline_template.html");

/// 将 payload 渲染为自包含单文件 HTML（零外部网络请求）。
pub fn render_self_contained_html(json_payload: &str) -> String {
    let safe_json = json_payload.replace("</", "<\\/");
    HTML_TEMPLATE.replace("__NEOMACS_TIMELINE_JSON_PAYLOAD__", &safe_json)
}
