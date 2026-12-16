//! 全链路分段耗时追踪（统一服务 `NEOMACS_RENDER_DEBUG=log/hud` 与 `NEOMACS_SLOW_FRAME_MS`）。
//!
//! 将主线程（Layout）、准备线程（Prepare / Scene IR 构建）与渲染线程（Acquire / Scene IR 编译与打包上传 /
//! RenderPass 提交 / Chrome 覆盖 / Present）的微秒耗时按 `PresentationId` 聚合对齐：
//! - 未开启时通过 `OnceLock` 零开销短路；
//! - 支持持久 `BufWriter<File>` 写入独立日志文件（`NEOMACS_RENDER_DEBUG_LOG` / `NEOMACS_SLOW_FRAME_LOG`），
//!   避免 Windows 下逐帧开关文件引入 I/O 抖动；未指定文件时自动适配 `tracing`（`NEOMACS_LOG_FILE`）或 `stderr`；
//! - 进程退出时输出 P50 / P95 / P99 / Max 汇总统计；
//! - 同时提供无损 `peek_pre_render` 供视觉调试 HUD 在 `queue.present` 前实时展示本帧 Layout / Prepare 耗时。

use crate::frame_chrome::PresentationId;
use std::io::Write as _;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const RING_CAP: usize = 64;

/// 日志输出目标策略（进程期只判定一次）。
enum LogSinkKind {
    /// 写入独立持久缓冲文件（优先 `NEOMACS_RENDER_DEBUG_LOG`，其次 `NEOMACS_SLOW_FRAME_LOG`）。
    File(std::path::PathBuf),
    /// 写入 `tracing`（检测到 `NEOMACS_LOG_FILE` / `NEOMACS_LOG_TO_FILE` 时自动合流至主日志）。
    Tracing,
    /// 直接输出到 `stderr`。
    Stderr,
}

/// 分段采集配置（进程期只读环境变量一次）。
struct TraceConfig {
    /// 是否需要输出每帧日志行与退出汇总。
    emit_log: bool,
    /// 触发日志行的最小总 CPU 耗时（微秒）；`0` 表示每帧均输出。
    threshold_us: u64,
    /// 是否输出新版 `[render-debug]` 细粒度子阶段格式。
    detailed_format: bool,
    sink: LogSinkKind,
}

static TRACE_CONFIG: OnceLock<Option<TraceConfig>> = OnceLock::new();
static TRACE_STATE: OnceLock<Mutex<TraceState>> = OnceLock::new();

#[derive(Clone, Copy, Debug, Default)]
pub struct LayoutFrameTiming {
    pub layout_us: u64,
    pub snap_us: u64,
    pub comp_us: u64,
    pub walk_us: u64,
    /// `PreparedGuiChromeSemantics::collect` 与帧级 menu/tool/compact bar 布局耗时。
    pub gui_chrome_us: u64,
    /// 帧前 `sync_runtime_faces_for_frame` + `prepare_frame_font_inputs` + `realize_frame_fonts` 耗时。
    pub fonts_pre_us: u64,
    /// Phase A 窗口参数采集/分类/retained face admission/tab-bar 与 Phase B 重采集耗时。
    pub phase_a_us: u64,
    /// Prepass 与 Post-walk `rows_fontification.ensure`（`jit-lock`）耗时。
    pub fontify_us: u64,
    /// Pre-walk 与 Post-walk `display (when ...)` Lisp 求值耗时。
    pub display_when_us: u64,
    /// `resolve_leaf_window_start`、滚动钩子、`PlaceRelativeToPoint`、`minibuffer` 缩放与重采集耗时。
    pub motion_hook_us: u64,
    /// `finish_frame_output`（含 `realize_frame_fonts_with_body_cache`）耗时。
    pub finish_fonts_us: u64,
    /// 帧尾 `face_seal`、retained 矩阵克隆、`prepared_viewports.export` 与 presentation 封装耗时。
    pub commit_us: u64,
    /// 顶层 Redisplay 期间嵌套触发的 `SynchronousQuery`/`MiniPreparation` 累计耗时（辅助观测，不重复扣除）。
    pub nested_query_us: u64,
    pub nested_query_count: u32,
    pub full_windows: u32,
    pub relaid_rows: u32,
    pub reused_rows: u32,
    pub retries: u32,
    /// `'frame_layout` 整帧重试次数（不含首次尝试）。
    pub frame_retries: u32,
    pub retry_pt: u32,
    pub retry_meas: u32,
    pub retry_mis: u32,
    pub retry_prepass: u32,
    pub retry_effect: u32,
    pub overlay_full_retries: u32,
    pub cow_copies: u32,
    pub started_at: Option<Instant>,
    pub finished_at: Option<Instant>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PrepareFrameTiming {
    pub prep_us: u64,
    pub scene_build_us: u64,
    pub skipped_predecessor: bool,
    pub scene_rows: u32,
    pub scene_reused_rows: u32,
    pub started_at: Option<Instant>,
    pub finished_at: Option<Instant>,
}

#[derive(Clone, Debug, Default)]
pub struct RenderFrameTiming {
    pub mode: &'static str,
    /// `render_frame_window_contents_to_surface` 总耗时（微秒，兼容旧口径；不含 debug_overlay）。
    pub render_us: u64,
    /// `acquire_current_texture` 等待 swapchain / VSync 的耗时（微秒）。
    pub acquire_us: u64,
    /// Scene IR Stage 1 编译脏行 + Atlas 光栅化与合批上传耗时（微秒）。
    pub compile_us: u64,
    /// Scene IR Stage 2+3 打包实例 + GPU 缓冲上传耗时（微秒）。
    pub pack_upload_us: u64,
    /// Scene IR Stage 4 RenderPass 录制 + `queue.submit` 耗时（微秒）。
    pub encode_submit_us: u64,
    /// 子帧 / Chrome 栏 / 瞬态覆盖 / frame_post 耗时（微秒）。
    pub chrome_us: u64,
    /// 调试屏自身绘制耗时（微秒，单独记账、不计入 `render_us`）。
    pub debug_overlay_us: u64,
    pub atlas_misses: u32,
    pub atlas_raster_us: u64,
    pub atlas_upload_us: u64,
    pub atlas_upload_calls: u32,
    pub draw_calls: u32,
    pub scene_compiled_rows: u32,
    pub scene_cached_rows: u32,
    pub present_us: u64,
    /// 本帧触发原因（如 `"redisplay"` / `"cursor_animation"`）。
    pub reasons: String,
    pub render_started_at: Option<Instant>,
    pub present_finished_at: Option<Instant>,
    /// 为 true 时跳过日志输出与分位数累加（用于纯调试屏淡出动画帧）。
    pub suppress_log: bool,
}

/// 渲染前无损读取的同帧上游（Layout + Prepare）耗时快照，供 HUD 实时展示。
#[derive(Clone, Copy, Debug, Default)]
pub struct PreRenderTimingSnapshot {
    pub layout: Option<LayoutFrameTiming>,
    pub prepare: Option<PrepareFrameTiming>,
}

/// 聚合后的单帧端到端耗时明细（日志与测试共用）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameTimingSummary {
    pub layout_us: u64,
    pub layout_snap_us: u64,
    pub layout_comp_us: u64,
    pub layout_walk_us: u64,
    pub q_lp_us: u64,
    pub prep_us: u64,
    pub scene_build_us: u64,
    pub q_pr_us: u64,
    pub acquire_us: u64,
    pub render_cpu_us: u64,
    pub compile_us: u64,
    pub pack_upload_us: u64,
    pub encode_submit_us: u64,
    pub chrome_us: u64,
    pub debug_overlay_us: u64,
    pub present_us: u64,
    pub total_cpu_us: u64,
    pub e2e_us: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameSlot {
    pres_raw: u64,
    layout: Option<LayoutFrameTiming>,
    prepare: Option<PrepareFrameTiming>,
}

struct TraceState {
    slots: [FrameSlot; RING_CAP],
    next_slot: usize,
    file_writer: Option<std::io::BufWriter<std::fs::File>>,
    file_open_failed: bool,
    total_samples_us: Vec<u64>,
    e2e_samples_us: Vec<u64>,
    layout_samples_us: Vec<u64>,
    layout_other_samples_us: Vec<u64>,
    gui_chrome_samples_us: Vec<u64>,
    fonts_pre_samples_us: Vec<u64>,
    phase_a_samples_us: Vec<u64>,
    fontify_samples_us: Vec<u64>,
    display_when_samples_us: Vec<u64>,
    motion_hook_samples_us: Vec<u64>,
    finish_fonts_samples_us: Vec<u64>,
    commit_samples_us: Vec<u64>,
    nested_query_samples_us: Vec<u64>,
    prep_samples_us: Vec<u64>,
    render_samples_us: Vec<u64>,
    acquire_samples_us: Vec<u64>,
    compile_samples_us: Vec<u64>,
    atlas_samples_us: Vec<u64>,
    present_samples_us: Vec<u64>,
    total_draw_calls: u64,
    total_atlas_misses: u64,
    total_layout_retries: u64,
}

impl Default for TraceState {
    fn default() -> Self {
        Self {
            slots: [FrameSlot::default(); RING_CAP],
            next_slot: 0,
            file_writer: None,
            file_open_failed: false,
            total_samples_us: Vec::new(),
            e2e_samples_us: Vec::new(),
            layout_samples_us: Vec::new(),
            layout_other_samples_us: Vec::new(),
            gui_chrome_samples_us: Vec::new(),
            fonts_pre_samples_us: Vec::new(),
            phase_a_samples_us: Vec::new(),
            fontify_samples_us: Vec::new(),
            display_when_samples_us: Vec::new(),
            motion_hook_samples_us: Vec::new(),
            finish_fonts_samples_us: Vec::new(),
            commit_samples_us: Vec::new(),
            nested_query_samples_us: Vec::new(),
            prep_samples_us: Vec::new(),
            render_samples_us: Vec::new(),
            acquire_samples_us: Vec::new(),
            compile_samples_us: Vec::new(),
            atlas_samples_us: Vec::new(),
            present_samples_us: Vec::new(),
            total_draw_calls: 0,
            total_atlas_misses: 0,
            total_layout_retries: 0,
        }
    }
}

impl TraceState {
    fn find_or_alloc(&mut self, pres_raw: u64) -> &mut FrameSlot {
        if pres_raw != 0
            && let Some(idx) = self.slots.iter().position(|s| s.pres_raw == pres_raw)
        {
            return &mut self.slots[idx];
        }
        let idx = self.next_slot % RING_CAP;
        self.next_slot = self.next_slot.wrapping_add(1);
        self.slots[idx] = FrameSlot {
            pres_raw,
            layout: None,
            prepare: None,
        };
        &mut self.slots[idx]
    }

    fn peek_slot(&self, pres_raw: u64) -> Option<FrameSlot> {
        if pres_raw == 0 {
            return None;
        }
        self.slots.iter().find(|s| s.pres_raw == pres_raw).copied()
    }

    fn take_slot(&mut self, pres_raw: u64) -> Option<FrameSlot> {
        if pres_raw == 0 {
            return None;
        }
        let idx = self.slots.iter().position(|s| s.pres_raw == pres_raw)?;
        let slot = self.slots[idx];
        self.slots[idx] = FrameSlot::default();
        Some(slot)
    }

    fn write_to_file(&mut self, path: &std::path::Path, line: &str) -> bool {
        if self.file_open_failed {
            return false;
        }
        if self.file_writer.is_none() {
            match std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                Ok(file) => {
                    self.file_writer = Some(std::io::BufWriter::with_capacity(16 * 1024, file));
                }
                Err(_) => {
                    self.file_open_failed = true;
                    return false;
                }
            }
        }
        if let Some(writer) = self.file_writer.as_mut() {
            let _ = writeln!(writer, "{line}");
            let _ = writer.flush();
            return true;
        }
        false
    }
}

fn config() -> Option<&'static TraceConfig> {
    TRACE_CONFIG
        .get_or_init(|| {
            let dbg = crate::render_debug::config();
            let slow_ms = std::env::var("NEOMACS_SLOW_FRAME_MS")
                .ok()
                .and_then(|raw| raw.trim().parse::<u64>().ok());

            let emit_log = dbg.log_timing || slow_ms.is_some();
            if !emit_log && !dbg.show_hud {
                return None;
            }

            let threshold_ms = match (dbg.log_timing, slow_ms) {
                (true, Some(s)) => dbg.log_min_ms.min(s),
                (true, None) => dbg.log_min_ms,
                (false, Some(s)) => s,
                (false, None) => u64::MAX,
            };

            let log_path = std::env::var_os("NEOMACS_RENDER_DEBUG_LOG")
                .filter(|v| !v.is_empty())
                .or_else(|| std::env::var_os("NEOMACS_SLOW_FRAME_LOG").filter(|v| !v.is_empty()))
                .map(std::path::PathBuf::from);

            let sink = if let Some(path) = log_path {
                LogSinkKind::File(path)
            } else if dbg.log_timing
                && (std::env::var_os("NEOMACS_LOG_FILE").is_some_and(|v| !v.is_empty())
                    || std::env::var_os("NEOMACS_LOG_TO_FILE").is_some_and(|v| !v.is_empty()))
            {
                LogSinkKind::Tracing
            } else {
                LogSinkKind::Stderr
            };

            Some(TraceConfig {
                emit_log,
                threshold_us: threshold_ms.saturating_mul(1000),
                detailed_format: dbg.log_timing,
                sink,
            })
        })
        .as_ref()
}

/// 零开销检查是否启用全链路耗时打点（`NEOMACS_RENDER_DEBUG=log/hud` 或 `NEOMACS_SLOW_FRAME_MS`）。
#[inline(always)]
pub fn is_enabled() -> bool {
    config().is_some() || crate::timeline_profiler::is_enabled()
}

fn state() -> &'static Mutex<TraceState> {
    TRACE_STATE.get_or_init(|| Mutex::new(TraceState::default()))
}

fn emit_line_with_state(cfg: &TraceConfig, st: &mut TraceState, line: &str) {
    match &cfg.sink {
        LogSinkKind::File(path) => {
            if !st.write_to_file(path, line) {
                eprintln!("{line}");
            }
        }
        LogSinkKind::Tracing => {
            tracing::info!(target: "neomacs::render_debug", "{line}");
        }
        LogSinkKind::Stderr => {
            eprintln!("{line}");
        }
    }
}

fn percentile_us(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (sorted.len().saturating_sub(1)) * pct / 100;
    sorted[idx]
}

fn delta_us(earlier: Option<Instant>, later: Option<Instant>) -> u64 {
    match (earlier, later) {
        (Some(a), Some(b)) => b.saturating_duration_since(a).as_micros() as u64,
        _ => 0,
    }
}

/// 纯函数：根据三段记录汇总单帧 CPU 耗时、队列等待与真实端到端 wall-clock 耗时。
pub fn compute_timing_summary(
    layout: Option<LayoutFrameTiming>,
    prepare: Option<PrepareFrameTiming>,
    render: &RenderFrameTiming,
) -> FrameTimingSummary {
    let l = layout.unwrap_or_default();
    let p = prepare.unwrap_or_default();
    let q_lp_us = delta_us(l.finished_at, p.started_at);
    let q_pr_us = delta_us(p.finished_at, render.render_started_at);
    let render_cpu_us = render.render_us.saturating_sub(render.acquire_us);
    let total_cpu_us = l
        .layout_us
        .saturating_add(p.prep_us)
        .saturating_add(render_cpu_us)
        .saturating_add(render.present_us);

    let e2e_origin = l.started_at.or(p.started_at).or(render.render_started_at);
    let e2e_us = delta_us(e2e_origin, render.present_finished_at).max(total_cpu_us);

    FrameTimingSummary {
        layout_us: l.layout_us,
        layout_snap_us: l.snap_us,
        layout_comp_us: l.comp_us,
        layout_walk_us: l.walk_us,
        q_lp_us,
        prep_us: p.prep_us,
        scene_build_us: p.scene_build_us,
        q_pr_us,
        acquire_us: render.acquire_us,
        render_cpu_us,
        compile_us: render.compile_us,
        pack_upload_us: render.pack_upload_us,
        encode_submit_us: render.encode_submit_us,
        chrome_us: render.chrome_us,
        debug_overlay_us: render.debug_overlay_us,
        present_us: render.present_us,
        total_cpu_us,
        e2e_us,
    }
}

/// 格式化单帧详细 `[render-debug]` 日志行（毫秒保留 2 位小数，便于肉眼阅读与脚本解析）。
pub fn format_detailed_frame_line(
    pres: PresentationId,
    l: &LayoutFrameTiming,
    p: &PrepareFrameTiming,
    r: &RenderFrameTiming,
    s: &FrameTimingSummary,
) -> String {
    let layout_other_us = l
        .layout_us
        .saturating_sub(l.snap_us)
        .saturating_sub(l.comp_us)
        .saturating_sub(l.walk_us);
    let layout_rem_us = layout_other_us
        .saturating_sub(l.gui_chrome_us)
        .saturating_sub(l.fonts_pre_us)
        .saturating_sub(l.phase_a_us)
        .saturating_sub(l.fontify_us)
        .saturating_sub(l.display_when_us)
        .saturating_sub(l.motion_hook_us)
        .saturating_sub(l.finish_fonts_us)
        .saturating_sub(l.commit_us);
    let ret_detail = if l.retries > 0
        || l.frame_retries > 0
        || l.retry_prepass > 0
        || l.retry_effect > 0
    {
        format!(
            "{}(fr={} pt={} ms={} mi={} pp={} ef={})",
            l.retries,
            l.frame_retries,
            l.retry_pt,
            l.retry_meas,
            l.retry_mis,
            l.retry_prepass,
            l.retry_effect,
        )
    } else {
        "0".to_string()
    };
    let why = if r.reasons.is_empty() {
        "-"
    } else {
        r.reasons.as_str()
    };
    let atlas_total_us = r.atlas_raster_us.saturating_add(r.atlas_upload_us);
    format!(
        "[render-debug] pres={} path={} why={} cpu={:.2}ms e2e={:.2}ms | layout={:.2}ms(snap={:.2} comp={:.2} walk={:.2} other={:.2}[gchr={:.2} fpre={:.2} pha={:.2} fnt={:.2} dwh={:.2} mot={:.2} ffin={:.2} cmt={:.2} rem={:.2} nq={:.2}/{}] rows={}/{} full={} ret={}) | q_lp={:.2}ms prep={:.2}ms(build={:.2} scene={}/{} skip={}) q_pr={:.2}ms | render={:.2}ms(acq={:.2} cmp={:.2} pack={:.2} enc={:.2} chr={:.2} atlas={:.2}/{}m/{}u gpu={}/{}) present={:.2}ms dbg={:.2}ms draws={}",
        pres.get(),
        r.mode,
        why,
        s.total_cpu_us as f64 / 1000.0,
        s.e2e_us as f64 / 1000.0,
        s.layout_us as f64 / 1000.0,
        s.layout_snap_us as f64 / 1000.0,
        s.layout_comp_us as f64 / 1000.0,
        s.layout_walk_us as f64 / 1000.0,
        layout_other_us as f64 / 1000.0,
        l.gui_chrome_us as f64 / 1000.0,
        l.fonts_pre_us as f64 / 1000.0,
        l.phase_a_us as f64 / 1000.0,
        l.fontify_us as f64 / 1000.0,
        l.display_when_us as f64 / 1000.0,
        l.motion_hook_us as f64 / 1000.0,
        l.finish_fonts_us as f64 / 1000.0,
        l.commit_us as f64 / 1000.0,
        layout_rem_us as f64 / 1000.0,
        l.nested_query_us as f64 / 1000.0,
        l.nested_query_count,
        l.relaid_rows,
        l.relaid_rows.saturating_add(l.reused_rows),
        l.full_windows,
        ret_detail,
        s.q_lp_us as f64 / 1000.0,
        s.prep_us as f64 / 1000.0,
        s.scene_build_us as f64 / 1000.0,
        p.scene_rows.saturating_sub(p.scene_reused_rows),
        p.scene_rows,
        u8::from(p.skipped_predecessor),
        s.q_pr_us as f64 / 1000.0,
        s.render_cpu_us as f64 / 1000.0,
        s.acquire_us as f64 / 1000.0,
        s.compile_us as f64 / 1000.0,
        s.pack_upload_us as f64 / 1000.0,
        s.encode_submit_us as f64 / 1000.0,
        s.chrome_us as f64 / 1000.0,
        atlas_total_us as f64 / 1000.0,
        r.atlas_misses,
        r.atlas_upload_calls,
        r.scene_compiled_rows,
        r.scene_compiled_rows.saturating_add(r.scene_cached_rows),
        s.present_us as f64 / 1000.0,
        s.debug_overlay_us as f64 / 1000.0,
        r.draw_calls,
    )
}

/// 汇总已采集帧的统计摘要（在渲染线程退出或 Benchmark 结束时调用）。
pub fn flush_summary() {
    let Some(cfg) = config() else {
        return;
    };
    if !cfg.emit_log {
        return;
    }
    let Ok(mut st) = state().lock() else {
        return;
    };
    if st.total_samples_us.is_empty() {
        return;
    }
    st.total_samples_us.sort_unstable();
    st.e2e_samples_us.sort_unstable();
    st.layout_samples_us.sort_unstable();
    st.layout_other_samples_us.sort_unstable();
    st.gui_chrome_samples_us.sort_unstable();
    st.fonts_pre_samples_us.sort_unstable();
    st.phase_a_samples_us.sort_unstable();
    st.fontify_samples_us.sort_unstable();
    st.display_when_samples_us.sort_unstable();
    st.motion_hook_samples_us.sort_unstable();
    st.finish_fonts_samples_us.sort_unstable();
    st.commit_samples_us.sort_unstable();
    st.nested_query_samples_us.sort_unstable();
    st.prep_samples_us.sort_unstable();
    st.render_samples_us.sort_unstable();
    st.acquire_samples_us.sort_unstable();
    st.compile_samples_us.sort_unstable();
    st.atlas_samples_us.sort_unstable();
    st.present_samples_us.sort_unstable();
    let n = st.total_samples_us.len();
    let other_summary = if cfg.detailed_format {
        Some(format!(
            "[render-debug-layout-other] layout_frames={} other_p95={:.2}ms other_max={:.2}ms | gchr={:.2}/{:.2} fpre={:.2}/{:.2} pha={:.2}/{:.2} fnt={:.2}/{:.2} dwh={:.2}/{:.2} mot={:.2}/{:.2} ffin={:.2}/{:.2} cmt={:.2}/{:.2} nq={:.2}/{:.2} (p95/max ms)",
            st.layout_other_samples_us.len(),
            percentile_us(&st.layout_other_samples_us, 95) as f64 / 1000.0,
            *st.layout_other_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.gui_chrome_samples_us, 95) as f64 / 1000.0,
            *st.gui_chrome_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.fonts_pre_samples_us, 95) as f64 / 1000.0,
            *st.fonts_pre_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.phase_a_samples_us, 95) as f64 / 1000.0,
            *st.phase_a_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.fontify_samples_us, 95) as f64 / 1000.0,
            *st.fontify_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.display_when_samples_us, 95) as f64 / 1000.0,
            *st.display_when_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.motion_hook_samples_us, 95) as f64 / 1000.0,
            *st.motion_hook_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.finish_fonts_samples_us, 95) as f64 / 1000.0,
            *st.finish_fonts_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.commit_samples_us, 95) as f64 / 1000.0,
            *st.commit_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.nested_query_samples_us, 95) as f64 / 1000.0,
            *st.nested_query_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
        ))
    } else {
        None
    };
    let line = if cfg.detailed_format {
        format!(
            "[render-debug-summary] frames={n} cpu_p50={:.2}ms cpu_p95={:.2}ms cpu_p99={:.2}ms cpu_max={:.2}ms e2e_p95={:.2}ms | layout_p95={:.2}ms layout_max={:.2}ms retries={} | prep_p95={:.2}ms | render_p95={:.2}ms render_max={:.2}ms acq_p95={:.2}ms cmp_p95={:.2}ms | atlas_p95={:.2}ms misses={} | present_p95={:.2}ms avg_draws={:.1}",
            percentile_us(&st.total_samples_us, 50) as f64 / 1000.0,
            percentile_us(&st.total_samples_us, 95) as f64 / 1000.0,
            percentile_us(&st.total_samples_us, 99) as f64 / 1000.0,
            *st.total_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.e2e_samples_us, 95) as f64 / 1000.0,
            percentile_us(&st.layout_samples_us, 95) as f64 / 1000.0,
            *st.layout_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            st.total_layout_retries,
            percentile_us(&st.prep_samples_us, 95) as f64 / 1000.0,
            percentile_us(&st.render_samples_us, 95) as f64 / 1000.0,
            *st.render_samples_us.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&st.acquire_samples_us, 95) as f64 / 1000.0,
            percentile_us(&st.compile_samples_us, 95) as f64 / 1000.0,
            percentile_us(&st.atlas_samples_us, 95) as f64 / 1000.0,
            st.total_atlas_misses,
            percentile_us(&st.present_samples_us, 95) as f64 / 1000.0,
            st.total_draw_calls as f64 / n as f64,
        )
    } else {
        format!(
            "[slow-frame-summary] frames={n} total_p50_us={} total_p95_us={} total_p99_us={} total_max_us={} | layout_p95_us={} layout_max_us={} layout_retries={} | prep_p95_us={} | render_p95_us={} render_max_us={} | atlas_p95_us={} atlas_misses={} | present_p95_us={} avg_draws={:.1}",
            percentile_us(&st.total_samples_us, 50),
            percentile_us(&st.total_samples_us, 95),
            percentile_us(&st.total_samples_us, 99),
            *st.total_samples_us.last().unwrap_or(&0),
            percentile_us(&st.layout_samples_us, 95),
            *st.layout_samples_us.last().unwrap_or(&0),
            st.total_layout_retries,
            percentile_us(&st.prep_samples_us, 95),
            percentile_us(&st.render_samples_us, 95),
            *st.render_samples_us.last().unwrap_or(&0),
            percentile_us(&st.atlas_samples_us, 95),
            st.total_atlas_misses,
            percentile_us(&st.present_samples_us, 95),
            st.total_draw_calls as f64 / n as f64,
        )
    };
    st.total_samples_us.clear();
    st.e2e_samples_us.clear();
    st.layout_samples_us.clear();
    st.layout_other_samples_us.clear();
    st.gui_chrome_samples_us.clear();
    st.fonts_pre_samples_us.clear();
    st.phase_a_samples_us.clear();
    st.fontify_samples_us.clear();
    st.display_when_samples_us.clear();
    st.motion_hook_samples_us.clear();
    st.finish_fonts_samples_us.clear();
    st.commit_samples_us.clear();
    st.nested_query_samples_us.clear();
    st.prep_samples_us.clear();
    st.render_samples_us.clear();
    st.acquire_samples_us.clear();
    st.compile_samples_us.clear();
    st.atlas_samples_us.clear();
    st.present_samples_us.clear();
    st.total_draw_calls = 0;
    st.total_atlas_misses = 0;
    st.total_layout_retries = 0;
    emit_line_with_state(cfg, &mut st, &line);
    if let Some(other_line) = other_summary {
        emit_line_with_state(cfg, &mut st, &other_line);
    }
}

#[inline]
pub fn record_layout(pres: PresentationId, timing: LayoutFrameTiming) {
    if !is_enabled() {
        return;
    }
    if let Ok(mut st) = state().lock() {
        let slot = st.find_or_alloc(pres.get());
        slot.layout = Some(timing);
    }
}

#[inline]
pub fn record_prepare(pres: PresentationId, timing: PrepareFrameTiming) {
    if !is_enabled() {
        return;
    }
    if let Ok(mut st) = state().lock() {
        let slot = st.find_or_alloc(pres.get());
        slot.prepare = Some(timing);
    }
}

/// 无损读取指定 `PresentationId` 的 Layout + Prepare 耗时（供视觉 HUD 在 `queue.present` 前实时渲染）。
#[inline]
pub fn peek_pre_render(pres: PresentationId) -> PreRenderTimingSnapshot {
    if !is_enabled() {
        return PreRenderTimingSnapshot::default();
    }
    let Ok(st) = state().lock() else {
        return PreRenderTimingSnapshot::default();
    };
    st.peek_slot(pres.get())
        .map(|slot| PreRenderTimingSnapshot {
            layout: slot.layout,
            prepare: slot.prepare,
        })
        .unwrap_or_default()
}

#[inline]
pub fn record_render(pres: PresentationId, timing: RenderFrameTiming) -> Option<FrameTimingSummary> {
    let cfg_opt = config();
    let prof_on = crate::timeline_profiler::is_enabled();
    if cfg_opt.is_none() && !prof_on {
        return None;
    }
    let slot = {
        let Ok(mut st) = state().lock() else {
            return None;
        };
        st.take_slot(pres.get()).unwrap_or_default()
    };
    if prof_on {
        crate::timeline_profiler::record_aligned_frame(
            pres.get(),
            slot.layout,
            slot.prepare,
            &timing,
        );
    }
    let cfg = cfg_opt?;
    if timing.suppress_log {
        return None;
    }
    let Ok(mut st) = state().lock() else {
        return None;
    };
    let summary = compute_timing_summary(slot.layout, slot.prepare, &timing);
    let l = slot.layout.unwrap_or_default();
    let p = slot.prepare.unwrap_or_default();

    if !cfg.emit_log {
        return Some(summary);
    }

    let legacy_total_us = l
        .layout_us
        .saturating_add(p.prep_us)
        .saturating_add(timing.render_us)
        .saturating_add(timing.present_us);
    let sample_total_us = if cfg.detailed_format {
        summary.total_cpu_us
    } else {
        legacy_total_us
    };

    st.total_samples_us.push(sample_total_us);
    st.e2e_samples_us.push(summary.e2e_us);
    st.layout_samples_us.push(l.layout_us);
    if l.layout_us > 0 {
        let other_us = l
            .layout_us
            .saturating_sub(l.snap_us)
            .saturating_sub(l.comp_us)
            .saturating_sub(l.walk_us);
        st.layout_other_samples_us.push(other_us);
        st.gui_chrome_samples_us.push(l.gui_chrome_us);
        st.fonts_pre_samples_us.push(l.fonts_pre_us);
        st.phase_a_samples_us.push(l.phase_a_us);
        st.fontify_samples_us.push(l.fontify_us);
        st.display_when_samples_us.push(l.display_when_us);
        st.motion_hook_samples_us.push(l.motion_hook_us);
        st.finish_fonts_samples_us.push(l.finish_fonts_us);
        st.commit_samples_us.push(l.commit_us);
        st.nested_query_samples_us.push(l.nested_query_us);
    }
    st.prep_samples_us.push(p.prep_us);
    st.render_samples_us.push(if cfg.detailed_format {
        summary.render_cpu_us
    } else {
        timing.render_us
    });
    st.acquire_samples_us.push(timing.acquire_us);
    st.compile_samples_us.push(timing.compile_us);
    st.atlas_samples_us
        .push(timing.atlas_raster_us.saturating_add(timing.atlas_upload_us));
    st.present_samples_us.push(timing.present_us);
    st.total_draw_calls = st.total_draw_calls.saturating_add(timing.draw_calls as u64);
    st.total_atlas_misses = st
        .total_atlas_misses
        .saturating_add(timing.atlas_misses as u64);
    st.total_layout_retries = st.total_layout_retries.saturating_add(l.retries as u64);

    if sample_total_us >= cfg.threshold_us {
        let line = if cfg.detailed_format {
            format_detailed_frame_line(pres, &l, &p, &timing, &summary)
        } else {
            format!(
                "[slow-frame] mode={} pres={} total_ms={:.3} | layout_us={} full_win={} rows={}/{} retries={} ov_full={} cow={} | prep_us={} skip={} scene_rows={}/{} | render_us={} atlas_miss={} atlas_us={} upload_us={} upload_calls={} draws={} present_us={}",
                timing.mode,
                pres.get(),
                legacy_total_us as f64 / 1000.0,
                l.layout_us,
                l.full_windows,
                l.relaid_rows,
                l.reused_rows,
                l.retries,
                l.overlay_full_retries,
                l.cow_copies,
                p.prep_us,
                u8::from(p.skipped_predecessor),
                p.scene_rows,
                p.scene_reused_rows,
                timing.render_us,
                timing.atlas_misses,
                timing.atlas_raster_us,
                timing.atlas_upload_us,
                timing.atlas_upload_calls,
                timing.draw_calls,
                timing.present_us,
            )
        };
        emit_line_with_state(cfg, &mut st, &line);
    }

    Some(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn timing_summary_splits_acquire_and_computes_queue_waits() {
        let t0 = Instant::now();
        let layout = LayoutFrameTiming {
            layout_us: 600,
            snap_us: 120,
            comp_us: 40,
            walk_us: 380,
            fontify_us: 30,
            finish_fonts_us: 10,
            commit_us: 10,
            relaid_rows: 2,
            reused_rows: 46,
            started_at: Some(t0),
            finished_at: Some(t0 + Duration::from_micros(600)),
            ..Default::default()
        };
        let prepare = PrepareFrameTiming {
            prep_us: 200,
            scene_build_us: 150,
            scene_rows: 48,
            scene_reused_rows: 46,
            started_at: Some(t0 + Duration::from_micros(700)),
            finished_at: Some(t0 + Duration::from_micros(900)),
            ..Default::default()
        };
        let render = RenderFrameTiming {
            mode: "scene-ir",
            render_us: 12_500,
            acquire_us: 12_000,
            compile_us: 150,
            pack_upload_us: 100,
            encode_submit_us: 180,
            chrome_us: 70,
            present_us: 100,
            draw_calls: 5,
            scene_compiled_rows: 2,
            scene_cached_rows: 46,
            reasons: "redisplay".to_string(),
            render_started_at: Some(t0 + Duration::from_micros(1_200)),
            present_finished_at: Some(t0 + Duration::from_micros(13_800)),
            ..Default::default()
        };

        let s = compute_timing_summary(Some(layout), Some(prepare), &render);
        assert_eq!(s.q_lp_us, 100);
        assert_eq!(s.q_pr_us, 300);
        assert_eq!(s.acquire_us, 12_000);
        assert_eq!(s.render_cpu_us, 500);
        assert_eq!(s.total_cpu_us, 600 + 200 + 500 + 100);
        assert_eq!(s.e2e_us, 13_800);

        let line = format_detailed_frame_line(
            PresentationId::new(42),
            &layout,
            &prepare,
            &render,
            &s,
        );
        assert!(line.contains("[render-debug] pres=42 path=scene-ir why=redisplay"));
        assert!(line.contains("layout=0.60ms(snap=0.12 comp=0.04 walk=0.38 other=0.06[gchr=0.00 fpre=0.00 pha=0.00 fnt=0.03 dwh=0.00 mot=0.00 ffin=0.01 cmt=0.01 rem=0.01 nq=0.00/0]"));
        assert!(line.contains("render=0.50ms(acq=12.00 cmp=0.15 pack=0.10 enc=0.18 chr=0.07"));
    }
}
