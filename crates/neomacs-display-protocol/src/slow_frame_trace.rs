//! 全链路分段耗时追踪（统一融入 `neomacs::render::frame` 日志管道，同时服务 HUD 与 `timeline_profiler`）。
//!
//! 将主线程（Layout）、准备线程（Prepare / Scene IR 构建）与渲染线程（Acquire / Scene IR 编译与打包上传 /
//! RenderPass 提交 / Chrome 覆盖 / Present）的微秒耗时按 `PresentationId` 聚合对齐：
//! - 开关与路由完全交给统一 `tracing` 体系（target = [`neomacs_logging::targets::RENDER_FRAME`]）：
//!   - `WARN`：仅输出超过慢帧阈值的慢帧（默认 16ms，可用 `NEOMACS_SLOW_FRAME_MS` 覆盖）；
//!   - `INFO`：进程退出时输出 P50 / P95 / P99 / Max 统计汇总；
//!   - `DEBUG`：输出每帧轻量汇总（支持运行期通过 `/logs/filter?spec=@frame` 热开）；
//!   - `TRACE`：输出每帧全子阶段微秒明细（支持 `/logs/filter?spec=@frame-detail` 热开）；
//! - 彻底移除渲染线程同步 `BufWriter::flush()` 写盘，全部经 `tracing_appender::non_blocking` 异步落盘；
//! - 统计样本采用有界环形窗口（上限 [`MAX_SUMMARY_SAMPLES`] 帧），长期开启亦不泄漏内存；
//! - 保留无损 [`peek_pre_render`] 供视觉调试 HUD 在 `queue.present` 前实时展示上游耗时。

use crate::frame_chrome::PresentationId;
use neomacs_logging::targets;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const RING_CAP: usize = 64;
/// 统计分位数的有界滑动窗口容量，防止常驻热开时内存无限增长。
const MAX_SUMMARY_SAMPLES: usize = 4096;
/// 未设置 `NEOMACS_SLOW_FRAME_MS` 时的默认慢帧判定阈值（16ms，一帧 60Hz 预算）。
const DEFAULT_SLOW_THRESHOLD_US: u64 = 16_000;

/// 分段采集阈值配置（仅在进程启动时读取一次环境变量，热开关由 `tracing` interest cache 控制）。
struct ThresholdConfig {
    /// 触发 `WARN` 慢帧事件的最小总 CPU 耗时（微秒）。
    slow_threshold_us: u64,
    /// HUD 视觉调试屏是否需要无损采集上游耗时。
    hud_enabled: bool,
    /// 是否由旧变量 `NEOMACS_RENDER_DEBUG=log` 显式要求全子阶段格式。
    legacy_detailed_format: bool,
}

static THRESHOLD_CONFIG: OnceLock<ThresholdConfig> = OnceLock::new();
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

/// 固定上限环形样本队列，避免常驻开启帧日志时无界增长。
#[derive(Default)]
struct BoundedSamples {
    values: VecDeque<u64>,
}

impl BoundedSamples {
    fn push(&mut self, value: u64) {
        if self.values.len() >= MAX_SUMMARY_SAMPLES {
            self.values.pop_front();
        }
        self.values.push_back(value);
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn clear(&mut self) {
        self.values.clear();
    }

    /// 导出排序副本用于计算分位数（仅在退出汇总时调用一次）。
    fn sorted_vec(&self) -> Vec<u64> {
        let mut out: Vec<u64> = self.values.iter().copied().collect();
        out.sort_unstable();
        out
    }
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
    total_samples_us: BoundedSamples,
    e2e_samples_us: BoundedSamples,
    layout_samples_us: BoundedSamples,
    layout_other_samples_us: BoundedSamples,
    gui_chrome_samples_us: BoundedSamples,
    fonts_pre_samples_us: BoundedSamples,
    phase_a_samples_us: BoundedSamples,
    fontify_samples_us: BoundedSamples,
    display_when_samples_us: BoundedSamples,
    motion_hook_samples_us: BoundedSamples,
    finish_fonts_samples_us: BoundedSamples,
    commit_samples_us: BoundedSamples,
    nested_query_samples_us: BoundedSamples,
    prep_samples_us: BoundedSamples,
    render_samples_us: BoundedSamples,
    acquire_samples_us: BoundedSamples,
    compile_samples_us: BoundedSamples,
    atlas_samples_us: BoundedSamples,
    present_samples_us: BoundedSamples,
    total_frames: u64,
    total_draw_calls: u64,
    total_atlas_misses: u64,
    total_layout_retries: u64,
}

impl Default for TraceState {
    fn default() -> Self {
        Self {
            slots: [FrameSlot::default(); RING_CAP],
            next_slot: 0,
            total_samples_us: BoundedSamples::default(),
            e2e_samples_us: BoundedSamples::default(),
            layout_samples_us: BoundedSamples::default(),
            layout_other_samples_us: BoundedSamples::default(),
            gui_chrome_samples_us: BoundedSamples::default(),
            fonts_pre_samples_us: BoundedSamples::default(),
            phase_a_samples_us: BoundedSamples::default(),
            fontify_samples_us: BoundedSamples::default(),
            display_when_samples_us: BoundedSamples::default(),
            motion_hook_samples_us: BoundedSamples::default(),
            finish_fonts_samples_us: BoundedSamples::default(),
            commit_samples_us: BoundedSamples::default(),
            nested_query_samples_us: BoundedSamples::default(),
            prep_samples_us: BoundedSamples::default(),
            render_samples_us: BoundedSamples::default(),
            acquire_samples_us: BoundedSamples::default(),
            compile_samples_us: BoundedSamples::default(),
            atlas_samples_us: BoundedSamples::default(),
            present_samples_us: BoundedSamples::default(),
            total_frames: 0,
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

    fn clear_samples(&mut self) {
        self.total_samples_us.clear();
        self.e2e_samples_us.clear();
        self.layout_samples_us.clear();
        self.layout_other_samples_us.clear();
        self.gui_chrome_samples_us.clear();
        self.fonts_pre_samples_us.clear();
        self.phase_a_samples_us.clear();
        self.fontify_samples_us.clear();
        self.display_when_samples_us.clear();
        self.motion_hook_samples_us.clear();
        self.finish_fonts_samples_us.clear();
        self.commit_samples_us.clear();
        self.nested_query_samples_us.clear();
        self.prep_samples_us.clear();
        self.render_samples_us.clear();
        self.acquire_samples_us.clear();
        self.compile_samples_us.clear();
        self.atlas_samples_us.clear();
        self.present_samples_us.clear();
        self.total_frames = 0;
        self.total_draw_calls = 0;
        self.total_atlas_misses = 0;
        self.total_layout_retries = 0;
    }
}

fn threshold_config() -> &'static ThresholdConfig {
    THRESHOLD_CONFIG.get_or_init(|| {
        let dbg = crate::render_debug::config();
        let slow_ms = std::env::var("NEOMACS_SLOW_FRAME_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok());

        let slow_threshold_us = match (dbg.log_timing, slow_ms) {
            (true, Some(s)) => dbg.log_min_ms.min(s).saturating_mul(1000),
            (true, None) => {
                if dbg.log_min_ms > 0 {
                    dbg.log_min_ms.saturating_mul(1000)
                } else {
                    DEFAULT_SLOW_THRESHOLD_US
                }
            }
            (false, Some(s)) => s.saturating_mul(1000),
            (false, None) => DEFAULT_SLOW_THRESHOLD_US,
        };

        ThresholdConfig {
            slow_threshold_us,
            hud_enabled: dbg.show_hud,
            legacy_detailed_format: dbg.log_timing,
        }
    })
}

/// 零开销检查是否需要为 `neomacs::render::frame` 采集耗时：
/// 只要 `tracing` 过滤器开启了 `WARN`（含慢帧/默认 `warn` 或热更新 `@frame` / `@frame-detail`），
/// 或开启了视觉 HUD / `timeline_profiler`，即自动激活。
#[inline(always)]
pub fn is_enabled() -> bool {
    tracing::enabled!(target: targets::RENDER_FRAME, tracing::Level::WARN)
        || threshold_config().hud_enabled
        || crate::timeline_profiler::is_enabled()
}

fn state() -> &'static Mutex<TraceState> {
    TRACE_STATE.get_or_init(|| Mutex::new(TraceState::default()))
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

/// 汇总已采集帧的统计摘要并经统一 `tracing` 管道输出（在渲染线程退出或 Benchmark 结束时调用）。
pub fn flush_summary() {
    if !tracing::enabled!(target: targets::RENDER_FRAME, tracing::Level::INFO) {
        return;
    }
    let summary_data = {
        let Ok(mut st) = state().lock() else {
            return;
        };
        if st.total_samples_us.is_empty() {
            return;
        }
        let total = st.total_samples_us.sorted_vec();
        let e2e = st.e2e_samples_us.sorted_vec();
        let layout = st.layout_samples_us.sorted_vec();
        let layout_other = st.layout_other_samples_us.sorted_vec();
        let gui_chrome = st.gui_chrome_samples_us.sorted_vec();
        let fonts_pre = st.fonts_pre_samples_us.sorted_vec();
        let phase_a = st.phase_a_samples_us.sorted_vec();
        let fontify = st.fontify_samples_us.sorted_vec();
        let display_when = st.display_when_samples_us.sorted_vec();
        let motion_hook = st.motion_hook_samples_us.sorted_vec();
        let finish_fonts = st.finish_fonts_samples_us.sorted_vec();
        let commit = st.commit_samples_us.sorted_vec();
        let nested_query = st.nested_query_samples_us.sorted_vec();
        let prep = st.prep_samples_us.sorted_vec();
        let render = st.render_samples_us.sorted_vec();
        let acquire = st.acquire_samples_us.sorted_vec();
        let compile = st.compile_samples_us.sorted_vec();
        let atlas = st.atlas_samples_us.sorted_vec();
        let present = st.present_samples_us.sorted_vec();

        let frames = st.total_frames.max(total.len() as u64);
        let window_frames = total.len();
        let total_draws = st.total_draw_calls;
        let total_misses = st.total_atlas_misses;
        let total_retries = st.total_layout_retries;
        let layout_frames = st.layout_other_samples_us.len();

        st.clear_samples();

        (
            frames,
            window_frames,
            total,
            e2e,
            layout,
            layout_other,
            gui_chrome,
            fonts_pre,
            phase_a,
            fontify,
            display_when,
            motion_hook,
            finish_fonts,
            commit,
            nested_query,
            prep,
            render,
            acquire,
            compile,
            atlas,
            present,
            total_draws,
            total_misses,
            total_retries,
            layout_frames,
        )
    };

    let (
        frames,
        window_frames,
        total,
        e2e,
        layout,
        layout_other,
        gui_chrome,
        fonts_pre,
        phase_a,
        fontify,
        display_when,
        motion_hook,
        finish_fonts,
        commit,
        nested_query,
        prep,
        render,
        acquire,
        compile,
        atlas,
        present,
        total_draws,
        total_misses,
        total_retries,
        layout_frames,
    ) = summary_data;

    let cpu_p50_us = percentile_us(&total, 50);
    let cpu_p95_us = percentile_us(&total, 95);
    let cpu_p99_us = percentile_us(&total, 99);
    let cpu_max_us = *total.last().unwrap_or(&0);
    let e2e_p95_us = percentile_us(&e2e, 95);
    let layout_p95_us = percentile_us(&layout, 95);
    let layout_max_us = *layout.last().unwrap_or(&0);
    let prep_p95_us = percentile_us(&prep, 95);
    let render_p95_us = percentile_us(&render, 95);
    let render_max_us = *render.last().unwrap_or(&0);
    let acquire_p95_us = percentile_us(&acquire, 95);
    let compile_p95_us = percentile_us(&compile, 95);
    let atlas_p95_us = percentile_us(&atlas, 95);
    let present_p95_us = percentile_us(&present, 95);
    let avg_draws = if frames > 0 {
        total_draws as f64 / frames as f64
    } else {
        0.0
    };

    tracing::info!(
        target: targets::RENDER_FRAME,
        kind = "summary",
        frames,
        window_frames,
        cpu_p50_us,
        cpu_p95_us,
        cpu_p99_us,
        cpu_max_us,
        e2e_p95_us,
        layout_p95_us,
        layout_max_us,
        retries = total_retries,
        prep_p95_us,
        render_p95_us,
        render_max_us,
        acquire_p95_us,
        compile_p95_us,
        atlas_p95_us,
        atlas_misses = total_misses,
        present_p95_us,
        avg_draws,
        "[render-debug-summary] frames={frames} cpu_p50={:.2}ms cpu_p95={:.2}ms cpu_p99={:.2}ms cpu_max={:.2}ms e2e_p95={:.2}ms | layout_p95={:.2}ms layout_max={:.2}ms retries={total_retries} | prep_p95={:.2}ms | render_p95={:.2}ms render_max={:.2}ms acq_p95={:.2}ms cmp_p95={:.2}ms | atlas_p95={:.2}ms misses={total_misses} | present_p95={:.2}ms avg_draws={avg_draws:.1}",
        cpu_p50_us as f64 / 1000.0,
        cpu_p95_us as f64 / 1000.0,
        cpu_p99_us as f64 / 1000.0,
        cpu_max_us as f64 / 1000.0,
        e2e_p95_us as f64 / 1000.0,
        layout_p95_us as f64 / 1000.0,
        layout_max_us as f64 / 1000.0,
        prep_p95_us as f64 / 1000.0,
        render_p95_us as f64 / 1000.0,
        render_max_us as f64 / 1000.0,
        acquire_p95_us as f64 / 1000.0,
        compile_p95_us as f64 / 1000.0,
        atlas_p95_us as f64 / 1000.0,
        present_p95_us as f64 / 1000.0,
    );

    if (threshold_config().legacy_detailed_format
        || tracing::enabled!(target: targets::RENDER_FRAME, tracing::Level::TRACE))
        && layout_frames > 0
    {
        tracing::info!(
            target: targets::RENDER_FRAME,
            kind = "layout_other_summary",
            layout_frames,
            other_p95_us = percentile_us(&layout_other, 95),
            other_max_us = *layout_other.last().unwrap_or(&0),
            gui_chrome_p95_us = percentile_us(&gui_chrome, 95),
            fonts_pre_p95_us = percentile_us(&fonts_pre, 95),
            phase_a_p95_us = percentile_us(&phase_a, 95),
            fontify_p95_us = percentile_us(&fontify, 95),
            display_when_p95_us = percentile_us(&display_when, 95),
            motion_hook_p95_us = percentile_us(&motion_hook, 95),
            finish_fonts_p95_us = percentile_us(&finish_fonts, 95),
            commit_p95_us = percentile_us(&commit, 95),
            nested_query_p95_us = percentile_us(&nested_query, 95),
            "[render-debug-layout-other] layout_frames={layout_frames} other_p95={:.2}ms other_max={:.2}ms | gchr={:.2}/{:.2} fpre={:.2}/{:.2} pha={:.2}/{:.2} fnt={:.2}/{:.2} dwh={:.2}/{:.2} mot={:.2}/{:.2} ffin={:.2}/{:.2} cmt={:.2}/{:.2} nq={:.2}/{:.2} (p95/max ms)",
            percentile_us(&layout_other, 95) as f64 / 1000.0,
            *layout_other.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&gui_chrome, 95) as f64 / 1000.0,
            *gui_chrome.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&fonts_pre, 95) as f64 / 1000.0,
            *fonts_pre.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&phase_a, 95) as f64 / 1000.0,
            *phase_a.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&fontify, 95) as f64 / 1000.0,
            *fontify.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&display_when, 95) as f64 / 1000.0,
            *display_when.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&motion_hook, 95) as f64 / 1000.0,
            *motion_hook.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&finish_fonts, 95) as f64 / 1000.0,
            *finish_fonts.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&commit, 95) as f64 / 1000.0,
            *commit.last().unwrap_or(&0) as f64 / 1000.0,
            percentile_us(&nested_query, 95) as f64 / 1000.0,
            *nested_query.last().unwrap_or(&0) as f64 / 1000.0,
        );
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
    let warn_on = tracing::enabled!(target: targets::RENDER_FRAME, tracing::Level::WARN);
    let info_on = tracing::enabled!(target: targets::RENDER_FRAME, tracing::Level::INFO);
    let debug_on = tracing::enabled!(target: targets::RENDER_FRAME, tracing::Level::DEBUG);
    let trace_on = tracing::enabled!(target: targets::RENDER_FRAME, tracing::Level::TRACE);
    let cfg = threshold_config();
    let prof_on = crate::timeline_profiler::is_enabled();

    if !warn_on && !cfg.hud_enabled && !prof_on {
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

    if timing.suppress_log {
        return None;
    }

    let summary = compute_timing_summary(slot.layout, slot.prepare, &timing);
    let l = slot.layout.unwrap_or_default();
    let p = slot.prepare.unwrap_or_default();

    // 仅在启用汇总或逐帧日志时累加有界分位数窗口。
    if info_on
        && let Ok(mut st) = state().lock()
    {
        st.total_frames = st.total_frames.saturating_add(1);
        st.total_samples_us.push(summary.total_cpu_us);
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
        st.render_samples_us.push(summary.render_cpu_us);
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
    }

    let is_slow = summary.total_cpu_us >= cfg.slow_threshold_us;
    let why = if timing.reasons.is_empty() {
        "-"
    } else {
        timing.reasons.as_str()
    };
    let atlas_us = timing.atlas_raster_us.saturating_add(timing.atlas_upload_us);

    // 在锁外发射结构化事件，避免持锁重入自定义 Subscriber Layer。
    if is_slow && warn_on {
        let line = format_detailed_frame_line(pres, &l, &p, &timing, &summary);
        tracing::warn!(
            target: targets::RENDER_FRAME,
            kind = "slow_frame",
            pres = pres.get(),
            mode = timing.mode,
            why,
            total_cpu_us = summary.total_cpu_us,
            e2e_us = summary.e2e_us,
            layout_us = summary.layout_us,
            prep_us = summary.prep_us,
            render_cpu_us = summary.render_cpu_us,
            acquire_us = summary.acquire_us,
            compile_us = summary.compile_us,
            present_us = summary.present_us,
            atlas_us,
            atlas_misses = timing.atlas_misses,
            draws = timing.draw_calls,
            retries = l.retries,
            "{line}"
        );
    } else if trace_on {
        let line = format_detailed_frame_line(pres, &l, &p, &timing, &summary);
        tracing::trace!(
            target: targets::RENDER_FRAME,
            kind = "frame_detail",
            pres = pres.get(),
            mode = timing.mode,
            why,
            total_cpu_us = summary.total_cpu_us,
            e2e_us = summary.e2e_us,
            layout_us = summary.layout_us,
            gui_chrome_us = l.gui_chrome_us,
            fonts_pre_us = l.fonts_pre_us,
            phase_a_us = l.phase_a_us,
            fontify_us = l.fontify_us,
            display_when_us = l.display_when_us,
            motion_hook_us = l.motion_hook_us,
            finish_fonts_us = l.finish_fonts_us,
            commit_us = l.commit_us,
            nested_query_us = l.nested_query_us,
            nested_query_count = l.nested_query_count,
            q_lp_us = summary.q_lp_us,
            prep_us = summary.prep_us,
            q_pr_us = summary.q_pr_us,
            render_cpu_us = summary.render_cpu_us,
            acquire_us = summary.acquire_us,
            compile_us = summary.compile_us,
            pack_upload_us = summary.pack_upload_us,
            encode_submit_us = summary.encode_submit_us,
            chrome_us = summary.chrome_us,
            present_us = summary.present_us,
            atlas_us,
            atlas_misses = timing.atlas_misses,
            draws = timing.draw_calls,
            retries = l.retries,
            "{line}"
        );
    } else if debug_on {
        tracing::debug!(
            target: targets::RENDER_FRAME,
            kind = "frame",
            pres = pres.get(),
            mode = timing.mode,
            why,
            total_cpu_us = summary.total_cpu_us,
            e2e_us = summary.e2e_us,
            layout_us = summary.layout_us,
            prep_us = summary.prep_us,
            render_cpu_us = summary.render_cpu_us,
            acquire_us = summary.acquire_us,
            present_us = summary.present_us,
            draws = timing.draw_calls,
            atlas_misses = timing.atlas_misses,
            retries = l.retries,
            "frame pres={} cpu={:.2}ms e2e={:.2}ms layout={:.2}ms prep={:.2}ms render={:.2}ms acq={:.2}ms present={:.2}ms draws={}",
            pres.get(),
            summary.total_cpu_us as f64 / 1000.0,
            summary.e2e_us as f64 / 1000.0,
            summary.layout_us as f64 / 1000.0,
            summary.prep_us as f64 / 1000.0,
            summary.render_cpu_us as f64 / 1000.0,
            summary.acquire_us as f64 / 1000.0,
            summary.present_us as f64 / 1000.0,
            timing.draw_calls,
        );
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

    #[test]
    fn bounded_samples_caps_memory_at_window_size() {
        let mut samples = BoundedSamples::default();
        for i in 0..(MAX_SUMMARY_SAMPLES as u64 + 500) {
            samples.push(i);
        }
        assert_eq!(samples.len(), MAX_SUMMARY_SAMPLES);
        let sorted = samples.sorted_vec();
        assert_eq!(sorted.first().copied(), Some(500));
        assert_eq!(sorted.last().copied(), Some(MAX_SUMMARY_SAMPLES as u64 + 499));
    }
}
