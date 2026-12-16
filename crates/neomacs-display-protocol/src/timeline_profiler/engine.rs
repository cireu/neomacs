//! `timeline-profiler` 核心采样、数据存储与符号化导出引擎实现。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use neomacs_allocator::ThreadAllocSnapshot;
use rustc_hash::FxHashMap;

use super::html_report::{
    ExportAlignedFrame, ExportAllocSample, ExportCpuInterval, ExportGcEvent, ExportMetricPoint,
    ExportSpan, ReportMeta, ThreadSummary, TimelineReportPayload, render_self_contained_html,
};
use super::sampler::{
    SampledThreadHandle, capture_current_backtrace, capture_current_thread_handle, current_tid,
    read_os_process_metrics, sample_thread_stack,
};
use super::symbols::{JitCodeEntry, ResolvedSymbol, SymbolSubsystem, resolve_addresses};
use super::{
    LayoutFrameTiming, LispGcProvider, LispGcStatus, PrepareFrameTiming, RenderFrameTiming,
    SpanCategory,
};

const MAX_SPANS: usize = 200_000;
const MAX_FRAMES: usize = 60_000;
const MAX_METRICS: usize = 60_000;
const MAX_ALLOC_SAMPLES: usize = 60_000;

struct ProfilerConfig {
    out_html: Option<PathBuf>,
    sample_hz: u32,
    alloc_stride_kb: u64,
    max_cpu_intervals: usize,
    auto_flush_secs: Option<u64>,
}

struct RegisteredThread {
    tid: u32,
    role: &'static str,
    order: u32,
    handle: SampledThreadHandle,
    last_sample_cpu_us: u64,
    last_metric_cpu_us: u64,
}

#[derive(Clone)]
struct RawSpan {
    tid: u32,
    cat: SpanCategory,
    start_us: u64,
    end_us: u64,
    pres_id: u64,
    alloc_bytes: u64,
    net_bytes: i64,
    alloc_count: u64,
    label: String,
    detail: String,
}

#[derive(Clone)]
struct RawCpuInterval {
    tid: u32,
    start_us: u64,
    end_us: u64,
    samples: u32,
    on_cpu: bool,
    frames: Vec<u64>,
}

#[derive(Clone)]
struct RawAllocSample {
    tid: u32,
    t_us: u64,
    bytes: u64,
    live_bytes: u64,
    frames: Vec<u64>,
}

struct ProfilerStore {
    spans: Vec<RawSpan>,
    frames: Vec<ExportAlignedFrame>,
    metrics: Vec<ExportMetricPoint>,
    gc_events: Vec<ExportGcEvent>,
    cpu_intervals: Vec<RawCpuInterval>,
    last_interval_by_tid: FxHashMap<u32, usize>,
    alloc_samples: Vec<RawAllocSample>,
    latest_rss_bytes: u64,
    peak_rss_bytes: u64,
    peak_commit_bytes: u64,
}

impl ProfilerStore {
    fn new() -> Self {
        Self {
            spans: Vec::with_capacity(4096),
            frames: Vec::with_capacity(1024),
            metrics: Vec::with_capacity(2048),
            gc_events: Vec::with_capacity(128),
            cpu_intervals: Vec::with_capacity(8192),
            last_interval_by_tid: FxHashMap::default(),
            alloc_samples: Vec::with_capacity(2048),
            latest_rss_bytes: 0,
            peak_rss_bytes: 0,
            peak_commit_bytes: 0,
        }
    }

    fn push_span(&mut self, span: RawSpan) {
        if self.spans.len() < MAX_SPANS {
            self.spans.push(span);
        }
    }
}

struct Engine {
    t0: Instant,
    cfg: ProfilerConfig,
    stop_flag: Arc<AtomicBool>,
    exported_final: AtomicBool,
    frame_seq: AtomicU64,
    threads: Mutex<Vec<RegisteredThread>>,
    role_tids: RwLock<FxHashMap<&'static str, u32>>,
    jit_symbols: RwLock<Vec<JitCodeEntry>>,
    gc_provider: RwLock<Option<LispGcProvider>>,
    store: Mutex<ProfilerStore>,
    sampler_join: Mutex<Option<JoinHandle<()>>>,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static ENGINE: OnceLock<Arc<Engine>> = OnceLock::new();

#[cfg(windows)]
mod win_timer {
    #[link(name = "winmm")]
    unsafe extern "system" {
        fn timeBeginPeriod(period: u32) -> u32;
        fn timeEndPeriod(period: u32) -> u32;
    }

    pub(super) struct HighResTimerGuard;
    impl HighResTimerGuard {
        pub(super) fn acquire() -> Self {
            // SAFETY: 请求 Windows 1ms 内核定时器粒度以保障 500Hz~1000Hz 采样间隔准确。
            unsafe {
                let _ = timeBeginPeriod(1);
            }
            Self
        }
    }
    impl Drop for HighResTimerGuard {
        fn drop(&mut self) {
            // SAFETY: 成对归还定时器分辨率。
            unsafe {
                let _ = timeEndPeriod(1);
            }
        }
    }
}

fn parse_env_config() -> Option<ProfilerConfig> {
    let out_html = std::env::var_os("NEOMACS_PROF_OUT")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let enable_flag = std::env::var("NEOMACS_PROF_ENABLE")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));

    if out_html.is_none() && !enable_flag {
        return None;
    }

    let sample_hz = std::env::var("NEOMACS_PROF_HZ")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(500)
        .clamp(50, 2000);

    let alloc_stride_kb = std::env::var("NEOMACS_PROF_ALLOC_KB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(256);

    let max_cpu_intervals = std::env::var("NEOMACS_PROF_MAX_SAMPLES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(300_000)
        .max(10_000);

    let auto_flush_secs = std::env::var("NEOMACS_PROF_AUTO_FLUSH_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&s| s > 0);

    Some(ProfilerConfig {
        out_html,
        sample_hz,
        alloc_stride_kb,
        max_cpu_intervals,
        auto_flush_secs,
    })
}

fn on_alloc_sample_callback(trigger_bytes: usize, live_bytes: u64) {
    if !is_enabled() {
        return;
    }
    let Some(eng) = ENGINE.get() else {
        return;
    };
    let t_us = eng.elapsed_us();
    let tid = current_tid();
    let frames = capture_current_backtrace(32);
    if frames.is_empty() {
        return;
    }
    let weight = (eng.cfg.alloc_stride_kb * 1024).max(trigger_bytes as u64);
    if let Ok(mut st) = eng.store.try_lock()
        && st.alloc_samples.len() < MAX_ALLOC_SAMPLES
    {
        st.alloc_samples.push(RawAllocSample {
            tid,
            t_us,
            bytes: weight,
            live_bytes,
            frames,
        });
    }
}

impl Engine {
    #[inline]
    fn elapsed_us(&self) -> u64 {
        self.t0.elapsed().as_micros() as u64
    }

    #[inline]
    fn instant_to_us(&self, inst: Instant) -> u64 {
        inst.checked_duration_since(self.t0)
            .map_or(0, |d| d.as_micros() as u64)
    }

    fn tid_for_role(&self, role: &str) -> u32 {
        if let Ok(map) = self.role_tids.read()
            && let Some(&tid) = map.get(role)
        {
            return tid;
        }
        current_tid()
    }

    fn read_lisp_gc(&self) -> LispGcStatus {
        if let Ok(g) = self.gc_provider.read()
            && let Some(f) = *g
        {
            return f();
        }
        LispGcStatus::default()
    }
}

fn sampler_thread_main(eng: Arc<Engine>) {
    #[cfg(windows)]
    let _timer_guard = win_timer::HighResTimerGuard::acquire();

    let sample_step = Duration::from_micros((1_000_000 / eng.cfg.sample_hz.max(1)) as u64);
    let metric_step_us: u64 = 10_000;

    let init_os = read_os_process_metrics();
    let init_alloc = neomacs_allocator::alloc_totals();
    let mut last_metric_wall_us = eng.elapsed_us();
    let mut last_proc_cpu_us = init_os.cpu_time_us;
    let mut last_rust_alloc_bytes = init_alloc.alloc_bytes;
    let mut last_auto_flush = Instant::now();

    {
        let mut st = eng.store.lock().unwrap_or_else(|e| e.into_inner());
        st.latest_rss_bytes = init_os.rss_bytes;
        st.peak_rss_bytes = init_os.rss_bytes;
        st.peak_commit_bytes = init_os.commit_bytes;
    }

    while !eng.stop_flag.load(Ordering::Relaxed) {
        thread::sleep(sample_step);
        if eng.stop_flag.load(Ordering::Relaxed) {
            break;
        }

        let now_us = eng.elapsed_us();
        let step_us = sample_step.as_micros() as u64;
        let sample_start_us = now_us.saturating_sub(step_us);

        let mut captured = Vec::new();
        let need_metric = now_us.saturating_sub(last_metric_wall_us) >= metric_step_us;
        let mut eval_cpu_delta_us = 0u64;
        let mut render_cpu_delta_us = 0u64;

        if let Ok(mut threads) = eng.threads.lock() {
            for th in threads.iter_mut() {
                if let Some(cap) = sample_thread_stack(&th.handle, th.last_sample_cpu_us) {
                    th.last_sample_cpu_us = cap.thread_cpu_time_us;
                    if need_metric {
                        let d = cap.thread_cpu_time_us.saturating_sub(th.last_metric_cpu_us);
                        th.last_metric_cpu_us = cap.thread_cpu_time_us;
                        if th.role.starts_with("eval") {
                            eval_cpu_delta_us = eval_cpu_delta_us.saturating_add(d);
                        } else if th.role.starts_with("render") {
                            render_cpu_delta_us = render_cpu_delta_us.saturating_add(d);
                        }
                    }
                    captured.push((th.tid, cap));
                } else if need_metric {
                    let c = super::sampler::query_thread_cpu_us(&th.handle);
                    let d = c.saturating_sub(th.last_metric_cpu_us);
                    th.last_metric_cpu_us = c;
                    if th.role.starts_with("eval") {
                        eval_cpu_delta_us = eval_cpu_delta_us.saturating_add(d);
                    } else if th.role.starts_with("render") {
                        render_cpu_delta_us = render_cpu_delta_us.saturating_add(d);
                    }
                }
            }
        }

        let metric_opt = if need_metric {
            let wall_dt = now_us.saturating_sub(last_metric_wall_us).max(1);
            last_metric_wall_us = now_us;

            let os = read_os_process_metrics();
            let proc_dt = os.cpu_time_us.saturating_sub(last_proc_cpu_us);
            last_proc_cpu_us = os.cpu_time_us;

            let alloc = neomacs_allocator::alloc_totals();
            let alloc_dt_bytes = alloc.alloc_bytes.saturating_sub(last_rust_alloc_bytes);
            last_rust_alloc_bytes = alloc.alloc_bytes;

            let gc = eng.read_lisp_gc();
            let rate_mb_s =
                ((alloc_dt_bytes as f64 / 1_048_576.0) / (wall_dt as f64 / 1_000_000.0)) as f32;

            Some((
                os,
                ExportMetricPoint {
                    t_us: now_us,
                    proc_cpu_pct: ((proc_dt as f64 / wall_dt as f64) * 100.0) as f32,
                    eval_cpu_pct: ((eval_cpu_delta_us as f64 / wall_dt as f64) * 100.0)
                        .min(100.0) as f32,
                    render_cpu_pct: ((render_cpu_delta_us as f64 / wall_dt as f64) * 100.0)
                        .min(100.0) as f32,
                    rss_bytes: os.rss_bytes,
                    commit_bytes: os.commit_bytes,
                    rust_live_bytes: alloc.live_bytes,
                    rust_alloc_rate_mb_s: rate_mb_s,
                    lisp_live_bytes: gc.live_bytes,
                    gc_collections: gc.collections,
                },
            ))
        } else {
            None
        };

        if (!captured.is_empty() || metric_opt.is_some())
            && let Ok(mut st) = eng.store.lock()
        {
            for (tid, cap) in captured {
                if let Some(&last_idx) = st.last_interval_by_tid.get(&tid)
                    && let Some(prev) = st.cpu_intervals.get_mut(last_idx)
                    && prev.on_cpu == cap.on_cpu
                    && prev.frames == cap.frames_root_to_leaf
                    && sample_start_us.saturating_sub(prev.end_us) <= step_us * 3
                {
                    prev.end_us = now_us.max(prev.end_us + 1);
                    prev.samples = prev.samples.saturating_add(1);
                    continue;
                }
                if st.cpu_intervals.len() < eng.cfg.max_cpu_intervals {
                    let idx = st.cpu_intervals.len();
                    st.cpu_intervals.push(RawCpuInterval {
                        tid,
                        start_us: sample_start_us,
                        end_us: now_us.max(sample_start_us + 1),
                        samples: 1,
                        on_cpu: cap.on_cpu,
                        frames: cap.frames_root_to_leaf,
                    });
                    st.last_interval_by_tid.insert(tid, idx);
                }
            }

            if let Some((os, pt)) = metric_opt {
                st.latest_rss_bytes = os.rss_bytes;
                st.peak_rss_bytes = st.peak_rss_bytes.max(os.rss_bytes);
                st.peak_commit_bytes = st.peak_commit_bytes.max(os.commit_bytes);
                if st.metrics.len() < MAX_METRICS {
                    st.metrics.push(pt);
                }
            }
        }

        if let Some(secs) = eng.cfg.auto_flush_secs
            && last_auto_flush.elapsed() >= Duration::from_secs(secs)
        {
            last_auto_flush = Instant::now();
            let _ = export_snapshot();
        }
    }
}

unsafe extern "C" fn atexit_export_hook() {
    shutdown_and_export();
}

fn register_atexit_once() {
    unsafe extern "C" {
        fn atexit(cb: unsafe extern "C" fn()) -> i32;
    }
    static REGISTERED: AtomicBool = AtomicBool::new(false);
    if !REGISTERED.swap(true, Ordering::AcqRel) {
        // SAFETY: 进程退出兜底钩子，内部 `shutdown_and_export` 有原子幂等保护。
        unsafe {
            let _ = atexit(atexit_export_hook);
        }
    }
}

pub fn init_from_env() {
    if ENGINE.get().is_some() {
        return;
    }
    let Some(cfg) = parse_env_config() else {
        return;
    };

    let alloc_stride = cfg.alloc_stride_kb * 1024;
    let eng = Arc::new(Engine {
        t0: Instant::now(),
        cfg,
        stop_flag: Arc::new(AtomicBool::new(false)),
        exported_final: AtomicBool::new(false),
        frame_seq: AtomicU64::new(0),
        threads: Mutex::new(Vec::new()),
        role_tids: RwLock::new(FxHashMap::default()),
        jit_symbols: RwLock::new(Vec::new()),
        gc_provider: RwLock::new(None),
        store: Mutex::new(ProfilerStore::new()),
        sampler_join: Mutex::new(None),
    });

    if ENGINE.set(Arc::clone(&eng)).is_ok() {
        ENABLED.store(true, Ordering::Release);
        register_atexit_once();
        if alloc_stride > 0 {
            neomacs_allocator::set_alloc_sample_hook(alloc_stride, Some(on_alloc_sample_callback));
        }
        let sampler_eng = Arc::clone(&eng);
        if let Ok(handle) = thread::Builder::new()
            .name("neomacs-prof".to_string())
            .spawn(move || sampler_thread_main(sampler_eng))
            && let Ok(mut g) = eng.sampler_join.lock()
        {
            *g = Some(handle);
        }
    }
}

#[inline(always)]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

#[inline]
pub fn now_us() -> u64 {
    ENGINE.get().map_or(0, |e| e.elapsed_us())
}

pub fn register_current_thread(role: &'static str) {
    init_from_env();
    let Some(eng) = ENGINE.get() else {
        return;
    };
    let tid = current_tid();
    if let Ok(mut rmap) = eng.role_tids.write() {
        rmap.insert(role, tid);
    }
    let Some(handle) = capture_current_thread_handle() else {
        return;
    };
    let init_cpu = super::sampler::query_thread_cpu_us(&handle);
    let order = if role.starts_with("eval") {
        10
    } else if role.starts_with("frame-prepare") || role.starts_with("prepare") {
        20
    } else if role.starts_with("render") {
        30
    } else {
        50
    };

    if let Ok(mut list) = eng.threads.lock() {
        if let Some(existing) = list.iter_mut().find(|t| t.tid == tid) {
            existing.role = role;
            existing.order = order;
            return;
        }
        list.push(RegisteredThread {
            tid,
            role,
            order,
            handle,
            last_sample_cpu_us: init_cpu,
            last_metric_cpu_us: init_cpu,
        });
    }
}

pub fn set_lisp_gc_provider(provider: LispGcProvider) {
    init_from_env();
    if let Some(eng) = ENGINE.get()
        && let Ok(mut g) = eng.gc_provider.write()
    {
        *g = Some(provider);
    }
}

pub struct SpanGuard {
    inner: Option<ActiveSpan>,
}

struct ActiveSpan {
    tid: u32,
    cat: SpanCategory,
    start_us: u64,
    pres_id: u64,
    alloc_before: ThreadAllocSnapshot,
    label: String,
    detail: String,
}

impl SpanGuard {
    #[inline]
    pub fn set_detail(&mut self, detail: impl Into<String>) {
        if let Some(active) = self.inner.as_mut() {
            active.detail = detail.into();
        }
    }
}

impl Drop for SpanGuard {
    fn drop(&mut self) {
        let Some(active) = self.inner.take() else {
            return;
        };
        let Some(eng) = ENGINE.get() else {
            return;
        };
        let end_us = eng.elapsed_us().max(active.start_us + 1);
        let alloc_after = neomacs_allocator::thread_alloc_snapshot();
        let (alloc_bytes, net_bytes, alloc_count) = alloc_after.delta_since(active.alloc_before);
        if let Ok(mut st) = eng.store.lock() {
            st.push_span(RawSpan {
                tid: active.tid,
                cat: active.cat,
                start_us: active.start_us,
                end_us,
                pres_id: active.pres_id,
                alloc_bytes,
                net_bytes,
                alloc_count,
                label: active.label,
                detail: active.detail,
            });
        }
    }
}

#[inline]
pub fn enter_span(cat: SpanCategory, label: &str, pres_id: u64) -> SpanGuard {
    if !is_enabled() {
        return SpanGuard { inner: None };
    }
    let Some(eng) = ENGINE.get() else {
        return SpanGuard { inner: None };
    };
    SpanGuard {
        inner: Some(ActiveSpan {
            tid: current_tid(),
            cat,
            start_us: eng.elapsed_us(),
            pres_id,
            alloc_before: neomacs_allocator::thread_alloc_snapshot(),
            label: label.to_owned(),
            detail: String::new(),
        }),
    }
}

pub fn record_instant_span(
    cat: SpanCategory,
    label: &str,
    detail: &str,
    start_us: u64,
    end_us: u64,
    pres_id: u64,
) {
    if !is_enabled() {
        return;
    }
    let Some(eng) = ENGINE.get() else {
        return;
    };
    if let Ok(mut st) = eng.store.lock() {
        st.push_span(RawSpan {
            tid: current_tid(),
            cat,
            start_us,
            end_us: end_us.max(start_us + 1),
            pres_id,
            alloc_bytes: 0,
            net_bytes: 0,
            alloc_count: 0,
            label: label.to_owned(),
            detail: detail.to_owned(),
        });
    }
}

pub fn record_gc_cycle(
    duration_us: u64,
    collections: u64,
    live_bytes: u64,
    total_allocated_bytes: u64,
) {
    if !is_enabled() {
        return;
    }
    let Some(eng) = ENGINE.get() else {
        return;
    };
    let end_us = eng.elapsed_us();
    let start_us = end_us.saturating_sub(duration_us.max(1));
    let eval_tid = eng.tid_for_role("eval-vm");
    if let Ok(mut st) = eng.store.lock() {
        st.gc_events.push(ExportGcEvent {
            start_us,
            end_us,
            collections,
            live_bytes,
            total_allocated_bytes,
        });
        st.push_span(RawSpan {
            tid: eval_tid,
            cat: SpanCategory::Gc,
            start_us,
            end_us: end_us.max(start_us + 1),
            pres_id: 0,
            alloc_bytes: 0,
            net_bytes: 0,
            alloc_count: 0,
            label: format!("GC #{collections}"),
            detail: format!("live={live_bytes} B, total_alloc={total_allocated_bytes} B"),
        });
    }
}

pub fn register_jit_code(start_addr: usize, code_len: usize, tier: &str, label: &str) {
    if start_addr == 0 {
        return;
    }
    init_from_env();
    let Some(eng) = ENGINE.get() else {
        return;
    };
    let len = code_len.max(16) as u64;
    let start = start_addr as u64;
    if let Ok(mut table) = eng.jit_symbols.write() {
        table.push(JitCodeEntry {
            start,
            end: start.saturating_add(len),
            tier: tier.to_owned(),
            label: label.to_owned(),
        });
    }
}

#[allow(clippy::too_many_lines)]
pub fn record_aligned_frame(
    pres_id: u64,
    layout: Option<LayoutFrameTiming>,
    prepare: Option<PrepareFrameTiming>,
    render: &RenderFrameTiming,
) {
    if !is_enabled() {
        return;
    }
    let Some(eng) = ENGINE.get() else {
        return;
    };

    let seq = eng.frame_seq.fetch_add(1, Ordering::Relaxed) + 1;
    let now = eng.elapsed_us();
    let present_end_us = render
        .present_finished_at
        .map_or(now, |t| eng.instant_to_us(t))
        .max(1);
    let render_total_dur = render.render_us.saturating_add(render.present_us);
    let render_start_us = render.render_started_at.map_or_else(
        || present_end_us.saturating_sub(render_total_dur),
        |t| eng.instant_to_us(t),
    );

    let (layout_start_us, layout_end_us) = match layout {
        Some(l) => {
            let le = l
                .finished_at
                .map_or(render_start_us, |t| eng.instant_to_us(t));
            let ls = l
                .started_at
                .map_or_else(|| le.saturating_sub(l.layout_us), |t| eng.instant_to_us(t));
            (Some(ls), Some(le.max(ls + 1)))
        }
        None => (None, None),
    };

    let (prepare_start_us, prepare_end_us) = match prepare {
        Some(p) => {
            let pe = p
                .finished_at
                .map_or(render_start_us, |t| eng.instant_to_us(t));
            let ps = p
                .started_at
                .map_or_else(|| pe.saturating_sub(p.prep_us), |t| eng.instant_to_us(t));
            (Some(ps), Some(pe.max(ps + 1)))
        }
        None => (None, None),
    };

    let q_lp_us = match (layout_end_us, prepare_start_us) {
        (Some(le), Some(ps)) => ps.saturating_sub(le),
        _ => 0,
    };
    let q_pr_us = match prepare_end_us {
        Some(pe) => render_start_us.saturating_sub(pe),
        None => match layout_end_us {
            Some(le) => render_start_us.saturating_sub(le),
            None => 0,
        },
    };

    let lay = layout.unwrap_or_default();
    let prep = prepare.unwrap_or_default();
    let render_cpu_us = render.render_us.saturating_sub(render.acquire_us);
    let total_cpu_us = lay
        .layout_us
        .saturating_add(prep.prep_us)
        .saturating_add(render_cpu_us)
        .saturating_add(render.present_us);

    let earliest = layout_start_us
        .or(prepare_start_us)
        .unwrap_or(render_start_us);
    let e2e_us = present_end_us.saturating_sub(earliest);

    let alloc = neomacs_allocator::alloc_totals();
    let gc = eng.read_lisp_gc();
    let eval_tid = eng.tid_for_role("eval-vm");
    let prep_tid = eng.tid_for_role("frame-prepare");
    let render_tid = current_tid();

    if let Ok(mut st) = eng.store.lock() {
        let rss = st.latest_rss_bytes;
        if st.frames.len() < MAX_FRAMES {
            st.frames.push(ExportAlignedFrame {
                seq,
                pres_id,
                mode: render.mode.to_owned(),
                reasons: render.reasons.clone(),
                layout_start_us,
                layout_end_us,
                prepare_start_us,
                prepare_end_us,
                render_start_us,
                present_end_us,
                layout_us: lay.layout_us,
                walk_us: lay.walk_us,
                fontify_us: lay.fontify_us,
                fonts_pre_us: lay.fonts_pre_us,
                phase_a_us: lay.phase_a_us,
                gui_chrome_us: lay.gui_chrome_us,
                display_when_us: lay.display_when_us,
                motion_hook_us: lay.motion_hook_us,
                finish_fonts_us: lay.finish_fonts_us,
                commit_us: lay.commit_us,
                q_lp_us,
                prep_us: prep.prep_us,
                scene_build_us: prep.scene_build_us,
                q_pr_us,
                acquire_us: render.acquire_us,
                compile_us: render.compile_us,
                atlas_raster_us: render.atlas_raster_us,
                atlas_upload_us: render.atlas_upload_us,
                atlas_misses: render.atlas_misses,
                pack_upload_us: render.pack_upload_us,
                encode_submit_us: render.encode_submit_us,
                chrome_us: render.chrome_us,
                present_us: render.present_us,
                render_cpu_us,
                total_cpu_us,
                e2e_us,
                draw_calls: render.draw_calls,
                relaid_rows: lay.relaid_rows,
                reused_rows: lay.reused_rows,
                retries: lay.retries,
                rss_bytes: rss,
                rust_live_bytes: alloc.live_bytes,
                lisp_live_bytes: gc.live_bytes,
            });
        }

        if let (Some(ls), Some(le)) = (layout_start_us, layout_end_us) {
            st.push_span(RawSpan {
                tid: eval_tid,
                cat: SpanCategory::Layout,
                start_us: ls,
                end_us: le,
                pres_id,
                alloc_bytes: 0,
                net_bytes: 0,
                alloc_count: 0,
                label: format!("Layout pres={pres_id}"),
                detail: format!(
                    "relaid={} reused={} retries={}",
                    lay.relaid_rows, lay.reused_rows, lay.retries
                ),
            });
            let mut cursor = ls;
            for (sub_name, sub_us) in [
                ("fonts_pre", lay.fonts_pre_us),
                ("phase_a", lay.phase_a_us),
                ("fontify", lay.fontify_us),
                ("walk_windows", lay.walk_us),
                ("display_when", lay.display_when_us),
                ("motion_hook", lay.motion_hook_us),
                ("gui_chrome", lay.gui_chrome_us),
                ("finish_fonts", lay.finish_fonts_us),
                ("commit", lay.commit_us),
            ] {
                if sub_us >= 15 && cursor < le {
                    let se = (cursor + sub_us).min(le);
                    if se > cursor {
                        st.push_span(RawSpan {
                            tid: eval_tid,
                            cat: SpanCategory::Layout,
                            start_us: cursor,
                            end_us: se,
                            pres_id,
                            alloc_bytes: 0,
                            net_bytes: 0,
                            alloc_count: 0,
                            label: sub_name.to_owned(),
                            detail: String::new(),
                        });
                        cursor = se;
                    }
                }
            }
        }

        if let (Some(ps), Some(pe)) = (prepare_start_us, prepare_end_us) {
            st.push_span(RawSpan {
                tid: prep_tid,
                cat: SpanCategory::Prepare,
                start_us: ps,
                end_us: pe,
                pres_id,
                alloc_bytes: 0,
                net_bytes: 0,
                alloc_count: 0,
                label: format!("Prepare Scene pres={pres_id}"),
                detail: format!("rows={} reused={}", prep.scene_rows, prep.scene_reused_rows),
            });
        }

        let re = present_end_us.max(render_start_us + 1);
        st.push_span(RawSpan {
            tid: render_tid,
            cat: SpanCategory::Render,
            start_us: render_start_us,
            end_us: re,
            pres_id,
            alloc_bytes: 0,
            net_bytes: 0,
            alloc_count: 0,
            label: format!("Frame #{seq} ({})", render.mode),
            detail: format!(
                "why={} draws={} atlas_miss={}",
                render.reasons, render.draw_calls, render.atlas_misses
            ),
        });
        let mut rcur = render_start_us;
        for (rname, rus) in [
            ("acquire_swapchain", render.acquire_us),
            ("compile_and_atlas", render.compile_us),
            ("pack_upload", render.pack_upload_us),
            ("encode_submit", render.encode_submit_us),
            ("chrome_overlay", render.chrome_us),
            ("surface_present", render.present_us),
        ] {
            if rus >= 15 && rcur < re {
                let se = (rcur + rus).min(re);
                if se > rcur {
                    st.push_span(RawSpan {
                        tid: render_tid,
                        cat: SpanCategory::Render,
                        start_us: rcur,
                        end_us: se,
                        pres_id,
                        alloc_bytes: 0,
                        net_bytes: 0,
                        alloc_count: 0,
                        label: rname.to_owned(),
                        detail: String::new(),
                    });
                    rcur = se;
                }
            }
        }
    }
}

fn percentile(sorted: &[u64], q: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn assign_span_depths(raw_spans: Vec<RawSpan>) -> (Vec<ExportSpan>, FxHashMap<u32, u16>) {
    let mut spans_by_tid: FxHashMap<u32, Vec<RawSpan>> = FxHashMap::default();
    for sp in raw_spans {
        spans_by_tid.entry(sp.tid).or_default().push(sp);
    }
    let mut span_max_depth_by_tid: FxHashMap<u32, u16> = FxHashMap::default();
    let mut export_spans: Vec<ExportSpan> = Vec::new();
    for (tid, mut list) in spans_by_tid {
        list.sort_by(|a, b| {
            a.start_us
                .cmp(&b.start_us)
                .then_with(|| (b.end_us - b.start_us).cmp(&(a.end_us - a.start_us)))
        });
        let mut lane_ends: Vec<u64> = Vec::new();
        let mut max_d: u16 = 0;
        for sp in list {
            let mut assigned = None;
            for (d, end_slot) in lane_ends.iter_mut().enumerate() {
                if *end_slot <= sp.start_us {
                    *end_slot = sp.end_us;
                    assigned = Some(d as u16);
                    break;
                }
            }
            let depth = match assigned {
                Some(d) => d,
                None => {
                    let d = lane_ends.len() as u16;
                    lane_ends.push(sp.end_us);
                    d
                }
            };
            max_d = max_d.max(depth);
            export_spans.push(ExportSpan {
                tid,
                cat: sp.cat.as_str(),
                depth,
                s: sp.start_us,
                e: sp.end_us,
                pres: sp.pres_id,
                alloc_b: sp.alloc_bytes,
                net_b: sp.net_bytes,
                alloc_n: sp.alloc_count,
                label: sp.label,
                detail: sp.detail,
            });
        }
        span_max_depth_by_tid.insert(tid, max_d);
    }
    (export_spans, span_max_depth_by_tid)
}

#[allow(clippy::too_many_lines)]
fn build_payload(eng: &Engine) -> TimelineReportPayload {
    let duration_us = eng.elapsed_us().max(1);
    let alloc_totals = neomacs_allocator::alloc_totals();
    let os_now = read_os_process_metrics();
    let jit_snapshot = eng
        .jit_symbols
        .read()
        .map(|v| v.clone())
        .unwrap_or_default();

    let mut thread_roles: FxHashMap<u32, (String, u32)> = FxHashMap::default();
    if let Ok(th_list) = eng.threads.lock() {
        for th in th_list.iter() {
            thread_roles.insert(th.tid, (th.role.to_owned(), th.order));
        }
    }

    let (raw_spans, frames, metrics, gc_events, cpu_raw, alloc_raw, peak_rss, peak_commit) = {
        let st = eng.store.lock().unwrap_or_else(|e| e.into_inner());
        (
            st.spans.clone(),
            st.frames.clone(),
            st.metrics.clone(),
            st.gc_events.clone(),
            st.cpu_intervals.clone(),
            st.alloc_samples.clone(),
            st.peak_rss_bytes.max(os_now.rss_bytes),
            st.peak_commit_bytes.max(os_now.commit_bytes),
        )
    };

    let mut unique_pcs: Vec<u64> = Vec::new();
    let mut pc_seen: FxHashMap<u64, ()> = FxHashMap::default();
    for iv in &cpu_raw {
        thread_roles
            .entry(iv.tid)
            .or_insert_with(|| (format!("thread-{}", iv.tid), 60));
        for &pc in &iv.frames {
            if pc_seen.insert(pc, ()).is_none() {
                unique_pcs.push(pc);
            }
        }
    }
    for al in &alloc_raw {
        thread_roles
            .entry(al.tid)
            .or_insert_with(|| (format!("thread-{}", al.tid), 60));
        for &pc in &al.frames {
            if pc_seen.insert(pc, ()).is_none() {
                unique_pcs.push(pc);
            }
        }
    }
    for sp in &raw_spans {
        thread_roles
            .entry(sp.tid)
            .or_insert_with(|| (format!("thread-{}", sp.tid), 60));
    }

    let resolved_map = resolve_addresses(&unique_pcs, &jit_snapshot);
    let mut symbols: Vec<ResolvedSymbol> = Vec::with_capacity(unique_pcs.len());
    let mut pc_to_sym_idx: FxHashMap<u64, u32> =
        FxHashMap::with_capacity_and_hasher(unique_pcs.len(), Default::default());
    for pc in unique_pcs {
        let idx = symbols.len() as u32;
        let sym = resolved_map.get(&pc).cloned().unwrap_or(ResolvedSymbol {
            name: format!("0x{pc:x}"),
            location: String::new(),
            subsystem: SymbolSubsystem::System,
        });
        symbols.push(sym);
        pc_to_sym_idx.insert(pc, idx);
    }

    let (export_spans, span_max_depth_by_tid) = assign_span_depths(raw_spans);

    let mut cpu_max_depth_by_tid: FxHashMap<u32, u16> = FxHashMap::default();
    let mut thread_sample_counts: FxHashMap<u32, (u64, u64)> = FxHashMap::default();
    let mut cpu_total_samples = 0u64;
    let mut on_cpu_samples = 0u64;
    let mut cpu_intervals = Vec::with_capacity(cpu_raw.len());

    for iv in cpu_raw {
        let stack: Vec<u32> = iv
            .frames
            .iter()
            .filter_map(|pc| pc_to_sym_idx.get(pc).copied())
            .collect();
        if stack.is_empty() {
            continue;
        }
        let d = stack.len() as u16;
        let entry_d = cpu_max_depth_by_tid.entry(iv.tid).or_insert(0);
        *entry_d = (*entry_d).max(d);

        let cnt = iv.samples as u64;
        cpu_total_samples += cnt;
        if iv.on_cpu {
            on_cpu_samples += cnt;
        }
        let tc = thread_sample_counts.entry(iv.tid).or_insert((0, 0));
        if iv.on_cpu {
            tc.0 += cnt;
        }
        tc.1 += cnt;

        cpu_intervals.push(ExportCpuInterval {
            tid: iv.tid,
            s: iv.start_us,
            e: iv.end_us,
            n: iv.samples,
            on_cpu: iv.on_cpu,
            stack,
        });
    }

    let alloc_samples: Vec<ExportAllocSample> = alloc_raw
        .into_iter()
        .filter_map(|al| {
            let mut stack: Vec<u32> = al
                .frames
                .iter()
                .filter_map(|pc| pc_to_sym_idx.get(pc).copied())
                .collect();
            // 剥离尾部底层分配器外壳帧，使内存火焰图叶子直指真实业务分配调用者。
            while stack.len() > 1 {
                let leaf = stack[stack.len() - 1] as usize;
                if symbols
                    .get(leaf)
                    .is_some_and(|s| super::symbols::is_allocator_shell_symbol(&s.name))
                {
                    stack.pop();
                } else {
                    break;
                }
            }
            (!stack.is_empty()).then_some(ExportAllocSample {
                tid: al.tid,
                t: al.t_us,
                bytes: al.bytes,
                live: al.live_bytes,
                stack,
            })
        })
        .collect();

    let mut threads: Vec<ThreadSummary> = thread_roles
        .into_iter()
        .filter_map(|(tid, (role, order))| {
            let (on_s, tot_s) = thread_sample_counts.get(&tid).copied().unwrap_or((0, 0));
            let has_spans = span_max_depth_by_tid.contains_key(&tid);
            if !has_spans && tot_s == 0 && order >= 60 {
                return None;
            }
            Some(ThreadSummary {
                tid,
                role,
                order,
                span_max_depth: span_max_depth_by_tid.get(&tid).copied().unwrap_or(0),
                cpu_max_depth: cpu_max_depth_by_tid.get(&tid).copied().unwrap_or(0),
                on_cpu_samples: on_s,
                total_samples: tot_s,
            })
        })
        .collect();
    threads.sort_by(|a, b| a.order.cmp(&b.order).then(a.tid.cmp(&b.tid)));

    let mut cpu_times: Vec<u64> = frames.iter().map(|f| f.total_cpu_us).collect();
    let mut e2e_times: Vec<u64> = frames.iter().map(|f| f.e2e_us).collect();
    cpu_times.sort_unstable();
    e2e_times.sort_unstable();

    let jank_16ms_frames = frames
        .iter()
        .filter(|f| f.total_cpu_us > 16_667 || (f.e2e_us > 25_000 && f.acquire_us < 16_000))
        .count();
    let jank_33ms_frames = frames
        .iter()
        .filter(|f| f.total_cpu_us > 33_333 || (f.e2e_us > 45_000 && f.acquire_us < 16_000))
        .count();
    let avg_fps = if duration_us > 0 {
        (frames.len() as f64) / (duration_us as f64 / 1_000_000.0)
    } else {
        0.0
    };
    let gc_total_us: u64 = gc_events
        .iter()
        .map(|g| g.end_us.saturating_sub(g.start_us))
        .sum();

    let meta = ReportMeta {
        pid: std::process::id(),
        platform: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        duration_us,
        sample_hz: eng.cfg.sample_hz,
        alloc_stride_kb: eng.cfg.alloc_stride_kb,
        total_frames: frames.len(),
        jank_16ms_frames,
        jank_33ms_frames,
        avg_fps,
        frame_cpu_p50_us: percentile(&cpu_times, 0.50),
        frame_cpu_p95_us: percentile(&cpu_times, 0.95),
        frame_cpu_p99_us: percentile(&cpu_times, 0.99),
        frame_cpu_max_us: cpu_times.last().copied().unwrap_or(0),
        frame_e2e_p50_us: percentile(&e2e_times, 0.50),
        frame_e2e_p95_us: percentile(&e2e_times, 0.95),
        frame_e2e_p99_us: percentile(&e2e_times, 0.99),
        frame_e2e_max_us: e2e_times.last().copied().unwrap_or(0),
        cpu_intervals_count: cpu_intervals.len(),
        cpu_total_samples,
        on_cpu_samples,
        alloc_samples_count: alloc_samples.len(),
        peak_rss_bytes: peak_rss,
        peak_commit_bytes: peak_commit,
        peak_rust_live_bytes: alloc_totals.peak_live_bytes,
        total_rust_alloc_bytes: alloc_totals.alloc_bytes,
        total_rust_alloc_count: alloc_totals.alloc_count,
        gc_count: gc_events.len(),
        gc_total_us,
    };

    TimelineReportPayload {
        meta,
        symbols,
        threads,
        frames,
        metrics,
        gc_events,
        spans: export_spans,
        cpu_intervals,
        alloc_samples,
    }
}

pub fn render_current_json() -> Result<String, String> {
    let Some(eng) = ENGINE.get() else {
        return Err(
            "timeline profiler is not active (set NEOMACS_PROF_OUT or NEOMACS_PROF_ENABLE=1)"
                .to_string(),
        );
    };
    let payload = build_payload(eng);
    serde_json::to_string(&payload).map_err(|e| format!("serialize timeline payload: {e}"))
}

pub fn render_current_html() -> Result<String, String> {
    let json = render_current_json()?;
    Ok(render_self_contained_html(&json))
}

fn write_report_files(html_path: &Path) -> Result<(PathBuf, PathBuf), String> {
    if let Some(parent) = html_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create output dir {}: {e}", parent.display()))?;
    }
    let json_path = html_path.with_extension("json");
    let json = render_current_json()?;
    let html = render_self_contained_html(&json);
    std::fs::write(&json_path, json.as_bytes())
        .map_err(|e| format!("write {}: {e}", json_path.display()))?;
    std::fs::write(html_path, html.as_bytes())
        .map_err(|e| format!("write {}: {e}", html_path.display()))?;
    Ok((html_path.to_path_buf(), json_path))
}

pub fn export_snapshot() -> Result<(PathBuf, PathBuf), String> {
    let Some(eng) = ENGINE.get() else {
        return Err("timeline profiler is not active".to_string());
    };
    let Some(out_html) = eng.cfg.out_html.as_deref() else {
        return Err("NEOMACS_PROF_OUT is not set".to_string());
    };
    write_report_files(out_html)
}

pub fn shutdown_and_export() {
    let Some(eng) = ENGINE.get() else {
        return;
    };
    if eng.exported_final.swap(true, Ordering::AcqRel) {
        return;
    }
    eng.stop_flag.store(true, Ordering::Release);
    ENABLED.store(false, Ordering::Release);
    neomacs_allocator::set_alloc_sample_hook(0, None);

    if let Ok(mut join_guard) = eng.sampler_join.try_lock()
        && let Some(handle) = join_guard.take()
        && handle.thread().id() != thread::current().id()
    {
        for _ in 0..8 {
            if handle.is_finished() {
                let _ = handle.join();
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    if let Some(out_html) = eng.cfg.out_html.as_deref() {
        match write_report_files(out_html) {
            Ok((hp, jp)) => {
                eprintln!(
                    "[timeline-profiler] exported report: html={} json={}",
                    hp.display(),
                    jp.display()
                );
            }
            Err(err) => {
                eprintln!("[timeline-profiler] export failed: {err}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assign_span_depths_nests_children_and_reuses_sibling_lanes() {
        let spans = vec![
            RawSpan {
                tid: 7,
                cat: SpanCategory::Layout,
                start_us: 100,
                end_us: 500,
                pres_id: 1,
                alloc_bytes: 0,
                net_bytes: 0,
                alloc_count: 0,
                label: "parent".into(),
                detail: String::new(),
            },
            RawSpan {
                tid: 7,
                cat: SpanCategory::Layout,
                start_us: 120,
                end_us: 220,
                pres_id: 1,
                alloc_bytes: 0,
                net_bytes: 0,
                alloc_count: 0,
                label: "child-1".into(),
                detail: String::new(),
            },
            RawSpan {
                tid: 7,
                cat: SpanCategory::Layout,
                start_us: 220,
                end_us: 400,
                pres_id: 1,
                alloc_bytes: 0,
                net_bytes: 0,
                alloc_count: 0,
                label: "child-2".into(),
                detail: String::new(),
            },
        ];
        let (out, max_d) = assign_span_depths(spans);
        assert_eq!(max_d.get(&7), Some(&1));
        assert_eq!(out[0].label, "parent");
        assert_eq!(out[0].depth, 0);
        assert_eq!(out[1].label, "child-1");
        assert_eq!(out[1].depth, 1);
        assert_eq!(out[2].label, "child-2");
        assert_eq!(out[2].depth, 1);
    }

    #[test]
    fn html_render_escapes_closing_script_tag() {
        let html = render_self_contained_html(r#"{"name":"</script><x>"}"#);
        assert!(html.contains(r#"<\/script>"#));
        assert!(!html.contains("__NEOMACS_TIMELINE_JSON_PAYLOAD__"));
    }
}
