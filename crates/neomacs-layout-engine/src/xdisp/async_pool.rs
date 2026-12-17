//! 新一代 Layout 引擎第 5 层：后台异步多核 Layout 调度池与 `NeedLispEval` 协同通道。
//!
//! 实现“单线程 Elisp（1-shot Delimited Cont）× 异步多核 Layout”架构的后台端：
//! 1. **覆盖式帧请求 Mailbox**：高频刷屏（如 `telega` / `ewoc` 流式输出）只保留最新快照，自动合帧；
//! 2. **独立后台工作线程**：消费不可变 [`SharedTextSnapshot`]（Chunked Rope CoW 快照）并行排版，
//!    期间 Elisp 主线程零阻塞，可持续响应 Timer 与 Process Filter；
//! 3. **双通道协同**：
//!    - 常规完成 → 原子发布至 [`GeometryMailbox`]，供 Elisp 下次几何查询 Epoch 命中直返；
//!    - 遇未着色区间 → 发送 [`NeedLispEval::Fontify`] 回主线程（绝不持有任何 Lisp 锁或重入 `&mut Context`）；
//!    - 同步提权查询（`UrgentQuery`）→ 为 1-shot 挂起的 Elisp 续体优先计算单窗几何并回发结果。

use super::body_view::{BodyLayoutContext, BodyViewSlot};
use super::iterator::{MonospaceMeasurer, WindowLayoutParams};
use super::text_source::{DisplayPropertySnapshot, SharedTextSnapshot, TextPos};
use super::window_matrix::{
    BufferDirtyWindow, GeometryMailbox, LayoutFastPath, SealedWindowGeometry, WindowDisplayMatrix,
    WindowGeometryEpoch, WindowLayoutReport,
};
use neomacs_display_protocol::types::Rect;
use neovm_core::buffer::{BufferSnapshot, EmacsByteRange, RingWal};
use neovm_core::mv::{HostEffectReq, SyncStatus, TreeDemand};
use neovm_core::mv_pool::MvComputePool;
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// 后台 Layout 请求主线程协助执行的回调任务（绝不持锁重入，按 Epoch 校验防过期）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NeedLispEval {
    Fontify {
        window_id: u64,
        buffer_id: u64,
        charpos: usize,
        epoch: WindowGeometryEpoch,
    },
}

/// 单个窗口的不可变异步布局作业（全程 `Send + 'static`，零 GC 句柄、零 `&mut Context`）。
#[derive(Clone, Debug)]
pub struct WindowLayoutJob {
    pub window_id: u64,
    pub epoch: WindowGeometryEpoch,
    pub text: SharedTextSnapshot,
    pub props: DisplayPropertySnapshot,
    pub params: WindowLayoutParams,
    pub dirty: BufferDirtyWindow,
    pub window_start: TextPos,
    pub point_charpos: usize,
    pub outer_bounds: Rect,
}

/// 异步 Layout 池的运行时统计（供并发测试与性能遥测直接断言）。
#[derive(Default)]
pub struct AsyncLayoutStats {
    pub jobs_submitted: AtomicU64,
    pub jobs_coalesced: AtomicU64,
    pub jobs_completed: AtomicU64,
    pub urgent_queries_completed: AtomicU64,
    pub fontify_requests_emitted: AtomicU64,
    pub total_rows_reused: AtomicU64,
    pub total_rows_rebuilt: AtomicU64,
    pub window_id_fast_path_hits: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsyncLayoutStatsSnapshot {
    pub jobs_submitted: u64,
    pub jobs_coalesced: u64,
    pub jobs_completed: u64,
    pub urgent_queries_completed: u64,
    pub fontify_requests_emitted: u64,
    pub total_rows_reused: u64,
    pub total_rows_rebuilt: u64,
    pub window_id_fast_path_hits: u64,
}

impl AsyncLayoutStats {
    pub fn snapshot(&self) -> AsyncLayoutStatsSnapshot {
        AsyncLayoutStatsSnapshot {
            jobs_submitted: self.jobs_submitted.load(Ordering::Relaxed),
            jobs_coalesced: self.jobs_coalesced.load(Ordering::Relaxed),
            jobs_completed: self.jobs_completed.load(Ordering::Relaxed),
            urgent_queries_completed: self.urgent_queries_completed.load(Ordering::Relaxed),
            fontify_requests_emitted: self.fontify_requests_emitted.load(Ordering::Relaxed),
            total_rows_reused: self.total_rows_reused.load(Ordering::Relaxed),
            total_rows_rebuilt: self.total_rows_rebuilt.load(Ordering::Relaxed),
            window_id_fast_path_hits: self.window_id_fast_path_hits.load(Ordering::Relaxed),
        }
    }
}

struct UrgentRequest {
    job: WindowLayoutJob,
    reply: SyncSender<Result<SealedWindowGeometry, NeedLispEval>>,
}

struct SharedQueue {
    /// 常规异步提交：按 `window_id` 覆盖保留最新快照，高频刷新自动合帧。
    pending_by_window: FxHashMap<u64, WindowLayoutJob>,
    /// 高优先级同步提权查询（Elisp 1-shot 挂起等待结果）。
    urgent: Vec<UrgentRequest>,
    shutdown: bool,
}

/// 后台异步 Layout 工作池（持有持久化窗口双矩阵 + 专用 Rayon `MvComputePool` + 覆盖式 Mailbox + `GeometryMailbox`）。
pub struct AsyncLayoutPool {
    queue: Arc<(Mutex<SharedQueue>, Condvar)>,
    mailbox: GeometryMailbox,
    mv_pool: MvComputePool,
    need_lisp_rx: Receiver<NeedLispEval>,
    stats: Arc<AsyncLayoutStats>,
    busy: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl AsyncLayoutPool {
    /// 启动后台 Layout 工作线程与专用有界 Rayon 物化视图计算池。
    pub fn spawn(mailbox: GeometryMailbox) -> Self {
        let queue = Arc::new((
            Mutex::new(SharedQueue {
                pending_by_window: FxHashMap::default(),
                urgent: Vec::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (need_lisp_tx, need_lisp_rx) = channel::<NeedLispEval>();
        let stats = Arc::new(AsyncLayoutStats::default());
        let busy = Arc::new(AtomicBool::new(false));
        let mv_pool = MvComputePool::global().clone();

        let q_clone = Arc::clone(&queue);
        let mb_clone = mailbox.clone();
        let stats_clone = Arc::clone(&stats);
        let busy_clone = Arc::clone(&busy);

        let worker = thread::Builder::new()
            .name("neomacs-xdisp-layout".to_string())
            .spawn(move || {
                worker_loop(q_clone, mb_clone, need_lisp_tx, stats_clone, busy_clone);
            })
            .expect("spawn neomacs-xdisp-layout worker");

        Self {
            queue,
            mailbox,
            mv_pool,
            need_lisp_rx,
            stats,
            busy,
            worker: Some(worker),
        }
    }

    /// 访问内置专用有界 Rayon 物化视图计算池（供 `BodyView` 与旁路搜索/语法视图复用）。
    #[inline]
    pub fn mv_pool(&self) -> &MvComputePool {
        &self.mv_pool
    }

    /// 驱动单个窗口的持久化 [`BodyViewSlot`]：
    /// 1ms 内同步试等完成即直接返回 `UpToDate`，超时自动滑入专用 Rayon 池后台爆算并在完成后 WAL Rebase；
    /// 遇未着色段直接回报 `HostEffectReq::NeedFontify` 交还主线程安全点着色。
    pub fn sync_body_view(
        &self,
        slot: &mut BodyViewSlot,
        snap: &BufferSnapshot,
        wal: &RingWal,
        ctx: &BodyLayoutContext,
        viewport_range: EmacsByteRange,
        sync_budget: Duration,
    ) -> SyncStatus {
        let demand = TreeDemand::ByteRange(viewport_range);
        let status = slot.sync(snap, snap.lsn, wal, ctx, &demand, &self.mv_pool, sync_budget);
        if matches!(status, SyncStatus::NeedHostEffect(HostEffectReq::NeedFontify(_))) {
            self.stats
                .fontify_requests_emitted
                .fetch_add(1, Ordering::Relaxed);
        }
        status
    }

    #[inline]
    pub fn mailbox(&self) -> &GeometryMailbox {
        &self.mailbox
    }

    #[inline]
    pub fn stats(&self) -> AsyncLayoutStatsSnapshot {
        self.stats.snapshot()
    }

    #[inline]
    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    /// 非阻塞异步投递一帧窗口布局作业（立即返回，不阻塞 Elisp 执行 Timer / Process Filter）。
    pub fn submit_async(&self, job: WindowLayoutJob) {
        self.stats.jobs_submitted.fetch_add(1, Ordering::Relaxed);
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if q.pending_by_window.insert(job.window_id, job).is_some() {
            self.stats.jobs_coalesced.fetch_add(1, Ordering::Relaxed);
        }
        cvar.notify_one();
    }

    /// 提权同步查询（供 1-shot Continuation `Perform(LayoutQuery)` 调用）：
    /// 先查 `GeometryMailbox` Epoch，命中即纳秒直返；未命中则投递高优队列并返回一个接收端供挂起/轮询。
    pub fn query_or_dispatch_urgent(
        &self,
        job: WindowLayoutJob,
    ) -> Result<Arc<SealedWindowGeometry>, Receiver<Result<SealedWindowGeometry, NeedLispEval>>> {
        if let Some(fresh) = self.mailbox.get_if_fresh(job.window_id, job.epoch) {
            return Ok(fresh);
        }
        let (tx, rx) = sync_channel(1);
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.urgent.push(UrgentRequest { job, reply: tx });
        cvar.notify_one();
        Err(rx)
    }

    /// 非阻塞拉取后台发回的 `NeedLispEval` 请求（主线程可在安全点排空并执行 `jit-lock`）。
    pub fn drain_need_lisp(&self) -> Vec<NeedLispEval> {
        self.need_lisp_rx.try_iter().collect()
    }
}

impl Drop for AsyncLayoutPool {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.queue;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            q.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop(
    queue: Arc<(Mutex<SharedQueue>, Condvar)>,
    mailbox: GeometryMailbox,
    need_lisp_tx: Sender<NeedLispEval>,
    stats: Arc<AsyncLayoutStats>,
    busy: Arc<AtomicBool>,
) {
    let mut matrices: FxHashMap<u64, WindowDisplayMatrix> = FxHashMap::default();
    let measurer = MonospaceMeasurer;

    loop {
        let next_work = {
            let (lock, cvar) = &*queue;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            while q.urgent.is_empty() && q.pending_by_window.is_empty() && !q.shutdown {
                busy.store(false, Ordering::Release);
                q = cvar.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            if q.shutdown && q.urgent.is_empty() && q.pending_by_window.is_empty() {
                break;
            }
            busy.store(true, Ordering::Release);
            if !q.urgent.is_empty() {
                WorkItem::Urgent(q.urgent.remove(0))
            } else {
                let first_key = *q.pending_by_window.keys().next().unwrap();
                let job = q.pending_by_window.remove(&first_key).unwrap();
                WorkItem::Async(job)
            }
        };

        match next_work {
            WorkItem::Urgent(req) => {
                let outcome = execute_job(&mut matrices, &req.job, &measurer, &stats);
                match outcome {
                    Ok(geom) => {
                        mailbox.publish(geom.clone());
                        stats.urgent_queries_completed.fetch_add(1, Ordering::Relaxed);
                        let _ = req.reply.send(Ok(geom));
                    }
                    Err(need) => {
                        stats.fontify_requests_emitted.fetch_add(1, Ordering::Relaxed);
                        let _ = req.reply.send(Err(need));
                    }
                }
            }
            WorkItem::Async(job) => {
                match execute_job(&mut matrices, &job, &measurer, &stats) {
                    Ok(geom) => {
                        mailbox.publish(geom);
                        stats.jobs_completed.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(need) => {
                        stats.fontify_requests_emitted.fetch_add(1, Ordering::Relaxed);
                        let _ = need_lisp_tx.send(need);
                    }
                }
            }
        }
    }
    busy.store(false, Ordering::Release);
}

enum WorkItem {
    Urgent(UrgentRequest),
    Async(WindowLayoutJob),
}

fn execute_job(
    matrices: &mut FxHashMap<u64, WindowDisplayMatrix>,
    job: &WindowLayoutJob,
    measurer: &MonospaceMeasurer,
    stats: &AsyncLayoutStats,
) -> Result<SealedWindowGeometry, NeedLispEval> {
    let matrix = matrices
        .entry(job.window_id)
        .or_insert_with(|| WindowDisplayMatrix::new(job.window_id));
    let report: WindowLayoutReport = matrix.redisplay_window(
        &job.text,
        &job.props,
        &job.params,
        &job.dirty,
        job.window_start,
        job.point_charpos,
        measurer,
    );
    stats
        .total_rows_reused
        .fetch_add(report.reused_rows as u64, Ordering::Relaxed);
    stats
        .total_rows_rebuilt
        .fetch_add(report.rebuilt_rows as u64, Ordering::Relaxed);
    if matches!(
        report.fast_path,
        LayoutFastPath::WindowIdOutsideViewport | LayoutFastPath::WindowIdPartialReuse
    ) {
        stats
            .window_id_fast_path_hits
            .fetch_add(1, Ordering::Relaxed);
    }

    if let LayoutFastPath::PausedForFontify(charpos) = report.fast_path {
        return Err(NeedLispEval::Fontify {
            window_id: job.window_id,
            buffer_id: job.dirty.buffer_id,
            charpos,
            epoch: job.epoch,
        });
    }

    Ok(SealedWindowGeometry::from_matrix(
        matrix,
        job.epoch,
        report.cursor,
        job.outer_bounds,
    ))
}
