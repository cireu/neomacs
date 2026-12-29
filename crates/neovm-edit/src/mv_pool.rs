//! 专用有界 Rayon 物化视图计算池（`MvComputePool`）与统一协作取消令牌（`CancelToken`）。
//!
//! 设计红线：
//! 1. **严禁污染 Rayon 全局池**：建立独立的低优有界线程池（默认 `clamp(cores / 2, 2..=8)`），
//!    始终为 Elisp 主线程与 120Hz `RenderThread` 留出 CPU 核余量；
//! 2. **取消原语三合一**：`CancelSource` / `CancelToken` 底层直接收编 `neovm_value::WatchSignal`
//!    与可选上游 `WatchGuard`，在任意 Rayon worker（无 Lisp 堆 TLS）上 1~2 次原子读即可毫秒级早退；
//! 3. **1ms 试等滑入后台 + `WakeNotifier` 跨线程唤醒**：支持带超时预算试等、后台完成经
//!    [`neomacs_cml::WakeNotifier`] 唤醒主事件循环，并直接实现 [`neomacs_inc::ChunkExecutor`]。

use crossbeam_channel::{Receiver, RecvTimeoutError, TryRecvError, bounded};
use neomacs_cml::WakeNotifier;
use neomacs_inc::{CancelCheck, ChunkExecutor};
use neovm_value::tagged::gc::{WatchGuard, WatchSignal};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// 协作式取消错误标记。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

/// 取消信号源（归 `MvSlot` / `ParkSlot` 所有，底层统一收编 [`WatchSignal`]）。
#[derive(Clone, Debug)]
pub struct CancelSource {
    signal: WatchSignal,
}

impl Default for CancelSource {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelSource {
    pub fn new() -> Self {
        Self {
            signal: WatchSignal::new(),
        }
    }

    /// 暴露底层 [`WatchSignal`]，便于直接接入 `WatchParkingLot` 或下游监听。
    #[inline]
    pub fn signal(&self) -> &WatchSignal {
        &self.signal
    }

    /// 递增代际号，立即使所有旧代 [`CancelToken`] 失效，并返回新一代令牌。
    #[inline]
    pub fn bump(&self) -> CancelToken {
        let next = self.signal.bump();
        CancelToken {
            slot_signal: self.signal.clone(),
            slot_epoch: next,
            upstream: None,
        }
    }

    /// 读取当前有效代际号对应的令牌（不取消在途作业）。
    #[inline]
    pub fn current(&self) -> CancelToken {
        let cur = self.signal.epoch();
        CancelToken {
            slot_signal: self.signal.clone(),
            slot_epoch: cur,
            upstream: None,
        }
    }
}

/// 传给 Rayon 后台作业的统一协作取消令牌（`Clone + Send + Sync`，零锁、零 TLS 依赖）：
/// 同时监听「显式槽位取消（`slot_signal`）」与「可选上游 Lisp/Buffer 依赖（`upstream: WatchGuard`）」。
#[derive(Clone, Debug)]
pub struct CancelToken {
    slot_signal: WatchSignal,
    slot_epoch: u64,
    upstream: Option<WatchGuard>,
}

impl CancelToken {
    /// 构造一个永不取消的哨兵令牌（用于同步小路径或单测）。
    pub fn never() -> Self {
        static NEVER: OnceLock<WatchSignal> = OnceLock::new();
        let never_sig = NEVER.get_or_init(WatchSignal::new).clone();
        let base = never_sig.epoch();
        Self {
            slot_signal: never_sig,
            slot_epoch: base,
            upstream: None,
        }
    }

    /// 仅绑定上游 [`WatchGuard`] 构造跨线程取消令牌。
    #[inline]
    pub fn from_guard(guard: WatchGuard) -> Self {
        Self::never().with_upstream(guard)
    }

    /// 附加一个上游 [`WatchGuard`]（粗域/精确信号一变脏，后台 Rayon worker 立刻早退）。
    #[inline]
    pub fn with_upstream(mut self, guard: WatchGuard) -> Self {
        self.upstream = Some(guard);
        self
    }

    /// 访问绑定的上游 [`WatchGuard`]（若有）。
    #[inline]
    pub fn upstream(&self) -> Option<&WatchGuard> {
        self.upstream.as_ref()
    }

    /// 跨线程无锁判取消（不依赖调用线程 TLS，主线程与 Rayon worker 均安全）。
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        if self.slot_signal.epoch() != self.slot_epoch {
            return true;
        }
        if let Some(guard) = &self.upstream
            && !guard.is_valid_cross_thread()
        {
            return true;
        }
        false
    }

    #[inline]
    pub fn check(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }
}

impl CancelCheck for CancelToken {
    #[inline]
    fn is_cancelled(&self) -> bool {
        CancelToken::is_cancelled(self)
    }
}

/// [`PendingJob::wait_until`] 的未就绪原因。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitJobMiss {
    TimedOut,
    Disconnected,
}

/// 后台异步作业收割句柄（支持非阻塞收割、超时等待与 `CmlBackend::wait_until` 对接）。
pub struct PendingJob<T> {
    rx: Receiver<T>,
}

impl<T> PendingJob<T> {
    /// 非阻塞轮询结果：`Some(v)` 表示已就绪，`None` 表示仍在后台计算或已取消。
    #[inline]
    pub fn try_take(&self) -> Option<T> {
        match self.rx.try_recv() {
            Ok(v) => Some(v),
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => None,
        }
    }

    /// 阻塞等待直至完成或到达绝对截止时刻 `deadline`（供 `CmlBackend::wait_until` 使用）。
    pub fn wait_until(&self, deadline: Option<Instant>) -> Result<T, WaitJobMiss> {
        match deadline {
            None => self.rx.recv().map_err(|_| WaitJobMiss::Disconnected),
            Some(dl) => match self.rx.recv_deadline(dl) {
                Ok(v) => Ok(v),
                Err(RecvTimeoutError::Timeout) => Err(WaitJobMiss::TimedOut),
                Err(RecvTimeoutError::Disconnected) => Err(WaitJobMiss::Disconnected),
            },
        }
    }

    /// 在指定预算内等待完成；超时返回 `Err(self)` 保留句柄供后续轮询。
    pub fn wait_timeout(self, timeout: Duration) -> Result<T, Self> {
        if timeout.is_zero() {
            return match self.rx.try_recv() {
                Ok(v) => Ok(v),
                Err(_) => Err(self),
            };
        }
        match self.rx.recv_timeout(timeout) {
            Ok(v) => Ok(v),
            Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => Err(self),
        }
    }

    /// 阻塞等待直至完成（主要用于测试或同步强制刷新）。
    pub fn wait_blocking(self) -> Option<T> {
        self.rx.recv().ok()
    }
}

/// 试等派发结果：在预算内算完则直出，超时则滑入后台句柄。
pub enum BudgetedJob<T> {
    Ready(T),
    Pending(PendingJob<T>),
}

/// 全局共享、有界低优的 Rayon 物化视图计算池（内部 `Arc` 包装，可低成本 `Clone`）。
#[derive(Clone)]
pub struct MvComputePool {
    pool: Arc<rayon::ThreadPool>,
    num_threads: usize,
}

fn default_mv_thread_count() -> usize {
    if let Ok(raw) = std::env::var("NEOMACS_MV_THREADS") {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            return parsed.clamp(1, 16);
        }
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    (avail / 2).clamp(2, 8)
}

impl MvComputePool {
    /// 获取进程级共享 MV 计算池（懒初始化，跨 `neovm-edit`/`neovm-text`/`neomacs-layout-engine` 复用）。
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<MvComputePool> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::with_threads(default_mv_thread_count()))
    }

    /// 构造指定线程数的独立计算池（适用于单测或基准对比）。
    pub fn with_threads(num_threads: usize) -> Self {
        let count = num_threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .thread_name(|idx| format!("neomacs-mv-{idx}"))
            .build()
            .expect("build neomacs MvComputePool rayon thread pool");
        Self {
            pool: Arc::new(pool),
            num_threads: count,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// 在本专用 Rayon 池内同步执行并行闭包（如 `par_iter` / `rayon::join`）。
    #[inline]
    pub fn install<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        self.pool.install(op)
    }

    /// 异步派发一项作业到专用 Rayon 池，立即返回 [`PendingJob`] 句柄。
    pub fn spawn_job<T, F>(&self, work: F) -> PendingJob<T>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        self.spawn_job_notifying(None, work)
    }

    /// 异步派发一项作业；作业产出结果写入通道后立即调用 `wake.wake()`，
    /// 唤醒正在休眠的主事件循环（`ControlWake`）或同步试等阻塞点。
    pub fn spawn_job_notifying<T, F>(
        &self,
        wake: Option<Arc<dyn WakeNotifier>>,
        work: F,
    ) -> PendingJob<T>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let (tx, rx) = bounded(1);
        self.pool.spawn(move || {
            let out = work();
            let _ = tx.send(out);
            if let Some(w) = wake {
                w.wake();
            }
        });
        PendingJob { rx }
    }

    /// 异步派发并在 `budget`（如 1ms）内同步试等；超时则无感滑入后台继续计算。
    pub fn spawn_with_budget<T, F>(&self, budget: Duration, work: F) -> BudgetedJob<T>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let job = self.spawn_job(work);
        match job.wait_timeout(budget) {
            Ok(v) => BudgetedJob::Ready(v),
            Err(pending) => BudgetedJob::Pending(pending),
        }
    }
}

impl ChunkExecutor for MvComputePool {
    #[inline]
    fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        self.pool.spawn(task);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neovm_value::tagged::gc::{DomainMask, TestHeap, set_tagged_heap, watch_domain_graph};
    use neovm_value::value::Value;
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Debug, Default)]
    struct CounterWake(AtomicUsize);
    impl WakeNotifier for CounterWake {
        fn wake(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn cancel_token_stops_parallel_scan_early() {
        let pool = MvComputePool::with_threads(2);
        let source = CancelSource::new();
        let token = source.current();
        let visited = Arc::new(AtomicUsize::new(0));

        let v_clone = Arc::clone(&visited);
        let t_clone = token.clone();
        let job = pool.spawn_job(move || {
            let items: Vec<usize> = (0..10_000).collect();
            let res: Result<(), Cancelled> = items.par_iter().try_for_each(|_| {
                t_clone.check()?;
                v_clone.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_micros(50));
                Ok(())
            });
            res
        });

        std::thread::sleep(Duration::from_millis(5));
        let _new_tok = source.bump();
        let outcome = job.wait_blocking();
        assert_eq!(outcome, Some(Err(Cancelled)));
        assert!(visited.load(Ordering::Relaxed) < 5_000);
    }

    #[test]
    fn spawn_with_budget_returns_ready_or_pending() {
        let pool = MvComputePool::with_threads(2);
        match pool.spawn_with_budget(Duration::from_millis(50), || 40usize + 2) {
            BudgetedJob::Ready(v) => assert_eq!(v, 42),
            BudgetedJob::Pending(p) => assert_eq!(p.wait_blocking(), Some(42)),
        }

        match pool.spawn_with_budget(Duration::from_millis(1), || {
            std::thread::sleep(Duration::from_millis(30));
            99usize
        }) {
            BudgetedJob::Ready(v) => assert_eq!(v, 99),
            BudgetedJob::Pending(p) => assert_eq!(p.wait_blocking(), Some(99)),
        }
    }

    #[test]
    fn cancel_token_with_watch_guard_stops_rayon_worker_cross_thread_without_tls() {
        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        // 构造受监听的 face 堆对象，并捕获绑定 DomainMask::FACE 的 WatchGuard。
        let cell = Value::cons(Value::symbol("red"), Value::NIL);
        let guard = WatchGuard::domains_only(DomainMask::FACE).expect("heap installed");
        assert!(watch_domain_graph(cell, DomainMask::FACE));
        assert!(guard.is_valid());
        assert!(guard.is_valid_cross_thread());

        let pool = MvComputePool::with_threads(2);
        let source = CancelSource::new();
        let token = source.current().with_upstream(guard);
        let worker_saw_valid = Arc::new(AtomicBool::new(false));
        let started = Arc::new(AtomicBool::new(false));

        let tok_w = token.clone();
        let valid_w = Arc::clone(&worker_saw_valid);
        let started_w = Arc::clone(&started);

        // Rayon worker 线程没有安装 Lisp 堆 TLS：必须能先看到未取消，再在主线程改堆后毫秒早退！
        let job = pool.spawn_job(move || {
            if !tok_w.is_cancelled() {
                valid_w.store(true, Ordering::Release);
            }
            started_w.store(true, Ordering::Release);
            for _ in 0..2000 {
                if tok_w.is_cancelled() {
                    return Err(Cancelled);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(())
        });

        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        assert!(
            worker_saw_valid.load(Ordering::Acquire),
            "无 TLS 的 Rayon worker 必须在主线程未修改堆前观察到 is_cancelled() == false"
        );

        // 主线程修改受监听 face 对象 -> 推进 DomainWatchEpochs::face_global -> Rayon worker 毫秒级早退！
        cell.set_car(Value::symbol("blue"));
        assert_eq!(job.wait_blocking(), Some(Err(Cancelled)));
    }

    #[test]
    fn watch_guard_cross_thread_fails_closed_after_heap_drop() {
        let guard = {
            let mut heap = TestHeap::new();
            set_tagged_heap(&mut heap);
            let g = WatchGuard::domains_only(DomainMask::FACE).expect("heap installed");
            assert!(g.is_valid_cross_thread());
            g
        };
        // 堆销毁后 Weak<DomainWatchEpochs>::upgrade() 返回 None -> 必须 fail-closed 判失效！
        assert!(!guard.is_valid_cross_thread());
        assert!(guard.is_cancelled_cross_thread());
    }

    #[test]
    fn spawn_job_notifying_wakes_notifier_and_wait_until_works() {
        let pool = MvComputePool::with_threads(2);
        let wake = Arc::new(CounterWake::default());
        let job = pool.spawn_job_notifying(Some(wake.clone()), || {
            std::thread::sleep(Duration::from_millis(15));
            77usize
        });

        // 极短截止时间先返回 TimedOut，随后无截止阻塞等到结果，并确认唤醒器触发恰好 1 次。
        assert_eq!(
            job.wait_until(Some(Instant::now() + Duration::from_millis(1))),
            Err(WaitJobMiss::TimedOut)
        );
        assert_eq!(job.wait_until(None), Ok(77));
        // `wake.wake()` 紧随 `tx.send()` 后执行，留极短自旋确认计数落地。
        let deadline = Instant::now() + Duration::from_millis(50);
        while wake.0.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(wake.0.load(Ordering::SeqCst), 1);
    }
}
