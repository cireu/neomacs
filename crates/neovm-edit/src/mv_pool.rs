//! 专用有界 Rayon 物化视图计算池（`MvComputePool`）与协作式取消令牌（`CancelToken`）。
//!
//! 设计红线：
//! 1. **严禁污染 Rayon 全局池**：建立独立的低优有界线程池（默认 `clamp(cores / 2, 2..=8)`），
//!    始终为 Elisp 主线程与 120Hz `RenderThread` 留出 CPU 核余量；
//! 2. **协作式取消**：每个视图槽持有单调递增 `AtomicU64` generation，后台 Rayon worker
//!    每处理 1 个分片仅需 1 次 `Relaxed` 读检查，滚屏/快敲打断时毫秒级早退；
//! 3. **1ms 试等滑入后台**：支持带超时预算（如 1ms）的同步试等，小任务当帧直出，
//!    重任务无缝转入后台继续算，绝不阻塞键盘与渲染主循环。

use crossbeam_channel::{Receiver, RecvTimeoutError, TryRecvError, bounded};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// 协作式取消错误标记。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

/// 取消信号源（归 `MvSlot` 所有，每次重置或启动新一代作业时递增代际号）。
#[derive(Clone, Debug)]
pub struct CancelSource {
    generation: Arc<AtomicU64>,
}

impl Default for CancelSource {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelSource {
    pub fn new() -> Self {
        Self {
            generation: Arc::new(AtomicU64::new(1)),
        }
    }

    /// 递增代际号，立即使所有旧代 [`CancelToken`] 失效，并返回新一代令牌。
    #[inline]
    pub fn bump(&self) -> CancelToken {
        let next = self.generation.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        CancelToken {
            generation: Arc::clone(&self.generation),
            expected: next,
        }
    }

    /// 读取当前有效代际号对应的令牌（不取消在途作业）。
    #[inline]
    pub fn current(&self) -> CancelToken {
        let cur = self.generation.load(Ordering::Relaxed);
        CancelToken {
            generation: Arc::clone(&self.generation),
            expected: cur,
        }
    }
}

/// 传给 Rayon 后台作业的轻量只读取消令牌（`Clone + Send + Sync`）。
#[derive(Clone, Debug)]
pub struct CancelToken {
    generation: Arc<AtomicU64>,
    expected: u64,
}

impl CancelToken {
    /// 构造一个永不取消的哨兵令牌（用于同步小路径或单测）。
    pub fn never() -> Self {
        static NEVER: OnceLock<Arc<AtomicU64>> = OnceLock::new();
        let never_gen = Arc::clone(NEVER.get_or_init(|| Arc::new(AtomicU64::new(0))));
        Self {
            generation: never_gen,
            expected: 0,
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.generation.load(Ordering::Relaxed) != self.expected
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

/// 后台异步作业收割句柄。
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
        let (tx, rx) = bounded(1);
        self.pool.spawn(move || {
            let out = work();
            let _ = tx.send(out);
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

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::sync::atomic::AtomicUsize;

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
}
