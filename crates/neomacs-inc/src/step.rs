//! Rope-Spine 惰性聚焦契约（`FocusView`）、主线程轻量步进（`LocalStep`）与外侧在途停泊槽（`ParkSlot`）。

use crate::contracts::{CancelCheck, CompositeCancelCheck, DepToken, IncAbort, NackReason, WakeNotifier};
use smallvec::SmallVec;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

/// 主线程轻量单步借用执行结果（允许借用 `'a`，不污染 `Send + 'static`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LocalStepResult<T, H, E = ()> {
    Done(T),
    Abort(IncAbort<H, E>),
}

/// 主线程单步/轻量借用状态机（典型用于 `RingWal` 局部快路径修补）。
pub trait LocalStep {
    type Output;
    type HostEffect: Clone + Send + Sync + 'static;
    type Error: Send + 'static;

    fn run_local(
        self,
        cancel: &dyn CancelCheck,
    ) -> LocalStepResult<Self::Output, Self::HostEffect, Self::Error>;
}

/// `ParkSlot` 向 `FocusView::plan_focus` 暴露的只读在途查询视图（隔离可变调度句柄与纯值 Rope）。
pub trait InFlightQuery<Key> {
    fn is_chunk_in_flight(&self, key: &Key) -> bool;
}

/// 外层 $O(\log N)$ Rope 聚焦探测结果（在主线程廉价执行）。
#[derive(Debug)]
pub enum FocusPlan<ChunkKey, ChunkInput, H, E = ()> {
    /// 目标 `demand` 覆盖区间已全部为 `Measured`（收敛终态）。
    Satisfied,
    /// 目标区间内发现未测且未在途的块（支持一次吐出多个独立块并行计算）。
    Dispatch(SmallVec<[(ChunkKey, ChunkInput); 4]>),
    /// 目标区间剩余未测块均已在 `ParkSlot` 后台运行中，直接等待或接管复用（禁止双发）。
    AwaitInFlight,
    /// 遇未着色区间（`all_fontified == false`）、WAL 失效或其他硬中止。
    Abort(IncAbort<H, E>),
}

/// 统一的 Rope-Spine 惰性聚焦视图契约（覆盖 `BodyView` / `TreeSitterView` / 单叶退化后台任务）。
///
/// 持久化状态 `Self` 保持 100% 纯不可变、无锁可 `Clone`；任意半物化态本身即合法的 `approx` 视图，
/// 同时承载剩余 `Unmeasured` 叶子作为 `rest`。
pub trait FocusView: Clone + PartialEq + Send + Sync + 'static {
    type Demand: Clone + PartialEq + Send + Sync + 'static;
    type ChunkKey: Clone + Eq + Hash + Send + Sync + 'static;
    type ChunkInput: Send + 'static;
    type ChunkOutput: Send + 'static;
    type HostEffect: Clone + Send + Sync + 'static;
    type Error: Send + 'static;

    /// 外层聚焦（主线程 $O(\log N)$）：围绕 `demand` 在持久化 Rope 上规划本拍计算块或秒检 `NeedHostEffect`。
    fn plan_focus(
        &self,
        demand: &Self::Demand,
        in_flight: &dyn InFlightQuery<Self::ChunkKey>,
    ) -> FocusPlan<Self::ChunkKey, Self::ChunkInput, Self::HostEffect, Self::Error>;

    /// 内层块计算（后台 worker 纯函数，零 TLS、协作轮询 `cancel`）。
    fn compute_chunk(
        input: Self::ChunkInput,
        cancel: &dyn CancelCheck,
    ) -> Result<Self::ChunkOutput, IncAbort<Self::HostEffect, Self::Error>>;

    /// $O(\log N)$ 将已完成块 splice 合并回最新 Rope，并执行块级/子树级 Early Cutoff：
    /// 返回 `(new_view, block_summary_or_content_changed)`。
    fn merge_chunk(&self, output: Self::ChunkOutput) -> (Self, bool);

    /// 当外层 `demand` 热切换时判定某个已在途块是否仍被新视口需要（默认保留全部）。
    #[inline]
    fn retains_in_flight(&self, _demand: &Self::Demand, _key: &Self::ChunkKey) -> bool {
        true
    }
}

/// 后台块执行器抽象（解耦 `neomacs-inc` 与具体线程池；生产侧接入 `MvComputePool`，测试侧可注入确定性执行器）。
pub trait ChunkExecutor: Send + Sync {
    fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>);
}

/// 同步就地执行器（主要用于纯同步单测或无并发后端场景）。
#[derive(Clone, Copy, Debug, Default)]
pub struct InlineChunkExecutor;

impl ChunkExecutor for InlineChunkExecutor {
    #[inline]
    fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        task();
    }
}

/// 轻量操作系统线程执行器（不引入 Rayon 依赖即可在 `neomacs-inc` 单测中实测真并发）。
#[derive(Clone, Copy, Debug, Default)]
pub struct ThreadChunkExecutor;

impl ChunkExecutor for ThreadChunkExecutor {
    fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        std::thread::spawn(task);
    }
}

/// 单个后台块的完成回执。
pub struct ChunkCompletion<V: FocusView> {
    pub key: V::ChunkKey,
    pub result: Result<V::ChunkOutput, IncAbort<V::HostEffect, V::Error>>,
}

/// 跨帧区间在途停泊槽契约（与负责持久化结果 + 整槽 Early Cutoff 的 `IncSlot` 正交分离）：
/// 仅在持久化树外侧维护 `in_flight_ranges` 与取消句柄，绝不污染不可变 Rope 树叶。
pub trait ParkSlot {
    type View: FocusView;
    type Dep: DepToken;

    /// 当前可用于 `plan_focus` 的最新基准 Rope 快照（已合并迄今所有完成的后台块）。
    fn working_view(&self) -> Option<&Self::View>;

    /// 更新工作基准视图（如初始化或 WAL 局部 splice 刷新基准）。
    fn sync_working_view(&mut self, view: Self::View);

    /// 清空工作基准视图（通常在硬重置或降级为 Push-Dirty 时使用）。
    fn clear_working_view(&mut self);

    /// 查询当前在途块数量。
    fn in_flight_count(&self) -> usize;

    /// 查询指定 `key` 是否已在途（实现 `InFlightQuery` 的基础查询）。
    fn is_chunk_in_flight(&self, key: &<Self::View as FocusView>::ChunkKey) -> bool;

    /// 派发单个块至 `executor` 并登记到外侧在途表：
    /// 若同一 `key` 已在途则返回 `false`（严格禁止双发）。
    fn submit_chunk(
        &mut self,
        key: <Self::View as FocusView>::ChunkKey,
        input: <Self::View as FocusView>::ChunkInput,
        deps: &[Self::Dep],
        executor: &dyn ChunkExecutor,
        wake: Option<&Arc<dyn WakeNotifier>>,
    ) -> bool;

    /// 非阻塞收割一条已完成（且未被取消丢弃）的后台块回执。
    fn try_recv_chunk(&mut self) -> Option<ChunkCompletion<Self::View>>;

    /// 取消全部在途块并记录负确认原因。
    fn cancel_in_flight(&mut self, reason: NackReason);

    /// 按谓词精准取消不再需要的在途块（例如视口热切换后取消旧离屏块，保留重合块）。
    fn cancel_unmatched_chunks(
        &mut self,
        keep: &dyn Fn(&<Self::View as FocusView>::ChunkKey) -> bool,
        reason: NackReason,
    );

    /// 最近一次触发取消的原因（用于审计与测试断言）。
    fn last_cancel_reason(&self) -> Option<NackReason>;

    /// 绑定/替换当前等待本停泊槽回执的活跃唤醒器（默认空操作）。
    ///
    /// 当新解释器（例如 `ImmediateInterp` 接管 `BudgetedFrameInterp` 遗留的在途块）进入等待前，
    /// 必须先调用本方法再轮询 `try_recv_chunk()`，防止后台块只唤醒已退出的旧唤醒器导致永久死锁。
    #[inline]
    fn attach_wake(&self, _wake: Arc<dyn WakeNotifier>) {}
}

/// 辅助包装：将任意 `&Slot` 适配为只读 [`InFlightQuery`] 传给 `FocusView::plan_focus`。
pub struct ParkInFlightView<'a, Slot: ParkSlot>(pub &'a Slot);

impl<Slot: ParkSlot> InFlightQuery<<Slot::View as FocusView>::ChunkKey>
    for ParkInFlightView<'_, Slot>
{
    #[inline]
    fn is_chunk_in_flight(&self, key: &<Slot::View as FocusView>::ChunkKey) -> bool {
        self.0.is_chunk_in_flight(key)
    }
}

struct InFlightEntry {
    generation: u64,
    cancelled: Arc<AtomicBool>,
}

struct TaggedCompletion<V: FocusView> {
    generation: u64,
    key: V::ChunkKey,
    result: Result<V::ChunkOutput, IncAbort<V::HostEffect, V::Error>>,
}

struct ParkWakeRelay {
    active: Mutex<Option<Arc<dyn WakeNotifier>>>,
}

impl core::fmt::Debug for ParkWakeRelay {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ParkWakeRelay").finish()
    }
}

impl ParkWakeRelay {
    fn new() -> Self {
        Self {
            active: Mutex::new(None),
        }
    }

    fn set(&self, wake: Arc<dyn WakeNotifier>) {
        let mut g = self.active.lock().unwrap_or_else(|e| e.into_inner());
        *g = Some(wake);
    }
}

impl WakeNotifier for ParkWakeRelay {
    fn wake(&self) {
        let target = {
            let g = self.active.lock().unwrap_or_else(|e| e.into_inner());
            g.clone()
        };
        if let Some(w) = target {
            w.wake();
        }
    }
}

/// 开箱即用的标准外侧停泊槽实现：
/// - 在持久化 `FocusView` 外侧维护在途 `HashMap` 与代际号（过期/被取消块的晚到回执自动丢弃）；
/// - 经由动态 `ParkWakeRelay` 转发唤醒，支持跨解释器无竞态接管已在途块；
/// - `Drop` 时自动置位全部在途取消标志，杜绝关窗或作用域退出后的后台孤儿计算。
pub struct StandardParkSlot<V: FocusView, D: DepToken> {
    working: Option<V>,
    in_flight: HashMap<V::ChunkKey, InFlightEntry>,
    next_gen: u64,
    tx: Sender<TaggedCompletion<V>>,
    rx: Receiver<TaggedCompletion<V>>,
    wake_relay: Arc<ParkWakeRelay>,
    last_cancel_reason: Option<NackReason>,
    total_dispatched: usize,
    total_cancelled: usize,
    _dep: core::marker::PhantomData<D>,
}

impl<V: FocusView, D: DepToken> Default for StandardParkSlot<V, D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: FocusView, D: DepToken> StandardParkSlot<V, D> {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            working: None,
            in_flight: HashMap::new(),
            next_gen: 1,
            tx,
            rx,
            wake_relay: Arc::new(ParkWakeRelay::new()),
            last_cancel_reason: None,
            total_dispatched: 0,
            total_cancelled: 0,
            _dep: core::marker::PhantomData,
        }
    }

    /// 累计向执行器派发过的块总数（用于双发检测与性能统计）。
    #[inline]
    pub fn total_dispatched(&self) -> usize {
        self.total_dispatched
    }

    /// 累计取消过的在途块总数。
    #[inline]
    pub fn total_cancelled(&self) -> usize {
        self.total_cancelled
    }
}

impl<V: FocusView, D: DepToken> Drop for StandardParkSlot<V, D> {
    fn drop(&mut self) {
        self.cancel_in_flight(NackReason::Closed);
    }
}

impl<V: FocusView, D: DepToken> ParkSlot for StandardParkSlot<V, D> {
    type View = V;
    type Dep = D;

    #[inline]
    fn working_view(&self) -> Option<&Self::View> {
        self.working.as_ref()
    }

    #[inline]
    fn sync_working_view(&mut self, view: Self::View) {
        self.working = Some(view);
    }

    #[inline]
    fn clear_working_view(&mut self) {
        self.working = None;
    }

    #[inline]
    fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    #[inline]
    fn is_chunk_in_flight(&self, key: &V::ChunkKey) -> bool {
        self.in_flight.contains_key(key)
    }

    fn submit_chunk(
        &mut self,
        key: V::ChunkKey,
        input: V::ChunkInput,
        deps: &[Self::Dep],
        executor: &dyn ChunkExecutor,
        wake: Option<&Arc<dyn WakeNotifier>>,
    ) -> bool {
        if self.in_flight.contains_key(&key) {
            return false;
        }
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let dep_vec: SmallVec<[D; 4]> = deps.iter().cloned().collect();
        let cancel_check = CompositeCancelCheck::new(Arc::clone(&cancelled), dep_vec);
        let tx = self.tx.clone();
        if let Some(w) = wake {
            self.wake_relay.set(Arc::clone(w));
        }
        let relay = Arc::clone(&self.wake_relay);
        let key_clone = key.clone();

        self.in_flight.insert(
            key,
            InFlightEntry {
                generation,
                cancelled,
            },
        );
        self.total_dispatched += 1;

        executor.spawn_chunk(Box::new(move || {
            let result = V::compute_chunk(input, &cancel_check);
            let _ = tx.send(TaggedCompletion {
                generation,
                key: key_clone,
                result,
            });
            relay.wake();
        }));
        true
    }

    fn try_recv_chunk(&mut self) -> Option<ChunkCompletion<Self::View>> {
        loop {
            match self.rx.try_recv() {
                Ok(msg) => {
                    let matched = self
                        .in_flight
                        .get(&msg.key)
                        .is_some_and(|e| e.generation == msg.generation);
                    if matched {
                        self.in_flight.remove(&msg.key);
                        return Some(ChunkCompletion {
                            key: msg.key,
                            result: msg.result,
                        });
                    }
                    // 过期或已取消块的晚到回执直接丢弃，继续排空下一条。
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return None,
            }
        }
    }

    fn cancel_in_flight(&mut self, reason: NackReason) {
        self.last_cancel_reason = Some(reason);
        for (_, entry) in self.in_flight.drain() {
            entry.cancelled.store(true, Ordering::Release);
            self.total_cancelled += 1;
        }
    }

    fn cancel_unmatched_chunks(
        &mut self,
        keep: &dyn Fn(&V::ChunkKey) -> bool,
        reason: NackReason,
    ) {
        let mut removed = false;
        self.in_flight.retain(|k, entry| {
            if keep(k) {
                true
            } else {
                entry.cancelled.store(true, Ordering::Release);
                self.total_cancelled += 1;
                removed = true;
                false
            }
        });
        if removed {
            self.last_cancel_reason = Some(reason);
        }
    }

    #[inline]
    fn last_cancel_reason(&self) -> Option<NackReason> {
        self.last_cancel_reason
    }

    #[inline]
    fn attach_wake(&self, wake: Arc<dyn WakeNotifier>) {
        self.wake_relay.set(wake);
    }
}

/// 并发/预算解释器内部的改造版 SRFI-41 双层控制原语（全放栈枚举，零 `Lazy(Box)`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValPromise<T, Handle> {
    Ready(T),
    InFlight(Handle),
}
