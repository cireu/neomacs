//! 统一延迟增量物化视图抽象（`MaterializedView` + `MvSlot<V>` 驱动器）。
//!
//! 所有旁路与渲染物化视图（`BodyView`、`SearchBloomView`、`TrigramIndexView`、
//! `RegexMatchView`、`TreeSitterView`、`SyntaxDfaView`）统一实现 [`MaterializedView`]，
//! 并交由通用驱动壳 [`MvSlot`] 托管：
//! - 按 [`WalInterest`] 自动过滤无关 WAL 变更（0 计算快进 LSN）；
//! - 自动检测 `Context` 语境变化与 `WalSlice::ResetRequired` 熔断推倒；
//! - 支持 1ms 同步试等滑入专用 Rayon [`MvComputePool`] 后台爆算 + [`CancelToken`] 早退；
//! - 后台算完 `V@lsn_k` 返回时若主线程已推进到 `lsn_now`，自动执行 `(lsn_k..=lsn_now]`
//!   增量 WAL Rebase 后原子发布，避免后台 Stale 白算。

use crate::buffer::position::{EmacsBytePos, EmacsByteRange};
use crate::buffer::wal::{
    BufferChange, DisplayVarMask, Lsn, OwnedWalSlice, RingWal, WalEntry, WalInterest,
};
use crate::mv_pool::{BudgetedJob, CancelSource, CancelToken, Cancelled, MvComputePool, PendingJob};
use neomacs_cml::WakeNotifier;
use neomacs_inc::{
    CancelCheck, Expr, IncAbort, IncError, NackReason, ReflectAlgebra, WorkKey, WorkUnit,
    join_balanced,
};
use neovm_value::sum_tree::{Bias, Dimension, SoaSummary, SumTree, TreeItem};
use neovm_value::tagged::watch::WatchGuard;
use rayon::prelude::*;
pub use smallvec::SmallVec;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

/// 增量消费 WAL 后的结构化决策（用枚举替代隐式布尔状态机）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalApplyOutcome {
    /// 已就地完成轻量修补或将脏段标回 `Unmeasured` / `Unscanned`。
    Applied,
    /// 当前 WAL 批次无法低成本增量修补（如倒排脏块比例超阈值），请驱动切到 `rebuild`。
    NeedsRebuild,
}

/// 上下文变更对持久化 `SumTreeView` 已有已测块的影响分类。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextChange {
    /// 上下文语义完全等价（无需替换 `ctx`，无需标脏）。
    Unchanged,
    /// 全局结构上下文未变，可无缝替换为新 `ctx`，并仅对 `dirty_ranges` 中的字节区间局部标脏
    /// （若 `dirty_ranges` 为空，则已有已测块 100% 保留零失效，仅新未测块使用新 `ctx`）。
    LocalDirty {
        dirty_ranges: SmallVec<[EmacsByteRange; 4]>,
    },
    /// 全局结构上下文变化（如窗口宽度/字体/折行模式/tab-width 变更），必须 O(1) 折叠整树重建。
    FullReset,
}

/// 后台调度优先级。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputePriority {
    /// 视口关键路径（如 `BodyView`），优先试等并在超时后高优计算。
    Urgent,
    /// 旁路索引与预热（如 `SearchBloomView` / `TrigramIndexView` / 后台补扫）。
    Background,
}

/// 视图在纯只读快照计算过程中遇到需要主线程 Elisp 介入的副作用请求。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostEffectReq {
    /// 需要主线程对指定字节区间执行 `jit-lock` / fontification。
    NeedFontify(EmacsByteRange),
    /// 需要主线程求值动态 `:eval` / display 回调。
    NeedEvalDisplay(EmacsByteRange),
}

/// 物化计算步骤返回状态。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MvStep<T> {
    Ready(T),
    Cancelled,
    NeedHostEffect(HostEffectReq),
}

/// 所有延迟增量物化视图的统一顶层契约（编译期保证 100% 不含裸 GC `Value`）。
pub trait MaterializedView: Clone + Send + Sync + 'static {
    /// 视图消费的不可变跨线程快照类型（如 `SharedRopeSnapshot` 或多表 `BufferSnapshot`）。
    type Snapshot: Clone + Send + Sync + 'static;
    /// 决定视图语义有效性的外部上下文指纹；变化时驱动器自动触发推倒重建。
    type Context: Clone + PartialEq + Send + Sync + 'static;
    /// 按需填实目标（如视口范围或搜索方向窗口；全量索引填 `()`）。
    type Demand: Clone + Send + Sync + 'static;

    /// 声明订阅的 WAL 事件域掩码。
    fn interest(&self) -> WalInterest;

    /// 声明调度优先级（默认为后台）。
    fn priority(&self) -> ComputePriority {
        ComputePriority::Background
    }

    /// 消费已按 `interest()` 过滤后的增量 WAL 批次。
    fn apply_wal(
        &mut self,
        snap: &Self::Snapshot,
        ctx: &Self::Context,
        changes: &[WalEntry],
    ) -> WalApplyOutcome;

    /// 推倒重建入口（在 `ResetRequired` / `Context` 变化 / `NeedsRebuild` 时由驱动调用）。
    ///
    /// - 虚拟化壳型 MV（`BodyView` / `RegexMatchView`）：可 O(1) 返回单叶占位树；
    /// - 全量聚合/倒排 MV（`SearchBloomView` / `TrigramIndexView`）：利用 `pool` (Rayon)
    ///   多核并行重建，并周期检查 `cancel`。
    fn rebuild(
        snap: &Self::Snapshot,
        ctx: &Self::Context,
        pool: &MvComputePool,
        cancel: &CancelToken,
    ) -> Result<Self, Cancelled>
    where
        Self: Sized;

    /// 是否建议把当前 `demand` 的 `materialize` 放入后台 Rayon 池试等执行（默认 `false`，小操作零线程税）。
    fn should_materialize_async(&self, _demand: &Self::Demand) -> bool {
        false
    }

    /// 按需填实入口（默认无操作），将 `demand` 覆盖的未算区间在 `pool` 上填实。
    fn materialize(
        &mut self,
        _snap: &Self::Snapshot,
        _ctx: &Self::Context,
        _demand: &Self::Demand,
        _pool: &MvComputePool,
        _cancel: &CancelToken,
    ) -> MvStep<()> {
        MvStep::Ready(())
    }
}

/// 正在后台 Rayon 池中执行的异步重建/物化作业结果包。
struct ComputedView<V: MaterializedView> {
    target_lsn: Lsn,
    ctx: V::Context,
    outcome: MvStep<V>,
}

/// 同步一次 `MvSlot` 后的状态回报。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SyncStatus {
    /// 已同步至当前快照 `LSN`，可直接读 `slot.committed()`。
    UpToDate,
    /// 本次无感滑入后台 Rayon 计算中，`slot.committed()` 仍保留上一稳定版本供展示/兜底。
    ComputingInBackground,
    /// 需要主线程先处理 Elisp 副作用（如 `jit-lock`）后再推进下一 LSN 续排。
    NeedHostEffect(HostEffectReq),
}

/// 统一托管单个 [`MaterializedView`] 实例的状态机驱动器。
pub struct MvSlot<V: MaterializedView> {
    applied_lsn: Lsn,
    ctx: V::Context,
    committed: Arc<V>,
    cancel_source: CancelSource,
    dep_guard: Option<WatchGuard>,
    wake: Option<Arc<dyn WakeNotifier>>,
    in_flight: Option<PendingJob<ComputedView<V>>>,
    /// 后台作业曾被取消或正在重算，需要持续检查推进。
    dirty_needs_compute: bool,
}

impl<V: MaterializedView> MvSlot<V> {
    /// 以指定初始状态创建驱动槽。
    pub fn new(initial_lsn: Lsn, ctx: V::Context, initial: V) -> Self {
        Self {
            applied_lsn: initial_lsn,
            ctx,
            committed: Arc::new(initial),
            cancel_source: CancelSource::new(),
            dep_guard: None,
            wake: None,
            in_flight: None,
            dirty_needs_compute: false,
        }
    }

    /// 绑定上游 Lisp/堆依赖守卫（上游粗域或精确信号变脏时自动令后台 Rayon 任务毫秒级早退）。
    #[inline]
    pub fn with_dep_guard(mut self, guard: WatchGuard) -> Self {
        self.dep_guard = Some(guard);
        self
    }

    /// 更新或清除上游依赖守卫。
    #[inline]
    pub fn set_dep_guard(&mut self, guard: Option<WatchGuard>) {
        self.dep_guard = guard;
    }

    /// 只读访问已绑定的上游依赖守卫。
    #[inline]
    pub fn dep_guard(&self) -> Option<&WatchGuard> {
        self.dep_guard.as_ref()
    }

    /// 检查已绑定的上游依赖是否仍有效（未绑定时恒返回 `true`）。
    #[inline]
    pub fn is_dep_valid(&self) -> bool {
        self.dep_guard.as_ref().is_none_or(WatchGuard::is_valid)
    }

    /// 绑定跨线程唤醒器（后台作业算完后立即唤醒主循环，如 `MainLoopWakeNotifier`）。
    #[inline]
    pub fn with_wake_notifier(mut self, wake: Arc<dyn WakeNotifier>) -> Self {
        self.wake = Some(wake);
        self
    }

    /// 更新或清除跨线程唤醒器。
    #[inline]
    pub fn set_wake_notifier(&mut self, wake: Option<Arc<dyn WakeNotifier>>) {
        self.wake = wake;
    }

    /// 只读访问已绑定的跨线程唤醒器。
    #[inline]
    pub fn wake_notifier(&self) -> Option<&Arc<dyn WakeNotifier>> {
        self.wake.as_ref()
    }

    #[inline]
    fn mint_cancel_token(&self, bump: bool) -> CancelToken {
        let base = if bump {
            self.cancel_source.bump()
        } else {
            self.cancel_source.current()
        };
        match &self.dep_guard {
            Some(guard) => base.with_upstream(guard.clone()),
            None => base,
        }
    }

    /// 零拷贝读取最新已提交的不可变视图快照。
    #[inline]
    pub fn committed(&self) -> &Arc<V> {
        &self.committed
    }

    #[inline]
    pub const fn applied_lsn(&self) -> Lsn {
        self.applied_lsn
    }

    #[inline]
    pub fn context(&self) -> &V::Context {
        &self.ctx
    }

    #[inline]
    pub fn has_in_flight(&self) -> bool {
        self.in_flight.is_some()
    }

    /// 主动取消在途后台计算（如窗口关闭或 Buffer 切换）。
    pub fn cancel_in_flight(&mut self) {
        let _ = self.cancel_source.bump();
        self.in_flight = None;
    }

    /// 非阻塞收割已完成的后台计算成果，并在主线程 LSN 已前进时自动执行 WAL 增量 Rebase。
    pub fn poll_in_flight(
        &mut self,
        snap: &V::Snapshot,
        snap_lsn: Lsn,
        wal: &RingWal,
        ctx: &V::Context,
    ) -> Option<HostEffectReq> {
        let ready = self.in_flight.as_ref().and_then(PendingJob::try_take)?;
        self.in_flight = None;

        // 上下文已变或结果比已提交版本更老，直接丢弃过期成果。
        if &ready.ctx != ctx || ready.target_lsn < self.applied_lsn {
            self.dirty_needs_compute = true;
            return None;
        }

        match ready.outcome {
            MvStep::Cancelled => {
                self.dirty_needs_compute = true;
                None
            }
            MvStep::NeedHostEffect(req) => {
                self.dirty_needs_compute = true;
                Some(req)
            }
            MvStep::Ready(mut computed) => {
                // 关键：Zed 式后台 WAL 增量 Rebase！
                // 后台算完 `V@target_lsn` 回来若主线程已走到 `snap_lsn`，
                // 不丢弃刚算好的重成果，而是直接消费 `(target_lsn..=snap_lsn]` 的增量 WAL。
                if ready.target_lsn < snap_lsn {
                    match wal.slice_since(ready.target_lsn).into_owned() {
                        OwnedWalSlice::UpToDate => {
                            self.commit_view(snap_lsn, ctx.clone(), computed);
                        }
                        OwnedWalSlice::ResetRequired => {
                            // 期间 WAL 溢出或发生全局 Reset，标记待下一轮重建。
                            self.dirty_needs_compute = true;
                        }
                        OwnedWalSlice::Incremental(entries) => {
                            let relevant = filter_entries(&entries, computed.interest());
                            if relevant.is_empty()
                                || computed.apply_wal(snap, ctx, &relevant)
                                    == WalApplyOutcome::Applied
                            {
                                self.commit_view(snap_lsn, ctx.clone(), computed);
                            } else {
                                self.dirty_needs_compute = true;
                            }
                        }
                    }
                } else {
                    self.commit_view(ready.target_lsn, ctx.clone(), computed);
                }
                None
            }
        }
    }

    /// 统一同步入口：消费 WAL → 必要时在 `sync_budget` 内试等或滑入 Rayon `pool` 后台爆算。
    pub fn sync(
        &mut self,
        snap: &V::Snapshot,
        snap_lsn: Lsn,
        wal: &RingWal,
        ctx: &V::Context,
        demand: &V::Demand,
        pool: &MvComputePool,
        sync_budget: Duration,
    ) -> SyncStatus {
        if let Some(req) = self.poll_in_flight(snap, snap_lsn, wal, ctx) {
            return SyncStatus::NeedHostEffect(req);
        }

        // 1. 检测上下文指纹变化或 WAL 熔断
        let ctx_changed = &self.ctx != ctx;
        let wal_delta = if ctx_changed {
            OwnedWalSlice::ResetRequired
        } else {
            wal.slice_since(self.applied_lsn).into_owned()
        };

        match wal_delta {
            OwnedWalSlice::UpToDate if !self.dirty_needs_compute => {
                // 若仍需按需补算（如视口滚到未测区间），执行 materialize
                return self.run_materialize_on_committed(
                    snap,
                    snap_lsn,
                    ctx,
                    demand,
                    pool,
                    sync_budget,
                );
            }
            OwnedWalSlice::ResetRequired => {
                return self.dispatch_rebuild(snap, snap_lsn, ctx, demand, pool, sync_budget);
            }
            OwnedWalSlice::UpToDate => {
                return self.dispatch_rebuild(snap, snap_lsn, ctx, demand, pool, sync_budget);
            }
            OwnedWalSlice::Incremental(entries) => {
                let relevant = filter_entries(&entries, self.committed.interest());
                if relevant.is_empty() {
                    // 全部变更都不在本视图订阅域内：0 计算直接推进 LSN！
                    self.applied_lsn = snap_lsn;
                    return self.run_materialize_on_committed(
                        snap,
                        snap_lsn,
                        ctx,
                        demand,
                        pool,
                        sync_budget,
                    );
                }

                let mut next_view = (*self.committed).clone();
                match next_view.apply_wal(snap, ctx, &relevant) {
                    WalApplyOutcome::NeedsRebuild => {
                        return self.dispatch_rebuild(
                            snap,
                            snap_lsn,
                            ctx,
                            demand,
                            pool,
                            sync_budget,
                        );
                    }
                    WalApplyOutcome::Applied => {
                        self.commit_view(snap_lsn, ctx.clone(), next_view);
                        return self.run_materialize_on_committed(
                            snap,
                            snap_lsn,
                            ctx,
                            demand,
                            pool,
                            sync_budget,
                        );
                    }
                }
            }
        }
    }

    fn commit_view(&mut self, lsn: Lsn, ctx: V::Context, view: V) {
        self.applied_lsn = lsn;
        self.ctx = ctx;
        self.committed = Arc::new(view);
        self.dirty_needs_compute = false;
    }

    fn dispatch_rebuild(
        &mut self,
        snap: &V::Snapshot,
        snap_lsn: Lsn,
        ctx: &V::Context,
        demand: &V::Demand,
        pool: &MvComputePool,
        sync_budget: Duration,
    ) -> SyncStatus {
        let token = self.mint_cancel_token(true);
        let snap_owned = snap.clone();
        let ctx_owned = ctx.clone();
        let demand_owned = demand.clone();

        // 零预算（纯同步模式）直接在当前线程执行，避免跨线程唤醒税。
        if sync_budget.is_zero() {
            let outcome = match V::rebuild(&snap_owned, &ctx_owned, pool, &token) {
                Err(Cancelled) => MvStep::Cancelled,
                Ok(mut view) => match view.materialize(&snap_owned, &ctx_owned, &demand_owned, pool, &token) {
                    MvStep::Ready(()) => MvStep::Ready(view),
                    MvStep::Cancelled => MvStep::Cancelled,
                    MvStep::NeedHostEffect(req) => MvStep::NeedHostEffect(req),
                },
            };
            return self.apply_sync_outcome(snap_lsn, ctx_owned, outcome);
        }

        // 在专用 Rayon 池中后台重建 + 填实，并按 `sync_budget` 试等；完成后唤醒绑定的 `WakeNotifier`。
        let bg_pool = pool.clone();
        let job = pool.spawn_job_notifying(self.wake.clone(), move || {
            let outcome = match V::rebuild(&snap_owned, &ctx_owned, &bg_pool, &token) {
                Err(Cancelled) => MvStep::Cancelled,
                Ok(mut view) => {
                    match view.materialize(&snap_owned, &ctx_owned, &demand_owned, &bg_pool, &token) {
                        MvStep::Ready(()) => MvStep::Ready(view),
                        MvStep::Cancelled => MvStep::Cancelled,
                        MvStep::NeedHostEffect(req) => MvStep::NeedHostEffect(req),
                    }
                }
            };
            ComputedView {
                target_lsn: snap_lsn,
                ctx: ctx_owned,
                outcome,
            }
        });
        let budgeted = match job.wait_timeout(sync_budget) {
            Ok(v) => BudgetedJob::Ready(v),
            Err(pending) => BudgetedJob::Pending(pending),
        };

        match budgeted {
            BudgetedJob::Ready(computed) => {
                self.apply_sync_outcome(computed.target_lsn, computed.ctx, computed.outcome)
            }
            BudgetedJob::Pending(pending) => {
                self.in_flight = Some(pending);
                self.dirty_needs_compute = true;
                SyncStatus::ComputingInBackground
            }
        }
    }

    fn run_materialize_on_committed(
        &mut self,
        snap: &V::Snapshot,
        snap_lsn: Lsn,
        ctx: &V::Context,
        demand: &V::Demand,
        pool: &MvComputePool,
        sync_budget: Duration,
    ) -> SyncStatus {
        if !sync_budget.is_zero() && self.committed.should_materialize_async(demand) {
            let token = self.mint_cancel_token(true);
            let mut next_view = (*self.committed).clone();
            let snap_owned = snap.clone();
            let ctx_owned = ctx.clone();
            let demand_owned = demand.clone();
            let bg_pool = pool.clone();
            let job = pool.spawn_job_notifying(self.wake.clone(), move || {
                let outcome = match next_view.materialize(
                    &snap_owned,
                    &ctx_owned,
                    &demand_owned,
                    &bg_pool,
                    &token,
                ) {
                    MvStep::Ready(()) => MvStep::Ready(next_view),
                    MvStep::Cancelled => MvStep::Cancelled,
                    MvStep::NeedHostEffect(req) => MvStep::NeedHostEffect(req),
                };
                ComputedView {
                    target_lsn: snap_lsn,
                    ctx: ctx_owned,
                    outcome,
                }
            });
            let budgeted = match job.wait_timeout(sync_budget) {
                Ok(v) => BudgetedJob::Ready(v),
                Err(pending) => BudgetedJob::Pending(pending),
            };
            return match budgeted {
                BudgetedJob::Ready(computed) => {
                    self.apply_sync_outcome(computed.target_lsn, computed.ctx, computed.outcome)
                }
                BudgetedJob::Pending(pending) => {
                    self.in_flight = Some(pending);
                    self.dirty_needs_compute = true;
                    SyncStatus::ComputingInBackground
                }
            };
        }

        let token = self.mint_cancel_token(false);
        let mut next_view = (*self.committed).clone();
        match next_view.materialize(snap, ctx, demand, pool, &token) {
            MvStep::Ready(()) => {
                self.commit_view(snap_lsn, ctx.clone(), next_view);
                SyncStatus::UpToDate
            }
            MvStep::Cancelled => {
                self.dirty_needs_compute = true;
                SyncStatus::ComputingInBackground
            }
            MvStep::NeedHostEffect(req) => SyncStatus::NeedHostEffect(req),
        }
    }

    fn apply_sync_outcome(
        &mut self,
        target_lsn: Lsn,
        ctx: V::Context,
        outcome: MvStep<V>,
    ) -> SyncStatus {
        match outcome {
            MvStep::Ready(view) => {
                self.commit_view(target_lsn, ctx, view);
                SyncStatus::UpToDate
            }
            MvStep::Cancelled => {
                self.dirty_needs_compute = true;
                SyncStatus::ComputingInBackground
            }
            MvStep::NeedHostEffect(req) => {
                self.dirty_needs_compute = true;
                SyncStatus::NeedHostEffect(req)
            }
        }
    }
}

fn filter_entries(entries: &[WalEntry], interest: WalInterest) -> SmallVec<[WalEntry; 8]> {
    let mut out = SmallVec::new();
    for &entry in entries {
        if entry.change.interest().intersects(interest) {
            out.push(entry);
        }
    }
    out
}

/// 便捷判断单条 WAL 是否与指定域相交（供自定义 MV 复用）。
#[inline]
pub const fn change_matches_interest(change: &BufferChange, interest: WalInterest) -> bool {
    change.interest().intersects(interest)
}

// ---------------------------------------------------------------------------
// 第 2 层：泛型 SumTree 视图适配器 `TreeBlockModel` -> `SumTreeView<M>`
// ---------------------------------------------------------------------------

/// 基于 `SumTree<M::Leaf>` 的同构块级物化视图声明式契约。
///
/// `BodyView`、`SearchBloomView`、`RegexMatchView`、`SyntaxDfaView` 只需实现此 trait
/// 定义“如何标脏”和“单块如何纯函数计算”，即可经由 [`SumTreeView<M>`] 自动获得：
/// - 持久化 `SumTree` 增量 `splice_index_patches`（`ABCD -> AFBCDE` 子树零拷贝直通）；
/// - `LAZY_VIRTUALIZED == true` 时 $O(1)$ 折回单个占位叶的懒虚拟化（50 万行秒开）；
/// - `PAR_THRESHOLD_BLOCKS` 自动切换专用 Rayon [`MvComputePool`] 多核并行爆算 + `WorkerScratch` 无锁复写 + [`CancelToken`] 早退。
pub trait TreeBlockModel: Clone + Send + Sync + 'static {
    type Snapshot: Clone + Send + Sync + 'static;
    type Context: Clone + PartialEq + Send + Sync + 'static;
    type Leaf: TreeItem + Send + Sync + 'static;
    type ByteDim: Dimension<<Self::Leaf as TreeItem>::Summary>;
    /// 供 Rayon worker 在 `map_init` 中复用的无锁线程局部暂存。
    type WorkerScratch: Default;

    const INTEREST: WalInterest;
    /// 触发 `SumTreeView::apply_wal` 整树 `NeedsRebuild` 的 `VarsChanged` 变量域掩码（默认全部）。
    /// 对已在 `Context` 中按值直接对比的变量，模型可从该掩码中排除以避免重复同值 `setq-local` 误重置。
    const VARS_REBUILD_MASK: DisplayVarMask = DisplayVarMask::ALL;
    const PRIORITY: ComputePriority = ComputePriority::Background;
    /// 脏块数达到该阈值时自动在 Rayon `MvComputePool` 上并行计算，低于则主线程直算省去唤醒税。
    const PAR_THRESHOLD_BLOCKS: usize = 8;
    /// 虚拟化壳开关：`true` 表示推倒/标脏时折回 `Unmeasured`/`Unscanned` 仅按 `Demand` 填实；
    /// `false` 表示全量索引（如 `SearchBloomView`），推倒时直接按块 Rayon 并行建满。
    const LAZY_VIRTUALIZED: bool = true;
    /// 全量重建或长脏段切分时的默认逻辑块大小（字节）。
    const CHUNK_BYTES: usize = 4096;

    /// 从快照读取总逻辑字节长度。
    fn snapshot_byte_len(snap: &Self::Snapshot) -> usize;

    /// 将 `usize` 字节偏移包装为寻址维度 `ByteDim`。
    fn byte_dim(bytes: usize) -> Self::ByteDim;

    /// 从幺半群摘要中 O(1) 提取累计字节偏移（覆写后 `seek` 可完全跳过前缀线性求和）。
    #[inline]
    fn summary_bytes(_summary: &<Self::Leaf as TreeItem>::Summary) -> Option<usize> {
        None
    }

    /// 提取单个叶子覆盖的字节长度。
    fn leaf_byte_len(leaf: &Self::Leaf) -> usize;

    /// 判断叶子当前是否处于未填实/标脏占位态（`Unmeasured` / `Unscanned`）。
    fn is_dirty_leaf(leaf: &Self::Leaf) -> bool;

    /// 块级语义等价判据（用于 Rope-Spine `merge_chunk` 块级 Early Cutoff）：
    /// 返回 `true` 时保留旧块 `Arc`（原 `block_id` 不变）并回报 `changed = false`。
    #[inline]
    fn leaf_semantically_eq(_old: &Self::Leaf, _new: &Self::Leaf) -> bool {
        false
    }

    /// 外层 `plan_focus` 的 $O(\log N)$ 前置宿主副作用秒检（例如 `BodyView` 检查 `all_fontified` 幺半群）；
    /// 返回 `Some(req)` 时无需启动后台线程直接上浮 `NeedHostEffect`。
    #[inline]
    fn precheck_host_effect(
        _snap: &Self::Snapshot,
        _ctx: &Self::Context,
        _range: EmacsByteRange,
    ) -> Option<HostEffectReq> {
        None
    }

    /// 构造覆盖 `buf_bytes` 字节的 $O(1)$ 占位叶（`Unmeasured` / `Unscanned`）。
    fn dirty_placeholder(
        buf_bytes: usize,
        snap: &Self::Snapshot,
        ctx: &Self::Context,
    ) -> Self::Leaf;

    /// 按语义边界扩展脏字节区间（例如扩至整行或跨行正则安全窗）。
    fn expand_dirty_range(
        range: EmacsByteRange,
        snap: &Self::Snapshot,
        ctx: &Self::Context,
    ) -> EmacsByteRange {
        let _ = (snap, ctx);
        range
    }

    /// 将切块终点 `target_end` 对齐到模型安全边界（如换行符、UTF-8 字符与折叠区间边界），
    /// 返回值必须满足 `start < aligned <= limit`。默认按 `target_end.min(limit)` 切分。
    #[inline]
    fn align_chunk_end(
        _snap: &Self::Snapshot,
        _ctx: &Self::Context,
        _start: usize,
        target_end: usize,
        limit: usize,
    ) -> usize {
        target_end.min(limit)
    }

    /// 借用当前工作线程的持久化暂存（默认按次新建；具体模型可覆写为 `thread_local!` 跨块跨帧零锁复用）。
    #[inline]
    fn with_worker_scratch<R>(f: impl FnOnce(&mut Self::WorkerScratch) -> R) -> R {
        let mut scratch = Self::WorkerScratch::default();
        f(&mut scratch)
    }

    /// 判断带有 `window_only` 限定的 Overlay WAL 事件是否作用于当前上下文所属窗口。
    #[inline]
    fn accepts_overlay_window(_ctx: &Self::Context, _window_only: Option<u64>) -> bool {
        true
    }

    /// 评估上下文从 `old_ctx` 变为 `new_ctx` 对已有已测块的影响范围。
    ///
    /// 默认按 `old_ctx == new_ctx` 返回 `Unchanged` 或 `FullReset`；具备视口局部资产
    /// （如 `BodyBlockModel` 的 `WindowRenderAssets`）的模型可覆写此钩子，结合当拍 `wal_entries`
    /// 返回精准的 `LocalDirty { dirty_ranges }`，避免滚屏、局部 Overlay 或绝对行号移动触发整树重排。
    #[inline]
    fn classify_context_change(
        old_ctx: &Self::Context,
        new_ctx: &Self::Context,
        _new_snap: &Self::Snapshot,
        _wal_entries: &[WalEntry],
    ) -> ContextChange {
        if old_ctx == new_ctx {
            ContextChange::Unchanged
        } else {
            ContextChange::FullReset
        }
    }

    /// 纯函数：计算连续字节区间 `range`，产出 1..N 个填实叶子（天然可进 Rayon 多核并跑）。
    fn compute_chunk(
        snap: &Self::Snapshot,
        ctx: &Self::Context,
        range: EmacsByteRange,
        scratch: &mut Self::WorkerScratch,
    ) -> MvStep<SmallVec<[Self::Leaf; 4]>>;
}

/// 针对 `SumTreeView<M>` 的按需填实目标范围。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeDemand {
    /// 仅填实指定字节窗口（如视口 + DisplayPort 余量，或搜索当前方向窗）。
    ByteRange(EmacsByteRange),
    /// 填实整棵树所有未算占位块。
    Full,
}

/// 任意 [`TreeBlockModel`] 的通用持久化 `SumTree` 物化视图封装（自动实现 [`MaterializedView`]）。
#[derive(Clone, Debug)]
pub struct SumTreeView<M: TreeBlockModel> {
    pub tree: SumTree<M::Leaf>,
    _marker: std::marker::PhantomData<M>,
}

impl<M: TreeBlockModel> Default for SumTreeView<M> {
    fn default() -> Self {
        Self {
            tree: SumTree::new(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<M: TreeBlockModel> SumTreeView<M> {
    pub fn empty() -> Self {
        Self::default()
    }

    /// 返回当前持久化树覆盖的总字节长度（`summary_bytes` 已覆写时 $O(1)$ 直读）。
    #[inline]
    pub fn total_bytes(&self) -> usize {
        if let Some(bytes) = M::summary_bytes(&self.tree.summary()) {
            bytes
        } else {
            self.tree.iter().map(M::leaf_byte_len).sum()
        }
    }

    /// 按字节偏移 $O(\log N)$ 定位覆盖 `byte_off` 的叶子序号与该叶起始字节偏移。
    #[inline]
    pub fn seek_byte_offset(&self, byte_off: usize) -> Option<(usize, usize)> {
        let (idx, prefix, _) = self.tree.seek(M::byte_dim(byte_off), Bias::Right)?;
        let covered_start = if let Some(bytes) = M::summary_bytes(&prefix) {
            bytes
        } else {
            let mut acc = 0usize;
            for i in 0..idx {
                if let Some(l) = self.tree.get(i) {
                    acc += M::leaf_byte_len(l);
                }
            }
            acc
        };
        Some((idx, covered_start))
    }

    /// O(1) 构造全量单占位叶虚拟化视图。
    pub fn unmeasured_full(snap: &M::Snapshot, ctx: &M::Context) -> Self {
        let len = M::snapshot_byte_len(snap);
        let tree = if len == 0 {
            SumTree::new()
        } else {
            SumTree::from_vec_bulk(vec![M::dirty_placeholder(len, snap, ctx)])
        };
        Self {
            tree,
            _marker: std::marker::PhantomData,
        }
    }

    /// 将单个编辑范围映射到树上并用 `dirty_placeholder` 替换（未相交子树零拷贝保留）。
    fn apply_single_edit(
        &mut self,
        snap: &M::Snapshot,
        ctx: &M::Context,
        old_start: usize,
        old_end: usize,
        new_len: usize,
    ) {
        let total_old = self.total_bytes();
        if total_old == 0 {
            if new_len > 0 {
                self.tree = SumTree::from_vec_bulk(vec![M::dirty_placeholder(new_len, snap, ctx)]);
            }
            return;
        }
        let lo = old_start.min(total_old);
        let hi = old_end.min(total_old);

        // 定位与 `[lo, hi]` 相交的最小叶子索引区间 `[start_idx..end_idx)`（O(log N) seek）。
        let (start_idx, covered_start) = match self.seek_byte_offset(lo) {
            Some(found) => found,
            None => {
                // 在最末尾追加：若树非空，必须将旧末叶一并标脏并合并（避免残存旧末叶里的
                // EOB 零宽 overlay/affix 幽灵行或把无尾换行的末行拦腰劈裂，也防流式追加碎叶化）。
                if new_len > 0 {
                    if let Some(last_idx) = self.tree.len().checked_sub(1) {
                        let last_len = M::leaf_byte_len(self.tree.get(last_idx).unwrap());
                        let merged = M::dirty_placeholder(last_len + new_len, snap, ctx);
                        self.tree = self
                            .tree
                            .splice_index_range(last_idx, self.tree.len(), vec![merged]);
                    } else {
                        let tail = M::dirty_placeholder(new_len, snap, ctx);
                        self.tree.push(tail);
                    }
                }
                return;
            }
        };

        let mut end_idx = start_idx;
        let mut covered_end = covered_start;
        while end_idx < self.tree.len() {
            let l = self.tree.get(end_idx).unwrap();
            let lb = M::leaf_byte_len(l);
            covered_end += lb;
            end_idx += 1;
            // 若删除区恰好贴着当前叶尾（可能删掉了叶尾 `\n` 使下一叶与本行拼接），
            // 多并入相邻后继叶以确保拼接行不会分裂在两个块之间。
            let deleted_touches_leaf_end = hi > lo && new_len < (hi - lo) && covered_end == hi;
            if covered_end >= hi && (lo < hi || covered_end > lo) && !deleted_touches_leaf_end {
                break;
            }
        }

        let replaced_span_old = covered_end - covered_start;
        let new_span_bytes = replaced_span_old - (hi - lo) + new_len;
        let repl = if new_span_bytes == 0 {
            Vec::new()
        } else {
            vec![M::dirty_placeholder(new_span_bytes, snap, ctx)]
        };
        self.tree = self.tree.splice_index_range(start_idx, end_idx, repl);
    }

    /// 将一批 WAL 条目应用到持久化树，返回 `(outcome, mutated_any_leaf)`。
    fn apply_wal_tracking(
        &mut self,
        snap: &M::Snapshot,
        ctx: &M::Context,
        changes: &[WalEntry],
    ) -> (WalApplyOutcome, bool) {
        let mut mutated = false;
        for entry in changes {
            match entry.change {
                BufferChange::Reset => {
                    return (WalApplyOutcome::NeedsRebuild, true);
                }
                BufferChange::VarsChanged { mask } => {
                    if mask.intersects(M::VARS_REBUILD_MASK) {
                        return (WalApplyOutcome::NeedsRebuild, true);
                    }
                }
                BufferChange::TextEdit {
                    old_bytes,
                    new_byte_len,
                    ..
                } => {
                    self.apply_single_edit(
                        snap,
                        ctx,
                        old_bytes.start().get(),
                        old_bytes.end().get(),
                        new_byte_len,
                    );
                    mutated = true;
                }
                BufferChange::PropChange { range, .. } => {
                    let expanded = M::expand_dirty_range(range, snap, ctx);
                    let len = expanded.end().get().saturating_sub(expanded.start().get());
                    if len > 0 {
                        self.apply_single_edit(
                            snap,
                            ctx,
                            expanded.start().get(),
                            expanded.end().get(),
                            len,
                        );
                        mutated = true;
                    }
                }
                BufferChange::OverlayChange {
                    range, window_only, ..
                } => {
                    if !M::accepts_overlay_window(ctx, window_only) {
                        continue;
                    }
                    let expanded = M::expand_dirty_range(range, snap, ctx);
                    let len = expanded.end().get().saturating_sub(expanded.start().get());
                    if len > 0 {
                        self.apply_single_edit(
                            snap,
                            ctx,
                            expanded.start().get(),
                            expanded.end().get(),
                            len,
                        );
                        mutated = true;
                    }
                }
                BufferChange::RestrictionChanged { .. } => {}
            }
        }
        (WalApplyOutcome::Applied, mutated)
    }

    /// 计算一批连续脏字节区间（超过 `PAR_THRESHOLD_BLOCKS` 自动启用 Rayon `MvComputePool` 并行爆算）。
    fn compute_ranges(
        snap: &M::Snapshot,
        ctx: &M::Context,
        ranges: &[EmacsByteRange],
        pool: &MvComputePool,
        cancel: &CancelToken,
    ) -> MvStep<Vec<SmallVec<[M::Leaf; 4]>>> {
        if ranges.is_empty() {
            return MvStep::Ready(Vec::new());
        }
        if ranges.len() < M::PAR_THRESHOLD_BLOCKS {
            let mut scratch = M::WorkerScratch::default();
            let mut results = Vec::with_capacity(ranges.len());
            for &r in ranges {
                if cancel.is_cancelled() {
                    return MvStep::Cancelled;
                }
                match M::compute_chunk(snap, ctx, r, &mut scratch) {
                    MvStep::Ready(leaves) => results.push(leaves),
                    MvStep::Cancelled => return MvStep::Cancelled,
                    MvStep::NeedHostEffect(req) => return MvStep::NeedHostEffect(req),
                }
            }
            return MvStep::Ready(results);
        }

        // 多核火力全开：在专用 Rayon `MvComputePool` 内按块并行计算，每 worker 复用本地无锁 `WorkerScratch`
        let per_chunk: Vec<MvStep<SmallVec<[M::Leaf; 4]>>> = pool.install(|| {
            ranges
                .par_iter()
                .map_init(M::WorkerScratch::default, |scratch, &r| {
                    if cancel.is_cancelled() {
                        return MvStep::Cancelled;
                    }
                    M::compute_chunk(snap, ctx, r, scratch)
                })
                .collect()
        });

        let mut results = Vec::with_capacity(per_chunk.len());
        for step in per_chunk {
            match step {
                MvStep::Ready(leaves) => results.push(leaves),
                MvStep::Cancelled => return MvStep::Cancelled,
                MvStep::NeedHostEffect(req) => return MvStep::NeedHostEffect(req),
            }
        }
        MvStep::Ready(results)
    }
}

impl<M: TreeBlockModel> MaterializedView for SumTreeView<M>
where
    <M::Leaf as TreeItem>::Summary: Send + Sync,
    <<M::Leaf as TreeItem>::Summary as SoaSummary<16>>::Array: Send + Sync,
{
    type Snapshot = M::Snapshot;
    type Context = M::Context;
    type Demand = TreeDemand;

    fn interest(&self) -> WalInterest {
        M::INTEREST
    }

    fn priority(&self) -> ComputePriority {
        M::PRIORITY
    }

    fn apply_wal(
        &mut self,
        snap: &Self::Snapshot,
        ctx: &Self::Context,
        changes: &[WalEntry],
    ) -> WalApplyOutcome {
        self.apply_wal_tracking(snap, ctx, changes).0
    }

    fn rebuild(
        snap: &Self::Snapshot,
        ctx: &Self::Context,
        pool: &MvComputePool,
        cancel: &CancelToken,
    ) -> Result<Self, Cancelled> {
        let total = M::snapshot_byte_len(snap);
        if total == 0 {
            return Ok(Self::empty());
        }
        if M::LAZY_VIRTUALIZED {
            // 虚拟化壳型 MV：O(1) 折叠回 1 个占位叶，绝不提前全量重算 50 万行！
            return Ok(Self::unmeasured_full(snap, ctx));
        }

        // 全量聚合型 MV（如 SearchBloomView）：切块直接丢给 Rayon 并行冷建！
        let chunk = M::CHUNK_BYTES.max(1);
        let mut ranges = Vec::with_capacity(total.div_ceil(chunk));
        let mut pos = 0usize;
        while pos < total {
            let end = M::align_chunk_end(snap, ctx, pos, pos.saturating_add(chunk), total)
                .clamp(pos + 1, total);
            ranges.push(EmacsByteRange::new(
                EmacsBytePos::new(pos),
                EmacsBytePos::new(end),
            ));
            pos = end;
        }
        match Self::compute_ranges(snap, ctx, &ranges, pool, cancel) {
            MvStep::Ready(chunks) => {
                let mut all_leaves = Vec::with_capacity(chunks.len());
                for c in chunks {
                    all_leaves.extend(c);
                }
                Ok(Self {
                    tree: SumTree::from_vec_bulk(all_leaves),
                    _marker: std::marker::PhantomData,
                })
            }
            MvStep::Cancelled | MvStep::NeedHostEffect(_) => Err(Cancelled),
        }
    }

    fn materialize(
        &mut self,
        snap: &Self::Snapshot,
        ctx: &Self::Context,
        demand: &Self::Demand,
        pool: &MvComputePool,
        cancel: &CancelToken,
    ) -> MvStep<()> {
        let total = M::snapshot_byte_len(snap);
        if total == 0 {
            return MvStep::Ready(());
        }
        let (want_lo, want_hi) = match *demand {
            TreeDemand::Full => (0usize, total),
            TreeDemand::ByteRange(r) => (r.start().get().min(total), r.end().get().min(total)),
        };
        if want_lo >= want_hi {
            return MvStep::Ready(());
        }

        // 收集与 `[want_lo, want_hi)` 相交的所有脏占位叶，把超长占位叶按需拆出视口段（保留前后未测冷段！）
        struct PendingPatch {
            leaf_idx: usize,
            prefix_cold_bytes: usize,
            suffix_cold_bytes: usize,
            sub_ranges: SmallVec<[EmacsByteRange; 4]>,
        }

        let mut patches: Vec<PendingPatch> = Vec::new();
        let mut flat_ranges: Vec<EmacsByteRange> = Vec::new();
        let mut pos = 0usize;
        for (idx, leaf) in self.tree.iter().enumerate() {
            let len = M::leaf_byte_len(leaf);
            let leaf_end = pos + len;
            if leaf_end > want_lo && pos < want_hi && M::is_dirty_leaf(leaf) {
                let active_lo = pos.max(want_lo);
                let active_hi = leaf_end.min(want_hi);
                let prefix_cold_bytes = active_lo - pos;
                let suffix_cold_bytes = leaf_end - active_hi;
                let chunk = M::CHUNK_BYTES.max(1);
                let mut sub_ranges = SmallVec::new();
                let mut cur = active_lo;
                while cur < active_hi {
                    let end = M::align_chunk_end(snap, ctx, cur, cur.saturating_add(chunk), active_hi)
                        .clamp(cur + 1, active_hi);
                    let r = EmacsByteRange::new(EmacsBytePos::new(cur), EmacsBytePos::new(end));
                    sub_ranges.push(r);
                    flat_ranges.push(r);
                    cur = end;
                }
                patches.push(PendingPatch {
                    leaf_idx: idx,
                    prefix_cold_bytes,
                    suffix_cold_bytes,
                    sub_ranges,
                });
            }
            pos = leaf_end;
            if pos >= want_hi {
                break;
            }
        }

        if patches.is_empty() {
            return MvStep::Ready(());
        }

        let computed = match Self::compute_ranges(snap, ctx, &flat_ranges, pool, cancel) {
            MvStep::Ready(res) => res,
            MvStep::Cancelled => return MvStep::Cancelled,
            MvStep::NeedHostEffect(req) => return MvStep::NeedHostEffect(req),
        };

        let mut cursor = 0usize;
        let mut tree_patches: Vec<(usize, usize, Vec<M::Leaf>)> = Vec::with_capacity(patches.len());
        for p in patches {
            let mut repl = Vec::new();
            if p.prefix_cold_bytes > 0 {
                repl.push(M::dirty_placeholder(p.prefix_cold_bytes, snap, ctx));
            }
            for _ in 0..p.sub_ranges.len() {
                repl.extend(computed[cursor].iter().cloned());
                cursor += 1;
            }
            if p.suffix_cold_bytes > 0 {
                repl.push(M::dirty_placeholder(p.suffix_cold_bytes, snap, ctx));
            }
            tree_patches.push((p.leaf_idx, p.leaf_idx + 1, repl));
        }

        self.tree = self.tree.splice_index_patches(&tree_patches);
        MvStep::Ready(())
    }
}

// ---------------------------------------------------------------------------
// 第 3 层：Rope-Spine 不可变聚焦视图（`TreeFocusView<M>`）× `WorkUnit` 块物化作业
// ---------------------------------------------------------------------------

/// 后台 worker 产出的单块物化结果（实现 `Clone` 以供 `FlightScope` 同 `rev` 短缓存零重算复用）。
pub struct TreeChunkOutput<M: TreeBlockModel> {
    pub lsn: Lsn,
    pub range: EmacsByteRange,
    pub leaves: SmallVec<[M::Leaf; 4]>,
}

impl<M: TreeBlockModel> Clone for TreeChunkOutput<M> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            lsn: self.lsn,
            range: self.range,
            leaves: self.leaves.clone(),
        }
    }
}

impl<M: TreeBlockModel> fmt::Debug for TreeChunkOutput<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TreeChunkOutput")
            .field("lsn", &self.lsn)
            .field("range", &self.range)
            .field("leaves_len", &self.leaves.len())
            .finish()
    }
}

/// 面向 [`neomacs_inc::WorkUnit`] 的单块物化纯值作业（零 GC 句柄，跨线程 `Send + 'static`）。
///
/// 通过 [`WorkUnit::work_key`] 绑定 `(tag, rev, lo, hi)`，由并发解释器私有 `FlightScope`
/// 自动实现跨帧/跨解释器在途去重、0 双发接管、同 `rev` 完成缓存复用及离屏 Mark-and-Sweep 取消。
pub struct TreeChunkWork<M: TreeBlockModel> {
    pub tag: u32,
    pub rev: u64,
    pub lsn: Lsn,
    pub snap: M::Snapshot,
    pub ctx: M::Context,
    pub range: EmacsByteRange,
}

impl<M: TreeBlockModel> Clone for TreeChunkWork<M> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            tag: self.tag,
            rev: self.rev,
            lsn: self.lsn,
            snap: self.snap.clone(),
            ctx: self.ctx.clone(),
            range: self.range,
        }
    }
}

impl<M: TreeBlockModel + 'static> WorkUnit for TreeChunkWork<M>
where
    <M::Leaf as TreeItem>::Summary: Send + Sync,
    <<M::Leaf as TreeItem>::Summary as SoaSummary<16>>::Array: Send + Sync,
{
    type Output = TreeChunkOutput<M>;
    type Effect = HostEffectReq;
    type Error = IncError<()>;

    #[inline]
    fn work_key(&self) -> Option<WorkKey> {
        Some(WorkKey::new(
            self.tag,
            self.rev,
            self.range.start().get() as u64,
            self.range.end().get() as u64,
        ))
    }

    fn run(
        self,
        cancel: &dyn CancelCheck,
    ) -> Result<Self::Output, IncAbort<Self::Effect, Self::Error>> {
        if cancel.is_cancelled() {
            return Err(IncAbort::Preempted(NackReason::Cancelled));
        }
        let step = M::with_worker_scratch(|scratch| {
            M::compute_chunk(&self.snap, &self.ctx, self.range, scratch)
        });
        match step {
            MvStep::Ready(leaves) => {
                if cancel.is_cancelled() {
                    return Err(IncAbort::Preempted(NackReason::Cancelled));
                }
                Ok(TreeChunkOutput {
                    lsn: self.lsn,
                    range: self.range,
                    leaves,
                })
            }
            MvStep::Cancelled => Err(IncAbort::Preempted(NackReason::Cancelled)),
            MvStep::NeedHostEffect(req) => Err(IncAbort::Effect(req)),
        }
    }
}

/// 扫描 [`TreeFocusView<M>`] 需求区间后的静态脏块切分计划。
pub enum TreeDirtyPlan<M: TreeBlockModel> {
    /// 目标需求区间已完全测完（0 后台派发）。
    Ready,
    /// O(log N) 外层预检命中需要主线程介入的宿主副作用（如未 fontify）。
    NeedEffect(HostEffectReq),
    /// 待物化的脏块作业列表（每一项实现 [`WorkUnit`]，可直接喂给 `reify` + `speculate`）。
    Chunks(Vec<TreeChunkWork<M>>),
}

/// 向 `TreeFocusView` 应用 WAL 切片后的结构化分类结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalSyncOutcome {
    /// 快照 LSN 与上下文均无变化。
    Unchanged,
    /// 全部 WAL 变更均不在本视图 `M::INTEREST` 订阅域内（0 计算快进 LSN，保留全部已测块）。
    FastForwarded,
    /// 已通过增量 `splice` 局部标脏受影响区间，未触碰子树 100% 沿用原 `Arc` 与 `block_id`。
    IncrementalSpliced,
    /// 上下文变化或 WAL 发生 `Reset` / 溢出，已 $O(1)$ 折叠回单占位叶虚拟化态。
    ResetVirtualized,
}

/// 纯不可变 Rope-Spine 持久化聚焦视图包装：
/// 内部仅持不可变持久化 `SumTreeView<M>` 与只读快照/上下文，绝不混入任何可变调度或锁状态。
/// 后台在途态、去重与取消完全交由并发解释器私有 `FlightScope` 管理。
pub struct TreeFocusView<M: TreeBlockModel> {
    pub view: SumTreeView<M>,
    pub snap: M::Snapshot,
    pub ctx: M::Context,
    pub lsn: Lsn,
    /// 上下文/重建代际号：仅在 `ctx` 变化或虚拟化重置时递增；`merge_chunk` 绝不改变之，
    /// 保证同快照跨帧半物化视图产出一致的 `work_rev()` 以支持 `FlightScope` 0 双发接管。
    ctx_gen: u64,
    version: u64,
}

impl<M: TreeBlockModel> Clone for TreeFocusView<M> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            view: self.view.clone(),
            snap: self.snap.clone(),
            ctx: self.ctx.clone(),
            lsn: self.lsn,
            ctx_gen: self.ctx_gen,
            version: self.version,
        }
    }
}

impl<M: TreeBlockModel> fmt::Debug for TreeFocusView<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TreeFocusView")
            .field("lsn", &self.lsn)
            .field("ctx_gen", &self.ctx_gen)
            .field("version", &self.version)
            .field("leaves", &self.view.tree.len())
            .finish()
    }
}

impl<M: TreeBlockModel> PartialEq for TreeFocusView<M> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.lsn == other.lsn
            && self.ctx_gen == other.ctx_gen
            && self.version == other.version
            && self.ctx == other.ctx
            && self.view.tree.len() == other.view.tree.len()
    }
}

impl<M: TreeBlockModel> Eq for TreeFocusView<M> {}

impl<M: TreeBlockModel> TreeFocusView<M>
where
    <M::Leaf as TreeItem>::Summary: Send + Sync,
    <<M::Leaf as TreeItem>::Summary as SoaSummary<16>>::Array: Send + Sync,
{
    /// 以 $O(1)$ 懒虚拟化单占位叶构造初始聚焦视图（50 万行大文件秒开）。
    pub fn unmeasured_full(snap: M::Snapshot, lsn: Lsn, ctx: M::Context) -> Self {
        let view = SumTreeView::<M>::unmeasured_full(&snap, &ctx);
        Self {
            view,
            snap,
            ctx,
            lsn,
            ctx_gen: 1,
            version: 1,
        }
    }

    /// 由已有持久化 [`SumTreeView<M>`] 包装构造聚焦视图。
    pub fn from_view(view: SumTreeView<M>, snap: M::Snapshot, lsn: Lsn, ctx: M::Context) -> Self {
        Self {
            view,
            snap,
            ctx,
            lsn,
            ctx_gen: 1,
            version: 1,
        }
    }

    /// 当前单调语义版本号（命中块级 Early Cutoff 时保持不变）。
    #[inline]
    pub const fn version(&self) -> u64 {
        self.version
    }

    /// 用于 [`WorkKey::rev`] 的快照+上下文稳定指纹：
    /// - 同一快照经多次 `merge_chunk` 局部收敛期间保持恒定（保证跨帧 `FlightScope` 0 双发接管）；
    /// - 任意 Buffer 编辑（`lsn` 推进）或上下文变更/虚拟化重置（`ctx_gen` 推进）均改变指纹。
    #[inline]
    pub const fn work_rev(&self) -> u64 {
        ((self.ctx_gen & 0xFFFF) << 48) | (self.lsn.0 & 0xFFFF_FFFF_FFFF)
    }

    /// 消费 WAL 并产出推进到 `(new_snap, new_lsn, new_ctx)` 的新不可变聚焦视图：
    /// - 无关域 0 计算快进 LSN；
    /// - 增量编辑局部 splice 标脏受影响块，未触碰块 100% 沿用原 `Arc`；
    /// - 全局重置或上下文变更 $O(1)$ 折叠为单占位叶。
    pub fn apply_wal_update(
        &self,
        new_snap: M::Snapshot,
        new_lsn: Lsn,
        wal: &RingWal,
        new_ctx: M::Context,
    ) -> (Self, WalSyncOutcome) {
        if self.lsn == new_lsn && self.ctx == new_ctx {
            return (self.clone(), WalSyncOutcome::Unchanged);
        }
        let slice = wal.slice_since(self.lsn).into_owned();
        self.apply_wal_slice(new_snap, new_lsn, slice, new_ctx)
    }

    /// 消费已脱离 `Buffer` 借用的 [`OwnedWalSlice`] 推进不可变聚焦视图。
    pub fn apply_wal_slice(
        &self,
        new_snap: M::Snapshot,
        new_lsn: Lsn,
        wal_slice: OwnedWalSlice,
        new_ctx: M::Context,
    ) -> (Self, WalSyncOutcome) {
        if self.lsn == new_lsn && self.ctx == new_ctx {
            return (self.clone(), WalSyncOutcome::Unchanged);
        }

        if matches!(wal_slice, OwnedWalSlice::ResetRequired) {
            let mut next = Self::unmeasured_full(new_snap, new_lsn, new_ctx);
            next.ctx_gen = self.ctx_gen.wrapping_add(1).max(1);
            next.version = self.version.wrapping_add(1).max(1);
            return (next, WalSyncOutcome::ResetVirtualized);
        }

        let all_entries: &[WalEntry] = match &wal_slice {
            OwnedWalSlice::Incremental(entries) => entries.as_slice(),
            OwnedWalSlice::UpToDate | OwnedWalSlice::ResetRequired => &[],
        };

        let ctx_change = M::classify_context_change(&self.ctx, &new_ctx, &new_snap, all_entries);
        let local_dirty_ranges = match ctx_change {
            ContextChange::FullReset => {
                let mut next = Self::unmeasured_full(new_snap, new_lsn, new_ctx);
                next.ctx_gen = self.ctx_gen.wrapping_add(1).max(1);
                next.version = self.version.wrapping_add(1).max(1);
                return (next, WalSyncOutcome::ResetVirtualized);
            }
            ContextChange::Unchanged => {
                if self.lsn == new_lsn {
                    return (self.clone(), WalSyncOutcome::Unchanged);
                }
                SmallVec::new()
            }
            ContextChange::LocalDirty { dirty_ranges } => dirty_ranges,
        };

        let relevant = if all_entries.is_empty() {
            SmallVec::new()
        } else {
            filter_entries(all_entries, M::INTEREST)
        };

        let mut next_view = self.view.clone();
        let mut wal_mutated = false;
        if !relevant.is_empty() {
            let (outcome, mutated) = next_view.apply_wal_tracking(&new_snap, &new_ctx, &relevant);
            if outcome == WalApplyOutcome::NeedsRebuild {
                let mut next = Self::unmeasured_full(new_snap, new_lsn, new_ctx);
                next.ctx_gen = self.ctx_gen.wrapping_add(1).max(1);
                next.version = self.version.wrapping_add(1).max(1);
                return (next, WalSyncOutcome::ResetVirtualized);
            }
            wal_mutated = mutated;
        }

        let mut ctx_mutated = false;
        for rng in local_dirty_ranges {
            let expanded = M::expand_dirty_range(rng, &new_snap, &new_ctx);
            let len = expanded.end().get().saturating_sub(expanded.start().get());
            if len > 0 {
                next_view.apply_single_edit(
                    &new_snap,
                    &new_ctx,
                    expanded.start().get(),
                    expanded.end().get(),
                    len,
                );
                ctx_mutated = true;
            }
        }

        if wal_mutated || ctx_mutated {
            let next_ctx_gen = if ctx_mutated {
                self.ctx_gen.wrapping_add(1).max(1)
            } else {
                self.ctx_gen
            };
            (
                Self {
                    view: next_view,
                    snap: new_snap,
                    ctx: new_ctx,
                    lsn: new_lsn,
                    ctx_gen: next_ctx_gen,
                    version: self.version.wrapping_add(1).max(1),
                },
                WalSyncOutcome::IncrementalSpliced,
            )
        } else {
            // WAL 无实质脏叶且上下文更新未破坏任何已测块：保留全部已测子树并无缝换入新 `ctx` 与新 `lsn`。
            (
                Self {
                    view: self.view.clone(),
                    snap: new_snap,
                    ctx: new_ctx,
                    lsn: new_lsn,
                    ctx_gen: self.ctx_gen,
                    version: self.version,
                },
                WalSyncOutcome::FastForwarded,
            )
        }
    }

    /// 扫描目标需求区间内的脏叶并切分为 [`TreeChunkWork<M>`] 列表（无任何调度/在途锁查询）。
    pub fn plan_dirty_chunks(&self, work_tag: u32, demand: TreeDemand) -> TreeDirtyPlan<M> {
        let total = M::snapshot_byte_len(&self.snap);
        if total == 0 {
            return TreeDirtyPlan::Ready;
        }
        let (want_lo, want_hi) = match demand {
            TreeDemand::Full => (0usize, total),
            TreeDemand::ByteRange(r) => (r.start().get().min(total), r.end().get().min(total)),
        };
        if want_lo >= want_hi {
            return TreeDirtyPlan::Ready;
        }

        let Some((mut idx, mut pos)) = self.view.seek_byte_offset(want_lo) else {
            return TreeDirtyPlan::Ready;
        };

        let chunk = M::CHUNK_BYTES.max(1);
        let work_rev = self.work_rev();
        let mut chunks = Vec::new();

        while idx < self.view.tree.len() && pos < want_hi {
            let Some(leaf) = self.view.tree.get(idx) else {
                break;
            };
            let len = M::leaf_byte_len(leaf);
            let leaf_end = pos + len;
            if leaf_end > want_lo && M::is_dirty_leaf(leaf) {
                let active_lo = pos.max(want_lo);
                let active_hi = leaf_end.min(want_hi);
                let mut cur = active_lo;
                while cur < active_hi {
                    let end = M::align_chunk_end(
                        &self.snap,
                        &self.ctx,
                        cur,
                        cur.saturating_add(chunk),
                        active_hi,
                    )
                    .clamp(cur + 1, active_hi);
                    let range = EmacsByteRange::new(EmacsBytePos::new(cur), EmacsBytePos::new(end));
                    // O(log N) 外层秒检宿主副作用（如 `all_fontified` 未着色），零后台线程开销。
                    if let Some(req) = M::precheck_host_effect(&self.snap, &self.ctx, range) {
                        return TreeDirtyPlan::NeedEffect(req);
                    }
                    chunks.push(TreeChunkWork {
                        tag: work_tag,
                        rev: work_rev,
                        lsn: self.lsn,
                        snap: self.snap.clone(),
                        ctx: self.ctx.clone(),
                        range,
                    });
                    cur = end;
                }
            }
            pos = leaf_end;
            idx += 1;
        }

        if chunks.is_empty() {
            TreeDirtyPlan::Ready
        } else {
            TreeDirtyPlan::Chunks(chunks)
        }
    }

    /// 乱序合并单个物化块回执至不可变 Rope-Spine，支持块级 Early Cutoff（语义等价时保留旧 `Arc` 与版本号）。
    pub fn merge_chunk(&self, output: TreeChunkOutput<M>) -> (Self, bool) {
        if output.lsn != self.lsn {
            return (self.clone(), false);
        }
        let lo = output.range.start().get();
        let hi = output.range.end().get();
        if lo >= hi {
            return (self.clone(), false);
        }
        let expected_len = hi - lo;
        let out_bytes: usize = output.leaves.iter().map(M::leaf_byte_len).sum();
        if out_bytes != expected_len {
            return (self.clone(), false);
        }

        let Some((start_idx, covered_start)) = self.view.seek_byte_offset(lo) else {
            return (self.clone(), false);
        };
        let mut end_idx = start_idx;
        let mut covered_end = covered_start;
        let mut all_dirty = true;
        while end_idx < self.view.tree.len() && covered_end < hi {
            let Some(leaf) = self.view.tree.get(end_idx) else {
                break;
            };
            if !M::is_dirty_leaf(leaf) {
                all_dirty = false;
            }
            covered_end += M::leaf_byte_len(leaf);
            end_idx += 1;
        }
        if covered_end < hi || start_idx >= end_idx {
            return (self.clone(), false);
        }

        if all_dirty {
            // 并发乱序归来主路径：将覆盖 `[lo, hi)` 的脏占位段精确拆分为 [prefix_dirty, output, suffix_dirty]。
            let mut repl = Vec::with_capacity(output.leaves.len() + 2);
            let prefix = lo - covered_start;
            if prefix > 0 {
                repl.push(M::dirty_placeholder(prefix, &self.snap, &self.ctx));
            }
            repl.extend(output.leaves);
            let suffix = covered_end - hi;
            if suffix > 0 {
                repl.push(M::dirty_placeholder(suffix, &self.snap, &self.ctx));
            }
            let next_tree = self.view.tree.splice_index_range(start_idx, end_idx, repl);
            return (
                Self {
                    view: SumTreeView {
                        tree: next_tree,
                        _marker: std::marker::PhantomData,
                    },
                    snap: self.snap.clone(),
                    ctx: self.ctx.clone(),
                    lsn: self.lsn,
                    ctx_gen: self.ctx_gen,
                    version: self.version.wrapping_add(1).max(1),
                },
                true,
            );
        }

        // 精确覆盖已测块重算路径：执行块级 Early Cutoff，语义等价时保留旧 `Arc` 与原 `block_id`！
        if covered_start == lo && covered_end == hi {
            let existing_count = end_idx - start_idx;
            if existing_count == output.leaves.len() {
                let mut all_eq = true;
                for (offset, new_leaf) in output.leaves.iter().enumerate() {
                    let Some(old_leaf) = self.view.tree.get(start_idx + offset) else {
                        all_eq = false;
                        break;
                    };
                    if !M::leaf_semantically_eq(old_leaf, new_leaf) {
                        all_eq = false;
                        break;
                    }
                }
                if all_eq {
                    return (self.clone(), false);
                }
            }
            let repl: Vec<M::Leaf> = output.leaves.into_iter().collect();
            let next_tree = self.view.tree.splice_index_range(start_idx, end_idx, repl);
            return (
                Self {
                    view: SumTreeView {
                        tree: next_tree,
                        _marker: std::marker::PhantomData,
                    },
                    snap: self.snap.clone(),
                    ctx: self.ctx.clone(),
                    lsn: self.lsn,
                    ctx_gen: self.ctx_gen,
                    version: self.version.wrapping_add(1).max(1),
                },
                true,
            );
        }

        // 过期重复回执或已由早到块合并的非对齐段：安全忽略以严格维护总字节守恒。
        (self.clone(), false)
    }

    /// 批量合入所有已就绪块回执（`None` 表示该块仍在后台计算中，保留脏占位以构成半物化视图）。
    pub fn apply_ready_chunks(&self, patches: Vec<Option<TreeChunkOutput<M>>>) -> Self {
        let mut cur = self.clone();
        for patch in patches.into_iter().flatten() {
            let (next, _) = cur.merge_chunk(patch);
            cur = next;
        }
        cur
    }

    /// 同步小变更快路径：当需求区间已全绿或脏块数 `<= max_blocks` 时直接在调用线程就地收敛并返回 `Ok(Some(view))`；
    /// 脏块数超过阈值返回 `Ok(None)` 以交给 `ifte` 慢路径切后台并行物化；遇未着色区直接返回 `Err(IncAbort::Effect)`。
    pub fn try_compute_fast_inline(
        &self,
        demand: TreeDemand,
        max_blocks: usize,
        cancel: &dyn CancelCheck,
    ) -> Result<Option<Self>, IncAbort<HostEffectReq, IncError<()>>>
    where
        M: 'static,
    {
        if cancel.is_cancelled() {
            return Err(IncAbort::Preempted(NackReason::Cancelled));
        }
        let mut view = self.clone();
        match view.plan_dirty_chunks(0, demand) {
            TreeDirtyPlan::Ready => Ok(Some(view)),
            TreeDirtyPlan::NeedEffect(req) => Err(IncAbort::Effect(req)),
            TreeDirtyPlan::Chunks(chunks) => {
                if chunks.len() > max_blocks {
                    return Ok(None);
                }
                for work in chunks {
                    let out = work.run(cancel)?;
                    let (next, _) = view.merge_chunk(out);
                    view = next;
                }
                match view.plan_dirty_chunks(0, demand) {
                    TreeDirtyPlan::Ready => Ok(Some(view)),
                    TreeDirtyPlan::NeedEffect(req) => Err(IncAbort::Effect(req)),
                    TreeDirtyPlan::Chunks(_) => Ok(None),
                }
            }
        }
    }
}

/// 面向 Rope-Spine 不可变视图 [`TreeFocusView<M>`] 的统一增量按需物化表达式（零特设原语）：
/// - 目标区间全绿时零派发直返 `c.pure(base)`；
/// - 外层预检命中宿主副作用时直返 `c.effect(req)`；
/// - 存在脏块时通过 `c.speculate(c.reify(chunk))` + `join_balanced` 并发起飞与归并：
///   全部完成输出 `Ready(full_view)`，预算到期时自动合入已完成块产出 `Degraded(Some(half_view))` 并保留其余块在途。
pub fn tree_demand_expr<'a, M, S>(
    c: S,
    base: TreeFocusView<M>,
    work_tag: u32,
    demand: TreeDemand,
) -> Expr<'a, S::ReprF, TreeFocusView<M>>
where
    M: TreeBlockModel + 'static,
    <M::Leaf as TreeItem>::Summary: Send + Sync,
    <<M::Leaf as TreeItem>::Summary as SoaSummary<16>>::Array: Send + Sync,
    S: ReflectAlgebra<Effect = HostEffectReq, Error = IncError<()>> + 'a,
    S::ReprF: 'a,
{
    match base.plan_dirty_chunks(work_tag, demand) {
        TreeDirtyPlan::Ready => c.pure(base),
        TreeDirtyPlan::NeedEffect(req) => c.effect(req),
        TreeDirtyPlan::Chunks(chunks) => {
            let specs: Vec<Expr<'a, S::ReprF, Option<TreeChunkOutput<M>>>> = chunks
                .into_iter()
                .map(|chunk| c.speculate(c.reify(chunk)))
                .collect();
            c.map(join_balanced(c, specs), move |patches| {
                base.apply_ready_chunks(patches)
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::position::EmacsBytePos;
    use crate::buffer::wal::PropDomainMask;

    #[derive(Clone, Debug, Default)]
    struct DummyTextView {
        byte_len: usize,
        apply_calls: usize,
        rebuild_calls: usize,
    }

    impl MaterializedView for DummyTextView {
        type Snapshot = usize; // 模拟快照总字节数
        type Context = u32;    // 模拟上下文版本号
        type Demand = ();

        fn interest(&self) -> WalInterest {
            WalInterest::TEXT
        }

        fn apply_wal(
            &mut self,
            snap: &Self::Snapshot,
            _ctx: &Self::Context,
            changes: &[WalEntry],
        ) -> WalApplyOutcome {
            self.apply_calls += changes.len();
            self.byte_len = *snap;
            WalApplyOutcome::Applied
        }

        fn rebuild(
            snap: &Self::Snapshot,
            ctx: &Self::Context,
            _pool: &MvComputePool,
            cancel: &CancelToken,
        ) -> Result<Self, Cancelled> {
            // ctx >= 100 时模拟耗时后台重建
            if *ctx >= 100 {
                for _ in 0..15 {
                    cancel.check()?;
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            Ok(Self {
                byte_len: *snap,
                apply_calls: 0,
                rebuild_calls: 1,
            })
        }
    }

    #[test]
    fn mv_slot_filters_unrelated_wal_domains_with_zero_work() {
        let pool = MvComputePool::with_threads(2);
        let mut wal = RingWal::new();
        let mut slot = MvSlot::new(wal.current_lsn(), 1, DummyTextView::default());

        // 写入与 TEXT 无关的 FACE 属性变更
        let l1 = wal.append(BufferChange::PropChange {
            range: EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(10)),
            domains: PropDomainMask::FACE,
        });
        let st = slot.sync(&10, l1, &wal, &1, &(), &pool, Duration::ZERO);
        assert_eq!(st, SyncStatus::UpToDate);
        assert_eq!(slot.applied_lsn(), l1);
        assert_eq!(slot.committed().apply_calls, 0);
        assert_eq!(slot.committed().rebuild_calls, 0);

        // 写入 TEXT 变更触发精确增量 apply_wal
        let l2 = wal.append(BufferChange::TextEdit {
            old_bytes: EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(0)),
            new_byte_len: 5,
            old_chars: 0,
            new_chars: 5,
        });
        let st2 = slot.sync(&15, l2, &wal, &1, &(), &pool, Duration::ZERO);
        assert_eq!(st2, SyncStatus::UpToDate);
        assert_eq!(slot.committed().byte_len, 15);
        assert_eq!(slot.committed().apply_calls, 1);
    }

    #[test]
    fn mv_slot_async_rebuild_rebases_new_wal_on_completion() {
        let pool = MvComputePool::with_threads(2);
        let mut wal = RingWal::new();
        let mut slot = MvSlot::new(wal.current_lsn(), 1, DummyTextView::default());

        // 切换 ctx=100 触发耗时后台 rebuild，1ms 预算超时滑入后台
        let l1 = wal.append(BufferChange::TextEdit {
            old_bytes: EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(0)),
            new_byte_len: 100,
            old_chars: 0,
            new_chars: 100,
        });
        let st = slot.sync(&100, l1, &wal, &100, &(), &pool, Duration::from_millis(1));
        assert_eq!(st, SyncStatus::ComputingInBackground);
        assert!(slot.has_in_flight());

        // 后台计算期间主线程继续写入新编辑 l2
        let l2 = wal.append(BufferChange::TextEdit {
            old_bytes: EmacsByteRange::new(EmacsBytePos::new(100), EmacsBytePos::new(100)),
            new_byte_len: 23,
            old_chars: 0,
            new_chars: 23,
        });

        // 等待后台完成后收割并自动 Rebase l2
        for _ in 0..50 {
            if !slot.has_in_flight() {
                break;
            }
            let _ = slot.poll_in_flight(&123, l2, &wal, &100);
            std::thread::sleep(Duration::from_millis(3));
        }
        assert!(!slot.has_in_flight());
        assert_eq!(slot.applied_lsn(), l2);
        assert_eq!(slot.committed().byte_len, 123);
        assert_eq!(slot.committed().rebuild_calls, 1);
        assert_eq!(slot.committed().apply_calls, 1);
    }

    #[test]
    fn sum_tree_view_lazy_virtualization_partial_reuse_and_rayon_parallel_materialize() {
        use neovm_value::define_soa_summary;
        use std::sync::atomic::{AtomicUsize, Ordering};

        define_soa_summary! {
            struct DemoBlockSummary / DemoBlockSummarySoa {
                bytes: usize,
                checksum: u64,
                dirty_count: usize,
            }
            zero = Self { bytes: 0, checksum: 0, dirty_count: 0 };
            add(a, b) = Self {
                bytes: a.bytes + b.bytes,
                checksum: a.checksum.wrapping_add(b.checksum),
                dirty_count: a.dirty_count + b.dirty_count,
            };
        }

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
        struct DemoByteDim(usize);
        impl Dimension<DemoBlockSummary> for DemoByteDim {
            fn from_summary(s: &DemoBlockSummary) -> Self {
                Self(s.bytes)
            }
            fn add_summary(self, s: &DemoBlockSummary) -> Self {
                Self(self.0 + s.bytes)
            }
        }

        #[derive(Clone, Debug)]
        enum DemoLeaf {
            Dirty(usize),
            Computed { bytes: usize, checksum: u64, id: usize },
        }

        impl TreeItem for DemoLeaf {
            type Summary = DemoBlockSummary;
            fn summary(&self) -> Self::Summary {
                match *self {
                    Self::Dirty(b) => DemoBlockSummary {
                        bytes: b,
                        checksum: 0,
                        dirty_count: 1,
                    },
                    Self::Computed { bytes, checksum, .. } => DemoBlockSummary {
                        bytes,
                        checksum,
                        dirty_count: 0,
                    },
                }
            }
        }

        static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

        #[derive(Clone)]
        struct DemoBlockModel;
        impl TreeBlockModel for DemoBlockModel {
            type Snapshot = Arc<Vec<u8>>;
            type Context = u32;
            type Leaf = DemoLeaf;
            type ByteDim = DemoByteDim;
            type WorkerScratch = Vec<u8>;

            const INTEREST: WalInterest = WalInterest::TEXT;
            const PAR_THRESHOLD_BLOCKS: usize = 4;
            const LAZY_VIRTUALIZED: bool = true;
            const CHUNK_BYTES: usize = 16;

            fn snapshot_byte_len(snap: &Self::Snapshot) -> usize {
                snap.len()
            }
            fn byte_dim(bytes: usize) -> Self::ByteDim {
                DemoByteDim(bytes)
            }
            fn leaf_byte_len(leaf: &Self::Leaf) -> usize {
                match *leaf {
                    DemoLeaf::Dirty(b) | DemoLeaf::Computed { bytes: b, .. } => b,
                }
            }
            fn is_dirty_leaf(leaf: &Self::Leaf) -> bool {
                matches!(leaf, DemoLeaf::Dirty(_))
            }
            fn dirty_placeholder(
                buf_bytes: usize,
                _snap: &Self::Snapshot,
                _ctx: &Self::Context,
            ) -> Self::Leaf {
                DemoLeaf::Dirty(buf_bytes)
            }
            fn compute_chunk(
                snap: &Self::Snapshot,
                _ctx: &Self::Context,
                range: EmacsByteRange,
                scratch: &mut Self::WorkerScratch,
            ) -> MvStep<SmallVec<[Self::Leaf; 4]>> {
                let slice = &snap[range.start().get()..range.end().get()];
                scratch.clear();
                scratch.extend_from_slice(slice);
                let checksum = scratch.iter().map(|&b| b as u64).sum();
                let mut out = SmallVec::new();
                out.push(DemoLeaf::Computed {
                    bytes: slice.len(),
                    checksum,
                    id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
                });
                MvStep::Ready(out)
            }
        }

        let pool = MvComputePool::with_threads(2);
        let cancel = CancelToken::never();
        // 1. 懒虚拟化：512B 文本推倒后 O(1) 折成单叶占位，仅填实前 128B（8 块 >= PAR_THRESHOLD=4 走 Rayon 并行！）
        let data: Arc<Vec<u8>> = Arc::new((0..512usize).map(|i| (i % 251) as u8).collect());
        let mut view = SumTreeView::<DemoBlockModel>::rebuild(&data, &1, &pool, &cancel).unwrap();
        assert_eq!(view.tree.len(), 1);
        assert_eq!(view.tree.summary().dirty_count, 1);

        let st = view.materialize(
            &data,
            &1,
            &TreeDemand::ByteRange(EmacsByteRange::new(
                EmacsBytePos::new(0),
                EmacsBytePos::new(128),
            )),
            &pool,
            &cancel,
        );
        assert_eq!(st, MvStep::Ready(()));
        // 8 个 16B 已算块 + 1 个 384B 冷尾占位块
        assert_eq!(view.tree.len(), 9);
        assert_eq!(view.tree.summary().dirty_count, 1);
        let expected_head: u64 = data[..128].iter().map(|&b| b as u64).sum();
        assert_eq!(view.tree.summary().checksum, expected_head);

        // 记录第 2、3、4 块（字节 32..80）的唯一 ID，验证中段插入后未受影响块零重算直接复用！
        let kept_ids_before: Vec<usize> = (2..8)
            .map(|i| match view.tree.get(i).unwrap() {
                DemoLeaf::Computed { id, .. } => *id,
                _ => panic!("expected computed leaf"),
            })
            .collect();

        // 2. 在第 0 块（字节 4）插入 3 字节，形成 ABCD -> AFBCDE
        let mut data2 = (*data).clone();
        data2.splice(4..4, [9u8, 8, 7]);
        let snap2 = Arc::new(data2);
        let mut wal = RingWal::new();
        let l0 = wal.current_lsn();
        let l1 = wal.append(BufferChange::TextEdit {
            old_bytes: EmacsByteRange::new(EmacsBytePos::new(4), EmacsBytePos::new(4)),
            new_byte_len: 3,
            old_chars: 0,
            new_chars: 3,
        });
        let entries = match wal.slice_since(l0).into_owned() {
            OwnedWalSlice::Incremental(v) => v,
            _ => panic!("expected incremental wal"),
        };
        let _ = l1;
        assert_eq!(view.apply_wal(&snap2, &1, &entries), WalApplyOutcome::Applied);
        // 仅重新物化前 131B，第 2..8 块应 100% 沿用旧 ID 未重算！
        assert_eq!(
            view.materialize(
                &snap2,
                &1,
                &TreeDemand::ByteRange(EmacsByteRange::new(
                    EmacsBytePos::new(0),
                    EmacsBytePos::new(131),
                )),
                &pool,
                &cancel,
            ),
            MvStep::Ready(())
        );
        let expected_head2: u64 = snap2[..131].iter().map(|&b| b as u64).sum();
        assert_eq!(view.tree.summary().checksum, expected_head2);
        let mut kept_ids_after = Vec::new();
        for leaf in view.tree.iter() {
            if let DemoLeaf::Computed { id, .. } = *leaf
                && kept_ids_before.contains(&id)
            {
                kept_ids_after.push(id);
            }
        }
        assert_eq!(kept_ids_after, kept_ids_before, "untouched blocks must be zero-recompute reused");
    }

    #[test]
    fn mv_slot_wakes_notifier_and_cancels_on_upstream_watch_guard() {
        use neovm_value::tagged::watch::{WatchGuard, WatchSignal};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug, Default)]
        struct CountWake(AtomicUsize);
        impl WakeNotifier for CountWake {
            fn wake(&self) {
                self.0.fetch_add(1, Ordering::Release);
            }
        }

        let pool = MvComputePool::with_threads(2);
        let wal = RingWal::new();
        let sig = WatchSignal::new();
        let guard = WatchGuard::from_signal(sig.clone());
        let wake = Arc::new(CountWake::default());

        let mut slot = MvSlot::new(wal.current_lsn(), 1, DummyTextView::default())
            .with_dep_guard(guard)
            .with_wake_notifier(wake.clone());
        assert!(slot.is_dep_valid());

        // 切 ctx=100 触发后台耗时任务并立刻滑入后台，再推进上游 WatchSignal 促使后台早退并唤醒 wake。
        let st = slot.sync(&64, wal.current_lsn(), &wal, &100, &(), &pool, Duration::from_millis(1));
        assert_eq!(st, SyncStatus::ComputingInBackground);
        sig.bump();
        assert!(!slot.is_dep_valid());

        for _ in 0..80 {
            let _ = slot.poll_in_flight(&64, wal.current_lsn(), &wal, &100);
            if !slot.has_in_flight() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(!slot.has_in_flight());
        assert!(
            wake.0.load(Ordering::Acquire) >= 1,
            "后台任务结束后必须触发绑定的 WakeNotifier"
        );
    }

    #[test]
    fn tree_focus_view_out_of_order_merge_block_cutoff_and_flight_cml_flow() {
        use neomacs_inc::{
            BudgetedFrameInterp, FlightScope, ImmediateInterp, IncSignal, NeverCancel,
            PullDemandInterp, RevClock, SystemClock,
        };
        use neovm_value::define_soa_summary;
        use neovm_value::tagged::watch::DepGuard;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Instant;

        define_soa_summary! {
            struct FocusSummary / FocusSummarySoa {
                bytes: usize,
                checksum: u64,
                dirty_count: usize,
            }
            zero = Self { bytes: 0, checksum: 0, dirty_count: 0 };
            add(a, b) = Self {
                bytes: a.bytes + b.bytes,
                checksum: a.checksum.wrapping_add(b.checksum),
                dirty_count: a.dirty_count + b.dirty_count,
            };
        }

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
        struct FocusByteDim(usize);
        impl Dimension<FocusSummary> for FocusByteDim {
            fn from_summary(s: &FocusSummary) -> Self {
                Self(s.bytes)
            }
            fn add_summary(self, s: &FocusSummary) -> Self {
                Self(self.0 + s.bytes)
            }
        }

        #[derive(Clone, Debug)]
        enum FocusLeaf {
            Dirty(usize),
            Measured { bytes: usize, checksum: u64, id: usize },
        }
        impl TreeItem for FocusLeaf {
            type Summary = FocusSummary;
            fn summary(&self) -> Self::Summary {
                match *self {
                    Self::Dirty(b) => FocusSummary {
                        bytes: b,
                        checksum: 0,
                        dirty_count: 1,
                    },
                    Self::Measured { bytes, checksum, .. } => FocusSummary {
                        bytes,
                        checksum,
                        dirty_count: 0,
                    },
                }
            }
        }

        static NEXT_FOCUS_ID: AtomicUsize = AtomicUsize::new(1);

        #[derive(Clone)]
        struct FocusModel;
        impl TreeBlockModel for FocusModel {
            type Snapshot = Arc<Vec<u8>>;
            type Context = u32;
            type Leaf = FocusLeaf;
            type ByteDim = FocusByteDim;
            type WorkerScratch = ();

            const INTEREST: WalInterest = WalInterest::TEXT;
            const LAZY_VIRTUALIZED: bool = true;
            const CHUNK_BYTES: usize = 16;

            fn snapshot_byte_len(snap: &Self::Snapshot) -> usize {
                snap.len()
            }
            fn byte_dim(bytes: usize) -> Self::ByteDim {
                FocusByteDim(bytes)
            }
            fn summary_bytes(summary: &FocusSummary) -> Option<usize> {
                Some(summary.bytes)
            }
            fn leaf_byte_len(leaf: &Self::Leaf) -> usize {
                match *leaf {
                    FocusLeaf::Dirty(b) | FocusLeaf::Measured { bytes: b, .. } => b,
                }
            }
            fn is_dirty_leaf(leaf: &Self::Leaf) -> bool {
                matches!(leaf, FocusLeaf::Dirty(_))
            }
            fn leaf_semantically_eq(old: &Self::Leaf, new: &Self::Leaf) -> bool {
                match (old, new) {
                    (
                        FocusLeaf::Measured {
                            bytes: b1,
                            checksum: c1,
                            ..
                        },
                        FocusLeaf::Measured {
                            bytes: b2,
                            checksum: c2,
                            ..
                        },
                    ) => b1 == b2 && c1 == c2,
                    _ => false,
                }
            }
            fn dirty_placeholder(
                buf_bytes: usize,
                _snap: &Self::Snapshot,
                _ctx: &Self::Context,
            ) -> Self::Leaf {
                FocusLeaf::Dirty(buf_bytes)
            }
            fn compute_chunk(
                snap: &Self::Snapshot,
                _ctx: &Self::Context,
                range: EmacsByteRange,
                _scratch: &mut Self::WorkerScratch,
            ) -> MvStep<SmallVec<[Self::Leaf; 4]>> {
                let slice = &snap[range.start().get()..range.end().get()];
                let checksum = slice.iter().map(|&b| b as u64).sum();
                let mut out = SmallVec::new();
                out.push(FocusLeaf::Measured {
                    bytes: slice.len(),
                    checksum,
                    id: NEXT_FOCUS_ID.fetch_add(1, Ordering::Relaxed),
                });
                MvStep::Ready(out)
            }
        }

        // 1. 乱序 merge_chunk 字节守恒 + 块级 Early Cutoff（保留原 id 且 changed=false）
        let data: Arc<Vec<u8>> = Arc::new((0..64u8).collect());
        let v0 = TreeFocusView::<FocusModel>::unmeasured_full(data.clone(), Lsn(1), 1);
        let c2 = TreeChunkWork::<FocusModel> {
            tag: 1,
            rev: v0.work_rev(),
            lsn: Lsn(1),
            snap: data.clone(),
            ctx: 1,
            range: EmacsByteRange::new(EmacsBytePos::new(32), EmacsBytePos::new(48)),
        }
        .run(&NeverCancel)
        .unwrap();
        let (v1, changed1) = v0.merge_chunk(c2);
        assert!(changed1);
        assert_eq!(v1.view.total_bytes(), 64);
        assert_eq!(v1.view.tree.len(), 3); // [Dirty(32), Measured(16), Dirty(16)]
        assert_eq!(
            v1.work_rev(),
            v0.work_rev(),
            "merge_chunk 必须保持 work_rev 恒定以支持跨帧 FlightScope 0 双发接管"
        );
        let FocusLeaf::Measured { id: first_id, .. } = *v1.view.tree.get(1).unwrap() else {
            panic!("middle leaf must be measured");
        };

        // 对同一已测块 [32..48) 再次合并语义等价块：必须命中块级 Early Cutoff，保留原 id！
        let c2_again = TreeChunkWork::<FocusModel> {
            tag: 1,
            rev: v1.work_rev(),
            lsn: Lsn(1),
            snap: data.clone(),
            ctx: 1,
            range: EmacsByteRange::new(EmacsBytePos::new(32), EmacsBytePos::new(48)),
        }
        .run(&NeverCancel)
        .unwrap();
        let (v1_cutoff, changed_cutoff) = v1.merge_chunk(c2_again);
        assert!(!changed_cutoff, "语义等价块必须命中块级 Early Cutoff");
        assert_eq!(v1_cutoff.version(), v1.version());
        let FocusLeaf::Measured { id: kept_id, .. } = *v1_cutoff.view.tree.get(1).unwrap() else {
            panic!("middle leaf must remain measured");
        };
        assert_eq!(kept_id, first_id, "命中 Early Cutoff 时必须保留旧块 id");

        // 2. 通过 tree_demand_expr + FlightScope 分别驱动 PullDemandInterp / ImmediateInterp / BudgetedFrameInterp 达成汇流一致
        let pool = Arc::new(MvComputePool::with_threads(2));
        let clock = Arc::new(SystemClock);
        let demand = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(48),
        ));

        let rev_clock = RevClock::new();
        let rev_lease = rev_clock.current_lease();
        let mut pull =
            PullDemandInterp::<DepGuard, HostEffectReq, IncError<()>>::new(rev_lease.clone());
        let c_pull = pull.dsl();
        let r_pull = pull.eval(tree_demand_expr(c_pull, v0.clone(), 1, demand));
        let IncSignal::Ready(view_pull) = r_pull else {
            panic!("pull must converge, got {r_pull:?}");
        };

        let mut flight_imm = FlightScope::new();
        let mut imm = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            rev_lease.clone(),
            pool.clone(),
            &mut flight_imm,
            clock.clone(),
            None,
        );
        let c_imm = imm.dsl();
        let r_imm = imm.eval(tree_demand_expr(c_imm, v0.clone(), 1, demand));
        let IncSignal::Ready(view_imm) = r_imm else {
            panic!("immediate must converge, got {r_imm:?}");
        };

        let mut flight_bud = FlightScope::new();
        let mut bud = BudgetedFrameInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
            rev_lease,
            Instant::now() + Duration::from_secs(2),
            pool,
            &mut flight_bud,
            clock,
            None,
        );
        let c_bud = bud.dsl();
        let r_bud = bud.eval(tree_demand_expr(c_bud, v0.clone(), 1, demand));
        let IncSignal::Ready(view_bud) = r_bud else {
            panic!("budgeted with 2s deadline must converge, got {r_bud:?}");
        };

        let expected_sum: u64 = data[..48].iter().map(|&b| b as u64).sum();
        assert_eq!(view_pull.view.tree.summary().checksum, expected_sum);
        assert_eq!(view_imm.view.tree.summary().checksum, expected_sum);
        assert_eq!(view_bud.view.tree.summary().checksum, expected_sum);
        assert_eq!(view_pull.view.tree.summary().dirty_count, 1); // 尾部 [48..64) 保持冷占位
        assert_eq!(view_imm.view.tree.summary().dirty_count, 1);
        assert_eq!(view_bud.view.tree.summary().dirty_count, 1);
    }
}
