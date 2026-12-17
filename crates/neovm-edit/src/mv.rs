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
use crate::buffer::wal::{BufferChange, Lsn, OwnedWalSlice, RingWal, WalEntry, WalInterest};
use crate::mv_pool::{BudgetedJob, CancelSource, CancelToken, Cancelled, MvComputePool, PendingJob};
use neovm_value::sum_tree::{Bias, Dimension, SoaSummary, SumTree, TreeItem};
use rayon::prelude::*;
pub use smallvec::SmallVec;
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
            in_flight: None,
            dirty_needs_compute: false,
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
        let token = self.cancel_source.bump();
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

        // 在专用 Rayon 池中后台重建 + 填实，并按 `sync_budget` 试等。
        let bg_pool = pool.clone();
        let budgeted = pool.spawn_with_budget(sync_budget, move || {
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
            let token = self.cancel_source.bump();
            let mut next_view = (*self.committed).clone();
            let snap_owned = snap.clone();
            let ctx_owned = ctx.clone();
            let demand_owned = demand.clone();
            let bg_pool = pool.clone();
            let budgeted = pool.spawn_with_budget(sync_budget, move || {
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

        let token = self.cancel_source.current();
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

    /// 提取单个叶子覆盖的字节长度。
    fn leaf_byte_len(leaf: &Self::Leaf) -> usize;

    /// 判断叶子当前是否处于未填实/标脏占位态（`Unmeasured` / `Unscanned`）。
    fn is_dirty_leaf(leaf: &Self::Leaf) -> bool;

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
        let total_old = self
            .tree
            .iter()
            .map(M::leaf_byte_len)
            .sum::<usize>();
        if total_old == 0 {
            if new_len > 0 {
                self.tree = SumTree::from_vec_bulk(vec![M::dirty_placeholder(new_len, snap, ctx)]);
            }
            return;
        }
        let lo = old_start.min(total_old);
        let hi = old_end.min(total_old);

        // 定位与 `[lo, hi]` 相交的最小叶子索引区间 `[start_idx..end_idx)`
        let (start_idx, covered_start) = match self.tree.seek(M::byte_dim(lo), Bias::Right) {
            Some((idx, prefix, _)) => {
                let mut acc = 0usize;
                for i in 0..idx {
                    if let Some(l) = self.tree.get(i) {
                        acc += M::leaf_byte_len(l);
                    }
                }
                let _ = prefix;
                (idx, acc)
            }
            None => {
                // 在最末尾追加
                let n = self.tree.len();
                if new_len > 0 {
                    let tail = M::dirty_placeholder(new_len, snap, ctx);
                    self.tree.push(tail);
                }
                let _ = n;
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
            if covered_end >= hi && (lo < hi || covered_end > lo) {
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
        for entry in changes {
            match entry.change {
                BufferChange::Reset | BufferChange::VarsChanged { .. } => {
                    return WalApplyOutcome::NeedsRebuild;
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
                }
                BufferChange::PropChange { range, .. }
                | BufferChange::OverlayChange { range, .. } => {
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
                    }
                }
                BufferChange::RestrictionChanged { .. } => {}
            }
        }
        WalApplyOutcome::Applied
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
            let end = (pos + chunk).min(total);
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
                    let end = (cur + chunk).min(active_hi);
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
}
