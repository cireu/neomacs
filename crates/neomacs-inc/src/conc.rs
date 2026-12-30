//! 基于 `neomacs-cml` 优先级仲裁引擎与私有 `FlightScope` 的并发/调度解释器家族：
//! - [`ImmediateInterp`]：强同步（无放弃 deadline），按 `WorkKey` 复用同 `rev` 缓存并接管在途块（0 双发）；
//! - [`BudgetedFrameInterp`]：帧预算（如 1ms）试等；`join` 令所有叶子 `reify` 并发起飞共享同一截止时刻，
//!   超时后保留在途作业于 `FlightScope`，由 `reflect` 产出降级视图并保真 `Degraded` 通道；
//! - [`CoalescedBgInterp`]：`P1 UserInput` 抢占立即 `Cancelled` 让核，并对 `join` 按块量子公平轮转派发；
//! - [`FastPathOnlyInterp`]：紧预算特化解释器——`ifte(Option)` 遇 `None` 直接短路降级而不进入慢路径。
//!
//! 全状态机仅保留 6 个紧凑 `PendingNode`（`Map`/`Join`/`Bind`/`Memo`/`Reify`/`Reflect`），
//! 零 `RollbackPendingNode`、零 `IftePendingNode`、零 `FocusPendingNode`。

use crate::algebra::{CoreAlgebra, IncAlgebra, IncInterpreter, ReflectAlgebra};
use crate::contracts::{
    DepToken, FromCycleError, IncAbort, IncSignal, NackReason, RevLease, WakeNotifier,
};
use crate::flight::{ChunkExecutor, FlightScope, FlightTicketId, SubmitOutcome};
use crate::slot::{ForceEntry, ForceGuard, IncSlot, MemoVal};
use crate::work::WorkUnit;
use core::fmt;
use core::marker::PhantomData;
use neomacs_cml::{
    CmlAlgebra, CmlBackend, CmlInterpreter, EventPriority, EventSync, EventSyncMod, SourceAlgebra,
    WaitStatus,
};
use neomacs_mlmod::{Family1, NeverFamily, UnitFamily, module};
use neomacs_tagless::Expr;
use smallvec::SmallVec;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// 1. 跨线程 Condvar 唤醒器与可插拔时钟（真实时钟 SystemClock / 确定性测试 ManualClock）
// ============================================================================

/// 内置 `Condvar` 唤醒器（实现 [`WakeNotifier`]），并支持将唤醒透传给主循环外部唤醒器（如 `ControlWake`）。
pub struct CondvarWakeNotifier {
    state: Mutex<bool>,
    cvar: Condvar,
    forward: Option<Arc<dyn WakeNotifier>>,
}

impl fmt::Debug for CondvarWakeNotifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CondvarWakeNotifier")
            .field("has_forward", &self.forward.is_some())
            .finish()
    }
}

impl Default for CondvarWakeNotifier {
    fn default() -> Self {
        Self::new(None)
    }
}

impl CondvarWakeNotifier {
    pub fn new(forward: Option<Arc<dyn WakeNotifier>>) -> Self {
        Self {
            state: Mutex::new(false),
            cvar: Condvar::new(),
            forward,
        }
    }

    /// 消费挂起唤醒信号（进入等待前或收到唤醒后复位）。
    pub fn take_signaled(&self) -> bool {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let prev = *g;
        *g = false;
        prev
    }

    /// 阻塞等待直至被 [`WakeNotifier::wake`] 唤醒。
    pub fn wait_blocking(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !*g {
            g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        *g = false;
    }

    /// 阻塞等待直至被唤醒或达到真实截止时刻 `deadline`。
    pub fn wait_until_instant(&self, deadline: Instant) -> WaitStatus {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *g {
                *g = false;
                return WaitStatus::Woke;
            }
            let now = Instant::now();
            if now >= deadline {
                return WaitStatus::DeadlineElapsed;
            }
            let rem = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(5));
            let (next_g, res) = self
                .cvar
                .wait_timeout(g, rem)
                .unwrap_or_else(|e| e.into_inner());
            g = next_g;
            if *g {
                *g = false;
                return WaitStatus::Woke;
            }
            if res.timed_out() && Instant::now() >= deadline {
                return WaitStatus::DeadlineElapsed;
            }
        }
    }
}

impl WakeNotifier for CondvarWakeNotifier {
    fn wake(&self) {
        {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            *g = true;
        }
        self.cvar.notify_all();
        if let Some(ext) = &self.forward {
            ext.wake();
        }
    }
}

/// 并发解释器时钟与等待抽象（支持生产真实时钟与确定性单测虚拟时钟）。
pub trait ConcClock: Send + Sync {
    type Time: Copy + Ord + fmt::Debug + 'static;

    fn now(&self) -> Self::Time;

    fn wait_until(
        &self,
        min_deadline: Option<Self::Time>,
        wake: &CondvarWakeNotifier,
    ) -> WaitStatus;
}

/// 生产真实单调时钟（`Instant` + `Condvar` 精确休眠）。
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemClock;

impl ConcClock for SystemClock {
    type Time = Instant;

    #[inline]
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn wait_until(&self, min_deadline: Option<Instant>, wake: &CondvarWakeNotifier) -> WaitStatus {
        match min_deadline {
            Some(dl) => wake.wait_until_instant(dl),
            None => {
                wake.wait_blocking();
                WaitStatus::Woke
            }
        }
    }
}

/// 确定性虚拟时钟（`u64` 逻辑时间戳）：用于单测零抖动验证同拍竞争（如 C8）与预算截止。
#[derive(Debug, Default)]
pub struct ManualClock {
    now: AtomicU64,
}

impl ManualClock {
    pub fn new(initial: u64) -> Self {
        Self {
            now: AtomicU64::new(initial),
        }
    }

    #[inline]
    pub fn set(&self, t: u64) {
        self.now.store(t, Ordering::Release);
    }

    #[inline]
    pub fn advance(&self, delta: u64) -> u64 {
        self.now
            .fetch_add(delta, Ordering::AcqRel)
            .wrapping_add(delta)
    }
}

impl ConcClock for ManualClock {
    type Time = u64;

    #[inline]
    fn now(&self) -> u64 {
        self.now.load(Ordering::Acquire)
    }

    fn wait_until(&self, min_deadline: Option<u64>, wake: &CondvarWakeNotifier) -> WaitStatus {
        if wake.take_signaled() {
            return WaitStatus::Woke;
        }
        if let Some(dl) = min_deadline {
            let cur = self.now();
            if dl > cur {
                self.now.store(dl, Ordering::Release);
            }
            return WaitStatus::DeadlineElapsed;
        }
        wake.wait_blocking();
        WaitStatus::Woke
    }
}

// ============================================================================
// 2. 强类型策略标记（零大小策略区分，共享统一 CML 内核）
// ============================================================================

/// 并发解释器编译期策略特征。
pub trait ConcPolicy: 'static {
    /// 策略无法于当前观测点兑现精确结果 `T` 时交付给 `reflect::on_pending` 的知识载体家族。
    type PendingF: Family1;
    /// 是否允许帧预算到期时以 `Degraded` 让渡并保留 `FlightScope` 在途作业。
    const ALLOW_BUDGET_YIELD: bool;
    /// 是否启用 `P1 UserInput` 外部输入抢占（命中后立刻 `Cancelled` 取消低优预热）。
    const PREEMPT_ON_INPUT: bool;
    /// 单拍派发量子上限（`usize::MAX` 表示全并发单波起飞，`1` 表示按块量子公平轮转）。
    const DEFAULT_QUANTUM: usize;
    /// 是否特化 `ifte(Option)` 为紧预算快路径门控（快路径返 `None` 时拒绝进入慢路径直接降级）。
    const FAST_PATH_ONLY: bool = false;

    /// 构造当前策略的待决知识载体（无超时策略 `ImmediatePolicy` 为 `NeverFamily` 恒返 `None`）。
    fn make_pending<T>() -> Option<<Self::PendingF as Family1>::Apply<T>>;
}

/// 强同步即时策略（`(window-end)` / `(posn-at-point)`）：无放弃 deadline，直接接管在途块。
pub struct ImmediatePolicy;
impl ConcPolicy for ImmediatePolicy {
    type PendingF = NeverFamily;
    const ALLOW_BUDGET_YIELD: bool = false;
    const PREEMPT_ON_INPUT: bool = false;
    const DEFAULT_QUANTUM: usize = usize::MAX;

    #[inline]
    fn make_pending<T>() -> Option<<Self::PendingF as Family1>::Apply<T>> {
        None
    }
}

/// 交互帧预算策略（如 1ms）：`join` 并发起飞共享截止时刻，超预算由 `reflect` 产出降级视图。
pub struct BudgetedFramePolicy;
impl ConcPolicy for BudgetedFramePolicy {
    type PendingF = UnitFamily;
    const ALLOW_BUDGET_YIELD: bool = true;
    const PREEMPT_ON_INPUT: bool = false;
    const DEFAULT_QUANTUM: usize = usize::MAX;

    #[inline]
    fn make_pending<T>() -> Option<<Self::PendingF as Family1>::Apply<T>> {
        Some(())
    }
}

/// 离屏/合帧后台预热策略：`P1` 输入抢占立即让核，对多窗 `join` 按块量子公平轮转防队头阻塞。
pub struct CoalescedBgPolicy;
impl ConcPolicy for CoalescedBgPolicy {
    type PendingF = UnitFamily;
    const ALLOW_BUDGET_YIELD: bool = true;
    const PREEMPT_ON_INPUT: bool = true;
    const DEFAULT_QUANTUM: usize = 1;

    #[inline]
    fn make_pending<T>() -> Option<<Self::PendingF as Family1>::Apply<T>> {
        Some(())
    }
}

/// 紧预算仅快路径策略（特化 `ifte`）：快路径返 `None` 时拒绝启动重型慢路径，直接返回 `Degraded`。
pub struct FastPathOnlyPolicy;
impl ConcPolicy for FastPathOnlyPolicy {
    type PendingF = UnitFamily;
    const ALLOW_BUDGET_YIELD: bool = true;
    const PREEMPT_ON_INPUT: bool = false;
    const DEFAULT_QUANTUM: usize = usize::MAX;
    const FAST_PATH_ONLY: bool = true;

    #[inline]
    fn make_pending<T>() -> Option<<Self::PendingF as Family1>::Apply<T>> {
        Some(())
    }
}

/// 强同步解释器宿主（无超时放弃）。
pub type ImmediateInterp<'f, D, H, E, C = SystemClock> =
    CmlStrategyInterp<'f, ImmediatePolicy, D, H, E, C>;
/// 帧预算降级解释器宿主（如 1ms）。
pub type BudgetedFrameInterp<'f, D, H, E, C = SystemClock> =
    CmlStrategyInterp<'f, BudgetedFramePolicy, D, H, E, C>;
/// 合帧/离屏后台预热解释器宿主（带 `P1` 输入抢占与按块量子公平派发）。
pub type CoalescedBgInterp<'f, D, H, E, C = SystemClock> =
    CmlStrategyInterp<'f, CoalescedBgPolicy, D, H, E, C>;
/// 紧预算仅快路径解释器宿主（特化 `ifte(Option)` 拒绝进慢路径）。
pub type FastPathOnlyInterp<'f, D, H, E, C = SystemClock> =
    CmlStrategyInterp<'f, FastPathOnlyPolicy, D, H, E, C>;

/// 强同步解释器 0 字节 ZST 模块 witness。
pub type ImmediateMod<'f, D, H, E, C = SystemClock> =
    CmlStrategyMod<'f, ImmediatePolicy, D, H, E, C>;
/// 帧预算降级解释器 0 字节 ZST 模块 witness。
pub type BudgetedFrameMod<'f, D, H, E, C = SystemClock> =
    CmlStrategyMod<'f, BudgetedFramePolicy, D, H, E, C>;
/// 合帧/离屏后台预热解释器 0 字节 ZST 模块 witness。
pub type CoalescedBgMod<'f, D, H, E, C = SystemClock> =
    CmlStrategyMod<'f, CoalescedBgPolicy, D, H, E, C>;
/// 紧预算仅快路径解释器 0 字节 ZST 模块 witness。
pub type FastPathOnlyMod<'f, D, H, E, C = SystemClock> =
    CmlStrategyMod<'f, FastPathOnlyPolicy, D, H, E, C>;

// ============================================================================
// 3. 统一 CML 并发策略解释器内核
// ============================================================================

/// 并发策略解释器实例（业务状态与 `FlightScope` 托管在外侧宿主桶中，本对象按次 `eval` 借入创建）。
pub struct CmlStrategyInterp<
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock = SystemClock,
> {
    rev_lease: RevLease,
    executor: Arc<dyn ChunkExecutor>,
    flight: &'f mut FlightScope,
    clock: Arc<C>,
    wake: Arc<CondvarWakeNotifier>,
    budget_deadline: Option<C::Time>,
    input_preempt: Option<Arc<AtomicBool>>,
    quantum: usize,
    dep_stack: SmallVec<[SmallVec<[D; 4]>; 4]>,
    last_cml_chunk_nack: Option<NackReason>,
    _marker: PhantomData<(P, H, E)>,
}

impl<'f, D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, C: ConcClock>
    CmlStrategyInterp<'f, ImmediatePolicy, D, H, E, C>
{
    pub fn new(
        rev_lease: RevLease,
        executor: Arc<dyn ChunkExecutor>,
        flight: &'f mut FlightScope,
        clock: Arc<C>,
        external_wake: Option<Arc<dyn WakeNotifier>>,
    ) -> Self {
        Self::build(rev_lease, executor, flight, clock, external_wake, None, None)
    }
}

impl<'f, D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, C: ConcClock>
    CmlStrategyInterp<'f, BudgetedFramePolicy, D, H, E, C>
{
    pub fn new(
        rev_lease: RevLease,
        budget_deadline: C::Time,
        executor: Arc<dyn ChunkExecutor>,
        flight: &'f mut FlightScope,
        clock: Arc<C>,
        external_wake: Option<Arc<dyn WakeNotifier>>,
    ) -> Self {
        Self::build(
            rev_lease,
            executor,
            flight,
            clock,
            external_wake,
            Some(budget_deadline),
            None,
        )
    }
}

impl<'f, D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, C: ConcClock>
    CmlStrategyInterp<'f, CoalescedBgPolicy, D, H, E, C>
{
    pub fn new(
        rev_lease: RevLease,
        coalesce_deadline: Option<C::Time>,
        input_preempt: Arc<AtomicBool>,
        executor: Arc<dyn ChunkExecutor>,
        flight: &'f mut FlightScope,
        clock: Arc<C>,
        external_wake: Option<Arc<dyn WakeNotifier>>,
    ) -> Self {
        Self::build(
            rev_lease,
            executor,
            flight,
            clock,
            external_wake,
            coalesce_deadline,
            Some(input_preempt),
        )
    }
}

impl<'f, D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, C: ConcClock>
    CmlStrategyInterp<'f, FastPathOnlyPolicy, D, H, E, C>
{
    pub fn new(
        rev_lease: RevLease,
        executor: Arc<dyn ChunkExecutor>,
        flight: &'f mut FlightScope,
        clock: Arc<C>,
        external_wake: Option<Arc<dyn WakeNotifier>>,
    ) -> Self {
        Self::build(rev_lease, executor, flight, clock, external_wake, None, None)
    }
}

impl<
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
> CmlStrategyInterp<'f, P, D, H, E, C>
{
    fn build(
        rev_lease: RevLease,
        executor: Arc<dyn ChunkExecutor>,
        flight: &'f mut FlightScope,
        clock: Arc<C>,
        external_wake: Option<Arc<dyn WakeNotifier>>,
        budget_deadline: Option<C::Time>,
        input_preempt: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            rev_lease,
            executor,
            flight,
            clock,
            wake: Arc::new(CondvarWakeNotifier::new(external_wake)),
            budget_deadline: if P::ALLOW_BUDGET_YIELD {
                budget_deadline
            } else {
                None
            },
            input_preempt: if P::PREEMPT_ON_INPUT {
                input_preempt
            } else {
                None
            },
            quantum: P::DEFAULT_QUANTUM.max(1),
            dep_stack: SmallVec::new(),
            last_cml_chunk_nack: None,
            _marker: PhantomData,
        }
    }

    /// 便捷获取 0 字节 `Copy` 模块 witness（省去显式生命周期与泛型 turbofish）。
    #[inline]
    pub fn dsl(&self) -> CmlStrategyMod<'f, P, D, H, E, C>
    where
        E: Send + 'static,
    {
        CmlStrategyMod::NEW
    }

    #[inline]
    pub fn rev_lease(&self) -> &RevLease {
        &self.rev_lease
    }

    #[inline]
    pub fn flight(&self) -> &FlightScope {
        self.flight
    }

    /// 覆盖单拍派发量子上限（默认 `Immediate`/`Budgeted` 为无上限单波起飞，`CoalescedBg` 为 1）。
    #[inline]
    pub fn with_quantum(mut self, quantum: usize) -> Self {
        self.quantum = quantum.max(1);
        self
    }

    /// 最近一次 CML 仲裁中 `ChunkReady` 臂收到的 `with_nack` 原因（用于单测验证真实 CML 负确认）。
    #[inline]
    pub fn last_cml_chunk_nack(&self) -> Option<NackReason> {
        self.last_cml_chunk_nack
    }

    /// 暴露内部唤醒句柄，便于后台/外部测试触发唤醒。
    #[inline]
    pub fn wake_notifier(&self) -> Arc<dyn WakeNotifier> {
        Arc::clone(&self.wake) as Arc<dyn WakeNotifier>
    }

    #[inline]
    fn active_deps_snapshot(&self) -> SmallVec<[D; 4]> {
        self.dep_stack
            .iter()
            .flat_map(|f| f.iter().cloned())
            .collect()
    }

    #[inline]
    fn current_deps_valid(&self) -> bool {
        self.dep_stack
            .iter()
            .all(|f| f.iter().all(DepToken::is_valid))
    }

    #[inline]
    fn input_preempt_triggered(&self) -> bool {
        self.input_preempt
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// 顶层求值入口：
    /// 1. 绑定 `FlightScope` 唤醒目标并重置本帧活跃键集合；
    /// 2. Phase 1（Launch）：推进同步逻辑，令 `join` 下的叶子 `reify` 并发起飞；
    /// 3. Phase 2（CML Arbitrate）：经 [`neomacs_cml::EventSync`] 按严格优先级
    ///    `P0 UpstreamDirty ≻ P1 UserInput ≻ P2 ChunkDone ≻ P3 SyncBudget` 裁决；
    /// 4. Phase 3（Sweep）：非中止帧末自动 mark-and-sweep 取消离屏旧键，`Effect` 中止保留同 `rev` 完成缓存。
    pub fn eval<'a, T: 'a>(
        &mut self,
        expr: Expr<'a, CmlStrategyModReprFamily<'f, P, D, H, E, C>, T>,
    ) -> IncSignal<T, H, E>
    where
        Self: 'a,
        E: Send + 'static,
    {
        self.last_cml_chunk_nack = None;
        if !self.rev_lease.is_live() {
            return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
        }
        let wake_arc: Arc<dyn WakeNotifier> = Arc::clone(&self.wake) as Arc<dyn WakeNotifier>;
        self.flight.begin_eval(wake_arc);

        let sig = match (expr.into_repr().launch)(self) {
            LaunchState::Settled(done) => match &done.signal {
                IncSignal::Ready(_)
                    if !self.rev_lease.is_live() || !done.deps.iter().all(DepToken::is_valid) =>
                {
                    IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled))
                }
                _ => done.signal,
            },
            LaunchState::Pending(node) => self.arbitrate_pending(node),
        };

        match &sig {
            IncSignal::Ready(_) => {
                self.flight.finish_eval_settled(true);
            }
            IncSignal::Degraded { .. } => {
                self.flight.finish_eval_settled(false);
            }
            IncSignal::Abort(IncAbort::Effect(_)) => {
                // C9：兄弟未完在途已在短路时取消；保留本轮已完同 rev 短缓存供 Step 5 重试 O(1) 复用。
                self.flight.finish_eval_effect();
            }
            IncSignal::Abort(a) => {
                self.flight.finish_eval_abort(a.to_nack_reason());
            }
        }
        sig
    }

    fn arbitrate_pending<'a, T: 'a>(
        &mut self,
        node: Box<dyn PendingNode<'a, Self, D, H, E, Output = T> + 'a>,
    ) -> IncSignal<T, H, E>
    where
        Self: 'a,
    {
        let mut node_slot = Some(node);
        let quantum = self.quantum;
        let budget_deadline = self.budget_deadline;
        let preempt_on_input = P::PREEMPT_ON_INPUT && self.input_preempt.is_some();

        loop {
            let backend = ArbBackend {
                interp: self,
                node: &mut node_slot,
                quantum,
                finished: None,
                chunk_arm_nack: None,
            };

            let c = EventSyncMod::<ArbBackend<'_, '_, 'f, P, D, H, E, C, T>>::NEW;
            let arb_expr = c.choose([
                c.wrap(
                    c.base(EventPriority::Critical, ArbSource::UpstreamDirty),
                    |()| ArbChoice::UpstreamDirty,
                ),
                c.opt(preempt_on_input.then(|| {
                    c.wrap(
                        c.base(EventPriority::UserInput, ArbSource::InputPreempt),
                        |()| ArbChoice::InputPreempt,
                    )
                })),
                c.with_nack(
                    c.wrap(
                        c.base(EventPriority::SystemNotification, ArbSource::ChunkReady),
                        |()| ArbChoice::ChunkProgress,
                    ),
                    |b, reason| {
                        b.chunk_arm_nack = Some(reason);
                    },
                ),
                c.opt(budget_deadline.map(|dl| {
                    c.deadline(EventPriority::Timer, dl, ArbChoice::BudgetExpired)
                })),
            ]);

            let mut sync_runner = EventSync(backend);
            let choice = sync_runner.sync(arb_expr);
            let finished = sync_runner.0.finished.take();
            let chunk_nack = sync_runner.0.chunk_arm_nack;
            if chunk_nack.is_some() {
                self.last_cml_chunk_nack = chunk_nack;
            }

            match choice {
                Ok(ArbChoice::UpstreamDirty) | Ok(ArbChoice::InputPreempt) => {
                    if let Some(node) = node_slot.take() {
                        node.cancel(self, NackReason::Cancelled);
                    }
                    return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
                }
                Ok(ArbChoice::BudgetExpired) => {
                    // 帧预算到期（P3 胜出且未被 P0/P1 抢占）：
                    // 保留 FlightScope 在途作业不取消，沿树触发 reflect::on_pending 与张量积生成降级快照！
                    return if let Some(node) = node_slot.take() {
                        node.snapshot_degraded(self)
                    } else {
                        IncSignal::Degraded {
                            value: None,
                            in_flight: false,
                        }
                    };
                }
                Ok(ArbChoice::ChunkProgress) => {
                    if let Some(done) = finished {
                        let _ = node_slot.take();
                        if done.signal.is_ready()
                            && (!self.rev_lease.is_live()
                                || !done.deps.iter().all(DepToken::is_valid))
                        {
                            return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
                        }
                        return done.signal;
                    }
                }
                Err(_) => {
                    if let Some(node) = node_slot.take() {
                        node.cancel(self, NackReason::Unwound);
                    }
                    return IncSignal::Abort(IncAbort::Preempted(NackReason::Unwound));
                }
            }
        }
    }
}

impl<
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError + Send + 'static,
    C: ConcClock,
> IncInterpreter for CmlStrategyInterp<'f, P, D, H, E, C>
{
    type Mod = CmlStrategyMod<'f, P, D, H, E, C>;
}

// ============================================================================
// 4. `neomacs-cml` CmlBackend 适配器
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArbSource {
    UpstreamDirty,
    InputPreempt,
    ChunkReady,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArbChoice {
    UpstreamDirty,
    InputPreempt,
    ChunkProgress,
    BudgetExpired,
}

type BoxedConcPending<'a, 'f, P, D, H, E, C, T> =
    Box<dyn PendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E, Output = T> + 'a>;
type ConcLaunchFn<'a, 'f, P, D, H, E, C, T> = Box<
    dyn FnOnce(
            &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        ) -> LaunchState<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E, T>
        + 'a,
>;

struct ArbBackend<
    'a,
    'b,
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: 'a,
> {
    interp: &'b mut CmlStrategyInterp<'f, P, D, H, E, C>,
    node: &'b mut Option<BoxedConcPending<'a, 'f, P, D, H, E, C, T>>,
    quantum: usize,
    finished: Option<SettledState<D, H, E, T>>,
    chunk_arm_nack: Option<NackReason>,
}

impl<
    'a,
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: 'a,
> CmlBackend for ArbBackend<'a, '_, 'f, P, D, H, E, C, T>
{
    type Time = C::Time;
    type Source = ArbSource;
    type Payload = ();
    type Error = ();

    fn now(&mut self) -> Self::Time {
        self.interp.clock.now()
    }

    fn try_poll(&mut self, source: Self::Source, _now: Self::Time) -> Result<Option<()>, ()> {
        match source {
            ArbSource::UpstreamDirty => {
                let dirty = !self.interp.rev_lease.is_live()
                    || !self.interp.current_deps_valid()
                    || self.node.as_ref().is_some_and(|n| n.any_dep_invalid());
                Ok(dirty.then_some(()))
            }
            ArbSource::InputPreempt => Ok(self.interp.input_preempt_triggered().then_some(())),
            ArbSource::ChunkReady => {
                let Some(node) = self.node.as_mut() else {
                    return Ok(None);
                };
                self.interp.flight.drain_completions();
                let mut dispatch_budget = self.quantum;
                match node.poll_progress(self.interp, &mut dispatch_budget) {
                    ProgressOutcome::Idle => Ok(None),
                    ProgressOutcome::Progressed => Ok(Some(())),
                    ProgressOutcome::Finished(settled) => {
                        self.finished = Some(settled);
                        Ok(Some(()))
                    }
                }
            }
        }
    }

    fn wait_until(
        &mut self,
        min_deadline: Option<Self::Time>,
        _armed_sources: &[Self::Source],
    ) -> Result<WaitStatus, ()> {
        Ok(self.interp.clock.wait_until(min_deadline, &self.interp.wake))
    }
}

// ============================================================================
// 5. 两阶段并发语义域（仅 6 个紧凑 PendingNode：Map / Join / Bind / Memo / Reify / Reflect）
// ============================================================================

struct SettledState<D: DepToken, H, E, T> {
    signal: IncSignal<T, H, E>,
    deps: SmallVec<[D; 4]>,
}

enum LaunchState<'a, I: 'a, D: DepToken, H, E, T: 'a> {
    Settled(SettledState<D, H, E, T>),
    Pending(Box<dyn PendingNode<'a, I, D, H, E, Output = T> + 'a>),
}

enum ProgressOutcome<D: DepToken, H, E, T> {
    Idle,
    Progressed,
    Finished(SettledState<D, H, E, T>),
}

trait PendingNode<'a, I: 'a, D: DepToken, H, E> {
    type Output: 'a;

    fn poll_progress(
        &mut self,
        interp: &mut I,
        dispatch_budget: &mut usize,
    ) -> ProgressOutcome<D, H, E, Self::Output>;

    fn any_dep_invalid(&self) -> bool;

    /// 帧预算到期（`P3`）快照：保留 `FlightScope` 在途作业，触发沿途 `reflect::on_pending` 与张量积。
    fn snapshot_degraded(self: Box<Self>, interp: &mut I) -> IncSignal<Self::Output, H, E>;

    /// 硬中止或抢占取消（`P0`/`P1`/`Effect`）：取消在途作业并清理 `memo` 哨兵，绝不调用 `reflect::on_pending`。
    fn cancel(self: Box<Self>, interp: &mut I, reason: NackReason);
}

/// `CmlStrategyInterp` 的 Tagless Final `Repr` 表示。
pub struct ConcRepr<
    'a,
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: 'a,
> {
    launch: ConcLaunchFn<'a, 'f, P, D, H, E, C, T>,
}

// ---- (1) MapPendingNode（线性状态枚举，零 `.expect()`） ----

enum MapPendingState<'a, I: 'a, D: DepToken, H, E, A: 'a, F> {
    Running {
        inner: Box<dyn PendingNode<'a, I, D, H, E, Output = A> + 'a>,
        f: F,
    },
    Settled,
}

struct MapPendingNode<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, F> {
    state: MapPendingState<'a, I, D, H, E, A, F>,
    _marker: PhantomData<B>,
}

impl<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, F: FnOnce(A) -> B + 'a>
    PendingNode<'a, I, D, H, E> for MapPendingNode<'a, I, D, H, E, A, B, F>
{
    type Output = B;

    fn poll_progress(
        &mut self,
        interp: &mut I,
        dispatch_budget: &mut usize,
    ) -> ProgressOutcome<D, H, E, B> {
        let state = core::mem::replace(&mut self.state, MapPendingState::Settled);
        match state {
            MapPendingState::Running { mut inner, f } => {
                match inner.poll_progress(interp, dispatch_budget) {
                    ProgressOutcome::Idle => {
                        self.state = MapPendingState::Running { inner, f };
                        ProgressOutcome::Idle
                    }
                    ProgressOutcome::Progressed => {
                        self.state = MapPendingState::Running { inner, f };
                        ProgressOutcome::Progressed
                    }
                    ProgressOutcome::Finished(settled) => ProgressOutcome::Finished(SettledState {
                        signal: settled.signal.map(f),
                        deps: settled.deps,
                    }),
                }
            }
            MapPendingState::Settled => ProgressOutcome::Idle,
        }
    }

    fn any_dep_invalid(&self) -> bool {
        match &self.state {
            MapPendingState::Running { inner, .. } => inner.any_dep_invalid(),
            MapPendingState::Settled => false,
        }
    }

    fn snapshot_degraded(self: Box<Self>, interp: &mut I) -> IncSignal<B, H, E> {
        match self.state {
            MapPendingState::Running { inner, f } => inner.snapshot_degraded(interp).map(f),
            MapPendingState::Settled => IncSignal::Degraded {
                value: None,
                in_flight: false,
            },
        }
    }

    fn cancel(self: Box<Self>, interp: &mut I, reason: NackReason) {
        if let MapPendingState::Running { inner, .. } = self.state {
            inner.cancel(interp, reason);
        }
    }
}

// ---- (2) JoinPendingNode（并发起飞 + 同级按量子公平轮转 + 硬中止自动取消兄弟在途） ----

enum JoinSide<'a, I: 'a, D: DepToken, H, E, T: 'a> {
    Done(SettledState<D, H, E, T>),
    Pending(Box<dyn PendingNode<'a, I, D, H, E, Output = T> + 'a>),
    Empty,
}

impl<
    'a,
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: 'a,
> JoinSide<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E, T>
{
    fn any_dep_invalid(&self) -> bool {
        match self {
            Self::Done(s) => !s.deps.iter().all(DepToken::is_valid),
            Self::Pending(p) => p.any_dep_invalid(),
            Self::Empty => false,
        }
    }

    fn cancel(self, interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>, reason: NackReason) {
        if let Self::Pending(p) = self {
            p.cancel(interp, reason);
        }
    }

    fn into_signal_or_degraded(
        self,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
    ) -> IncSignal<T, H, E> {
        match self {
            Self::Done(s) => s.signal,
            Self::Pending(p) => p.snapshot_degraded(interp),
            Self::Empty => IncSignal::Degraded {
                value: None,
                in_flight: false,
            },
        }
    }
}

struct JoinPendingNode<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a> {
    left: JoinSide<'a, I, D, H, E, A>,
    right: JoinSide<'a, I, D, H, E, B>,
    next_turn_right: bool,
}

impl<
    'a,
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    A: 'a,
    B: 'a,
> PendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E>
    for JoinPendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E, A, B>
{
    type Output = (A, B);

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        dispatch_budget: &mut usize,
    ) -> ProgressOutcome<D, H, E, (A, B)> {
        let mut progressed = false;
        let order = if self.next_turn_right {
            [true, false]
        } else {
            [false, true]
        };
        self.next_turn_right = !self.next_turn_right;

        for poll_right in order {
            if !poll_right {
                if let JoinSide::Pending(node) = &mut self.left {
                    match node.poll_progress(interp, dispatch_budget) {
                        ProgressOutcome::Idle => {}
                        ProgressOutcome::Progressed => progressed = true,
                        ProgressOutcome::Finished(settled) => {
                            if let IncSignal::Abort(a) = settled.signal {
                                let reason = a.to_nack_reason();
                                let other = core::mem::replace(&mut self.right, JoinSide::Empty);
                                other.cancel(interp, reason);
                                self.left = JoinSide::Empty;
                                return ProgressOutcome::Finished(SettledState {
                                    signal: IncSignal::Abort(a),
                                    deps: settled.deps,
                                });
                            }
                            self.left = JoinSide::Done(settled);
                            progressed = true;
                        }
                    }
                }
            } else if let JoinSide::Pending(node) = &mut self.right {
                match node.poll_progress(interp, dispatch_budget) {
                    ProgressOutcome::Idle => {}
                    ProgressOutcome::Progressed => progressed = true,
                    ProgressOutcome::Finished(settled) => {
                        if let IncSignal::Abort(b) = settled.signal {
                            let reason = b.to_nack_reason();
                            let other = core::mem::replace(&mut self.left, JoinSide::Empty);
                            other.cancel(interp, reason);
                            self.right = JoinSide::Empty;
                            return ProgressOutcome::Finished(SettledState {
                                signal: IncSignal::Abort(b),
                                deps: settled.deps,
                            });
                        }
                        self.right = JoinSide::Done(settled);
                        progressed = true;
                    }
                }
            }
        }

        if matches!((&self.left, &self.right), (JoinSide::Done(_), JoinSide::Done(_))) {
            let JoinSide::Done(mut l) = core::mem::replace(&mut self.left, JoinSide::Empty) else {
                unreachable!()
            };
            let JoinSide::Done(r) = core::mem::replace(&mut self.right, JoinSide::Empty) else {
                unreachable!()
            };
            l.deps.extend(r.deps);
            return ProgressOutcome::Finished(SettledState {
                signal: l.signal.tensor_join(r.signal),
                deps: l.deps,
            });
        }

        if progressed {
            ProgressOutcome::Progressed
        } else {
            ProgressOutcome::Idle
        }
    }

    fn any_dep_invalid(&self) -> bool {
        self.left.any_dep_invalid() || self.right.any_dep_invalid()
    }

    fn snapshot_degraded(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
    ) -> IncSignal<(A, B), H, E> {
        let sl = self.left.into_signal_or_degraded(interp);
        let sr = self.right.into_signal_or_degraded(interp);
        sl.tensor_join(sr)
    }

    fn cancel(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        reason: NackReason,
    ) {
        self.right.cancel(interp, reason);
        self.left.cancel(interp, reason);
    }
}

// ---- (3) BindPendingNode（前缀依赖全程压栈传递给续延与后台 worker） ----

enum BindStage<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, F> {
    First {
        node: Box<dyn PendingNode<'a, I, D, H, E, Output = A> + 'a>,
        next: F,
    },
    Second {
        prefix_deps: SmallVec<[D; 4]>,
        degraded_in_flight: Option<bool>,
        node: Box<dyn PendingNode<'a, I, D, H, E, Output = B> + 'a>,
    },
    Empty,
}

struct BindPendingNode<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, F> {
    stage: BindStage<'a, I, D, H, E, A, B, F>,
}

impl<
    'a,
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    A: 'a,
    B: 'a,
    F: FnOnce(A) -> ConcRepr<'a, 'f, P, D, H, E, C, B> + 'a,
> PendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E>
    for BindPendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E, A, B, F>
{
    type Output = B;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        dispatch_budget: &mut usize,
    ) -> ProgressOutcome<D, H, E, B> {
        let stage = core::mem::replace(&mut self.stage, BindStage::Empty);
        match stage {
            BindStage::First { mut node, next } => {
                match node.poll_progress(interp, dispatch_budget) {
                    ProgressOutcome::Idle => {
                        self.stage = BindStage::First { node, next };
                        ProgressOutcome::Idle
                    }
                    ProgressOutcome::Progressed => {
                        self.stage = BindStage::First { node, next };
                        ProgressOutcome::Progressed
                    }
                    ProgressOutcome::Finished(mut first) => match first.signal {
                        IncSignal::Abort(a) => ProgressOutcome::Finished(SettledState {
                            signal: IncSignal::Abort(a),
                            deps: first.deps,
                        }),
                        IncSignal::Ready(v) => {
                            let pushed = !first.deps.is_empty();
                            if pushed {
                                interp.dep_stack.push(first.deps.clone());
                            }
                            let repr = next(v);
                            let launched = (repr.launch)(interp);
                            if pushed {
                                let _ = interp.dep_stack.pop();
                            }
                            match launched {
                                LaunchState::Settled(second) => {
                                    first.deps.extend(second.deps);
                                    ProgressOutcome::Finished(SettledState {
                                        signal: second.signal,
                                        deps: first.deps,
                                    })
                                }
                                LaunchState::Pending(second_node) => {
                                    self.stage = BindStage::Second {
                                        prefix_deps: first.deps,
                                        degraded_in_flight: None,
                                        node: second_node,
                                    };
                                    ProgressOutcome::Progressed
                                }
                            }
                        }
                        IncSignal::Degraded { value, in_flight } => match value {
                            Some(v) => {
                                let pushed = !first.deps.is_empty();
                                if pushed {
                                    interp.dep_stack.push(first.deps.clone());
                                }
                                let repr = next(v);
                                let launched = (repr.launch)(interp);
                                if pushed {
                                    let _ = interp.dep_stack.pop();
                                }
                                match launched {
                                    LaunchState::Settled(second) => {
                                        first.deps.extend(second.deps);
                                        ProgressOutcome::Finished(SettledState {
                                            signal: second.signal.taint_degraded(in_flight),
                                            deps: first.deps,
                                        })
                                    }
                                    LaunchState::Pending(second_node) => {
                                        self.stage = BindStage::Second {
                                            prefix_deps: first.deps,
                                            degraded_in_flight: Some(in_flight),
                                            node: second_node,
                                        };
                                        ProgressOutcome::Progressed
                                    }
                                }
                            }
                            None => ProgressOutcome::Finished(SettledState {
                                signal: IncSignal::Degraded {
                                    value: None,
                                    in_flight,
                                },
                                deps: first.deps,
                            }),
                        },
                    },
                }
            }
            BindStage::Second {
                mut prefix_deps,
                degraded_in_flight,
                mut node,
            } => {
                let pushed = !prefix_deps.is_empty();
                if pushed {
                    interp.dep_stack.push(prefix_deps.clone());
                }
                let res = node.poll_progress(interp, dispatch_budget);
                if pushed {
                    let _ = interp.dep_stack.pop();
                }
                match res {
                    ProgressOutcome::Idle => {
                        self.stage = BindStage::Second {
                            prefix_deps,
                            degraded_in_flight,
                            node,
                        };
                        ProgressOutcome::Idle
                    }
                    ProgressOutcome::Progressed => {
                        self.stage = BindStage::Second {
                            prefix_deps,
                            degraded_in_flight,
                            node,
                        };
                        ProgressOutcome::Progressed
                    }
                    ProgressOutcome::Finished(second) => {
                        prefix_deps.extend(second.deps);
                        let sig = match degraded_in_flight {
                            Some(f1) => second.signal.taint_degraded(f1),
                            None => second.signal,
                        };
                        ProgressOutcome::Finished(SettledState {
                            signal: sig,
                            deps: prefix_deps,
                        })
                    }
                }
            }
            BindStage::Empty => ProgressOutcome::Idle,
        }
    }

    fn any_dep_invalid(&self) -> bool {
        match &self.stage {
            BindStage::First { node, .. } => node.any_dep_invalid(),
            BindStage::Second {
                prefix_deps, node, ..
            } => !prefix_deps.iter().all(DepToken::is_valid) || node.any_dep_invalid(),
            BindStage::Empty => false,
        }
    }

    fn snapshot_degraded(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
    ) -> IncSignal<B, H, E> {
        match self.stage {
            BindStage::First { node, next } => match node.snapshot_degraded(interp) {
                IncSignal::Abort(a) => IncSignal::Abort(a),
                IncSignal::Ready(v) => {
                    let repr = next(v);
                    match (repr.launch)(interp) {
                        LaunchState::Settled(s) => s.signal,
                        LaunchState::Pending(p) => p.snapshot_degraded(interp),
                    }
                }
                IncSignal::Degraded { value, in_flight } => match value {
                    Some(v) => {
                        let repr = next(v);
                        let sig = match (repr.launch)(interp) {
                            LaunchState::Settled(s) => s.signal,
                            LaunchState::Pending(p) => p.snapshot_degraded(interp),
                        };
                        sig.taint_degraded(in_flight)
                    }
                    None => IncSignal::Degraded {
                        value: None,
                        in_flight,
                    },
                },
            },
            BindStage::Second {
                degraded_in_flight,
                node,
                ..
            } => {
                let sig = node.snapshot_degraded(interp);
                match degraded_in_flight {
                    Some(f1) => sig.taint_degraded(f1),
                    None => sig,
                }
            }
            BindStage::Empty => IncSignal::Degraded {
                value: None,
                in_flight: false,
            },
        }
    }

    fn cancel(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        reason: NackReason,
    ) {
        match self.stage {
            BindStage::First { node, .. } => node.cancel(interp, reason),
            BindStage::Second { node, .. } => node.cancel(interp, reason),
            BindStage::Empty => {}
        }
    }
}

/// 轻量包装：当前缀已同步结算、续延仍在途时，持续传承前缀依赖与降级标记（零多余闭包泛型）。
struct PrefixDepsPendingNode<'a, I: 'a, D: DepToken, H, E, B: 'a> {
    prefix_deps: SmallVec<[D; 4]>,
    degraded_in_flight: Option<bool>,
    node: Box<dyn PendingNode<'a, I, D, H, E, Output = B> + 'a>,
}

impl<
    'a,
    'f: 'a,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    B: 'a,
> PendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E>
    for PrefixDepsPendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E, B>
{
    type Output = B;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        dispatch_budget: &mut usize,
    ) -> ProgressOutcome<D, H, E, B> {
        let pushed = !self.prefix_deps.is_empty();
        if pushed {
            interp.dep_stack.push(self.prefix_deps.clone());
        }
        let res = self.node.poll_progress(interp, dispatch_budget);
        if pushed {
            let _ = interp.dep_stack.pop();
        }
        match res {
            ProgressOutcome::Idle => ProgressOutcome::Idle,
            ProgressOutcome::Progressed => ProgressOutcome::Progressed,
            ProgressOutcome::Finished(second) => {
                let mut deps = core::mem::take(&mut self.prefix_deps);
                deps.extend(second.deps);
                let sig = match self.degraded_in_flight {
                    Some(f1) => second.signal.taint_degraded(f1),
                    None => second.signal,
                };
                ProgressOutcome::Finished(SettledState { signal: sig, deps })
            }
        }
    }

    fn any_dep_invalid(&self) -> bool {
        !self.prefix_deps.iter().all(DepToken::is_valid) || self.node.any_dep_invalid()
    }

    fn snapshot_degraded(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
    ) -> IncSignal<B, H, E> {
        let sig = self.node.snapshot_degraded(interp);
        match self.degraded_in_flight {
            Some(f1) => sig.taint_degraded(f1),
            None => sig,
        }
    }

    fn cancel(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        reason: NackReason,
    ) {
        self.node.cancel(interp, reason);
    }
}

// ---- (4) MemoPendingNode（持有线性 ForceGuard：Drop 自动零拷贝还原 previous，零手动 leave_compute） ----

enum MemoPendingState<'a, I: 'a, D: DepToken, H, E, T: 'a, K: 'a> {
    Active {
        guard: ForceGuard<'a, T, D, K>,
        key_fn: fn(&T) -> Option<K>,
        recorded_prefix: SmallVec<[D; 4]>,
        inner: Box<dyn PendingNode<'a, I, D, H, E, Output = T> + 'a>,
    },
    Settled,
}

struct MemoPendingNode<'a, I: 'a, D: DepToken, H, E, T: 'a, K: 'a> {
    state: MemoPendingState<'a, I, D, H, E, T, K>,
}

impl<
    'a,
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: Clone + PartialEq + 'a,
    K: PartialEq + 'a,
> PendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E>
    for MemoPendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E, T, K>
{
    type Output = MemoVal<T>;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        dispatch_budget: &mut usize,
    ) -> ProgressOutcome<D, H, E, MemoVal<T>> {
        let state = core::mem::replace(&mut self.state, MemoPendingState::Settled);
        let MemoPendingState::Active {
            guard,
            key_fn,
            recorded_prefix,
            mut inner,
        } = state
        else {
            return ProgressOutcome::Idle;
        };

        interp.dep_stack.push(recorded_prefix);
        let res = inner.poll_progress(interp, dispatch_budget);
        let mut collected = interp.dep_stack.pop().unwrap_or_default();

        match res {
            ProgressOutcome::Idle => {
                self.state = MemoPendingState::Active {
                    guard,
                    key_fn,
                    recorded_prefix: collected,
                    inner,
                };
                ProgressOutcome::Idle
            }
            ProgressOutcome::Progressed => {
                self.state = MemoPendingState::Active {
                    guard,
                    key_fn,
                    recorded_prefix: collected,
                    inner,
                };
                ProgressOutcome::Progressed
            }
            ProgressOutcome::Finished(settled) => {
                collected.extend(settled.deps);
                match settled.signal {
                    IncSignal::Ready(new_val) => {
                        let new_key = key_fn(&new_val);
                        match guard.try_commit(collected, new_val, new_key) {
                            Ok((memo, committed_deps)) => {
                                if let Some(parent) = interp.dep_stack.last_mut() {
                                    parent.extend(committed_deps.iter().cloned());
                                }
                                ProgressOutcome::Finished(SettledState {
                                    signal: IncSignal::Ready(memo),
                                    deps: committed_deps,
                                })
                            }
                            Err(_) => ProgressOutcome::Finished(SettledState {
                                signal: IncSignal::Abort(IncAbort::Preempted(
                                    NackReason::Cancelled,
                                )),
                                deps: SmallVec::new(),
                            }),
                        }
                    }
                    IncSignal::Degraded { value, in_flight } => {
                        let (old_val, epoch) = guard.degrade();
                        let fallback = value.or(old_val);
                        ProgressOutcome::Finished(SettledState {
                            signal: IncSignal::Degraded {
                                value: fallback.map(|v| MemoVal {
                                    value: v,
                                    changed: false,
                                    epoch,
                                }),
                                in_flight,
                            },
                            deps: collected,
                        })
                    }
                    IncSignal::Abort(a) => {
                        guard.abort();
                        ProgressOutcome::Finished(SettledState {
                            signal: IncSignal::Abort(a),
                            deps: SmallVec::new(),
                        })
                    }
                }
            }
        }
    }

    fn any_dep_invalid(&self) -> bool {
        match &self.state {
            MemoPendingState::Active {
                recorded_prefix,
                inner,
                ..
            } => !recorded_prefix.iter().all(DepToken::is_valid) || inner.any_dep_invalid(),
            MemoPendingState::Settled => false,
        }
    }

    fn snapshot_degraded(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
    ) -> IncSignal<MemoVal<T>, H, E> {
        let MemoPendingState::Active { guard, inner, .. } = self.state else {
            return IncSignal::Degraded {
                value: None,
                in_flight: false,
            };
        };
        let (old_val, epoch) = guard.degrade();
        match inner.snapshot_degraded(interp) {
            IncSignal::Abort(a) => IncSignal::Abort(a),
            IncSignal::Degraded { value, in_flight } => {
                let fallback = value.or(old_val);
                IncSignal::Degraded {
                    value: fallback.map(|v| MemoVal {
                        value: v,
                        changed: false,
                        epoch,
                    }),
                    in_flight,
                }
            }
            IncSignal::Ready(v) => IncSignal::Degraded {
                value: Some(MemoVal {
                    value: v,
                    changed: false,
                    epoch,
                }),
                in_flight: false,
            },
        }
    }

    fn cancel(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        reason: NackReason,
    ) {
        if let MemoPendingState::Active { guard, inner, .. } = self.state {
            guard.abort();
            inner.cancel(interp, reason);
        }
    }
}

// ---- (5) ReifyPendingNode（~65 行极简单任务认领状态机，支持 quantum 公平派发） ----

enum ReifyState<W: WorkUnit, D: DepToken> {
    Queued {
        unit: W,
        deps: SmallVec<[D; 4]>,
    },
    InFlight {
        id: FlightTicketId,
        deps: SmallVec<[D; 4]>,
    },
    Done,
}

struct ReifyPendingNode<W: WorkUnit, D: DepToken> {
    state: ReifyState<W, D>,
}

impl<
    'a,
    'f: 'a,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError + Send + 'static,
    C: ConcClock + 'a,
    W: WorkUnit<Effect = H, Error = E> + 'a,
> PendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E> for ReifyPendingNode<W, D>
{
    type Output = W::Output;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        dispatch_budget: &mut usize,
    ) -> ProgressOutcome<D, H, E, W::Output> {
        let state = core::mem::replace(&mut self.state, ReifyState::Done);
        match state {
            ReifyState::Queued { unit, deps } => {
                if !deps.iter().all(DepToken::is_valid) {
                    return ProgressOutcome::Finished(SettledState {
                        signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                        deps: SmallVec::new(),
                    });
                }
                if *dispatch_budget == 0 {
                    self.state = ReifyState::Queued { unit, deps };
                    return ProgressOutcome::Idle;
                }
                *dispatch_budget = dispatch_budget.saturating_sub(1);
                let mut all_deps = interp.active_deps_snapshot();
                all_deps.extend(deps.iter().cloned());
                match interp
                    .flight
                    .submit_or_claim(unit, &all_deps, interp.executor.as_ref())
                {
                    SubmitOutcome::Ready(res) => ProgressOutcome::Finished(SettledState {
                        signal: match res {
                            Ok(v) => IncSignal::Ready(v),
                            Err(a) => IncSignal::Abort(a),
                        },
                        deps: SmallVec::new(),
                    }),
                    SubmitOutcome::InFlight { id, .. } => {
                        if let Some(res) = interp.flight.try_take_ready::<W::Output, H, E>(id) {
                            return ProgressOutcome::Finished(SettledState {
                                signal: match res {
                                    Ok(v) => IncSignal::Ready(v),
                                    Err(a) => IncSignal::Abort(a),
                                },
                                deps: SmallVec::new(),
                            });
                        }
                        self.state = ReifyState::InFlight { id, deps: all_deps };
                        ProgressOutcome::Progressed
                    }
                }
            }
            ReifyState::InFlight { id, deps } => {
                if !deps.iter().all(DepToken::is_valid) {
                    interp.flight.cancel_ticket(id, NackReason::Cancelled);
                    return ProgressOutcome::Finished(SettledState {
                        signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                        deps: SmallVec::new(),
                    });
                }
                if let Some(res) = interp.flight.try_take_ready::<W::Output, H, E>(id) {
                    ProgressOutcome::Finished(SettledState {
                        signal: match res {
                            Ok(v) => IncSignal::Ready(v),
                            Err(a) => IncSignal::Abort(a),
                        },
                        deps: SmallVec::new(),
                    })
                } else {
                    self.state = ReifyState::InFlight { id, deps };
                    ProgressOutcome::Idle
                }
            }
            ReifyState::Done => ProgressOutcome::Idle,
        }
    }

    fn any_dep_invalid(&self) -> bool {
        match &self.state {
            ReifyState::Queued { deps, .. } | ReifyState::InFlight { deps, .. } => {
                !deps.iter().all(DepToken::is_valid)
            }
            ReifyState::Done => false,
        }
    }

    fn snapshot_degraded(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
    ) -> IncSignal<W::Output, H, E> {
        match self.state {
            ReifyState::InFlight { id, .. } => {
                // 若恰好刚在通道就绪则顺手收割，否则保留在 FlightScope 中以 Degraded 返回。
                if let Some(res) = interp.flight.try_take_ready::<W::Output, H, E>(id) {
                    match res {
                        Ok(v) => IncSignal::Ready(v),
                        Err(a) => IncSignal::Abort(a),
                    }
                } else {
                    IncSignal::Degraded {
                        value: None,
                        in_flight: true,
                    }
                }
            }
            ReifyState::Queued { .. } => IncSignal::Degraded {
                value: None,
                in_flight: false,
            },
            ReifyState::Done => IncSignal::Degraded {
                value: None,
                in_flight: false,
            },
        }
    }

    fn cancel(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        reason: NackReason,
    ) {
        if let ReifyState::InFlight { id, .. } = self.state {
            interp.flight.cancel_ticket(id, reason);
        }
    }
}

// ---- (6) ReflectPendingNode（投机反思：收敛走 on_ready，超时走 on_pending 且强制保真 Degraded 通道） ----

enum ReflectStage<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, R, F> {
    Spec {
        node: Box<dyn PendingNode<'a, I, D, H, E, Output = A> + 'a>,
        on_ready: R,
        on_pending: F,
    },
    OnReady {
        prefix_deps: SmallVec<[D; 4]>,
        node: Box<dyn PendingNode<'a, I, D, H, E, Output = B> + 'a>,
    },
    OnPending {
        prefix_deps: SmallVec<[D; 4]>,
        parent_in_flight: bool,
        node: Box<dyn PendingNode<'a, I, D, H, E, Output = B> + 'a>,
    },
    Empty,
}

struct ReflectPendingNode<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, R, F> {
    stage: ReflectStage<'a, I, D, H, E, A, B, R, F>,
}

impl<
    'a,
    'f,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    A: 'a,
    B: 'a,
    R: FnOnce(A) -> ConcRepr<'a, 'f, P, D, H, E, C, B> + 'a,
    F: FnOnce(<P::PendingF as Family1>::Apply<A>) -> ConcRepr<'a, 'f, P, D, H, E, C, B> + 'a,
> PendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E>
    for ReflectPendingNode<'a, CmlStrategyInterp<'f, P, D, H, E, C>, D, H, E, A, B, R, F>
{
    type Output = B;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        dispatch_budget: &mut usize,
    ) -> ProgressOutcome<D, H, E, B> {
        let stage = core::mem::replace(&mut self.stage, ReflectStage::Empty);
        match stage {
            ReflectStage::Spec {
                mut node,
                on_ready,
                on_pending,
            } => match node.poll_progress(interp, dispatch_budget) {
                ProgressOutcome::Idle => {
                    self.stage = ReflectStage::Spec {
                        node,
                        on_ready,
                        on_pending,
                    };
                    ProgressOutcome::Idle
                }
                ProgressOutcome::Progressed => {
                    self.stage = ReflectStage::Spec {
                        node,
                        on_ready,
                        on_pending,
                    };
                    ProgressOutcome::Progressed
                }
                ProgressOutcome::Finished(mut first) => match first.signal {
                    IncSignal::Abort(a) => ProgressOutcome::Finished(SettledState {
                        signal: IncSignal::Abort(a),
                        deps: first.deps,
                    }),
                    IncSignal::Ready(v) => {
                        let pushed = !first.deps.is_empty();
                        if pushed {
                            interp.dep_stack.push(first.deps.clone());
                        }
                        let repr = on_ready(v);
                        let launched = (repr.launch)(interp);
                        if pushed {
                            let _ = interp.dep_stack.pop();
                        }
                        match launched {
                            LaunchState::Settled(second) => {
                                first.deps.extend(second.deps);
                                ProgressOutcome::Finished(SettledState {
                                    signal: second.signal,
                                    deps: first.deps,
                                })
                            }
                            LaunchState::Pending(second_node) => {
                                self.stage = ReflectStage::OnReady {
                                    prefix_deps: first.deps,
                                    node: second_node,
                                };
                                ProgressOutcome::Progressed
                            }
                        }
                    }
                    IncSignal::Degraded { in_flight, .. } => {
                        let Some(pending) = P::make_pending::<A>() else {
                            return ProgressOutcome::Finished(SettledState {
                                signal: IncSignal::Degraded {
                                    value: None,
                                    in_flight,
                                },
                                deps: first.deps,
                            });
                        };
                        let pushed = !first.deps.is_empty();
                        if pushed {
                            interp.dep_stack.push(first.deps.clone());
                        }
                        let repr = on_pending(pending);
                        let launched = (repr.launch)(interp);
                        if pushed {
                            let _ = interp.dep_stack.pop();
                        }
                        match launched {
                            LaunchState::Settled(second) => {
                                first.deps.extend(second.deps);
                                ProgressOutcome::Finished(SettledState {
                                    signal: second.signal.taint_degraded(in_flight),
                                    deps: first.deps,
                                })
                            }
                            LaunchState::Pending(second_node) => {
                                self.stage = ReflectStage::OnPending {
                                    prefix_deps: first.deps,
                                    parent_in_flight: in_flight,
                                    node: second_node,
                                };
                                ProgressOutcome::Progressed
                            }
                        }
                    }
                },
            },
            ReflectStage::OnReady {
                mut prefix_deps,
                mut node,
            } => {
                let pushed = !prefix_deps.is_empty();
                if pushed {
                    interp.dep_stack.push(prefix_deps.clone());
                }
                let res = node.poll_progress(interp, dispatch_budget);
                if pushed {
                    let _ = interp.dep_stack.pop();
                }
                match res {
                    ProgressOutcome::Idle => {
                        self.stage = ReflectStage::OnReady { prefix_deps, node };
                        ProgressOutcome::Idle
                    }
                    ProgressOutcome::Progressed => {
                        self.stage = ReflectStage::OnReady { prefix_deps, node };
                        ProgressOutcome::Progressed
                    }
                    ProgressOutcome::Finished(second) => {
                        prefix_deps.extend(second.deps);
                        ProgressOutcome::Finished(SettledState {
                            signal: second.signal,
                            deps: prefix_deps,
                        })
                    }
                }
            }
            ReflectStage::OnPending {
                mut prefix_deps,
                parent_in_flight,
                mut node,
            } => {
                let pushed = !prefix_deps.is_empty();
                if pushed {
                    interp.dep_stack.push(prefix_deps.clone());
                }
                let res = node.poll_progress(interp, dispatch_budget);
                if pushed {
                    let _ = interp.dep_stack.pop();
                }
                match res {
                    ProgressOutcome::Idle => {
                        self.stage = ReflectStage::OnPending {
                            prefix_deps,
                            parent_in_flight,
                            node,
                        };
                        ProgressOutcome::Idle
                    }
                    ProgressOutcome::Progressed => {
                        self.stage = ReflectStage::OnPending {
                            prefix_deps,
                            parent_in_flight,
                            node,
                        };
                        ProgressOutcome::Progressed
                    }
                    ProgressOutcome::Finished(second) => {
                        prefix_deps.extend(second.deps);
                        ProgressOutcome::Finished(SettledState {
                            signal: second.signal.taint_degraded(parent_in_flight),
                            deps: prefix_deps,
                        })
                    }
                }
            }
            ReflectStage::Empty => ProgressOutcome::Idle,
        }
    }

    fn any_dep_invalid(&self) -> bool {
        match &self.stage {
            ReflectStage::Spec { node, .. } => node.any_dep_invalid(),
            ReflectStage::OnReady {
                prefix_deps, node, ..
            }
            | ReflectStage::OnPending {
                prefix_deps, node, ..
            } => !prefix_deps.iter().all(DepToken::is_valid) || node.any_dep_invalid(),
            ReflectStage::Empty => false,
        }
    }

    fn snapshot_degraded(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
    ) -> IncSignal<B, H, E> {
        match self.stage {
            ReflectStage::Spec {
                node,
                on_ready,
                on_pending,
            } => match node.snapshot_degraded(interp) {
                IncSignal::Abort(a) => IncSignal::Abort(a),
                IncSignal::Ready(v) => {
                    let repr = on_ready(v);
                    match (repr.launch)(interp) {
                        LaunchState::Settled(s) => s.signal,
                        LaunchState::Pending(p) => p.snapshot_degraded(interp),
                    }
                }
                IncSignal::Degraded { in_flight, .. } => {
                    // 预算耗尽进入 on_pending(pending) “看情况”，但强制保持 Degraded 通道绝不洗白为 Ready！
                    let Some(pending) = P::make_pending::<A>() else {
                        return IncSignal::Degraded {
                            value: None,
                            in_flight,
                        };
                    };
                    let repr = on_pending(pending);
                    let pend_sig = match (repr.launch)(interp) {
                        LaunchState::Settled(s) => s.signal,
                        LaunchState::Pending(p) => p.snapshot_degraded(interp),
                    };
                    pend_sig.taint_degraded(in_flight)
                }
            },
            ReflectStage::OnReady { node, .. } => node.snapshot_degraded(interp),
            ReflectStage::OnPending {
                parent_in_flight,
                node,
                ..
            } => node.snapshot_degraded(interp).taint_degraded(parent_in_flight),
            ReflectStage::Empty => IncSignal::Degraded {
                value: None,
                in_flight: false,
            },
        }
    }

    fn cancel(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<'f, P, D, H, E, C>,
        reason: NackReason,
    ) {
        match self.stage {
            ReflectStage::Spec { node, .. } => node.cancel(interp, reason),
            ReflectStage::OnReady { node, .. } | ReflectStage::OnPending { node, .. } => {
                node.cancel(interp, reason)
            }
            ReflectStage::Empty => {}
        }
    }
}

// ============================================================================
// 6. CmlStrategyMod（0 字节 ZST ML 模块，一次性实现 Core / Inc / Reflect 三层 10 原语）
// ============================================================================

module! {
    /// 并发策略解释器家族的 0 字节 `Copy` ZST 模块 witness。
    pub module CmlStrategyMod<
        'f,
        P: ConcPolicy,
        D: DepToken,
        H: Clone + Send + Sync + 'static,
        E: FromCycleError + Send + 'static,
        C: ConcClock,
    > : ReflectAlgebra {
        type Repr<'a, T: 'a> = ConcRepr<'a, 'f, P, D, H, E, C, T>;
        type Error = E;
        type Dep = D;
        type Effect = H;
        type PendingF = P::PendingF;

        fn pure<'a, T: 'a>(self, value: T) -> Expr<'a, Self::ReprF, T> {
            Expr(ConcRepr {
                launch: Box::new(move |_| {
                    LaunchState::Settled(SettledState {
                        signal: IncSignal::Ready(value),
                        deps: SmallVec::new(),
                    })
                }),
            })
        }

        fn join<'a, A: 'a, B: 'a>(
            self,
            left: Expr<'a, Self::ReprF, A>,
            right: Expr<'a, Self::ReprF, B>,
        ) -> Expr<'a, Self::ReprF, (A, B)> {
            let left = left.into_repr();
            let right = right.into_repr();
            Expr(ConcRepr {
                launch: Box::new(move |interp| {
                    let l = match (left.launch)(interp) {
                        LaunchState::Settled(SettledState {
                            signal: IncSignal::Abort(a),
                            deps,
                        }) => {
                            return LaunchState::Settled(SettledState {
                                signal: IncSignal::Abort(a),
                                deps,
                            });
                        }
                        other => other,
                    };
                    let r = (right.launch)(interp);
                    match (l, r) {
                        (LaunchState::Settled(mut ls), LaunchState::Settled(rs)) => {
                            ls.deps.extend(rs.deps);
                            LaunchState::Settled(SettledState {
                                signal: ls.signal.tensor_join(rs.signal),
                                deps: ls.deps,
                            })
                        }
                        (LaunchState::Pending(lp), LaunchState::Settled(rs)) => {
                            if let IncSignal::Abort(b) = rs.signal {
                                lp.cancel(interp, b.to_nack_reason());
                                return LaunchState::Settled(SettledState {
                                    signal: IncSignal::Abort(b),
                                    deps: rs.deps,
                                });
                            }
                            LaunchState::Pending(Box::new(JoinPendingNode {
                                left: JoinSide::Pending(lp),
                                right: JoinSide::Done(rs),
                                next_turn_right: false,
                            }))
                        }
                        (LaunchState::Settled(ls), LaunchState::Pending(rp)) => {
                            LaunchState::Pending(Box::new(JoinPendingNode {
                                left: JoinSide::Done(ls),
                                right: JoinSide::Pending(rp),
                                next_turn_right: false,
                            }))
                        }
                        (LaunchState::Pending(lp), LaunchState::Pending(rp)) => {
                            LaunchState::Pending(Box::new(JoinPendingNode {
                                left: JoinSide::Pending(lp),
                                right: JoinSide::Pending(rp),
                                next_turn_right: false,
                            }))
                        }
                    }
                }),
            })
        }

        fn map<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            f: impl FnOnce(A) -> B + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let this = this.into_repr();
            Expr(ConcRepr {
                launch: Box::new(move |interp| match (this.launch)(interp) {
                    LaunchState::Settled(s) => LaunchState::Settled(SettledState {
                        signal: s.signal.map(f),
                        deps: s.deps,
                    }),
                    LaunchState::Pending(inner) => {
                        LaunchState::Pending(Box::new(MapPendingNode {
                            state: MapPendingState::Running { inner, f },
                            _marker: PhantomData,
                        }))
                    }
                }),
            })
        }

        fn bind<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            next: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let this = this.into_repr();
            let next_raw = move |a: A| next(a).into_repr();
            Expr(ConcRepr {
                launch: Box::new(move |interp| match (this.launch)(interp) {
                    LaunchState::Settled(mut first) => match first.signal {
                        IncSignal::Abort(a) => LaunchState::Settled(SettledState {
                            signal: IncSignal::Abort(a),
                            deps: first.deps,
                        }),
                        IncSignal::Ready(v) => {
                            let pushed = !first.deps.is_empty();
                            if pushed {
                                interp.dep_stack.push(first.deps.clone());
                            }
                            let repr = next_raw(v);
                            let launched = (repr.launch)(interp);
                            if pushed {
                                let _ = interp.dep_stack.pop();
                            }
                            match launched {
                                LaunchState::Settled(second) => {
                                    first.deps.extend(second.deps);
                                    LaunchState::Settled(SettledState {
                                        signal: second.signal,
                                        deps: first.deps,
                                    })
                                }
                                LaunchState::Pending(second_node) => {
                                    LaunchState::Pending(Box::new(PrefixDepsPendingNode {
                                        prefix_deps: first.deps,
                                        degraded_in_flight: None,
                                        node: second_node,
                                    }))
                                }
                            }
                        }
                        IncSignal::Degraded { value, in_flight } => match value {
                            Some(v) => {
                                let pushed = !first.deps.is_empty();
                                if pushed {
                                    interp.dep_stack.push(first.deps.clone());
                                }
                                let repr = next_raw(v);
                                let launched = (repr.launch)(interp);
                                if pushed {
                                    let _ = interp.dep_stack.pop();
                                }
                                match launched {
                                    LaunchState::Settled(second) => {
                                        first.deps.extend(second.deps);
                                        LaunchState::Settled(SettledState {
                                            signal: second.signal.taint_degraded(in_flight),
                                            deps: first.deps,
                                        })
                                    }
                                    LaunchState::Pending(second_node) => {
                                        LaunchState::Pending(Box::new(PrefixDepsPendingNode {
                                            prefix_deps: first.deps,
                                            degraded_in_flight: Some(in_flight),
                                            node: second_node,
                                        }))
                                    }
                                }
                            }
                            None => LaunchState::Settled(SettledState {
                                signal: IncSignal::Degraded {
                                    value: None,
                                    in_flight,
                                },
                                deps: first.deps,
                            }),
                        },
                    },
                    LaunchState::Pending(node) => LaunchState::Pending(Box::new(BindPendingNode {
                        stage: BindStage::First {
                            node,
                            next: next_raw,
                        },
                    })),
                }),
            })
        }

        fn ifte<'a, A: 'a, B: 'a>(
            self,
            test: Expr<'a, Self::ReprF, Option<A>>,
            on_some: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
            on_none: impl FnOnce() -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            if P::FAST_PATH_ONLY {
                // 紧预算仅快路径特化：快路径返 None 时拒绝进入慢路径，直接返回 Degraded 交外层 SWR 兜底！
                self.bind(test, move |opt| match opt {
                    Some(x) => on_some(x),
                    None => Expr(ConcRepr {
                        launch: Box::new(move |_| {
                            LaunchState::Settled(SettledState {
                                signal: IncSignal::Degraded {
                                    value: None,
                                    in_flight: false,
                                },
                                deps: SmallVec::new(),
                            })
                        }),
                    }),
                })
            } else {
                self.bind(test, move |opt| match opt {
                    Some(x) => on_some(x),
                    None => on_none(),
                })
            }
        }

        fn track<'a, T: 'a>(
            self,
            dep: Self::Dep,
            read: impl FnOnce() -> T + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(ConcRepr {
                launch: Box::new(move |interp| {
                    if !dep.is_valid() {
                        return LaunchState::Settled(SettledState {
                            signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                            deps: SmallVec::new(),
                        });
                    }
                    if let Some(frame) = interp.dep_stack.last_mut() {
                        frame.push(dep.clone());
                    }
                    let val = read();
                    let mut deps = SmallVec::new();
                    deps.push(dep);
                    LaunchState::Settled(SettledState {
                        signal: IncSignal::Ready(val),
                        deps,
                    })
                }),
            })
        }

        fn memo<'a, T: 'a, K: 'a>(
            self,
            slot: &'a mut IncSlot<T, Self::Dep, K>,
            key_fn: fn(&T) -> Option<K>,
            make_compute: impl FnOnce() -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, MemoVal<T>>
        where
            T: Clone + PartialEq,
            K: PartialEq,
        {
            Expr(ConcRepr {
                launch: Box::new(move |interp| {
                    let guard = match slot.begin_force(&interp.rev_lease) {
                        ForceEntry::Green { value, epoch, deps } => {
                            let mut out_deps = SmallVec::new();
                            for d in deps {
                                out_deps.push(d.clone());
                            }
                            return LaunchState::Settled(SettledState {
                                signal: IncSignal::Ready(MemoVal {
                                    value: value.clone(),
                                    changed: false,
                                    epoch,
                                }),
                                deps: out_deps,
                            });
                        }
                        ForceEntry::Cycle => {
                            return LaunchState::Settled(SettledState {
                                signal: IncSignal::Abort(IncAbort::Backend(E::cycle_detected())),
                                deps: SmallVec::new(),
                            });
                        }
                        ForceEntry::Force(guard) => guard,
                    };

                    interp.dep_stack.push(SmallVec::new());
                    let body_repr = make_compute().into_repr();
                    let launched = (body_repr.launch)(interp);
                    let mut recorded = interp.dep_stack.pop().unwrap_or_default();

                    match launched {
                        LaunchState::Settled(out) => {
                            recorded.extend(out.deps);
                            match out.signal {
                                IncSignal::Ready(new_val) => {
                                    let new_key = key_fn(&new_val);
                                    match guard.try_commit(recorded, new_val, new_key) {
                                        Ok((memo, committed_deps)) => {
                                            if let Some(parent) = interp.dep_stack.last_mut() {
                                                parent.extend(committed_deps.iter().cloned());
                                            }
                                            LaunchState::Settled(SettledState {
                                                signal: IncSignal::Ready(memo),
                                                deps: committed_deps,
                                            })
                                        }
                                        Err(_) => LaunchState::Settled(SettledState {
                                            signal: IncSignal::Abort(IncAbort::Preempted(
                                                NackReason::Cancelled,
                                            )),
                                            deps: SmallVec::new(),
                                        }),
                                    }
                                }
                                IncSignal::Degraded { value, in_flight } => {
                                    let (old_val, epoch) = guard.degrade();
                                    let fallback = value.or(old_val);
                                    LaunchState::Settled(SettledState {
                                        signal: IncSignal::Degraded {
                                            value: fallback.map(|v| MemoVal {
                                                value: v,
                                                changed: false,
                                                epoch,
                                            }),
                                            in_flight,
                                        },
                                        deps: recorded,
                                    })
                                }
                                IncSignal::Abort(a) => {
                                    guard.abort();
                                    LaunchState::Settled(SettledState {
                                        signal: IncSignal::Abort(a),
                                        deps: SmallVec::new(),
                                    })
                                }
                            }
                        }
                        LaunchState::Pending(inner) => {
                            LaunchState::Pending(Box::new(MemoPendingNode {
                                state: MemoPendingState::Active {
                                    guard,
                                    key_fn,
                                    recorded_prefix: recorded,
                                    inner,
                                },
                            }))
                        }
                    }
                }),
            })
        }

        fn effect<'a, T: 'a>(self, eff: Self::Effect) -> Expr<'a, Self::ReprF, T> {
            Expr(ConcRepr {
                launch: Box::new(move |_| {
                    LaunchState::Settled(SettledState {
                        signal: IncSignal::Abort(IncAbort::Effect(eff)),
                        deps: SmallVec::new(),
                    })
                }),
            })
        }

        fn reify<'a, W: 'a>(self, unit: W) -> Expr<'a, Self::ReprF, W::Output>
        where
            W: WorkUnit<Effect = Self::Effect, Error = Self::Error>,
        {
            Expr(ConcRepr {
                launch: Box::new(move |interp| {
                    let active_deps = interp.active_deps_snapshot();
                    if !active_deps.iter().all(DepToken::is_valid) {
                        return LaunchState::Settled(SettledState {
                            signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                            deps: SmallVec::new(),
                        });
                    }

                    // 有限量子策略（如 CoalescedBg quantum=1）：若既无完成缓存又未在途，先入队等待公平轮转派发！
                    if interp.quantum < usize::MAX {
                        let already_ready_or_in_flight = unit.work_key().is_some_and(|k| {
                            interp.flight.has_completed_cached(&k)
                                || interp.flight.is_in_flight(&k)
                        });
                        if !already_ready_or_in_flight {
                            return LaunchState::Pending(Box::new(ReifyPendingNode {
                                state: ReifyState::Queued {
                                    unit,
                                    deps: active_deps,
                                },
                            }));
                        }
                    }

                    match interp
                        .flight
                        .submit_or_claim(unit, &active_deps, interp.executor.as_ref())
                    {
                        SubmitOutcome::Ready(res) => LaunchState::Settled(SettledState {
                            signal: match res {
                                Ok(v) => IncSignal::Ready(v),
                                Err(a) => IncSignal::Abort(a),
                            },
                            deps: SmallVec::new(),
                        }),
                        SubmitOutcome::InFlight { id, .. } => {
                            if let Some(res) = interp.flight.try_take_ready::<W::Output, H, E>(id) {
                                return LaunchState::Settled(SettledState {
                                    signal: match res {
                                        Ok(v) => IncSignal::Ready(v),
                                        Err(a) => IncSignal::Abort(a),
                                    },
                                    deps: SmallVec::new(),
                                });
                            }
                            LaunchState::Pending(Box::new(ReifyPendingNode::<W, D> {
                                state: ReifyState::InFlight {
                                    id,
                                    deps: active_deps,
                                },
                            }))
                        }
                    }
                }),
            })
        }

        fn reflect<'a, This: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            on_ready: impl FnOnce(This) -> Expr<'a, Self::ReprF, B> + 'a,
            on_pending: impl FnOnce(Self::Pending<This>) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let this = this.into_repr();
            let on_ready_raw = move |v: This| on_ready(v).into_repr();
            let on_pending_raw = move |p: <P::PendingF as Family1>::Apply<This>| on_pending(p).into_repr();
            Expr(ConcRepr {
                launch: Box::new(move |interp| match (this.launch)(interp) {
                    LaunchState::Settled(mut first) => match first.signal {
                        IncSignal::Abort(a) => LaunchState::Settled(SettledState {
                            signal: IncSignal::Abort(a),
                            deps: first.deps,
                        }),
                        IncSignal::Ready(v) => {
                            let pushed = !first.deps.is_empty();
                            if pushed {
                                interp.dep_stack.push(first.deps.clone());
                            }
                            let repr = on_ready_raw(v);
                            let launched = (repr.launch)(interp);
                            if pushed {
                                let _ = interp.dep_stack.pop();
                            }
                            match launched {
                                LaunchState::Settled(second) => {
                                    first.deps.extend(second.deps);
                                    LaunchState::Settled(SettledState {
                                        signal: second.signal,
                                        deps: first.deps,
                                    })
                                }
                                LaunchState::Pending(second_node) => {
                                    LaunchState::Pending(Box::new(PrefixDepsPendingNode {
                                        prefix_deps: first.deps,
                                        degraded_in_flight: None,
                                        node: second_node,
                                    }))
                                }
                            }
                        }
                        IncSignal::Degraded { in_flight, .. } => {
                            let Some(pending) = P::make_pending::<This>() else {
                                return LaunchState::Settled(SettledState {
                                    signal: IncSignal::Degraded {
                                        value: None,
                                        in_flight,
                                    },
                                    deps: first.deps,
                                });
                            };
                            let pushed = !first.deps.is_empty();
                            if pushed {
                                interp.dep_stack.push(first.deps.clone());
                            }
                            let repr = on_pending_raw(pending);
                            let launched = (repr.launch)(interp);
                            if pushed {
                                let _ = interp.dep_stack.pop();
                            }
                            match launched {
                                LaunchState::Settled(second) => {
                                    first.deps.extend(second.deps);
                                    LaunchState::Settled(SettledState {
                                        signal: second.signal.taint_degraded(in_flight),
                                        deps: first.deps,
                                    })
                                }
                                LaunchState::Pending(second_node) => {
                                    LaunchState::Pending(Box::new(PrefixDepsPendingNode {
                                        prefix_deps: first.deps,
                                        degraded_in_flight: Some(in_flight),
                                        node: second_node,
                                    }))
                                }
                            }
                        }
                    },
                    LaunchState::Pending(node) => {
                        LaunchState::Pending(Box::new(ReflectPendingNode {
                            stage: ReflectStage::Spec {
                                node,
                                on_ready: on_ready_raw,
                                on_pending: on_pending_raw,
                            },
                        }))
                    }
                }),
            })
        }
    }
}
