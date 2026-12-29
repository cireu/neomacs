//! 基于 `neomacs-cml` 优先级仲裁引擎的三大并发/调度解释器：
//! - [`ImmediateInterp`]：强同步（无放弃 deadline），直接接管 `ParkSlot` 在途块，绝不双发；
//! - [`BudgetedFrameInterp`]：帧预算（如 1ms）试等；`join` 先令两侧并发起飞并共享同一截止时刻，
//!   超时后保留在途块并以半物化 Rope 返回 `Degraded`；
//! - [`CoalescedBgInterp`]：`P1 UserInput` 抢占立即 `Cancelled` 让核，并对 `join` 下多视图按块量子公平轮转派发。

use crate::algebra::{CoreAlgebra, IncAlgebra, StepAlgebra};
use crate::contracts::{
    CompositeCancelCheck, DepToken, FromCycleError, IncAbort, IncSignal, NackReason, StabilizeRev,
    WakeNotifier,
};
use crate::slot::{IncSlot, MemoVal};
use crate::step::{
    ChunkExecutor, FocusPlan, FocusView, LocalStep, LocalStepResult, ParkInFlightView, ParkSlot,
};
use core::fmt;
use core::marker::PhantomData;
use neomacs_cml::{
    Cml, CmlBackend, CmlDerivedOps, CmlExprExt, CmlInterpreter, CmlOps, EventPriority, EventSync,
    SourceOps, WaitStatus,
};
use neomacs_tagless::{Expr, TaglessBase};
use smallvec::SmallVec;
use std::collections::VecDeque;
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
            let rem = deadline.saturating_duration_since(now).min(Duration::from_millis(5));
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
    /// 是否允许帧预算到期时以 `Degraded` 让渡并保留 `ParkSlot` 在途块。
    const ALLOW_BUDGET_YIELD: bool;
    /// 是否启用 `P1 UserInput` 外部输入抢占（命中后立刻 `Cancelled` 取消低优预热）。
    const PREEMPT_ON_INPUT: bool;
    /// 单拍每子树派发块量子上限（`usize::MAX` 表示全并发起飞，`1` 表示严格按块量子公平轮转）。
    const DEFAULT_QUANTUM: usize;
}

/// 强同步即时策略（`(window-end)` / `(posn-at-point)`）：无放弃 deadline，直接接管在途块。
pub struct ImmediatePolicy;
impl ConcPolicy for ImmediatePolicy {
    const ALLOW_BUDGET_YIELD: bool = false;
    const PREEMPT_ON_INPUT: bool = false;
    const DEFAULT_QUANTUM: usize = usize::MAX;
}

/// 交互帧预算策略（如 1ms）：`join` 两侧并发起飞并共享截止时刻，超预算返半物化 `Degraded`。
pub struct BudgetedFramePolicy;
impl ConcPolicy for BudgetedFramePolicy {
    const ALLOW_BUDGET_YIELD: bool = true;
    const PREEMPT_ON_INPUT: bool = false;
    const DEFAULT_QUANTUM: usize = usize::MAX;
}

/// 离屏/合帧后台预热策略：`P1` 输入抢占立即让核，对多窗 `join` 按块量子公平轮转防队头阻塞。
pub struct CoalescedBgPolicy;
impl ConcPolicy for CoalescedBgPolicy {
    const ALLOW_BUDGET_YIELD: bool = true;
    const PREEMPT_ON_INPUT: bool = true;
    const DEFAULT_QUANTUM: usize = 1;
}

/// 强同步解释器（无超时放弃）。
pub type ImmediateInterp<D, H, E, C = SystemClock> =
    CmlStrategyInterp<ImmediatePolicy, D, H, E, C>;
/// 帧预算降级解释器（如 1ms）。
pub type BudgetedFrameInterp<D, H, E, C = SystemClock> =
    CmlStrategyInterp<BudgetedFramePolicy, D, H, E, C>;
/// 合帧/离屏后台预热解释器（带 `P1` 输入抢占与按块量子公平派发）。
pub type CoalescedBgInterp<D, H, E, C = SystemClock> =
    CmlStrategyInterp<CoalescedBgPolicy, D, H, E, C>;

// ============================================================================
// 3. 统一 CML 并发策略解释器内核
// ============================================================================

/// 并发策略解释器实例（状态托管在外侧 `WindowManager`，本对象按次 `eval` 创建）。
pub struct CmlStrategyInterp<
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock = SystemClock,
> {
    rev: StabilizeRev,
    executor: Arc<dyn ChunkExecutor>,
    clock: Arc<C>,
    wake: Arc<CondvarWakeNotifier>,
    budget_deadline: Option<C::Time>,
    input_preempt: Option<Arc<AtomicBool>>,
    quantum: usize,
    dep_stack: SmallVec<[SmallVec<[D; 4]>; 4]>,
    last_cml_chunk_nack: Option<NackReason>,
    _marker: PhantomData<(P, H, E)>,
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, C: ConcClock>
    CmlStrategyInterp<ImmediatePolicy, D, H, E, C>
{
    pub fn new(
        rev: StabilizeRev,
        executor: Arc<dyn ChunkExecutor>,
        clock: Arc<C>,
        external_wake: Option<Arc<dyn WakeNotifier>>,
    ) -> Self {
        Self::build(rev, executor, clock, external_wake, None, None)
    }
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, C: ConcClock>
    CmlStrategyInterp<BudgetedFramePolicy, D, H, E, C>
{
    pub fn new(
        rev: StabilizeRev,
        budget_deadline: C::Time,
        executor: Arc<dyn ChunkExecutor>,
        clock: Arc<C>,
        external_wake: Option<Arc<dyn WakeNotifier>>,
    ) -> Self {
        Self::build(
            rev,
            executor,
            clock,
            external_wake,
            Some(budget_deadline),
            None,
        )
    }
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, C: ConcClock>
    CmlStrategyInterp<CoalescedBgPolicy, D, H, E, C>
{
    pub fn new(
        rev: StabilizeRev,
        coalesce_deadline: Option<C::Time>,
        input_preempt: Arc<AtomicBool>,
        executor: Arc<dyn ChunkExecutor>,
        clock: Arc<C>,
        external_wake: Option<Arc<dyn WakeNotifier>>,
    ) -> Self {
        Self::build(
            rev,
            executor,
            clock,
            external_wake,
            coalesce_deadline,
            Some(input_preempt),
        )
    }
}

impl<
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
> CmlStrategyInterp<P, D, H, E, C>
{
    fn build(
        rev: StabilizeRev,
        executor: Arc<dyn ChunkExecutor>,
        clock: Arc<C>,
        external_wake: Option<Arc<dyn WakeNotifier>>,
        budget_deadline: Option<C::Time>,
        input_preempt: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            rev,
            executor,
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

    #[inline]
    pub fn rev(&self) -> StabilizeRev {
        self.rev
    }

    /// 覆盖单拍每子树派发块量子（默认 `Immediate`/`Budgeted` 为无上限并发，`CoalescedBg` 为 1）。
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
    fn abort_nack_reason(abort: &IncAbort<H, E>) -> NackReason {
        match abort {
            IncAbort::Preempted(r) => *r,
            IncAbort::NeedHostEffect(_) | IncAbort::Rejected => NackReason::LostChoice,
            IncAbort::Backend(_) => NackReason::Unwound,
        }
    }

    fn run_rollbacks_lifo(&mut self, mut rollbacks: Vec<ConcRollback<'_, Self>>, reason: NackReason) {
        while let Some(cb) = rollbacks.pop() {
            cb(self, reason);
        }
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
    /// 1. Phase 1（Launch）：推进纯计算与外层 `plan_focus`，令 `join` 两侧独立块并发起飞；
    /// 2. Phase 2（CML Arbitrate）：若存在在途块，经 [`neomacs_cml::EventSync`] 按严格优先级
    ///    `P0 UpstreamDirty ≻ P1 UserInput ≻ P2 ChunkDone ≻ P3 SyncBudget` 裁决直至收敛、降级或抢占！
    pub fn eval<'a, T: 'a>(&mut self, expr: Expr<'a, Self, T>) -> IncSignal<T, H, E>
    where
        Self: 'a,
    {
        self.last_cml_chunk_nack = None;
        match (expr.into_repr().launch)(self) {
            LaunchState::Settled(mut done) => match &done.signal {
                IncSignal::Abort(a) => {
                    let reason = Self::abort_nack_reason(a);
                    let rbs = core::mem::take(&mut done.rollbacks);
                    self.run_rollbacks_lifo(rbs, reason);
                    done.signal
                }
                IncSignal::Ready(_) => {
                    if !done.deps.iter().all(DepToken::is_valid) {
                        let rbs = core::mem::take(&mut done.rollbacks);
                        self.run_rollbacks_lifo(rbs, NackReason::Cancelled);
                        return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
                    }
                    done.signal
                }
                IncSignal::Degraded { .. } => done.signal,
            },
            LaunchState::Pending(mut node) => self.arbitrate_pending(&mut node),
        }
    }

    fn arbitrate_pending<'a, T: 'a>(
        &mut self,
        node_slot: &mut Option<Box<dyn PendingNode<'a, Self, D, H, E, Output = T> + 'a>>,
    ) -> IncSignal<T, H, E>
    where
        Self: 'a,
    {
        let quantum = self.quantum;
        let budget_deadline = self.budget_deadline;
        let preempt_on_input = P::PREEMPT_ON_INPUT && self.input_preempt.is_some();

        loop {
            let backend = ArbBackend {
                interp: self,
                node: node_slot,
                quantum,
                finished: None,
                chunk_arm_nack: None,
            };

            let c = Cml::<EventSync<ArbBackend<'_, '_, P, D, H, E, C, T>>>::NEW;
            let arb_expr = c.choose([
                c.base(EventPriority::Critical, ArbSource::UpstreamDirty)
                    .wrap(|()| ArbChoice::UpstreamDirty),
                c.opt(preempt_on_input.then(|| {
                    c.base(EventPriority::UserInput, ArbSource::InputPreempt)
                        .wrap(|()| ArbChoice::InputPreempt)
                })),
                c.base(EventPriority::SystemNotification, ArbSource::ChunkReady)
                    .wrap(|()| ArbChoice::ChunkProgress)
                    .with_nack(|b, reason| {
                        b.chunk_arm_nack = Some(reason);
                    }),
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
                Ok(ArbChoice::UpstreamDirty) => {
                    if let Some(node) = node_slot.take() {
                        node.cancel_and_rollback(self, NackReason::Cancelled);
                    }
                    return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
                }
                Ok(ArbChoice::InputPreempt) => {
                    if let Some(node) = node_slot.take() {
                        node.cancel_and_rollback(self, NackReason::Cancelled);
                    }
                    return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
                }
                Ok(ArbChoice::BudgetExpired) => {
                    // 帧预算到期（P3 胜出且未被 P0/P1 抢占）：
                    // 绝不取消 ParkSlot 在途块，直接提取当前半物化视图以 Degraded 返回！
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
                    if let Some(mut done) = finished {
                        // 收敛后清掉节点句柄（已结算完毕）。
                        let _ = node_slot.take();
                        match &done.signal {
                            IncSignal::Abort(a) => {
                                let reason = Self::abort_nack_reason(a);
                                let rbs = core::mem::take(&mut done.rollbacks);
                                self.run_rollbacks_lifo(rbs, reason);
                                return done.signal;
                            }
                            IncSignal::Ready(_) => {
                                if !done.deps.iter().all(DepToken::is_valid) {
                                    let rbs = core::mem::take(&mut done.rollbacks);
                                    self.run_rollbacks_lifo(rbs, NackReason::Cancelled);
                                    return IncSignal::Abort(IncAbort::Preempted(
                                        NackReason::Cancelled,
                                    ));
                                }
                                return done.signal;
                            }
                            IncSignal::Degraded { .. } => return done.signal,
                        }
                    }
                    // 本拍取得局部进展（合并了部分块或新派发了一量子块），回到 CML 下一轮仲裁。
                }
                Err(_) => {
                    if let Some(node) = node_slot.take() {
                        node.cancel_and_rollback(self, NackReason::Unwound);
                    }
                    return IncSignal::Abort(IncAbort::Preempted(NackReason::Unwound));
                }
            }
        }
    }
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

type BoxedConcPending<'a, P, D, H, E, C, T> =
    Box<dyn PendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, Output = T> + 'a>;
type ConcSettled<'a, P, D, H, E, C, T> =
    SettledState<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, T>;
type ConcLaunchFn<'a, P, D, H, E, C, T> = Box<
    dyn FnOnce(
            &mut CmlStrategyInterp<P, D, H, E, C>,
        ) -> LaunchState<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, T>
        + 'a,
>;

struct ArbBackend<
    'a,
    'b,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: 'a,
> {
    interp: &'b mut CmlStrategyInterp<P, D, H, E, C>,
    node: &'b mut Option<BoxedConcPending<'a, P, D, H, E, C, T>>,
    quantum: usize,
    finished: Option<ConcSettled<'a, P, D, H, E, C, T>>,
    chunk_arm_nack: Option<NackReason>,
}

impl<
    'a,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: 'a,
> CmlBackend for ArbBackend<'a, '_, P, D, H, E, C, T>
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
                let dirty = !self.interp.current_deps_valid()
                    || self.node.as_ref().is_some_and(|n| n.any_dep_invalid());
                Ok(dirty.then_some(()))
            }
            ArbSource::InputPreempt => Ok(self.interp.input_preempt_triggered().then_some(())),
            ArbSource::ChunkReady => {
                let Some(node) = self.node.as_mut() else {
                    return Ok(None);
                };
                match node.poll_progress(self.interp, self.quantum) {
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
// 5. 两阶段并发语义域（LaunchState + PendingNode 组合树）
// ============================================================================

type ConcRollback<'a, I> = Box<dyn FnOnce(&mut I, NackReason) + 'a>;

struct SettledState<'a, I: 'a, D: DepToken, H, E, T: 'a> {
    signal: IncSignal<T, H, E>,
    deps: SmallVec<[D; 4]>,
    rollbacks: Vec<ConcRollback<'a, I>>,
}

enum LaunchState<'a, I: 'a, D: DepToken, H, E, T: 'a> {
    Settled(SettledState<'a, I, D, H, E, T>),
    Pending(Option<Box<dyn PendingNode<'a, I, D, H, E, Output = T> + 'a>>),
}

enum ProgressOutcome<'a, I: 'a, D: DepToken, H, E, T: 'a> {
    Idle,
    Progressed,
    Finished(SettledState<'a, I, D, H, E, T>),
}

trait PendingNode<'a, I: 'a, D: DepToken, H, E> {
    type Output: 'a;

    fn poll_progress(
        &mut self,
        interp: &mut I,
        quantum: usize,
    ) -> ProgressOutcome<'a, I, D, H, E, Self::Output>;

    fn any_dep_invalid(&self) -> bool;

    fn snapshot_degraded(self: Box<Self>, interp: &mut I) -> IncSignal<Self::Output, H, E>;

    fn cancel_and_rollback(self: Box<Self>, interp: &mut I, reason: NackReason);
}

/// `CmlStrategyInterp` 的 Tagless Final `Repr` 表示。
pub struct ConcRepr<
    'a,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: 'a,
> {
    launch: ConcLaunchFn<'a, P, D, H, E, C, T>,
}

impl<
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
> TaglessBase for CmlStrategyInterp<P, D, H, E, C>
{
    type Repr<'a, T: 'a>
        = ConcRepr<'a, P, D, H, E, C, T>
    where
        Self: 'a;
}

// ---- MapPendingNode ----

struct MapPendingNode<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, F> {
    inner: Box<dyn PendingNode<'a, I, D, H, E, Output = A> + 'a>,
    f: Option<F>,
    _marker: PhantomData<B>,
}

impl<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, F: FnOnce(A) -> B + 'a>
    PendingNode<'a, I, D, H, E> for MapPendingNode<'a, I, D, H, E, A, B, F>
{
    type Output = B;

    fn poll_progress(
        &mut self,
        interp: &mut I,
        quantum: usize,
    ) -> ProgressOutcome<'a, I, D, H, E, B> {
        match self.inner.poll_progress(interp, quantum) {
            ProgressOutcome::Idle => ProgressOutcome::Idle,
            ProgressOutcome::Progressed => ProgressOutcome::Progressed,
            ProgressOutcome::Finished(settled) => {
                let f = self.f.take().expect("map closure invoked once");
                ProgressOutcome::Finished(SettledState {
                    signal: settled.signal.map(f),
                    deps: settled.deps,
                    rollbacks: settled.rollbacks,
                })
            }
        }
    }

    fn any_dep_invalid(&self) -> bool {
        self.inner.any_dep_invalid()
    }

    fn snapshot_degraded(mut self: Box<Self>, interp: &mut I) -> IncSignal<B, H, E> {
        let f = self.f.take().expect("map closure invoked once");
        self.inner.snapshot_degraded(interp).map(f)
    }

    fn cancel_and_rollback(self: Box<Self>, interp: &mut I, reason: NackReason) {
        self.inner.cancel_and_rollback(interp, reason);
    }
}

// ---- RollbackPendingNode ----

struct RollbackPendingNode<'a, I: 'a, D: DepToken, H, E, T: 'a> {
    inner: Box<dyn PendingNode<'a, I, D, H, E, Output = T> + 'a>,
    on_rollback: Option<ConcRollback<'a, I>>,
}

impl<
    'a,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: 'a,
> PendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E>
    for RollbackPendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, T>
{
    type Output = T;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        quantum: usize,
    ) -> ProgressOutcome<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, T> {
        match self.inner.poll_progress(interp, quantum) {
            ProgressOutcome::Idle => ProgressOutcome::Idle,
            ProgressOutcome::Progressed => ProgressOutcome::Progressed,
            ProgressOutcome::Finished(mut settled) => {
                if let IncSignal::Abort(a) = &settled.signal {
                    let reason = CmlStrategyInterp::<P, D, H, E, C>::abort_nack_reason(a);
                    let rbs = core::mem::take(&mut settled.rollbacks);
                    interp.run_rollbacks_lifo(rbs, reason);
                    if let Some(cb) = self.on_rollback.take() {
                        cb(interp, reason);
                    }
                    return ProgressOutcome::Finished(settled);
                }
                if let Some(cb) = self.on_rollback.take() {
                    settled.rollbacks.insert(0, cb);
                }
                ProgressOutcome::Finished(settled)
            }
        }
    }

    fn any_dep_invalid(&self) -> bool {
        self.inner.any_dep_invalid()
    }

    fn snapshot_degraded(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
    ) -> IncSignal<T, H, E> {
        // 非中止 Degraded 不触发回滚钩子。
        self.inner.snapshot_degraded(interp)
    }

    fn cancel_and_rollback(
        mut self: Box<Self>,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        reason: NackReason,
    ) {
        // 严格 LIFO：先撤内层再撤外层。
        self.inner.cancel_and_rollback(interp, reason);
        if let Some(cb) = self.on_rollback.take() {
            cb(interp, reason);
        }
    }
}

// ---- JoinPendingNode（并发起飞 + 同级按量子公平轮转 + 硬中止自动撤回兄弟臂） ----

enum JoinSide<'a, I: 'a, D: DepToken, H, E, T: 'a> {
    Done(SettledState<'a, I, D, H, E, T>),
    Pending(Box<dyn PendingNode<'a, I, D, H, E, Output = T> + 'a>),
    Empty,
}

impl<
    'a,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: 'a,
> JoinSide<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, T>
{
    fn any_dep_invalid(&self) -> bool {
        match self {
            Self::Done(s) => !s.deps.iter().all(DepToken::is_valid),
            Self::Pending(p) => p.any_dep_invalid(),
            Self::Empty => false,
        }
    }

    fn cancel_and_rollback(
        self,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        reason: NackReason,
    ) {
        match self {
            Self::Done(s) => interp.run_rollbacks_lifo(s.rollbacks, reason),
            Self::Pending(p) => p.cancel_and_rollback(interp, reason),
            Self::Empty => {}
        }
    }

    fn into_signal_or_degraded(
        self,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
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
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    A: 'a,
    B: 'a,
> PendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E>
    for JoinPendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, A, B>
{
    type Output = (A, B);

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        quantum: usize,
    ) -> ProgressOutcome<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, (A, B)> {
        let mut progressed = false;
        // 交替轮转顺序，确保同优先级多臂在有限量子下绝不出现队头阻塞。
        let order = if self.next_turn_right {
            [true, false]
        } else {
            [false, true]
        };
        self.next_turn_right = !self.next_turn_right;

        for poll_right in order {
            if !poll_right {
                if let JoinSide::Pending(node) = &mut self.left {
                    match node.poll_progress(interp, quantum) {
                        ProgressOutcome::Idle => {}
                        ProgressOutcome::Progressed => progressed = true,
                        ProgressOutcome::Finished(settled) => {
                            if let IncSignal::Abort(a) = settled.signal {
                                let reason =
                                    CmlStrategyInterp::<P, D, H, E, C>::abort_nack_reason(&a);
                                interp.run_rollbacks_lifo(settled.rollbacks, reason);
                                let other = core::mem::replace(&mut self.right, JoinSide::Empty);
                                other.cancel_and_rollback(interp, reason);
                                self.left = JoinSide::Empty;
                                return ProgressOutcome::Finished(SettledState {
                                    signal: IncSignal::Abort(a),
                                    deps: settled.deps,
                                    rollbacks: Vec::new(),
                                });
                            }
                            self.left = JoinSide::Done(settled);
                            progressed = true;
                        }
                    }
                }
            } else if let JoinSide::Pending(node) = &mut self.right {
                match node.poll_progress(interp, quantum) {
                    ProgressOutcome::Idle => {}
                    ProgressOutcome::Progressed => progressed = true,
                    ProgressOutcome::Finished(settled) => {
                        if let IncSignal::Abort(b) = settled.signal {
                            let reason = CmlStrategyInterp::<P, D, H, E, C>::abort_nack_reason(&b);
                            interp.run_rollbacks_lifo(settled.rollbacks, reason);
                            let other = core::mem::replace(&mut self.left, JoinSide::Empty);
                            other.cancel_and_rollback(interp, reason);
                            self.right = JoinSide::Empty;
                            return ProgressOutcome::Finished(SettledState {
                                signal: IncSignal::Abort(b),
                                deps: settled.deps,
                                rollbacks: Vec::new(),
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
            l.rollbacks.extend(r.rollbacks);
            return ProgressOutcome::Finished(SettledState {
                signal: l.signal.tensor_join(r.signal),
                deps: l.deps,
                rollbacks: l.rollbacks,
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
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
    ) -> IncSignal<(A, B), H, E> {
        let sl = self.left.into_signal_or_degraded(interp);
        let sr = self.right.into_signal_or_degraded(interp);
        sl.tensor_join(sr)
    }

    fn cancel_and_rollback(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        reason: NackReason,
    ) {
        self.right.cancel_and_rollback(interp, reason);
        self.left.cancel_and_rollback(interp, reason);
    }
}

// ---- BindPendingNode ----

enum BindStage<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, F> {
    First {
        node: Box<dyn PendingNode<'a, I, D, H, E, Output = A> + 'a>,
        next: F,
    },
    Second {
        prefix_deps: SmallVec<[D; 4]>,
        prefix_rollbacks: Vec<ConcRollback<'a, I>>,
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
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    A: 'a,
    B: 'a,
    F: FnOnce(A) -> ConcRepr<'a, P, D, H, E, C, B> + 'a,
> PendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E>
    for BindPendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, A, B, F>
{
    type Output = B;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        quantum: usize,
    ) -> ProgressOutcome<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, B> {
        let stage = core::mem::replace(&mut self.stage, BindStage::Empty);
        match stage {
            BindStage::First { mut node, next } => match node.poll_progress(interp, quantum) {
                ProgressOutcome::Idle => {
                    self.stage = BindStage::First { node, next };
                    ProgressOutcome::Idle
                }
                ProgressOutcome::Progressed => {
                    self.stage = BindStage::First { node, next };
                    ProgressOutcome::Progressed
                }
                ProgressOutcome::Finished(first) => match first.signal {
                    IncSignal::Abort(a) => ProgressOutcome::Finished(SettledState {
                        signal: IncSignal::Abort(a),
                        deps: first.deps,
                        rollbacks: first.rollbacks,
                    }),
                    IncSignal::Ready(v) => {
                        let repr = next(v);
                        match (repr.launch)(interp) {
                            LaunchState::Settled(mut second) => {
                                if let IncSignal::Abort(a) = &second.signal {
                                    let reason =
                                        CmlStrategyInterp::<P, D, H, E, C>::abort_nack_reason(a);
                                    let rbs2 = core::mem::take(&mut second.rollbacks);
                                    interp.run_rollbacks_lifo(rbs2, reason);
                                    interp.run_rollbacks_lifo(first.rollbacks, reason);
                                    return ProgressOutcome::Finished(SettledState {
                                        signal: second.signal,
                                        deps: first.deps,
                                        rollbacks: Vec::new(),
                                    });
                                }
                                let mut deps = first.deps;
                                deps.extend(second.deps);
                                let mut rbs = first.rollbacks;
                                rbs.extend(second.rollbacks);
                                ProgressOutcome::Finished(SettledState {
                                    signal: second.signal,
                                    deps,
                                    rollbacks: rbs,
                                })
                            }
                            LaunchState::Pending(Some(second_node)) => {
                                self.stage = BindStage::Second {
                                    prefix_deps: first.deps,
                                    prefix_rollbacks: first.rollbacks,
                                    degraded_in_flight: None,
                                    node: second_node,
                                };
                                ProgressOutcome::Progressed
                            }
                            LaunchState::Pending(None) => unreachable!(),
                        }
                    }
                    IncSignal::Degraded { value, in_flight } => match value {
                        Some(v) => {
                            let repr = next(v);
                            match (repr.launch)(interp) {
                                LaunchState::Settled(second) => {
                                    let mut deps = first.deps;
                                    deps.extend(second.deps);
                                    let mut rbs = first.rollbacks;
                                    rbs.extend(second.rollbacks);
                                    let sig = match second.signal {
                                        IncSignal::Ready(b) => IncSignal::Degraded {
                                            value: Some(b),
                                            in_flight,
                                        },
                                        IncSignal::Degraded {
                                            value: b,
                                            in_flight: f2,
                                        } => IncSignal::Degraded {
                                            value: b,
                                            in_flight: in_flight || f2,
                                        },
                                        IncSignal::Abort(a) => {
                                            let reason = CmlStrategyInterp::<P, D, H, E, C>::abort_nack_reason(&a);
                                            interp.run_rollbacks_lifo(rbs, reason);
                                            return ProgressOutcome::Finished(SettledState {
                                                signal: IncSignal::Abort(a),
                                                deps,
                                                rollbacks: Vec::new(),
                                            });
                                        }
                                    };
                                    ProgressOutcome::Finished(SettledState {
                                        signal: sig,
                                        deps,
                                        rollbacks: rbs,
                                    })
                                }
                                LaunchState::Pending(Some(second_node)) => {
                                    self.stage = BindStage::Second {
                                        prefix_deps: first.deps,
                                        prefix_rollbacks: first.rollbacks,
                                        degraded_in_flight: Some(in_flight),
                                        node: second_node,
                                    };
                                    ProgressOutcome::Progressed
                                }
                                LaunchState::Pending(None) => unreachable!(),
                            }
                        }
                        None => ProgressOutcome::Finished(SettledState {
                            signal: IncSignal::Degraded {
                                value: None,
                                in_flight,
                            },
                            deps: first.deps,
                            rollbacks: first.rollbacks,
                        }),
                    },
                },
            },
            BindStage::Second {
                mut prefix_deps,
                mut prefix_rollbacks,
                degraded_in_flight,
                mut node,
            } => match node.poll_progress(interp, quantum) {
                ProgressOutcome::Idle => {
                    self.stage = BindStage::Second {
                        prefix_deps,
                        prefix_rollbacks,
                        degraded_in_flight,
                        node,
                    };
                    ProgressOutcome::Idle
                }
                ProgressOutcome::Progressed => {
                    self.stage = BindStage::Second {
                        prefix_deps,
                        prefix_rollbacks,
                        degraded_in_flight,
                        node,
                    };
                    ProgressOutcome::Progressed
                }
                ProgressOutcome::Finished(mut second) => {
                    if let IncSignal::Abort(a) = &second.signal {
                        let reason = CmlStrategyInterp::<P, D, H, E, C>::abort_nack_reason(a);
                        let rbs2 = core::mem::take(&mut second.rollbacks);
                        interp.run_rollbacks_lifo(rbs2, reason);
                        interp.run_rollbacks_lifo(prefix_rollbacks, reason);
                        return ProgressOutcome::Finished(SettledState {
                            signal: second.signal,
                            deps: prefix_deps,
                            rollbacks: Vec::new(),
                        });
                    }
                    prefix_deps.extend(second.deps);
                    prefix_rollbacks.extend(second.rollbacks);
                    let signal = match degraded_in_flight {
                        None => second.signal,
                        Some(f1) => match second.signal {
                            IncSignal::Ready(b) => IncSignal::Degraded {
                                value: Some(b),
                                in_flight: f1,
                            },
                            IncSignal::Degraded {
                                value: b,
                                in_flight: f2,
                            } => IncSignal::Degraded {
                                value: b,
                                in_flight: f1 || f2,
                            },
                            IncSignal::Abort(a) => IncSignal::Abort(a),
                        },
                    };
                    ProgressOutcome::Finished(SettledState {
                        signal,
                        deps: prefix_deps,
                        rollbacks: prefix_rollbacks,
                    })
                }
            },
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
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
    ) -> IncSignal<B, H, E> {
        match self.stage {
            BindStage::First { node, .. } => {
                let sig = node.snapshot_degraded(interp);
                let in_flight = matches!(sig, IncSignal::Degraded { in_flight: true, .. });
                IncSignal::Degraded {
                    value: None,
                    in_flight,
                }
            }
            BindStage::Second {
                node,
                degraded_in_flight,
                ..
            } => {
                let sig = node.snapshot_degraded(interp);
                match (degraded_in_flight, sig) {
                    (Some(f1), IncSignal::Degraded { value, in_flight }) => IncSignal::Degraded {
                        value,
                        in_flight: f1 || in_flight,
                    },
                    (_, other) => other,
                }
            }
            BindStage::Empty => IncSignal::Degraded {
                value: None,
                in_flight: false,
            },
        }
    }

    fn cancel_and_rollback(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        reason: NackReason,
    ) {
        match self.stage {
            BindStage::First { node, .. } => node.cancel_and_rollback(interp, reason),
            BindStage::Second {
                prefix_rollbacks,
                node,
                ..
            } => {
                node.cancel_and_rollback(interp, reason);
                interp.run_rollbacks_lifo(prefix_rollbacks, reason);
            }
            BindStage::Empty => {}
        }
    }
}

// ---- IftePendingNode ----

enum IfteStage<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, FHit, FFb> {
    Cond {
        node: Box<dyn PendingNode<'a, I, D, H, E, Output = A> + 'a>,
        on_hit: FHit,
        fallback: FFb,
    },
    Branch {
        prefix_deps: SmallVec<[D; 4]>,
        prefix_rollbacks: Vec<ConcRollback<'a, I>>,
        node: Box<dyn PendingNode<'a, I, D, H, E, Output = B> + 'a>,
    },
    Empty,
}

struct IftePendingNode<'a, I: 'a, D: DepToken, H, E, A: 'a, B: 'a, FHit, FFb> {
    stage: IfteStage<'a, I, D, H, E, A, B, FHit, FFb>,
}

impl<
    'a,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    A: 'a,
    B: 'a,
    FHit: FnOnce(A) -> ConcRepr<'a, P, D, H, E, C, B> + 'a,
    FFb: FnOnce() -> ConcRepr<'a, P, D, H, E, C, B> + 'a,
> PendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E>
    for IftePendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, A, B, FHit, FFb>
{
    type Output = B;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        quantum: usize,
    ) -> ProgressOutcome<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, B> {
        let stage = core::mem::replace(&mut self.stage, IfteStage::Empty);
        match stage {
            IfteStage::Cond {
                mut node,
                on_hit,
                fallback,
            } => match node.poll_progress(interp, quantum) {
                ProgressOutcome::Idle => {
                    self.stage = IfteStage::Cond {
                        node,
                        on_hit,
                        fallback,
                    };
                    ProgressOutcome::Idle
                }
                ProgressOutcome::Progressed => {
                    self.stage = IfteStage::Cond {
                        node,
                        on_hit,
                        fallback,
                    };
                    ProgressOutcome::Progressed
                }
                ProgressOutcome::Finished(cond) => match cond.signal {
                    IncSignal::Abort(IncAbort::Rejected) => {
                        interp.run_rollbacks_lifo(cond.rollbacks, NackReason::LostChoice);
                        let fb = fallback();
                        match (fb.launch)(interp) {
                            LaunchState::Settled(s) => ProgressOutcome::Finished(s),
                            LaunchState::Pending(Some(fb_node)) => {
                                self.stage = IfteStage::Branch {
                                    prefix_deps: SmallVec::new(),
                                    prefix_rollbacks: Vec::new(),
                                    node: fb_node,
                                };
                                ProgressOutcome::Progressed
                            }
                            LaunchState::Pending(None) => unreachable!(),
                        }
                    }
                    IncSignal::Abort(hard) => ProgressOutcome::Finished(SettledState {
                        signal: IncSignal::Abort(hard),
                        deps: cond.deps,
                        rollbacks: cond.rollbacks,
                    }),
                    IncSignal::Ready(v) => {
                        let hit = on_hit(v);
                        match (hit.launch)(interp) {
                            LaunchState::Settled(mut out) => {
                                if let IncSignal::Abort(a) = &out.signal {
                                    let reason =
                                        CmlStrategyInterp::<P, D, H, E, C>::abort_nack_reason(a);
                                    let rbs = core::mem::take(&mut out.rollbacks);
                                    interp.run_rollbacks_lifo(rbs, reason);
                                    interp.run_rollbacks_lifo(cond.rollbacks, reason);
                                    return ProgressOutcome::Finished(SettledState {
                                        signal: out.signal,
                                        deps: cond.deps,
                                        rollbacks: Vec::new(),
                                    });
                                }
                                let mut deps = cond.deps;
                                deps.extend(out.deps);
                                let mut rbs = cond.rollbacks;
                                rbs.extend(out.rollbacks);
                                ProgressOutcome::Finished(SettledState {
                                    signal: out.signal,
                                    deps,
                                    rollbacks: rbs,
                                })
                            }
                            LaunchState::Pending(Some(hit_node)) => {
                                self.stage = IfteStage::Branch {
                                    prefix_deps: cond.deps,
                                    prefix_rollbacks: cond.rollbacks,
                                    node: hit_node,
                                };
                                ProgressOutcome::Progressed
                            }
                            LaunchState::Pending(None) => unreachable!(),
                        }
                    }
                    IncSignal::Degraded { value, in_flight } => match value {
                        Some(v) => {
                            let hit = on_hit(v);
                            match (hit.launch)(interp) {
                                LaunchState::Settled(out) => ProgressOutcome::Finished(SettledState {
                                    signal: match out.signal {
                                        IncSignal::Ready(b) => IncSignal::Degraded {
                                            value: Some(b),
                                            in_flight,
                                        },
                                        other => other,
                                    },
                                    deps: cond.deps,
                                    rollbacks: cond.rollbacks,
                                }),
                                LaunchState::Pending(Some(hit_node)) => {
                                    self.stage = IfteStage::Branch {
                                        prefix_deps: cond.deps,
                                        prefix_rollbacks: cond.rollbacks,
                                        node: hit_node,
                                    };
                                    ProgressOutcome::Progressed
                                }
                                LaunchState::Pending(None) => unreachable!(),
                            }
                        }
                        None => ProgressOutcome::Finished(SettledState {
                            signal: IncSignal::Degraded {
                                value: None,
                                in_flight,
                            },
                            deps: cond.deps,
                            rollbacks: cond.rollbacks,
                        }),
                    },
                },
            },
            IfteStage::Branch {
                mut prefix_deps,
                mut prefix_rollbacks,
                mut node,
            } => match node.poll_progress(interp, quantum) {
                ProgressOutcome::Idle => {
                    self.stage = IfteStage::Branch {
                        prefix_deps,
                        prefix_rollbacks,
                        node,
                    };
                    ProgressOutcome::Idle
                }
                ProgressOutcome::Progressed => {
                    self.stage = IfteStage::Branch {
                        prefix_deps,
                        prefix_rollbacks,
                        node,
                    };
                    ProgressOutcome::Progressed
                }
                ProgressOutcome::Finished(mut out) => {
                    if let IncSignal::Abort(a) = &out.signal {
                        let reason = CmlStrategyInterp::<P, D, H, E, C>::abort_nack_reason(a);
                        let rbs = core::mem::take(&mut out.rollbacks);
                        interp.run_rollbacks_lifo(rbs, reason);
                        interp.run_rollbacks_lifo(prefix_rollbacks, reason);
                        return ProgressOutcome::Finished(SettledState {
                            signal: out.signal,
                            deps: prefix_deps,
                            rollbacks: Vec::new(),
                        });
                    }
                    prefix_deps.extend(out.deps);
                    prefix_rollbacks.extend(out.rollbacks);
                    ProgressOutcome::Finished(SettledState {
                        signal: out.signal,
                        deps: prefix_deps,
                        rollbacks: prefix_rollbacks,
                    })
                }
            },
            IfteStage::Empty => ProgressOutcome::Idle,
        }
    }

    fn any_dep_invalid(&self) -> bool {
        match &self.stage {
            IfteStage::Cond { node, .. } => node.any_dep_invalid(),
            IfteStage::Branch {
                prefix_deps, node, ..
            } => !prefix_deps.iter().all(DepToken::is_valid) || node.any_dep_invalid(),
            IfteStage::Empty => false,
        }
    }

    fn snapshot_degraded(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
    ) -> IncSignal<B, H, E> {
        match self.stage {
            IfteStage::Cond { node, .. } => {
                let sig = node.snapshot_degraded(interp);
                let in_flight = matches!(sig, IncSignal::Degraded { in_flight: true, .. });
                IncSignal::Degraded {
                    value: None,
                    in_flight,
                }
            }
            IfteStage::Branch { node, .. } => node.snapshot_degraded(interp),
            IfteStage::Empty => IncSignal::Degraded {
                value: None,
                in_flight: false,
            },
        }
    }

    fn cancel_and_rollback(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        reason: NackReason,
    ) {
        match self.stage {
            IfteStage::Cond { node, .. } => node.cancel_and_rollback(interp, reason),
            IfteStage::Branch {
                prefix_rollbacks,
                node,
                ..
            } => {
                node.cancel_and_rollback(interp, reason);
                interp.run_rollbacks_lifo(prefix_rollbacks, reason);
            }
            IfteStage::Empty => {}
        }
    }
}

// ---- MemoPendingNode ----

struct MemoPendingNode<'a, I: 'a, D: DepToken, H, E, T: 'a, K: 'a> {
    slot: &'a mut IncSlot<T, D, K>,
    key_fn: fn(&T) -> Option<K>,
    rev: StabilizeRev,
    initial_deps: SmallVec<[D; 4]>,
    inner: Box<dyn PendingNode<'a, I, D, H, E, Output = T> + 'a>,
}

impl<
    'a,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
    T: Clone + PartialEq + 'a,
    K: PartialEq + 'a,
> PendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E>
    for MemoPendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, T, K>
{
    type Output = MemoVal<T>;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        quantum: usize,
    ) -> ProgressOutcome<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, MemoVal<T>> {
        match self.inner.poll_progress(interp, quantum) {
            ProgressOutcome::Idle => ProgressOutcome::Idle,
            ProgressOutcome::Progressed => ProgressOutcome::Progressed,
            ProgressOutcome::Finished(settled) => {
                let mut recorded = self.initial_deps.clone();
                recorded.extend(settled.deps);
                match settled.signal {
                    IncSignal::Ready(new_val) => {
                        if !recorded.iter().all(DepToken::is_valid) {
                            self.slot.leave_compute();
                            interp.run_rollbacks_lifo(settled.rollbacks, NackReason::Cancelled);
                            return ProgressOutcome::Finished(SettledState {
                                signal: IncSignal::Abort(IncAbort::Preempted(
                                    NackReason::Cancelled,
                                )),
                                deps: SmallVec::new(),
                                rollbacks: Vec::new(),
                            });
                        }
                        let new_key = (self.key_fn)(&new_val);
                        let (stored, changed, epoch) = self.slot.commit_with_cutoff(
                            self.rev,
                            recorded.clone(),
                            new_val,
                            new_key,
                        );
                        ProgressOutcome::Finished(SettledState {
                            signal: IncSignal::Ready(MemoVal {
                                value: stored.clone(),
                                changed,
                                epoch,
                            }),
                            deps: recorded,
                            rollbacks: settled.rollbacks,
                        })
                    }
                    IncSignal::Degraded { value, in_flight } => {
                        self.slot.leave_compute();
                        let epoch = self.slot.changed_epoch();
                        ProgressOutcome::Finished(SettledState {
                            signal: IncSignal::Degraded {
                                value: value.map(|v| MemoVal {
                                    value: v,
                                    changed: false,
                                    epoch,
                                }),
                                in_flight,
                            },
                            deps: recorded,
                            rollbacks: settled.rollbacks,
                        })
                    }
                    IncSignal::Abort(a) => {
                        self.slot.leave_compute();
                        ProgressOutcome::Finished(SettledState {
                            signal: IncSignal::Abort(a),
                            deps: SmallVec::new(),
                            rollbacks: settled.rollbacks,
                        })
                    }
                }
            }
        }
    }

    fn any_dep_invalid(&self) -> bool {
        !self.initial_deps.iter().all(DepToken::is_valid) || self.inner.any_dep_invalid()
    }

    fn snapshot_degraded(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
    ) -> IncSignal<MemoVal<T>, H, E> {
        // 绝不把 Degraded 提交为 Green，离开 InProgress 哨兵并透传半物化值。
        self.slot.leave_compute();
        let epoch = self.slot.changed_epoch();
        match self.inner.snapshot_degraded(interp) {
            IncSignal::Ready(v) => IncSignal::Degraded {
                value: Some(MemoVal {
                    value: v,
                    changed: false,
                    epoch,
                }),
                in_flight: false,
            },
            IncSignal::Degraded { value, in_flight } => IncSignal::Degraded {
                value: value.map(|v| MemoVal {
                    value: v,
                    changed: false,
                    epoch,
                }),
                in_flight,
            },
            IncSignal::Abort(a) => IncSignal::Abort(a),
        }
    }

    fn cancel_and_rollback(
        self: Box<Self>,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        reason: NackReason,
    ) {
        self.slot.leave_compute();
        self.inner.cancel_and_rollback(interp, reason);
    }
}

// ---- FocusPendingNode（Rope-Spine 外侧 ParkSlot 驱动） ----

struct FocusPendingNode<'a, V: FocusView, Slot: ParkSlot<View = V, Dep = D>, D: DepToken> {
    slot: &'a mut Slot,
    demand: V::Demand,
    deps: SmallVec<[D; 4]>,
    pending_queue: VecDeque<(V::ChunkKey, V::ChunkInput)>,
}

impl<'a, V: FocusView, Slot: ParkSlot<View = V, Dep = D>, D: DepToken>
    FocusPendingNode<'a, V, Slot, D>
{
    fn dispatch_up_to_quantum(
        &mut self,
        executor: &dyn ChunkExecutor,
        wake: &Arc<dyn WakeNotifier>,
        mut budget: usize,
    ) -> usize {
        let mut dispatched = 0;
        while budget > 0 {
            let Some((key, input)) = self.pending_queue.pop_front() else {
                break;
            };
            if self
                .slot
                .submit_chunk(key, input, &self.deps, executor, Some(wake))
            {
                dispatched += 1;
                budget -= 1;
            }
        }
        dispatched
    }

    fn enqueue_plan_chunks(
        &mut self,
        chunks: SmallVec<[(V::ChunkKey, V::ChunkInput); 4]>,
    ) {
        for (key, input) in chunks {
            if !self.slot.is_chunk_in_flight(&key)
                && !self.pending_queue.iter().any(|(k, _)| k == &key)
            {
                self.pending_queue.push_back((key, input));
            }
        }
    }
}

impl<
    'a,
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError + 'a,
    C: ConcClock + 'a,
    V: FocusView<HostEffect = H, Error = E> + 'a,
    Slot: ParkSlot<View = V, Dep = D> + 'a,
> PendingNode<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E> for FocusPendingNode<'a, V, Slot, D>
{
    type Output = V;

    fn poll_progress(
        &mut self,
        interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        quantum: usize,
    ) -> ProgressOutcome<'a, CmlStrategyInterp<P, D, H, E, C>, D, H, E, V> {
        let mut progressed = false;
        let wake = interp.wake_notifier();
        // attach-before-poll：确保任何上一帧/上一解释器派发的在途块完成后能准确唤醒当前解释器。
        self.slot.attach_wake(Arc::clone(&wake));

        // 1. 收割最多 `quantum` 条已完成块（`CoalescedBg` 设 1 保证多窗公平推进）。
        let mut reaped = 0usize;
        while reaped < quantum {
            let Some(done) = self.slot.try_recv_chunk() else {
                break;
            };
            progressed = true;
            reaped += 1;
            match done.result {
                Ok(out) => {
                    let cur = self
                        .slot
                        .working_view()
                        .expect("working_view initialized")
                        .clone();
                    let (next_view, _) = cur.merge_chunk(out);
                    self.slot.sync_working_view(next_view);
                }
                Err(abort) => {
                    // 保留已合入 Rope 的块；返回中止交由外层裁决（如 NeedHostEffect 回 Step 5）。
                    return ProgressOutcome::Finished(SettledState {
                        signal: IncSignal::Abort(abort),
                        deps: self.deps.clone(),
                        rollbacks: Vec::new(),
                    });
                }
            }
        }

        // 2. 按量子派发排队中的块。
        let mut remaining_dispatch = quantum;
        let sent_from_q =
            self.dispatch_up_to_quantum(&*interp.executor, &wake, remaining_dispatch);
        if sent_from_q > 0 {
            progressed = true;
            remaining_dispatch = remaining_dispatch.saturating_sub(sent_from_q);
        }

        // 3. 重新探测外层 Rope 聚焦状态。
        let cur = self
            .slot
            .working_view()
            .expect("working_view initialized")
            .clone();
        match cur.plan_focus(&self.demand, &ParkInFlightView(&*self.slot)) {
            FocusPlan::Satisfied => ProgressOutcome::Finished(SettledState {
                signal: IncSignal::Ready(cur),
                deps: self.deps.clone(),
                rollbacks: Vec::new(),
            }),
            FocusPlan::Abort(a) => ProgressOutcome::Finished(SettledState {
                signal: IncSignal::Abort(a),
                deps: self.deps.clone(),
                rollbacks: Vec::new(),
            }),
            FocusPlan::Dispatch(chunks) => {
                self.enqueue_plan_chunks(chunks);
                if remaining_dispatch > 0 {
                    let sent =
                        self.dispatch_up_to_quantum(&*interp.executor, &wake, remaining_dispatch);
                    if sent > 0 {
                        progressed = true;
                    }
                }
                if progressed {
                    ProgressOutcome::Progressed
                } else {
                    ProgressOutcome::Idle
                }
            }
            FocusPlan::AwaitInFlight => {
                if progressed {
                    ProgressOutcome::Progressed
                } else {
                    ProgressOutcome::Idle
                }
            }
        }
    }

    fn any_dep_invalid(&self) -> bool {
        !self.deps.iter().all(DepToken::is_valid)
    }

    fn snapshot_degraded(
        self: Box<Self>,
        _interp: &mut CmlStrategyInterp<P, D, H, E, C>,
    ) -> IncSignal<V, H, E> {
        // 帧预算让渡：不取消 ParkSlot 中在途块，当前半物化 Rope 直接作为 approx 出帧！
        IncSignal::Degraded {
            value: self.slot.working_view().cloned(),
            in_flight: self.slot.in_flight_count() > 0 || !self.pending_queue.is_empty(),
        }
    }

    fn cancel_and_rollback(
        self: Box<Self>,
        _interp: &mut CmlStrategyInterp<P, D, H, E, C>,
        reason: NackReason,
    ) {
        self.slot.cancel_in_flight(reason);
    }
}

// ============================================================================
// 6. 为 CmlStrategyInterp 实现三层正交代数（Core -> Inc -> Step）
// ============================================================================

impl<
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
> CoreAlgebra for CmlStrategyInterp<P, D, H, E, C>
{
    type Error = E;

    fn pure<'a, T>(value: T) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        ConcRepr {
            launch: Box::new(move |_| {
                LaunchState::Settled(SettledState {
                    signal: IncSignal::Ready(value),
                    deps: SmallVec::new(),
                    rollbacks: Vec::new(),
                })
            }),
        }
    }

    fn join<'a, A, B>(left: Self::Repr<'a, A>, right: Self::Repr<'a, B>) -> Self::Repr<'a, (A, B)>
    where
        Self: 'a,
        A: 'a,
        B: 'a,
    {
        ConcRepr {
            launch: Box::new(move |interp| {
                // ★ 外层并发发射律（C10）：
                // 先推左臂 launch（后台块立即起飞），紧接着推右臂 launch（右臂块也立即起飞），再统一仲裁！
                let l_state = (left.launch)(interp);
                if let LaunchState::Settled(l_done) = &l_state
                    && let IncSignal::Abort(a) = &l_done.signal
                {
                    let reason = Self::abort_nack_reason(a);
                    if let LaunchState::Settled(l_owned) = l_state {
                        interp.run_rollbacks_lifo(l_owned.rollbacks, reason);
                        return LaunchState::Settled(SettledState {
                            signal: IncSignal::Abort(match l_owned.signal {
                                IncSignal::Abort(ab) => ab,
                                _ => unreachable!(),
                            }),
                            deps: l_owned.deps,
                            rollbacks: Vec::new(),
                        });
                    }
                }

                let r_state = (right.launch)(interp);
                match (l_state, r_state) {
                    (LaunchState::Settled(mut l), LaunchState::Settled(r)) => {
                        if let IncSignal::Abort(b) = r.signal {
                            let reason = Self::abort_nack_reason(&b);
                            interp.run_rollbacks_lifo(r.rollbacks, reason);
                            interp.run_rollbacks_lifo(l.rollbacks, reason);
                            return LaunchState::Settled(SettledState {
                                signal: IncSignal::Abort(b),
                                deps: l.deps,
                                rollbacks: Vec::new(),
                            });
                        }
                        l.deps.extend(r.deps);
                        l.rollbacks.extend(r.rollbacks);
                        LaunchState::Settled(SettledState {
                            signal: l.signal.tensor_join(r.signal),
                            deps: l.deps,
                            rollbacks: l.rollbacks,
                        })
                    }
                    (LaunchState::Pending(Some(l_node)), LaunchState::Settled(r)) => {
                        if let IncSignal::Abort(b) = r.signal {
                            let reason = Self::abort_nack_reason(&b);
                            interp.run_rollbacks_lifo(r.rollbacks, reason);
                            l_node.cancel_and_rollback(interp, reason);
                            return LaunchState::Settled(SettledState {
                                signal: IncSignal::Abort(b),
                                deps: r.deps,
                                rollbacks: Vec::new(),
                            });
                        }
                        LaunchState::Pending(Some(Box::new(JoinPendingNode {
                            left: JoinSide::Pending(l_node),
                            right: JoinSide::Done(r),
                            next_turn_right: false,
                        })))
                    }
                    (LaunchState::Settled(l), LaunchState::Pending(Some(r_node))) => {
                        LaunchState::Pending(Some(Box::new(JoinPendingNode {
                            left: JoinSide::Done(l),
                            right: JoinSide::Pending(r_node),
                            next_turn_right: false,
                        })))
                    }
                    (LaunchState::Pending(Some(l_node)), LaunchState::Pending(Some(r_node))) => {
                        LaunchState::Pending(Some(Box::new(JoinPendingNode {
                            left: JoinSide::Pending(l_node),
                            right: JoinSide::Pending(r_node),
                            next_turn_right: false,
                        })))
                    }
                    _ => unreachable!(),
                }
            }),
        }
    }

    fn map<'a, This, B>(
        this: Self::Repr<'a, This>,
        f: impl FnOnce(This) -> B + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        ConcRepr {
            launch: Box::new(move |interp| match (this.launch)(interp) {
                LaunchState::Settled(s) => LaunchState::Settled(SettledState {
                    signal: s.signal.map(f),
                    deps: s.deps,
                    rollbacks: s.rollbacks,
                }),
                LaunchState::Pending(Some(node)) => LaunchState::Pending(Some(Box::new(
                    MapPendingNode {
                        inner: node,
                        f: Some(f),
                        _marker: PhantomData,
                    },
                ))),
                LaunchState::Pending(None) => unreachable!(),
            }),
        }
    }

    fn bind<'a, This, B>(
        this: Self::Repr<'a, This>,
        next: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        ConcRepr {
            launch: Box::new(move |interp| match (this.launch)(interp) {
                LaunchState::Settled(first) => match first.signal {
                    IncSignal::Ready(v) => {
                        let second_repr = next(v);
                        match (second_repr.launch)(interp) {
                            LaunchState::Settled(mut second) => {
                                if let IncSignal::Abort(a) = &second.signal {
                                    let reason = Self::abort_nack_reason(a);
                                    let rbs2 = core::mem::take(&mut second.rollbacks);
                                    interp.run_rollbacks_lifo(rbs2, reason);
                                    interp.run_rollbacks_lifo(first.rollbacks, reason);
                                    return LaunchState::Settled(SettledState {
                                        signal: second.signal,
                                        deps: first.deps,
                                        rollbacks: Vec::new(),
                                    });
                                }
                                let mut deps = first.deps;
                                deps.extend(second.deps);
                                let mut rbs = first.rollbacks;
                                rbs.extend(second.rollbacks);
                                LaunchState::Settled(SettledState {
                                    signal: second.signal,
                                    deps,
                                    rollbacks: rbs,
                                })
                            }
                            LaunchState::Pending(Some(second_node)) => {
                                LaunchState::Pending(Some(Box::new(BindPendingNode::<
                                    Self,
                                    D,
                                    H,
                                    E,
                                    This,
                                    B,
                                    Box<dyn FnOnce(This) -> Self::Repr<'a, B> + 'a>,
                                > {
                                    stage: BindStage::Second {
                                        prefix_deps: first.deps,
                                        prefix_rollbacks: first.rollbacks,
                                        degraded_in_flight: None,
                                        node: second_node,
                                    },
                                })))
                            }
                            LaunchState::Pending(None) => unreachable!(),
                        }
                    }
                    IncSignal::Degraded { value, in_flight } => match value {
                        Some(v) => {
                            let second_repr = next(v);
                            match (second_repr.launch)(interp) {
                                LaunchState::Settled(second) => {
                                    let mut deps = first.deps;
                                    deps.extend(second.deps);
                                    let mut rbs = first.rollbacks;
                                    rbs.extend(second.rollbacks);
                                    let sig = match second.signal {
                                        IncSignal::Ready(b) => IncSignal::Degraded {
                                            value: Some(b),
                                            in_flight,
                                        },
                                        IncSignal::Degraded {
                                            value: b,
                                            in_flight: f2,
                                        } => IncSignal::Degraded {
                                            value: b,
                                            in_flight: in_flight || f2,
                                        },
                                        IncSignal::Abort(a) => {
                                            let reason = Self::abort_nack_reason(&a);
                                            interp.run_rollbacks_lifo(rbs, reason);
                                            return LaunchState::Settled(SettledState {
                                                signal: IncSignal::Abort(a),
                                                deps,
                                                rollbacks: Vec::new(),
                                            });
                                        }
                                    };
                                    LaunchState::Settled(SettledState {
                                        signal: sig,
                                        deps,
                                        rollbacks: rbs,
                                    })
                                }
                                LaunchState::Pending(Some(second_node)) => {
                                    LaunchState::Pending(Some(Box::new(BindPendingNode::<
                                        Self,
                                        D,
                                        H,
                                        E,
                                        This,
                                        B,
                                        Box<dyn FnOnce(This) -> Self::Repr<'a, B> + 'a>,
                                    > {
                                        stage: BindStage::Second {
                                            prefix_deps: first.deps,
                                            prefix_rollbacks: first.rollbacks,
                                            degraded_in_flight: Some(in_flight),
                                            node: second_node,
                                        },
                                    })))
                                }
                                LaunchState::Pending(None) => unreachable!(),
                            }
                        }
                        None => LaunchState::Settled(SettledState {
                            signal: IncSignal::Degraded {
                                value: None,
                                in_flight,
                            },
                            deps: first.deps,
                            rollbacks: first.rollbacks,
                        }),
                    },
                    IncSignal::Abort(a) => {
                        let reason = Self::abort_nack_reason(&a);
                        interp.run_rollbacks_lifo(first.rollbacks, reason);
                        LaunchState::Settled(SettledState {
                            signal: IncSignal::Abort(a),
                            deps: first.deps,
                            rollbacks: Vec::new(),
                        })
                    }
                },
                LaunchState::Pending(Some(node)) => {
                    LaunchState::Pending(Some(Box::new(BindPendingNode {
                        stage: BindStage::First { node, next },
                    })))
                }
                LaunchState::Pending(None) => unreachable!(),
            }),
        }
    }
}

impl<
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
> IncAlgebra for CmlStrategyInterp<P, D, H, E, C>
{
    type Dep = D;
    type HostEffect = H;

    fn depend<'a>(dep: Self::Dep) -> Self::Repr<'a, ()>
    where
        Self: 'a,
    {
        ConcRepr {
            launch: Box::new(move |interp| {
                if !dep.is_valid() {
                    return LaunchState::Settled(SettledState {
                        signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                        deps: SmallVec::new(),
                        rollbacks: Vec::new(),
                    });
                }
                if let Some(frame) = interp.dep_stack.last_mut() {
                    frame.push(dep.clone());
                }
                let mut deps = SmallVec::new();
                deps.push(dep);
                LaunchState::Settled(SettledState {
                    signal: IncSignal::Ready(()),
                    deps,
                    rollbacks: Vec::new(),
                })
            }),
        }
    }

    fn memo<'a, T, K>(
        slot: &'a mut IncSlot<T, Self::Dep, K>,
        key_fn: fn(&T) -> Option<K>,
        make_compute: impl FnOnce() -> Self::Repr<'a, T> + 'a,
    ) -> Self::Repr<'a, MemoVal<T>>
    where
        Self: 'a,
        T: 'a,
        K: 'a,
        T: Clone + PartialEq,
        K: PartialEq,
    {
        ConcRepr {
            launch: Box::new(move |interp| {
                let rev = interp.rev;
                if let Some((val, epoch, dep_slice)) = slot.try_green(rev) {
                    let mut deps = SmallVec::new();
                    for d in dep_slice {
                        deps.push(d.clone());
                    }
                    if let Some(parent) = interp.dep_stack.last_mut() {
                        parent.extend(deps.iter().cloned());
                    }
                    return LaunchState::Settled(SettledState {
                        signal: IncSignal::Ready(MemoVal {
                            value: val.clone(),
                            changed: false,
                            epoch,
                        }),
                        deps,
                        rollbacks: Vec::new(),
                    });
                }

                if slot.enter_compute(rev).is_err() {
                    return LaunchState::Settled(SettledState {
                        signal: IncSignal::Abort(IncAbort::Backend(E::cycle_detected())),
                        deps: SmallVec::new(),
                        rollbacks: Vec::new(),
                    });
                }

                interp.dep_stack.push(SmallVec::new());
                let body = make_compute();
                let state = (body.launch)(interp);
                let mut recorded = interp.dep_stack.pop().unwrap_or_default();

                match state {
                    LaunchState::Settled(settled) => {
                        recorded.extend(settled.deps);
                        match settled.signal {
                            IncSignal::Ready(new_val) => {
                                if !recorded.iter().all(DepToken::is_valid) {
                                    slot.leave_compute();
                                    interp.run_rollbacks_lifo(
                                        settled.rollbacks,
                                        NackReason::Cancelled,
                                    );
                                    return LaunchState::Settled(SettledState {
                                        signal: IncSignal::Abort(IncAbort::Preempted(
                                            NackReason::Cancelled,
                                        )),
                                        deps: SmallVec::new(),
                                        rollbacks: Vec::new(),
                                    });
                                }
                                let new_key = key_fn(&new_val);
                                let (stored, changed, epoch) = slot.commit_with_cutoff(
                                    rev,
                                    recorded.clone(),
                                    new_val,
                                    new_key,
                                );
                                if let Some(parent) = interp.dep_stack.last_mut() {
                                    parent.extend(recorded.iter().cloned());
                                }
                                LaunchState::Settled(SettledState {
                                    signal: IncSignal::Ready(MemoVal {
                                        value: stored.clone(),
                                        changed,
                                        epoch,
                                    }),
                                    deps: recorded,
                                    rollbacks: settled.rollbacks,
                                })
                            }
                            IncSignal::Degraded { value, in_flight } => {
                                slot.leave_compute();
                                let epoch = slot.changed_epoch();
                                LaunchState::Settled(SettledState {
                                    signal: IncSignal::Degraded {
                                        value: value.map(|v| MemoVal {
                                            value: v,
                                            changed: false,
                                            epoch,
                                        }),
                                        in_flight,
                                    },
                                    deps: recorded,
                                    rollbacks: settled.rollbacks,
                                })
                            }
                            IncSignal::Abort(a) => {
                                slot.leave_compute();
                                let reason = Self::abort_nack_reason(&a);
                                interp.run_rollbacks_lifo(settled.rollbacks, reason);
                                LaunchState::Settled(SettledState {
                                    signal: IncSignal::Abort(a),
                                    deps: SmallVec::new(),
                                    rollbacks: Vec::new(),
                                })
                            }
                        }
                    }
                    LaunchState::Pending(Some(node)) => {
                        LaunchState::Pending(Some(Box::new(MemoPendingNode {
                            slot,
                            key_fn,
                            rev,
                            initial_deps: recorded,
                            inner: node,
                        })))
                    }
                    LaunchState::Pending(None) => unreachable!(),
                }
            }),
        }
    }

    fn host_effect<'a, T>(effect: Self::HostEffect) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        ConcRepr {
            launch: Box::new(move |_| {
                LaunchState::Settled(SettledState {
                    signal: IncSignal::Abort(IncAbort::NeedHostEffect(effect)),
                    deps: SmallVec::new(),
                    rollbacks: Vec::new(),
                })
            }),
        }
    }

    fn with_rollback<'a, This>(
        this: Self::Repr<'a, This>,
        on_rollback: impl FnOnce(&mut Self, NackReason) + 'a,
    ) -> Self::Repr<'a, This>
    where
        Self: 'a,
        This: 'a,
    {
        ConcRepr {
            launch: Box::new(move |interp| match (this.launch)(interp) {
                LaunchState::Settled(mut s) => {
                    if let IncSignal::Abort(a) = &s.signal {
                        let reason = Self::abort_nack_reason(a);
                        let rbs = core::mem::take(&mut s.rollbacks);
                        interp.run_rollbacks_lifo(rbs, reason);
                        on_rollback(interp, reason);
                        return LaunchState::Settled(s);
                    }
                    s.rollbacks.insert(0, Box::new(on_rollback));
                    LaunchState::Settled(s)
                }
                LaunchState::Pending(Some(node)) => {
                    LaunchState::Pending(Some(Box::new(RollbackPendingNode {
                        inner: node,
                        on_rollback: Some(Box::new(on_rollback)),
                    })))
                }
                LaunchState::Pending(None) => unreachable!(),
            }),
        }
    }
}

impl<
    P: ConcPolicy,
    D: DepToken,
    H: Clone + Send + Sync + 'static,
    E: FromCycleError,
    C: ConcClock,
> StepAlgebra for CmlStrategyInterp<P, D, H, E, C>
{
    fn reject<'a, T>() -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        ConcRepr {
            launch: Box::new(move |_| {
                LaunchState::Settled(SettledState {
                    signal: IncSignal::Abort(IncAbort::Rejected),
                    deps: SmallVec::new(),
                    rollbacks: Vec::new(),
                })
            }),
        }
    }

    fn ifte<'a, This, B>(
        this: Self::Repr<'a, This>,
        on_hit: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
        fallback: impl FnOnce() -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        ConcRepr {
            launch: Box::new(move |interp| match (this.launch)(interp) {
                LaunchState::Settled(cond) => match cond.signal {
                    IncSignal::Abort(IncAbort::Rejected) => {
                        interp.run_rollbacks_lifo(cond.rollbacks, NackReason::LostChoice);
                        let fb = fallback();
                        (fb.launch)(interp)
                    }
                    IncSignal::Abort(hard) => {
                        let reason = Self::abort_nack_reason(&hard);
                        interp.run_rollbacks_lifo(cond.rollbacks, reason);
                        LaunchState::Settled(SettledState {
                            signal: IncSignal::Abort(hard),
                            deps: cond.deps,
                            rollbacks: Vec::new(),
                        })
                    }
                    IncSignal::Ready(v) => {
                        let hit = on_hit(v);
                        match (hit.launch)(interp) {
                            LaunchState::Settled(mut out) => {
                                if let IncSignal::Abort(a) = &out.signal {
                                    let reason = Self::abort_nack_reason(a);
                                    let rbs = core::mem::take(&mut out.rollbacks);
                                    interp.run_rollbacks_lifo(rbs, reason);
                                    interp.run_rollbacks_lifo(cond.rollbacks, reason);
                                    return LaunchState::Settled(SettledState {
                                        signal: out.signal,
                                        deps: cond.deps,
                                        rollbacks: Vec::new(),
                                    });
                                }
                                let mut deps = cond.deps;
                                deps.extend(out.deps);
                                let mut rbs = cond.rollbacks;
                                rbs.extend(out.rollbacks);
                                LaunchState::Settled(SettledState {
                                    signal: out.signal,
                                    deps,
                                    rollbacks: rbs,
                                })
                            }
                            LaunchState::Pending(Some(hit_node)) => {
                                LaunchState::Pending(Some(Box::new(IftePendingNode::<
                                    Self,
                                    D,
                                    H,
                                    E,
                                    This,
                                    B,
                                    Box<dyn FnOnce(This) -> Self::Repr<'a, B> + 'a>,
                                    Box<dyn FnOnce() -> Self::Repr<'a, B> + 'a>,
                                > {
                                    stage: IfteStage::Branch {
                                        prefix_deps: cond.deps,
                                        prefix_rollbacks: cond.rollbacks,
                                        node: hit_node,
                                    },
                                })))
                            }
                            LaunchState::Pending(None) => unreachable!(),
                        }
                    }
                    IncSignal::Degraded { value, in_flight } => match value {
                        Some(v) => {
                            let hit = on_hit(v);
                            match (hit.launch)(interp) {
                                LaunchState::Settled(out) => LaunchState::Settled(SettledState {
                                    signal: match out.signal {
                                        IncSignal::Ready(b) => IncSignal::Degraded {
                                            value: Some(b),
                                            in_flight,
                                        },
                                        other => other,
                                    },
                                    deps: cond.deps,
                                    rollbacks: cond.rollbacks,
                                }),
                                LaunchState::Pending(Some(hit_node)) => {
                                    LaunchState::Pending(Some(Box::new(IftePendingNode::<
                                        Self,
                                        D,
                                        H,
                                        E,
                                        This,
                                        B,
                                        Box<dyn FnOnce(This) -> Self::Repr<'a, B> + 'a>,
                                        Box<dyn FnOnce() -> Self::Repr<'a, B> + 'a>,
                                    > {
                                        stage: IfteStage::Branch {
                                            prefix_deps: cond.deps,
                                            prefix_rollbacks: cond.rollbacks,
                                            node: hit_node,
                                        },
                                    })))
                                }
                                LaunchState::Pending(None) => unreachable!(),
                            }
                        }
                        None => LaunchState::Settled(SettledState {
                            signal: IncSignal::Degraded {
                                value: None,
                                in_flight,
                            },
                            deps: cond.deps,
                            rollbacks: cond.rollbacks,
                        }),
                    },
                },
                LaunchState::Pending(Some(node)) => {
                    LaunchState::Pending(Some(Box::new(IftePendingNode {
                        stage: IfteStage::Cond {
                            node,
                            on_hit,
                            fallback,
                        },
                    })))
                }
                LaunchState::Pending(None) => unreachable!(),
            }),
        }
    }

    fn step<'a, S>(local: S) -> Self::Repr<'a, S::Output>
    where
        Self: 'a,
        S: 'a,
        S: LocalStep<HostEffect = Self::HostEffect, Error = Self::Error>,
        S::Output: 'a,
    {
        ConcRepr {
            launch: Box::new(move |interp| {
                let deps = interp.active_deps_snapshot();
                let cancel = CompositeCancelCheck::new(Arc::new(AtomicBool::new(false)), deps);
                let signal = match local.run_local(&cancel) {
                    LocalStepResult::Done(v) => IncSignal::Ready(v),
                    LocalStepResult::Abort(a) => IncSignal::Abort(a),
                };
                LaunchState::Settled(SettledState {
                    signal,
                    deps: SmallVec::new(),
                    rollbacks: Vec::new(),
                })
            }),
        }
    }

    fn focus_parked<'a, V, Slot>(
        slot: &'a mut Slot,
        demand: V::Demand,
        init_view: impl FnOnce() -> V + 'a,
    ) -> Self::Repr<'a, V>
    where
        Self: 'a,
        V: 'a,
        Slot: 'a,
        V: FocusView<HostEffect = Self::HostEffect, Error = Self::Error>,
        Slot: ParkSlot<View = V, Dep = Self::Dep>,
    {
        ConcRepr {
            launch: Box::new(move |interp| {
                if slot.working_view().is_none() {
                    slot.sync_working_view(init_view());
                }
                // 先精准取消与新视口 demand 不匹配的旧离屏在途块（C11 视口热切换）。
                if let Some(cur) = slot.working_view().cloned() {
                    slot.cancel_unmatched_chunks(
                        &|k| cur.retains_in_flight(&demand, k),
                        NackReason::Cancelled,
                    );
                }

                // attach-before-poll：跨解释器接管在途块前先挂载当前解释器的唤醒器，杜绝丢失唤醒死锁。
                slot.attach_wake(interp.wake_notifier());

                // 若后台已有提前完成的块，先零等待收割并入最新 Rope（如 C7 跨帧接管）。
                while let Some(done) = slot.try_recv_chunk() {
                    match done.result {
                        Ok(out) => {
                            let cur = slot.working_view().expect("working_view initialized").clone();
                            let (next_view, _) = cur.merge_chunk(out);
                            slot.sync_working_view(next_view);
                        }
                        Err(abort) => {
                            return LaunchState::Settled(SettledState {
                                signal: IncSignal::Abort(abort),
                                deps: SmallVec::new(),
                                rollbacks: Vec::new(),
                            });
                        }
                    }
                }

                let deps = interp.active_deps_snapshot();
                let cur = slot.working_view().expect("working_view initialized").clone();
                match cur.plan_focus(&demand, &ParkInFlightView(&*slot)) {
                    FocusPlan::Satisfied => LaunchState::Settled(SettledState {
                        signal: IncSignal::Ready(cur),
                        deps,
                        rollbacks: Vec::new(),
                    }),
                    FocusPlan::Abort(a) => LaunchState::Settled(SettledState {
                        signal: IncSignal::Abort(a),
                        deps,
                        rollbacks: Vec::new(),
                    }),
                    FocusPlan::Dispatch(chunks) => {
                        let mut node = FocusPendingNode {
                            slot,
                            demand,
                            deps,
                            pending_queue: VecDeque::new(),
                        };
                        node.enqueue_plan_chunks(chunks);
                        let wake = interp.wake_notifier();
                        let _ = node.dispatch_up_to_quantum(&*interp.executor, &wake, interp.quantum);
                        LaunchState::Pending(Some(Box::new(node)))
                    }
                    FocusPlan::AwaitInFlight => {
                        let node = FocusPendingNode {
                            slot,
                            demand,
                            deps,
                            pending_queue: VecDeque::new(),
                        };
                        LaunchState::Pending(Some(Box::new(node)))
                    }
                }
            }),
        }
    }
}
