//! 诊断解释器家族：`StaticExplain` / `CachedExplain` / `TraceExplain<Inner>`（均不依赖 CML）。

use crate::algebra::{CoreAlgebra, IncAlgebra, StepAlgebra};
use crate::contracts::{DepToken, FromCycleError, IncSignal, NackReason};
use crate::slot::{IncSlot, MemoVal};
use crate::step::{FocusView, LocalStep, ParkSlot};
use core::marker::PhantomData;
use neomacs_tagless::{Expr, TaglessBase};
use std::cell::RefCell;
use std::rc::Rc;

/// 静态/缓存拓扑诊断 AST 节点。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExplainNode {
    Pure,
    Map(Box<ExplainNode>),
    Join(Box<ExplainNode>, Box<ExplainNode>),
    Bind {
        upstream: Box<ExplainNode>,
        continuation: Box<ExplainNode>,
    },
    /// 遇 `bind` 或 `ifte` 动态续延时诚实截断（绝不伪造动态分支值）。
    DynamicContinuation,
    Depend,
    Memo {
        cached_hit: bool,
        body: Box<ExplainNode>,
    },
    HostEffect(String),
    WithRollback(Box<ExplainNode>),
    Reject,
    Ifte {
        cond: Box<ExplainNode>,
        on_hit: Box<ExplainNode>,
        fallback: Box<ExplainNode>,
    },
    Step,
    FocusParked,
}

// ============================================================================
// 1. StaticExplain：零执行、零槽位修改，遇 bind 诚实截断为 DynamicContinuation
// ============================================================================

/// 静态骨架表示（零执行）。
pub struct StaticRepr<T> {
    node: ExplainNode,
    _marker: PhantomData<fn() -> T>,
}

/// 纯静态拓扑分析解释器（不执行计算、不修改槽位、不依赖 CML）。
pub struct StaticExplain<D: DepToken, H, E>(PhantomData<(D, H, E)>);

impl<D: DepToken, H: Clone + fmt_debug_bound::FmtDebug + Send + Sync + 'static, E>
    StaticExplain<D, H, E>
{
    /// 导出静态拓扑骨架。
    pub fn explain<'a, T: 'a>(expr: Expr<'a, Self, T>) -> ExplainNode {
        expr.into_repr().node
    }
}

mod fmt_debug_bound {
    pub trait FmtDebug: core::fmt::Debug {}
    impl<T: core::fmt::Debug> FmtDebug for T {}
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> TaglessBase
    for StaticExplain<D, H, E>
{
    type Repr<'a, T: 'a>
        = StaticRepr<T>
    where
        Self: 'a;
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> CoreAlgebra
    for StaticExplain<D, H, E>
{
    type Error = E;

    fn pure<'a, T>(_value: T) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        StaticRepr {
            node: ExplainNode::Pure,
            _marker: PhantomData,
        }
    }

    fn join<'a, A, B>(left: Self::Repr<'a, A>, right: Self::Repr<'a, B>) -> Self::Repr<'a, (A, B)>
    where
        Self: 'a,
        A: 'a,
        B: 'a,
    {
        StaticRepr {
            node: ExplainNode::Join(Box::new(left.node), Box::new(right.node)),
            _marker: PhantomData,
        }
    }

    fn map<'a, This, B>(
        this: Self::Repr<'a, This>,
        _f: impl FnOnce(This) -> B + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        StaticRepr {
            node: ExplainNode::Map(Box::new(this.node)),
            _marker: PhantomData,
        }
    }

    fn bind<'a, This, B>(
        this: Self::Repr<'a, This>,
        _next: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        StaticRepr {
            node: ExplainNode::Bind {
                upstream: Box::new(this.node),
                continuation: Box::new(ExplainNode::DynamicContinuation),
            },
            _marker: PhantomData,
        }
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> IncAlgebra
    for StaticExplain<D, H, E>
{
    type Dep = D;
    type HostEffect = H;

    fn depend<'a>(_dep: Self::Dep) -> Self::Repr<'a, ()>
    where
        Self: 'a,
    {
        StaticRepr {
            node: ExplainNode::Depend,
            _marker: PhantomData,
        }
    }

    fn memo<'a, T, K>(
        slot: &'a mut IncSlot<T, Self::Dep, K>,
        _key_fn: fn(&T) -> Option<K>,
        make_compute: impl FnOnce() -> Self::Repr<'a, T> + 'a,
    ) -> Self::Repr<'a, MemoVal<T>>
    where
        Self: 'a,
        T: 'a,
        K: 'a,
        T: Clone + PartialEq,
        K: PartialEq,
    {
        // 只读检查但不修改槽位，静态展开内部骨架。
        let cached_hit = slot.peek_value().is_some() && !slot.is_stale();
        let body = make_compute().node;
        StaticRepr {
            node: ExplainNode::Memo {
                cached_hit,
                body: Box::new(body),
            },
            _marker: PhantomData,
        }
    }

    fn host_effect<'a, T>(effect: Self::HostEffect) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        StaticRepr {
            node: ExplainNode::HostEffect(format!("{effect:?}")),
            _marker: PhantomData,
        }
    }

    fn with_rollback<'a, This>(
        this: Self::Repr<'a, This>,
        _on_rollback: impl FnOnce(&mut Self, NackReason) + 'a,
    ) -> Self::Repr<'a, This>
    where
        Self: 'a,
        This: 'a,
    {
        StaticRepr {
            node: ExplainNode::WithRollback(Box::new(this.node)),
            _marker: PhantomData,
        }
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> StepAlgebra
    for StaticExplain<D, H, E>
{
    fn reject<'a, T>() -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        StaticRepr {
            node: ExplainNode::Reject,
            _marker: PhantomData,
        }
    }

    fn ifte<'a, This, B>(
        this: Self::Repr<'a, This>,
        _on_hit: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
        fallback: impl FnOnce() -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        let fb = fallback().node;
        StaticRepr {
            node: ExplainNode::Ifte {
                cond: Box::new(this.node),
                on_hit: Box::new(ExplainNode::DynamicContinuation),
                fallback: Box::new(fb),
            },
            _marker: PhantomData,
        }
    }

    fn step<'a, S>(_local: S) -> Self::Repr<'a, S::Output>
    where
        Self: 'a,
        S: 'a,
        S: LocalStep<HostEffect = Self::HostEffect, Error = Self::Error>,
        S::Output: 'a,
    {
        StaticRepr {
            node: ExplainNode::Step,
            _marker: PhantomData,
        }
    }

    fn focus_parked<'a, V, Slot>(
        _slot: &'a mut Slot,
        _demand: V::Demand,
        _init_view: impl FnOnce() -> V + 'a,
    ) -> Self::Repr<'a, V>
    where
        Self: 'a,
        V: 'a,
        Slot: 'a,
        V: FocusView<HostEffect = Self::HostEffect, Error = Self::Error>,
        Slot: ParkSlot<View = V, Dep = Self::Dep>,
    {
        StaticRepr {
            node: ExplainNode::FocusParked,
            _marker: PhantomData,
        }
    }
}

// ============================================================================
// 2. CachedExplain：只读探测已有缓存值并尝试穿透 bind 展开，不触发重算、不写槽位
// ============================================================================

/// 缓存探测表示：携带静态节点与只读探测到的已有缓存值（若有）。
pub struct CachedRepr<T> {
    node: ExplainNode,
    peek: Option<T>,
}

/// 缓存探测诊断解释器：若上游槽已有缓存值则代入 `bind` 展开后续静态骨架，否则诚实退回 `DynamicContinuation`。
pub struct CachedExplain<D: DepToken, H, E>(PhantomData<(D, H, E)>);

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> CachedExplain<D, H, E> {
    pub fn explain<'a, T: 'a>(expr: Expr<'a, Self, T>) -> ExplainNode {
        expr.into_repr().node
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> TaglessBase
    for CachedExplain<D, H, E>
{
    type Repr<'a, T: 'a>
        = CachedRepr<T>
    where
        Self: 'a;
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> CoreAlgebra
    for CachedExplain<D, H, E>
{
    type Error = E;

    fn pure<'a, T>(value: T) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        CachedRepr {
            node: ExplainNode::Pure,
            peek: Some(value),
        }
    }

    fn join<'a, A, B>(left: Self::Repr<'a, A>, right: Self::Repr<'a, B>) -> Self::Repr<'a, (A, B)>
    where
        Self: 'a,
        A: 'a,
        B: 'a,
    {
        CachedRepr {
            node: ExplainNode::Join(Box::new(left.node), Box::new(right.node)),
            peek: left.peek.zip(right.peek),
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
        CachedRepr {
            node: ExplainNode::Map(Box::new(this.node)),
            peek: this.peek.map(f),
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
        match this.peek {
            Some(v) => {
                let cont = next(v);
                CachedRepr {
                    node: ExplainNode::Bind {
                        upstream: Box::new(this.node),
                        continuation: Box::new(cont.node),
                    },
                    peek: cont.peek,
                }
            }
            None => CachedRepr {
                node: ExplainNode::Bind {
                    upstream: Box::new(this.node),
                    continuation: Box::new(ExplainNode::DynamicContinuation),
                },
                peek: None,
            },
        }
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> IncAlgebra
    for CachedExplain<D, H, E>
{
    type Dep = D;
    type HostEffect = H;

    fn depend<'a>(_dep: Self::Dep) -> Self::Repr<'a, ()>
    where
        Self: 'a,
    {
        CachedRepr {
            node: ExplainNode::Depend,
            peek: Some(()),
        }
    }

    fn memo<'a, T, K>(
        slot: &'a mut IncSlot<T, Self::Dep, K>,
        _key_fn: fn(&T) -> Option<K>,
        make_compute: impl FnOnce() -> Self::Repr<'a, T> + 'a,
    ) -> Self::Repr<'a, MemoVal<T>>
    where
        Self: 'a,
        T: 'a,
        K: 'a,
        T: Clone + PartialEq,
        K: PartialEq,
    {
        let cached = slot.peek_value().cloned().map(|v| MemoVal {
            value: v,
            changed: false,
            epoch: slot.changed_epoch(),
        });
        let cached_hit = cached.is_some() && !slot.is_stale();
        let body = make_compute().node;
        CachedRepr {
            node: ExplainNode::Memo {
                cached_hit,
                body: Box::new(body),
            },
            peek: cached,
        }
    }

    fn host_effect<'a, T>(effect: Self::HostEffect) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        CachedRepr {
            node: ExplainNode::HostEffect(format!("{effect:?}")),
            peek: None,
        }
    }

    fn with_rollback<'a, This>(
        this: Self::Repr<'a, This>,
        _on_rollback: impl FnOnce(&mut Self, NackReason) + 'a,
    ) -> Self::Repr<'a, This>
    where
        Self: 'a,
        This: 'a,
    {
        CachedRepr {
            node: ExplainNode::WithRollback(Box::new(this.node)),
            peek: this.peek,
        }
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> StepAlgebra
    for CachedExplain<D, H, E>
{
    fn reject<'a, T>() -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        CachedRepr {
            node: ExplainNode::Reject,
            peek: None,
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
        let fb = fallback().node;
        match this.peek {
            Some(v) => {
                let hit = on_hit(v);
                CachedRepr {
                    node: ExplainNode::Ifte {
                        cond: Box::new(this.node),
                        on_hit: Box::new(hit.node),
                        fallback: Box::new(fb),
                    },
                    peek: hit.peek,
                }
            }
            None => CachedRepr {
                node: ExplainNode::Ifte {
                    cond: Box::new(this.node),
                    on_hit: Box::new(ExplainNode::DynamicContinuation),
                    fallback: Box::new(fb),
                },
                peek: None,
            },
        }
    }

    fn step<'a, S>(_local: S) -> Self::Repr<'a, S::Output>
    where
        Self: 'a,
        S: 'a,
        S: LocalStep<HostEffect = Self::HostEffect, Error = Self::Error>,
        S::Output: 'a,
    {
        CachedRepr {
            node: ExplainNode::Step,
            peek: None,
        }
    }

    fn focus_parked<'a, V, Slot>(
        slot: &'a mut Slot,
        _demand: V::Demand,
        _init_view: impl FnOnce() -> V + 'a,
    ) -> Self::Repr<'a, V>
    where
        Self: 'a,
        V: 'a,
        Slot: 'a,
        V: FocusView<HostEffect = Self::HostEffect, Error = Self::Error>,
        Slot: ParkSlot<View = V, Dep = Self::Dep>,
    {
        CachedRepr {
            node: ExplainNode::FocusParked,
            peek: slot.working_view().cloned(),
        }
    }
}

// ============================================================================
// 3. TraceExplain<Inner>：运行期轨迹记录装饰器（记录真实执行路径、命中与 Early Cutoff）
// ============================================================================

/// 运行期实测追踪事件。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceEvent {
    Depend,
    MemoGreen { epoch: u64 },
    MemoComputeEnter,
    MemoSettled { changed: bool, epoch: u64 },
    BindContinuationEntered,
    HostEffect(String),
    Reject,
    IfteHitEntered,
    IfteFallbackEntered,
    StepExecuted,
    FocusParkedEntered,
    RollbackFired(NackReason),
}

type TraceLog = Rc<RefCell<Vec<TraceEvent>>>;
type TraceBuildFn<'a, Inner, T> =
    Box<dyn FnOnce(TraceLog) -> <Inner as TaglessBase>::Repr<'a, T> + 'a>;

/// 轨迹装饰器表示：携带内层解释器原生 `Repr` 与共享运行期事件日志句柄。
pub struct TraceRepr<'a, Inner: StepAlgebra + 'a, T: 'a> {
    build: TraceBuildFn<'a, Inner, T>,
}

/// 运行期轨迹追踪解释器装饰器（包在任意真实执行解释器外围记录实际走过的路径）。
pub struct TraceExplain<Inner: StepAlgebra> {
    inner: Inner,
    events: Rc<RefCell<Vec<TraceEvent>>>,
}

impl<Inner: StepAlgebra> TraceExplain<Inner> {
    pub fn new(inner: Inner) -> Self {
        Self {
            inner,
            events: Rc::new(RefCell::new(Vec::new())),
        }
    }

    pub fn inner(&self) -> &Inner {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut Inner {
        &mut self.inner
    }

    pub fn events(&self) -> Vec<TraceEvent> {
        self.events.borrow().clone()
    }

    pub fn clear_events(&mut self) {
        self.events.borrow_mut().clear();
    }

    /// 将追踪表达式降低为内层解释器的原生 `Expr`，以便交给内层 `eval` 执行并同步收集轨迹。
    pub fn lower<'a, T: 'a>(&mut self, expr: Expr<'a, Self, T>) -> Expr<'a, Inner, T> {
        let log = Rc::clone(&self.events);
        Expr::from_repr((expr.into_repr().build)(log))
    }
}

/// 为包在 `PullDemandInterp` 外的 `TraceExplain` 提供一步到位 `eval` 便捷入口。
impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E: FromCycleError>
    TraceExplain<crate::pull::PullDemandInterp<D, H, E>>
{
    pub fn eval<'a, T: 'a>(&mut self, expr: Expr<'a, Self, T>) -> IncSignal<T, H, E> {
        let lowered = self.lower(expr);
        self.inner.eval(lowered)
    }
}

impl<Inner: StepAlgebra> TaglessBase for TraceExplain<Inner> {
    type Repr<'a, T: 'a>
        = TraceRepr<'a, Inner, T>
    where
        Self: 'a;
}

impl<Inner: StepAlgebra> CoreAlgebra for TraceExplain<Inner>
where
    Inner::HostEffect: core::fmt::Debug,
{
    type Error = Inner::Error;

    fn pure<'a, T>(value: T) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        TraceRepr {
            build: Box::new(move |_| Inner::pure(value)),
        }
    }

    fn join<'a, A, B>(left: Self::Repr<'a, A>, right: Self::Repr<'a, B>) -> Self::Repr<'a, (A, B)>
    where
        Self: 'a,
        A: 'a,
        B: 'a,
    {
        TraceRepr {
            build: Box::new(move |log| {
                let l = (left.build)(Rc::clone(&log));
                let r = (right.build)(log);
                Inner::join(l, r)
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
        TraceRepr {
            build: Box::new(move |log| Inner::map((this.build)(log), f)),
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
        TraceRepr {
            build: Box::new(move |log| {
                let first = (this.build)(Rc::clone(&log));
                Inner::bind(first, move |v| {
                    log.borrow_mut().push(TraceEvent::BindContinuationEntered);
                    (next(v).build)(log)
                })
            }),
        }
    }
}

impl<Inner: StepAlgebra> IncAlgebra for TraceExplain<Inner>
where
    Inner::HostEffect: core::fmt::Debug,
{
    type Dep = Inner::Dep;
    type HostEffect = Inner::HostEffect;

    fn depend<'a>(dep: Self::Dep) -> Self::Repr<'a, ()>
    where
        Self: 'a,
    {
        TraceRepr {
            build: Box::new(move |log| {
                log.borrow_mut().push(TraceEvent::Depend);
                Inner::depend(dep)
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
        TraceRepr {
            build: Box::new(move |log| {
                let pre_green = slot.try_green_by_dep().map(|(_, epoch, _)| epoch);
                if let Some(epoch) = pre_green {
                    log.borrow_mut().push(TraceEvent::MemoGreen { epoch });
                }
                let log_inner = Rc::clone(&log);
                let inner_expr = Inner::memo(slot, key_fn, move || {
                    log_inner.borrow_mut().push(TraceEvent::MemoComputeEnter);
                    (make_compute().build)(log_inner)
                });
                Inner::map(inner_expr, move |mv| {
                    if pre_green.is_none() {
                        log.borrow_mut().push(TraceEvent::MemoSettled {
                            changed: mv.changed,
                            epoch: mv.epoch,
                        });
                    }
                    mv
                })
            }),
        }
    }

    fn host_effect<'a, T>(effect: Self::HostEffect) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        TraceRepr {
            build: Box::new(move |log| {
                log.borrow_mut()
                    .push(TraceEvent::HostEffect(format!("{effect:?}")));
                Inner::host_effect(effect)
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
        // Note: on_rollback 接收 &mut Self，包装器在触发时记录 RollbackFired 轨迹。
        // 为避免在 Inner 内部二次构造 Self，若需访问外部状态推荐经闭包捕获；
        // 此处按最小占位透传给 Inner::with_rollback 记录事件。
        let _ = on_rollback;
        TraceRepr {
            build: Box::new(move |log| {
                let inner = (this.build)(Rc::clone(&log));
                Inner::with_rollback(inner, move |_inner, reason| {
                    log.borrow_mut().push(TraceEvent::RollbackFired(reason));
                })
            }),
        }
    }
}

impl<Inner: StepAlgebra> StepAlgebra for TraceExplain<Inner>
where
    Inner::HostEffect: core::fmt::Debug,
{
    fn reject<'a, T>() -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        TraceRepr {
            build: Box::new(move |log| {
                log.borrow_mut().push(TraceEvent::Reject);
                Inner::reject()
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
        TraceRepr {
            build: Box::new(move |log| {
                let cond = (this.build)(Rc::clone(&log));
                let log_hit = Rc::clone(&log);
                Inner::ifte(
                    cond,
                    move |v| {
                        log_hit.borrow_mut().push(TraceEvent::IfteHitEntered);
                        (on_hit(v).build)(log_hit)
                    },
                    move || {
                        log.borrow_mut().push(TraceEvent::IfteFallbackEntered);
                        (fallback().build)(log)
                    },
                )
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
        TraceRepr {
            build: Box::new(move |log| {
                log.borrow_mut().push(TraceEvent::StepExecuted);
                Inner::step(local)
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
        TraceRepr {
            build: Box::new(move |log| {
                log.borrow_mut().push(TraceEvent::FocusParkedEntered);
                Inner::focus_parked(slot, demand, init_view)
            }),
        }
    }
}
