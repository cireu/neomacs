//! 诊断解释器家族：`StaticExplain` / `CachedExplain` / `TraceExplain<Inner>`（均不依赖 CML）。

use crate::algebra::{CoreAlgebra, IncAlgebra, ReflectAlgebra};
use crate::contracts::{DepToken, FromCycleError, IncSignal, WorkKey};
use crate::slot::{IncSlot, MemoVal};
use crate::work::WorkUnit;
use core::marker::PhantomData;
use neomacs_tagless::{Expr, TaglessBase};
use std::cell::RefCell;
use std::rc::Rc;

/// 静态/缓存拓扑诊断 AST 节点（精确映射三层 10 原语）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExplainNode {
    Pure,
    Map(Box<ExplainNode>),
    Join(Box<ExplainNode>, Box<ExplainNode>),
    Bind {
        upstream: Box<ExplainNode>,
        continuation: Box<ExplainNode>,
    },
    /// 遇 `bind` 或 `ifte`/`reflect` 值续延时诚实截断（绝不伪造动态分支值）。
    DynamicContinuation,
    Ifte {
        test: Box<ExplainNode>,
        on_some: Box<ExplainNode>,
        on_none: Box<ExplainNode>,
    },
    Track,
    Memo {
        cached_hit: bool,
        body: Box<ExplainNode>,
    },
    Effect(String),
    Reify {
        work_key: Option<WorkKey>,
    },
    Reflect {
        spec: Box<ExplainNode>,
        on_ready: Box<ExplainNode>,
        on_pending: Box<ExplainNode>,
    },
}

// ============================================================================
// 1. StaticExplain：零执行、零槽位修改，展开 ifte/reflect 骨架，reify 不调 run()
// ============================================================================

/// 静态骨架表示（零执行）。
pub struct StaticRepr<T> {
    node: ExplainNode,
    _marker: PhantomData<fn() -> T>,
}

/// 纯静态拓扑分析解释器（不执行计算、不修改槽位、不依赖 CML）。
pub struct StaticExplain<D: DepToken, H, E>(PhantomData<(D, H, E)>);

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> StaticExplain<D, H, E> {
    /// 导出静态拓扑骨架。
    pub fn explain<'a, T: 'a>(expr: Expr<'a, Self, T>) -> ExplainNode {
        expr.into_repr().node
    }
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

    fn ifte<'a, A, B>(
        test: Self::Repr<'a, Option<A>>,
        _on_some: impl FnOnce(A) -> Self::Repr<'a, B> + 'a,
        on_none: impl FnOnce() -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        A: 'a,
        B: 'a,
    {
        let fb = on_none().node;
        StaticRepr {
            node: ExplainNode::Ifte {
                test: Box::new(test.node),
                on_some: Box::new(ExplainNode::DynamicContinuation),
                on_none: Box::new(fb),
            },
            _marker: PhantomData,
        }
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E> IncAlgebra
    for StaticExplain<D, H, E>
{
    type Dep = D;
    type Effect = H;

    fn track<'a, T>(_dep: Self::Dep, _read: impl FnOnce() -> T + 'a) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        StaticRepr {
            node: ExplainNode::Track,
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

    fn effect<'a, T>(eff: Self::Effect) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        StaticRepr {
            node: ExplainNode::Effect(format!("{eff:?}")),
            _marker: PhantomData,
        }
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E: Send + 'static>
    ReflectAlgebra for StaticExplain<D, H, E>
{
    type Pending<T> = ();

    fn reify<'a, W>(unit: W) -> Self::Repr<'a, W::Output>
    where
        Self: 'a,
        W: 'a,
        W: WorkUnit<Effect = Self::Effect, Error = Self::Error>,
    {
        StaticRepr {
            node: ExplainNode::Reify {
                work_key: unit.work_key(),
            },
            _marker: PhantomData,
        }
    }

    fn reflect<'a, This, B>(
        this: Self::Repr<'a, This>,
        _on_ready: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
        on_pending: impl FnOnce(Self::Pending<This>) -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        let pend = on_pending(()).node;
        StaticRepr {
            node: ExplainNode::Reflect {
                spec: Box::new(this.node),
                on_ready: Box::new(ExplainNode::DynamicContinuation),
                on_pending: Box::new(pend),
            },
            _marker: PhantomData,
        }
    }
}

// ============================================================================
// 2. CachedExplain：只读探测已有缓存值并尝试穿透 bind/ifte/reflect 展开，不触发重算、不写槽位
// ============================================================================

/// 缓存探测表示：携带静态节点与只读探测到的已有缓存值（若有）。
pub struct CachedRepr<T> {
    node: ExplainNode,
    peek: Option<T>,
}

/// 缓存探测诊断解释器：若上游槽已有缓存值则代入动态续延展开后续骨架，否则诚实退回 `DynamicContinuation`。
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

    fn ifte<'a, A, B>(
        test: Self::Repr<'a, Option<A>>,
        on_some: impl FnOnce(A) -> Self::Repr<'a, B> + 'a,
        on_none: impl FnOnce() -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        A: 'a,
        B: 'a,
    {
        let fb = on_none();
        match test.peek {
            Some(Some(x)) => {
                let hit = on_some(x);
                CachedRepr {
                    node: ExplainNode::Ifte {
                        test: Box::new(test.node),
                        on_some: Box::new(hit.node),
                        on_none: Box::new(fb.node),
                    },
                    peek: hit.peek,
                }
            }
            Some(None) => CachedRepr {
                node: ExplainNode::Ifte {
                    test: Box::new(test.node),
                    on_some: Box::new(ExplainNode::DynamicContinuation),
                    on_none: Box::new(fb.node),
                },
                peek: fb.peek,
            },
            None => CachedRepr {
                node: ExplainNode::Ifte {
                    test: Box::new(test.node),
                    on_some: Box::new(ExplainNode::DynamicContinuation),
                    on_none: Box::new(fb.node),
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
    type Effect = H;

    fn track<'a, T>(_dep: Self::Dep, _read: impl FnOnce() -> T + 'a) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        CachedRepr {
            node: ExplainNode::Track,
            peek: None,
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

    fn effect<'a, T>(eff: Self::Effect) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        CachedRepr {
            node: ExplainNode::Effect(format!("{eff:?}")),
            peek: None,
        }
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E: Send + 'static>
    ReflectAlgebra for CachedExplain<D, H, E>
{
    type Pending<T> = ();

    fn reify<'a, W>(unit: W) -> Self::Repr<'a, W::Output>
    where
        Self: 'a,
        W: 'a,
        W: WorkUnit<Effect = Self::Effect, Error = Self::Error>,
    {
        CachedRepr {
            node: ExplainNode::Reify {
                work_key: unit.work_key(),
            },
            peek: None,
        }
    }

    fn reflect<'a, This, B>(
        this: Self::Repr<'a, This>,
        on_ready: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
        on_pending: impl FnOnce(Self::Pending<This>) -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        let pend = on_pending(());
        match this.peek {
            Some(v) => {
                let ready = on_ready(v);
                CachedRepr {
                    node: ExplainNode::Reflect {
                        spec: Box::new(this.node),
                        on_ready: Box::new(ready.node),
                        on_pending: Box::new(pend.node),
                    },
                    peek: ready.peek,
                }
            }
            None => CachedRepr {
                node: ExplainNode::Reflect {
                    spec: Box::new(this.node),
                    on_ready: Box::new(ExplainNode::DynamicContinuation),
                    on_pending: Box::new(pend.node),
                },
                peek: None,
            },
        }
    }
}

// ============================================================================
// 3. TraceExplain<Inner>：运行期轨迹记录装饰器（记录真实路径、快慢命中率与投机反思命中）
// ============================================================================

/// 运行期实测追踪事件。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceEvent {
    Track,
    MemoGreen { epoch: u64 },
    MemoComputeEnter,
    MemoSettled { changed: bool, epoch: u64 },
    BindContinuationEntered,
    Effect(String),
    IfteFastHit,
    IfteFallback,
    ReifyEntered { work_key: Option<WorkKey> },
    ReflectHit,
    ReflectPending,
}

type TraceLog = Rc<RefCell<Vec<TraceEvent>>>;
type TraceBuildFn<'a, Inner, T> =
    Box<dyn FnOnce(TraceLog) -> <Inner as TaglessBase>::Repr<'a, T> + 'a>;

/// 轨迹装饰器表示：携带内层解释器原生 `Repr` 与共享运行期事件日志句柄。
pub struct TraceRepr<'a, Inner: ReflectAlgebra + 'a, T: 'a> {
    build: TraceBuildFn<'a, Inner, T>,
}

/// 运行期轨迹追踪解释器装饰器（包在任意真实执行解释器外围记录实际走过的路径）。
pub struct TraceExplain<Inner: ReflectAlgebra> {
    inner: Inner,
    events: Rc<RefCell<Vec<TraceEvent>>>,
}

impl<Inner: ReflectAlgebra> TraceExplain<Inner> {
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

/// 为包在 `CmlStrategyInterp` 外的 `TraceExplain` 提供一步到位 `eval` 便捷入口。
impl<
    'f,
    P: crate::conc::ConcPolicy,
    D: DepToken,
    H: core::fmt::Debug + Clone + Send + Sync + 'static,
    E: FromCycleError + Send + 'static,
    C: crate::conc::ConcClock,
> TraceExplain<crate::conc::CmlStrategyInterp<'f, P, D, H, E, C>>
{
    pub fn eval<'a, T: 'a>(&mut self, expr: Expr<'a, Self, T>) -> IncSignal<T, H, E>
    where
        Self: 'a,
    {
        let lowered = self.lower(expr);
        self.inner.eval(lowered)
    }
}

impl<Inner: ReflectAlgebra> TaglessBase for TraceExplain<Inner> {
    type Repr<'a, T: 'a>
        = TraceRepr<'a, Inner, T>
    where
        Self: 'a;
}

impl<Inner: ReflectAlgebra> CoreAlgebra for TraceExplain<Inner>
where
    Inner::Effect: core::fmt::Debug,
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

    fn ifte<'a, A, B>(
        test: Self::Repr<'a, Option<A>>,
        on_some: impl FnOnce(A) -> Self::Repr<'a, B> + 'a,
        on_none: impl FnOnce() -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        A: 'a,
        B: 'a,
    {
        TraceRepr {
            build: Box::new(move |log| {
                let cond = (test.build)(Rc::clone(&log));
                let log_hit = Rc::clone(&log);
                Inner::ifte(
                    cond,
                    move |v| {
                        log_hit.borrow_mut().push(TraceEvent::IfteFastHit);
                        (on_some(v).build)(log_hit)
                    },
                    move || {
                        log.borrow_mut().push(TraceEvent::IfteFallback);
                        (on_none().build)(log)
                    },
                )
            }),
        }
    }
}

impl<Inner: ReflectAlgebra> IncAlgebra for TraceExplain<Inner>
where
    Inner::Effect: core::fmt::Debug,
{
    type Dep = Inner::Dep;
    type Effect = Inner::Effect;

    fn track<'a, T>(dep: Self::Dep, read: impl FnOnce() -> T + 'a) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        TraceRepr {
            build: Box::new(move |log| {
                Inner::track(dep, move || {
                    log.borrow_mut().push(TraceEvent::Track);
                    read()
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

    fn effect<'a, T>(eff: Self::Effect) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        TraceRepr {
            build: Box::new(move |log| {
                log.borrow_mut().push(TraceEvent::Effect(format!("{eff:?}")));
                Inner::effect(eff)
            }),
        }
    }
}

impl<Inner: ReflectAlgebra> ReflectAlgebra for TraceExplain<Inner>
where
    Inner::Effect: core::fmt::Debug,
{
    type Pending<T> = Inner::Pending<T>;

    fn reify<'a, W>(unit: W) -> Self::Repr<'a, W::Output>
    where
        Self: 'a,
        W: 'a,
        W: WorkUnit<Effect = Self::Effect, Error = Self::Error>,
    {
        let key = unit.work_key();
        TraceRepr {
            build: Box::new(move |log| {
                log.borrow_mut()
                    .push(TraceEvent::ReifyEntered { work_key: key });
                Inner::reify(unit)
            }),
        }
    }

    fn reflect<'a, This, B>(
        this: Self::Repr<'a, This>,
        on_ready: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
        on_pending: impl FnOnce(Self::Pending<This>) -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        TraceRepr {
            build: Box::new(move |log| {
                let spec = (this.build)(Rc::clone(&log));
                let log_ready = Rc::clone(&log);
                Inner::reflect(
                    spec,
                    move |v| {
                        log_ready.borrow_mut().push(TraceEvent::ReflectHit);
                        (on_ready(v).build)(log_ready)
                    },
                    move |pending| {
                        log.borrow_mut().push(TraceEvent::ReflectPending);
                        (on_pending(pending).build)(log)
                    },
                )
            }),
        }
    }
}
