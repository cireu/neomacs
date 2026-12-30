//! 诊断解释器家族：`StaticExplain` / `CachedExplain` / `TraceExplainMod<Inner>` × `TraceExplain<Runner>`（均不依赖 CML）。

use crate::algebra::{CoreAlgebra, IncAlgebra, IncInterpreter, ReflectAlgebra};
use crate::contracts::{DepToken, FromCycleError, IncSignal, WorkKey};
use crate::slot::{IncSlot, MemoVal};
use crate::work::WorkUnit;
use core::marker::PhantomData;
use neomacs_mlmod::{FamilyLt1, UnitFamily, module};
use neomacs_tagless::Expr;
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
// 1. StaticExplain & 2. CachedExplain（纯 0 字节 ZST ML 模块）
// ============================================================================

/// 静态骨架表示（零执行）。
pub struct StaticRepr<T> {
    node: ExplainNode,
    _marker: PhantomData<fn() -> T>,
}

/// 缓存探测表示：携带静态节点与只读探测到的已有缓存值（若有）。
pub struct CachedRepr<T> {
    node: ExplainNode,
    peek: Option<T>,
}

module! {
    /// 纯静态拓扑分析解释器（0 字节 ZST：不执行计算、不修改槽位、不依赖 CML）。
    pub module StaticExplain<
        D: DepToken,
        H: core::fmt::Debug + Clone + Send + Sync + 'static,
        E: Send + 'static,
    > : ReflectAlgebra {
        type Repr<'a, T: 'a> = StaticRepr<T>;
        type Error = E;
        type Dep = D;
        type Effect = H;
        type PendingF = UnitFamily;

        fn pure<'a, T: 'a>(self, _value: T) -> Expr<'a, Self::ReprF, T> {
            Expr(StaticRepr {
                node: ExplainNode::Pure,
                _marker: PhantomData,
            })
        }

        fn join<'a, A: 'a, B: 'a>(
            self,
            left: Expr<'a, Self::ReprF, A>,
            right: Expr<'a, Self::ReprF, B>,
        ) -> Expr<'a, Self::ReprF, (A, B)> {
            Expr(StaticRepr {
                node: ExplainNode::Join(
                    Box::new(left.into_repr().node),
                    Box::new(right.into_repr().node),
                ),
                _marker: PhantomData,
            })
        }

        fn map<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            _f: impl FnOnce(A) -> B + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            Expr(StaticRepr {
                node: ExplainNode::Map(Box::new(this.into_repr().node)),
                _marker: PhantomData,
            })
        }

        fn bind<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            _next: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            Expr(StaticRepr {
                node: ExplainNode::Bind {
                    upstream: Box::new(this.into_repr().node),
                    continuation: Box::new(ExplainNode::DynamicContinuation),
                },
                _marker: PhantomData,
            })
        }

        fn ifte<'a, A: 'a, B: 'a>(
            self,
            test: Expr<'a, Self::ReprF, Option<A>>,
            _on_some: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
            on_none: impl FnOnce() -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let fb = on_none().into_repr().node;
            Expr(StaticRepr {
                node: ExplainNode::Ifte {
                    test: Box::new(test.into_repr().node),
                    on_some: Box::new(ExplainNode::DynamicContinuation),
                    on_none: Box::new(fb),
                },
                _marker: PhantomData,
            })
        }

        fn track<'a, T: 'a>(
            self,
            _dep: Self::Dep,
            _read: impl FnOnce() -> T + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(StaticRepr {
                node: ExplainNode::Track,
                _marker: PhantomData,
            })
        }

        fn memo<'a, T: 'a, K: 'a>(
            self,
            slot: &'a mut IncSlot<T, Self::Dep, K>,
            _key_fn: fn(&T) -> Option<K>,
            make_compute: impl FnOnce() -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, MemoVal<T>>
        where
            T: Clone + PartialEq,
            K: PartialEq,
        {
            let cached_hit = slot.peek_value().is_some() && !slot.is_stale();
            let body = make_compute().into_repr().node;
            Expr(StaticRepr {
                node: ExplainNode::Memo {
                    cached_hit,
                    body: Box::new(body),
                },
                _marker: PhantomData,
            })
        }

        fn effect<'a, T: 'a>(self, eff: Self::Effect) -> Expr<'a, Self::ReprF, T> {
            Expr(StaticRepr {
                node: ExplainNode::Effect(format!("{eff:?}")),
                _marker: PhantomData,
            })
        }

        fn reify<'a, W: 'a>(self, unit: W) -> Expr<'a, Self::ReprF, W::Output>
        where
            W: WorkUnit<Effect = Self::Effect, Error = Self::Error>,
        {
            Expr(StaticRepr {
                node: ExplainNode::Reify {
                    work_key: unit.work_key(),
                },
                _marker: PhantomData,
            })
        }

        fn reflect<'a, This: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            _on_ready: impl FnOnce(This) -> Expr<'a, Self::ReprF, B> + 'a,
            on_pending: impl FnOnce(Self::Pending<This>) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let pend = on_pending(()).into_repr().node;
            Expr(StaticRepr {
                node: ExplainNode::Reflect {
                    spec: Box::new(this.into_repr().node),
                    on_ready: Box::new(ExplainNode::DynamicContinuation),
                    on_pending: Box::new(pend),
                },
                _marker: PhantomData,
            })
        }
    }

    /// 缓存探测诊断解释器（0 字节 ZST）：若上游槽已有缓存值则代入动态续延展开后续骨架，否则诚实退回 `DynamicContinuation`。
    pub module CachedExplain<
        D: DepToken,
        H: core::fmt::Debug + Clone + Send + Sync + 'static,
        E: Send + 'static,
    > : ReflectAlgebra {
        type Repr<'a, T: 'a> = CachedRepr<T>;
        type Error = E;
        type Dep = D;
        type Effect = H;
        type PendingF = UnitFamily;

        fn pure<'a, T: 'a>(self, value: T) -> Expr<'a, Self::ReprF, T> {
            Expr(CachedRepr {
                node: ExplainNode::Pure,
                peek: Some(value),
            })
        }

        fn join<'a, A: 'a, B: 'a>(
            self,
            left: Expr<'a, Self::ReprF, A>,
            right: Expr<'a, Self::ReprF, B>,
        ) -> Expr<'a, Self::ReprF, (A, B)> {
            let l = left.into_repr();
            let r = right.into_repr();
            Expr(CachedRepr {
                node: ExplainNode::Join(Box::new(l.node), Box::new(r.node)),
                peek: l.peek.zip(r.peek),
            })
        }

        fn map<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            f: impl FnOnce(A) -> B + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let r = this.into_repr();
            Expr(CachedRepr {
                node: ExplainNode::Map(Box::new(r.node)),
                peek: r.peek.map(f),
            })
        }

        fn bind<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            next: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let r = this.into_repr();
            Expr(match r.peek {
                Some(v) => {
                    let cont = next(v).into_repr();
                    CachedRepr {
                        node: ExplainNode::Bind {
                            upstream: Box::new(r.node),
                            continuation: Box::new(cont.node),
                        },
                        peek: cont.peek,
                    }
                }
                None => CachedRepr {
                    node: ExplainNode::Bind {
                        upstream: Box::new(r.node),
                        continuation: Box::new(ExplainNode::DynamicContinuation),
                    },
                    peek: None,
                },
            })
        }

        fn ifte<'a, A: 'a, B: 'a>(
            self,
            test: Expr<'a, Self::ReprF, Option<A>>,
            on_some: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
            on_none: impl FnOnce() -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let t = test.into_repr();
            let fb = on_none().into_repr();
            Expr(match t.peek {
                Some(Some(x)) => {
                    let hit = on_some(x).into_repr();
                    CachedRepr {
                        node: ExplainNode::Ifte {
                            test: Box::new(t.node),
                            on_some: Box::new(hit.node),
                            on_none: Box::new(fb.node),
                        },
                        peek: hit.peek,
                    }
                }
                Some(None) => CachedRepr {
                    node: ExplainNode::Ifte {
                        test: Box::new(t.node),
                        on_some: Box::new(ExplainNode::DynamicContinuation),
                        on_none: Box::new(fb.node),
                    },
                    peek: fb.peek,
                },
                None => CachedRepr {
                    node: ExplainNode::Ifte {
                        test: Box::new(t.node),
                        on_some: Box::new(ExplainNode::DynamicContinuation),
                        on_none: Box::new(fb.node),
                    },
                    peek: None,
                },
            })
        }

        fn track<'a, T: 'a>(
            self,
            _dep: Self::Dep,
            _read: impl FnOnce() -> T + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(CachedRepr {
                node: ExplainNode::Track,
                peek: None,
            })
        }

        fn memo<'a, T: 'a, K: 'a>(
            self,
            slot: &'a mut IncSlot<T, Self::Dep, K>,
            _key_fn: fn(&T) -> Option<K>,
            make_compute: impl FnOnce() -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, MemoVal<T>>
        where
            T: Clone + PartialEq,
            K: PartialEq,
        {
            let cached = slot.peek_value().cloned().map(|v| MemoVal {
                value: v,
                changed: false,
                epoch: slot.changed_epoch(),
            });
            let cached_hit = cached.is_some() && !slot.is_stale();
            let body = make_compute().into_repr().node;
            Expr(CachedRepr {
                node: ExplainNode::Memo {
                    cached_hit,
                    body: Box::new(body),
                },
                peek: cached,
            })
        }

        fn effect<'a, T: 'a>(self, eff: Self::Effect) -> Expr<'a, Self::ReprF, T> {
            Expr(CachedRepr {
                node: ExplainNode::Effect(format!("{eff:?}")),
                peek: None,
            })
        }

        fn reify<'a, W: 'a>(self, unit: W) -> Expr<'a, Self::ReprF, W::Output>
        where
            W: WorkUnit<Effect = Self::Effect, Error = Self::Error>,
        {
            Expr(CachedRepr {
                node: ExplainNode::Reify {
                    work_key: unit.work_key(),
                },
                peek: None,
            })
        }

        fn reflect<'a, This: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            on_ready: impl FnOnce(This) -> Expr<'a, Self::ReprF, B> + 'a,
            on_pending: impl FnOnce(Self::Pending<This>) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let r = this.into_repr();
            let pend = on_pending(()).into_repr();
            Expr(match r.peek {
                Some(v) => {
                    let ready = on_ready(v).into_repr();
                    CachedRepr {
                        node: ExplainNode::Reflect {
                            spec: Box::new(r.node),
                            on_ready: Box::new(ready.node),
                            on_pending: Box::new(pend.node),
                        },
                        peek: ready.peek,
                    }
                }
                None => CachedRepr {
                    node: ExplainNode::Reflect {
                        spec: Box::new(r.node),
                        on_ready: Box::new(ExplainNode::DynamicContinuation),
                        on_pending: Box::new(pend.node),
                    },
                    peek: None,
                },
            })
        }
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E: Send + 'static>
    StaticExplain<D, H, E>
{
    /// 导出静态拓扑骨架。
    pub fn explain<'a, T: 'a>(expr: Expr<'a, StaticExplainReprFamily<D, H, E>, T>) -> ExplainNode {
        expr.into_repr().node
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E: Send + 'static>
    IncInterpreter for StaticExplain<D, H, E>
{
    type Mod = Self;
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E: Send + 'static>
    CachedExplain<D, H, E>
{
    /// 导出带已缓存续延展开的拓扑骨架。
    pub fn explain<'a, T: 'a>(expr: Expr<'a, CachedExplainReprFamily<D, H, E>, T>) -> ExplainNode {
        expr.into_repr().node
    }
}

impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E: Send + 'static>
    IncInterpreter for CachedExplain<D, H, E>
{
    type Mod = Self;
}

// ============================================================================
// 3. TraceExplainMod<Inner>（0 字节 ZST ML Functor）× TraceExplain<Runner>（外部宿主）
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
type TraceBuildFn<'a, F, T> = Box<dyn FnOnce(TraceLog) -> Expr<'a, F, T> + 'a>;

/// 轨迹装饰器表示：携带生成内层原生 `Expr<'a, F, T>` 的构造闭包。
pub struct TraceRepr<'a, F: FamilyLt1 + 'a, T: 'a> {
    build: TraceBuildFn<'a, F, T>,
}

module! {
    /// 运行期轨迹追踪 0 字节 ZST 模块函子（包裹任意 `ReflectAlgebra` 模块）。
    pub module TraceExplainMod(inner: Inner: ReflectAlgebra) : ReflectAlgebra
    where
        Inner::Effect: core::fmt::Debug,
    {
        type Repr<'a, T: 'a> = TraceRepr<'a, Inner::ReprF, T>;
        type Error = Inner::Error;
        type Dep = Inner::Dep;
        type Effect = Inner::Effect;
        type PendingF = Inner::PendingF;

        fn pure<'a, T: 'a>(self, value: T) -> Expr<'a, Self::ReprF, T> {
            let inner = self.inner;
            Expr(TraceRepr {
                build: Box::new(move |_| inner.pure(value)),
            })
        }

        fn join<'a, A: 'a, B: 'a>(
            self,
            left: Expr<'a, Self::ReprF, A>,
            right: Expr<'a, Self::ReprF, B>,
        ) -> Expr<'a, Self::ReprF, (A, B)> {
            let inner = self.inner;
            let l_build = left.into_repr().build;
            let r_build = right.into_repr().build;
            Expr(TraceRepr {
                build: Box::new(move |log| {
                    let l = l_build(Rc::clone(&log));
                    let r = r_build(log);
                    inner.join(l, r)
                }),
            })
        }

        fn map<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            f: impl FnOnce(A) -> B + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let inner = self.inner;
            let build = this.into_repr().build;
            Expr(TraceRepr {
                build: Box::new(move |log| inner.map(build(log), f)),
            })
        }

        fn bind<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            next: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let inner = self.inner;
            let build = this.into_repr().build;
            Expr(TraceRepr {
                build: Box::new(move |log| {
                    let first = build(Rc::clone(&log));
                    inner.bind(first, move |v| {
                        log.borrow_mut().push(TraceEvent::BindContinuationEntered);
                        (next(v).into_repr().build)(log)
                    })
                }),
            })
        }

        fn ifte<'a, A: 'a, B: 'a>(
            self,
            test: Expr<'a, Self::ReprF, Option<A>>,
            on_some: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
            on_none: impl FnOnce() -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let inner = self.inner;
            let build = test.into_repr().build;
            Expr(TraceRepr {
                build: Box::new(move |log| {
                    let cond = build(Rc::clone(&log));
                    let log_hit = Rc::clone(&log);
                    inner.ifte(
                        cond,
                        move |v| {
                            log_hit.borrow_mut().push(TraceEvent::IfteFastHit);
                            (on_some(v).into_repr().build)(log_hit)
                        },
                        move || {
                            log.borrow_mut().push(TraceEvent::IfteFallback);
                            (on_none().into_repr().build)(log)
                        },
                    )
                }),
            })
        }

        fn track<'a, T: 'a>(
            self,
            dep: Self::Dep,
            read: impl FnOnce() -> T + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            let inner = self.inner;
            Expr(TraceRepr {
                build: Box::new(move |log| {
                    inner.track(dep, move || {
                        log.borrow_mut().push(TraceEvent::Track);
                        read()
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
            let inner = self.inner;
            Expr(TraceRepr {
                build: Box::new(move |log| {
                    let pre_green = slot.try_green_by_dep().map(|(_, epoch, _)| epoch);
                    if let Some(epoch) = pre_green {
                        log.borrow_mut().push(TraceEvent::MemoGreen { epoch });
                    }
                    let log_inner = Rc::clone(&log);
                    let inner_expr = inner.memo(slot, key_fn, move || {
                        log_inner.borrow_mut().push(TraceEvent::MemoComputeEnter);
                        (make_compute().into_repr().build)(log_inner)
                    });
                    inner.map(inner_expr, move |mv| {
                        if pre_green.is_none() {
                            log.borrow_mut().push(TraceEvent::MemoSettled {
                                changed: mv.changed,
                                epoch: mv.epoch,
                            });
                        }
                        mv
                    })
                }),
            })
        }

        fn effect<'a, T: 'a>(self, eff: Self::Effect) -> Expr<'a, Self::ReprF, T> {
            let inner = self.inner;
            Expr(TraceRepr {
                build: Box::new(move |log| {
                    log.borrow_mut().push(TraceEvent::Effect(format!("{eff:?}")));
                    inner.effect(eff)
                }),
            })
        }

        fn reify<'a, W: 'a>(self, unit: W) -> Expr<'a, Self::ReprF, W::Output>
        where
            W: WorkUnit<Effect = Self::Effect, Error = Self::Error>,
        {
            let inner = self.inner;
            let key = unit.work_key();
            Expr(TraceRepr {
                build: Box::new(move |log| {
                    log.borrow_mut()
                        .push(TraceEvent::ReifyEntered { work_key: key });
                    inner.reify(unit)
                }),
            })
        }

        fn reflect<'a, This: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            on_ready: impl FnOnce(This) -> Expr<'a, Self::ReprF, B> + 'a,
            on_pending: impl FnOnce(Self::Pending<This>) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let inner = self.inner;
            let build = this.into_repr().build;
            Expr(TraceRepr {
                build: Box::new(move |log| {
                    let spec = build(Rc::clone(&log));
                    let log_ready = Rc::clone(&log);
                    inner.reflect(
                        spec,
                        move |v| {
                            log_ready.borrow_mut().push(TraceEvent::ReflectHit);
                            (on_ready(v).into_repr().build)(log_ready)
                        },
                        move |pending| {
                            log.borrow_mut().push(TraceEvent::ReflectPending);
                            (on_pending(pending).into_repr().build)(log)
                        },
                    )
                }),
            })
        }
    }
}

/// 运行期轨迹追踪外部宿主（包在任意真实执行解释器宿主外围记录实际走过的路径）。
pub struct TraceExplain<Runner> {
    inner: Runner,
    events: Rc<RefCell<Vec<TraceEvent>>>,
}

impl<Runner: IncInterpreter> IncInterpreter for TraceExplain<Runner>
where
    <Runner::Mod as IncAlgebra>::Effect: core::fmt::Debug,
{
    type Mod = TraceExplainMod<Runner::Mod>;
}

impl<Runner> TraceExplain<Runner> {
    pub fn new(inner: Runner) -> Self {
        Self {
            inner,
            events: Rc::new(RefCell::new(Vec::new())),
        }
    }

    pub fn inner(&self) -> &Runner {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut Runner {
        &mut self.inner
    }

    pub fn events(&self) -> Vec<TraceEvent> {
        self.events.borrow().clone()
    }

    pub fn clear_events(&mut self) {
        self.events.borrow_mut().clear();
    }

    /// 便捷获取 0 字节轨迹追踪模块 witness。
    #[inline]
    pub fn dsl(&self) -> TraceExplainMod<Runner::Mod>
    where
        Runner: IncInterpreter,
        Runner::Mod: Default,
        <Runner::Mod as IncAlgebra>::Effect: core::fmt::Debug,
    {
        TraceExplainMod::new(Runner::Mod::default())
    }

    /// 将追踪表达式降低为内层解释器的原生 `Expr`，以便交给内层 `eval` 执行并同步收集轨迹。
    pub fn lower<'a, T: 'a>(
        &mut self,
        expr: Expr<'a, TraceExplainModReprFamily<Runner::Mod>, T>,
    ) -> Expr<'a, <Runner::Mod as CoreAlgebra>::ReprF, T>
    where
        Runner: IncInterpreter,
        Runner::Mod: 'a,
        <Runner::Mod as IncAlgebra>::Effect: core::fmt::Debug,
    {
        let log = Rc::clone(&self.events);
        (expr.into_repr().build)(log)
    }
}

/// 为包在 `PullDemandInterp` 外的 `TraceExplain` 提供一步到位 `eval` 便捷入口。
impl<D: DepToken, H: core::fmt::Debug + Clone + Send + Sync + 'static, E: FromCycleError>
    TraceExplain<crate::pull::PullDemandInterp<D, H, E>>
{
    pub fn eval<'a, T: 'a>(
        &mut self,
        expr: Expr<'a, TraceExplainModReprFamily<crate::pull::PullMod<D, H, E>>, T>,
    ) -> IncSignal<T, H, E> {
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
    pub fn eval<'a, T: 'a>(
        &mut self,
        expr: Expr<'a, TraceExplainModReprFamily<crate::conc::CmlStrategyMod<'f, P, D, H, E, C>>, T>,
    ) -> IncSignal<T, H, E>
    where
        Self: 'a,
    {
        let lowered = self.lower(expr);
        self.inner.eval(lowered)
    }
}
