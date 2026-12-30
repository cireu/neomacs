//! 纯同步直接栈求值解释器（`PullDemandInterp`）：不依赖 `neomacs-cml` 或后台线程，
//! Green 命中走栈上 `Immediate` 严格零堆分配、零闭包调用；
//! `reify(unit)` 主线程原地同步调用 `unit.run(&cancel)`；`reflect` 退化为 `bind`。

use crate::algebra::{CoreAlgebra, Inc, IncAlgebra, ReflectAlgebra};
use crate::contracts::{
    CompositeCancelCheck, DepToken, FromCycleError, IncAbort, IncSignal, NackReason, RevClock,
    RevLease,
};
use crate::slot::{ForceEntry, IncSlot, MemoVal};
use crate::work::WorkUnit;
use core::marker::PhantomData;
use neomacs_tagless::{Expr, TaglessBase};
use smallvec::SmallVec;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

type PullThunkFn<'a, D, H, E, T> =
    Box<dyn FnOnce(&mut PullDemandInterp<D, H, E>) -> PullEval<D, H, E, T> + 'a>;

/// 内部带依赖集的同步求值结果包。
pub struct PullEval<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, T> {
    pub signal: IncSignal<T, H, E>,
    pub deps: SmallVec<[D; 4]>,
}

/// `PullDemandInterp` 的语义域表示：
/// - `Immediate`：零堆分配栈快路径（覆盖 `pure`、`effect`、Green `memo` 及其 `map`/`join` 组合）；
/// - `Thunk`：仅在脏 `memo` 重算、`track`、`bind`、`reify`、`reflect` 时使用。
pub enum PullRepr<'a, D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, T: 'a> {
    Immediate {
        signal: IncSignal<T, H, E>,
        deps: SmallVec<[D; 4]>,
    },
    Thunk(PullThunkFn<'a, D, H, E, T>),
}

/// 纯同步按需增量求值解释器（不依赖 CML / Rayon，Green 命中 0 堆分配）。
pub struct PullDemandInterp<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> {
    rev_lease: RevLease,
    /// 活跃依赖栈（嵌套 `memo` 与 `bind`/`reflect` 前缀依赖均压栈，保障 C3 跨节点防 Glitch 与无 `memo` 取消传递）。
    dep_stack: SmallVec<[SmallVec<[D; 4]>; 4]>,
    _marker: PhantomData<(H, E)>,
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> Default
    for PullDemandInterp<D, H, E>
{
    fn default() -> Self {
        Self::new(RevClock::new().current_lease())
    }
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> PullDemandInterp<D, H, E> {
    pub fn new(rev_lease: RevLease) -> Self {
        Self {
            rev_lease,
            dep_stack: SmallVec::new(),
            _marker: PhantomData,
        }
    }

    /// 便捷获取零字节领域见证句柄（省去显式 turbofish）。
    #[inline]
    pub fn dsl(&self) -> Inc<Self> {
        Inc::NEW
    }

    #[inline]
    pub fn rev_lease(&self) -> &RevLease {
        &self.rev_lease
    }

    #[inline]
    pub fn set_rev_lease(&mut self, rev_lease: RevLease) {
        self.rev_lease = rev_lease;
    }

    #[inline]
    fn active_deps_snapshot(&self) -> SmallVec<[D; 4]> {
        self.dep_stack
            .iter()
            .flat_map(|f| f.iter().cloned())
            .collect()
    }

    fn eval_repr<'a, T: 'a>(&mut self, repr: PullRepr<'a, D, H, E, T>) -> PullEval<D, H, E, T> {
        match repr {
            PullRepr::Immediate { signal, deps } => PullEval { signal, deps },
            PullRepr::Thunk(f) => f(self),
        }
    }

    /// 顶层求值入口：Green 快路径严格零堆分配直返；若轮次租约已失效则立刻短路中止。
    pub fn eval<'a, T: 'a>(&mut self, expr: Expr<'a, Self, T>) -> IncSignal<T, H, E> {
        if !self.rev_lease.is_live() {
            return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
        }
        match expr.into_repr() {
            PullRepr::Immediate { signal, deps } => {
                if signal.is_ready()
                    && (!self.rev_lease.is_live() || !deps.iter().all(DepToken::is_valid))
                {
                    return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
                }
                signal
            }
            PullRepr::Thunk(f) => {
                let out = f(self);
                if out.signal.is_ready()
                    && (!self.rev_lease.is_live() || !out.deps.iter().all(DepToken::is_valid))
                {
                    return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
                }
                out.signal
            }
        }
    }
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> TaglessBase
    for PullDemandInterp<D, H, E>
{
    type Repr<'a, T: 'a>
        = PullRepr<'a, D, H, E, T>
    where
        Self: 'a;
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> CoreAlgebra
    for PullDemandInterp<D, H, E>
{
    type Error = E;

    #[inline]
    fn pure<'a, T>(value: T) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        PullRepr::Immediate {
            signal: IncSignal::Ready(value),
            deps: SmallVec::new(),
        }
    }

    fn join<'a, A, B>(left: Self::Repr<'a, A>, right: Self::Repr<'a, B>) -> Self::Repr<'a, (A, B)>
    where
        Self: 'a,
        A: 'a,
        B: 'a,
    {
        match (left, right) {
            (
                PullRepr::Immediate {
                    signal: s1,
                    deps: mut d1,
                },
                PullRepr::Immediate {
                    signal: s2,
                    deps: d2,
                },
            ) => {
                d1.extend(d2);
                PullRepr::Immediate {
                    signal: s1.tensor_join(s2),
                    deps: d1,
                }
            }
            (left, right) => PullRepr::Thunk(Box::new(move |interp| {
                let mut l = interp.eval_repr(left);
                if let IncSignal::Abort(a) = l.signal {
                    return PullEval {
                        signal: IncSignal::Abort(a),
                        deps: l.deps,
                    };
                }
                let r = interp.eval_repr(right);
                if let IncSignal::Abort(b) = r.signal {
                    return PullEval {
                        signal: IncSignal::Abort(b),
                        deps: l.deps,
                    };
                }
                l.deps.extend(r.deps);
                PullEval {
                    signal: l.signal.tensor_join(r.signal),
                    deps: l.deps,
                }
            })),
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
        match this {
            PullRepr::Immediate { signal, deps } => PullRepr::Immediate {
                signal: signal.map(f),
                deps,
            },
            PullRepr::Thunk(run) => PullRepr::Thunk(Box::new(move |interp| {
                let out = run(interp);
                PullEval {
                    signal: out.signal.map(f),
                    deps: out.deps,
                }
            })),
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
        PullRepr::Thunk(Box::new(move |interp| {
            let mut first = interp.eval_repr(this);
            match first.signal {
                IncSignal::Ready(v) => {
                    // 将前缀依赖压入活跃上下文，确保无外层 memo 时续延内 reify 也能继承取消检查。
                    let pushed = !first.deps.is_empty();
                    if pushed {
                        interp.dep_stack.push(first.deps.clone());
                    }
                    let second_repr = next(v);
                    let second = interp.eval_repr(second_repr);
                    if pushed {
                        let _ = interp.dep_stack.pop();
                    }
                    first.deps.extend(second.deps);
                    PullEval {
                        signal: second.signal,
                        deps: first.deps,
                    }
                }
                IncSignal::Degraded { value, in_flight } => match value {
                    Some(v) => {
                        let pushed = !first.deps.is_empty();
                        if pushed {
                            interp.dep_stack.push(first.deps.clone());
                        }
                        let second_repr = next(v);
                        let second = interp.eval_repr(second_repr);
                        if pushed {
                            let _ = interp.dep_stack.pop();
                        }
                        first.deps.extend(second.deps);
                        PullEval {
                            signal: second.signal.taint_degraded(in_flight),
                            deps: first.deps,
                        }
                    }
                    None => PullEval {
                        signal: IncSignal::Degraded {
                            value: None,
                            in_flight,
                        },
                        deps: first.deps,
                    },
                },
                IncSignal::Abort(a) => PullEval {
                    signal: IncSignal::Abort(a),
                    deps: first.deps,
                },
            }
        }))
    }

    #[inline]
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
        // 值域 ifte 直接 4 行委派 bind：自然满足单次软截断、硬中止全穿透与条件依赖传承！
        Self::bind(test, move |opt| match opt {
            Some(x) => on_some(x),
            None => on_none(),
        })
    }
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> IncAlgebra
    for PullDemandInterp<D, H, E>
{
    type Dep = D;
    type Effect = H;

    fn track<'a, T>(dep: Self::Dep, read: impl FnOnce() -> T + 'a) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        // 原子先验活律：若 dep 已失效，直接短路且绝不调用 read()（零堆分配）。
        if !dep.is_valid() {
            return PullRepr::Immediate {
                signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                deps: SmallVec::new(),
            };
        }
        PullRepr::Thunk(Box::new(move |interp| {
            if !dep.is_valid() {
                return PullEval {
                    signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                    deps: SmallVec::new(),
                };
            }
            if let Some(frame) = interp.dep_stack.last_mut() {
                frame.push(dep.clone());
            }
            let val = read();
            let mut deps = SmallVec::new();
            deps.push(dep);
            PullEval {
                signal: IncSignal::Ready(val),
                deps,
            }
        }))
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
        // ★ 99% Green 快路径（红线 3 / 反例 C4）：
        // 直接在栈上判 Green 并返 Immediate，绝不装箱、绝不调用 `make_compute`，0 堆分配！
        if let Some((val, epoch, dep_slice)) = slot.try_green_by_dep() {
            let mut deps = SmallVec::new();
            for d in dep_slice {
                deps.push(d.clone());
            }
            return PullRepr::Immediate {
                signal: IncSignal::Ready(MemoVal {
                    value: val.clone(),
                    changed: false,
                    epoch,
                }),
                deps,
            };
        }

        PullRepr::Thunk(Box::new(move |interp| {
            let guard = match slot.begin_force(&interp.rev_lease) {
                ForceEntry::Green { value, epoch, deps } => {
                    let mut out_deps = SmallVec::new();
                    for d in deps {
                        out_deps.push(d.clone());
                    }
                    return PullEval {
                        signal: IncSignal::Ready(MemoVal {
                            value: value.clone(),
                            changed: false,
                            epoch,
                        }),
                        deps: out_deps,
                    };
                }
                ForceEntry::Cycle => {
                    return PullEval {
                        signal: IncSignal::Abort(IncAbort::Backend(E::cycle_detected())),
                        deps: SmallVec::new(),
                    };
                }
                ForceEntry::Force(guard) => guard,
            };

            interp.dep_stack.push(SmallVec::new());
            let body_repr = make_compute();
            let out = interp.eval_repr(body_repr);
            let mut recorded = interp.dep_stack.pop().unwrap_or_default();
            recorded.extend(out.deps);

            match out.signal {
                IncSignal::Ready(new_val) => {
                    let new_key = key_fn(&new_val);
                    match guard.try_commit(recorded, new_val, new_key) {
                        Ok((memo, committed_deps)) => {
                            if let Some(parent) = interp.dep_stack.last_mut() {
                                parent.extend(committed_deps.iter().cloned());
                            }
                            PullEval {
                                signal: IncSignal::Ready(memo),
                                deps: committed_deps,
                            }
                        }
                        Err(_) => PullEval {
                            signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                            deps: SmallVec::new(),
                        },
                    }
                }
                IncSignal::Degraded { value, in_flight } => {
                    // Degraded 绝不提交为 Forced，由 ForceGuard 零拷贝还原 previous，优先透传半物化值或 SWR 旧值。
                    let (old_val, epoch) = guard.degrade();
                    let fallback = value.or(old_val);
                    PullEval {
                        signal: IncSignal::Degraded {
                            value: fallback.map(|v| MemoVal {
                                value: v,
                                changed: false,
                                epoch,
                            }),
                            in_flight,
                        },
                        deps: recorded,
                    }
                }
                IncSignal::Abort(a) => {
                    guard.abort();
                    PullEval {
                        signal: IncSignal::Abort(a),
                        deps: SmallVec::new(),
                    }
                }
            }
        }))
    }

    #[inline]
    fn effect<'a, T>(eff: Self::Effect) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        PullRepr::Immediate {
            signal: IncSignal::Abort(IncAbort::Effect(eff)),
            deps: SmallVec::new(),
        }
    }
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> ReflectAlgebra
    for PullDemandInterp<D, H, E>
{
    type Pending<T> = core::convert::Infallible;

    fn reify<'a, W>(unit: W) -> Self::Repr<'a, W::Output>
    where
        Self: 'a,
        W: 'a,
        W: WorkUnit<Effect = Self::Effect, Error = Self::Error>,
    {
        PullRepr::Thunk(Box::new(move |interp| {
            let active_deps = interp.active_deps_snapshot();
            if !active_deps.iter().all(DepToken::is_valid) {
                return PullEval {
                    signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                    deps: SmallVec::new(),
                };
            }
            let cancel = CompositeCancelCheck::new(Arc::new(AtomicBool::new(false)), active_deps);
            let signal = match unit.run(&cancel) {
                Ok(v) => IncSignal::Ready(v),
                Err(a) => IncSignal::Abort(a),
            };
            PullEval {
                signal,
                deps: SmallVec::new(),
            }
        }))
    }

    #[inline]
    fn reflect<'a, This, B>(
        this: Self::Repr<'a, This>,
        on_ready: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
        _on_pending: impl FnOnce(Self::Pending<This>) -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B>
    where
        Self: 'a,
        This: 'a,
        B: 'a,
    {
        // 串行解释器无帧预算超时（`Pending<T> = Infallible`），严格退化为 `bind(this, on_ready)`。
        Self::bind(this, on_ready)
    }
}
