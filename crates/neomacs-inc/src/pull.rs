//! 纯同步直接栈求值解释器（`PullDemandInterp` 外部宿主 × 0 字节 `PullMod` ZST 模块）：
//! 不依赖 `neomacs-cml` 或后台线程，Green 命中走栈上 `Immediate` 严格零堆分配、零闭包调用；
//! `reify(unit)` 主线程原地同步调用 `unit.run(&cancel)`；`reflect` 退化为 `bind`。

use crate::algebra::{CoreAlgebra, IncAlgebra, IncInterpreter, ReflectAlgebra};
use crate::contracts::{
    CompositeCancelCheck, DepToken, FromCycleError, IncAbort, IncSignal, NackReason, RevClock,
    RevLease,
};
use crate::slot::{ForceEntry, IncSlot, MemoVal};
use crate::work::WorkUnit;
use core::marker::PhantomData;
use neomacs_mlmod::{NeverFamily, module};
use neomacs_tagless::Expr;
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

/// 纯同步按需增量求值外部宿主（不依赖 CML / Rayon，Green 命中 0 堆分配）。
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

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> IncInterpreter
    for PullDemandInterp<D, H, E>
{
    type Mod = PullMod<D, H, E>;
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> PullDemandInterp<D, H, E> {
    pub fn new(rev_lease: RevLease) -> Self {
        Self {
            rev_lease,
            dep_stack: SmallVec::new(),
            _marker: PhantomData,
        }
    }

    /// 便捷获取 0 字节 `Copy` 模块 witness（省去显式 turbofish）。
    #[inline]
    pub fn dsl(&self) -> PullMod<D, H, E> {
        PullMod::NEW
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
    pub fn eval<'a, T: 'a>(
        &mut self,
        expr: Expr<'a, PullModReprFamily<D, H, E>, T>,
    ) -> IncSignal<T, H, E> {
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

module! {
    /// 纯同步直接栈求值的 0 字节 `Copy` ZST 模块 witness。
    pub module PullMod<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> : ReflectAlgebra {
        type Repr<'a, T: 'a> = PullRepr<'a, D, H, E, T>;
        type Error = E;
        type Dep = D;
        type Effect = H;
        type PendingF = NeverFamily;

        #[inline]
        fn pure<'a, T: 'a>(self, value: T) -> Expr<'a, Self::ReprF, T> {
            Expr(PullRepr::Immediate {
                signal: IncSignal::Ready(value),
                deps: SmallVec::new(),
            })
        }

        fn join<'a, A: 'a, B: 'a>(
            self,
            left: Expr<'a, Self::ReprF, A>,
            right: Expr<'a, Self::ReprF, B>,
        ) -> Expr<'a, Self::ReprF, (A, B)> {
            Expr(match (left.into_repr(), right.into_repr()) {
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
            })
        }

        fn map<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            f: impl FnOnce(A) -> B + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            Expr(match this.into_repr() {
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
            })
        }

        fn bind<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            next: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            let this_repr = this.into_repr();
            Expr(PullRepr::Thunk(Box::new(move |interp| {
                let mut first = interp.eval_repr(this_repr);
                match first.signal {
                    IncSignal::Ready(v) => {
                        // 将前缀依赖压入活跃上下文，确保无外层 memo 时续延内 reify 也能继承取消检查。
                        let pushed = !first.deps.is_empty();
                        if pushed {
                            interp.dep_stack.push(first.deps.clone());
                        }
                        let second_repr = next(v).into_repr();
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
                            let second_repr = next(v).into_repr();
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
            })))
        }

        #[inline]
        fn ifte<'a, A: 'a, B: 'a>(
            self,
            test: Expr<'a, Self::ReprF, Option<A>>,
            on_some: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
            on_none: impl FnOnce() -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            // 值域 ifte 直接委派 bind：自然满足单次软截断、硬中止全穿透与条件依赖传承！
            self.bind(test, move |opt| match opt {
                Some(x) => on_some(x),
                None => on_none(),
            })
        }

        fn track<'a, T: 'a>(
            self,
            dep: Self::Dep,
            read: impl FnOnce() -> T + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            // 原子先验活律：若 dep 已失效，直接短路且绝不调用 read()（零堆分配）。
            if !dep.is_valid() {
                return Expr(PullRepr::Immediate {
                    signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                    deps: SmallVec::new(),
                });
            }
            Expr(PullRepr::Thunk(Box::new(move |interp| {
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
            })))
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
            // ★ 99% Green 快路径（红线 3 / 反例 C4）：
            // 直接在栈上判 Green 并返 Immediate，绝不装箱、绝不调用 `make_compute`，0 堆分配！
            if let Some((val, epoch, dep_slice)) = slot.try_green_by_dep() {
                let mut deps = SmallVec::new();
                for d in dep_slice {
                    deps.push(d.clone());
                }
                return Expr(PullRepr::Immediate {
                    signal: IncSignal::Ready(MemoVal {
                        value: val.clone(),
                        changed: false,
                        epoch,
                    }),
                    deps,
                });
            }

            Expr(PullRepr::Thunk(Box::new(move |interp| {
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
                let body_repr = make_compute().into_repr();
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
                                signal: IncSignal::Abort(IncAbort::Preempted(
                                    NackReason::Cancelled,
                                )),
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
            })))
        }

        #[inline]
        fn effect<'a, T: 'a>(self, eff: Self::Effect) -> Expr<'a, Self::ReprF, T> {
            Expr(PullRepr::Immediate {
                signal: IncSignal::Abort(IncAbort::Effect(eff)),
                deps: SmallVec::new(),
            })
        }

        fn reify<'a, W: 'a>(self, unit: W) -> Expr<'a, Self::ReprF, W::Output>
        where
            W: WorkUnit<Effect = Self::Effect, Error = Self::Error>,
        {
            Expr(PullRepr::Thunk(Box::new(move |interp| {
                let active_deps = interp.active_deps_snapshot();
                if !active_deps.iter().all(DepToken::is_valid) {
                    return PullEval {
                        signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                        deps: SmallVec::new(),
                    };
                }
                let cancel =
                    CompositeCancelCheck::new(Arc::new(AtomicBool::new(false)), active_deps);
                let signal = match unit.run(&cancel) {
                    Ok(v) => IncSignal::Ready(v),
                    Err(a) => IncSignal::Abort(a),
                };
                PullEval {
                    signal,
                    deps: SmallVec::new(),
                }
            })))
        }

        #[inline]
        fn reflect<'a, This: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            on_ready: impl FnOnce(This) -> Expr<'a, Self::ReprF, B> + 'a,
            _on_pending: impl FnOnce(Self::Pending<This>) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            // 串行解释器无帧预算超时（`PendingF = NeverFamily`），严格退化为 `bind(this, on_ready)`。
            self.bind(this, on_ready)
        }
    }
}
