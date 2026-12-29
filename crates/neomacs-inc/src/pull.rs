//! 纯同步直接栈求值解释器（`PullDemandInterp`）：不依赖 `neomacs-cml` 或后台线程，
//! Green 命中走栈上 `Immediate` 严格零堆分配、零闭包调用，支持 SRFI-45 迭代蹦床推进 `FocusView`。

use crate::algebra::{CoreAlgebra, IncAlgebra, StepAlgebra};
use crate::contracts::{
    CompositeCancelCheck, DepToken, FromCycleError, IncAbort, IncSignal, NackReason, StabilizeRev,
};
use crate::slot::{IncSlot, MemoVal};
use crate::step::{FocusPlan, FocusView, LocalStep, LocalStepResult, ParkInFlightView, ParkSlot};
use core::marker::PhantomData;
use neomacs_tagless::{Expr, TaglessBase};
use smallvec::SmallVec;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

type PullRollback<'a, I> = Box<dyn FnOnce(&mut I, NackReason) + 'a>;
type PullThunkFn<'a, D, H, E, T> =
    Box<dyn FnOnce(&mut PullDemandInterp<D, H, E>) -> PullEval<'a, D, H, E, T> + 'a>;

/// 内部带依赖与回滚栈的同步求值包。
pub struct PullEval<'a, D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, T: 'a> {
    pub signal: IncSignal<T, H, E>,
    pub deps: SmallVec<[D; 4]>,
    pub rollbacks: Vec<PullRollback<'a, PullDemandInterp<D, H, E>>>,
}

/// `PullDemandInterp` 的语义域表示：
/// - `Immediate`：零堆分配栈快路径（覆盖 `pure`、`reject`、`host_effect`、Green `memo` 及其 `map`/`join` 组合）；
/// - `Thunk`：仅在真正需要访问 `&mut PullDemandInterp`（脏 `memo` 重算、`depend`、`with_rollback`、`step`、`focus_parked`）时使用。
pub enum PullRepr<'a, D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError, T: 'a> {
    Immediate {
        signal: IncSignal<T, H, E>,
        deps: SmallVec<[D; 4]>,
    },
    Thunk(PullThunkFn<'a, D, H, E, T>),
}

/// 纯同步按需增量求值解释器（不依赖 CML / Rayon，Green 命中 0 堆分配）。
pub struct PullDemandInterp<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> {
    rev: StabilizeRev,
    /// 嵌套 `memo` 作用域的依赖栈（外层提交前统一重验，保障 C3 跨节点防 Glitch）。
    dep_stack: SmallVec<[SmallVec<[D; 4]>; 4]>,
    _marker: PhantomData<(H, E)>,
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> Default
    for PullDemandInterp<D, H, E>
{
    fn default() -> Self {
        Self::new(StabilizeRev(1))
    }
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> PullDemandInterp<D, H, E> {
    pub fn new(rev: StabilizeRev) -> Self {
        Self {
            rev,
            dep_stack: SmallVec::new(),
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn rev(&self) -> StabilizeRev {
        self.rev
    }

    #[inline]
    pub fn set_rev(&mut self, rev: StabilizeRev) {
        self.rev = rev;
    }

    #[inline]
    fn abort_nack_reason(abort: &IncAbort<H, E>) -> NackReason {
        match abort {
            IncAbort::Preempted(r) => *r,
            IncAbort::NeedHostEffect(_) | IncAbort::Rejected => NackReason::LostChoice,
            IncAbort::Backend(_) => NackReason::Unwound,
        }
    }

    /// 严格 LIFO 触发回滚栈（栈顶为最内层/最晚注册的钩子）。
    fn run_rollbacks_lifo(&mut self, mut rollbacks: Vec<PullRollback<'_, Self>>, reason: NackReason) {
        while let Some(cb) = rollbacks.pop() {
            cb(self, reason);
        }
    }

    #[inline]
    fn current_deps_valid(&self) -> bool {
        self.dep_stack
            .iter()
            .all(|frame| frame.iter().all(DepToken::is_valid))
    }

    fn eval_repr<'a, T: 'a>(
        &mut self,
        repr: PullRepr<'a, D, H, E, T>,
    ) -> PullEval<'a, D, H, E, T> {
        match repr {
            PullRepr::Immediate { signal, deps } => PullEval {
                signal,
                deps,
                rollbacks: Vec::new(),
            },
            PullRepr::Thunk(f) => f(self),
        }
    }

    /// 顶层求值入口：Green 快路径严格零堆分配直返。
    pub fn eval<'a, T: 'a>(&mut self, expr: Expr<'a, Self, T>) -> IncSignal<T, H, E> {
        match expr.into_repr() {
            PullRepr::Immediate { signal, deps } => {
                if signal.is_ready() && !deps.iter().all(DepToken::is_valid) {
                    return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
                }
                signal
            }
            PullRepr::Thunk(f) => {
                let mut out = f(self);
                match &out.signal {
                    IncSignal::Abort(a) => {
                        let reason = Self::abort_nack_reason(a);
                        let rbs = core::mem::take(&mut out.rollbacks);
                        self.run_rollbacks_lifo(rbs, reason);
                        out.signal
                    }
                    IncSignal::Ready(_) => {
                        if !out.deps.iter().all(DepToken::is_valid) {
                            let rbs = core::mem::take(&mut out.rollbacks);
                            self.run_rollbacks_lifo(rbs, NackReason::Cancelled);
                            return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
                        }
                        out.signal
                    }
                    IncSignal::Degraded { .. } => out.signal,
                }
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
                    let reason = Self::abort_nack_reason(&a);
                    interp.run_rollbacks_lifo(l.rollbacks, reason);
                    return PullEval {
                        signal: IncSignal::Abort(a),
                        deps: l.deps,
                        rollbacks: Vec::new(),
                    };
                }
                let r = interp.eval_repr(right);
                if let IncSignal::Abort(b) = r.signal {
                    let reason = Self::abort_nack_reason(&b);
                    // 先按 LIFO 撤回右臂自身，再按 LIFO 撤回已完成的左臂！
                    interp.run_rollbacks_lifo(r.rollbacks, reason);
                    interp.run_rollbacks_lifo(l.rollbacks, reason);
                    return PullEval {
                        signal: IncSignal::Abort(b),
                        deps: l.deps,
                        rollbacks: Vec::new(),
                    };
                }
                l.deps.extend(r.deps);
                l.rollbacks.extend(r.rollbacks);
                PullEval {
                    signal: l.signal.tensor_join(r.signal),
                    deps: l.deps,
                    rollbacks: l.rollbacks,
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
                    rollbacks: out.rollbacks,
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
                    let second_repr = next(v);
                    let mut second = interp.eval_repr(second_repr);
                    match &second.signal {
                        IncSignal::Abort(a) => {
                            let reason = Self::abort_nack_reason(a);
                            let rbs2 = core::mem::take(&mut second.rollbacks);
                            interp.run_rollbacks_lifo(rbs2, reason);
                            interp.run_rollbacks_lifo(first.rollbacks, reason);
                            PullEval {
                                signal: second.signal,
                                deps: first.deps,
                                rollbacks: Vec::new(),
                            }
                        }
                        IncSignal::Ready(_) | IncSignal::Degraded { .. } => {
                            first.deps.extend(second.deps);
                            first.rollbacks.extend(second.rollbacks);
                            PullEval {
                                signal: second.signal,
                                deps: first.deps,
                                rollbacks: first.rollbacks,
                            }
                        }
                    }
                }
                IncSignal::Degraded { value, in_flight } => match value {
                    Some(v) => {
                        let second_repr = next(v);
                        let second = interp.eval_repr(second_repr);
                        first.deps.extend(second.deps);
                        first.rollbacks.extend(second.rollbacks);
                        let merged = match second.signal {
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
                                interp.run_rollbacks_lifo(first.rollbacks, reason);
                                return PullEval {
                                    signal: IncSignal::Abort(a),
                                    deps: first.deps,
                                    rollbacks: Vec::new(),
                                };
                            }
                        };
                        PullEval {
                            signal: merged,
                            deps: first.deps,
                            rollbacks: first.rollbacks,
                        }
                    }
                    None => PullEval {
                        signal: IncSignal::Degraded {
                            value: None,
                            in_flight,
                        },
                        deps: first.deps,
                        rollbacks: first.rollbacks,
                    },
                },
                IncSignal::Abort(a) => {
                    let reason = Self::abort_nack_reason(&a);
                    interp.run_rollbacks_lifo(first.rollbacks, reason);
                    PullEval {
                        signal: IncSignal::Abort(a),
                        deps: first.deps,
                        rollbacks: Vec::new(),
                    }
                }
            }
        }))
    }
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> IncAlgebra
    for PullDemandInterp<D, H, E>
{
    type Dep = D;
    type HostEffect = H;

    fn depend<'a>(dep: Self::Dep) -> Self::Repr<'a, ()>
    where
        Self: 'a,
    {
        if !dep.is_valid() {
            return PullRepr::Immediate {
                signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                deps: SmallVec::new(),
            };
        }
        let mut deps = SmallVec::new();
        deps.push(dep);
        PullRepr::Immediate {
            signal: IncSignal::Ready(()),
            deps,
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
            let rev = interp.rev;
            if let Some((val, epoch, dep_slice)) = slot.try_green(rev) {
                let mut deps = SmallVec::new();
                for d in dep_slice {
                    deps.push(d.clone());
                }
                return PullEval {
                    signal: IncSignal::Ready(MemoVal {
                        value: val.clone(),
                        changed: false,
                        epoch,
                    }),
                    deps,
                    rollbacks: Vec::new(),
                };
            }

            // 无环守卫检查（同 rev 重入同一 IncSlot -> CycleDetected）。
            if slot.enter_compute(rev).is_err() {
                return PullEval {
                    signal: IncSignal::Abort(IncAbort::Backend(E::cycle_detected())),
                    deps: SmallVec::new(),
                    rollbacks: Vec::new(),
                };
            }

            interp.dep_stack.push(SmallVec::new());
            let body_repr = make_compute();
            let out = interp.eval_repr(body_repr);
            let mut recorded = interp.dep_stack.pop().unwrap_or_default();
            recorded.extend(out.deps);

            match out.signal {
                IncSignal::Ready(new_val) => {
                    // 提交前统一重验全部已记录依赖（防 C3 跨 revision 菱形撕裂，fail-closed）。
                    if !recorded.iter().all(DepToken::is_valid) {
                        slot.leave_compute();
                        interp.run_rollbacks_lifo(out.rollbacks, NackReason::Cancelled);
                        return PullEval {
                            signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                            deps: SmallVec::new(),
                            rollbacks: Vec::new(),
                        };
                    }
                    let new_key = key_fn(&new_val);
                    let (stored, changed, epoch) =
                        slot.commit_with_cutoff(rev, recorded.clone(), new_val, new_key);
                    let val_cloned = stored.clone();
                    // 将本槽依赖向父事务传播，确保外层提交前也能探测上游在途撕裂。
                    if let Some(parent) = interp.dep_stack.last_mut() {
                        parent.extend(recorded.iter().cloned());
                    }
                    PullEval {
                        signal: IncSignal::Ready(MemoVal {
                            value: val_cloned,
                            changed,
                            epoch,
                        }),
                        deps: recorded,
                        rollbacks: out.rollbacks,
                    }
                }
                IncSignal::Degraded { value, in_flight } => {
                    // Degraded 绝不提交为 Green，仅透传半物化值与当前旧 epoch。
                    slot.leave_compute();
                    let epoch = slot.changed_epoch();
                    PullEval {
                        signal: IncSignal::Degraded {
                            value: value.map(|v| MemoVal {
                                value: v,
                                changed: false,
                                epoch,
                            }),
                            in_flight,
                        },
                        deps: recorded,
                        rollbacks: out.rollbacks,
                    }
                }
                IncSignal::Abort(a) => {
                    slot.leave_compute();
                    let reason = Self::abort_nack_reason(&a);
                    interp.run_rollbacks_lifo(out.rollbacks, reason);
                    PullEval {
                        signal: IncSignal::Abort(a),
                        deps: SmallVec::new(),
                        rollbacks: Vec::new(),
                    }
                }
            }
        }))
    }

    #[inline]
    fn host_effect<'a, T>(effect: Self::HostEffect) -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        PullRepr::Immediate {
            signal: IncSignal::Abort(IncAbort::NeedHostEffect(effect)),
            deps: SmallVec::new(),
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
        PullRepr::Thunk(Box::new(move |interp| {
            let mut out = interp.eval_repr(this);
            match &out.signal {
                IncSignal::Abort(a) => {
                    let reason = Self::abort_nack_reason(a);
                    let rbs = core::mem::take(&mut out.rollbacks);
                    // 严格 LIFO：先执行更内层的回滚钩子，再执行当前外层钩子！
                    interp.run_rollbacks_lifo(rbs, reason);
                    on_rollback(interp, reason);
                    PullEval {
                        signal: out.signal,
                        deps: out.deps,
                        rollbacks: Vec::new(),
                    }
                }
                IncSignal::Ready(_) | IncSignal::Degraded { .. } => {
                    // 把外层钩子插在栈底（索引 0），确保未来 `.pop()` 触发时内层严格先于外层执行！
                    out.rollbacks.insert(0, Box::new(on_rollback));
                    out
                }
            }
        }))
    }
}

impl<D: DepToken, H: Clone + Send + Sync + 'static, E: FromCycleError> StepAlgebra
    for PullDemandInterp<D, H, E>
{
    #[inline]
    fn reject<'a, T>() -> Self::Repr<'a, T>
    where
        Self: 'a,
        T: 'a,
    {
        PullRepr::Immediate {
            signal: IncSignal::Abort(IncAbort::Rejected),
            deps: SmallVec::new(),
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
        PullRepr::Thunk(Box::new(move |interp| {
            let mut cond = interp.eval_repr(this);
            match cond.signal {
                // 仅捕获 primary 的 Rejected！
                IncSignal::Abort(IncAbort::Rejected) => {
                    interp.run_rollbacks_lifo(cond.rollbacks, NackReason::LostChoice);
                    let fb = fallback();
                    interp.eval_repr(fb)
                }
                // 硬中止（NeedHostEffect / Preempted / Backend）一律穿透，绝不走 fallback！
                IncSignal::Abort(hard) => {
                    let reason = Self::abort_nack_reason(&hard);
                    interp.run_rollbacks_lifo(cond.rollbacks, reason);
                    PullEval {
                        signal: IncSignal::Abort(hard),
                        deps: cond.deps,
                        rollbacks: Vec::new(),
                    }
                }
                // 软截断承诺：主臂产出有效值即进入 on_hit，即便 on_hit 内部再 reject 也绝不回退 fallback！
                IncSignal::Ready(v) => {
                    let hit = on_hit(v);
                    let mut out = interp.eval_repr(hit);
                    match &out.signal {
                        IncSignal::Abort(a) => {
                            let reason = Self::abort_nack_reason(a);
                            let rbs = core::mem::take(&mut out.rollbacks);
                            interp.run_rollbacks_lifo(rbs, reason);
                            interp.run_rollbacks_lifo(cond.rollbacks, reason);
                            PullEval {
                                signal: out.signal,
                                deps: cond.deps,
                                rollbacks: Vec::new(),
                            }
                        }
                        IncSignal::Ready(_) | IncSignal::Degraded { .. } => {
                            cond.deps.extend(out.deps);
                            cond.rollbacks.extend(out.rollbacks);
                            PullEval {
                                signal: out.signal,
                                deps: cond.deps,
                                rollbacks: cond.rollbacks,
                            }
                        }
                    }
                }
                IncSignal::Degraded { value, in_flight } => match value {
                    Some(v) => {
                        let hit = on_hit(v);
                        let out = interp.eval_repr(hit);
                        cond.deps.extend(out.deps);
                        cond.rollbacks.extend(out.rollbacks);
                        let merged = match out.signal {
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
                                interp.run_rollbacks_lifo(cond.rollbacks, reason);
                                return PullEval {
                                    signal: IncSignal::Abort(a),
                                    deps: cond.deps,
                                    rollbacks: Vec::new(),
                                };
                            }
                        };
                        PullEval {
                            signal: merged,
                            deps: cond.deps,
                            rollbacks: cond.rollbacks,
                        }
                    }
                    None => PullEval {
                        signal: IncSignal::Degraded {
                            value: None,
                            in_flight,
                        },
                        deps: cond.deps,
                        rollbacks: cond.rollbacks,
                    },
                },
            }
        }))
    }

    fn step<'a, S>(local: S) -> Self::Repr<'a, S::Output>
    where
        Self: 'a,
        S: 'a,
        S: LocalStep<HostEffect = Self::HostEffect, Error = Self::Error>,
        S::Output: 'a,
    {
        PullRepr::Thunk(Box::new(move |interp| {
            let active_deps: SmallVec<[D; 4]> = interp
                .dep_stack
                .iter()
                .flat_map(|f| f.iter().cloned())
                .collect();
            let cancel = CompositeCancelCheck::new(Arc::new(AtomicBool::new(false)), active_deps);
            let signal = match local.run_local(&cancel) {
                LocalStepResult::Done(v) => IncSignal::Ready(v),
                LocalStepResult::Abort(a) => IncSignal::Abort(a),
            };
            PullEval {
                signal,
                deps: SmallVec::new(),
                rollbacks: Vec::new(),
            }
        }))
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
        PullRepr::Thunk(Box::new(move |interp| {
            if slot.working_view().is_none() {
                slot.sync_working_view(init_view());
            }
            let active_deps: SmallVec<[D; 4]> = interp
                .dep_stack
                .iter()
                .flat_map(|f| f.iter().cloned())
                .collect();
            let cancel = CompositeCancelCheck::new(Arc::new(AtomicBool::new(false)), active_deps);

            // 清理与新 demand 不匹配的旧离屏在途块。
            if let Some(cur) = slot.working_view().cloned() {
                slot.cancel_unmatched_chunks(
                    &|k| cur.retains_in_flight(&demand, k),
                    NackReason::Cancelled,
                );
            }

            // SRFI-45 迭代蹦床：单线程同步推进至 Satisfied 或 Abort（0 线程、0 CML）。
            loop {
                if !interp.current_deps_valid() {
                    slot.cancel_in_flight(NackReason::Cancelled);
                    return PullEval {
                        signal: IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
                        deps: SmallVec::new(),
                        rollbacks: Vec::new(),
                    };
                }
                let view = slot.working_view().expect("working_view initialized").clone();
                match view.plan_focus(&demand, &ParkInFlightView(&*slot)) {
                    FocusPlan::Satisfied => {
                        return PullEval {
                            signal: IncSignal::Ready(view),
                            deps: SmallVec::new(),
                            rollbacks: Vec::new(),
                        };
                    }
                    FocusPlan::Dispatch(chunks) => {
                        let mut cur = view;
                        for (_key, input) in chunks {
                            match V::compute_chunk(input, &cancel) {
                                Ok(out) => {
                                    let (next_view, _) = cur.merge_chunk(out);
                                    cur = next_view;
                                    slot.sync_working_view(cur.clone());
                                }
                                Err(abort) => {
                                    return PullEval {
                                        signal: IncSignal::Abort(abort),
                                        deps: SmallVec::new(),
                                        rollbacks: Vec::new(),
                                    };
                                }
                            }
                        }
                    }
                    FocusPlan::AwaitInFlight => {
                        // 若此前其他解释器留下了在途块，尽力收割；否则退化等待直到收割或取消。
                        if let Some(done) = slot.try_recv_chunk() {
                            match done.result {
                                Ok(out) => {
                                    let (next_view, _) = view.merge_chunk(out);
                                    slot.sync_working_view(next_view);
                                }
                                Err(abort) => {
                                    return PullEval {
                                        signal: IncSignal::Abort(abort),
                                        deps: SmallVec::new(),
                                        rollbacks: Vec::new(),
                                    };
                                }
                            }
                        } else if slot.in_flight_count() == 0 {
                            continue;
                        } else {
                            std::thread::yield_now();
                        }
                    }
                    FocusPlan::Abort(abort) => {
                        return PullEval {
                            signal: IncSignal::Abort(abort),
                            deps: SmallVec::new(),
                            rollbacks: Vec::new(),
                        };
                    }
                }
            }
        }))
    }
}
