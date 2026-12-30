//! 跨 crate 集成测试：验证基于 `neomacs-mlmod`（`signature!` / `module!` / `sig!` / `mdl!`）
//! 重造的 `neomacs-tagless` 完整能力：
//! - 单块多签名与继承链（`ArithAlgebra` → `CmpAlgebra`、`CoreAlgebra` → `IncAlgebra` → `StepAlgebra`）；
//! - 0 字节 ZST 模块 witness + 外部 `&mut Runner` 分离；
//! - `Expr<'a, F, T>` 跨 `EndoFunctor` 零转换互通与 `Compose` 组合；
//! - `tagless_do!(s; ...)` 零缩进绑定糖；
//! - `#[generative]` 跨作用域隔离。

use core::marker::PhantomData;
use core::mem::size_of;
use neomacs_tagless::{Compose, Expr, IdFamily, mdl, module, sig, signature, tagless_do, with_fresh};

// ============================================================================
// 场景 1：模块化算术 + 比较子代数 + EndoFunctor 变换 + 生成性隔离
// ============================================================================

signature! {
    #[generative]
    pub sig ArithAlgebra {
        type Repr<'a, T: 'a>;

        fn lit<'a>(self, value: i64) -> Expr<'a, Self::ReprF, i64>;
        fn add<'a>(
            self,
            lhs: Expr<'a, Self::ReprF, i64>,
            rhs: Expr<'a, Self::ReprF, i64>,
        ) -> Expr<'a, Self::ReprF, i64>;
        fn scale<'a, This: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            factor: i64,
        ) -> Expr<'a, Self::ReprF, i64>
        where
            This: Into<i64>;

        /// 默认派生方法（走 open recursion）。
        fn double<'a>(self, x: Expr<'a, Self::ReprF, i64>) -> Expr<'a, Self::ReprF, i64> {
            self.scale(x, 2)
        }
    }

    pub sig CmpAlgebra : ArithAlgebra {
        fn gt<'a>(
            self,
            lhs: Expr<'a, Self::ReprF, i64>,
            rhs: Expr<'a, Self::ReprF, i64>,
        ) -> Expr<'a, Self::ReprF, bool>;
    }
}

pub struct PrettyRepr<T>(pub String, PhantomData<fn() -> T>);

module! {
    pub module DirectArith : CmpAlgebra {
        type ReprF = IdFamily;

        fn lit<'a>(self, value: i64) -> Expr<'a, Self::ReprF, i64> {
            Expr(value)
        }
        fn add<'a>(
            self,
            lhs: Expr<'a, Self::ReprF, i64>,
            rhs: Expr<'a, Self::ReprF, i64>,
        ) -> Expr<'a, Self::ReprF, i64> {
            Expr(lhs.0 + rhs.0)
        }
        fn scale<'a, This: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            factor: i64,
        ) -> Expr<'a, Self::ReprF, i64>
        where
            This: Into<i64>,
        {
            Expr(this.0.into() * factor)
        }
        fn gt<'a>(
            self,
            lhs: Expr<'a, Self::ReprF, i64>,
            rhs: Expr<'a, Self::ReprF, i64>,
        ) -> Expr<'a, Self::ReprF, bool> {
            Expr(lhs.0 > rhs.0)
        }
    }

    pub module PrettyArith : CmpAlgebra {
        type Repr<'a, T: 'a> = PrettyRepr<T>;

        fn lit<'a>(self, value: i64) -> Expr<'a, Self::ReprF, i64> {
            Expr(PrettyRepr(value.to_string(), PhantomData))
        }
        fn add<'a>(
            self,
            lhs: Expr<'a, Self::ReprF, i64>,
            rhs: Expr<'a, Self::ReprF, i64>,
        ) -> Expr<'a, Self::ReprF, i64> {
            Expr(PrettyRepr(format!("({} + {})", lhs.0.0, rhs.0.0), PhantomData))
        }
        fn scale<'a, This: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            factor: i64,
        ) -> Expr<'a, Self::ReprF, i64>
        where
            This: Into<i64>,
        {
            Expr(PrettyRepr(format!("({} * {factor})", this.0.0), PhantomData))
        }
        fn gt<'a>(
            self,
            lhs: Expr<'a, Self::ReprF, i64>,
            rhs: Expr<'a, Self::ReprF, i64>,
        ) -> Expr<'a, Self::ReprF, bool> {
            Expr(PrettyRepr(format!("({} > {})", lhs.0.0, rhs.0.0), PhantomData))
        }
    }

    /// 密封 EndoFunctor：覆写 `scale` 使因子 +1，其余方法由 `include inner;` 自动差集委派。
    pub module BoostScale(inner: S: CmpAlgebra) as ScaleBooster :> CmpAlgebra with ..S {
        include inner;

        fn scale<'a, This: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            factor: i64,
        ) -> Expr<'a, Self::ReprF, i64>
        where
            This: Into<i64>,
        {
            self.inner.scale(this, factor + 1)
        }
    }
}

#[test]
fn modular_sub_algebras_and_endo_functor_sharing() {
    fn program<'a, S: CmpAlgebra + 'a>(s: S) -> Expr<'a, S::ReprF, bool>
    where
        S::ReprF: 'a,
    {
        let sum = s.scale(s.add(s.lit(2), s.lit(5)), 3);
        s.gt(sum, s.lit(20))
    }

    assert_eq!(size_of::<DirectArith>(), 0);
    assert_eq!(size_of::<PrettyArith>(), 0);
    assert_eq!(size_of::<mdl!(BoostScale(DirectArith))>(), 0);

    assert!(program(DirectArith).into_repr());
    assert_eq!(program(PrettyArith).into_repr().0, "(((2 + 5) * 3) > 20)");

    // BoostScale 保持 ReprF = IdFamily，可直接与 DirectArith 混拼 Expr，且 double() 经 open recursion 触发 factor+1
    fn make_boosted() -> sig!(CmpAlgebra with type Repr = DirectArith::Repr) {
        boost_scale(DirectArith)
    }
    let boosted = make_boosted();
    let expr_from_direct = DirectArith.lit(10);
    let doubled: i64 = boosted.double(expr_from_direct).into_repr();
    assert_eq!(doubled, 30); // 10 * (2 + 1)

    let pipe = Compose(ScaleBooster, ScaleBooster);
    let s2 = pipe.apply(DirectArith);
    assert_eq!(s2.double(DirectArith.lit(10)).into_repr(), 40); // 10 * (2 + 1 + 1)
}

// ============================================================================
// 场景 2：三层增量 + Step 代数 + 外部 `&mut Runner` + `tagless_do!(s; ...)`
// ============================================================================

#[derive(Clone, Debug)]
pub struct MockDep {
    valid: bool,
    tag: &'static str,
}

pub struct MockSlot<T, D> {
    cached: Option<T>,
    _dep: PhantomData<D>,
}

impl<T, D> MockSlot<T, D> {
    fn new() -> Self {
        Self {
            cached: None,
            _dep: PhantomData,
        }
    }
}

signature! {
    pub sig CoreAlg {
        type Repr<'a, T: 'a>;

        fn pure<'a, T: 'a>(self, value: T) -> Expr<'a, Self::ReprF, T>;
        fn join<'a, A: 'a, B: 'a>(
            self,
            left: Expr<'a, Self::ReprF, A>,
            right: Expr<'a, Self::ReprF, B>,
        ) -> Expr<'a, Self::ReprF, (A, B)>;
        fn map<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            f: impl FnOnce(A) -> B + 'a,
        ) -> Expr<'a, Self::ReprF, B>;
        fn bind<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            next: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B>;
    }

    pub sig IncAlg : CoreAlg {
        type Dep: Clone + Send + Sync + 'static;
        type Host;

        fn depend<'a>(self, dep: Self::Dep) -> Expr<'a, Self::ReprF, ()>;
        fn memo<'a, T: 'a>(
            self,
            slot: &'a mut MockSlot<T, Self::Dep>,
            make_compute: impl FnOnce() -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, T>
        where
            T: Clone + PartialEq;
        fn with_rollback<'a, T: 'a>(
            self,
            this: Expr<'a, Self::ReprF, T>,
            on_rollback: impl FnOnce(&mut Self::Host) + 'a,
        ) -> Expr<'a, Self::ReprF, T>;
    }

    pub sig StepAlg : IncAlg {
        fn reject<'a, T: 'a>(self) -> Expr<'a, Self::ReprF, T>;
        fn ifte<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            on_hit: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
            fallback: impl FnOnce() -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B>;
    }
}

#[derive(Debug, PartialEq, Eq)]
enum StepEval<T> {
    Ready(T),
    Rejected,
}

type EvalThunk<'a, T> = Box<dyn FnOnce(&mut PullRunner) -> StepEval<T> + 'a>;

pub struct EvalRepr<'a, T>(EvalThunk<'a, T>);

/// 外部 `&mut Runner`（负责托管运行期可变状态，与 0 字节 ZST 模块 witness 彻底正交）。
pub struct PullRunner {
    rollbacks: Vec<&'static str>,
}

impl PullRunner {
    fn new() -> Self {
        Self {
            rollbacks: Vec::new(),
        }
    }

    fn run<'a, T: 'a>(&mut self, expr: Expr<'a, PullModReprFamily, T>) -> StepEval<T> {
        (expr.into_repr().0)(self)
    }
}

module! {
    /// 0 字节 ZST 构造模块（一个块内写完三层签名，proc-macro 自动拆分成 3 个 impl）。
    pub module PullMod : StepAlg {
        type Repr<'a, T: 'a> = EvalRepr<'a, T>;
        type Dep = MockDep;
        type Host = PullRunner;

        fn pure<'a, T: 'a>(self, value: T) -> Expr<'a, Self::ReprF, T> {
            Expr(EvalRepr(Box::new(move |_| StepEval::Ready(value))))
        }

        fn join<'a, A: 'a, B: 'a>(
            self,
            left: Expr<'a, Self::ReprF, A>,
            right: Expr<'a, Self::ReprF, B>,
        ) -> Expr<'a, Self::ReprF, (A, B)> {
            Expr(EvalRepr(Box::new(move |r| match (left.0.0)(r) {
                StepEval::Ready(a) => match (right.0.0)(r) {
                    StepEval::Ready(b) => StepEval::Ready((a, b)),
                    StepEval::Rejected => StepEval::Rejected,
                },
                StepEval::Rejected => StepEval::Rejected,
            })))
        }

        fn map<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            f: impl FnOnce(A) -> B + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            Expr(EvalRepr(Box::new(move |r| match (this.0.0)(r) {
                StepEval::Ready(a) => StepEval::Ready(f(a)),
                StepEval::Rejected => StepEval::Rejected,
            })))
        }

        fn bind<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            next: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            Expr(EvalRepr(Box::new(move |r| match (this.0.0)(r) {
                StepEval::Ready(a) => (next(a).0.0)(r),
                StepEval::Rejected => StepEval::Rejected,
            })))
        }

        fn depend<'a>(self, dep: MockDep) -> Expr<'a, Self::ReprF, ()> {
            Expr(EvalRepr(Box::new(move |_| {
                if dep.valid {
                    StepEval::Ready(())
                } else {
                    let _ = dep.tag;
                    StepEval::Rejected
                }
            })))
        }

        fn memo<'a, T: 'a>(
            self,
            slot: &'a mut MockSlot<T, MockDep>,
            make_compute: impl FnOnce() -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, T>
        where
            T: Clone + PartialEq,
        {
            Expr(EvalRepr(Box::new(move |r| {
                if let Some(v) = &slot.cached {
                    return StepEval::Ready(v.clone());
                }
                match (make_compute().0.0)(r) {
                    StepEval::Ready(v) => {
                        slot.cached = Some(v.clone());
                        StepEval::Ready(v)
                    }
                    StepEval::Rejected => StepEval::Rejected,
                }
            })))
        }

        fn with_rollback<'a, T: 'a>(
            self,
            this: Expr<'a, Self::ReprF, T>,
            on_rollback: impl FnOnce(&mut PullRunner) + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(EvalRepr(Box::new(move |r| match (this.0.0)(r) {
                StepEval::Ready(v) => StepEval::Ready(v),
                StepEval::Rejected => {
                    on_rollback(r);
                    StepEval::Rejected
                }
            })))
        }

        fn reject<'a, T: 'a>(self) -> Expr<'a, Self::ReprF, T> {
            Expr(EvalRepr(Box::new(|_| StepEval::Rejected)))
        }

        fn ifte<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            on_hit: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
            fallback: impl FnOnce() -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B> {
            Expr(EvalRepr(Box::new(move |r| match (this.0.0)(r) {
                StepEval::Ready(a) => (on_hit(a).0.0)(r),
                StepEval::Rejected => (fallback().0.0)(r),
            })))
        }
    }
}

#[test]
fn three_layer_inc_step_with_tagless_do_and_rollback() {
    assert_eq!(size_of::<PullMod>(), 0);

    let mut runner = PullRunner::new();
    let mut slot = MockSlot::<i32, MockDep>::new();
    let s = PullMod::NEW;

    let res = {
        let slot_ref = &mut slot;
        let expr = s.ifte(
            s.with_rollback(
                tagless_do!(s;
                    do s.depend(MockDep { valid: false, tag: "dirty" });
                    x <- s.pure(10);
                    s.pure(x + 1)
                ),
                |r| r.rollbacks.push("rolled_back_fast_path"),
            ),
            move |v| s.pure(v),
            move || {
                s.memo(slot_ref, move || {
                    tagless_do!(s;
                        let base: i32 = 20;
                        (a, b) <- s.join(s.pure(base), s.pure(22));
                        s.pure(a + b)
                    )
                })
            },
        );
        runner.run(expr)
    };

    assert_eq!(res, StepEval::Ready(42));
    assert_eq!(runner.rollbacks, vec!["rolled_back_fast_path"]);
    assert_eq!(slot.cached, Some(42));
}

#[test]
fn fresh_guard_isolates_unrelated_tagless_scopes() {
    let v = with_fresh(|g| {
        let b = g.brand();
        let x = neomacs_tagless::Branded::new(b, 42i64);
        x.into_inner(b)
    });
    assert_eq!(v, 42);
}
