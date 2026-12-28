//! 跨 crate 集成测试：以外部消费者视角验证 `neomacs-tagless` 纯 `macro_rules!` 宏集
//! 的 `$crate` 卫生性、全参数形态、多模块子代数组合、`Self -> Interp` 深度替换、
//! `postfix` 链式扩展、`tagless_do!`、`delegate_tagless_base!` 与多解释器（直求值 / Trace / StaticExplain）。

use core::marker::PhantomData;
use neomacs_tagless::{
    Dsl, Expr, TaglessBase, TaglessInterpreter, define_algebra, delegate_tagless_base, tagless_do,
};

// ============================================================================
// 场景 1：模块化算术 + 比较子代数，同一程序跑在零分配直求值与静态打印两套解释器上
// ============================================================================

define_algebra! {
    /// 基础整数算术代数（测试根代数自动继承 `TaglessBase`）。
    pub trait ArithAlgebra {
        ops = ArithOps;
        expr_ext = ArithExprExt;

        fn lit(value: i64) -> i64;
        fn add(expr lhs: i64, expr rhs: i64) -> i64;
        postfix fn scale(expr this: This, factor: i64) -> i64
        where
            This: Into<i64>;
    }
}

define_algebra! {
    /// 扩展比较子代数（测试显式超 Trait、无 `expr_ext` 与多代数共享同一 `Dsl<Interp>`）。
    pub trait CmpAlgebra: ArithAlgebra {
        ops = CmpOps;

        fn gt(expr lhs: i64, expr rhs: i64) -> bool;
    }
}

struct DirectArith;

impl TaglessBase for DirectArith {
    type Repr<'a, T: 'a>
        = T
    where
        Self: 'a;
}

impl TaglessInterpreter for DirectArith {
    type EvalError = core::convert::Infallible;

    fn eval<'a, T: 'a>(&mut self, expr: Expr<'a, Self, T>) -> Result<T, Self::EvalError>
    where
        Self: 'a,
    {
        Ok(expr.into_repr())
    }
}

impl ArithAlgebra for DirectArith {
    fn lit<'a>(value: i64) -> i64
    where
        Self: 'a,
    {
        value
    }
    fn add<'a>(lhs: i64, rhs: i64) -> i64
    where
        Self: 'a,
    {
        lhs + rhs
    }
    fn scale<'a, This>(this: This, factor: i64) -> i64
    where
        Self: 'a,
        This: 'a + Into<i64>,
    {
        this.into() * factor
    }
}

impl CmpAlgebra for DirectArith {
    fn gt<'a>(lhs: i64, rhs: i64) -> bool
    where
        Self: 'a,
    {
        lhs > rhs
    }
}

struct PrettyArith;

struct PrettyRepr<T>(String, PhantomData<fn() -> T>);

impl TaglessBase for PrettyArith {
    type Repr<'a, T: 'a>
        = PrettyRepr<T>
    where
        Self: 'a;
}

impl ArithAlgebra for PrettyArith {
    fn lit<'a>(value: i64) -> PrettyRepr<i64>
    where
        Self: 'a,
    {
        PrettyRepr(value.to_string(), PhantomData)
    }
    fn add<'a>(lhs: PrettyRepr<i64>, rhs: PrettyRepr<i64>) -> PrettyRepr<i64>
    where
        Self: 'a,
    {
        PrettyRepr(format!("({} + {})", lhs.0, rhs.0), PhantomData)
    }
    fn scale<'a, This>(this: PrettyRepr<This>, factor: i64) -> PrettyRepr<i64>
    where
        Self: 'a,
        This: 'a + Into<i64>,
    {
        PrettyRepr(format!("({} * {factor})", this.0), PhantomData)
    }
}

impl CmpAlgebra for PrettyArith {
    fn gt<'a>(lhs: PrettyRepr<i64>, rhs: PrettyRepr<i64>) -> PrettyRepr<bool>
    where
        Self: 'a,
    {
        PrettyRepr(format!("({} > {})", lhs.0, rhs.0), PhantomData)
    }
}

#[test]
fn modular_sub_algebras_share_single_dsl_handle_across_interpreters() {
    fn program<'a, I>() -> Expr<'a, I, bool>
    where
        I: CmpAlgebra + 'a,
    {
        let d = Dsl::<I>::NEW;
        let sum = d.add(d.lit(2), d.lit(5)).scale(3);
        d.gt(sum, d.lit(20))
    }

    let mut eval = DirectArith;
    assert!(eval.eval(program::<DirectArith>()).unwrap());
    assert_eq!(program::<PrettyArith>().into_repr().0, "(((2 + 5) * 3) > 20)");
}

// ============================================================================
// 场景 2：Neomacs v2.0 `Core` + `Inc` + `Step` (`LogicT` 启发) + `tagless_do!` +
//         `delegate_tagless_base!`（验证复杂泛型、`Self::Dep` 嵌套替换与三类解释器）
// ============================================================================

#[derive(Clone, Debug)]
struct MockDep {
    valid: bool,
    tag: &'static str,
}

struct MockSlot<T, D> {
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

define_algebra! {
    /// Layer 0 核心组合代数。
    pub trait CoreAlgebra {
        ops = CoreOps;
        expr_ext = CoreExprExt;

        fn pure<T>(value: T) -> T;
        fn join<A, B>(expr left: A, expr right: B) -> (A, B);
        postfix fn map<B>(expr this: This, f: impl FnOnce(This) -> B + 'a) -> B;
        postfix fn bind<B>(expr this: This, cont next(This) -> B) -> B;
    }
}

define_algebra! {
    /// Layer 1 增量计算代数（测试 `type Dep`、复杂 `&'a mut MockSlot<T, Self::Dep>` 替换、`thunk`、`where`）。
    pub trait IncAlgebra: CoreAlgebra {
        ops = IncOps;
        expr_ext = IncExprExt;

        type Dep: Clone + Send + Sync + 'static;

        fn depend(dep: Self::Dep) -> ();
        fn memo<T>(
            slot: &'a mut MockSlot<T, Self::Dep>,
            thunk make_compute: T,
        ) -> T
        where
            T: Clone + PartialEq;
        postfix fn with_rollback(
            expr this: This,
            on_rollback: impl FnOnce(&mut Self) + 'a,
        ) -> This;
    }
}

define_algebra! {
    /// Layer 2 受 Oleg `LogicT` 启发的受控软截断与公平交错代数。
    pub trait StepAlgebra: IncAlgebra {
        ops = StepOps;
        expr_ext = StepExprExt;

        fn reject<T>() -> T;
        postfix fn ifte<B>(
            expr this: This,
            cont on_hit(This) -> B,
            thunk fallback: B,
        ) -> B;
    }
}

/// 领域别名：0 字节见证句柄直接复用 `Dsl`。
type Inc<I> = Dsl<I>;

#[derive(Debug, PartialEq, Eq)]
enum StepEval<T> {
    Ready(T),
    Rejected,
}

type EvalThunk<'a, I, T> = Box<dyn FnOnce(&mut I) -> StepEval<T> + 'a>;

struct EvalRepr<'a, I, T>(EvalThunk<'a, I, T>);

struct PullInterp {
    rollbacks: Vec<&'static str>,
}

impl TaglessBase for PullInterp {
    type Repr<'a, T: 'a>
        = EvalRepr<'a, Self, T>
    where
        Self: 'a;
}

impl CoreAlgebra for PullInterp {
    fn pure<'a, T: 'a>(value: T) -> Self::Repr<'a, T> {
        EvalRepr(Box::new(move |_| StepEval::Ready(value)))
    }
    fn join<'a, A: 'a, B: 'a>(
        left: Self::Repr<'a, A>,
        right: Self::Repr<'a, B>,
    ) -> Self::Repr<'a, (A, B)> {
        EvalRepr(Box::new(move |i| match (left.0)(i) {
            StepEval::Ready(a) => match (right.0)(i) {
                StepEval::Ready(b) => StepEval::Ready((a, b)),
                StepEval::Rejected => StepEval::Rejected,
            },
            StepEval::Rejected => StepEval::Rejected,
        }))
    }
    fn map<'a, This: 'a, B: 'a>(
        this: Self::Repr<'a, This>,
        f: impl FnOnce(This) -> B + 'a,
    ) -> Self::Repr<'a, B> {
        EvalRepr(Box::new(move |i| match (this.0)(i) {
            StepEval::Ready(a) => StepEval::Ready(f(a)),
            StepEval::Rejected => StepEval::Rejected,
        }))
    }
    fn bind<'a, This: 'a, B: 'a>(
        this: Self::Repr<'a, This>,
        next: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B> {
        EvalRepr(Box::new(move |i| match (this.0)(i) {
            StepEval::Ready(a) => (next(a).0)(i),
            StepEval::Rejected => StepEval::Rejected,
        }))
    }
}

impl IncAlgebra for PullInterp {
    type Dep = MockDep;

    fn depend<'a>(dep: MockDep) -> Self::Repr<'a, ()> {
        EvalRepr(Box::new(move |_| {
            if dep.valid {
                StepEval::Ready(())
            } else {
                StepEval::Rejected
            }
        }))
    }
    fn memo<'a, T>(
        slot: &'a mut MockSlot<T, MockDep>,
        make_compute: impl FnOnce() -> Self::Repr<'a, T> + 'a,
    ) -> Self::Repr<'a, T>
    where
        T: 'a + Clone + PartialEq,
    {
        if let Some(val) = slot.cached.clone() {
            return EvalRepr(Box::new(move |_| StepEval::Ready(val)));
        }
        EvalRepr(Box::new(move |i| match (make_compute().0)(i) {
            StepEval::Ready(val) => {
                slot.cached = Some(val.clone());
                StepEval::Ready(val)
            }
            StepEval::Rejected => StepEval::Rejected,
        }))
    }
    fn with_rollback<'a, This: 'a>(
        this: Self::Repr<'a, This>,
        on_rollback: impl FnOnce(&mut Self) + 'a,
    ) -> Self::Repr<'a, This> {
        EvalRepr(Box::new(move |i| {
            let res = (this.0)(i);
            if matches!(res, StepEval::Rejected) {
                on_rollback(i);
            }
            res
        }))
    }
}

impl StepAlgebra for PullInterp {
    fn reject<'a, T: 'a>() -> Self::Repr<'a, T> {
        EvalRepr(Box::new(|_| StepEval::Rejected))
    }
    fn ifte<'a, This: 'a, B: 'a>(
        this: Self::Repr<'a, This>,
        on_hit: impl FnOnce(This) -> Self::Repr<'a, B> + 'a,
        fallback: impl FnOnce() -> Self::Repr<'a, B> + 'a,
    ) -> Self::Repr<'a, B> {
        EvalRepr(Box::new(move |i| match (this.0)(i) {
            StepEval::Ready(a) => (on_hit(a).0)(i),
            StepEval::Rejected => (fallback().0)(i),
        }))
    }
}

// 演示 `delegate_tagless_base!` + `StaticExplain`（遇 `bind` 诚实标 `DynamicContinuation`）
#[derive(Debug, PartialEq, Eq)]
enum Plan {
    Pure,
    Depend(&'static str),
    Memo(Box<Plan>),
    Join(Box<Plan>, Box<Plan>),
    Bind(Box<Plan>, &'static str),
    Ifte(Box<Plan>, &'static str, Box<Plan>),
    Reject,
}

struct PlanRepr<T>(Plan, PhantomData<fn() -> T>);

struct StaticExplain;

impl TaglessBase for StaticExplain {
    type Repr<'a, T: 'a>
        = PlanRepr<T>
    where
        Self: 'a;
}

struct ExplainWrapper<Inner>(Inner);

delegate_tagless_base!(impl<Inner: TaglessBase> for ExplainWrapper<Inner> => Inner);

impl CoreAlgebra for StaticExplain {
    fn pure<'a, T: 'a>(_: T) -> PlanRepr<T> {
        PlanRepr(Plan::Pure, PhantomData)
    }
    fn join<'a, A: 'a, B: 'a>(l: PlanRepr<A>, r: PlanRepr<B>) -> PlanRepr<(A, B)> {
        PlanRepr(Plan::Join(Box::new(l.0), Box::new(r.0)), PhantomData)
    }
    fn map<'a, This: 'a, B: 'a>(
        this: PlanRepr<This>,
        _: impl FnOnce(This) -> B + 'a,
    ) -> PlanRepr<B> {
        PlanRepr(this.0, PhantomData)
    }
    fn bind<'a, This: 'a, B: 'a>(
        this: PlanRepr<This>,
        _: impl FnOnce(This) -> PlanRepr<B> + 'a,
    ) -> PlanRepr<B> {
        PlanRepr(
            Plan::Bind(Box::new(this.0), "DynamicContinuation"),
            PhantomData,
        )
    }
}

impl IncAlgebra for StaticExplain {
    type Dep = MockDep;
    fn depend<'a>(dep: MockDep) -> PlanRepr<()>
    where
        Self: 'a,
    {
        PlanRepr(Plan::Depend(dep.tag), PhantomData)
    }
    fn memo<'a, T>(
        _: &'a mut MockSlot<T, MockDep>,
        make_compute: impl FnOnce() -> PlanRepr<T> + 'a,
    ) -> PlanRepr<T>
    where
        T: 'a + Clone + PartialEq,
    {
        PlanRepr(Plan::Memo(Box::new(make_compute().0)), PhantomData)
    }
    fn with_rollback<'a, This: 'a>(
        this: PlanRepr<This>,
        _: impl FnOnce(&mut Self) + 'a,
    ) -> PlanRepr<This> {
        this
    }
}

impl StepAlgebra for StaticExplain {
    fn reject<'a, T: 'a>() -> PlanRepr<T> {
        PlanRepr(Plan::Reject, PhantomData)
    }
    fn ifte<'a, This: 'a, B: 'a>(
        this: PlanRepr<This>,
        _: impl FnOnce(This) -> PlanRepr<B> + 'a,
        fallback: impl FnOnce() -> PlanRepr<B> + 'a,
    ) -> PlanRepr<B> {
        PlanRepr(
            Plan::Ifte(
                Box::new(this.0),
                "DynamicContinuation",
                Box::new(fallback().0),
            ),
            PhantomData,
        )
    }
}

#[test]
fn inc_step_algebras_and_tagless_do_run_on_pull_and_static_explain() {
    fn pipeline<'a, I>(
        slot: &'a mut MockSlot<i32, MockDep>,
        wal_ok: bool,
    ) -> Expr<'a, I, i32>
    where
        I: StepAlgebra<Dep = MockDep> + 'a,
    {
        let c = Inc::<I>::NEW;
        tagless_do! {
            let fast = c
                .depend(MockDep { valid: wal_ok, tag: "wal" })
                .map(|()| 10);
            let resolved = fast.ifte(move |v| c.pure(v + 5), move || c.pure(99));
            let memoized = c.memo(slot, move || resolved);
            do c.depend(MockDep { valid: true, tag: "commit" });
            base <- memoized;
            c.pure(base * 2)
        }
    }

    // 1. WAL 有效 -> 走 on_hit (10 + 5 = 15)，乘 2 得 30，slot 写入 15。
    let mut slot = MockSlot::new();
    let mut interp = PullInterp {
        rollbacks: Vec::new(),
    };
    let expr = pipeline::<PullInterp>(&mut slot, true);
    assert_eq!((expr.into_repr().0)(&mut interp), StepEval::Ready(30));
    assert_eq!(slot.cached, Some(15));
    assert!(interp.rollbacks.is_empty());

    // 2. 冷槽 + WAL 失效 -> ifte 软截断回退到 fallback (99)，乘 2 得 198。
    let mut cold = MockSlot::new();
    let expr2 = pipeline::<PullInterp>(&mut cold, false);
    assert_eq!((expr2.into_repr().0)(&mut interp), StepEval::Ready(198));
    assert_eq!(cold.cached, Some(99));

    // 2b. 直接验证 `with_rollback` 回调中的 `&mut Self -> &mut PullInterp` 替换。
    let c = Inc::<PullInterp>::NEW;
    let rb_expr = c
        .depend(MockDep {
            valid: false,
            tag: "stale",
        })
        .with_rollback(|i| i.rollbacks.push("stale-rollback"));
    assert_eq!((rb_expr.into_repr().0)(&mut interp), StepEval::Rejected);
    assert_eq!(interp.rollbacks, vec!["stale-rollback"]);

    // 3. 同一份程序交给 StaticExplain：不修改 slot，且遇 bind/ifte 诚实标记 DynamicContinuation。
    let mut explain_slot = MockSlot::new();
    let plan = pipeline::<StaticExplain>(&mut explain_slot, true).into_repr().0;
    assert_eq!(explain_slot.cached, None);
    assert_eq!(
        plan,
        Plan::Bind(Box::new(Plan::Depend("commit")), "DynamicContinuation")
    );

    // 验证 delegate_tagless_base! 共享 Repr。
    let _wrapped: <ExplainWrapper<StaticExplain> as TaglessBase>::Repr<'_, i32> =
        PlanRepr(Plan::Pure, PhantomData);
}

// ============================================================================
// 场景 3：验证 `iter_expr`、`opt_expr`、`guard_fn`、`try_guard_fn`、关联返回类型与同名参数 `expr: u32`
// ============================================================================

define_algebra! {
    /// 覆盖 `neomacs-cml` 全量高级参数种类（含 `Self::Time`/`Self::Error`/`&mut Self`）。
    pub trait CmlLikeAlgebra {
        ops = CmlLikeOps;
        expr_ext = CmlLikeExprExt;

        type Time: Copy + Ord;
        type Error;

        fn never<T>() -> T;
        fn opt<T>(opt_expr inner: T) -> T;
        fn choose<T>(iter_expr events: T) -> T;
        fn at_time<T>(at: Option<Self::Time>, expr: u32, value: T) -> T;
        fn guard<T>(guard_fn f -> T) -> T;
        fn try_guard<T>(try_guard_fn f -> T) -> T;
        postfix fn with_nack(
            expr this: This,
            on_nack: impl FnOnce(&mut Self, &'static str) + 'a,
        ) -> This;
    }
}

define_algebra! {
    /// 验证返回类型为关联类型 `Self::Payload` 并带 `where Self::Payload: 'a`。
    pub trait SourceLikeAlgebra: CmlLikeAlgebra {
        ops = SourceLikeOps;

        type Source: Copy + Eq;
        type Payload;

        fn base(src: Self::Source) -> Self::Payload
        where
            Self::Payload: 'a;
    }
}

struct MockCml {
    nacked: Vec<&'static str>,
}

type MockCmlThunk<'a, T> =
    Box<dyn FnOnce(&mut MockCml) -> Result<Option<T>, &'static str> + 'a>;

struct MockCmlRepr<'a, T>(MockCmlThunk<'a, T>);

impl TaglessBase for MockCml {
    type Repr<'a, T: 'a>
        = MockCmlRepr<'a, T>
    where
        Self: 'a;
}

impl CmlLikeAlgebra for MockCml {
    type Time = u64;
    type Error = &'static str;

    fn never<'a, T: 'a>() -> Self::Repr<'a, T> {
        MockCmlRepr(Box::new(|_| Ok(None)))
    }
    fn opt<'a, T: 'a>(inner: Option<Self::Repr<'a, T>>) -> Self::Repr<'a, T> {
        inner.unwrap_or_else(Self::never)
    }
    fn choose<'a, T: 'a>(
        events: impl IntoIterator<Item = Self::Repr<'a, T>>,
    ) -> Self::Repr<'a, T> {
        let list: Vec<_> = events.into_iter().collect();
        MockCmlRepr(Box::new(move |m| {
            for ev in list {
                if let Some(v) = (ev.0)(m)? {
                    return Ok(Some(v));
                }
            }
            Ok(None)
        }))
    }
    fn at_time<'a, T: 'a>(at: Option<u64>, expr: u32, value: T) -> Self::Repr<'a, T> {
        MockCmlRepr(Box::new(move |_| Ok((at.is_some() && expr > 0).then_some(value))))
    }
    fn guard<'a, T: 'a>(
        f: impl FnOnce(&mut Self) -> Self::Repr<'a, T> + 'a,
    ) -> Self::Repr<'a, T> {
        MockCmlRepr(Box::new(move |m| (f(m).0)(m)))
    }
    fn try_guard<'a, T: 'a>(
        f: impl FnOnce(&mut Self) -> Result<Self::Repr<'a, T>, &'static str> + 'a,
    ) -> Self::Repr<'a, T> {
        MockCmlRepr(Box::new(move |m| (f(m)?.0)(m)))
    }
    fn with_nack<'a, This: 'a>(
        this: Self::Repr<'a, This>,
        on_nack: impl FnOnce(&mut Self, &'static str) + 'a,
    ) -> Self::Repr<'a, This> {
        MockCmlRepr(Box::new(move |m| {
            let res = (this.0)(m);
            if matches!(res, Ok(None) | Err(_)) {
                on_nack(m, "nacked");
            }
            res
        }))
    }
}

impl SourceLikeAlgebra for MockCml {
    type Source = u8;
    type Payload = &'static str;

    fn base<'a>(src: u8) -> Self::Repr<'a, &'static str>
    where
        Self::Payload: 'a,
    {
        MockCmlRepr(Box::new(move |_| Ok((src == 1).then_some("hit"))))
    }
}

#[test]
fn cml_like_all_param_kinds_and_self_substitution_work_cleanly() {
    fn race<'a, I>() -> Expr<'a, I, &'static str>
    where
        I: SourceLikeAlgebra<Time = u64, Error = &'static str, Source = u8, Payload = &'static str>
            + 'a,
    {
        let c = Dsl::<I>::NEW;
        c.guard(move |_| {
            c.choose([
                c.opt(None),
                c.base(0).with_nack(|i, tag| {
                    let _ = (i, tag);
                }),
                c.try_guard(move |_| Ok(c.at_time(Some(42), 1, "deadline-hit"))),
                c.base(1),
            ])
        })
    }

    let mut m = MockCml { nacked: Vec::new() };
    let res = (race::<MockCml>().into_repr().0)(&mut m);
    assert_eq!(res, Ok(Some("deadline-hit")));

    // 显式测试 `with_nack` 回调中 `&mut Self -> &mut MockCml` 替换后可正常修改解释器状态。
    let c = Dsl::<MockCml>::NEW;
    let err_expr = c
        .try_guard::<&'static str>(|_| Err("boom"))
        .with_nack(|m, tag| m.nacked.push(tag));
    assert_eq!((err_expr.into_repr().0)(&mut m), Err("boom"));
    assert_eq!(m.nacked, vec!["nacked"]);
}
