//! 三层正交 Tagless Final 增量计算代数（`Core` 5 → `Inc` 3 → `Reflect` 2，共 10 个核心单词原语）。
//!
//! 全部基于 [`neomacs_tagless::define_algebra!`] 生成，确保程序文本零调度策略词、零领域词汇：
//! - **Layer 0 · [`CoreAlgebra`] (5)**：`pure` / `map` / `join` / `bind` / `ifte`；
//! - **Layer 1 · [`IncAlgebra`] (3)**：`track`（派生 `depend`）/ `memo` / `effect`；
//! - **Layer 2 · [`ReflectAlgebra`] (2)**：`reify` / `reflect`。

use crate::contracts::{CancelCheck, DepToken, IncAbort, WorkKey};
use crate::slot::{IncSlot, MemoVal};
use crate::work::{FnWork, WorkUnit};
use neomacs_tagless::{Dsl, Expr, TaglessBase, define_algebra};

/// 0 字节 `Copy` 领域见证句柄（`let c = Inc::<Interp>::NEW;`）。
pub type Inc<Interp> = Dsl<Interp>;

define_algebra! {
    /// Layer 0：纯组合核心代数（5 个原语：`pure` / `join` / `map` / `bind` / `ifte`）。
    pub trait CoreAlgebra: TaglessBase {
        ops = CoreOps;
        expr_ext = CoreExprExt;

        type Error;

        /// 包装纯常量/立即值。
        fn pure<T>(value: T) -> T;

        /// Applicative 静态合取（AND，全系统唯一并发扇出原语）：
        /// - 并发解释器下两侧（及递归平衡树全部叶子 `reify`）同时起飞并共享同一帧截止时刻；
        /// - 任一侧触发硬中止立即短路并取消兄弟在途作业；
        /// - `Ready` 与 `Degraded` 自动经控制通道张量积合并而不取消兄弟臂。
        fn join<A, B>(expr left: A, expr right: B) -> (A, B);

        /// 对收敛值做纯变换（控制通道自动透传）。
        postfix fn map<B>(expr this: This, f: impl FnOnce(This) -> B + 'a) -> B;

        /// Monadic 序贯绑定（提供局部求值序、单趟值共享与前缀活跃依赖向续延自动传承）。
        postfix fn bind<B>(expr this: This, cont next(This) -> B) -> B;

        /// 值域确定性快慢路径分流（吃 `Expr<Option<A>>`，彻底消除 `reject` / `IncAbort::Rejected`）：
        /// - `test` 产出 `Some(x)` 即永久承诺进入 `on_some(x)`，绝不回溯 `on_none`；
        /// - `test` 产出 `None` 进入 `on_none()`，同时完整传承 `test` 期间登记的条件依赖；
        /// - 硬中止（`Effect` / `Preempted` / `Backend`）一律穿透；
        /// - 常规执行解释器 4 行委派 `Self::bind`（零额外 `PendingNode`），同时向 `StaticExplain` /
        ///   `TraceExplain` / 紧预算解释器开放特化。
        fn ifte<A, B>(
            expr test: Option<A>,
            cont on_some(A) -> B,
            thunk on_none: B,
        ) -> B;
    }
}

define_algebra! {
    /// Layer 1：纯增量计算代数（3 个原语：`track` / `memo` / `effect`）。
    pub trait IncAlgebra: CoreAlgebra {
        ops = IncOps;
        expr_ext = IncExprExt;

        type Dep: DepToken;
        type Effect: Clone + Send + Sync + 'static;

        /// 原子化受控读取：先验活并将 `dep` 登记进当前事务依赖集，再执行 `read()`；
        /// 若 `dep` 已脏直接短路返回 `Abort(Preempted(Cancelled))`，`read()` 调用次数严格为 0。
        /// 并发解释器自动从活跃依赖集派生 `P0 UpstreamDirty` 抢占臂与 worker `CancelCheck`。
        fn track<T>(dep: Self::Dep, read: impl FnOnce() -> T + 'a) -> T;

        /// 持久化记忆槽 + 出口 Early Cutoff + 运行期环检测：
        /// 仅在产出 `Ready` 且全依赖重验有效时提交；产出 `Degraded` 时绝不误标 Green。
        fn memo<T, K>(
            slot: &'a mut IncSlot<T, Self::Dep, K>,
            key_fn: fn(&T) -> Option<K>,
            thunk make_compute: T,
        ) -> MemoVal<T>
        where
            T: Clone + PartialEq,
            K: PartialEq;

        /// 显式代数效应中止（产出 `IncAbort::Effect`，穿透一切组合子直达安全点）。
        fn effect<T>(eff: Self::Effect) -> T;
    }
}

define_algebra! {
    /// Layer 2：具象化卸荷与投机反思代数（2 个对偶原语：`reify` / `reflect`）。
    pub trait ReflectAlgebra: IncAlgebra {
        ops = ReflectOps;
        expr_ext = ReflectExprExt;

        /// 解释器在无法于当前观测点兑现精确结果 `T` 时，交付给 `on_pending` 的替代知识载体：
        /// - 串行 / 强同步解释器（`PullDemandInterp` / `ImmediateInterp`）：`Infallible`（编译期证伪不可达）；
        /// - 预算 / 后台解释器（`BudgetedFrameInterp` / `CoalescedBgInterp` / `FastPathOnlyInterp`）：`()`
        ///   （未来可按需特化为 `WakeEvent` / `Previous<T>` / `Approx<T>` / `Partial<T>`）；
        /// - 静态 / 缓存 / 追踪诊断解释器：`()` 或透传内层 `Inner::Pending<T>`。
        type Pending<T>;

        /// 将极简具象化纯作业 `WorkUnit` 接入计算图（唯一 `'a -> Send + 'static` 物理边界）：
        /// - 串行解释器原地同步调用 `unit.run(&cancel)`；
        /// - 并发解释器经私有 `FlightScope` 按 `work_key` 命中完成缓存、接管在途作业或卸荷至线程池；
        ///   预算耗尽时保留在途作业并返回 `Degraded { value: None, in_flight: true }`。
        fn reify<W>(unit: W) -> W::Output
        where
            W: WorkUnit<Effect = Self::Effect, Error = Self::Error>;

        /// 投机执行与运行态进度反思（`Result<This, Self::Pending<This>>` 的双闭包 Church encoding）：
        /// - `this` 收敛出 `Ready(a)` → 进入 `on_ready(a)`；
        /// - `this` 遇预算耗尽仍在途（`Degraded`）→ 将解释器提供的替代知识 `p: Self::Pending<This>`
        ///   交给 `on_pending(p)`“看情况”，且输出强制保真 `Degraded { in_flight: true }` 控制通道
        ///   （绝不误提交外层 `memo`）；
        /// - `this` 触发硬中止 `Abort(Preempted | Effect | Backend)` → 原样穿透，绝不吞掉；
        /// - 无预算限制解释器（`Pending<T> = Infallible`）永不进 `on_pending`，退化为 `this.bind(on_ready)`。
        postfix fn reflect<B>(
            expr this: This,
            cont on_ready(This) -> B,
            cont on_pending(Self::Pending<This>) -> B,
        ) -> B;
    }
}

// ============================================================================
// 派生语法糖（纯扩展 Trait 与自由组合子，零额外核心原语、零解释器负担）
// ============================================================================

/// Layer 0 值域分流派生后缀糖。
pub trait CoreExprDerivedExt<'a, I: CoreAlgebra + 'a, A: 'a>: Sized {
    /// 值域有序回退：`opt.or_else(|| fallback) == c.ifte(opt, |x| c.pure(x), || fallback)`。
    fn or_else(self, fallback: impl FnOnce() -> Expr<'a, I, A> + 'a) -> Expr<'a, I, A>;
}

impl<'a, I: CoreAlgebra + 'a, A: 'a> CoreExprDerivedExt<'a, I, A> for Expr<'a, I, Option<A>> {
    #[inline]
    fn or_else(self, fallback: impl FnOnce() -> Expr<'a, I, A> + 'a) -> Expr<'a, I, A> {
        let c = Inc::<I>::NEW;
        c.ifte(self, move |v| c.pure(v), fallback)
    }
}

/// Layer 1 依赖派生糖（`depend(dep) := track(dep, || ())`）。
pub trait IncDerivedOps<I: IncAlgebra> {
    /// 纯正向依赖声明（`track(dep, || ())` 的 1 行语法糖）。
    fn depend<'a>(self, dep: I::Dep) -> Expr<'a, I, ()>
    where
        I: 'a;
}

impl<I: IncAlgebra> IncDerivedOps<I> for Dsl<I> {
    #[inline]
    fn depend<'a>(self, dep: I::Dep) -> Expr<'a, I, ()>
    where
        I: 'a,
    {
        self.track(dep, || ())
    }
}

/// Layer 2 闭包式一次性作业派生糖（无需手写 `WorkUnit` 结构体）。
pub trait ReflectDerivedOps<I: ReflectAlgebra>
where
    I::Error: Send + 'static,
{
    /// 匿名一次性纯后台作业。
    fn reify_fn<'a, O, F>(self, f: F) -> Expr<'a, I, O>
    where
        I: 'a,
        O: Clone + Send + 'static,
        F: FnOnce(&dyn CancelCheck) -> Result<O, IncAbort<I::Effect, I::Error>> + Send + 'static;

    /// 具名（带 `WorkKey` 去重/跨帧接管）一次性纯后台作业。
    fn reify_keyed<'a, O, F>(self, key: WorkKey, f: F) -> Expr<'a, I, O>
    where
        I: 'a,
        O: Clone + Send + 'static,
        F: FnOnce(&dyn CancelCheck) -> Result<O, IncAbort<I::Effect, I::Error>> + Send + 'static;
}

impl<I: ReflectAlgebra> ReflectDerivedOps<I> for Dsl<I>
where
    I::Error: Send + 'static,
{
    #[inline]
    fn reify_fn<'a, O, F>(self, f: F) -> Expr<'a, I, O>
    where
        I: 'a,
        O: Clone + Send + 'static,
        F: FnOnce(&dyn CancelCheck) -> Result<O, IncAbort<I::Effect, I::Error>> + Send + 'static,
    {
        self.reify(FnWork::new(None, f))
    }

    #[inline]
    fn reify_keyed<'a, O, F>(self, key: WorkKey, f: F) -> Expr<'a, I, O>
    where
        I: 'a,
        O: Clone + Send + 'static,
        F: FnOnce(&dyn CancelCheck) -> Result<O, IncAbort<I::Effect, I::Error>> + Send + 'static,
    {
        self.reify(FnWork::new(Some(key), f))
    }
}

/// Layer 2 投机反思派生后缀糖。
pub trait ReflectExprDerivedExt<'a, I: ReflectAlgebra + 'a, T: 'a>: Sized {
    /// 单块投机观测：预算内收敛得 `Ready(Some(v))`，超时仍在途得 `Degraded(Some(None), in_flight=true)`；
    /// 与 [`join_balanced`] 组合即可天然实现单帧部分块合并。
    fn speculate(self) -> Expr<'a, I, Option<T>>;

    /// 数据形态观察（将双闭包 Church encoding 还原为一元 `Result<T, I::Pending<T>>`）：
    /// 收敛得 `Ready(Ok(v))`，未决得 `Degraded(Some(Err(pending)), in_flight=true)`。
    fn reflect_result(self) -> Expr<'a, I, Result<T, I::Pending<T>>>
    where
        I::Pending<T>: 'a;

    /// 整段表达式降级兜底：收敛得 `Ready(v)`，预算耗尽仍在途执行 `fallback` 并保持 `Degraded` 通道。
    fn or_pending(self, fallback: impl FnOnce() -> Expr<'a, I, T> + 'a) -> Expr<'a, I, T>;
}

impl<'a, I: ReflectAlgebra + 'a, T: 'a> ReflectExprDerivedExt<'a, I, T> for Expr<'a, I, T> {
    #[inline]
    fn speculate(self) -> Expr<'a, I, Option<T>> {
        let c = Inc::<I>::NEW;
        self.reflect(move |v| c.pure(Some(v)), move |_| c.pure(None))
    }

    #[inline]
    fn reflect_result(self) -> Expr<'a, I, Result<T, I::Pending<T>>>
    where
        I::Pending<T>: 'a,
    {
        let c = Inc::<I>::NEW;
        self.reflect(move |v| c.pure(Ok(v)), move |p| c.pure(Err(p)))
    }

    #[inline]
    fn or_pending(self, fallback: impl FnOnce() -> Expr<'a, I, T> + 'a) -> Expr<'a, I, T> {
        let c = Inc::<I>::NEW;
        self.reflect(move |v| c.pure(v), move |_| fallback())
    }
}

/// 平衡二叉树多臂合取（$O(\log N)$ 深度，基于 `pure` / `map` / `join` 纯派生）：
/// 并发解释器下所有叶子单波并发起飞并共享同一帧预算。
pub fn join_balanced<'a, I, T>(mut items: Vec<Expr<'a, I, T>>) -> Expr<'a, I, Vec<T>>
where
    I: CoreAlgebra + 'a,
    T: 'a,
{
    let c = Inc::<I>::NEW;
    match items.len() {
        0 => c.pure(Vec::new()),
        1 => items.pop().unwrap().map(|x| vec![x]),
        n => {
            let right = items.split_off(n / 2);
            c.join(join_balanced(items), join_balanced(right))
                .map(|(mut l, r)| {
                    l.extend(r);
                    l
                })
        }
    }
}
