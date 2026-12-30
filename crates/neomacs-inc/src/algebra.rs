//! 三层正交 Tagless Final 增量计算 ML 签名（`Core` 5 → `Inc` 3 → `Reflect` 2，共 10 个核心单词原语）。
//!
//! 全部基于 [`neomacs_mlmod::signature!`] 单块定义：
//! - **Layer 0 · [`CoreAlgebra`] (5)**：`pure` / `join` / `map` / `bind` / `ifte`（及默认方法 `or_else`）；
//! - **Layer 1 · [`IncAlgebra`] (3)**：`track` / `memo` / `effect`（及默认方法 `depend`）；
//! - **Layer 2 · [`ReflectAlgebra`] (2)**：`reify` / `reflect`（及默认方法 `reify_fn` / `reify_keyed` /
//!   `speculate` / `reflect_result` / `or_pending`，自动生成 `ReflectAlgebraFresh` / `ReflectAlgebraFreshen`）。
//!
//! 所有模块实现均为严格 0 字节 `Copy` ZST witness，表达式 [`Expr<'a, F, T>`] 仅绑定表示家族
//! `F: FamilyLt1`，天然支持高阶 Functor / `EndoFunctor` / `Compose` 与 `#[generative(Repr)]` 作用域隔离。

use crate::contracts::{CancelCheck, DepToken, IncAbort, WorkKey};
use crate::slot::{IncSlot, MemoVal};
use crate::work::{FnWork, WorkUnit};
use neomacs_mlmod::signature;
use neomacs_tagless::Expr;

/// 将外部 `&mut Runner` 执行宿主关联到其对应的 0 字节 `Copy` ZST 模块 witness。
pub trait IncInterpreter {
    type Mod: ReflectAlgebra;
}

/// 投影外部执行宿主对应的 0 字节 `Copy` ZST 模块 witness 类型（例如 `Inc::<Pull>::NEW`）。
pub type Inc<Interp> = <Interp as IncInterpreter>::Mod;

signature! {
    /// Layer 0：纯组合核心代数（5 个必需原语：`pure` / `join` / `map` / `bind` / `ifte`）。
    pub sig CoreAlgebra {
        type Repr<'a, T: 'a>;
        type Error;

        /// 包装纯常量/立即值。
        fn pure<'a, T: 'a>(self, value: T) -> Expr<'a, Self::ReprF, T>;

        /// Applicative 静态合取（AND，全系统唯一并发扇出原语）：
        /// - 并发解释器下两侧（及递归平衡树全部叶子 `reify`）同时起飞并共享同一帧截止时刻；
        /// - 任一侧触发硬中止立即短路并取消兄弟在途作业；
        /// - `Ready` 与 `Degraded` 自动经控制通道张量积合并而不取消兄弟臂。
        fn join<'a, A: 'a, B: 'a>(
            self,
            left: Expr<'a, Self::ReprF, A>,
            right: Expr<'a, Self::ReprF, B>,
        ) -> Expr<'a, Self::ReprF, (A, B)>;

        /// 对收敛值做纯变换（控制通道自动透传）。
        fn map<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            f: impl FnOnce(A) -> B + 'a,
        ) -> Expr<'a, Self::ReprF, B>;

        /// Monadic 序贯绑定（提供局部求值序、单趟值共享与前缀活跃依赖向续延自动传承）。
        fn bind<'a, A: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, A>,
            next: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B>;

        /// 值域确定性快慢路径分流（吃 `Expr<Option<A>>`，彻底消除 `reject` / `IncAbort::Rejected`）：
        /// - `test` 产出 `Some(x)` 即永久承诺进入 `on_some(x)`，绝不回溯 `on_none`；
        /// - `test` 产出 `None` 进入 `on_none()`，同时完整传承 `test` 期间登记的条件依赖；
        /// - 硬中止（`Effect` / `Preempted` / `Backend`）一律穿透；
        /// - 常规执行解释器 4 行委派 `self.bind`，同时向 `StaticExplain` /
        ///   `TraceExplain` / 紧预算解释器开放特化。
        fn ifte<'a, A: 'a, B: 'a>(
            self,
            test: Expr<'a, Self::ReprF, Option<A>>,
            on_some: impl FnOnce(A) -> Expr<'a, Self::ReprF, B> + 'a,
            on_none: impl FnOnce() -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B>;

        /// 值域有序回退（默认方法，走 open recursion）。
        #[inline]
        fn or_else<'a, A: 'a>(
            self,
            opt: Expr<'a, Self::ReprF, Option<A>>,
            fallback: impl FnOnce() -> Expr<'a, Self::ReprF, A> + 'a,
        ) -> Expr<'a, Self::ReprF, A> {
            self.ifte(opt, move |v| self.pure(v), fallback)
        }
    }

    /// Layer 1：纯增量计算代数（3 个必需原语：`track` / `memo` / `effect`）。
    pub sig IncAlgebra : CoreAlgebra {
        type Dep: DepToken;
        type Effect: Clone + Send + Sync + 'static;

        /// 原子化受控读取：先验活并将 `dep` 登记进当前事务依赖集，再执行 `read()`；
        /// 若 `dep` 已脏直接短路返回 `Abort(Preempted(Cancelled))`，`read()` 调用次数严格为 0。
        /// 并发解释器自动从活跃依赖集派生 `P0 UpstreamDirty` 抢占臂与 worker `CancelCheck`。
        fn track<'a, T: 'a>(
            self,
            dep: Self::Dep,
            read: impl FnOnce() -> T + 'a,
        ) -> Expr<'a, Self::ReprF, T>;

        /// 持久化记忆槽 + 出口 Early Cutoff + 运行期环检测：
        /// 仅在产出 `Ready` 且全依赖重验有效时提交；产出 `Degraded` 时绝不误标 Green。
        fn memo<'a, T: 'a, K: 'a>(
            self,
            slot: &'a mut IncSlot<T, Self::Dep, K>,
            key_fn: fn(&T) -> Option<K>,
            make_compute: impl FnOnce() -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, MemoVal<T>>
        where
            T: Clone + PartialEq,
            K: PartialEq;

        /// 显式代数效应中止（产出 `IncAbort::Effect`，穿透一切组合子直达安全点）。
        fn effect<'a, T: 'a>(self, eff: Self::Effect) -> Expr<'a, Self::ReprF, T>;

        /// 纯正向依赖声明（`track(dep, || ())` 的默认方法糖）。
        #[inline]
        fn depend<'a>(self, dep: Self::Dep) -> Expr<'a, Self::ReprF, ()> {
            self.track(dep, || ())
        }
    }

    /// Layer 2：具象化卸荷与投机反思代数（2 个对偶原语：`reify` / `reflect`，支持 `#[generative(Repr)]` 作用域隔离）。
    #[generative(Repr)]
    pub sig ReflectAlgebra : IncAlgebra {
        /// 解释器在无法于当前观测点兑现精确结果 `T` 时，交付给 `on_pending` 的替代知识载体：
        /// - 串行 / 强同步解释器（`PullMod` / `ImmediateMod`）：`NeverFamily`（`Infallible`，编译期证伪不可达）；
        /// - 预算 / 后台解释器（`BudgetedFrameMod` / `CoalescedBgMod` / `FastPathOnlyMod`）：`UnitFamily`（`()`）；
        /// - 静态 / 缓存 / 追踪诊断解释器：`UnitFamily` 或透传内层 `Inner::PendingF`。
        type Pending<T>;

        /// 将极简具象化纯作业 `WorkUnit` 接入计算图（唯一 `'a -> Send + 'static` 物理边界）。
        fn reify<'a, W: 'a>(self, unit: W) -> Expr<'a, Self::ReprF, W::Output>
        where
            W: WorkUnit<Effect = Self::Effect, Error = Self::Error>;

        /// 投机执行与运行态进度反思（`Result<This, Self::Pending<This>>` 的双闭包 Church encoding）。
        fn reflect<'a, This: 'a, B: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            on_ready: impl FnOnce(This) -> Expr<'a, Self::ReprF, B> + 'a,
            on_pending: impl FnOnce(Self::Pending<This>) -> Expr<'a, Self::ReprF, B> + 'a,
        ) -> Expr<'a, Self::ReprF, B>;

        /// 匿名一次性纯后台作业。
        #[inline]
        fn reify_fn<'a, O, F>(self, f: F) -> Expr<'a, Self::ReprF, O>
        where
            Self::Error: Send + 'static,
            O: Clone + Send + 'static,
            F: FnOnce(&dyn CancelCheck) -> Result<O, IncAbort<Self::Effect, Self::Error>>
                + Send
                + 'static,
        {
            self.reify(FnWork::new(None, f))
        }

        /// 具名（带 `WorkKey` 去重/跨帧接管）一次性纯后台作业。
        #[inline]
        fn reify_keyed<'a, O, F>(self, key: WorkKey, f: F) -> Expr<'a, Self::ReprF, O>
        where
            Self::Error: Send + 'static,
            O: Clone + Send + 'static,
            F: FnOnce(&dyn CancelCheck) -> Result<O, IncAbort<Self::Effect, Self::Error>>
                + Send
                + 'static,
        {
            self.reify(FnWork::new(Some(key), f))
        }

        /// 单块投机观测：预算内收敛得 `Ready(Some(v))`，超时仍在途得 `Degraded(Some(None), in_flight=true)`。
        #[inline]
        fn speculate<'a, T: 'a>(
            self,
            this: Expr<'a, Self::ReprF, T>,
        ) -> Expr<'a, Self::ReprF, Option<T>> {
            self.reflect(this, move |v| self.pure(Some(v)), move |_| self.pure(None))
        }

        /// 数据形态观察（将双闭包 Church encoding 还原为一元 `Result<T, Self::Pending<T>>`）。
        #[inline]
        fn reflect_result<'a, T: 'a>(
            self,
            this: Expr<'a, Self::ReprF, T>,
        ) -> Expr<'a, Self::ReprF, Result<T, Self::Pending<T>>>
        where
            Self::Pending<T>: 'a,
        {
            self.reflect(this, move |v| self.pure(Ok(v)), move |p| self.pure(Err(p)))
        }

        /// 整段表达式降级兜底：收敛得 `Ready(v)`，预算耗尽仍在途执行 `fallback` 并保持 `Degraded` 通道。
        #[inline]
        fn or_pending<'a, T: 'a>(
            self,
            this: Expr<'a, Self::ReprF, T>,
            fallback: impl FnOnce() -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            self.reflect(this, move |v| self.pure(v), move |_| fallback())
        }
    }
}

/// 平衡二叉树多臂合取（$O(\log N)$ 深度，基于 `pure` / `map` / `join` 纯派生）：
/// 并发解释器下所有叶子单波并发起飞并共享同一帧预算。
pub fn join_balanced<'a, S, T>(
    c: S,
    mut items: Vec<Expr<'a, S::ReprF, T>>,
) -> Expr<'a, S::ReprF, Vec<T>>
where
    S: CoreAlgebra + 'a,
    S::ReprF: 'a,
    T: 'a,
{
    match items.len() {
        0 => c.pure(Vec::new()),
        1 => c.map(items.pop().unwrap(), |x| vec![x]),
        n => {
            let right = items.split_off(n / 2);
            c.map(
                c.join(join_balanced(c, items), join_balanced(c, right)),
                |(mut l, r)| {
                    l.extend(r);
                    l
                },
            )
        }
    }
}
