//! 三层正交 Tagless Final 增量计算代数（`Core` → `Inc` → `Step`，共 4 + 4 + 4 = 12 个核心原语）。
//!
//! 全部基于 [`neomacs_tagless::define_algebra!`] 生成，确保程序文本零策略字眼，
//! 同一份表达式可无缝切换至同步栈求值、CML 并发/预算仲裁与静态/追踪/缓存诊断解释器。

use crate::contracts::DepToken;
use crate::slot::{IncSlot, MemoVal};
use crate::step::{FocusView, LocalStep, ParkSlot};
use neomacs_tagless::{Dsl, TaglessBase, define_algebra};

/// 0 字节 `Copy` 领域见证句柄（`let c = Inc::<Interp>::NEW;`）。
pub type Inc<Interp> = Dsl<Interp>;

define_algebra! {
    /// Layer 0：纯组合核心代数（零并发耦合，4 个原语：`pure` / `join` / `map` / `bind`）。
    pub trait CoreAlgebra: TaglessBase {
        ops = CoreOps;
        expr_ext = CoreExprExt;

        type Error;

        /// 包装纯常量/立即值。
        fn pure<T>(value: T) -> T;

        /// Applicative 静态合取（AND）：
        /// - 并发解释器下先推两侧外层 `plan_focus` 令独立块并发起飞，再共享同一帧预算；
        /// - 同优先级多臂下的防队头阻塞由解释器调度策略统一承担；
        /// - 任一侧触发硬中止立即短路并按 LIFO 撤回已完成兄弟臂；
        /// - `Ready` 与 `Degraded` 自动经控制通道张量积合并而不撤回兄弟臂。
        fn join<A, B>(expr left: A, expr right: B) -> (A, B);

        /// 对收敛值做纯变换（控制信号自动透传）。
        postfix fn map<B>(expr this: This, f: impl FnOnce(This) -> B + 'a) -> B;

        /// Monadic 序贯绑定（提供局部求值序与单趟值共享；动态分支处对 `StaticExplain` 为不透明边界）。
        postfix fn bind<B>(expr this: This, cont next(This) -> B) -> B;
    }
}

define_algebra! {
    /// Layer 1：纯增量计算代数（4 个原语：`depend` / `memo` / `host_effect` / `with_rollback`）。
    pub trait IncAlgebra: CoreAlgebra {
        ops = IncOps;
        expr_ext = IncExprExt;

        type Dep: DepToken;
        type HostEffect: Clone + Send + Sync + 'static;

        /// 正向依赖声明：将 `dep` 记录进当前事务作用域并即刻验活；
        /// 负向抢占由并发解释器自动派生为 CML `P0` 臂。
        fn depend(dep: Self::Dep) -> ();

        /// 持久化记忆槽 + 出口 Early Cutoff + 运行期环检测：
        /// 仅在产出 `Ready` 时提交新 `deps` 与 `epoch`；产出 `Degraded` 时保留旧脏态并透传半物化值。
        fn memo<T, K>(
            slot: &'a mut IncSlot<T, Self::Dep, K>,
            key_fn: fn(&T) -> Option<K>,
            thunk make_compute: T,
        ) -> MemoVal<T>
        where
            T: Clone + PartialEq,
            K: PartialEq;

        /// 显式声明需要退回 Step 5 主线程安全点执行的宿主副作用（产出 `IncAbort::NeedHostEffect`）。
        fn host_effect<T>(effect: Self::HostEffect) -> T;

        /// 事务内线性 LIFO 回滚钩子：仅在当前子树被兄弟臂中止、上游抢占或异常展开时触发 1 次。
        postfix fn with_rollback(
            expr this: This,
            on_rollback: impl FnOnce(&mut Self, neomacs_cml::NackReason) + 'a,
        ) -> This;
    }
}

define_algebra! {
    /// Layer 2：软截断与 Rope-Spine 聚焦停泊代数（4 个原语：`reject` / `ifte` / `step` / `focus_parked`）。
    pub trait StepAlgebra: IncAlgebra {
        ops = StepOps;
        expr_ext = StepExprExt;

        /// 快路径主动拒绝（如 `WalSlice::ResetRequired`），产出唯一可被 `ifte` 捕获的 `IncAbort::Rejected`。
        fn reject<T>() -> T;

        /// 有序软截断（Soft-Cut）：
        /// - 外层一旦产出有效值即永久承诺进入 `on_hit`，绝不回头跑 `fallback`；
        /// - **仅当 `this` 产出 `IncAbort::Rejected`** 时执行 `fallback`；
        /// - `NeedHostEffect` / `Preempted` / `Backend` 与 `on_hit` 内部失败一律穿透。
        postfix fn ifte<B>(
            expr this: This,
            cont on_hit(This) -> B,
            thunk fallback: B,
        ) -> B;

        /// 主线程轻量步进（允许借用 `'a`，不污染 `Send + 'static`；典型用于 `try_wal` 局部快路径）。
        fn step<S>(local: S) -> S::Output
        where
            S: LocalStep<HostEffect = Self::HostEffect, Error = Self::Error>,
            S::Output: 'a;

        /// Rope-Spine 跨线程/跨帧聚焦停泊（唯一跨越 `'a -> Send + 'static` 边界的抬升门）。
        fn focus_parked<V, Slot>(
            slot: &'a mut Slot,
            demand: V::Demand,
            init_view: impl FnOnce() -> V + 'a,
        ) -> V
        where
            V: FocusView<HostEffect = Self::HostEffect, Error = Self::Error>,
            Slot: ParkSlot<View = V, Dep = Self::Dep>;
    }
}
