//! Neomacs 增量计算 Tagless Final DSL（三层 10 原语：`Core` 5 → `Inc` 3 → `Reflect` 2）
//! 与 `FlightScope` × CML 策略仲裁引擎。
//!
//! # 架构概览
//! - **零重型依赖底座**：构建于 `neomacs-mlmod`（ZST 零开销 ML 模块系统）、`neomacs-tagless`、
//!   `neomacs-cml` 与 `smallvec`，零 VM/GC/平台耦合；
//! - **三层正交 ML 签名（5 + 3 + 2 = 10 核心单词原语）**：
//!   - [`CoreAlgebra`]：`pure` / `join` / `map` / `bind` / `ifte`（及默认方法 `or_else`）；
//!   - [`IncAlgebra`]：`track` / `memo` / `effect`（及默认方法 `depend`）；
//!   - [`ReflectAlgebra`]：`reify` / `reflect`（及默认方法 `reify_fn` / `reify_keyed` / `speculate` /
//!     `reflect_result` / `or_pending`，并支持 `#[generative(Repr)]` 作用域品牌隔离）；
//! - **三态隐式控制通道**：[`IncSignal`]（`Ready` / 可合并 `Degraded` / 纯 3 态 `Abort`）；
//! - **存储与在途物理分离**：[`IncSlot`]（解耦 GC 强根释放与 Early Cutoff）× [`WorkUnit`] × 解释器私有 [`FlightScope`]；
//! - **多策略解释器（0 字节 ZST 模块 × 外部 `&mut Runner` 宿主）**：[`PullMod`] × [`PullDemandInterp`]、
//!   [`ImmediateMod`] × [`ImmediateInterp`]、[`BudgetedFrameMod`] × [`BudgetedFrameInterp`]、
//!   [`CoalescedBgMod`] × [`CoalescedBgInterp`]、[`FastPathOnlyMod`] × [`FastPathOnlyInterp`]、
//!   [`StaticExplain`]、[`CachedExplain`]、[`TraceExplainMod`] × [`TraceExplain`]；
//! - **顶层三桶宿主**：[`IncrementalWindowManager`]（Frame / Buffer / Window 三桶状态托管与全生命周期收口）。

#![recursion_limit = "256"]

pub mod algebra;
pub mod conc;
pub mod contracts;
pub mod explain;
pub mod flight;
pub mod manager;
pub mod pull;
pub mod slot;
pub mod work;

pub use algebra::{
    CoreAlgebra, CoreAlgebraEndoFunctor, CoreAlgebraFunctor, Inc, IncAlgebra,
    IncAlgebraEndoFunctor, IncAlgebraFunctor, IncInterpreter, ReflectAlgebra,
    ReflectAlgebraEndoFunctor, ReflectAlgebraFresh, ReflectAlgebraFreshen, ReflectAlgebraFunctor,
    freshen_reflect_algebra, join_balanced,
};
pub use conc::{
    BudgetedFrameInterp, BudgetedFrameMod, BudgetedFramePolicy, CmlStrategyInterp, CmlStrategyMod,
    CmlStrategyModReprFamily, CoalescedBgInterp, CoalescedBgMod, CoalescedBgPolicy, ConcClock,
    ConcPolicy, ConcRepr, CondvarWakeNotifier, FastPathOnlyInterp, FastPathOnlyMod,
    FastPathOnlyPolicy, ImmediateInterp, ImmediateMod, ImmediatePolicy, ManualClock, SystemClock,
};
pub use contracts::{
    AsBrand, AtomicDepSource, AtomicDepToken, Branded, CancelCheck, Cancelled,
    CompositeCancelCheck, DepScope, DepToken, FromCycleError, Guard, IncAbort, IncError, IncSignal,
    InvariantBrand, NackReason, NeverCancel, RevCap, RevClock, RevId, RevLease, SimpleDepScope,
    WakeNotifier, WorkKey, with_fresh, with_fresh_state, zst,
};
pub use explain::{
    CachedExplain, CachedExplainReprFamily, CachedRepr, ExplainNode, StaticExplain,
    StaticExplainReprFamily, StaticRepr, TraceEvent, TraceExplain, TraceExplainMod,
    TraceExplainModFunctor, TraceExplainModReprFamily, TraceRepr, trace_explain_mod,
};
pub use flight::{ChunkExecutor, FlightScope, InlineChunkExecutor, ThreadChunkExecutor};
pub use manager::{IncrementalWindowManager, StaleRootDroppable};
pub use pull::{PullDemandInterp, PullEval, PullMod, PullModReprFamily, PullRepr};
pub use slot::{CycleDetected, ForceEntry, ForceGuard, IncSlot, MemoVal};
pub use work::{FnWork, WorkUnit};
pub use neomacs_mlmod::{
    Compose, ConstFamily, Family1, Family2, FamilyLt1, FamilyLt2, FreshFamily, FreshFamily1,
    FreshFamily2, FreshFamilyLt2, IdFamily, NeverFamily, UnitFamily, mdl, module, sig, signature,
};
pub use neomacs_tagless::{Bound, Expr, tagless_do};
