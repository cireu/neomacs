//! Neomacs 增量计算 Tagless Final DSL（三层 10 原语：`Core` 5 → `Inc` 3 → `Reflect` 2）
//! 与 `FlightScope` × CML 策略仲裁引擎。
//!
//! # 架构概览
//! - **零重型依赖底座**：仅依赖 `neomacs-tagless`、`neomacs-cml` 与 `smallvec`，零 VM/GC/平台耦合；
//! - **三层正交代数（5 + 3 + 2 = 10 核心单词原语）**：
//!   - [`CoreAlgebra`]：`pure` / `join` / `map` / `bind` / `ifte`；
//!   - [`IncAlgebra`]：`track`（派生 `depend`）/ `memo` / `effect`；
//!   - [`ReflectAlgebra`]：`reify` / `reflect`；
//! - **三态隐式控制通道**：[`IncSignal`]（`Ready` / 可合并 `Degraded` / 纯 3 态 `Abort`）；
//! - **存储与在途物理分离**：[`IncSlot`]（解耦 GC 强根释放与 Early Cutoff）× [`WorkUnit`] × 解释器私有 [`FlightScope`]；
//! - **多策略解释器**：[`PullDemandInterp`]、[`ImmediateInterp`]、[`BudgetedFrameInterp`]、
//!   [`CoalescedBgInterp`]、[`StaticExplain`]、[`CachedExplain`]、[`TraceExplain`]；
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
    CoreAlgebra, CoreExprDerivedExt, CoreExprExt, CoreOps, Inc, IncAlgebra, IncDerivedOps,
    IncExprExt, IncOps, ReflectAlgebra, ReflectDerivedOps, ReflectExprDerivedExt, ReflectExprExt,
    ReflectOps, join_balanced,
};
pub use conc::{
    BudgetedFrameInterp, BudgetedFramePolicy, CmlStrategyInterp, CoalescedBgInterp,
    CoalescedBgPolicy, ConcClock, ConcPolicy, ConcRepr, CondvarWakeNotifier, FastPathOnlyInterp,
    FastPathOnlyPolicy, ImmediateInterp, ImmediatePolicy, ManualClock, SystemClock,
};
pub use contracts::{
    AtomicDepSource, AtomicDepToken, CancelCheck, Cancelled, CompositeCancelCheck, DepScope,
    DepToken, FromCycleError, IncAbort, IncError, IncSignal, InvariantBrand, NackReason,
    NeverCancel, RevCap, RevClock, RevId, RevLease, SimpleDepScope, WakeNotifier, WorkKey, zst,
};
pub use explain::{
    CachedExplain, CachedRepr, ExplainNode, StaticExplain, StaticRepr, TraceEvent, TraceExplain,
    TraceRepr,
};
pub use flight::{ChunkExecutor, FlightScope, InlineChunkExecutor, ThreadChunkExecutor};
pub use manager::{IncrementalWindowManager, StaleRootDroppable};
pub use pull::{PullDemandInterp, PullEval, PullRepr};
pub use slot::{CycleDetected, ForceEntry, ForceGuard, IncSlot, MemoVal};
pub use work::{FnWork, WorkUnit};
pub use neomacs_tagless::{Dsl, Expr, TaglessBase, tagless_do};
