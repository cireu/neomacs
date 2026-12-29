//! Neomacs 增量计算 Tagless Final DSL、Rope-Spine 惰性聚焦视图与 CML 策略仲裁引擎。
//!
//! # 架构概览
//! - **零重型依赖底座**：仅依赖 `neomacs-tagless`、`neomacs-cml` 与 `smallvec`，零 VM/GC/平台耦合；
//! - **三层正交代数（4 + 4 + 4 = 12 核心原语）**：
//!   - [`CoreAlgebra`]：`pure` / `join` / `map` / `bind`；
//!   - [`IncAlgebra`]：`depend` / `memo` / `host_effect` / `with_rollback`；
//!   - [`StepAlgebra`]：`reject` / `ifte` / `step` / `focus_parked`；
//! - **三态隐式控制通道**：[`IncSignal`]（`Ready` / 可合并 `Degraded` / 软硬双轨 `Abort`）；
//! - **存储与在途物理分离**：[`IncSlot`]（解耦 GC 强根释放与 Early Cutoff）× [`FocusView`] × [`ParkSlot`]；
//! - **多策略解释器**：[`PullDemandInterp`]、[`ImmediateInterp`]、[`BudgetedFrameInterp`]、
//!   [`CoalescedBgInterp`]、[`StaticExplain`]、[`CachedExplain`]、[`TraceExplain`]；
//! - **顶层三桶宿主**：[`IncrementalWindowManager`]（Frame / Buffer / Window 三桶状态托管与全生命周期收口）。

#![recursion_limit = "256"]

pub mod algebra;
pub mod conc;
pub mod contracts;
pub mod explain;
pub mod manager;
pub mod pull;
pub mod slot;
pub mod step;

pub use algebra::{
    CoreAlgebra, CoreExprExt, CoreOps, Inc, IncAlgebra, IncExprExt, IncOps, StepAlgebra,
    StepExprExt, StepOps,
};
pub use conc::{
    BudgetedFrameInterp, BudgetedFramePolicy, CmlStrategyInterp, CoalescedBgInterp,
    CoalescedBgPolicy, ConcClock, ConcPolicy, ConcRepr, CondvarWakeNotifier, ImmediateInterp,
    ImmediatePolicy, ManualClock, SystemClock,
};
pub use contracts::{
    AtomicDepSource, AtomicDepToken, CancelCheck, Cancelled, CompositeCancelCheck, DepScope,
    DepToken, FromCycleError, IncAbort, IncError, IncSignal, NackReason, NeverCancel,
    SimpleDepScope, StabilizeRev, WakeNotifier, zst,
};
pub use explain::{
    CachedExplain, CachedRepr, ExplainNode, StaticExplain, StaticRepr, TraceEvent, TraceExplain,
    TraceRepr,
};
pub use manager::{IncrementalWindowManager, StaleRootDroppable};
pub use pull::{PullDemandInterp, PullEval, PullRepr};
pub use slot::{CycleDetected, IncSlot, MemoVal, SlotRunState};
pub use step::{
    ChunkCompletion, ChunkExecutor, FocusPlan, FocusView, InFlightQuery, InlineChunkExecutor,
    LocalStep, LocalStepResult, ParkInFlightView, ParkSlot, StandardParkSlot, ThreadChunkExecutor,
    ValPromise,
};
pub use neomacs_tagless::{Dsl, Expr, TaglessBase, tagless_do};
