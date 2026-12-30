//! 顶层长生命周期增量窗口状态宿主（[`WindowManager`]）与纯无状态 `IncDSL` 窗口流水线（[`window_pipeline`]）。
//!
//! 严格贯彻三元正交分层：
//! `WindowManager [三桶状态宿主 + FlightScope + 策略路由]` × `window_pipeline [无状态纯 IncDSL]` × `Interpreter [按次短命策略解释器]`：
//! 1. **`WindowManager` 绝不自己 `impl ReflectAlgebra`**：内部不堆砌 `enum Mode` 策略分支，而是通过
//!    [`WriteCap`] / [`ReadCap`] 读写能力状态机推进不可伪造 [`RevClock`] 租约，先在 Frame / Buffer 共享桶用全同步
//!    `IncSlot::force_sync` 收敛只读共享摘要，再借出窗口槽位与 [`FlightScope`] 当场实例化 [`BudgetedFrameInterp`] /
//!    [`ImmediateInterp`] / [`CoalescedBgInterp`] / [`StaticExplain`] 执行同一份 [`window_pipeline`]；
//! 2. **三桶归属域拆分**：
//!    - 桶 1 [`FrameIncState`]（按 `FrameId`）：托管 `FrameFaceSummary`（带无 GC 根 `cutoff_key` 截断）与 `FrameDisplayVars`；
//!    - 桶 2 [`BufferIncState`]（按 `BufferId`）：托管跨多分屏共享的 `BufferSyntaxSummary`（同一 Buffer 多窗打开仅算 1 份）；
//!    - 桶 3 [`WindowIncState`]（按 `WindowId`）：托管窗口私有纯不可变 `working_body: BodyFocusView` / `committed_body`、
//!      `IncSlot`、轻量同步 `ChromeView`、16ms 合帧窗元数据与统计；后台在途态统一由 `WindowManager` 私有 `FlightScope` 按 `window_work_tag` 隔离托管；
//! 3. **与 Phase C3 主循环信箱无缝贯通**：绑定 [`IncrementalWaitMailbox`] 后，后台 Rayon 块完成自动经
//!    `FlightScope::set_tag_wake` + `ArmedWakeNotifier` 唤醒 `wait_reading_process_output` 的 `P5 IncrementalViewReady` 臂；
//!    遇到 `IncAbort::Effect` 自动透传至 `P4 IncrementalHostEffect` 在 Lisp 安全点执行；
//! 4. **关窗/杀 Buffer 零泄漏**：`remove_window` / `retain_live_windows*` 立即按 `tag` 取消在途作业并清除唤醒器，
//!    `FlightScope::Drop` 兜底取消全部在途；`drop_stale_gc_roots` 释放过期强引用并完整保留 `cutoff_key`。

use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use neomacs_cml::WakeNotifier;
use neomacs_inc::{
    BudgetedFrameInterp, CancelCheck, ChunkExecutor, CoalescedBgInterp, ConcClock, CoreAlgebra,
    ExplainNode, Expr, FlightScope, ImmediateInterp, IncAbort, IncError, IncSignal, IncSlot,
    IncrementalWindowManager, InvariantBrand, MemoVal, NackReason, ReflectAlgebra, RevCap,
    RevClock, RevId, RevLease, StaleRootDroppable, StaticExplain, SystemClock,
};
use neovm_core::buffer::{
    Buffer, BufferId, BufferSnapshot, EmacsBytePos, Lsn, OwnedWalSlice,
};
use neovm_core::host_effect::wake::IncrementalWaitMailbox;
use neovm_core::mv::{
    HostEffectReq, TreeChunkOutput, TreeDemand, WalSyncOutcome, tree_demand_expr,
};
use neovm_core::mv_pool::MvComputePool;
use neovm_core::tagged::watch::{DepGuard, WatchSignal};
use neovm_core::window::{FrameId, WindowId};
use rustc_hash::{FxHashMap, FxHasher};

use super::body_view::{BodyBlockModel, BodyFocusView, BodyLayoutContext, BodyView};

/// 将 `WindowId` 稳定映射为 `WorkKey::tag`（在共享 `FlightScope` 内唯一隔离各窗口在途作业与唤醒器）。
#[inline]
pub(crate) const fn window_work_tag(window_id: WindowId) -> u32 {
    (window_id.0 as u32) ^ ((window_id.0 >> 32) as u32)
}

// ============================================================================
// 1. 桶 1（Frame）与桶 2（Buffer）共享派生摘要
// ============================================================================

/// Frame 级有效 Face 摘要（`cutoff_key` 仅哈希启用态显示属性，注释/未启用属性变更可命中 Early Cutoff）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameFaceSummary {
    /// 仅由实际参与渲染的活跃 face 计算的语义摘要（无 GC 根，独立保留作 `cutoff_key`）。
    pub active_faces_hash: u64,
    pub active_face_count: usize,
    pub total_face_entries: usize,
}

impl FrameFaceSummary {
    #[inline]
    pub const fn new(
        active_faces_hash: u64,
        active_face_count: usize,
        total_face_entries: usize,
    ) -> Self {
        Self {
            active_faces_hash,
            active_face_count,
            total_face_entries,
        }
    }
}

impl Default for FrameFaceSummary {
    fn default() -> Self {
        Self::new(0x9e37_79b9_7f4a_7c15, 1, 1)
    }
}

/// Frame 级显示变量指纹摘要。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FrameDisplayVars {
    pub display_vars_hash: u64,
}

/// 驱动 Frame 共享桶求值的只读快照输入。
#[derive(Clone, Debug)]
pub struct FrameSharedInput {
    /// 活跃渲染 face 语义摘要（未启用/注释属性改动不应改变此值）。
    pub active_faces_hash: u64,
    pub active_face_count: usize,
    pub total_face_entries: usize,
    pub display_vars_hash: u64,
}

impl Default for FrameSharedInput {
    fn default() -> Self {
        let f = FrameFaceSummary::default();
        Self {
            active_faces_hash: f.active_faces_hash,
            active_face_count: f.active_face_count,
            total_face_entries: f.total_face_entries,
            display_vars_hash: 0,
        }
    }
}

/// 私有写阶段证明（仅可由 [`WriteCap`] 或独占 `&mut` 写入口构造，禁止在 [`ReadCap`] 读阶段调用 `advance`）。
struct WriteProof(());

/// 受写相位保护的局部输入单调时钟（与全局 [`RevClock`] 同构）：
/// 仅持有 [`WriteProof`] 的写阶段才能推进并自动失效旧 [`DepGuard`] 租约。
#[derive(Debug)]
struct PhasedInputClock {
    signal: WatchSignal,
}

impl PhasedInputClock {
    #[inline]
    fn new() -> Self {
        Self {
            signal: WatchSignal::new(),
        }
    }

    #[inline]
    fn advance(&self, _proof: &WriteProof) {
        self.signal.bump();
    }

    #[inline]
    fn lease(&self) -> DepGuard {
        DepGuard::from_signal(self.signal.clone())
    }
}

/// 桶 1：Frame 级共享增量状态（托管 `FrameFaceStore` 与 `DisplayVarFingerprint`）。
#[derive(Debug)]
pub struct FrameIncState {
    pub frame_id: FrameId,
    face_input_clock: PhasedInputClock,
    face_downstream_watch: WatchSignal,
    /// 活跃渲染 face 紧急抢占信号（正交异步通道）：当在途后台块依赖的活跃 face 变化时推脏，供 `P0 Critical` 立即取消陈旧后台。
    active_face_preempt_watch: WatchSignal,
    face_slot: IncSlot<Arc<FrameFaceSummary>, DepGuard, u64>,
    vars_input_clock: PhasedInputClock,
    vars_downstream_watch: WatchSignal,
    vars_slot: IncSlot<Arc<FrameDisplayVars>, DepGuard, u64>,
    pub face_recomputes: u64,
    pub face_cutoff_hits: u64,
    pub vars_recomputes: u64,
}

impl FrameIncState {
    pub fn new(frame_id: FrameId) -> Self {
        Self {
            frame_id,
            face_input_clock: PhasedInputClock::new(),
            face_downstream_watch: WatchSignal::new(),
            active_face_preempt_watch: WatchSignal::new(),
            face_slot: IncSlot::new(),
            vars_input_clock: PhasedInputClock::new(),
            vars_downstream_watch: WatchSignal::new(),
            vars_slot: IncSlot::new(),
            face_recomputes: 0,
            face_cutoff_hits: 0,
            vars_recomputes: 0,
        }
    }

    #[inline]
    fn mark_face_input_dirty_with_proof(&self, proof: &WriteProof) {
        self.face_input_clock.advance(proof);
    }

    #[inline]
    fn preempt_active_faces_with_proof(&self, proof: &WriteProof) {
        self.face_input_clock.advance(proof);
        self.active_face_preempt_watch.bump();
    }

    #[inline]
    fn mark_display_vars_dirty_with_proof(&self, proof: &WriteProof) {
        self.vars_input_clock.advance(proof);
    }

    /// 通知 Frame 侧有任意 face 定义写入（包括注释/未启用属性，先令输入信号失效，交由 Early Cutoff 决定是否扩散）。
    #[inline]
    pub fn mark_face_input_dirty(&mut self) {
        let proof = WriteProof(());
        self.mark_face_input_dirty_with_proof(&proof);
    }

    /// 通知 Frame 侧活跃渲染 face 变化并立即触发 `P0` 抢占，取消全部基于旧 face 的在途后台块。
    #[inline]
    pub fn preempt_active_faces(&mut self) {
        let proof = WriteProof(());
        self.preempt_active_faces_with_proof(&proof);
    }

    /// 通知 Frame 级显示变量变化。
    #[inline]
    pub fn mark_display_vars_dirty(&mut self) {
        let proof = WriteProof(());
        self.mark_display_vars_dirty_with_proof(&proof);
    }

    #[inline]
    pub fn face_changed_epoch(&self) -> u64 {
        self.face_slot.changed_epoch()
    }

    #[inline]
    pub fn face_slot(&self) -> &IncSlot<Arc<FrameFaceSummary>, DepGuard, u64> {
        &self.face_slot
    }

    #[inline]
    pub fn active_face_preempt_signal(&self) -> WatchSignal {
        self.active_face_preempt_watch.clone()
    }

    #[inline]
    pub fn face_downstream_signal(&self) -> WatchSignal {
        self.face_downstream_watch.clone()
    }

    #[inline]
    pub fn vars_downstream_signal(&self) -> WatchSignal {
        self.vars_downstream_watch.clone()
    }

    /// 读阶段纯同步收敛 Frame 共享槽（`IncSlot::force_sync` 零堆分配、类型上不可中止）；
    /// 仅当绕过 Early Cutoff 时才递增下游通知信号。
    pub fn eval_shared(
        &mut self,
        input: &FrameSharedInput,
    ) -> (MemoVal<Arc<FrameFaceSummary>>, MemoVal<Arc<FrameDisplayVars>>) {
        let active_hash = input.active_faces_hash;
        let active_count = input.active_face_count;
        let total_entries = input.total_face_entries;
        let (face_memo, face_recomputed) = self.face_slot.force_sync(
            self.face_input_clock.lease(),
            |s: &Arc<FrameFaceSummary>| Some(s.active_faces_hash),
            || Arc::new(FrameFaceSummary::new(active_hash, active_count, total_entries)),
        );
        if face_recomputed {
            self.face_recomputes += 1;
            if face_memo.changed {
                self.face_downstream_watch.bump();
            } else {
                self.face_cutoff_hits += 1;
            }
        }

        let vars_hash = input.display_vars_hash;
        let (vars_memo, vars_recomputed) = self.vars_slot.force_sync(
            self.vars_input_clock.lease(),
            |v: &Arc<FrameDisplayVars>| Some(v.display_vars_hash),
            || {
                Arc::new(FrameDisplayVars {
                    display_vars_hash: vars_hash,
                })
            },
        );
        if vars_recomputed {
            self.vars_recomputes += 1;
            if vars_memo.changed {
                self.vars_downstream_watch.bump();
            }
        }

        (face_memo, vars_memo)
    }
}

impl StaleRootDroppable for FrameIncState {
    fn drop_stale_gc_roots(&mut self) -> usize {
        let mut dropped = 0;
        if self.face_slot.drop_value_keep_cutoff_if_stale() {
            dropped += 1;
        }
        if self.vars_slot.drop_value_keep_cutoff_if_stale() {
            dropped += 1;
        }
        dropped
    }
}

/// Buffer 级共享语法/文档摘要（同一 Buffer 在多个分屏窗口打开时共享同一份 `IncSlot`，绝不重复计算）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferSyntaxSummary {
    pub buffer_id: BufferId,
    pub lsn: Lsn,
    pub total_bytes: usize,
    pub total_chars: usize,
    pub content_digest: u64,
}

/// 桶 2：Buffer 级共享增量状态（供多分屏窗口共享同一份 Buffer 派生视图）。
#[derive(Debug)]
pub struct BufferIncState {
    pub buffer_id: BufferId,
    input_clock: PhasedInputClock,
    downstream_watch: WatchSignal,
    syntax_slot: IncSlot<Arc<BufferSyntaxSummary>, DepGuard, u64>,
    last_lsn: Lsn,
    pub recomputes: u64,
    pub cutoff_hits: u64,
}

impl BufferIncState {
    pub fn new(buffer_id: BufferId) -> Self {
        Self {
            buffer_id,
            input_clock: PhasedInputClock::new(),
            downstream_watch: WatchSignal::new(),
            syntax_slot: IncSlot::new(),
            last_lsn: Lsn::default(),
            recomputes: 0,
            cutoff_hits: 0,
        }
    }

    #[inline]
    pub fn downstream_signal(&self) -> WatchSignal {
        self.downstream_watch.clone()
    }

    #[inline]
    pub fn syntax_slot(&self) -> &IncSlot<Arc<BufferSyntaxSummary>, DepGuard, u64> {
        &self.syntax_slot
    }

    /// 写阶段提交归并后的 Buffer 最新 LSN：仅此唯一位置允许推进 `input_clock`。
    #[inline]
    fn commit_ingested_lsn(&mut self, lsn: Lsn, proof: &WriteProof) {
        if lsn != self.last_lsn {
            self.last_lsn = lsn;
            self.input_clock.advance(proof);
        }
    }

    /// 读阶段纯同步收敛 Buffer 级共享摘要（绝不在此推进任何输入时钟）；
    /// 同一冻结轮次内多个分屏窗口命中 Green 直接零重算共享。
    pub fn eval_shared(&mut self, snap: &BufferSnapshot) -> MemoVal<Arc<BufferSyntaxSummary>> {
        let buf_id = self.buffer_id;
        let lsn = snap.lsn;
        let total_bytes = snap.total_bytes();
        let total_chars = snap.total_chars();
        let (memo, recomputed) = self.syntax_slot.force_sync(
            self.input_clock.lease(),
            |s: &Arc<BufferSyntaxSummary>| Some(s.content_digest),
            || {
                let mut h = FxHasher::default();
                buf_id.0.hash(&mut h);
                lsn.get().hash(&mut h);
                total_bytes.hash(&mut h);
                total_chars.hash(&mut h);
                Arc::new(BufferSyntaxSummary {
                    buffer_id: buf_id,
                    lsn,
                    total_bytes,
                    total_chars,
                    content_digest: h.finish(),
                })
            },
        );
        if recomputed {
            self.recomputes += 1;
            if memo.changed {
                self.downstream_watch.bump();
            } else {
                self.cutoff_hits += 1;
            }
        }
        memo
    }
}

impl StaleRootDroppable for BufferIncState {
    fn drop_stale_gc_roots(&mut self) -> usize {
        usize::from(self.syntax_slot.drop_value_keep_cutoff_if_stale())
    }
}

/// Frame + Buffer 共享桶收敛后透传给单窗流水线的不可变依赖包（消除多分屏 `&mut` 冲突）。
#[derive(Clone, Debug)]
pub struct SharedWindowDeps {
    pub frame_id: FrameId,
    pub buffer_id: BufferId,
    pub face_summary: MemoVal<Arc<FrameFaceSummary>>,
    pub display_vars: MemoVal<Arc<FrameDisplayVars>>,
    pub syntax_summary: MemoVal<Arc<BufferSyntaxSummary>>,
    pub face_dep: DepGuard,
    pub vars_dep: DepGuard,
    pub active_face_preempt_dep: DepGuard,
    pub buffer_dep: DepGuard,
}

// ============================================================================
// 2. 桶 3（Window）：正文 + Chrome 输出、轻量步进快路径与纯无状态 `window_pipeline`
// ============================================================================

/// 窗口正文流水线产出：包含不可变 Rope-Spine [`BodyFocusView`] 与是否命中 `ifte` 快路径的标记。
#[derive(Clone, Debug, PartialEq)]
pub struct WindowBodyOutput {
    pub focus: BodyFocusView,
    /// `true` 表示由 `ifte` 同步 WAL 快路径直出（0 Rayon 派发）；`false` 表示由 `tree_demand_expr` 慢路径收敛。
    pub used_fast_path: bool,
}

impl WindowBodyOutput {
    /// 计算无 GC 根截断指纹（结合 LSN、布局版本、已测/未测块数与总高度毫像素）。
    #[inline]
    pub fn cutoff_key(&self) -> u64 {
        let s = self.focus.view.tree.summary();
        let mut h = FxHasher::default();
        self.focus.lsn.get().hash(&mut h);
        self.focus.version().hash(&mut h);
        s.buf_bytes.hash(&mut h);
        s.measured_blocks.hash(&mut h);
        s.unmeasured_blocks.hash(&mut h);
        s.height_milli_px.hash(&mut h);
        h.finish()
    }
}

/// 窗口轻量 Chrome 快照（mode-line / 光标行号 / 修改标记），主线程 ~0.05ms 同步直出。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowChromeSnapshot {
    pub buffer_id: BufferId,
    pub lsn: Lsn,
    pub point_byte: usize,
    pub point_line_1based: usize,
    pub total_bytes: usize,
    pub modified: bool,
    pub active_faces_hash: u64,
    pub syntax_epoch: u64,
}

impl WindowChromeSnapshot {
    #[inline]
    pub fn cutoff_key(&self) -> u64 {
        let mut h = FxHasher::default();
        self.buffer_id.0.hash(&mut h);
        self.lsn.get().hash(&mut h);
        self.point_byte.hash(&mut h);
        self.point_line_1based.hash(&mut h);
        self.total_bytes.hash(&mut h);
        self.modified.hash(&mut h);
        self.active_faces_hash.hash(&mut h);
        self.syntax_epoch.hash(&mut h);
        h.finish()
    }
}

/// 单个窗口 `window_pipeline` 的联合产出（正文 × Chrome）。
#[derive(Clone, Debug, PartialEq)]
pub struct WindowEvalOutput {
    pub body: MemoVal<WindowBodyOutput>,
    pub chrome: MemoVal<WindowChromeSnapshot>,
}

/// 单窗运行时统计（供测试与性能遥测直接断言合帧率、快路径命中率与同步提权次数）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowIncStats {
    pub frame_evals: u64,
    pub coalesce_skips: u64,
    pub green_hits: u64,
    pub fast_wal_hits: u64,
    pub parked_evals: u64,
    pub degraded_frames: u64,
    pub sync_queries: u64,
    pub bg_prewarms: u64,
    pub host_effects_emitted: u64,
    pub reaped_chunks: u64,
    /// `apply_wal_slice` 触发虚拟化全量重置（`ResetVirtualized`）的次数。
    pub resets: u64,
    /// `apply_wal_slice` 仅局部标脏（`IncrementalSpliced`）的次数。
    pub incremental_splices: u64,
    /// `apply_wal_slice` 零标脏无缝快进（`FastForwarded`）的次数。
    pub fast_forwards: u64,
}

/// 受门控的后台完成唤醒适配器：
/// - 交互帧同步试等期间（`armed == false`）屏蔽向主循环信箱的冗余投递，彻底消除 1ms 内已收敛 `Ready` 导致的额外重绘与双发唤醒；
/// - 仅当交互帧超时返回 `Degraded { in_flight: true }` 时置 `armed = true`，确保真正滞留后台的 Rayon 块完成后精确唤醒主循环 `P5` 臂一次。
#[derive(Debug)]
struct ArmedWakeNotifier {
    armed: Arc<AtomicBool>,
    inner: Arc<dyn WakeNotifier>,
}

impl WakeNotifier for ArmedWakeNotifier {
    #[inline]
    fn wake(&self) {
        if self.armed.load(Ordering::SeqCst) {
            self.inner.wake();
        }
    }
}

/// 桶 3：窗口级私有增量状态（纯不可变 `working_body` / `committed_body` + `IncSlot` + 合帧元信息）。
pub struct WindowIncState {
    pub window_id: WindowId,
    pub frame_id: FrameId,
    pub buffer_id: BufferId,
    body_slot: IncSlot<WindowBodyOutput, DepGuard, u64>,
    working_body: BodyFocusView,
    committed_body: Arc<BodyView>,
    chrome_slot: IncSlot<WindowChromeSnapshot, DepGuard, u64>,
    body_input_watch: WatchSignal,
    chrome_input_watch: WatchSignal,
    /// 是否允许后台 Rayon 块完成后向主循环信箱投递 `ViewReady`（仅 `Degraded` 留滞后台时置位）。
    bg_wake_armed: Arc<AtomicBool>,
    /// 合帧间隔（如 `*agent-shell*` 设为 `Some(16ms)`，活跃编辑窗设为 `None`）。
    coalesce_interval: Option<Duration>,
    last_refreshed: Option<Instant>,
    last_output: Option<WindowEvalOutput>,
    last_demand: TreeDemand,
    last_lsn: Lsn,
    last_point_byte: usize,
    last_point_line_1based: usize,
    last_modified: bool,
    /// `ifte` 快路径允许在主线程直接同步排版的脏块上限（默认 1 块：单行敲字直出，大粘贴切后台 Rayon）。
    sync_fast_path_max_blocks: usize,
    pub stats: WindowIncStats,
}

impl WindowIncState {
    pub fn new(
        window_id: WindowId,
        frame_id: FrameId,
        buffer_id: BufferId,
        snap: BufferSnapshot,
        ctx: BodyLayoutContext,
        demand: TreeDemand,
    ) -> Self {
        let initial_lsn = snap.lsn;
        let working_body = BodyFocusView::unmeasured_full(snap, initial_lsn, ctx);
        let committed_body = Arc::new(working_body.view.clone());
        Self {
            window_id,
            frame_id,
            buffer_id,
            body_slot: IncSlot::new(),
            working_body,
            committed_body,
            chrome_slot: IncSlot::new(),
            body_input_watch: WatchSignal::new(),
            chrome_input_watch: WatchSignal::new(),
            bg_wake_armed: Arc::new(AtomicBool::new(false)),
            coalesce_interval: None,
            last_refreshed: None,
            last_output: None,
            last_demand: demand,
            last_lsn: initial_lsn,
            last_point_byte: 0,
            last_point_line_1based: 1,
            last_modified: false,
            sync_fast_path_max_blocks: 1,
            stats: WindowIncStats::default(),
        }
    }

    #[inline]
    pub fn coalesce_due(&self, now: Instant) -> bool {
        let Some(interval) = self.coalesce_interval else {
            return true;
        };
        let Some(last) = self.last_refreshed else {
            return true;
        };
        if self.last_output.is_none() {
            return true;
        }
        now.saturating_duration_since(last) >= interval
    }

    #[inline]
    pub fn set_coalesce_interval(&mut self, interval: Option<Duration>) {
        self.coalesce_interval = interval;
    }

    #[inline]
    pub fn set_sync_fast_path_max_blocks(&mut self, max_blocks: usize) {
        self.sync_fast_path_max_blocks = max_blocks;
    }

    #[inline]
    pub fn peek_last_output(&self) -> Option<&WindowEvalOutput> {
        self.last_output.as_ref()
    }

    #[inline]
    pub fn body_slot(&self) -> &IncSlot<WindowBodyOutput, DepGuard, u64> {
        &self.body_slot
    }

    #[inline]
    pub fn chrome_slot(&self) -> &IncSlot<WindowChromeSnapshot, DepGuard, u64> {
        &self.chrome_slot
    }

    /// 当前窗口工作正文已应用到的最新 Buffer WAL LSN。
    #[inline]
    pub const fn applied_lsn(&self) -> Lsn {
        self.working_body.lsn
    }

    /// 访问窗口当前不可变工作正文聚焦视图。
    #[inline]
    pub fn working_body(&self) -> &BodyFocusView {
        &self.working_body
    }

    /// 零拷贝读取最新已提交的纯不可变 [`BodyView`]。
    #[inline]
    pub fn committed_body(&self) -> &Arc<BodyView> {
        &self.committed_body
    }

    #[inline]
    pub const fn work_tag(&self) -> u32 {
        window_work_tag(self.window_id)
    }

    /// 将最新 Buffer 快照 + WAL 切片增量同步入 `working_body`，在发生实质输入变化时
    /// 精准取消本窗口旧在途块并推进局部 `WatchSignal`，返回 `(working_seed, fast_candidate)`。
    fn prepare_for_eval(
        &mut self,
        input: &WindowEvalInput,
        flight: &mut FlightScope,
    ) -> (BodyFocusView, Option<BodyFocusView>) {
        let tag = self.work_tag();
        let prev_work_rev = self.working_body.work_rev();
        let (updated, wal_outcome) = self.working_body.apply_wal_slice(
            input.snap.clone(),
            input.snap.lsn,
            input.wal_slice.clone(),
            input.ctx.clone(),
        );
        match wal_outcome {
            WalSyncOutcome::Unchanged => {}
            WalSyncOutcome::FastForwarded => {
                self.stats.fast_forwards += 1;
                // 纯滚动无缝换入新 `ctx` 时 `work_rev` 不变，严禁误取消在途重叠块！
                if updated.work_rev() != prev_work_rev {
                    flight.cancel_tag(tag, NackReason::Cancelled);
                }
                self.working_body = updated;
            }
            WalSyncOutcome::IncrementalSpliced => {
                self.stats.incremental_splices += 1;
                if updated.work_rev() != prev_work_rev {
                    flight.cancel_tag(tag, NackReason::Cancelled);
                }
                self.working_body = updated;
            }
            WalSyncOutcome::ResetVirtualized => {
                self.stats.resets += 1;
                flight.cancel_tag(tag, NackReason::Cancelled);
                self.working_body = updated;
            }
        }
        let demand_changed = input.demand != self.last_demand;
        let in_flight = flight.in_flight_count_for_tag(tag) > 0;
        // 仅当上游实质输入变化（WAL / Context / Demand 变化）时才推进 `body_input_watch`；
        // 切勿因 `in_flight` 或上次 `Degraded` 未收敛而假推高 watch（否则会自取消 T2 停泊的在途块，
        // 而 `Degraded` / 未提交态本身即令 `body_slot` 保持脏态，无需伪造上游变更）。
        if wal_outcome != WalSyncOutcome::Unchanged || demand_changed {
            self.last_demand = input.demand;
            self.body_input_watch.bump();
        }
        if input.snap.lsn != self.last_lsn
            || input.point_byte != self.last_point_byte
            || input.point_line_1based != self.last_point_line_1based
            || input.modified != self.last_modified
        {
            self.last_lsn = input.snap.lsn;
            self.last_point_byte = input.point_byte;
            self.last_point_line_1based = input.point_line_1based;
            self.last_modified = input.modified;
            self.chrome_input_watch.bump();
        }

        // 仅当无在途块时提供 O(1) 不可变候选基准供 `ifte` 同步快路径探测；
        // 有在途块时返回 `None`，令 `ifte` 切入慢路径 `tree_demand_expr` 直接由 `FlightScope` 0 双发接管。
        let seed = self.working_body.clone();
        let fast_candidate = if in_flight { None } else { Some(seed.clone()) };
        (seed, fast_candidate)
    }

    fn record_eval_signal(
        &mut self,
        sig: &IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>>,
        was_green: bool,
        now: Option<Instant>,
    ) {
        match sig {
            IncSignal::Ready(out) => {
                if was_green {
                    self.stats.green_hits += 1;
                } else if out.body.value.used_fast_path {
                    self.stats.fast_wal_hits += 1;
                } else {
                    self.stats.parked_evals += 1;
                }
                self.working_body = out.body.value.focus.clone();
                self.committed_body = Arc::new(out.body.value.focus.view.clone());
                self.last_output = Some(out.clone());
                if let Some(t) = now {
                    self.last_refreshed = Some(t);
                }
            }
            IncSignal::Degraded {
                value: Some(out), ..
            } => {
                self.stats.parked_evals += 1;
                self.stats.degraded_frames += 1;
                // 保留半物化进度（`work_rev` 不变），保障下帧 0 双发接管与已测块零重排复用。
                self.working_body = out.body.value.focus.clone();
                self.committed_body = Arc::new(out.body.value.focus.view.clone());
                self.last_output = Some(out.clone());
                if let Some(t) = now {
                    self.last_refreshed = Some(t);
                }
            }
            IncSignal::Degraded { value: None, .. } => {
                self.stats.degraded_frames += 1;
            }
            IncSignal::Abort(IncAbort::Effect(_)) => {
                self.stats.host_effects_emitted += 1;
            }
            IncSignal::Abort(_) => {}
        }
    }
}

impl StaleRootDroppable for WindowIncState {
    fn drop_stale_gc_roots(&mut self) -> usize {
        let mut dropped = 0;
        if self.body_slot.drop_value_keep_cutoff_if_stale() {
            dropped += 1;
        }
        if self.chrome_slot.drop_value_keep_cutoff_if_stale() {
            dropped += 1;
        }
        dropped
    }
}

/// 将单根 [`DepGuard`] 适配为同步快路径 [`CancelCheck`]，防止就地排版期间上游活跃 face 已脏。
struct DepCancelCheck(DepGuard);

impl CancelCheck for DepCancelCheck {
    #[inline]
    fn is_cancelled(&self) -> bool {
        !self.0.is_valid()
    }
}

/// 驱动单个窗口求值的外部输入（纯只读不可变快照 + WAL 切片，零 `&Buffer` 借用与零 GC 根）。
#[derive(Clone, Debug)]
pub struct WindowEvalInput {
    pub frame_id: FrameId,
    pub buffer_id: BufferId,
    pub snap: BufferSnapshot,
    pub wal_slice: OwnedWalSlice,
    pub ctx: BodyLayoutContext,
    pub demand: TreeDemand,
    pub point_byte: usize,
    pub point_line_1based: usize,
    pub modified: bool,
}

impl WindowEvalInput {
    /// 直接从活体 [`Buffer`] 拍取不可变快照与自 `since_lsn` 起的 `OwnedWalSlice`。
    pub fn capture_from_buffer(
        frame_id: FrameId,
        buf: &Buffer,
        since_lsn: Lsn,
        ctx: BodyLayoutContext,
        demand: TreeDemand,
    ) -> Self {
        let snap = buf.capture_snapshot();
        let wal_slice = buf.wal_slice_since(since_lsn);
        let point_pos = buf.point_emacs_byte_pos();
        let point_byte = point_pos.get();
        let point_line_1based = buf.count_newlines_emacs_byte(EmacsBytePos::new(0), point_pos) + 1;
        let modified = buf.modified_tick() > 0;
        Self {
            frame_id,
            buffer_id: buf.id(),
            snap,
            wal_slice,
            ctx,
            demand,
            point_byte,
            point_line_1based,
            modified,
        }
    }
}

/// 单窗 `IncDSL` 流水线内部组装参数。
pub struct WindowPipelineArgs<'a> {
    pub shared: &'a SharedWindowDeps,
    pub work_tag: u32,
    pub working_seed: BodyFocusView,
    pub demand: TreeDemand,
    pub point_byte: usize,
    pub point_line_1based: usize,
    pub modified: bool,
    pub fast_candidate: Option<BodyFocusView>,
    pub sync_fast_path_max_blocks: usize,
    pub body_input_dep: DepGuard,
    pub chrome_input_dep: DepGuard,
}

/// 无状态纯 `IncDSL`（三层 10 原语 `ReflectAlgebra`）单窗增量流水线（**零策略分支、零 `enum Mode`**）。
///
/// 同一份表达式可直接交付以下全部解释器执行：
/// - [`BudgetedFrameInterp`]：交互帧 1ms 预算（小改命中 `ifte` 快路径 0.1ms 直出，大改降级为
///   `Degraded(Some((half_body, fresh_chrome)))` 且绝不误标 `body_slot` 为 Green）；
/// - [`ImmediateInterp`]：突发 Elisp 强同步查询（经 `FlightScope` 自动接管在途块，0 双发）；
/// - [`CoalescedBgInterp`]：后台空闲多窗 `join` 预热（按块量子公平派发 + `P1` 键盘输入即刻抢占）；
/// - [`StaticExplain`]：零副作用输出静态 DAG 依赖图谱（完整可见 `Join`/`Memo`/`Track`/`Ifte`/`Reify`/`Reflect`）。
pub fn window_pipeline<'a, S>(
    c: S,
    body_slot: &'a mut IncSlot<WindowBodyOutput, DepGuard, u64>,
    chrome_slot: &'a mut IncSlot<WindowChromeSnapshot, DepGuard, u64>,
    args: WindowPipelineArgs<'a>,
) -> Expr<'a, S::ReprF, WindowEvalOutput>
where
    S: ReflectAlgebra<Dep = DepGuard, Effect = HostEffectReq, Error = IncError<()>> + 'a,
    S::ReprF: 'a,
{
    let face_dep = args.shared.face_dep.clone();
    let vars_dep = args.shared.vars_dep.clone();
    let preempt_dep = args.shared.active_face_preempt_dep.clone();
    let preempt_cancel = DepCancelCheck(preempt_dep.clone());
    let body_input_dep = args.body_input_dep;
    let fast_candidate = args.fast_candidate;
    let working_seed = args.working_seed;
    let work_tag = args.work_tag;
    let demand = args.demand;
    let max_blocks = args.sync_fast_path_max_blocks;
    let chrome_lsn = working_seed.lsn;
    let chrome_total_bytes = working_seed.snap.total_bytes();

    let body_expr = c.memo(
        body_slot,
        |out: &WindowBodyOutput| Some(out.cutoff_key()),
        move || {
            let deps = c.join(
                c.join(c.depend(preempt_dep), c.depend(face_dep)),
                c.join(c.depend(vars_dep), c.depend(body_input_dep.clone())),
            );
            // 快路径：把同步 WAL 小改探测包裹在 `track` 中（StaticExplain 不执行）；
            // 命中宿主副作用转 `c.effect(req)` 穿透，否则值域返 `Option` 送入 `ifte`。
            let fast_test = c.bind(
                c.track(body_input_dep, move || {
                    fast_candidate.map(|view| {
                        view.try_compute_fast_inline(demand, max_blocks, &preempt_cancel)
                    })
                }),
                move |res| match res {
                    Some(Ok(Some(done))) => c.pure(Some(WindowBodyOutput {
                        focus: done,
                        used_fast_path: true,
                    })),
                    Some(Err(IncAbort::Effect(req))) => c.effect(req),
                    _ => c.pure(None),
                },
            );
            let work = c.ifte(
                fast_test,
                move |hit| c.pure(hit),
                move || {
                    c.map(tree_demand_expr(c, working_seed, work_tag, demand), |focus| {
                        WindowBodyOutput {
                            focus,
                            used_fast_path: false,
                        }
                    })
                },
            );
            c.map(c.join(deps, work), |(_, out)| out)
        },
    );

    let chrome_input_dep = args.chrome_input_dep;
    let chrome_face_dep = args.shared.face_dep.clone();
    let chrome_buf_dep = args.shared.buffer_dep.clone();
    let chrome_buf_id = args.shared.buffer_id;
    let chrome_point_byte = args.point_byte;
    let chrome_point_line = args.point_line_1based;
    let chrome_modified = args.modified;
    let chrome_face_hash = args.shared.face_summary.value.active_faces_hash;
    let chrome_syntax_epoch = args.shared.syntax_summary.epoch;

    let chrome_expr = c.memo(
        chrome_slot,
        |snap: &WindowChromeSnapshot| Some(snap.cutoff_key()),
        move || {
            let deps = c.join(
                c.depend(chrome_input_dep),
                c.join(c.depend(chrome_face_dep), c.depend(chrome_buf_dep)),
            );
            c.map(deps, move |_| WindowChromeSnapshot {
                buffer_id: chrome_buf_id,
                lsn: chrome_lsn,
                point_byte: chrome_point_byte,
                point_line_1based: chrome_point_line,
                total_bytes: chrome_total_bytes,
                modified: chrome_modified,
                active_faces_hash: chrome_face_hash,
                syntax_epoch: chrome_syntax_epoch,
            })
        },
    );

    c.map(c.join(body_expr, chrome_expr), |(body, chrome)| {
        WindowEvalOutput { body, chrome }
    })
}

// ============================================================================
// 3. 顶层宿主 `WindowManager`（三桶托管 × 策略路由 × 主循环信箱桥接）
// ============================================================================

/// 绑定到唯一名义轮次品牌 `'id` 的共享桶依赖包：
/// 编译器保证它只能喂给同一 `'id` 的 [`ReadCap<'wm, 'id>`]，绝不能跨轮次混用或逃逸出稳定化作用域。
#[derive(Clone, Debug)]
pub struct BrandedSharedDeps<'id> {
    inner: SharedWindowDeps,
    _brand: InvariantBrand<'id>,
}

impl<'id> BrandedSharedDeps<'id> {
    #[inline]
    pub fn deps(&self) -> &SharedWindowDeps {
        &self.inner
    }
}

/// 阶段 1：不可伪造、不可复制的独占写阶段能力（Affine Write Capability）。
///
/// 不变量：
/// 1. 仅此态允许登记窗口快照与推进局部 [`PhasedInputClock`]；
/// 2. 同帧多个窗口若指向同一 Buffer 且携带不同 LSN，自动按最高 LSN 归并；
/// 3. 禁止在写阶段执行任何增量求值，必须通过 [`Self::advance_with`] 按值消费并推进进入 [`ReadCap`]。
pub struct WriteCap<'wm> {
    wm: &'wm mut WindowManager,
    frame_input: FrameSharedInput,
    staged_windows: Vec<(WindowId, WindowEvalInput)>,
    staged_buffers: FxHashMap<BufferId, BufferSnapshot>,
}

impl<'wm> WriteCap<'wm> {
    /// 登记一个窗口的本帧输入快照，同时按 `BufferId` 预归并到最高 LSN。
    pub fn ingest_window(&mut self, wid: WindowId, input: WindowEvalInput) {
        self.staged_buffers
            .entry(input.buffer_id)
            .and_modify(|prev| {
                if input.snap.lsn > prev.lsn {
                    *prev = input.snap.clone();
                }
            })
            .or_insert_with(|| input.snap.clone());
        self.staged_windows.push((wid, input));
    }

    /// 写阶段标脏 Frame 级 face 输入。
    #[inline]
    pub fn notify_frame_face_changed(&mut self, frame_id: FrameId) {
        let proof = WriteProof(());
        self.wm
            .ensure_frame(frame_id)
            .mark_face_input_dirty_with_proof(&proof);
    }

    /// 写阶段触发活跃 face `P0` 抢占。
    #[inline]
    pub fn notify_frame_active_face_preempt(&mut self, frame_id: FrameId) {
        let proof = WriteProof(());
        self.wm
            .ensure_frame(frame_id)
            .preempt_active_faces_with_proof(&proof);
    }

    /// 写阶段标脏 Frame 级显示变量输入。
    #[inline]
    pub fn notify_frame_display_vars_changed(&mut self, frame_id: FrameId) {
        let proof = WriteProof(());
        self.wm
            .ensure_frame(frame_id)
            .mark_display_vars_dirty_with_proof(&proof);
    }

    /// 唯一推进门禁（消费 `self`）：
    /// 1. 在写证明保护下一次性提交全部变更 Buffer 的最高 LSN；
    /// 2. 单调推进根 [`RevClock`]（立即自动失效所有历史 [`RevLease`]）；
    /// 3. 通过 Rank-2 `generativity`（`for<'id>`）签发全新不可逃逸的名义能力 [`ReadCap<'wm, 'id>`]。
    pub fn advance_with<R>(self, f: impl for<'id> FnOnce(ReadCap<'wm, 'id>) -> R) -> R {
        let proof = WriteProof(());
        for (&bid, snap) in &self.staged_buffers {
            self.wm
                .ensure_buffer(bid)
                .commit_ingested_lsn(snap.lsn, &proof);
        }
        let Self {
            wm,
            frame_input,
            staged_windows,
            staged_buffers,
        } = self;
        RevClock::advance_with_state(
            wm,
            |wm| wm.inner.clock_mut(),
            move |wm, rev_cap| {
                f(ReadCap {
                    wm,
                    rev_cap,
                    frame_input,
                    staged_windows,
                    staged_buffers,
                })
            },
        )
    }
}

/// 阶段 2：不可伪造、不可复制的只读稳定化能力（Affine Nominal Read Capability）。
///
/// 不变量：
/// 1. 存活期间所有同步冻结输入已锁定，不再暴露任何 `bump` / `ingest` 方法；
/// 2. 携带严格不变的名义品牌 `'id`，签发的 [`BrandedSharedDeps<'id>`] 绝不可跨轮次串台；
/// 3. 调用 [`Self::unlock_write`] 按值消费自身后，旧 `'id` 在编译期立即死亡，且全局时钟推进令所有旧 [`RevLease`] 运行期自动失效。
pub struct ReadCap<'wm, 'id> {
    wm: &'wm mut WindowManager,
    rev_cap: RevCap<'id>,
    frame_input: FrameSharedInput,
    staged_windows: Vec<(WindowId, WindowEvalInput)>,
    staged_buffers: FxHashMap<BufferId, BufferSnapshot>,
}

impl<'wm, 'id> ReadCap<'wm, 'id> {
    /// 铸造绑定到当前轮次的自失效租约（推进后自动 `!is_live()`）。
    #[inline]
    pub fn lease(&self) -> RevLease {
        self.rev_cap.lease()
    }

    /// 当前只读轮次序号。
    #[inline]
    pub fn rev_id(&self) -> RevId {
        self.rev_cap.rev_id()
    }

    /// 当前名义品牌见证。
    #[inline]
    pub fn brand(&self) -> InvariantBrand<'id> {
        self.rev_cap.brand()
    }

    /// 按值消费当前 [`ReadCap<'wm, 'id>`] 交回写权：
    /// 旧 `'id` 能力在编译期立刻死亡，同时推进全局时钟令全部已派发出的 `'id` 租约原子失效！
    pub fn unlock_write(self) -> WriteCap<'wm> {
        self.wm.inner.invalidate_rev();
        WriteCap {
            wm: self.wm,
            frame_input: self.frame_input,
            staged_windows: Vec::new(),
            staged_buffers: FxHashMap::default(),
        }
    }

    /// 在当前冻结轮次 `'id` 下收敛只读共享桶依赖（零 `bump`、零分配、永不中止）。
    pub fn eval_shared(
        &mut self,
        frame_id: FrameId,
        buffer_id: BufferId,
        fallback_snap: &BufferSnapshot,
    ) -> BrandedSharedDeps<'id> {
        let snap = self
            .staged_buffers
            .get(&buffer_id)
            .unwrap_or(fallback_snap);
        let inner = self
            .wm
            .eval_shared_deps_frozen(frame_id, &self.frame_input, buffer_id, snap);
        BrandedSharedDeps {
            inner,
            _brand: self.rev_cap.brand(),
        }
    }

    /// 在冻结轮次 `'id` 下以可插拔时钟求值单个预算窗口（要求传入同品牌 [`BrandedSharedDeps<'id>`]）。
    #[allow(clippy::too_many_arguments)]
    pub fn eval_window_budgeted_with_clock<C: ConcClock>(
        &mut self,
        window_id: WindowId,
        input: &WindowEvalInput,
        shared: &BrandedSharedDeps<'id>,
        wall_now: Instant,
        budget_deadline: C::Time,
        clock: Arc<C>,
    ) -> IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>> {
        let rev_lease = self.rev_cap.lease();
        self.wm.eval_window_budgeted_in_frozen_rev(
            rev_lease,
            window_id,
            input,
            &shared.inner,
            wall_now,
            budget_deadline,
            clock,
        )
    }

    /// 在冻结轮次 `'id` 下一次性收敛全部已登记窗口，返回无品牌纯业务结果。
    pub fn eval_all(
        mut self,
        now: Instant,
        budget: Duration,
    ) -> Vec<(WindowId, IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>>)> {
        let clock = Arc::new(SystemClock);
        let deadline = now + budget;
        let staged = core::mem::take(&mut self.staged_windows);
        let mut out = Vec::with_capacity(staged.len());
        for (wid, input) in staged {
            let shared = self.eval_shared(input.frame_id, input.buffer_id, &input.snap);
            let sig = self.eval_window_budgeted_with_clock(
                wid,
                &input,
                &shared,
                now,
                deadline,
                Arc::clone(&clock),
            );
            out.push((wid, sig));
        }
        out
    }

    /// 在冻结轮次 `'id` 下对单窗执行强同步查询（`ImmediateInterp`）。
    pub fn query_window_sync(
        &mut self,
        window_id: WindowId,
        input: &WindowEvalInput,
        shared: &BrandedSharedDeps<'id>,
    ) -> IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>> {
        let rev_lease = self.rev_cap.lease();
        self.wm
            .query_window_sync_in_frozen_rev(rev_lease, window_id, input, &shared.inner)
    }
}

/// 顶层长生命周期增量窗口状态宿主（特化自 [`IncrementalWindowManager`]）。
///
/// 职责边界：
/// - 统一托管 Frame / Buffer / Window 三桶状态、解释器私有 [`FlightScope`]、单调 [`RevClock`] 与后台 `ChunkExecutor`；
/// - 自身**不实现 `ReflectAlgebra`**，按调用场景实例化不同策略解释器驱动同一份 [`window_pipeline`]；
/// - 自动把后台 `ViewReady` 与 `IncAbort::Effect` 桥接到 Phase C3 的 [`IncrementalWaitMailbox`]。
pub struct WindowManager {
    inner: IncrementalWindowManager<
        FrameId,
        BufferId,
        WindowId,
        FrameIncState,
        BufferIncState,
        WindowIncState,
    >,
    flight: FlightScope,
    executor: Arc<dyn ChunkExecutor>,
    mailbox: Option<Arc<IncrementalWaitMailbox>>,
    external_wake: Option<Arc<dyn WakeNotifier>>,
    input_preempt: Arc<AtomicBool>,
}

impl WindowManager {
    /// 使用进程级共享 [`MvComputePool`] 构造默认 `WindowManager`。
    pub fn new(wake: Option<Arc<dyn WakeNotifier>>) -> Self {
        let pool: Arc<dyn ChunkExecutor> = Arc::new(MvComputePool::global().clone());
        Self::with_executor(pool, wake)
    }

    /// 使用指定 [`ChunkExecutor`]（生产侧 `MvComputePool`，测试侧可注入确定性门控执行器）构造。
    pub fn with_executor(
        executor: Arc<dyn ChunkExecutor>,
        wake: Option<Arc<dyn WakeNotifier>>,
    ) -> Self {
        Self {
            inner: IncrementalWindowManager::new(),
            flight: FlightScope::new(),
            executor,
            mailbox: None,
            external_wake: wake,
            input_preempt: Arc::new(AtomicBool::new(false)),
        }
    }

    /// 绑定 Phase C3 主循环 [`IncrementalWaitMailbox`] 构造，实现后台完算自动唤醒主循环 `P4/P5` 臂。
    pub fn with_mailbox(
        executor: Arc<dyn ChunkExecutor>,
        mailbox: Arc<IncrementalWaitMailbox>,
    ) -> Self {
        Self {
            inner: IncrementalWindowManager::new(),
            flight: FlightScope::new(),
            executor,
            mailbox: Some(mailbox),
            external_wake: None,
            input_preempt: Arc::new(AtomicBool::new(false)),
        }
    }

    /// 使用进程级共享 [`MvComputePool`] 与主循环 [`IncrementalWaitMailbox`] 构造默认生产实例。
    pub fn with_global_pool_and_mailbox(mailbox: Arc<IncrementalWaitMailbox>) -> Self {
        let pool: Arc<dyn ChunkExecutor> = Arc::new(MvComputePool::global().clone());
        Self::with_mailbox(pool, mailbox)
    }

    /// 事后绑定或更换主循环 [`IncrementalWaitMailbox`]，同步重绑所有已注册窗口的 `FlightScope` 按标签唤醒器。
    pub fn bind_mailbox(&mut self, mailbox: Arc<IncrementalWaitMailbox>) {
        let win_ids: Vec<(WindowId, BufferId)> = self
            .inner
            .windows()
            .iter()
            .map(|(&wid, w)| (wid, w.buffer_id))
            .collect();
        for (wid, bid) in win_ids {
            if let Some(w) = self.inner.windows().get(&wid) {
                let notifier: Arc<dyn WakeNotifier> = Arc::new(ArmedWakeNotifier {
                    armed: Arc::clone(&w.bg_wake_armed),
                    inner: mailbox.view_ready_notifier(bid),
                });
                self.flight.set_tag_wake(window_work_tag(wid), Some(notifier));
            }
        }
        self.mailbox = Some(mailbox);
    }

    /// 只读访问托管后台在途态的 [`FlightScope`]（用于遥测与单测观测）。
    #[inline]
    pub fn flight(&self) -> &FlightScope {
        &self.flight
    }

    /// 查询指定窗口当前仍在后台运行中的作业数。
    #[inline]
    pub fn window_in_flight_count(&self, window_id: WindowId) -> usize {
        self.flight.in_flight_count_for_tag(window_work_tag(window_id))
    }

    /// 查询指定窗口累计向执行器派发过的块数（用于 0 双发断言）。
    #[inline]
    pub fn window_total_dispatched(&self, window_id: WindowId) -> usize {
        self.flight
            .total_dispatched_for_tag(window_work_tag(window_id))
    }

    /// 查询指定窗口累计取消过的在途块数。
    #[inline]
    pub fn window_total_cancelled(&self, window_id: WindowId) -> usize {
        self.flight
            .total_cancelled_for_tag(window_work_tag(window_id))
    }

    /// 当前最新只读轮次序号。
    #[inline]
    pub fn current_rev_id(&self) -> RevId {
        self.inner.current_rev_id()
    }

    /// 读取当前最新活跃轮次的自失效租约。
    #[inline]
    pub fn current_rev_lease(&self) -> RevLease {
        self.inner.current_rev_lease()
    }

    /// 进入独占写阶段（立即令所有上一轮 [`RevLease`] 原子失效），返回 [`WriteCap`]。
    #[inline]
    pub fn begin_write(&mut self, frame_input: FrameSharedInput) -> WriteCap<'_> {
        self.inner.invalidate_rev();
        WriteCap {
            wm: self,
            frame_input,
            staged_windows: Vec::new(),
            staged_buffers: FxHashMap::default(),
        }
    }

    /// 便捷写-推-读闭包入口：进入写阶段并在推进后通过 Rank-2 名义能力执行稳定化求值。
    #[inline]
    pub fn with_write<R>(
        &mut self,
        frame_input: FrameSharedInput,
        f: impl FnOnce(WriteCap<'_>) -> R,
    ) -> R {
        let cap = self.begin_write(frame_input);
        f(cap)
    }

    /// 暴露 `P1 UserInput` 抢占原子标志（供主循环输入到达时置位，即刻中止低优 `CoalescedBgInterp` 预热）。
    #[inline]
    pub fn input_preempt_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.input_preempt)
    }

    #[inline]
    pub fn signal_user_input(&self) {
        self.input_preempt.store(true, Ordering::Release);
    }

    #[inline]
    pub fn clear_user_input(&self) {
        self.input_preempt.store(false, Ordering::Release);
    }

    #[inline]
    pub fn frame(&self, id: FrameId) -> Option<&FrameIncState> {
        self.inner.frames().get(&id)
    }

    #[inline]
    pub fn frame_mut(&mut self, id: FrameId) -> Option<&mut FrameIncState> {
        self.inner.frame_mut(&id)
    }

    #[inline]
    pub fn buffer(&self, id: BufferId) -> Option<&BufferIncState> {
        self.inner.buffers().get(&id)
    }

    #[inline]
    pub fn window(&self, id: WindowId) -> Option<&WindowIncState> {
        self.inner.windows().get(&id)
    }

    #[inline]
    pub fn window_mut(&mut self, id: WindowId) -> Option<&mut WindowIncState> {
        self.inner.window_mut(&id)
    }

    #[inline]
    pub fn window_count(&self) -> usize {
        self.inner.windows().len()
    }

    /// 确保 Frame 共享桶存在。
    pub fn ensure_frame(&mut self, frame_id: FrameId) -> &mut FrameIncState {
        if !self.inner.frames().contains_key(&frame_id) {
            self.inner
                .insert_frame(frame_id, FrameIncState::new(frame_id));
        }
        self.inner.frame_mut(&frame_id).expect("frame inserted")
    }

    /// 确保 Buffer 共享桶存在。
    pub fn ensure_buffer(&mut self, buffer_id: BufferId) -> &mut BufferIncState {
        if !self.inner.buffers().contains_key(&buffer_id) {
            self.inner
                .insert_buffer(buffer_id, BufferIncState::new(buffer_id));
        }
        self.inner.buffer_mut(&buffer_id).expect("buffer inserted")
    }

    fn wake_for_buffer(&self, buffer_id: BufferId) -> Option<Arc<dyn WakeNotifier>> {
        if let Some(mb) = &self.mailbox {
            Some(mb.view_ready_notifier(buffer_id))
        } else {
            self.external_wake.clone()
        }
    }

    /// 确保窗口桶及其关联的 Frame/Buffer 共享桶已注册；若窗口切换了所展示的 Buffer 则取消旧在途并平滑重建。
    pub fn ensure_window(
        &mut self,
        window_id: WindowId,
        frame_id: FrameId,
        buffer_id: BufferId,
        snap: BufferSnapshot,
        ctx: BodyLayoutContext,
        demand: TreeDemand,
    ) -> &mut WindowIncState {
        self.ensure_frame(frame_id);
        self.ensure_buffer(buffer_id);
        let need_create = self
            .inner
            .windows()
            .get(&window_id)
            .is_none_or(|w| w.buffer_id != buffer_id || w.frame_id != frame_id);
        if need_create {
            let tag = window_work_tag(window_id);
            self.flight.cancel_tag(tag, NackReason::Cancelled);
            let state = WindowIncState::new(window_id, frame_id, buffer_id, snap, ctx, demand);
            if let Some(inner) = self.wake_for_buffer(buffer_id) {
                let notifier: Arc<dyn WakeNotifier> = Arc::new(ArmedWakeNotifier {
                    armed: Arc::clone(&state.bg_wake_armed),
                    inner,
                });
                self.flight.set_tag_wake(tag, Some(notifier));
            } else {
                self.flight.set_tag_wake(tag, None);
            }
            self.inner.insert_window(window_id, state);
        }
        self.inner.window_mut(&window_id).expect("window inserted")
    }

    /// 便捷入口：直接从活体 [`Buffer`] 注册或同步窗口桶。
    pub fn ensure_window_from_buffer(
        &mut self,
        window_id: WindowId,
        frame_id: FrameId,
        buf: &Buffer,
        ctx: BodyLayoutContext,
        demand: TreeDemand,
    ) -> &mut WindowIncState {
        let snap = buf.capture_snapshot();
        self.ensure_window(window_id, frame_id, buf.id(), snap, ctx, demand)
    }

    /// 配置指定窗口的合帧节流窗（例如高频刷屏 `*agent-shell*` 设为 `Some(16ms)`，交互编辑窗设为 `None`）。
    pub fn set_window_coalesce_interval(
        &mut self,
        window_id: WindowId,
        interval: Option<Duration>,
    ) {
        if let Some(w) = self.inner.window_mut(&window_id) {
            w.set_coalesce_interval(interval);
        }
    }

    /// 配置 `ifte` 同步快路径最大脏块数阈值。
    pub fn set_window_fast_path_max_blocks(&mut self, window_id: WindowId, max_blocks: usize) {
        if let Some(w) = self.inner.window_mut(&window_id) {
            w.set_sync_fast_path_max_blocks(max_blocks);
        }
    }

    /// 通知 Frame 侧有任意 face 定义修改（含未启用/注释属性；下游由 Early Cutoff 过滤）。
    pub fn notify_frame_face_changed(&mut self, frame_id: FrameId) {
        if let Some(f) = self.inner.frame_mut(&frame_id) {
            f.mark_face_input_dirty();
        }
    }

    /// 通知 Frame 侧活跃渲染 face 发生变化并立刻向在途后台触发 `P0` 抢占。
    pub fn notify_frame_active_face_preempt(&mut self, frame_id: FrameId) {
        if let Some(f) = self.inner.frame_mut(&frame_id) {
            f.preempt_active_faces();
        }
    }

    /// 通知 Frame 侧显示变量发生变化。
    pub fn notify_frame_display_vars_changed(&mut self, frame_id: FrameId) {
        if let Some(f) = self.inner.frame_mut(&frame_id) {
            f.mark_display_vars_dirty();
        }
    }

    /// 在冻结的稳定化读阶段收敛指定 `(frame_id, buffer_id)` 共享桶（绝不推进任何输入时钟）。
    fn eval_shared_deps_frozen(
        &mut self,
        frame_id: FrameId,
        frame_input: &FrameSharedInput,
        buffer_id: BufferId,
        snap: &BufferSnapshot,
    ) -> SharedWindowDeps {
        let (face_summary, display_vars, face_dep, vars_dep, active_face_preempt_dep) = {
            let f = self.ensure_frame(frame_id);
            let (fm, vm) = f.eval_shared(frame_input);
            (
                fm,
                vm,
                DepGuard::from_signal(f.face_downstream_signal()),
                DepGuard::from_signal(f.vars_downstream_signal()),
                DepGuard::from_signal(f.active_face_preempt_signal()),
            )
        };
        let (syntax_summary, buffer_dep) = {
            let b = self.ensure_buffer(buffer_id);
            let sm = b.eval_shared(snap);
            (sm, DepGuard::from_signal(b.downstream_signal()))
        };
        SharedWindowDeps {
            frame_id,
            buffer_id,
            face_summary,
            display_vars,
            syntax_summary,
            face_dep,
            vars_dep,
            active_face_preempt_dep,
            buffer_dep,
        }
    }

    /// 便捷共享桶收敛入口（单次写-推-读收敛指定 `(frame_id, buffer_id)`，返回只读 [`SharedWindowDeps`]）。
    pub fn eval_shared_deps(
        &mut self,
        frame_id: FrameId,
        frame_input: &FrameSharedInput,
        buffer_id: BufferId,
        snap: &BufferSnapshot,
    ) -> SharedWindowDeps {
        let proof = WriteProof(());
        self.ensure_buffer(buffer_id)
            .commit_ingested_lsn(snap.lsn, &proof);
        self.eval_shared_deps_frozen(frame_id, frame_input, buffer_id, snap)
    }

    fn forward_host_effect_if_needed(
        &self,
        buffer_id: BufferId,
        sig: &IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>>,
    ) {
        if let IncSignal::Abort(IncAbort::Effect(req)) = sig
            && let Some(mb) = &self.mailbox
        {
            mb.push_host_effect(buffer_id, *req);
        }
    }

    /// 入口 1：交互渲染帧单窗求值（经 `WriteCap → advance_with → ReadCap` 驱动合帧门控 + `BudgetedFrameInterp`）。
    pub fn eval_window_budgeted(
        &mut self,
        window_id: WindowId,
        frame_input: &FrameSharedInput,
        input: &WindowEvalInput,
        now: Instant,
        budget: Duration,
    ) -> IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>> {
        self.eval_window_budgeted_with_clock(
            window_id,
            frame_input,
            input,
            now,
            now + budget,
            Arc::new(SystemClock),
        )
    }

    /// 带可插拔时钟 [`ConcClock`] 的预算帧求值入口（便于确定性测试注入虚拟同拍竞争时钟，复用 100% 生产逻辑）。
    #[allow(clippy::too_many_arguments)]
    pub fn eval_window_budgeted_with_clock<C: ConcClock>(
        &mut self,
        window_id: WindowId,
        frame_input: &FrameSharedInput,
        input: &WindowEvalInput,
        wall_now: Instant,
        budget_deadline: C::Time,
        clock: Arc<C>,
    ) -> IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>> {
        let mut write = self.begin_write(frame_input.clone());
        write.ingest_window(window_id, input.clone());
        write.advance_with(|mut read| {
            let shared = read.eval_shared(input.frame_id, input.buffer_id, &input.snap);
            read.eval_window_budgeted_with_clock(
                window_id,
                input,
                &shared,
                wall_now,
                budget_deadline,
                clock,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_window_budgeted_in_frozen_rev<C: ConcClock>(
        &mut self,
        rev_lease: RevLease,
        window_id: WindowId,
        input: &WindowEvalInput,
        shared: &SharedWindowDeps,
        wall_now: Instant,
        budget_deadline: C::Time,
        clock: Arc<C>,
    ) -> IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>> {
        self.ensure_window(
            window_id,
            input.frame_id,
            input.buffer_id,
            input.snap.clone(),
            input.ctx.clone(),
            input.demand,
        );

        // 1. 合帧门控：未到 16ms 合帧点的高频刷屏窗直接 0 重算复读上次快照！
        {
            let win = self.inner.window_mut(&window_id).expect("window exists");
            if !win.coalesce_due(wall_now)
                && let Some(cached) = win.peek_last_output().cloned()
            {
                win.stats.coalesce_skips += 1;
                return IncSignal::Ready(cached);
            }
        }

        let wake = self.wake_for_buffer(input.buffer_id);
        let exec = Arc::clone(&self.executor);

        // 2. 当场实例化短命 `BudgetedFrameInterp` 求值同一份 `window_pipeline`。
        let win_tag = window_work_tag(window_id);
        let win = self.inner.window_mut(&window_id).expect("window exists");
        win.bg_wake_armed.store(false, Ordering::SeqCst);
        win.stats.frame_evals += 1;
        let (working_seed, fast_candidate) = win.prepare_for_eval(input, &mut self.flight);
        let was_green = win.body_slot.try_green().is_some();
        let body_input_dep = DepGuard::from_signal(win.body_input_watch.clone());
        let chrome_input_dep = DepGuard::from_signal(win.chrome_input_watch.clone());
        let max_blocks = win.sync_fast_path_max_blocks;

        self.flight.restrict_next_scope_to(&[win_tag]);
        let sig = {
            let mut interp = BudgetedFrameInterp::<DepGuard, HostEffectReq, IncError<()>, C>::new(
                rev_lease,
                budget_deadline,
                exec,
                &mut self.flight,
                clock,
                None,
            );
            let c = interp.dsl();
            let expr = window_pipeline(
                c,
                &mut win.body_slot,
                &mut win.chrome_slot,
                WindowPipelineArgs {
                    shared,
                    work_tag: win_tag,
                    working_seed,
                    demand: input.demand,
                    point_byte: input.point_byte,
                    point_line_1based: input.point_line_1based,
                    modified: input.modified,
                    fast_candidate,
                    sync_fast_path_max_blocks: max_blocks,
                    body_input_dep,
                    chrome_input_dep,
                },
            );
            interp.eval(expr)
        };
        win.record_eval_signal(&sig, was_green, Some(wall_now));
        if matches!(sig, IncSignal::Degraded { in_flight: true, .. }) {
            // 先武装再检查竞态窗口内刚完成的块：若已有块到达则立即并入并轻推一次主循环。
            win.bg_wake_armed.store(true, Ordering::SeqCst);
            let raced = Self::reap_window_from_flight(win, &mut self.flight);
            if raced > 0
                && let Some(ext) = &wake
            {
                ext.wake();
            }
        }
        self.forward_host_effect_if_needed(input.buffer_id, &sig);
        sig
    }

    /// 入口 1b：整帧多窗口批量求值（写阶段统一按 `BufferId` 归并最高 LSN 并一次性 `bump`，
    /// 随后推进至冻结名义品牌 `ReadCap<'_, 'id>` 批量求值，彻底杜绝同轮次中途修改输入）。
    pub fn eval_frame(
        &mut self,
        frame_input: &FrameSharedInput,
        windows: &[(WindowId, WindowEvalInput)],
        now: Instant,
        budget: Duration,
    ) -> Vec<(WindowId, IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>>)> {
        let mut write = self.begin_write(frame_input.clone());
        for (wid, input) in windows {
            write.ingest_window(*wid, input.clone());
        }
        write.advance_with(|read| read.eval_all(now, budget))
    }

    /// 入口 2：突发 Elisp 强同步查询（`(posn-at-point)` / `(window-end)`）。
    ///
    /// - 无条件穿透 16ms 合帧窗；
    /// - 经 `WriteCap → advance_with → ReadCap` 挂载 [`ImmediateInterp`] 驱动同一份 [`window_pipeline`]，直接接管在途块（0 双发）。
    pub fn query_window_sync(
        &mut self,
        window_id: WindowId,
        frame_input: &FrameSharedInput,
        input: &WindowEvalInput,
    ) -> IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>> {
        let mut write = self.begin_write(frame_input.clone());
        write.ingest_window(window_id, input.clone());
        write.advance_with(|mut read| {
            let shared = read.eval_shared(input.frame_id, input.buffer_id, &input.snap);
            read.query_window_sync(window_id, input, &shared)
        })
    }

    fn query_window_sync_in_frozen_rev(
        &mut self,
        rev_lease: RevLease,
        window_id: WindowId,
        input: &WindowEvalInput,
        shared: &SharedWindowDeps,
    ) -> IncSignal<WindowEvalOutput, HostEffectReq, IncError<()>> {
        self.ensure_window(
            window_id,
            input.frame_id,
            input.buffer_id,
            input.snap.clone(),
            input.ctx.clone(),
            input.demand,
        );
        let exec = Arc::clone(&self.executor);
        let win_tag = window_work_tag(window_id);

        let win = self.inner.window_mut(&window_id).expect("window exists");
        win.stats.sync_queries += 1;
        let (working_seed, fast_candidate) = win.prepare_for_eval(input, &mut self.flight);
        let was_green = win.body_slot.try_green().is_some();
        let body_input_dep = DepGuard::from_signal(win.body_input_watch.clone());
        let chrome_input_dep = DepGuard::from_signal(win.chrome_input_watch.clone());
        let max_blocks = win.sync_fast_path_max_blocks;

        self.flight.restrict_next_scope_to(&[win_tag]);
        let sig = {
            let mut interp = ImmediateInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
                rev_lease,
                exec,
                &mut self.flight,
                Arc::new(SystemClock),
                None,
            );
            let c = interp.dsl();
            let expr = window_pipeline(
                c,
                &mut win.body_slot,
                &mut win.chrome_slot,
                WindowPipelineArgs {
                    shared,
                    work_tag: win_tag,
                    working_seed,
                    demand: input.demand,
                    point_byte: input.point_byte,
                    point_line_1based: input.point_line_1based,
                    modified: input.modified,
                    fast_candidate,
                    sync_fast_path_max_blocks: max_blocks,
                    body_input_dep,
                    chrome_input_dep,
                },
            );
            interp.eval(expr)
        };
        win.record_eval_signal(&sig, was_green, Some(Instant::now()));
        self.forward_host_effect_if_needed(input.buffer_id, &sig);
        sig
    }

    /// 入口 3：空闲多窗并行收割与预热（写阶段统一归并双窗 Buffer LSN，推进至冻结 [`ReadCap`] 后并行驱动 [`CoalescedBgInterp`]）。
    #[allow(clippy::too_many_arguments)]
    pub fn reap_and_prewarm_pair(
        &mut self,
        win_a_id: WindowId,
        input_a: &WindowEvalInput,
        win_b_id: WindowId,
        input_b: &WindowEvalInput,
        frame_input: &FrameSharedInput,
        deadline: Option<Instant>,
    ) -> IncSignal<(WindowEvalOutput, WindowEvalOutput), HostEffectReq, IncError<()>> {
        let mut write = self.begin_write(frame_input.clone());
        write.ingest_window(win_a_id, input_a.clone());
        write.ingest_window(win_b_id, input_b.clone());
        write.advance_with(|mut read| {
            read.wm.ensure_window(
                win_a_id,
                input_a.frame_id,
                input_a.buffer_id,
                input_a.snap.clone(),
                input_a.ctx.clone(),
                input_a.demand,
            );
            read.wm.ensure_window(
                win_b_id,
                input_b.frame_id,
                input_b.buffer_id,
                input_b.snap.clone(),
                input_b.ctx.clone(),
                input_b.demand,
            );

            let shared_a = read.eval_shared(input_a.frame_id, input_a.buffer_id, &input_a.snap);
            let shared_b = read.eval_shared(input_b.frame_id, input_b.buffer_id, &input_b.snap);
            let rev_lease = read.lease();
            let wm = read.wm;
            let exec = Arc::clone(&wm.executor);
            let input_preempt = Arc::clone(&wm.input_preempt);
            let wake = wm.wake_for_buffer(input_a.buffer_id);
            let tag_a = window_work_tag(win_a_id);
            let tag_b = window_work_tag(win_b_id);

            let Some((win_a, win_b)) = wm.inner.disjoint_windows_mut(&win_a_id, &win_b_id) else {
                return IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled));
            };
            win_a.stats.bg_prewarms += 1;
            win_b.stats.bg_prewarms += 1;

            let (seed_a, fast_a) = win_a.prepare_for_eval(input_a, &mut wm.flight);
            let was_green_a = win_a.body_slot.try_green().is_some();
            let body_dep_a = DepGuard::from_signal(win_a.body_input_watch.clone());
            let chrome_dep_a = DepGuard::from_signal(win_a.chrome_input_watch.clone());
            let max_a = win_a.sync_fast_path_max_blocks;

            let (seed_b, fast_b) = win_b.prepare_for_eval(input_b, &mut wm.flight);
            let was_green_b = win_b.body_slot.try_green().is_some();
            let body_dep_b = DepGuard::from_signal(win_b.body_input_watch.clone());
            let chrome_dep_b = DepGuard::from_signal(win_b.chrome_input_watch.clone());
            let max_b = win_b.sync_fast_path_max_blocks;

            wm.flight.restrict_next_scope_to(&[tag_a, tag_b]);
            let sig = {
                let mut interp = CoalescedBgInterp::<DepGuard, HostEffectReq, IncError<()>>::new(
                    rev_lease,
                    deadline,
                    input_preempt,
                    exec,
                    &mut wm.flight,
                    Arc::new(SystemClock),
                    wake,
                );
                let c = interp.dsl();
                let expr_a = window_pipeline(
                    c,
                    &mut win_a.body_slot,
                    &mut win_a.chrome_slot,
                    WindowPipelineArgs {
                        shared: shared_a.deps(),
                        work_tag: tag_a,
                        working_seed: seed_a,
                        demand: input_a.demand,
                        point_byte: input_a.point_byte,
                        point_line_1based: input_a.point_line_1based,
                        modified: input_a.modified,
                        fast_candidate: fast_a,
                        sync_fast_path_max_blocks: max_a,
                        body_input_dep: body_dep_a,
                        chrome_input_dep: chrome_dep_a,
                    },
                );
                let expr_b = window_pipeline(
                    c,
                    &mut win_b.body_slot,
                    &mut win_b.chrome_slot,
                    WindowPipelineArgs {
                        shared: shared_b.deps(),
                        work_tag: tag_b,
                        working_seed: seed_b,
                        demand: input_b.demand,
                        point_byte: input_b.point_byte,
                        point_line_1based: input_b.point_line_1based,
                        modified: input_b.modified,
                        fast_candidate: fast_b,
                        sync_fast_path_max_blocks: max_b,
                        body_input_dep: body_dep_b,
                        chrome_input_dep: chrome_dep_b,
                    },
                );
                interp.eval(c.join(expr_a, expr_b))
            };
            match &sig {
                IncSignal::Ready((oa, ob)) => {
                    win_a.record_eval_signal(
                        &IncSignal::Ready(oa.clone()),
                        was_green_a,
                        Some(Instant::now()),
                    );
                    win_b.record_eval_signal(
                        &IncSignal::Ready(ob.clone()),
                        was_green_b,
                        Some(Instant::now()),
                    );
                }
                IncSignal::Degraded {
                    value: Some((oa, ob)),
                    in_flight,
                } => {
                    win_a.record_eval_signal(
                        &IncSignal::Degraded {
                            value: Some(oa.clone()),
                            in_flight: *in_flight,
                        },
                        was_green_a,
                        Some(Instant::now()),
                    );
                    win_b.record_eval_signal(
                        &IncSignal::Degraded {
                            value: Some(ob.clone()),
                            in_flight: *in_flight,
                        },
                        was_green_b,
                        Some(Instant::now()),
                    );
                }
                IncSignal::Abort(IncAbort::Effect(req)) => {
                    if let Some(mb) = &wm.mailbox {
                        mb.push_host_effect(input_a.buffer_id, *req);
                    }
                }
                _ => {}
            }
            sig
        })
    }

    fn reap_window_from_flight(win: &mut WindowIncState, flight: &mut FlightScope) -> usize {
        let ready = flight
            .drain_ready_for_tag::<TreeChunkOutput<BodyBlockModel>, HostEffectReq, IncError<()>>(
                win.work_tag(),
            );
        let mut merged = 0usize;
        for (_key, res) in ready {
            if let Ok(chunk_out) = res {
                let (next, changed) = win.working_body.merge_chunk(chunk_out);
                if changed {
                    win.committed_body = Arc::new(next.view.clone());
                    win.working_body = next;
                    merged += 1;
                }
            }
        }
        if merged > 0 {
            win.stats.reaped_chunks += merged as u64;
        }
        merged
    }

    /// 非阻塞收割指定窗口已完成的所有后台 Rayon 块（响应主循环 `P5 IncrementalViewReady` 唤醒）。
    /// 返回本次实际并入持久化 Rope 的块数。
    pub fn reap_ready_chunks(&mut self, window_id: WindowId) -> usize {
        let Some(win) = self.inner.window_mut(&window_id) else {
            return 0;
        };
        Self::reap_window_from_flight(win, &mut self.flight)
    }

    /// 非阻塞收割所有展示指定 `buffer_id` 的活体窗口中已完成的后台 Rayon 块（响应主循环 `P5 ViewReady(buffer_id)`）。
    pub fn reap_ready_chunks_for_buffer(&mut self, buffer_id: BufferId) -> usize {
        let target_wins: Vec<WindowId> = self
            .inner
            .windows()
            .iter()
            .filter_map(|(&wid, w)| (w.buffer_id == buffer_id).then_some(wid))
            .collect();
        let mut total = 0usize;
        for wid in target_wins {
            total += self.reap_ready_chunks(wid);
        }
        total
    }

    /// 零副作用静态解释同一份 [`window_pipeline`]，导出 DAG 结构用于诊断与可视化。
    pub fn explain_window_static(
        &mut self,
        window_id: WindowId,
        frame_input: &FrameSharedInput,
        input: &WindowEvalInput,
    ) -> ExplainNode {
        let mut write = self.begin_write(frame_input.clone());
        write.ingest_window(window_id, input.clone());
        write.advance_with(|mut read| {
            read.wm.ensure_window(
                window_id,
                input.frame_id,
                input.buffer_id,
                input.snap.clone(),
                input.ctx.clone(),
                input.demand,
            );
            let shared = read.eval_shared(input.frame_id, input.buffer_id, &input.snap);
            let win_tag = window_work_tag(window_id);
            let win = read.wm.inner.window_mut(&window_id).expect("window exists");
            let body_input_dep = DepGuard::from_signal(win.body_input_watch.clone());
            let chrome_input_dep = DepGuard::from_signal(win.chrome_input_watch.clone());
            let max_blocks = win.sync_fast_path_max_blocks;
            let working_seed = win.working_body.clone();
            let c = StaticExplain::<DepGuard, HostEffectReq, IncError<()>>::NEW;
            let expr = window_pipeline(
                c,
                &mut win.body_slot,
                &mut win.chrome_slot,
                WindowPipelineArgs {
                    shared: shared.deps(),
                    work_tag: win_tag,
                    working_seed,
                    demand: input.demand,
                    point_byte: input.point_byte,
                    point_line_1based: input.point_line_1based,
                    modified: input.modified,
                    fast_candidate: None,
                    sync_fast_path_max_blocks: max_blocks,
                    body_input_dep,
                    chrome_input_dep,
                },
            );
            StaticExplain::<DepGuard, HostEffectReq, IncError<()>>::explain(expr)
        })
    }

    /// 入口 4：GC 标记前一键弃根（遍历三桶全部槽位释放过期强引用，完整保留无 GC 根 `cutoff_key`）。
    pub fn drop_stale_gc_roots(&mut self) -> usize {
        self.inner.drop_stale_gc_roots()
    }

    /// 入口 5：关窗销毁（立即按 `tag` 取消该窗全部在途 Rayon 作业并清除唤醒器，零泄漏）。
    #[inline]
    pub fn remove_window(&mut self, window_id: WindowId) -> bool {
        let tag = window_work_tag(window_id);
        self.flight.cancel_tag(tag, NackReason::Closed);
        self.flight.set_tag_wake(tag, None);
        self.inner.remove_window(&window_id).is_some()
    }

    /// 杀 Buffer 销毁。
    #[inline]
    pub fn remove_buffer(&mut self, buffer_id: BufferId) -> bool {
        self.inner.remove_buffer(&buffer_id).is_some()
    }

    /// 关 Frame 销毁。
    #[inline]
    pub fn remove_frame(&mut self, frame_id: FrameId) -> bool {
        self.inner.remove_frame(&frame_id).is_some()
    }

    /// 帧末生命周期收割：清理已关闭窗口并按 `tag` 立即取消其残留后台任务，彻底消除关窗泄漏。
    pub fn retain_live_windows(&mut self, live: &[WindowId]) -> usize {
        let live_set: HashSet<WindowId> = live.iter().copied().collect();
        let dead: Vec<WindowId> = self
            .inner
            .windows()
            .keys()
            .copied()
            .filter(|id| !live_set.contains(id))
            .collect();
        let count = dead.len();
        for id in dead {
            self.remove_window(id);
        }
        count
    }

    /// 按指定 Frame 作用域收割已关闭窗口（多 Frame / Child-Frame 共存时绝不误删其他 Frame 的活体窗口！）。
    pub fn retain_live_windows_for_frame(
        &mut self,
        frame_id: FrameId,
        live_in_frame: &[WindowId],
    ) -> usize {
        let live_set: HashSet<WindowId> = live_in_frame.iter().copied().collect();
        let dead: Vec<WindowId> = self
            .inner
            .windows()
            .iter()
            .filter_map(|(&wid, w)| {
                (w.frame_id == frame_id && !live_set.contains(&wid)).then_some(wid)
            })
            .collect();
        let count = dead.len();
        for id in dead {
            self.remove_window(id);
        }
        count
    }

    /// 收割已销毁的 Frame 及其名下残留窗口。
    pub fn retain_live_frames(&mut self, live_frames: &[FrameId]) -> usize {
        let live_set: HashSet<FrameId> = live_frames.iter().copied().collect();
        let dead_frames: Vec<FrameId> = self
            .inner
            .frames()
            .keys()
            .copied()
            .filter(|id| !live_set.contains(id))
            .collect();
        let dead_wins: Vec<WindowId> = self
            .inner
            .windows()
            .iter()
            .filter_map(|(&wid, w)| (!live_set.contains(&w.frame_id)).then_some(wid))
            .collect();
        for wid in dead_wins {
            self.remove_window(wid);
        }
        let count = dead_frames.len();
        for fid in dead_frames {
            self.inner.remove_frame(&fid);
        }
        count
    }

    /// 收割已被 `kill-buffer` 销毁的 Buffer 桶，防止临时 Buffer 震荡导致哈希表无限增长。
    pub fn retain_live_buffers(&mut self, is_alive: impl Fn(BufferId) -> bool) -> usize {
        let dead: Vec<BufferId> = self
            .inner
            .buffers()
            .keys()
            .copied()
            .filter(|&id| !is_alive(id))
            .collect();
        let count = dead.len();
        for bid in dead {
            self.inner.remove_buffer(&bid);
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neomacs_cml::WaitStatus;
    use neomacs_inc::{ConcClock, CondvarWakeNotifier};
    use neovm_core::Context;
    use neovm_core::Value;
    use neovm_core::buffer::EmacsByteRange;
    use neovm_core::emacs_core::eval::keyboard::{InputEvent, KeyEvent};
    use neovm_core::host_effect::wake::IncrementalHostNotice;
    use neovm_core::host_input::HostInputPublisher;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use std::sync::{Condvar, Mutex};

    #[derive(Default)]
    struct TestGate {
        open: Mutex<bool>,
        cv: Condvar,
    }

    impl TestGate {
        fn new() -> Arc<Self> {
            Arc::new(Self::default())
        }
        fn open(&self) {
            let mut g = self.open.lock().unwrap();
            *g = true;
            self.cv.notify_all();
        }
        fn wait(&self) {
            let mut g = self.open.lock().unwrap();
            while !*g {
                g = self.cv.wait(g).unwrap();
            }
        }
    }

    struct GatedMvExecutor {
        pool: MvComputePool,
        dispatched: AtomicUsize,
        gates: Mutex<HashMap<usize, Arc<TestGate>>>,
        started_notify: Mutex<HashMap<usize, Arc<TestGate>>>,
    }

    impl GatedMvExecutor {
        fn new(threads: usize) -> Self {
            Self {
                pool: MvComputePool::with_threads(threads),
                dispatched: AtomicUsize::new(0),
                gates: Mutex::new(HashMap::new()),
                started_notify: Mutex::new(HashMap::new()),
            }
        }

        fn gate_dispatch(&self, idx: usize, gate: Arc<TestGate>) {
            self.gates.lock().unwrap().insert(idx, gate);
        }

        fn notify_on_start(&self, idx: usize, gate: Arc<TestGate>) {
            self.started_notify.lock().unwrap().insert(idx, gate);
        }

        fn dispatch_count(&self) -> usize {
            self.dispatched.load(Ordering::Acquire)
        }
    }

    impl ChunkExecutor for GatedMvExecutor {
        fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
            let idx = self.dispatched.fetch_add(1, Ordering::AcqRel);
            let gate = self.gates.lock().unwrap().get(&idx).cloned();
            let started = self.started_notify.lock().unwrap().get(&idx).cloned();
            self.pool.spawn_chunk(Box::new(move || {
                if let Some(s) = started {
                    s.open();
                }
                if let Some(g) = gate {
                    g.wait();
                }
                task();
            }));
        }
    }

    #[derive(Default)]
    struct DeferredExecutor {
        tasks: Mutex<Vec<Box<dyn FnOnce() + Send + 'static>>>,
    }

    impl ChunkExecutor for DeferredExecutor {
        fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
            self.tasks.lock().unwrap().push(task);
        }
    }

    fn make_context_with_two_buffers(text_a: &str, text_b: &str) -> (Context, BufferId, BufferId) {
        let mut ctx = Context::new(
            neovm_core::emacs_core::eval_hook_installers::install_eval_hooks(),
        );
        let a = ctx.edit.buffers.create_buffer("*win-a-rust*");
        ctx.edit.buffers.get_mut(a).unwrap().insert(text_a);
        let b = ctx.edit.buffers.create_buffer("*win-b-agent-shell*");
        ctx.edit.buffers.get_mut(b).unwrap().insert(text_b);
        (ctx, a, b)
    }

    /// 完整复现 `DSL_LANGUAGE_SPEC.md §3.1` 的 200ms 六拍极限混战（T1–T6）：
    /// - T1：空间轴同帧异策略（Win A 单字符编辑 0.1ms `ifte` 快路径直出 vs Win B 16ms 合帧窗 0 重算）；
    /// - T2：同帧内混合（Win A 大粘贴超时降级 `Degraded(Some((half_body, fresh_chrome)))`，`body_slot` 不误标 Green）；
    /// - T3：时间轴同步提权（Win A 切 `ImmediateInterp` 接管在途块 0 双发，Win B 穿透 16ms 合帧窗同步收敛）；
    /// - T4：未着色区 `NeedHostEffect(NeedFontify)` 穿透 `ifte`/`join` 触发 LIFO `with_rollback`、自动写信箱且保留已合并块；
    /// - T5：`P0` 上游脏与 `P3` 预算同拍竞争绝对胜出 + GC `drop_stale_gc_roots()` 后注释面变动仍命中 Early Cutoff；
    /// - T6：`CoalescedBgInterp` 多窗 `join` 按块量子公平推进 + `P1 UserInput` 到达瞬间抢占让核。
    #[test]
    fn full_200ms_six_beat_multi_strategy_battle_scene_t1_through_t6() {
        let line_a = "fn main_editor_rust_line_64_bytes_exact_padding_01234567890123\n"; // 63B
        let line_b = "[agent-shell] streaming build output line 0123456789abcdef\n";
        let (mut ctx, buf_a, buf_b) =
            make_context_with_two_buffers(&line_a.repeat(120), &line_b.repeat(120));

        let frame_id = FrameId(1);
        let win_a = WindowId(10);
        let win_b = WindowId(20);
        let base_ctx_a = BodyLayoutContext {
            window_id: win_a.0,
            ..BodyLayoutContext::default()
        };
        let base_ctx_b = BodyLayoutContext {
            window_id: win_b.0,
            ..BodyLayoutContext::default()
        };
        let vp_a0 = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(2048),
        ));
        let vp_b0 = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(2048),
        ));

        let exec = Arc::new(GatedMvExecutor::new(2));
        let mailbox = Arc::clone(ctx.processes().incremental_mailbox());
        let mut wm = WindowManager::with_mailbox(exec.clone(), Arc::clone(&mailbox));
        let mut frame_input = FrameSharedInput {
            active_faces_hash: 0xAAAA_1111,
            active_face_count: 16,
            total_face_entries: 32,
            display_vars_hash: 0x1001,
        };

        // 冷启动预热首帧（让 T1 在稳态下发生）
        let t0 = Instant::now();
        {
            let b_a = ctx.edit.buffers.get(buf_a).unwrap();
            let b_b = ctx.edit.buffers.get(buf_b).unwrap();
            wm.ensure_window_from_buffer(win_a, frame_id, b_a, base_ctx_a.clone(), vp_a0);
            wm.ensure_window_from_buffer(win_b, frame_id, b_b, base_ctx_b.clone(), vp_b0);
            wm.set_window_coalesce_interval(win_b, Some(Duration::from_millis(16)));

            let in_a = WindowEvalInput::capture_from_buffer(
                frame_id,
                b_a,
                Lsn::default(),
                base_ctx_a.clone(),
                vp_a0,
            );
            let in_b = WindowEvalInput::capture_from_buffer(
                frame_id,
                b_b,
                Lsn::default(),
                base_ctx_b.clone(),
                vp_b0,
            );
            assert!(wm.query_window_sync(win_a, &frame_input, &in_a).is_ready());
            assert!(wm.query_window_sync(win_b, &frame_input, &in_b).is_ready());
            wm.window_mut(win_b).unwrap().last_refreshed = Some(t0);
        }

        // ==================== T1 (t = 2ms)：空间轴混合 ====================
        // Win B 收到 20 条进程输出（仍在 16ms 合帧窗内）；Win A 敲入 1 个字符。
        let dispatches_before_t1 = exec.dispatch_count();
        let lsn_a_before_t1 = wm.window(win_a).unwrap().applied_lsn();
        let lsn_b_before_t1 = wm.window(win_b).unwrap().applied_lsn();
        {
            let b_b = ctx.edit.buffers.get_mut(buf_b).unwrap();
            let end_b = b_b.total_emacs_byte_end_pos();
            b_b.goto_emacs_byte_pos(end_b);
            for _ in 0..20 {
                b_b.insert(line_b);
            }
            let b_a = ctx.edit.buffers.get_mut(buf_a).unwrap();
            b_a.goto_emacs_byte_pos(EmacsBytePos::new(5));
            b_a.insert("X");
        }
        let t1 = t0 + Duration::from_millis(2);
        let in_a_t1 = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_a).unwrap(),
            lsn_a_before_t1,
            base_ctx_a.clone(),
            vp_a0,
        );
        let in_b_t1 = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_b).unwrap(),
            lsn_b_before_t1,
            base_ctx_b.clone(),
            vp_b0,
        );
        let t1_res = wm.eval_frame(
            &frame_input,
            &[(win_a, in_a_t1), (win_b, in_b_t1.clone())],
            t1,
            Duration::from_millis(10),
        );
        match &t1_res[0].1 {
            IncSignal::Ready(out) => {
                assert!(
                    out.body.value.used_fast_path,
                    "T1 Win A 单字符编辑必须命中 ifte 同步快路径直出"
                );
            }
            other => panic!("T1 Win A 应 Ready，实际: {other:?}"),
        }
        assert!(t1_res[1].1.is_ready(), "T1 Win B 应复读合帧旧快照");
        assert_eq!(
            wm.window(win_b).unwrap().stats.coalesce_skips,
            1,
            "T1 Win B 16ms 合帧窗内必须跳过重算"
        );
        assert_eq!(
            exec.dispatch_count(),
            dispatches_before_t1,
            "T1 两窗合计应产生 0 次 Rayon 派发"
        );

        // ==================== T2 (t = 16ms)：同帧内混合（半物化正文 ⊗ 最新 Chrome）====================
        // Win A 粘贴大量文本并跳到尚未测量的新视口（2 块 = 4096B），挂门栓阻塞块 1 触发预算降级。
        let lsn_a_before_t2 = wm.window(win_a).unwrap().applied_lsn();
        {
            let b_a = ctx.edit.buffers.get_mut(buf_a).unwrap();
            let end = b_a.total_emacs_byte_end_pos();
            b_a.goto_emacs_byte_pos(end);
            b_a.insert(&line_a.repeat(200));
        }
        let vp_a_t2 = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(4096),
            EmacsBytePos::new(8192), // 2 个未测 2048B 块 > max_blocks(1)，强制软截断进 focus_parked
        ));
        let next_dispatch_idx = exec.dispatch_count();
        let gate_t2_block1 = TestGate::new();
        exec.gate_dispatch(next_dispatch_idx + 1, Arc::clone(&gate_t2_block1));

        let in_a_t2 = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_a).unwrap(),
            lsn_a_before_t2,
            base_ctx_a.clone(),
            vp_a_t2,
        );
        let expected_t2_line = in_a_t2.point_line_1based;
        let t2 = t0 + Duration::from_millis(16);
        let sig_a_t2 = wm.eval_window_budgeted(
            win_a,
            &frame_input,
            &in_a_t2,
            t2,
            Duration::from_millis(15),
        );
        let t2_block0_arc = match sig_a_t2 {
            IncSignal::Degraded {
                value: Some(out),
                in_flight: true,
            } => {
                assert!(
                    !out.body.value.used_fast_path,
                    "T2 大跳转必须由 ifte 软截断切入 focus_parked"
                );
                assert_eq!(
                    out.chrome.value.point_line_1based, expected_t2_line,
                    "T2 降级帧必须携带最新同步 Chrome 光标行号"
                );
                // 找到刚刚在 [4096, 6144) 合并的已测块 Arc
                let (idx, _) = out.body.value.focus.view.seek_byte_offset(4096).unwrap();
                Arc::clone(
                    out.body
                        .value
                        .focus
                        .view
                        .tree
                        .get(idx)
                        .unwrap()
                        .measured_block()
                        .unwrap(),
                )
            }
            other => panic!("T2 应返回 Degraded(Some(half_body, fresh_chrome), in_flight=true)，实际: {other:?}"),
        };
        assert!(
            wm.window(win_a).unwrap().body_slot().is_stale(),
            "T2 Degraded 绝不可误标 body_slot 为 Green"
        );
        assert_eq!(wm.window_in_flight_count(win_a), 1);
        let dispatches_after_t2 = wm.window_total_dispatched(win_a);

        // ==================== T3 (t = 17.5ms)：时间轴同步提权（0 双发接管 + 穿透合帧）====================
        // 延迟 15ms 放行 T2 停泊的块 1，同步切 ImmediateInterp 接管；同时对 Win B 穿透 16ms 合帧窗。
        let gate_rel = Arc::clone(&gate_t2_block1);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            gate_rel.open();
        });
        let in_a_t3 = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_a).unwrap(),
            wm.window(win_a).unwrap().applied_lsn(),
            base_ctx_a.clone(),
            vp_a_t2,
        );
        let sig_a_t3 = wm.query_window_sync(win_a, &frame_input, &in_a_t3);
        releaser.join().unwrap();
        match sig_a_t3 {
            IncSignal::Ready(out) => {
                let (idx, _) = out.body.value.focus.view.seek_byte_offset(4096).unwrap();
                let kept = out
                    .body
                    .value
                    .focus
                    .view
                    .tree
                    .get(idx)
                    .unwrap()
                    .measured_block()
                    .unwrap();
                assert!(
                    Arc::ptr_eq(&t2_block0_arc, kept),
                    "T3 Immediate 提权必须零重排直接复用 T2 已合并的 Arc<SceneBlock>"
                );
            }
            other => panic!("T3 Win A 同步提权应 Ready，实际: {other:?}"),
        }
        assert_eq!(
            wm.window_total_dispatched(win_a),
            dispatches_after_t2,
            "T3 接管在途块绝不可双发"
        );
        // Win B 尚在 16ms 合帧窗内，同步查询仍应瞬间穿透并更新至最新 LSN
        wm.window_mut(win_b).unwrap().last_refreshed = Some(Instant::now());
        let b_latest_lsn = ctx.edit.buffers.get(buf_b).unwrap().wal_lsn();
        let sig_b_t3 = wm.query_window_sync(win_b, &frame_input, &in_b_t1);
        match sig_b_t3 {
            IncSignal::Ready(out) => {
                assert_eq!(
                    out.body.value.focus.lsn, b_latest_lsn,
                    "T3 Win B 同步查询必须穿透 16ms 合帧窗收敛到最新 LSN"
                );
            }
            other => panic!("T3 Win B 同步查询应 Ready，实际: {other:?}"),
        }

        // ==================== T4 (t = 18.2ms)：效应中断 + 自动写信箱 + 幂等续跑 ====================
        let ctx_a_fontified = BodyLayoutContext {
            require_fontified: true,
            ..base_ctx_a.clone()
        };
        // 对前 2048B 块着色，[2048, 4096) 保持未着色
        let fontified_sym = Value::symbol("fontified");
        ctx.edit
            .buffers
            .get_mut(buf_a)
            .unwrap()
            .text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(EmacsBytePos::new(0), EmacsBytePos::new(2048)),
                fontified_sym,
                Value::T,
            );
        let vp_a_t4 = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(4096),
        ));
        let in_a_t4 = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_a).unwrap(),
            wm.window(win_a).unwrap().applied_lsn(),
            ctx_a_fontified.clone(),
            vp_a_t4,
        );
        mailbox.clear();
        let sig_a_t4 = wm.query_window_sync(win_a, &frame_input, &in_a_t4);
        assert!(
            matches!(sig_a_t4, IncSignal::Abort(IncAbort::Effect(HostEffectReq::NeedFontify(_)))),
            "T4 遇未着色区间必须返回 IncAbort::Effect(NeedFontify)，实际: {sig_a_t4:?}"
        );
        assert!(
            mailbox.has_pending_host_effect(),
            "T4 Effect(NeedFontify) 必须自动转发至主循环 IncrementalWaitMailbox 供 P4 安全点执行"
        );
        let popped = mailbox.pop_host_effect().unwrap();
        assert_eq!(popped.0, buf_a);
        // 主线程在安全点完成着色后幂等续跑
        ctx.edit
            .buffers
            .get_mut(buf_a)
            .unwrap()
            .text_props_put_property_in_emacs_byte_range(
                EmacsByteRange::new(EmacsBytePos::new(2048), EmacsBytePos::new(4096)),
                fontified_sym,
                Value::T,
            );
        let in_a_t4_retry = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_a).unwrap(),
            wm.window(win_a).unwrap().applied_lsn(),
            ctx_a_fontified,
            vp_a_t4,
        );
        assert!(
            wm.query_window_sync(win_a, &frame_input, &in_a_t4_retry)
                .is_ready(),
            "T4 主线程着色完成后幂等续跑必须 Ready"
        );

        // ==================== T5 (t = 35ms)：P0 击败 P3 同拍竞争 + GC 弃根保 Early Cutoff ====================
        // 5a. 同拍竞争时钟：首次 wait_until 同时到达预算 deadline 并推脏 Frame 活跃 face（P0）
        struct SameTickFrameClock {
            now: AtomicU64,
            preempt_sig: WatchSignal,
        }
        impl ConcClock for SameTickFrameClock {
            type Time = u64;
            fn now(&self) -> u64 {
                self.now.load(Ordering::Acquire)
            }
            fn wait_until(
                &self,
                min_deadline: Option<u64>,
                _wake: &CondvarWakeNotifier,
            ) -> WaitStatus {
                if let Some(dl) = min_deadline {
                    self.now.store(dl, Ordering::Release);
                }
                self.preempt_sig.bump();
                WaitStatus::DeadlineElapsed
            }
        }
        let deferred = Arc::new(DeferredExecutor::default());
        let mut wm_t5 = WindowManager::with_executor(deferred, None);
        let b_a_ref = ctx.edit.buffers.get(buf_a).unwrap();
        let vp_t5 = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(4096),
        ));
        wm_t5.ensure_window_from_buffer(win_a, frame_id, b_a_ref, base_ctx_a.clone(), vp_t5);
        let preempt_sig_t5 = wm_t5.frame(frame_id).unwrap().active_face_preempt_signal();
        let same_tick_clock = Arc::new(SameTickFrameClock {
            now: AtomicU64::new(0),
            preempt_sig: preempt_sig_t5,
        });
        let in_t5 = WindowEvalInput::capture_from_buffer(
            frame_id,
            b_a_ref,
            Lsn::default(),
            base_ctx_a.clone(),
            vp_t5,
        );
        let sig_t5 = wm_t5.eval_window_budgeted_with_clock(
            win_a,
            &frame_input,
            &in_t5,
            Instant::now(),
            10_u64,
            same_tick_clock,
        );
        assert_eq!(
            sig_t5,
            IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
            "T5 P0 活跃 face 脏与 P3 帧预算同拍到期时，P0 必须绝对击败 P3 取消后台"
        );
        assert_eq!(wm_t5.window_in_flight_count(win_a), 0);

        // 5b. GC 弃根 + 修改未启用注释 face -> 命中无根 cutoff_key 截断，下游 BodyView 保持 Green 0 重排！
        let epoch_before_gc = wm.frame(frame_id).unwrap().face_changed_epoch();
        let green_hits_before_gc = wm.window(win_a).unwrap().stats.green_hits;
        let parked_before_gc = wm.window(win_a).unwrap().stats.parked_evals;
        let dispatched_before_gc = wm.window_total_dispatched(win_a);
        frame_input.total_face_entries += 1; // 仅改未启用注释 face，active_faces_hash 不变
        wm.notify_frame_face_changed(frame_id);
        let dropped = wm.drop_stale_gc_roots();
        assert!(dropped >= 1, "GC 标记前应释放过期 FrameFaceSummary 强引用");
        assert!(
            wm.frame(frame_id).unwrap().face_slot().peek_value().is_none(),
            "过期 FrameFaceSummary 本体已被 GC 释放"
        );
        assert_eq!(
            wm.frame(frame_id).unwrap().face_slot().peek_cutoff_key(),
            Some(&frame_input.active_faces_hash),
            "无 GC 根 cutoff_key 必须完整保留"
        );
        // 再次求值：FrameFaceStore 重算后命中 cutoff_key，epoch 不递增，下游窗口 Green 直通 0 重排！
        let in_a_t5_green = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_a).unwrap(),
            wm.window(win_a).unwrap().applied_lsn(),
            BodyLayoutContext {
                require_fontified: true,
                ..base_ctx_a.clone()
            },
            vp_a_t4,
        );
        assert!(wm
            .eval_window_budgeted(
                win_a,
                &frame_input,
                &in_a_t5_green,
                Instant::now(),
                Duration::from_millis(5),
            )
            .is_ready());
        assert_eq!(
            wm.frame(frame_id).unwrap().face_changed_epoch(),
            epoch_before_gc,
            "GC 弃根后重算命中 cutoff_key，face_epoch 绝不得假递增"
        );
        assert!(wm.frame(frame_id).unwrap().face_cutoff_hits >= 1);
        assert_eq!(
            wm.window(win_a).unwrap().stats.green_hits,
            green_hits_before_gc + 1,
            "Early Cutoff 截断后下游 body_slot 必须命中 Green 快路径"
        );
        assert_eq!(
            wm.window(win_a).unwrap().stats.parked_evals,
            parked_before_gc,
            "Early Cutoff 截断后下游 BodyView 保持 Green，不得触发重新排版"
        );
        assert_eq!(
            wm.window_total_dispatched(win_a),
            dispatched_before_gc,
            "Early Cutoff 截断后不得产生任何 Rayon 块派发"
        );

        // ==================== T6 (t = 50ms)：空闲多窗预热防队头阻塞 + P1 键盘抢占即刻让核 ====================
        let exec_t6 = Arc::new(GatedMvExecutor::new(2));
        let mut wm_t6 = WindowManager::with_executor(exec_t6.clone(), None);
        let b_a_ref = ctx.edit.buffers.get(buf_a).unwrap();
        let b_b_ref = ctx.edit.buffers.get(buf_b).unwrap();
        let vp_bg_a = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(6144), // 3 块
        ));
        let vp_bg_b = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(2048), // 1 块
        ));
        wm_t6.ensure_window_from_buffer(win_a, frame_id, b_a_ref, base_ctx_a.clone(), vp_bg_a);
        wm_t6.ensure_window_from_buffer(win_b, frame_id, b_b_ref, base_ctx_b.clone(), vp_bg_b);
        wm_t6.set_window_fast_path_max_blocks(win_a, 0);
        wm_t6.set_window_fast_path_max_blocks(win_b, 0);

        // 先测一次无按键时的量子公平后台预热收敛
        let in_bg_a = WindowEvalInput::capture_from_buffer(
            frame_id,
            b_a_ref,
            Lsn::default(),
            base_ctx_a.clone(),
            vp_bg_a,
        );
        let in_bg_b = WindowEvalInput::capture_from_buffer(
            frame_id,
            b_b_ref,
            Lsn::default(),
            base_ctx_b.clone(),
            vp_bg_b,
        );
        let bg_ok = wm_t6.reap_and_prewarm_pair(
            win_a,
            &in_bg_a,
            win_b,
            &in_bg_b,
            &frame_input,
            None,
        );
        assert!(bg_ok.is_ready(), "无抢占时 CoalescedBgInterp 应公平收敛双窗");

        // 再测 P1 UserInput 到达瞬间立即抢占取消预热让核
        let mut wm_t6_preempt = WindowManager::with_executor(Arc::new(DeferredExecutor::default()), None);
        wm_t6_preempt.ensure_window_from_buffer(win_a, frame_id, b_a_ref, base_ctx_a, vp_bg_a);
        wm_t6_preempt.ensure_window_from_buffer(win_b, frame_id, b_b_ref, base_ctx_b, vp_bg_b);
        wm_t6_preempt.set_window_fast_path_max_blocks(win_a, 0);
        wm_t6_preempt.set_window_fast_path_max_blocks(win_b, 0);
        wm_t6_preempt.signal_user_input();
        let bg_preempted = wm_t6_preempt.reap_and_prewarm_pair(
            win_a,
            &in_bg_a,
            win_b,
            &in_bg_b,
            &frame_input,
            None,
        );
        assert_eq!(
            bg_preempted,
            IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
            "T6 P1 键盘输入到达必须立刻压制 P5 空闲预热并取消在途作业让核"
        );
    }

    /// 验证多分屏共享同一个 Buffer 桶只算 1 份，且关窗 RAII 立即取消在途任务零泄漏。
    #[test]
    fn split_windows_share_buffer_bucket_once_and_window_close_cancels_in_flight() {
        let line = "fn shared_split_buffer_line_for_two_windows_0123456789abcdef\n";
        let (ctx, buf_id, _) = make_context_with_two_buffers(&line.repeat(160), "x\n");
        let buf = ctx.edit.buffers.get(buf_id).unwrap();

        let frame_id = FrameId(1);
        let win_1 = WindowId(101);
        let win_2 = WindowId(102);
        let vp = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(4096),
        ));

        let exec = Arc::new(GatedMvExecutor::new(2));
        let mut wm = WindowManager::with_executor(exec.clone(), None);
        let frame_input = FrameSharedInput::default();

        let ctx_1 = BodyLayoutContext {
            window_id: win_1.0,
            ..BodyLayoutContext::default()
        };
        let ctx_2 = BodyLayoutContext {
            window_id: win_2.0,
            ..BodyLayoutContext::default()
        };
        let in_1 = WindowEvalInput::capture_from_buffer(frame_id, buf, Lsn::default(), ctx_1.clone(), vp);
        let in_2 = WindowEvalInput::capture_from_buffer(frame_id, buf, Lsn::default(), ctx_2.clone(), vp);

        // 同一帧内评估两个展示同一 Buffer 的分屏窗口 -> BufferIncState 仅计算 1 次！
        let res = wm.eval_frame(
            &frame_input,
            &[(win_1, in_1.clone()), (win_2, in_2)],
            Instant::now(),
            Duration::from_secs(2),
        );
        assert!(res[0].1.is_ready() && res[1].1.is_ready());
        assert_eq!(
            wm.buffer(buf_id).unwrap().recomputes,
            1,
            "同一 Buffer 在两个分屏窗口中打开，同一帧 RevLease 下 BufferIncState 必须仅算 1 次"
        );

        // 为 win_1 挂阻塞门栓并进入 Degraded（留下在途块），然后调用 retain_live_windows 关闭 win_1 -> 零泄漏！
        let gate = TestGate::new();
        let started = TestGate::new();
        let next_idx = exec.dispatch_count();
        exec.gate_dispatch(next_idx, Arc::clone(&gate));
        exec.notify_on_start(next_idx, Arc::clone(&started));
        let vp_new = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(4096),
            EmacsBytePos::new(8192),
        ));
        wm.set_window_fast_path_max_blocks(win_1, 0);
        let in_1_new = WindowEvalInput::capture_from_buffer(
            frame_id,
            buf,
            wm.window(win_1).unwrap().applied_lsn(),
            ctx_1,
            vp_new,
        );
        let deg = wm.eval_window_budgeted(
            win_1,
            &frame_input,
            &in_1_new,
            Instant::now(),
            Duration::from_millis(10),
        );
        assert!(matches!(deg, IncSignal::Degraded { in_flight: true, .. }));
        assert!(wm.window_in_flight_count(win_1) >= 1);

        // 关窗只保留 win_2：win_1 应被移除并立刻按 tag 取消全部在途作业，绝不影响 win_2。
        let reaped = wm.retain_live_windows(&[win_2]);
        assert_eq!(reaped, 1);
        assert!(wm.window(win_1).is_none());
        assert_eq!(wm.window_in_flight_count(win_1), 0);
        assert!(wm.window(win_2).is_some());
        gate.open();
    }

    /// 端到端闭环验证：WindowManager 绑定 Context 的 `IncrementalWaitMailbox` 后，
    /// Degraded 帧中后台 Rayon 块完成自动唤醒休眠中的 `(read-event)` 进入 `P5 IncrementalViewReady` 回调收割。
    #[test]
    fn window_manager_degraded_chunk_completion_wakes_main_loop_read_event() {
        let line = "fn wake_main_loop_from_window_manager_degraded_frame_0123456\n";
        let (mut ctx, buf_id, _) = make_context_with_two_buffers(&line.repeat(160), "y\n");
        let publisher = HostInputPublisher::install(&mut ctx);
        let mailbox = Arc::clone(ctx.processes().incremental_mailbox());

        let exec = Arc::new(GatedMvExecutor::new(2));
        let gate_block1 = TestGate::new();
        exec.gate_dispatch(1, Arc::clone(&gate_block1));

        let mut wm = WindowManager::with_mailbox(exec, Arc::clone(&mailbox));
        let frame_id = FrameId(1);
        let win_id = WindowId(55);
        let vp = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(4096),
        ));
        let layout_ctx = BodyLayoutContext {
            window_id: win_id.0,
            ..BodyLayoutContext::default()
        };
        let input = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_id).unwrap(),
            Lsn::default(),
            layout_ctx,
            vp,
        );

        // 1. 交互帧预算到期返回 Degraded，块 1 停泊在 BodyParkSlot（已自动绑定 view_ready_notifier）。
        let deg = wm.eval_window_budgeted(
            win_id,
            &FrameSharedInput::default(),
            &input,
            Instant::now(),
            Duration::from_millis(15),
        );
        assert!(matches!(deg, IncSignal::Degraded { in_flight: true, .. }));
        mailbox.clear();

        // 2. 安装主循环安全点处理回调：收到 P5 ViewReady(buf_id) 后立刻发 'z' 结束 (read-event)。
        let woke = Arc::new(AtomicBool::new(false));
        let woke_h = Arc::clone(&woke);
        let pub_h = publisher.clone();
        ctx.processes_mut()
            .set_incremental_notice_handler(Some(Box::new(move |_ctx, notice| {
                if notice == (IncrementalHostNotice::ViewReady { buffer_id: buf_id }) {
                    woke_h.store(true, Ordering::Release);
                    let _ = pub_h.send(InputEvent::key_press(KeyEvent::char('z')));
                }
                Ok(true)
            })));

        // 3. 后台 25ms 后放行门栓 -> 块 1 完成 -> 自动触发 view_ready_notifier -> 唤醒休眠中的 (read-event)！
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            gate_block1.open();
        });
        let ev = ctx
            .eval_str("(read-event)")
            .expect("read-event must wake on ViewReady and finish");
        releaser.join().unwrap();

        assert_eq!(ev, Value::fixnum('z' as i64));
        assert!(
            woke.load(Ordering::Acquire),
            "BodyParkSlot 后台块完成必须通过 IncrementalWaitMailbox 唤醒主循环 P5 臂"
        );
        assert!(
            wm.reap_ready_chunks(win_id) >= 1,
            "主循环唤醒后非阻塞 reap_ready_chunks 应成功并入已完成块"
        );
        assert_eq!(wm.window_in_flight_count(win_id), 0);
    }

    /// 验证纯滚动换入仅扫描窗不同的 `WindowRenderAssets` 时，`WindowManager` 不取消在途重叠块，
    /// 且 `WindowIncStats` 如实记录 `resets == 0` 与 `fast_forwards >= 1`。
    #[test]
    fn window_manager_pure_scroll_preserves_in_flight_chunks_and_tracks_reset_stats() {
        use super::super::body_view::WindowRenderAssets;

        let line = "fn scroll_preserves_in_flight_overlap_chunks_0123456789abcdef\n";
        let (ctx, buf_id, _) = make_context_with_two_buffers(&line.repeat(240), "z\n");
        let buf = ctx.edit.buffers.get(buf_id).unwrap();
        let total_b = buf.total_emacs_byte_end_pos().get();

        let exec = Arc::new(GatedMvExecutor::new(2));
        let gate_block1 = TestGate::new();
        exec.gate_dispatch(1, Arc::clone(&gate_block1));

        let mut wm = WindowManager::with_executor(exec.clone(), None);
        let frame_id = FrameId(1);
        let win_id = WindowId(88);

        let assets1 = Arc::new(WindowRenderAssets {
            semantic_hash: 0x1010,
            scan_start_byte: 0,
            scan_end_byte: 4096.min(total_b),
            invisibility_spec_hash: 1,
            ..WindowRenderAssets::default()
        });
        let ctx1 = BodyLayoutContext {
            window_id: win_id.0,
            assets: Some(assets1),
            ..BodyLayoutContext::default()
        };
        let vp1 = TreeDemand::ByteRange(EmacsByteRange::new(
            EmacsBytePos::new(0),
            EmacsBytePos::new(4096.min(total_b)),
        ));
        let in1 = WindowEvalInput::capture_from_buffer(frame_id, buf, Lsn::default(), ctx1, vp1);
        let deg1 = wm.eval_window_budgeted(
            win_id,
            &FrameSharedInput::default(),
            &in1,
            Instant::now(),
            Duration::from_millis(15),
        );
        assert!(matches!(deg1, IncSignal::Degraded { in_flight: true, .. }));
        let dispatches_before = exec.dispatch_count();
        let resets_before = wm.window(win_id).unwrap().stats.resets;

        // 模拟 1 行滚动：仅 `scan_start_byte`/`scan_end_byte` 与 `semantic_hash` 平移，
        // `work_rev` 保持恒定，不得取消块 1 的在途任务，也不得触发 ResetVirtualized！
        let assets2 = Arc::new(WindowRenderAssets {
            semantic_hash: 0x2020,
            scan_start_byte: 62,
            scan_end_byte: 4160.min(total_b),
            invisibility_spec_hash: 1,
            ..WindowRenderAssets::default()
        });
        let ctx2 = BodyLayoutContext {
            window_id: win_id.0,
            assets: Some(assets2),
            ..BodyLayoutContext::default()
        };
        let in2 = WindowEvalInput::capture_from_buffer(
            frame_id,
            buf,
            wm.window(win_id).unwrap().applied_lsn(),
            ctx2,
            vp1,
        );
        let deg2 = wm.eval_window_budgeted(
            win_id,
            &FrameSharedInput::default(),
            &in2,
            Instant::now(),
            Duration::from_millis(10),
        );
        assert!(matches!(deg2, IncSignal::Degraded { in_flight: true, .. }));
        let st = wm.window(win_id).unwrap().stats;
        assert_eq!(st.resets, resets_before, "纯滚动资产平移绝不得触发 ResetVirtualized");
        assert!(st.fast_forwards >= 1, "纯滚动应走 FastForwarded");
        assert_eq!(
            exec.dispatch_count(),
            dispatches_before,
            "纯滚动 FastForwarded（work_rev 不变）不得取消或重复派发在途块"
        );
        gate_block1.open();
    }

    /// 验证同一份 `window_pipeline` 可直接交由 `StaticExplain` 零副作用导出 DAG 结构。
    #[test]
    fn same_window_pipeline_runs_under_static_explain() {
        let (ctx, buf_id, _) = make_context_with_two_buffers("hello world\n", "b\n");
        let mut wm = WindowManager::new(None);
        let frame_id = FrameId(1);
        let win_id = WindowId(7);
        let vp = TreeDemand::Full;
        let input = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_id).unwrap(),
            Lsn::default(),
            BodyLayoutContext::default(),
            vp,
        );
        let dag = wm.explain_window_static(win_id, &FrameSharedInput::default(), &input);
        let rendered = format!("{dag:?}");
        assert!(
            rendered.contains("Join")
                && rendered.contains("Memo")
                && rendered.contains("Ifte")
                && rendered.contains("Reify")
                && rendered.contains("Reflect"),
            "StaticExplain 应精确导出 window_pipeline 的 Join/Memo/Ifte/Reify/Reflect 静态结构，实际: {rendered}"
        );
    }

    /// 回归测试：同一帧（共享同一 `RevLease`）内两个窗口指向同一 Buffer，
    /// 且第二个窗口快照在帧内钩子/fontify 修改缓冲后采集（`snap.lsn` 递增）时，
    /// `BufferIncState::eval_shared` 不得因 `try_green(rev)` 返回失效依赖而触发 `Abort(Preempted(Cancelled))` panic。
    #[test]
    fn eval_frame_same_buffer_two_windows_with_advancing_lsn_does_not_panic() {
        let (mut ctx, buf_id, _) = make_context_with_two_buffers("line 1\nline 2\n", "other\n");
        let mut wm = WindowManager::new(None);
        let frame_id = FrameId(1);
        let win1 = WindowId(101);
        let win2 = WindowId(102);

        let in1 = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_id).unwrap(),
            Lsn::default(),
            BodyLayoutContext {
                window_id: win1.0,
                ..BodyLayoutContext::default()
            },
            TreeDemand::Full,
        );

        // 模拟帧内采集 win2 前 fontify/钩子修改了同一缓冲，推进其 LSN
        ctx.edit.buffers.get_mut(buf_id).unwrap().insert("edited ");
        let in2 = WindowEvalInput::capture_from_buffer(
            frame_id,
            ctx.edit.buffers.get(buf_id).unwrap(),
            Lsn::default(),
            BodyLayoutContext {
                window_id: win2.0,
                ..BodyLayoutContext::default()
            },
            TreeDemand::Full,
        );
        assert_ne!(in1.snap.lsn, in2.snap.lsn, "两窗快照应处于不同 LSN");

        let results = wm.eval_frame(
            &FrameSharedInput::default(),
            &[(win1, in1), (win2, in2)],
            Instant::now(),
            Duration::from_millis(50),
        );
        assert_eq!(results.len(), 2);
        assert!(
            matches!(results[0].1, IncSignal::Ready(_)),
            "win1 应正常 Ready，实际: {:?}",
            results[0].1
        );
        assert!(
            matches!(results[1].1, IncSignal::Ready(_)),
            "win2 在同 rev LSN 推进后应正常 Ready 而非 panic，实际: {:?}",
            results[1].1
        );
        // WriteCap 预归并同一 Buffer 的两窗 LSN：BufferIncState 整帧仅重算 1 次而非 2 次！
        assert_eq!(
            wm.buffer(buf_id).unwrap().recomputes,
            1,
            "WriteCap 预归并应使同帧双窗共享 BufferIncState 仅重算 1 次"
        );

        // 验证 WriteCap <-> ReadCap<'wm, 'id> 线性推进与 unlock_write 自动失效旧 RevLease
        let snap_latest = ctx.edit.buffers.get(buf_id).unwrap().capture_snapshot();
        let (lease1_alive_before, lease1_alive_after, lease2_alive, shared2_face, shared2_vars) =
            wm.with_write(FrameSharedInput::default(), |mut w1| {
                w1.ingest_window(win1, WindowEvalInput::capture_from_buffer(
                    frame_id,
                    ctx.edit.buffers.get(buf_id).unwrap(),
                    Lsn::default(),
                    BodyLayoutContext {
                        window_id: win1.0,
                        ..BodyLayoutContext::default()
                    },
                    TreeDemand::Full,
                ));
                w1.advance_with(|r1| {
                    let l1 = r1.lease();
                    let alive_before = l1.is_live();
                    // 按值消费 r1 -> 回到 WriteCap，旧 RevLease 立即自动失效！
                    let mut w2 = r1.unlock_write();
                    let alive_after = l1.is_live();
                    w2.notify_frame_face_changed(frame_id);
                    w2.notify_frame_display_vars_changed(frame_id);
                    w2.advance_with(|mut r2| {
                        let l2 = r2.lease();
                        r2.wm
                            .ensure_frame(frame_id)
                            .eval_shared(&FrameSharedInput {
                                active_faces_hash: 0xBEEF,
                                active_face_count: 2,
                                total_face_entries: 10,
                                display_vars_hash: 0xCAFE,
                            });
                        let s = r2.eval_shared(frame_id, buf_id, &snap_latest);
                        (
                            alive_before,
                            alive_after,
                            l2.is_live(),
                            s.deps().face_summary.value.active_faces_hash,
                            s.deps().display_vars.value.display_vars_hash,
                        )
                    })
                })
            });
        assert!(lease1_alive_before, "推进前 r1 租约应处于活体");
        assert!(!lease1_alive_after, "unlock_write 后旧 r1 租约必须自动失效");
        assert!(lease2_alive, "新 r2 租约应处于活体");
        assert_eq!(shared2_face, 0xBEEF);
        assert_eq!(shared2_vars, 0xCAFE);
    }
}
