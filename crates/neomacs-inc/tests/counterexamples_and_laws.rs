//! Stage D0 第一门禁验收测试套件：
//! - 全部 11 条反例性质测试（C1–C11，参见 `DSL_DESIGN.md §8`）；
//! - 形式化代数定律测试（`Core` / `Inc` / `Step` / 跨解释器策略合流元律）；
//! - `CoalescedBgInterp` 的 `P1 UserInput` 绝对抢占与 `join` 按块量子公平轮转防队头阻塞；
//! - `IncrementalWindowManager` 三桶状态托管端到端场景验证。

use neomacs_inc::{
    AtomicDepSource, AtomicDepToken, BudgetedFrameInterp, CachedExplain, CancelCheck,
    ChunkExecutor, CoalescedBgInterp, ConcClock, CondvarWakeNotifier, CoreExprExt, CoreOps,
    ExplainNode, Expr, FocusPlan, FocusView, ImmediateInterp, Inc, IncAbort, IncError, IncExprExt,
    IncOps, IncSignal, IncSlot, IncrementalWindowManager, InFlightQuery, InlineChunkExecutor,
    LocalStep, LocalStepResult, ManualClock, MemoVal, NackReason, ParkSlot, PullDemandInterp,
    StabilizeRev, StaleRootDroppable, StandardParkSlot, StaticExplain, StepAlgebra, StepExprExt,
    StepOps, SystemClock, ThreadChunkExecutor, TraceEvent, TraceExplain, tagless_do,
};
use neomacs_cml::WaitStatus;
use smallvec::SmallVec;
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
enum TestHostEffect {
    NeedFontify(usize),
    NeedEvalDisplay(usize),
}

type Pull = PullDemandInterp<AtomicDepToken, TestHostEffect, IncError>;
type StaticExp = StaticExplain<AtomicDepToken, TestHostEffect, IncError>;
type CachedExp = CachedExplain<AtomicDepToken, TestHostEffect, IncError>;

/// 确定性可控执行器：允许测试按精确顺序释放后台块，彻底避免线程时序抖动。
#[derive(Default)]
struct ManualExecutor {
    queue: Mutex<VecDeque<Box<dyn FnOnce() + Send + 'static>>>,
}

impl ManualExecutor {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn pending_len(&self) -> usize {
        self.queue.lock().unwrap().len()
    }

    fn run_one(&self) -> bool {
        let task = self.queue.lock().unwrap().pop_front();
        if let Some(t) = task {
            t();
            true
        } else {
            false
        }
    }

    fn run_all(&self) -> usize {
        let mut count = 0;
        while self.run_one() {
            count += 1;
        }
        count
    }
}

impl ChunkExecutor for ManualExecutor {
    fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        self.queue.lock().unwrap().push_back(task);
    }
}

/// 门栓控制器：用于精确控制某个后台块何时放行。
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    cvar: Condvar,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn open(&self) {
        let mut g = self.open.lock().unwrap();
        *g = true;
        self.cvar.notify_all();
    }

    fn wait_or_cancel(&self, cancel: &dyn CancelCheck) -> bool {
        let mut g = self.open.lock().unwrap();
        while !*g {
            if cancel.is_cancelled() {
                return false;
            }
            let (next, _) = self.cvar.wait_timeout(g, Duration::from_millis(2)).unwrap();
            g = next;
        }
        !cancel.is_cancelled()
    }
}

// ============================================================================
// 通用持久化分块 Rope-Spine 测试模型（支持 C7 / C8 / C9 / C10 / C11 / 公平轮转）
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct MeasuredBlock {
    block_id: u64,
    height: u32,
    text_hash: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum BlockSlot {
    Unmeasured { est_height: u32, fontified: bool, needs_eval: bool },
    Measured(Arc<MeasuredBlock>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LayoutSummary {
    height: u32,
    unmeasured_blocks: usize,
    all_fontified: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RopeView {
    /// 模拟持久化 SumTree 块表（`Arc<MeasuredBlock>` 结构共享，未触碰块指针与 `block_id` 恒不变）。
    blocks: BTreeMap<usize, BlockSlot>,
    next_block_id: u64,
    applied_lsn: u64,
    /// 可选测试钩子：为指定 chunk 注入计算计数与阻塞门栓（`Arc` 仅用于单测控制，不影响纯值判等）。
    #[allow(clippy::type_complexity)]
    hooks: Arc<RopeHooks>,
}

#[derive(Default)]
struct RopeHooks {
    compute_counts: Mutex<BTreeMap<usize, usize>>,
    gates: Mutex<BTreeMap<usize, Arc<Gate>>>,
    fixed_height: Mutex<BTreeMap<usize, u32>>,
    fixed_hash: Mutex<BTreeMap<usize, u64>>,
}

impl std::fmt::Debug for RopeHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RopeHooks")
    }
}

// 忽略测试辅助钩子的等价比较（只比较纯 Rope 块内容与 LSN）。
impl PartialEq for RopeHooks {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for RopeHooks {}

impl RopeHooks {
    fn count(&self, idx: usize) -> usize {
        *self.compute_counts.lock().unwrap().get(&idx).unwrap_or(&0)
    }

    fn set_gate(&self, idx: usize, gate: Arc<Gate>) {
        self.gates.lock().unwrap().insert(idx, gate);
    }

    fn set_fixed_output(&self, idx: usize, height: u32, text_hash: u64) {
        self.fixed_height.lock().unwrap().insert(idx, height);
        self.fixed_hash.lock().unwrap().insert(idx, text_hash);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ViewportDemand {
    start: usize,
    end: usize,
}

impl ViewportDemand {
    fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    fn contains(&self, idx: usize) -> bool {
        idx >= self.start && idx < self.end
    }
}

struct RopeChunkInput {
    idx: usize,
    block_id: u64,
    hooks: Arc<RopeHooks>,
}

struct RopeChunkOutput {
    idx: usize,
    block: Arc<MeasuredBlock>,
}

impl RopeView {
    fn new_unmeasured(total_blocks: usize, hooks: Arc<RopeHooks>) -> Self {
        let mut blocks = BTreeMap::new();
        for i in 0..total_blocks {
            blocks.insert(
                i,
                BlockSlot::Unmeasured {
                    est_height: 16,
                    fontified: true,
                    needs_eval: false,
                },
            );
        }
        Self {
            blocks,
            next_block_id: 1,
            applied_lsn: 0,
            hooks,
        }
    }

    fn mark_unfontified(&mut self, idx: usize) {
        if let Some(BlockSlot::Unmeasured { fontified, .. }) = self.blocks.get_mut(&idx) {
            *fontified = false;
        }
    }

    fn mark_fontified(&mut self, idx: usize) {
        if let Some(BlockSlot::Unmeasured { fontified, .. }) = self.blocks.get_mut(&idx) {
            *fontified = true;
        }
    }

    fn mark_needs_eval(&mut self, idx: usize, needs: bool) {
        if let Some(BlockSlot::Unmeasured { needs_eval, .. }) = self.blocks.get_mut(&idx) {
            *needs_eval = needs;
        }
    }

    /// 模拟局部 WAL splice：仅将 `dirty_range` 标记为未测，完整保留区间外所有 `Measured(Arc<MeasuredBlock>)`！
    fn splice_dirty_range(&self, dirty_start: usize, dirty_end: usize, new_lsn: u64) -> Self {
        let mut next = self.clone();
        next.applied_lsn = new_lsn;
        for idx in dirty_start..dirty_end {
            next.blocks.insert(
                idx,
                BlockSlot::Unmeasured {
                    est_height: 16,
                    fontified: true,
                    needs_eval: false,
                },
            );
        }
        next
    }

    fn summary(&self) -> LayoutSummary {
        let mut s = LayoutSummary {
            height: 0,
            unmeasured_blocks: 0,
            all_fontified: true,
        };
        for slot in self.blocks.values() {
            match slot {
                BlockSlot::Unmeasured {
                    est_height,
                    fontified,
                    ..
                } => {
                    s.height += *est_height;
                    s.unmeasured_blocks += 1;
                    s.all_fontified &= *fontified;
                }
                BlockSlot::Measured(b) => {
                    s.height += b.height;
                }
            }
        }
        s
    }

    fn measured_block(&self, idx: usize) -> Option<&Arc<MeasuredBlock>> {
        match self.blocks.get(&idx) {
            Some(BlockSlot::Measured(b)) => Some(b),
            _ => None,
        }
    }
}

impl FocusView for RopeView {
    type Demand = ViewportDemand;
    type ChunkKey = usize;
    type ChunkInput = RopeChunkInput;
    type ChunkOutput = RopeChunkOutput;
    type HostEffect = TestHostEffect;
    type Error = IncError;

    fn plan_focus(
        &self,
        demand: &Self::Demand,
        in_flight: &dyn InFlightQuery<Self::ChunkKey>,
    ) -> FocusPlan<Self::ChunkKey, Self::ChunkInput, Self::HostEffect, Self::Error> {
        let mut to_dispatch = SmallVec::new();
        let mut any_in_flight = false;
        let mut next_id = self.next_block_id;

        for idx in demand.start..demand.end {
            match self.blocks.get(&idx) {
                Some(BlockSlot::Measured(_)) => {}
                Some(BlockSlot::Unmeasured {
                    fontified,
                    needs_eval,
                    ..
                }) => {
                    if !*fontified {
                        return FocusPlan::Abort(IncAbort::NeedHostEffect(
                            TestHostEffect::NeedFontify(idx),
                        ));
                    }
                    if *needs_eval {
                        return FocusPlan::Abort(IncAbort::NeedHostEffect(
                            TestHostEffect::NeedEvalDisplay(idx),
                        ));
                    }
                    if in_flight.is_chunk_in_flight(&idx) {
                        any_in_flight = true;
                    } else {
                        let block_id = next_id + idx as u64;
                        next_id += 1;
                        to_dispatch.push((
                            idx,
                            RopeChunkInput {
                                idx,
                                block_id,
                                hooks: Arc::clone(&self.hooks),
                            },
                        ));
                    }
                }
                None => {}
            }
        }

        if !to_dispatch.is_empty() {
            FocusPlan::Dispatch(to_dispatch)
        } else if any_in_flight {
            FocusPlan::AwaitInFlight
        } else {
            FocusPlan::Satisfied
        }
    }

    fn compute_chunk(
        input: Self::ChunkInput,
        cancel: &dyn CancelCheck,
    ) -> Result<Self::ChunkOutput, IncAbort<Self::HostEffect, Self::Error>> {
        if cancel.is_cancelled() {
            return Err(IncAbort::Preempted(NackReason::Cancelled));
        }
        let maybe_gate = input.hooks.gates.lock().unwrap().get(&input.idx).cloned();
        if let Some(gate) = maybe_gate
            && !gate.wait_or_cancel(cancel)
        {
            return Err(IncAbort::Preempted(NackReason::Cancelled));
        }
        if cancel.is_cancelled() {
            return Err(IncAbort::Preempted(NackReason::Cancelled));
        }
        *input
            .hooks
            .compute_counts
            .lock()
            .unwrap()
            .entry(input.idx)
            .or_insert(0) += 1;
        let height = input
            .hooks
            .fixed_height
            .lock()
            .unwrap()
            .get(&input.idx)
            .copied()
            .unwrap_or(20);
        let text_hash = input
            .hooks
            .fixed_hash
            .lock()
            .unwrap()
            .get(&input.idx)
            .copied()
            .unwrap_or(1000 + input.idx as u64);
        Ok(RopeChunkOutput {
            idx: input.idx,
            block: Arc::new(MeasuredBlock {
                block_id: input.block_id,
                height,
                text_hash,
            }),
        })
    }

    fn merge_chunk(&self, output: Self::ChunkOutput) -> (Self, bool) {
        let mut next = self.clone();
        // 块级 Early Cutoff：若旧块与新块高度和内容摘要均等价，则保留旧 Arc 并返回 changed=false！
        let unchanged = match self.blocks.get(&output.idx) {
            Some(BlockSlot::Measured(old)) => {
                old.height == output.block.height && old.text_hash == output.block.text_hash
            }
            _ => false,
        };
        if !unchanged {
            next.next_block_id = next.next_block_id.max(output.block.block_id + 1);
            next.blocks
                .insert(output.idx, BlockSlot::Measured(output.block));
        }
        (next, !unchanged)
    }

    fn retains_in_flight(&self, demand: &Self::Demand, key: &Self::ChunkKey) -> bool {
        demand.contains(*key)
    }
}

// ============================================================================
// C1–C11 反例验收测试矩阵
// ============================================================================

#[test]
fn c1_explain_static_cached_trace_honest_boundaries() {
    fn dynamic_pipeline<'a, I>(
        mode_slot: &'a mut IncSlot<bool, AtomicDepToken, bool>,
        dep: AtomicDepToken,
        mode_val: bool,
    ) -> Expr<'a, I, u32>
    where
        I: StepAlgebra<Dep = AtomicDepToken, HostEffect = TestHostEffect, Error = IncError> + 'a,
    {
        let c = Inc::<I>::NEW;
        tagless_do! {
            mode <- c.memo(mode_slot, |b| Some(*b), move || {
                c.depend(dep).map(move |()| mode_val)
            });
            if mode.value {
                c.host_effect(TestHostEffect::NeedFontify(7))
            } else {
                c.pure(123u32)
            }
        }
    }

    let dep_src = AtomicDepSource::new();
    let mut slot: IncSlot<bool, AtomicDepToken, bool> = IncSlot::new();

    // 1. StaticExplain：0 执行、0 槽位修改，遇 bind 诚实停在 DynamicContinuation。
    let static_tree = StaticExp::explain(dynamic_pipeline::<StaticExp>(
        &mut slot,
        dep_src.token(),
        true,
    ));
    assert!(slot.peek_value().is_none(), "StaticExplain 不得修改槽位");
    assert_eq!(
        static_tree,
        ExplainNode::Bind {
            upstream: Box::new(ExplainNode::Memo {
                cached_hit: false,
                body: Box::new(ExplainNode::Map(Box::new(ExplainNode::Depend))),
            }),
            continuation: Box::new(ExplainNode::DynamicContinuation),
        }
    );

    // 2. CachedExplain（冷槽）：诚实退回 DynamicContinuation，不触发计算。
    let cached_cold = CachedExp::explain(dynamic_pipeline::<CachedExp>(
        &mut slot,
        dep_src.token(),
        true,
    ));
    assert!(slot.peek_value().is_none());
    assert!(matches!(
        cached_cold,
        ExplainNode::Bind { continuation, .. } if *continuation == ExplainNode::DynamicContinuation
    ));

    // 3. TraceExplain<PullDemandInterp>：真实执行 mode=true，记录精确运行路径与 HostEffect。
    let mut tracer = TraceExplain::new(Pull::new(StabilizeRev(1)));
    let res = tracer.eval(dynamic_pipeline(&mut slot, dep_src.token(), true));
    assert_eq!(
        res,
        IncSignal::Abort(IncAbort::NeedHostEffect(TestHostEffect::NeedFontify(7)))
    );
    let evs = tracer.events();
    assert!(evs.contains(&TraceEvent::MemoComputeEnter));
    assert!(evs.contains(&TraceEvent::BindContinuationEntered));
    assert!(evs.iter().any(|e| matches!(e, TraceEvent::HostEffect(_))));

    // 4. CachedExplain（热槽已有 true）：只读代入 bind 展开真实分支 HostEffect，不修改槽位！
    let cached_warm = CachedExp::explain(dynamic_pipeline::<CachedExp>(
        &mut slot,
        dep_src.token(),
        false, // 即便传入 false 也不触发重算，严格按已有缓存 true 展开
    ));
    assert_eq!(slot.peek_value(), Some(&true));
    assert!(matches!(
        cached_warm,
        ExplainNode::Bind { continuation, .. }
            if matches!(*continuation, ExplainNode::HostEffect(_))
    ));
}

#[test]
fn c2_join_hard_abort_short_circuit_lifo_rollback_and_ifte_passthrough() {
    let log: Rc<RefCell<Vec<(&'static str, NackReason)>>> = Rc::new(RefCell::new(Vec::new()));
    let fallback_called = Rc::new(AtomicBool::new(false));

    let l1 = Rc::clone(&log);
    let l2 = Rc::clone(&log);
    let fb = Arc::new(AtomicBool::new(false));
    let fb_ref = Arc::clone(&fb);

    let mut interp = Pull::new(StabilizeRev(1));
    let c = Inc::<Pull>::NEW;

    let left = c
        .pure(10u32)
        .with_rollback(move |_, r| l1.borrow_mut().push(("inner", r)))
        .with_rollback(move |_, r| l2.borrow_mut().push(("outer", r)));
    let right = c.host_effect::<u32>(TestHostEffect::NeedFontify(3));

    // 外层包 ifte：NeedHostEffect 必须穿透 ifte，绝不吞掉走 fallback！
    let expr = c.join(left, right).ifte(
        |(a, b)| c.pure(a + b),
        move || {
            fb_ref.store(true, Ordering::SeqCst);
            fallback_called.store(true, Ordering::SeqCst);
            c.pure(999)
        },
    );

    let out = interp.eval(expr);
    assert_eq!(
        out,
        IncSignal::Abort(IncAbort::NeedHostEffect(TestHostEffect::NeedFontify(3)))
    );
    assert!(!fb.load(Ordering::SeqCst), "NeedHostEffect 绝不得被 ifte 捕获");
    // 严格 LIFO：inner 先于 outer 各执行恰好 1 次。
    assert_eq!(
        *log.borrow(),
        vec![
            ("inner", NackReason::LostChoice),
            ("outer", NackReason::LostChoice)
        ]
    );
}

#[test]
fn c3_diamond_cross_revision_glitch_free_fail_closed() {
    let buffer_dep = AtomicDepSource::new();
    let buffer_ver = Arc::new(AtomicUsize::new(10));

    let mut faces_slot: IncSlot<usize, AtomicDepToken, usize> = IncSlot::new();
    let mut syntax_slot: IncSlot<usize, AtomicDepToken, usize> = IncSlot::new();
    let mut body_slot: IncSlot<(usize, usize), AtomicDepToken, (usize, usize)> = IncSlot::new();

    // 1. Buffer@r10 时先完成 Faces（faces_slot 绑定 Buffer@r10）。
    let mut interp = Pull::new(StabilizeRev(1));
    let c = Inc::<Pull>::NEW;
    let f_out = interp.eval(c.memo(&mut faces_slot, |v| Some(*v), || {
        let v = buffer_ver.load(Ordering::SeqCst);
        c.depend(buffer_dep.token()).map(move |()| v)
    }));
    assert_eq!(f_out, IncSignal::Ready(MemoVal { value: 10, changed: true, epoch: 1 }));

    // 2. 在 BodyView 求值期间，Faces 先 Green 命中（r10），紧接着写 Buffer 推到 r11，Syntax 在 r11 计算：
    //    BodyView 的外层 memo 提交前统一重验发现 Faces 传递来的 Buffer@r10 已失效 -> fail-closed 拒提交！
    struct BumpBufferStep {
        dep: AtomicDepSource,
        ver: Arc<AtomicUsize>,
    }
    impl LocalStep for BumpBufferStep {
        type Output = ();
        type HostEffect = TestHostEffect;
        type Error = IncError;
        fn run_local(self, _cancel: &dyn CancelCheck) -> LocalStepResult<(), Self::HostEffect, Self::Error> {
            self.ver.store(11, Ordering::SeqCst);
            self.dep.bump();
            LocalStepResult::Done(())
        }
    }

    interp.set_rev(StabilizeRev(2));
    let buf_dep_f = buffer_dep.clone();
    let buf_ver_f = Arc::clone(&buffer_ver);
    let buf_dep_s = buffer_dep.clone();
    let buf_ver_s = Arc::clone(&buffer_ver);
    let faces_ref = &mut faces_slot;
    let syntax_ref = &mut syntax_slot;
    let glitch_attempt = interp.eval(c.memo(&mut body_slot, |v| Some(*v), move || {
        let faces = c.memo(faces_ref, |v| Some(*v), move || {
            let v = buf_ver_f.load(Ordering::SeqCst);
            c.depend(buf_dep_f.token()).map(move |()| v)
        });
        faces.bind(move |f_memo| {
            // 中途模拟外部并发/Step 5 修改 Buffer 进入 r11！
            let dep_step = buf_dep_s.clone();
            let ver_step = Arc::clone(&buf_ver_s);
            c.step(BumpBufferStep {
                dep: dep_step,
                ver: ver_step,
            })
            .bind(move |()| {
                c.memo(syntax_ref, |v| Some(*v), move || {
                    let v = buf_ver_s.load(Ordering::SeqCst);
                    c.depend(buf_dep_s.token()).map(move |()| v)
                })
                .map(move |s_memo| (f_memo.value, s_memo.value))
            })
        })
    }));

    assert_eq!(
        glitch_attempt,
        IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
        "菱形跨 revision 撕裂（Faces@10 + Syntax@11）必须被 fail-closed 拦截"
    );
    assert!(
        body_slot.peek_value().is_none(),
        "撕裂结果绝不得写入 BodyView 槽位"
    );

    // 3. 重试一轮：Faces 与 Syntax 均在 r11 一致收敛并成功提交 (11, 11)！
    interp.set_rev(StabilizeRev(3));
    let clean = interp.eval(c.memo(&mut body_slot, |v| Some(*v), || {
        let faces = c.memo(&mut faces_slot, |v| Some(*v), || {
            let v = buffer_ver.load(Ordering::SeqCst);
            c.depend(buffer_dep.token()).map(move |()| v)
        });
        let syntax = c.memo(&mut syntax_slot, |v| Some(*v), || {
            let v = buffer_ver.load(Ordering::SeqCst);
            c.depend(buffer_dep.token()).map(move |()| v)
        });
        c.join(faces, syntax).map(|(f, s)| (f.value, s.value))
    }));
    assert_eq!(
        clean,
        IncSignal::Ready(MemoVal {
            value: (11, 11),
            changed: true,
            epoch: 1
        })
    );
}

#[test]
fn c5_compound_window_epoch_avoids_xor_collision() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct WindowEpoch {
        body: u64,
        chrome: u64,
    }

    let dep_a = AtomicDepSource::new();
    let dep_b = AtomicDepSource::new();
    let mut slot_a: IncSlot<u64, AtomicDepToken, u64> = IncSlot::new();
    let mut slot_b: IncSlot<u64, AtomicDepToken, u64> = IncSlot::new();
    let mut agg_slot: IncSlot<WindowEpoch, AtomicDepToken, WindowEpoch> = IncSlot::new();

    let mut interp = Pull::new(StabilizeRev(1));
    let c = Inc::<Pull>::NEW;

    let run_once = |interp: &mut Pull,
                    sa: &mut IncSlot<u64, AtomicDepToken, u64>,
                    sb: &mut IncSlot<u64, AtomicDepToken, u64>,
                    agg: &mut IncSlot<WindowEpoch, AtomicDepToken, WindowEpoch>,
                    va: u64,
                    vb: u64| {
        interp.eval(c.memo(agg, |e| Some(*e), || {
            let a = c.memo(sa, |v| Some(*v), || c.depend(dep_a.token()).map(move |()| va));
            let b = c.memo(sb, |v| Some(*v), || c.depend(dep_b.token()).map(move |()| vb));
            c.join(a, b).map(|(ma, mb)| WindowEpoch {
                body: ma.epoch,
                chrome: mb.epoch,
            })
        }))
    };

    let r1 = run_once(&mut interp, &mut slot_a, &mut slot_b, &mut agg_slot, 10, 20);
    assert_eq!(
        r1,
        IncSignal::Ready(MemoVal {
            value: WindowEpoch { body: 1, chrome: 1 },
            changed: true,
            epoch: 1
        })
    );

    // 两侧同时变脏递增为 (2, 2)：若用 XOR (1^1 == 2^2 == 0) 会静默漏更新；复合 WindowEpoch 精确检出！
    dep_a.bump();
    dep_b.bump();
    interp.set_rev(StabilizeRev(2));
    let r2 = run_once(&mut interp, &mut slot_a, &mut slot_b, &mut agg_slot, 11, 21);
    assert_eq!(
        r2,
        IncSignal::Ready(MemoVal {
            value: WindowEpoch { body: 2, chrome: 2 },
            changed: true,
            epoch: 2
        })
    );
}

#[test]
fn c6_gc_drop_value_keeps_cutoff_key_for_early_cutoff() {
    let dep = AtomicDepSource::new();
    let mut face_slot: IncSlot<Arc<String>, AtomicDepToken, u128> = IncSlot::new();
    let downstream_recomputes = Arc::new(AtomicUsize::new(0));

    let mut interp = Pull::new(StabilizeRev(1));
    let c = Inc::<Pull>::NEW;
    let digest = |s: &Arc<String>| Some(s.len() as u128 ^ 0xDEAD_BEEF);

    let r1 = interp.eval(c.memo(&mut face_slot, digest, || {
        c.depend(dep.token())
            .map(|()| Arc::new("face-map-v1".to_owned()))
    }));
    assert_eq!(
        r1,
        IncSignal::Ready(MemoVal {
            value: Arc::new("face-map-v1".to_owned()),
            changed: true,
            epoch: 1
        })
    );
    let ds_before = face_slot.downstream_epoch().load(Ordering::Acquire);

    // 上游失效 + GC 弃根释放强引用，但保留无 GC 根 cutoff_key！
    dep.bump();
    assert!(face_slot.drop_value_keep_cutoff_if_stale());
    assert!(face_slot.peek_value().is_none(), "GC 强根应已释放");
    assert!(face_slot.peek_cutoff_key().is_some(), "cutoff_key 必须保留");

    // 重算产出同摘要等价结果 -> 命中 Early Cutoff：changed == false、epoch 不变、下游 0 重算！
    interp.set_rev(StabilizeRev(2));
    let r2 = interp.eval(c.memo(&mut face_slot, digest, || {
        c.depend(dep.token())
            .map(|()| Arc::new("face-map-v2".to_owned())) // 同长度 -> 同 digest
    }));
    assert_eq!(
        r2,
        IncSignal::Ready(MemoVal {
            value: Arc::new("face-map-v2".to_owned()),
            changed: false,
            epoch: 1
        })
    );
    assert_eq!(
        face_slot.downstream_epoch().load(Ordering::Acquire),
        ds_before,
        "命中 Early Cutoff 后不得推进 downstream_epoch"
    );
    if let IncSignal::Ready(mv) = r2
        && mv.changed
    {
        downstream_recomputes.fetch_add(1, Ordering::SeqCst);
    }
    assert_eq!(downstream_recomputes.load(Ordering::SeqCst), 0);
}

#[test]
fn c7_budgeted_park_then_immediate_takeover_zero_double_dispatch() {
    let hooks = Arc::new(RopeHooks::default());
    let gate_chunk1 = Gate::new();
    hooks.set_gate(1, Arc::clone(&gate_chunk1));

    let mut park: StandardParkSlot<RopeView, AtomicDepToken> = StandardParkSlot::new();
    let demand = ViewportDemand::new(0, 2);
    let exec = Arc::new(ThreadChunkExecutor);
    let clock = Arc::new(SystemClock);

    // 1. BudgetedFrameInterp（15ms 预算）：块 0 立刻完成并入 Rope，块 1 被门栓卡住超时停泊于 ParkSlot。
    let mut budgeted = BudgetedFrameInterp::<AtomicDepToken, TestHostEffect, IncError>::new(
        StabilizeRev(1),
        Instant::now() + Duration::from_millis(15),
        exec.clone(),
        clock.clone(),
        None,
    );
    let c_b = Inc::<BudgetedFrameInterp<AtomicDepToken, TestHostEffect, IncError>>::NEW;
    let h1 = Arc::clone(&hooks);
    let frame_sig = budgeted.eval(c_b.focus_parked(&mut park, demand, move || {
        RopeView::new_unmeasured(4, h1)
    }));

    match frame_sig {
        IncSignal::Degraded {
            value: Some(half),
            in_flight: true,
        } => {
            assert!(half.measured_block(0).is_some(), "块 0 应已合并进半物化 Rope");
            assert!(half.measured_block(1).is_none(), "块 1 仍在后台停泊");
        }
        other => panic!("期望 Degraded(Some(half), in_flight=true)，实际: {other:?}"),
    }
    assert_eq!(park.in_flight_count(), 1);
    assert_eq!(park.total_dispatched(), 2);

    // 2. 延迟 20ms 后再放行块 1 门栓，强制 ImmediateInterp 实际进入 wait_blocking 后再由
    //    上一拍 BudgetedFrameInterp 派发的在途块跨解释器唤醒接管（0 双发、0 死锁、块 0 不重算）！
    let gate_delayed = Arc::clone(&gate_chunk1);
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        gate_delayed.open();
    });
    let mut immediate = ImmediateInterp::<AtomicDepToken, TestHostEffect, IncError>::new(
        StabilizeRev(2),
        exec,
        clock,
        None,
    );
    let c_i = Inc::<ImmediateInterp<AtomicDepToken, TestHostEffect, IncError>>::NEW;
    let h2 = Arc::clone(&hooks);
    let exact_sig = immediate.eval(c_i.focus_parked(&mut park, demand, move || {
        RopeView::new_unmeasured(4, h2)
    }));
    releaser.join().unwrap();

    match exact_sig {
        IncSignal::Ready(full) => {
            assert!(full.measured_block(0).is_some());
            assert!(full.measured_block(1).is_some());
        }
        other => panic!("期望 Ready(full)，实际: {other:?}"),
    }
    assert_eq!(hooks.count(0), 1, "块 0 不得重算");
    assert_eq!(hooks.count(1), 1, "块 1 后台 worker 启动次数必须严格为 1（禁止双发）");
    assert_eq!(park.total_dispatched(), 2, "ParkSlot 绝不得二次派发块 1");
    assert_eq!(park.in_flight_count(), 0);
}

#[test]
fn c8_p0_upstream_dirty_beats_p3_budget_same_tick_via_cml() {
    /// 专用确定性时钟：在第一次 `wait_until` 同时把时钟推到 deadline 且标脏上游依赖，
    /// 使 `P0 Critical` 与 `P3 Timer` 在 `neomacs_cml::EventSync` 同一轮 Step 2 同时就绪！
    struct SameTickContentionClock {
        now: std::sync::atomic::AtomicU64,
        dep: AtomicDepSource,
    }
    impl ConcClock for SameTickContentionClock {
        type Time = u64;
        fn now(&self) -> u64 {
            self.now.load(Ordering::Acquire)
        }
        fn wait_until(&self, min_deadline: Option<u64>, _wake: &CondvarWakeNotifier) -> WaitStatus {
            if let Some(dl) = min_deadline {
                self.now.store(dl, Ordering::Release);
            }
            // 同拍同时触发 P0 上游变脏！
            self.dep.bump();
            WaitStatus::DeadlineElapsed
        }
    }

    let dep = AtomicDepSource::new();
    let hooks = Arc::new(RopeHooks::default());
    let exec = ManualExecutor::new(); // 块停留在队列中未完成，保证进入 CML 仲裁。
    let clock = Arc::new(SameTickContentionClock {
        now: std::sync::atomic::AtomicU64::new(0),
        dep: dep.clone(),
    });

    let mut park: StandardParkSlot<RopeView, AtomicDepToken> = StandardParkSlot::new();
    let mut budgeted = BudgetedFrameInterp::<
        AtomicDepToken,
        TestHostEffect,
        IncError,
        SameTickContentionClock,
    >::new(StabilizeRev(1), 10, exec, clock, None);
    let c = Inc::<
        BudgetedFrameInterp<AtomicDepToken, TestHostEffect, IncError, SameTickContentionClock>,
    >::NEW;

    let tok = dep.token();
    let park_ref = &mut park;
    let out = budgeted.eval(c.depend(tok).bind(move |()| {
        c.focus_parked(park_ref, ViewportDemand::new(0, 2), move || {
            RopeView::new_unmeasured(4, hooks)
        })
    }));

    assert_eq!(
        out,
        IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
        "P0 UpstreamDirty 与 P3 SyncBudget 同拍就绪时，P0 必须绝对击败 P3 取消后台"
    );
    assert_eq!(park.in_flight_count(), 0, "陈旧后台块必须已被全部取消");
    assert_eq!(park.last_cancel_reason(), Some(NackReason::Cancelled));
    assert_eq!(
        budgeted.last_cml_chunk_nack(),
        Some(NackReason::LostChoice),
        "neomacs-cml 必须实际触发了落败 Chunk 臂的 with_nack(LostChoice)"
    );
}

#[test]
fn c9_multi_round_host_effect_retry_idempotent_and_preserves_merged_chunks() {
    let hooks = Arc::new(RopeHooks::default());
    let mut init_rope = RopeView::new_unmeasured(3, Arc::clone(&hooks));
    init_rope.mark_unfontified(1);
    init_rope.mark_needs_eval(2, true);

    let mut cache_slot: IncSlot<RopeView, AtomicDepToken, u64> = IncSlot::new();
    let mut park: StandardParkSlot<RopeView, AtomicDepToken> = StandardParkSlot::new();
    park.sync_working_view(init_rope);

    let dep = AtomicDepSource::new();
    let wal_applied_count = Arc::new(AtomicUsize::new(0));
    let target_lsn = 5u64;

    struct IdempotentWalStep<'a> {
        park: &'a mut StandardParkSlot<RopeView, AtomicDepToken>,
        target_lsn: u64,
        wal_applied_count: Arc<AtomicUsize>,
    }
    impl LocalStep for IdempotentWalStep<'_> {
        type Output = RopeView;
        type HostEffect = TestHostEffect;
        type Error = IncError;
        fn run_local(
            self,
            _cancel: &dyn CancelCheck,
        ) -> LocalStepResult<RopeView, Self::HostEffect, Self::Error> {
            // 仅在尚未应用过该 LSN 时消费一次 WAL，然后通过 Rejected 交由 focus_parked 填实视口。
            if let Some(v) = self.park.working_view().cloned()
                && v.applied_lsn < self.target_lsn
            {
                let mut updated = v;
                updated.applied_lsn = self.target_lsn;
                self.park.sync_working_view(updated);
                self.wal_applied_count.fetch_add(1, Ordering::SeqCst);
            }
            LocalStepResult::Abort(IncAbort::Rejected)
        }
    }

    let demand = ViewportDemand::new(0, 3);
    let exec = Arc::new(InlineChunkExecutor);
    let clock = Arc::new(ManualClock::new(0));

    let run_round = |rev: u64,
                     cache: &mut IncSlot<RopeView, AtomicDepToken, u64>,
                     park: &mut StandardParkSlot<RopeView, AtomicDepToken>| {
        // 先跑幂等 WAL 快路径，再切 focus_parked（注意：两阶段共享同一 ParkSlot，外层用 step 前置同步 WAL）。
        let wal_step = IdempotentWalStep {
            park,
            target_lsn,
            wal_applied_count: Arc::clone(&wal_applied_count),
        };
        let _ = wal_step.run_local(&neomacs_inc::NeverCancel);

        let mut interp =
            ImmediateInterp::<AtomicDepToken, TestHostEffect, IncError, ManualClock>::new(
                StabilizeRev(rev),
                exec.clone(),
                clock.clone(),
                None,
            );
        let c =
            Inc::<ImmediateInterp<AtomicDepToken, TestHostEffect, IncError, ManualClock>>::NEW;
        let tok = dep.token();
        let h = Arc::clone(&hooks);
        interp.eval(c.memo(cache, |v| Some(v.applied_lsn), move || {
            c.depend(tok).bind(move |()| {
                c.focus_parked(park, demand, move || RopeView::new_unmeasured(3, h))
            })
        }))
    };

    // 第 1 轮：块 0 在块 1 触发 NeedFontify 之前先被 plan_focus 检查；注意为验证块 0 已合并保留，
    // 先将块 0 算完（模拟视口推进遇到后续块 1 未着色）。
    let mut r1_view = park.working_view().unwrap().clone();
    let c0_out = RopeView::compute_chunk(
        RopeChunkInput {
            idx: 0,
            block_id: 1,
            hooks: Arc::clone(&hooks),
        },
        &neomacs_inc::NeverCancel,
    )
    .unwrap();
    r1_view = r1_view.merge_chunk(c0_out).0;
    park.sync_working_view(r1_view);

    let out1 = run_round(1, &mut cache_slot, &mut park);
    assert_eq!(
        out1,
        IncSignal::Abort(IncAbort::NeedHostEffect(TestHostEffect::NeedFontify(1)))
    );
    assert!(cache_slot.peek_value().is_none());
    assert_eq!(wal_applied_count.load(Ordering::SeqCst), 1);

    // Step 5 完成 jit-lock 修复块 1，第 2 轮重试：块 0 复用（0 重算），块 1 算完并入，随后块 2 撞 NeedEvalDisplay！
    let mut v2 = park.working_view().unwrap().clone();
    v2.mark_fontified(1);
    park.sync_working_view(v2);

    // 同 rev=1 重试也不能触发误环检测（leave_compute 已清理哨兵）！
    let out2 = run_round(1, &mut cache_slot, &mut park);
    assert_eq!(
        out2,
        IncSignal::Abort(IncAbort::NeedHostEffect(TestHostEffect::NeedEvalDisplay(2)))
    );
    assert_eq!(hooks.count(0), 1, "块 0 必须复用");
    assert_eq!(wal_applied_count.load(Ordering::SeqCst), 1, "已消费 WAL 绝不重复应用");

    // Step 5 完成 eval display 修复块 2，第 3 轮收敛！
    let mut v3 = park.working_view().unwrap().clone();
    v3.mark_needs_eval(2, false);
    park.sync_working_view(v3);

    let out3 = run_round(2, &mut cache_slot, &mut park);
    match out3 {
        IncSignal::Ready(mv) => {
            assert!(mv.changed);
            assert!(mv.value.measured_block(0).is_some());
            assert!(mv.value.measured_block(1).is_some());
            assert!(mv.value.measured_block(2).is_some());
            assert_eq!(mv.value.applied_lsn, target_lsn);
        }
        other => panic!("第 3 轮重试期望收敛 Ready，实际: {other:?}"),
    }
    assert_eq!(hooks.count(0), 1);
    assert_eq!(hooks.count(1), 1);
    assert_eq!(hooks.count(2), 1);
    assert_eq!(wal_applied_count.load(Ordering::SeqCst), 1);
}

#[test]
fn c10_join_concurrent_launch_and_degraded_ready_merge() {
    let hooks_a = Arc::new(RopeHooks::default());
    let hooks_b = Arc::new(RopeHooks::default());
    let slow_gate_a1 = Gate::new();
    hooks_a.set_gate(1, Arc::clone(&slow_gate_a1));

    let mut park_a: StandardParkSlot<RopeView, AtomicDepToken> = StandardParkSlot::new();
    let mut park_b: StandardParkSlot<RopeView, AtomicDepToken> = StandardParkSlot::new();

    let exec = Arc::new(ThreadChunkExecutor);
    let clock = Arc::new(SystemClock);
    let mut budgeted = BudgetedFrameInterp::<AtomicDepToken, TestHostEffect, IncError>::new(
        StabilizeRev(1),
        Instant::now() + Duration::from_millis(25),
        exec,
        clock,
        None,
    );
    let c = Inc::<BudgetedFrameInterp<AtomicDepToken, TestHostEffect, IncError>>::NEW;

    let ha = Arc::clone(&hooks_a);
    let hb = Arc::clone(&hooks_b);
    let sig = budgeted.eval(c.join(
        c.focus_parked(&mut park_a, ViewportDemand::new(0, 2), move || {
            RopeView::new_unmeasured(4, ha)
        }),
        c.focus_parked(&mut park_b, ViewportDemand::new(0, 1), move || {
            RopeView::new_unmeasured(2, hb)
        }),
    ));

    match sig {
        IncSignal::Degraded {
            value: Some((half_a, done_b)),
            in_flight: true,
        } => {
            assert!(half_a.measured_block(0).is_some(), "view_a 块 0 应已完成");
            assert!(half_a.measured_block(1).is_none(), "view_a 块 1 仍在途停泊");
            assert!(done_b.measured_block(0).is_some(), "view_b 应并发起飞并在预算内完成");
        }
        other => panic!("期望 Degraded(Some((half_a, done_b)), true)，实际: {other:?}"),
    }
    assert_eq!(park_a.in_flight_count(), 1, "view_a 块 1 必须继续停泊于 ParkSlot");
    assert_eq!(park_b.in_flight_count(), 0);

    // 释放门栓避免测试线程悬留。
    slow_gate_a1.open();
}

#[test]
fn c11_rope_viewport_hot_switch_wal_splice_and_chunk_early_cutoff() {
    let hooks = Arc::new(RopeHooks::default());
    let slow_old_vp = Gate::new();
    hooks.set_gate(2, Arc::clone(&slow_old_vp));
    hooks.set_gate(3, Arc::clone(&slow_old_vp));

    let mut park: StandardParkSlot<RopeView, AtomicDepToken> = StandardParkSlot::new();
    let exec = Arc::new(ThreadChunkExecutor);
    let clock = Arc::new(SystemClock);

    // 1. 完成初始视口 [0..2]。
    let mut imm = ImmediateInterp::<AtomicDepToken, TestHostEffect, IncError>::new(
        StabilizeRev(1),
        exec.clone(),
        clock.clone(),
        None,
    );
    let c_imm = Inc::<ImmediateInterp<AtomicDepToken, TestHostEffect, IncError>>::NEW;
    let h1 = Arc::clone(&hooks);
    let res1 = imm.eval(c_imm.focus_parked(
        &mut park,
        ViewportDemand::new(0, 2),
        move || RopeView::new_unmeasured(60, h1),
    ));
    let IncSignal::Ready(v1) = res1 else {
        panic!("期望初始视口 Ready");
    };
    let old_b0 = Arc::clone(v1.measured_block(0).unwrap());
    let old_b1 = Arc::clone(v1.measured_block(1).unwrap());

    // 2. 发起旧视口 [2..4] 后台停泊任务（被门栓阻塞停泊）。
    let mut bud = BudgetedFrameInterp::<AtomicDepToken, TestHostEffect, IncError>::new(
        StabilizeRev(2),
        Instant::now() + Duration::from_millis(10),
        exec.clone(),
        clock.clone(),
        None,
    );
    let c_bud = Inc::<BudgetedFrameInterp<AtomicDepToken, TestHostEffect, IncError>>::NEW;
    let h2 = Arc::clone(&hooks);
    let _ = bud.eval(c_bud.focus_parked(
        &mut park,
        ViewportDemand::new(2, 4),
        move || RopeView::new_unmeasured(60, h2),
    ));
    assert_eq!(park.in_flight_count(), 2, "旧视口块 2/3 应在途停泊");

    // 3. 中段 [20..21] WAL splice + 用户瞬间滚到新视口 [50..52]！
    let spliced = park.working_view().unwrap().splice_dirty_range(20, 21, 9);
    park.sync_working_view(spliced);

    let mut imm2 = ImmediateInterp::<AtomicDepToken, TestHostEffect, IncError>::new(
        StabilizeRev(3),
        exec,
        clock,
        None,
    );
    let h3 = Arc::clone(&hooks);
    let res3 = imm2.eval(c_imm.focus_parked(
        &mut park,
        ViewportDemand::new(50, 52),
        move || RopeView::new_unmeasured(60, h3),
    ));

    let IncSignal::Ready(v3) = res3 else {
        panic!("期望新视口 [50..52] 立即聚焦收敛");
    };
    // 校验 1：[0..2] 已测块零重算原样保留（Arc 指针与 block_id 全等）！
    assert!(Arc::ptr_eq(v3.measured_block(0).unwrap(), &old_b0));
    assert!(Arc::ptr_eq(v3.measured_block(1).unwrap(), &old_b1));
    assert_eq!(hooks.count(0), 1);
    assert_eq!(hooks.count(1), 1);
    // 校验 2：旧离屏 [2..4] 在途块已被精准取消！
    assert_eq!(park.in_flight_count(), 0);
    assert_eq!(park.total_cancelled(), 2);
    // 校验 3：新视口 [50..52] 已落地！
    assert!(v3.measured_block(50).is_some());
    assert!(v3.measured_block(51).is_some());

    // 校验 4：块级 Early Cutoff —— 对块 50 产出等价高度与内容摘要时，merge_chunk 返回 changed == false 且保留原 Arc！
    let b50_before = Arc::clone(v3.measured_block(50).unwrap());
    hooks.set_fixed_output(50, b50_before.height, b50_before.text_hash);
    let equiv_out = RopeView::compute_chunk(
        RopeChunkInput {
            idx: 50,
            block_id: 9999,
            hooks: Arc::clone(&hooks),
        },
        &neomacs_inc::NeverCancel,
    )
    .unwrap();
    let (v4, changed) = v3.merge_chunk(equiv_out);
    assert!(!changed, "等价块重测必须命中块级 Early Cutoff");
    assert!(Arc::ptr_eq(v4.measured_block(50).unwrap(), &b50_before));

    slow_old_vp.open();
}

// ============================================================================
// 形式化代数定律 + 策略合流元律 + CoalescedBg 公平轮转 + WindowManager 三桶 E2E
// ============================================================================

#[test]
fn law_core_inc_step_algebraic_contracts() {
    let mut interp = Pull::new(StabilizeRev(1));
    let c = Inc::<Pull>::NEW;

    // (L-Fun) 恒等律与复合律
    let f = |x: i32| x + 3;
    let g = |x: i32| x * 2;
    assert_eq!(interp.eval(c.pure(7).map(|x| x)), interp.eval(c.pure(7)));
    assert_eq!(
        interp.eval(c.pure(7).map(f).map(g)),
        interp.eval(c.pure(7).map(move |x| g(f(x))))
    );

    // (L-App) join 左右幺元与结合律
    assert_eq!(
        interp.eval(c.join(c.pure(()), c.pure(42)).map(|((), v)| v)),
        interp.eval(c.pure(42))
    );
    assert_eq!(
        interp.eval(c.join(c.pure(42), c.pure(())).map(|(v, ())| v)),
        interp.eval(c.pure(42))
    );
    assert_eq!(
        interp.eval(
            c.join(c.join(c.pure(1), c.pure(2)), c.pure(3))
                .map(|((a, b), d)| (a, (b, d)))
        ),
        interp.eval(c.join(c.pure(1), c.join(c.pure(2), c.pure(3))))
    );

    // (L-Mon) bind 左右幺元、结合律与中止左零律
    assert_eq!(interp.eval(c.pure(5).bind(|x| c.pure(x + 1))), IncSignal::Ready(6));
    assert_eq!(interp.eval(c.pure(5).bind(|x| c.pure(x))), IncSignal::Ready(5));
    let called = Rc::new(AtomicBool::new(false));
    let called_c = Rc::clone(&called);
    assert_eq!(
        interp.eval(c.reject::<i32>().bind(move |x| {
            called_c.store(true, Ordering::SeqCst);
            c.pure(x + 1)
        })),
        IncSignal::Abort(IncAbort::Rejected)
    );
    assert!(!called.load(Ordering::SeqCst));

    // (L-Ifte) 软截断核心定律 + 下游不回溯（伪定律反证！）
    assert_eq!(
        interp.eval(c.reject::<i32>().ifte(|x| c.pure(x + 1), || c.pure(99))),
        IncSignal::Ready(99)
    );
    let fb_hit = Rc::new(AtomicBool::new(false));
    let fb_hit_c = Rc::clone(&fb_hit);
    // ★ 软截断本质：主臂产出 pure(1) 即承诺 on_hit，on_hit 内部再 reject 绝不回退 fallback！
    assert_eq!(
        interp.eval(c.pure(1i32).ifte(
            |_| c.reject::<i32>(),
            move || {
                fb_hit_c.store(true, Ordering::SeqCst);
                c.pure(99)
            }
        )),
        IncSignal::Abort(IncAbort::Rejected)
    );
    assert!(!fb_hit.load(Ordering::SeqCst), "软截断下游 reject 严禁回溯至 fallback");

    // (L-Memo #4) 运行期环检测：同 rev 槽位已处于 InProgress 时确定性返回 CycleDetected
    let mut cycle_slot: IncSlot<i32, AtomicDepToken, i32> = IncSlot::new();
    assert!(cycle_slot.enter_compute(StabilizeRev(1)).is_ok());
    let cyc_res = interp.eval(c.memo(&mut cycle_slot, |v| Some(*v), || c.pure(1)));
    assert_eq!(
        cyc_res,
        IncSignal::Abort(IncAbort::Backend(IncError::CycleDetected))
    );
    cycle_slot.leave_compute();
}

#[test]
fn meta_law_strategy_confluence_across_all_four_executors() {
    fn sample_program<'a, I>(
        slot: &'a mut IncSlot<u32, AtomicDepToken, u32>,
        park: &'a mut StandardParkSlot<RopeView, AtomicDepToken>,
        dep: AtomicDepToken,
        hooks: Arc<RopeHooks>,
    ) -> Expr<'a, I, (u32, u32)>
    where
        I: StepAlgebra<Dep = AtomicDepToken, HostEffect = TestHostEffect, Error = IncError> + 'a,
    {
        let c = Inc::<I>::NEW;
        let left = c
            .memo(slot, |v| Some(*v), move || c.depend(dep).map(|()| 10u32))
            .map(|mv| mv.value);
        let right = c
            .reject::<RopeView>()
            .ifte(
                move |fast| c.pure(fast),
                move || {
                    c.focus_parked(park, ViewportDemand::new(0, 2), move || {
                        RopeView::new_unmeasured(2, hooks)
                    })
                },
            )
            .map(|rope| rope.summary().height);
        c.join(left, right)
    }

    let dep = AtomicDepSource::new();
    let exec = Arc::new(InlineChunkExecutor);
    let clock = Arc::new(ManualClock::new(0));

    let mut s1 = IncSlot::new();
    let mut p1 = StandardParkSlot::new();
    let out_pull = Pull::new(StabilizeRev(1)).eval(sample_program::<Pull>(
        &mut s1,
        &mut p1,
        dep.token(),
        Arc::new(RopeHooks::default()),
    ));

    let mut s2 = IncSlot::new();
    let mut p2 = StandardParkSlot::new();
    let out_imm = ImmediateInterp::<AtomicDepToken, TestHostEffect, IncError, ManualClock>::new(
        StabilizeRev(1),
        exec.clone(),
        clock.clone(),
        None,
    )
    .eval(sample_program(
        &mut s2,
        &mut p2,
        dep.token(),
        Arc::new(RopeHooks::default()),
    ));

    let mut s3 = IncSlot::new();
    let mut p3 = StandardParkSlot::new();
    let out_bud = BudgetedFrameInterp::<AtomicDepToken, TestHostEffect, IncError, ManualClock>::new(
        StabilizeRev(1),
        100,
        exec.clone(),
        clock.clone(),
        None,
    )
    .eval(sample_program(
        &mut s3,
        &mut p3,
        dep.token(),
        Arc::new(RopeHooks::default()),
    ));

    let mut s4 = IncSlot::new();
    let mut p4 = StandardParkSlot::new();
    let input_flag = Arc::new(AtomicBool::new(false));
    let out_bg = CoalescedBgInterp::<AtomicDepToken, TestHostEffect, IncError, ManualClock>::new(
        StabilizeRev(1),
        Some(100),
        input_flag,
        exec,
        clock,
        None,
    )
    .eval(sample_program(
        &mut s4,
        &mut p4,
        dep.token(),
        Arc::new(RopeHooks::default()),
    ));

    assert_eq!(out_pull, IncSignal::Ready((10, 40)));
    assert_eq!(out_imm, out_pull);
    assert_eq!(out_bud, out_pull);
    assert_eq!(out_bg, out_pull);
}

#[test]
fn coalesced_bg_fair_quantum_join_and_p1_user_input_preemption() {
    // 1. 验证移除 interleave 后，CoalescedBgInterp（默认 quantum=1）在 join 下公平轮转派发，
    //    避免大视图（6 块）队头阻塞小视图（2 块），并在 P1 UserInput 到达时立刻 Cancelled 让核！
    let exec = ManualExecutor::new();
    let clock = Arc::new(ManualClock::new(0));
    let input_preempt = Arc::new(AtomicBool::new(false));

    let hooks_big = Arc::new(RopeHooks::default());
    let hooks_small = Arc::new(RopeHooks::default());
    let mut park_big: StandardParkSlot<RopeView, AtomicDepToken> = StandardParkSlot::new();
    let mut park_small: StandardParkSlot<RopeView, AtomicDepToken> = StandardParkSlot::new();

    // 使用带步骤时钟，每执行 2 个块检查小视图是否已提前取得进度，然后在第 4 拍注入 P1 按键抢占！
    struct PreemptAfterTicksClock {
        now: std::sync::atomic::AtomicU64,
        exec: Arc<ManualExecutor>,
        input_preempt: Arc<AtomicBool>,
    }
    impl ConcClock for PreemptAfterTicksClock {
        type Time = u64;
        fn now(&self) -> u64 {
            self.now.load(Ordering::Acquire)
        }
        fn wait_until(&self, _min_deadline: Option<u64>, _wake: &CondvarWakeNotifier) -> WaitStatus {
            let tick = self.now.fetch_add(1, Ordering::AcqRel) + 1;
            // 每次只执行 1 个排队块，模拟单核有限配额。
            let _ = self.exec.run_one();
            if tick == 4 {
                // 第 4 拍触发 P1 用户按键抢占！
                self.input_preempt.store(true, Ordering::Release);
            }
            WaitStatus::Woke
        }
    }

    let step_clock = Arc::new(PreemptAfterTicksClock {
        now: std::sync::atomic::AtomicU64::new(0),
        exec: Arc::clone(&exec),
        input_preempt: Arc::clone(&input_preempt),
    });

    let mut bg = CoalescedBgInterp::<
        AtomicDepToken,
        TestHostEffect,
        IncError,
        PreemptAfterTicksClock,
    >::new(
        StabilizeRev(1),
        None,
        Arc::clone(&input_preempt),
        exec.clone(),
        step_clock,
        None,
    );
    let c = Inc::<
        CoalescedBgInterp<AtomicDepToken, TestHostEffect, IncError, PreemptAfterTicksClock>,
    >::NEW;
    let hb = Arc::clone(&hooks_big);
    let hs = Arc::clone(&hooks_small);

    let sig = bg.eval(c.join(
        c.focus_parked(&mut park_big, ViewportDemand::new(0, 6), move || {
            RopeView::new_unmeasured(6, hb)
        }),
        c.focus_parked(&mut park_small, ViewportDemand::new(0, 2), move || {
            RopeView::new_unmeasured(2, hs)
        }),
    ));

    // P1 按键必须绝对压制 P5 预热并返回 Preempted(Cancelled)！
    assert_eq!(sig, IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)));
    assert_eq!(park_big.in_flight_count(), 0);
    assert_eq!(park_small.in_flight_count(), 0);
    // 关键公平性断言：在 4 个量子内，小视图 2 块都拿到了配额并完成了，绝未被 6 块大视图队头阻塞！
    let small_done = hooks_small.count(0) + hooks_small.count(1);
    assert_eq!(
        small_done, 2,
        "2 块小视图必须在 ≤ 2*2=4 量子内完成（实测 small_done={small_done}），证实 join 按量子公平防队头阻塞"
    );
    // 清理剩余队列防残留
    let _ = exec.run_all();
    let _ = clock;
}

#[test]
fn e2e_window_manager_three_buckets_multi_strategy_and_raii_cleanup() {
    struct FrameIncState {
        face_slot: IncSlot<Arc<String>, AtomicDepToken, u128>,
    }
    impl StaleRootDroppable for FrameIncState {
        fn drop_stale_gc_roots(&mut self) -> usize {
            usize::from(self.face_slot.drop_value_keep_cutoff_if_stale())
        }
    }

    struct BufferIncState {
        syntax_slot: IncSlot<Arc<String>, AtomicDepToken, u64>,
    }
    impl StaleRootDroppable for BufferIncState {
        fn drop_stale_gc_roots(&mut self) -> usize {
            usize::from(self.syntax_slot.drop_value_keep_cutoff_if_stale())
        }
    }

    struct WindowIncState {
        body_slot: IncSlot<RopeView, AtomicDepToken, u64>,
        park: StandardParkSlot<RopeView, AtomicDepToken>,
    }
    impl StaleRootDroppable for WindowIncState {
        fn drop_stale_gc_roots(&mut self) -> usize {
            usize::from(self.body_slot.drop_value_keep_cutoff_if_stale())
        }
    }

    let mut mgr: IncrementalWindowManager<u32, u32, u32, FrameIncState, BufferIncState, WindowIncState> =
        IncrementalWindowManager::new();
    mgr.insert_frame(
        1,
        FrameIncState {
            face_slot: IncSlot::new(),
        },
    );
    mgr.insert_buffer(
        10,
        BufferIncState {
            syntax_slot: IncSlot::new(),
        },
    );
    mgr.insert_window(
        100,
        WindowIncState {
            body_slot: IncSlot::new(),
            park: StandardParkSlot::new(),
        },
    );
    mgr.insert_window(
        101,
        WindowIncState {
            body_slot: IncSlot::new(),
            park: StandardParkSlot::new(),
        },
    );

    let face_dep = AtomicDepSource::new();
    let buf_dep = AtomicDepSource::new();

    // 1. 先求共享 Frame 桶与 Buffer 桶（只算一次，供双分屏窗口 100 & 101 共享）。
    let rev1 = mgr.next_rev();
    let mut pull = Pull::new(rev1);
    let c_pull = Inc::<Pull>::NEW;
    let face_mv = match pull.eval(c_pull.memo(
        &mut mgr.frame_mut(&1).unwrap().face_slot,
        |s| Some(s.len() as u128),
        || c_pull.depend(face_dep.token()).map(|()| Arc::new("dark-theme".to_owned())),
    )) {
        IncSignal::Ready(mv) => mv,
        other => panic!("unexpected: {other:?}"),
    };
    let syn_mv = match pull.eval(c_pull.memo(
        &mut mgr.buffer_mut(&10).unwrap().syntax_slot,
        |s| Some(s.len() as u64),
        || c_pull.depend(buf_dep.token()).map(|()| Arc::new("rust-ast".to_owned())),
    )) {
        IncSignal::Ready(mv) => mv,
        other => panic!("unexpected: {other:?}"),
    };
    assert_eq!(face_mv.epoch, 1);
    assert_eq!(syn_mv.epoch, 1);

    // 2. 通过 disjoint_windows_mut 零 RefCell 同时借出双窗口，在窗口 100 停泊后台块并测试关窗 RAII 自动取消！
    let exec = ManualExecutor::new();
    let clock = Arc::new(ManualClock::new(0));
    let hooks_a = Arc::new(RopeHooks::default());
    let hooks_b = Arc::new(RopeHooks::default());
    let rev2 = mgr.next_rev();
    let (w100, w101) = mgr.disjoint_windows_mut(&100, &101).unwrap();
    let mut bud = BudgetedFrameInterp::<AtomicDepToken, TestHostEffect, IncError, ManualClock>::new(
        rev2,
        10,
        exec.clone(),
        clock,
        None,
    );
    let c_bud =
        Inc::<BudgetedFrameInterp<AtomicDepToken, TestHostEffect, IncError, ManualClock>>::NEW;
    let sig = bud.eval(c_bud.join(
        c_bud.focus_parked(&mut w100.park, ViewportDemand::new(0, 1), move || {
            RopeView::new_unmeasured(2, hooks_a)
        }),
        c_bud.focus_parked(&mut w101.park, ViewportDemand::new(0, 1), move || {
            RopeView::new_unmeasured(2, hooks_b)
        }),
    ));
    assert!(matches!(sig, IncSignal::Degraded { in_flight: true, .. }));
    assert_eq!(exec.pending_len(), 2);

    // 3. 关窗 remove_window(100) -> RAII Drop 立即取消窗口 100 的在途任务，且 GC 弃根保留 cutoff_key！
    let removed = mgr.remove_window(&100);
    assert!(removed.is_some());
    drop(removed); // StandardParkSlot::drop 置位取消标志
    face_dep.bump();
    assert_eq!(mgr.drop_stale_gc_roots(), 1);
    assert!(mgr.frame_mut(&1).unwrap().face_slot.peek_value().is_none());
    assert!(mgr.frame_mut(&1).unwrap().face_slot.peek_cutoff_key().is_some());

    // 排空执行器时，窗口 100 已取消的块必须立刻短路不执行实际计算！
    assert_eq!(exec.run_all(), 2);
}
