//! v4.1 门禁验收测试套件（三层 10 原语：`Core` 5 → `Inc` 3 → `Reflect` 2）：
//! - 全部 11 条反例性质测试（C1–C11，参见 `DSL_DESIGN.md v4.1 §8`）；
//! - 形式化代数定律测试（`Core` / `Inc` / `Reflect` / 跨解释器策略合流元律 / `FastPathOnly` 特化）；
//! - `CoalescedBgInterp` 的 `P1 UserInput` 绝对抢占与 `join` 按块量子公平轮转防队头阻塞；
//! - `IncrementalWindowManager` 三桶状态 + 私有 `FlightScope` 端到端场景验证。

use neomacs_cml::WaitStatus;
use neomacs_inc::{
    AtomicDepSource, AtomicDepToken, BudgetedFrameInterp, CachedExplain, CancelCheck,
    ChunkExecutor, CoalescedBgInterp, Compose, ConcClock, CondvarWakeNotifier, CoreAlgebra,
    ExplainNode, Expr, FastPathOnlyInterp, FlightScope, ForceEntry, ImmediateInterp, Inc,
    IncAbort, IncAlgebra, IncError, IncSignal, IncSlot, IncrementalWindowManager,
    InlineChunkExecutor, ManualClock, MemoVal, NackReason, PullDemandInterp, ReflectAlgebra,
    ReflectAlgebraEndoFunctor, ReflectAlgebraFreshen, ReflectAlgebraFunctor, RevClock, RevLease,
    StaleRootDroppable, StaticExplain, SystemClock, ThreadChunkExecutor, TraceEvent, TraceExplain,
    WorkKey, WorkUnit, join_balanced, module, tagless_do,
};
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
enum TestEffect {
    NeedFontify(usize),
    NeedEvalDisplay(usize),
}

type Pull = PullDemandInterp<AtomicDepToken, TestEffect, IncError>;

fn fresh_lease() -> RevLease {
    RevClock::new().current_lease()
}
type StaticExp = StaticExplain<AtomicDepToken, TestEffect, IncError>;
type CachedExp = CachedExplain<AtomicDepToken, TestEffect, IncError>;

const ROPE_WORK_TAG: u32 = 0x524F_5045;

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
// 通用持久化分块纯视图 + 极简单块 WorkUnit（零 FocusView / 零 ParkSlot）
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct MeasuredBlock {
    block_id: u64,
    height: u32,
    text_hash: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum BlockSlot {
    Unmeasured {
        est_height: u32,
        fontified: bool,
        needs_eval: bool,
    },
    Measured(Arc<MeasuredBlock>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LayoutSummary {
    height: u32,
    unmeasured_blocks: usize,
    all_fontified: bool,
}

#[derive(Default)]
struct RopeHooks {
    compute_counts: Mutex<BTreeMap<usize, usize>>,
    gates: Mutex<BTreeMap<usize, Arc<Gate>>>,
    fixed_height: Mutex<BTreeMap<usize, u32>>,
    fixed_hash: Mutex<BTreeMap<usize, u64>>,
    /// 若块进入 run 且发现 cancel 已置位，记录早退次数（验证 C3/C8 协作取消）。
    cancelled_in_worker: AtomicUsize,
}

impl std::fmt::Debug for RopeHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RopeHooks")
    }
}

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
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RopeView {
    blocks: BTreeMap<usize, BlockSlot>,
    next_block_id: u64,
    applied_lsn: u64,
    hooks: Arc<RopeHooks>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RopeChunkPatch {
    idx: usize,
    block: Arc<MeasuredBlock>,
}

/// 极简单块纯作业：仅 1 个必选 `run` + 1 个可选 `work_key`（零 split、零 baseline）。
struct RopeChunkWork {
    tag: u32,
    rev: u64,
    idx: usize,
    block_id: u64,
    hooks: Arc<RopeHooks>,
    /// 可选：模拟在 worker 内发现未着色或需 eval 效应（用于测试 C9 同轮部分块先完成、后续块触发 Effect）。
    effect_if_unready: Option<TestEffect>,
}

impl WorkUnit for RopeChunkWork {
    type Output = RopeChunkPatch;
    type Effect = TestEffect;
    type Error = IncError;

    fn work_key(&self) -> Option<WorkKey> {
        Some(WorkKey::new(self.tag, self.rev, self.idx as u64, (self.idx + 1) as u64))
    }

    fn run(
        self,
        cancel: &dyn CancelCheck,
    ) -> Result<RopeChunkPatch, IncAbort<TestEffect, IncError>> {
        if cancel.is_cancelled() {
            self.hooks.cancelled_in_worker.fetch_add(1, Ordering::SeqCst);
            return Err(IncAbort::Preempted(NackReason::Cancelled));
        }
        if let Some(eff) = self.effect_if_unready {
            return Err(IncAbort::Effect(eff));
        }
        let maybe_gate = self.hooks.gates.lock().unwrap().get(&self.idx).cloned();
        if let Some(gate) = maybe_gate
            && !gate.wait_or_cancel(cancel)
        {
            self.hooks.cancelled_in_worker.fetch_add(1, Ordering::SeqCst);
            return Err(IncAbort::Preempted(NackReason::Cancelled));
        }
        if cancel.is_cancelled() {
            self.hooks.cancelled_in_worker.fetch_add(1, Ordering::SeqCst);
            return Err(IncAbort::Preempted(NackReason::Cancelled));
        }
        *self
            .hooks
            .compute_counts
            .lock()
            .unwrap()
            .entry(self.idx)
            .or_insert(0) += 1;
        let height = self
            .hooks
            .fixed_height
            .lock()
            .unwrap()
            .get(&self.idx)
            .copied()
            .unwrap_or(20);
        let text_hash = self
            .hooks
            .fixed_hash
            .lock()
            .unwrap()
            .get(&self.idx)
            .copied()
            .unwrap_or(1000 + self.idx as u64);
        Ok(RopeChunkPatch {
            idx: self.idx,
            block: Arc::new(MeasuredBlock {
                block_id: self.block_id,
                height,
                text_hash,
            }),
        })
    }
}

enum RopeDirtyPlan {
    Ready,
    NeedEffect(TestEffect),
    Chunks(Vec<RopeChunkWork>),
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

    fn plan_dirty_chunks(&self, tag: u32, demand: ViewportDemand) -> RopeDirtyPlan {
        let mut chunks = Vec::new();
        let mut next_id = self.next_block_id;
        for idx in demand.start..demand.end {
            match self.blocks.get(&idx) {
                Some(BlockSlot::Measured(_)) | None => {}
                Some(BlockSlot::Unmeasured {
                    fontified,
                    needs_eval,
                    ..
                }) => {
                    if !*fontified {
                        return RopeDirtyPlan::NeedEffect(TestEffect::NeedFontify(idx));
                    }
                    if *needs_eval {
                        return RopeDirtyPlan::NeedEffect(TestEffect::NeedEvalDisplay(idx));
                    }
                    let block_id = next_id + idx as u64;
                    next_id += 1;
                    chunks.push(RopeChunkWork {
                        tag,
                        rev: self.applied_lsn,
                        idx,
                        block_id,
                        hooks: Arc::clone(&self.hooks),
                        effect_if_unready: None,
                    });
                }
            }
        }
        if chunks.is_empty() {
            RopeDirtyPlan::Ready
        } else {
            RopeDirtyPlan::Chunks(chunks)
        }
    }

    fn merge_chunk(&self, patch: RopeChunkPatch) -> (Self, bool) {
        let mut next = self.clone();
        let unchanged = match self.blocks.get(&patch.idx) {
            Some(BlockSlot::Measured(old)) => {
                old.height == patch.block.height && old.text_hash == patch.block.text_hash
            }
            _ => false,
        };
        if !unchanged {
            next.next_block_id = next.next_block_id.max(patch.block.block_id + 1);
            next.blocks.insert(patch.idx, BlockSlot::Measured(patch.block));
        }
        (next, !unchanged)
    }

    fn apply_ready_patches(&self, patches: Vec<Option<RopeChunkPatch>>) -> Self {
        let mut cur = self.clone();
        for patch in patches.into_iter().flatten() {
            cur = cur.merge_chunk(patch).0;
        }
        cur
    }
}

/// 声明式视口排版组合子（纯 10 原语：`join_balanced` + `reify` + `reflect`/`speculate`）。
fn rope_viewport_expr<'a, S>(
    c: S,
    base: RopeView,
    tag: u32,
    demand: ViewportDemand,
) -> Expr<'a, S::ReprF, RopeView>
where
    S: ReflectAlgebra<Dep = AtomicDepToken, Effect = TestEffect, Error = IncError> + 'a,
    S::ReprF: 'a,
{
    match base.plan_dirty_chunks(tag, demand) {
        RopeDirtyPlan::Ready => c.pure(base),
        RopeDirtyPlan::NeedEffect(eff) => c.effect(eff),
        RopeDirtyPlan::Chunks(chunks) => {
            let exprs = chunks
                .into_iter()
                .map(|w| c.speculate(c.reify(w)))
                .collect();
            c.map(join_balanced(c, exprs), move |patches| {
                base.apply_ready_patches(patches)
            })
        }
    }
}

// ============================================================================
// C1–C11 反例验收测试矩阵（v4.1）
// ============================================================================

#[test]
fn c1_explain_static_cached_trace_honest_boundaries_and_ifte_reflect_specialization() {
    fn pipeline<'a, S>(
        c: S,
        mode_slot: &'a mut IncSlot<bool, AtomicDepToken, bool>,
        dep: AtomicDepToken,
        mode_val: bool,
        run_counter: Arc<AtomicUsize>,
    ) -> Expr<'a, S::ReprF, u32>
    where
        S: ReflectAlgebra<Dep = AtomicDepToken, Effect = TestEffect, Error = IncError> + 'a,
        S::ReprF: 'a,
    {
        tagless_do!(c;
            mode <- c.memo(mode_slot, |b| Some(*b), move || {
                c.track(dep, move || mode_val)
            });
            let test_opt = if mode.value {
                c.pure(Some(10u32))
            } else {
                c.pure(None)
            };
            c.ifte(
                test_opt,
                move |fast| c.pure(fast + 1),
                move || {
                    let key = WorkKey::new(1, 1, 0, 1);
                    c.reflect(
                        c.reify_keyed(key, move |_| {
                            run_counter.fetch_add(1, Ordering::SeqCst);
                            Ok(99u32)
                        }),
                        move |v| c.pure(v),
                        move |_| c.pure(0u32),
                    )
                },
            )
        )
    }

    let dep_src = AtomicDepSource::new();
    let mut slot: IncSlot<bool, AtomicDepToken, bool> = IncSlot::new();
    let run_counter = Arc::new(AtomicUsize::new(0));

    // 1. StaticExplain：0 执行、0 槽位修改，遇 bind 停在 DynamicContinuation，reify 绝不调 run()！
    let static_tree = StaticExp::explain(pipeline(
        StaticExp::NEW,
        &mut slot,
        dep_src.token(),
        true,
        Arc::clone(&run_counter),
    ));
    assert!(slot.peek_value().is_none(), "StaticExplain 不得修改槽位");
    assert_eq!(run_counter.load(Ordering::SeqCst), 0);
    assert_eq!(
        static_tree,
        ExplainNode::Bind {
            upstream: Box::new(ExplainNode::Memo {
                cached_hit: false,
                body: Box::new(ExplainNode::Track),
            }),
            continuation: Box::new(ExplainNode::DynamicContinuation),
        }
    );

    // 1b. StaticExplain 直接检查顶层 ifte + reflect + reify 静态骨架展开（不调用 reify::run()）。
    let c_s = Inc::<StaticExp>::NEW;
    let rc2 = Arc::clone(&run_counter);
    let key = WorkKey::new(7, 2, 0, 1);
    let skel = StaticExp::explain(c_s.ifte(
        c_s.pure::<Option<u32>>(None),
        |x| c_s.pure(x),
        move || {
            c_s.reflect(
                c_s.reify_keyed(key, move |_| {
                    rc2.fetch_add(1, Ordering::SeqCst);
                    Ok(42u32)
                }),
                move |v| c_s.pure(v),
                move |_| c_s.pure(0u32),
            )
        },
    ));
    assert_eq!(run_counter.load(Ordering::SeqCst), 0, "StaticExplain 绝不可执行 reify::run()");
    assert_eq!(
        skel,
        ExplainNode::Ifte {
            test: Box::new(ExplainNode::Pure),
            on_some: Box::new(ExplainNode::DynamicContinuation),
            on_none: Box::new(ExplainNode::Reflect {
                spec: Box::new(ExplainNode::Reify {
                    work_key: Some(key)
                }),
                on_ready: Box::new(ExplainNode::DynamicContinuation),
                on_pending: Box::new(ExplainNode::Pure),
            }),
        }
    );

    // 2. TraceExplain<PullDemandInterp>：记录 IfteFallback + ReifyEntered + ReflectHit。
    let mut tracer = TraceExplain::new(Pull::new(fresh_lease()));
    let c_t = tracer.dsl();
    let res = tracer.eval(pipeline(
        c_t,
        &mut slot,
        dep_src.token(),
        false,
        Arc::clone(&run_counter),
    ));
    assert_eq!(res, IncSignal::Ready(99));
    assert_eq!(run_counter.load(Ordering::SeqCst), 1);
    let evs = tracer.events();
    assert!(evs.contains(&TraceEvent::Track));
    assert!(evs.contains(&TraceEvent::MemoComputeEnter));
    assert!(evs.contains(&TraceEvent::IfteFallback));
    assert!(evs.contains(&TraceEvent::ReifyEntered {
        work_key: Some(WorkKey::new(1, 1, 0, 1))
    }));
    assert!(evs.contains(&TraceEvent::ReflectHit));

    // 3. CachedExplain（热槽已有 false）：只读代入 bind 展开 Ifte 与 Reflect，不触发 reify::run()！
    let cached_warm = CachedExp::explain(pipeline(
        CachedExp::NEW,
        &mut slot,
        dep_src.token(),
        true,
        Arc::clone(&run_counter),
    ));
    assert_eq!(slot.peek_value(), Some(&false));
    assert_eq!(run_counter.load(Ordering::SeqCst), 1);
    assert!(matches!(
        cached_warm,
        ExplainNode::Bind { continuation, .. }
            if matches!(*continuation, ExplainNode::Ifte { .. })
    ));
}

#[test]
fn c2_join_abort_cancels_sibling_flight_and_effect_penetrates_ifte_and_reflect() {
    let hooks = Arc::new(RopeHooks::default());
    let gate0 = Gate::new();
    hooks.set_gate(0, Arc::clone(&gate0));

    let exec = ManualExecutor::new();
    let clock = Arc::new(ManualClock::new(0));
    let mut flight = FlightScope::new();
    let ifte_fb_called = Arc::new(AtomicBool::new(false));
    let refl_pend_called = Arc::new(AtomicBool::new(false));

    let mut imm = ImmediateInterp::<AtomicDepToken, TestEffect, IncError, ManualClock>::new(
        fresh_lease(),
        exec.clone(),
        &mut flight,
        clock,
        None,
    );
    let c = imm.dsl();
    let work = RopeChunkWork {
        tag: ROPE_WORK_TAG,
        rev: 1,
        idx: 0,
        block_id: 1,
        hooks: Arc::clone(&hooks),
        effect_if_unready: None,
    };
    let left = c.reify(work);
    let right = c.effect::<u32>(TestEffect::NeedFontify(3));

    let ifte_fb_ref = Arc::clone(&ifte_fb_called);
    let refl_pend_ref = Arc::clone(&refl_pend_called);

    // 外层同时套 reflect 与 ifte：Effect 必须穿透一切组合子，且 join 取消 left 在途作业！
    let expr = c.reflect(
        c.ifte(
            c.map(c.join(left, right), |(p, r)| Some((p, r))),
            |(p, r)| c.pure(p.idx as u32 + r),
            move || {
                ifte_fb_ref.store(true, Ordering::SeqCst);
                c.pure(777)
            },
        ),
        |v| c.pure(v),
        move |never: core::convert::Infallible| {
            refl_pend_ref.store(true, Ordering::SeqCst);
            match never {}
        },
    );

    let out = imm.eval(expr);
    assert_eq!(
        out,
        IncSignal::Abort(IncAbort::Effect(TestEffect::NeedFontify(3)))
    );
    assert!(!ifte_fb_called.load(Ordering::SeqCst), "Effect 绝不可被 ifte 捕获");
    assert!(!refl_pend_called.load(Ordering::SeqCst), "Effect 绝不可被 reflect 捕获");
    assert_eq!(flight.in_flight_count(), 0, "兄弟在途作业必须被 join 自动取消");
    assert_eq!(flight.total_cancelled(), 1);

    // 排空队列时，被取消的 left worker 在入口即感知 cancel 并早退，不执行真实计算！
    gate0.open();
    assert_eq!(exec.run_all(), 1);
    assert_eq!(hooks.count(0), 0);
    assert_eq!(hooks.cancelled_in_worker.load(Ordering::SeqCst), 1);
}

#[test]
fn c3_diamond_glitch_free_and_prefix_track_dep_propagation_without_memo() {
    let buffer_dep = AtomicDepSource::new();
    let buffer_ver = Arc::new(AtomicUsize::new(10));

    let mut faces_slot: IncSlot<usize, AtomicDepToken, usize> = IncSlot::new();
    let mut syntax_slot: IncSlot<usize, AtomicDepToken, usize> = IncSlot::new();
    let mut body_slot: IncSlot<(usize, usize), AtomicDepToken, (usize, usize)> = IncSlot::new();

    // 1. Buffer@r10 时先完成 Faces。
    let mut rev_clock = RevClock::new();
    let mut interp = Pull::new(rev_clock.advance());
    let c = interp.dsl();
    let f_out = interp.eval(c.memo(&mut faces_slot, |v| Some(*v), || {
        let v = buffer_ver.load(Ordering::SeqCst);
        c.track(buffer_dep.token(), move || v)
    }));
    assert_eq!(
        f_out,
        IncSignal::Ready(MemoVal {
            value: 10,
            changed: true,
            epoch: 1
        })
    );

    // 2. 菱形撕裂测试：Faces Green 命中 r10 后，中途写入推至 r11，Syntax 在 r11 计算 -> fail-closed 拒提交！
    interp.set_rev_lease(rev_clock.advance());
    let buf_dep_f = buffer_dep.clone();
    let buf_ver_f = Arc::clone(&buffer_ver);
    let buf_dep_s = buffer_dep.clone();
    let buf_ver_s = Arc::clone(&buffer_ver);
    let faces_ref = &mut faces_slot;
    let syntax_ref = &mut syntax_slot;
    let glitch_attempt = interp.eval(c.memo(&mut body_slot, |v| Some(*v), move || {
        let faces = c.memo(faces_ref, |v| Some(*v), move || {
            let v = buf_ver_f.load(Ordering::SeqCst);
            c.track(buf_dep_f.token(), move || v)
        });
        c.bind(faces, move |f_memo| {
            // 模拟中途外部并发修改 Buffer 进入 r11
            buf_ver_s.store(11, Ordering::SeqCst);
            buf_dep_s.bump();
            c.map(
                c.memo(syntax_ref, |v| Some(*v), move || {
                    let v = buf_ver_s.load(Ordering::SeqCst);
                    c.track(buf_dep_s.token(), move || v)
                }),
                move |s_memo| (f_memo.value, s_memo.value),
            )
        })
    }));
    assert_eq!(
        glitch_attempt,
        IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
        "菱形跨 revision 撕裂（Faces@10 + Syntax@11）必须 fail-closed 拒提交"
    );
    assert!(body_slot.peek_value().is_none());

    // 3. ★ 回归验证 v2.2 依赖漏传 Bug：无外层 memo 下，track -> ifte(None) -> reify 依然向 worker CancelCheck 传递 tok！
    let dep_live = AtomicDepSource::new();
    let hooks = Arc::new(RopeHooks::default());
    let gate = Gate::new();
    hooks.set_gate(0, Arc::clone(&gate));

    let exec = Arc::new(ThreadChunkExecutor);
    let clock = Arc::new(SystemClock);
    let mut flight = FlightScope::new();
    let dep_for_thread = dep_live.clone();
    let mut imm = ImmediateInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        exec,
        &mut flight,
        clock,
        None,
    );
    let ci = imm.dsl();
    let wake_for_thread = imm.wake_notifier();
    let bumper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        dep_for_thread.bump();
        wake_for_thread.wake();
    });

    let tok = dep_live.token();
    let work = RopeChunkWork {
        tag: ROPE_WORK_TAG,
        rev: 3,
        idx: 0,
        block_id: 1,
        hooks: Arc::clone(&hooks),
        effect_if_unready: None,
    };
    let out = imm.eval(ci.ifte(
        ci.track(tok, || None::<RopeChunkPatch>),
        |hit| ci.pure(hit),
        move || ci.reify(work),
    ));
    bumper.join().unwrap();
    assert_eq!(
        out,
        IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
        "无外层 memo 且经 ifte(None) 走慢路径时，前缀 track 依赖必须实时触发 P0 抢占与 worker 取消"
    );
    // 确认 worker 自行感知 CancelCheck 退出（无需开 gate！）
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(hooks.count(0), 0);
    assert!(hooks.cancelled_in_worker.load(Ordering::SeqCst) >= 1);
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

    let mut rev_clock = RevClock::new();
    let mut interp = Pull::new(rev_clock.advance());
    let c = interp.dsl();

    let run_once = |interp: &mut Pull,
                    sa: &mut IncSlot<u64, AtomicDepToken, u64>,
                    sb: &mut IncSlot<u64, AtomicDepToken, u64>,
                    agg: &mut IncSlot<WindowEpoch, AtomicDepToken, WindowEpoch>,
                    va: u64,
                    vb: u64| {
        interp.eval(c.memo(agg, |e| Some(*e), || {
            let a = c.memo(sa, |v| Some(*v), || c.track(dep_a.token(), move || va));
            let b = c.memo(sb, |v| Some(*v), || c.track(dep_b.token(), move || vb));
            c.map(c.join(a, b), |(ma, mb)| WindowEpoch {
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

    dep_a.bump();
    dep_b.bump();
    interp.set_rev_lease(rev_clock.advance());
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

    let mut rev_clock = RevClock::new();
    let mut interp = Pull::new(rev_clock.advance());
    let c = interp.dsl();
    let digest = |s: &Arc<String>| Some(s.len() as u128 ^ 0xDEAD_BEEF);

    let r1 = interp.eval(c.memo(&mut face_slot, digest, || {
        c.track(dep.token(), || Arc::new("face-map-v1".to_owned()))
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

    dep.bump();
    assert!(face_slot.drop_value_keep_cutoff_if_stale());
    assert!(face_slot.peek_value().is_none(), "GC 强根应已释放");
    assert!(face_slot.peek_cutoff_key().is_some(), "cutoff_key 必须保留");

    interp.set_rev_lease(rev_clock.advance());
    let r2 = interp.eval(c.memo(&mut face_slot, digest, || {
        c.track(dep.token(), || Arc::new("face-map-v2".to_owned()))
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
}

#[test]
fn c7_budgeted_reflect_partial_degraded_never_commits_memo_then_immediate_takeover() {
    let hooks = Arc::new(RopeHooks::default());
    let gate_chunk1 = Gate::new();
    hooks.set_gate(1, Arc::clone(&gate_chunk1));

    let mut body_slot: IncSlot<RopeView, AtomicDepToken, u64> = IncSlot::new();
    let mut flight = FlightScope::new();
    let dep = AtomicDepSource::new();
    let demand = ViewportDemand::new(0, 2);
    let exec = Arc::new(ThreadChunkExecutor);
    let clock = Arc::new(SystemClock);

    // 1. BudgetedFrameInterp（20ms 预算）：块 0 立刻完成，块 1 被门栓卡住超时；
    //    经 reflect(speculate) + join_balanced 产出 Degraded(Some(half_tree))，且外层 memo 绝不误提交 Green！
    let seed1 = RopeView::new_unmeasured(4, Arc::clone(&hooks));
    let tok1 = dep.token();
    let mut budgeted = BudgetedFrameInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        Instant::now() + Duration::from_millis(20),
        exec.clone(),
        &mut flight,
        clock.clone(),
        None,
    );
    let c_b = budgeted.dsl();
    let frame_sig = budgeted.eval(c_b.memo(&mut body_slot, |v| Some(v.applied_lsn), move || {
        c_b.bind(c_b.depend(tok1), move |()| {
            rope_viewport_expr(c_b, seed1, ROPE_WORK_TAG, demand)
        })
    }));

    let half_view = match frame_sig {
        IncSignal::Degraded {
            value: Some(mv),
            in_flight: true,
        } => {
            assert!(!mv.changed);
            assert!(mv.value.measured_block(0).is_some(), "块 0 应已合并进半物化视图");
            assert!(mv.value.measured_block(1).is_none(), "块 1 仍在后台停泊");
            mv.value
        }
        other => panic!("期望 Degraded(Some(half), in_flight=true)，实际: {other:?}"),
    };
    assert!(
        body_slot.peek_value().is_none(),
        "降级通道保真律：reflect 走 on_pending 后外层 memo 绝不可提交 Green"
    );
    assert_eq!(flight.in_flight_count(), 1);
    assert_eq!(flight.total_dispatched(), 2);

    // 2. 延迟 20ms 后再放行块 1 门栓，强制 ImmediateInterp 阻塞等待后由上一拍在途块跨解释器唤醒接管（0 双发）！
    let gate_delayed = Arc::clone(&gate_chunk1);
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        gate_delayed.open();
    });
    let tok2 = dep.token();
    let mut immediate = ImmediateInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        exec,
        &mut flight,
        clock,
        None,
    );
    let c_i = immediate.dsl();
    let exact_sig = immediate.eval(c_i.memo(&mut body_slot, |v| Some(v.applied_lsn), move || {
        c_i.bind(c_i.depend(tok2), move |()| {
            rope_viewport_expr(c_i, half_view, ROPE_WORK_TAG, demand)
        })
    }));
    releaser.join().unwrap();

    match exact_sig {
        IncSignal::Ready(mv) => {
            assert!(mv.changed);
            assert!(mv.value.measured_block(0).is_some());
            assert!(mv.value.measured_block(1).is_some());
        }
        other => panic!("期望 Ready(full)，实际: {other:?}"),
    }
    assert_eq!(hooks.count(0), 1, "块 0 绝不重算");
    assert_eq!(hooks.count(1), 1, "块 1 后台 worker 启动次数必须严格为 1（0 双发）");
    assert_eq!(flight.total_dispatched(), 2, "FlightScope 绝不得二次派发块 1");
    assert_eq!(flight.in_flight_count(), 0);
}

#[test]
fn c8_p0_upstream_dirty_beats_p3_budget_same_tick_and_bypasses_reflect() {
    struct SameTickContentionClock {
        now: AtomicU64,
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
            self.dep.bump();
            WaitStatus::DeadlineElapsed
        }
    }

    let dep = AtomicDepSource::new();
    let hooks = Arc::new(RopeHooks::default());
    let exec = ManualExecutor::new();
    let clock = Arc::new(SameTickContentionClock {
        now: AtomicU64::new(0),
        dep: dep.clone(),
    });
    let mut flight = FlightScope::new();
    let on_pending_called = Arc::new(AtomicBool::new(false));
    let on_pending_ref = Arc::clone(&on_pending_called);

    let mut budgeted = BudgetedFrameInterp::<
        AtomicDepToken,
        TestEffect,
        IncError,
        SameTickContentionClock,
    >::new(fresh_lease(), 10, exec, &mut flight, clock, None);
    let c = budgeted.dsl();

    let tok = dep.token();
    let seed = RopeView::new_unmeasured(4, hooks);
    let out = budgeted.eval(c.reflect(
        c.bind(c.depend(tok), move |()| {
            rope_viewport_expr(c, seed, ROPE_WORK_TAG, ViewportDemand::new(0, 2))
        }),
        |v| c.pure(v),
        move |()| {
            on_pending_ref.store(true, Ordering::SeqCst);
            c.pure(RopeView::new_unmeasured(0, Arc::new(RopeHooks::default())))
        },
    ));

    assert_eq!(
        out,
        IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)),
        "P0 UpstreamDirty 与 P3 SyncBudget 同拍就绪时，P0 必须绝对击败 P3 取消后台"
    );
    assert!(
        !on_pending_called.load(Ordering::SeqCst),
        "P0 抢占必须穿透 reflect，绝不误进 on_pending"
    );
    assert_eq!(budgeted.last_cml_chunk_nack(), Some(NackReason::LostChoice));
    assert_eq!(flight.in_flight_count(), 0);
    assert_eq!(flight.last_cancel_reason(), Some(NackReason::Cancelled));
}

#[test]
fn c9_multi_round_effect_retry_inside_ifte_zero_borrow_conflict_and_flight_cache_reuse() {
    let hooks = Arc::new(RopeHooks::default());
    let mut base_rope = RopeView::new_unmeasured(3, Arc::clone(&hooks));
    base_rope.applied_lsn = 5;

    let mut cache_slot: IncSlot<RopeView, AtomicDepToken, u64> = IncSlot::new();
    let mut flight = FlightScope::new();
    let dep = AtomicDepSource::new();
    let wal_applied_count = Arc::new(AtomicUsize::new(0));
    let applied_lsn_tracker = Arc::new(AtomicU64::new(0));
    let target_lsn = 5u64;

    let exec = Arc::new(InlineChunkExecutor);
    let clock = Arc::new(ManualClock::new(0));

    // 第 1 轮：块 0 算完落入 FlightScope completed_cache，块 1 触发 NeedFontify；
    // 第 2 轮：块 0 直接命中 FlightScope 同 rev 缓存（0 重算！），块 1 算完落入缓存，块 2 触发 NeedEvalDisplay；
    // 第 3 轮：块 0 & 1 均命中缓存（0 重算！），块 2 算完，全视口幂等收敛！
    let run_round = |rev_lease: RevLease,
                     cache: &mut IncSlot<RopeView, AtomicDepToken, u64>,
                     flight: &mut FlightScope,
                     c1_eff: Option<TestEffect>,
                     c2_eff: Option<TestEffect>| {
        let mut imm =
            ImmediateInterp::<AtomicDepToken, TestEffect, IncError, ManualClock>::new(
                rev_lease,
                exec.clone(),
                flight,
                clock.clone(),
                None,
            );
        let c = imm.dsl();
        let tok = dep.token();
        let wal_cnt = Arc::clone(&wal_applied_count);
        let lsn_tr = Arc::clone(&applied_lsn_tracker);
        let seed = base_rope.clone();
        let h = Arc::clone(&hooks);

        // ★ v4.1：WAL 快路径直接写在 memo 内的 ifte 中，零借用冲突！
        imm.eval(c.memo(cache, |v| Some(v.applied_lsn), move || {
            let fast_wal = c.track(tok, move || {
                if lsn_tr.load(Ordering::SeqCst) < target_lsn {
                    lsn_tr.store(target_lsn, Ordering::SeqCst);
                    wal_cnt.fetch_add(1, Ordering::SeqCst);
                }
                None::<RopeView>
            });
            c.ifte(
                fast_wal,
                move |patched| c.pure(patched),
                move || {
                    let w0 = RopeChunkWork {
                        tag: ROPE_WORK_TAG,
                        rev: target_lsn,
                        idx: 0,
                        block_id: 1,
                        hooks: Arc::clone(&h),
                        effect_if_unready: None,
                    };
                    let w1 = RopeChunkWork {
                        tag: ROPE_WORK_TAG,
                        rev: target_lsn,
                        idx: 1,
                        block_id: 2,
                        hooks: Arc::clone(&h),
                        effect_if_unready: c1_eff,
                    };
                    let w2 = RopeChunkWork {
                        tag: ROPE_WORK_TAG,
                        rev: target_lsn,
                        idx: 2,
                        block_id: 3,
                        hooks: Arc::clone(&h),
                        effect_if_unready: c2_eff,
                    };
                    c.map(
                        join_balanced(
                            c,
                            vec![
                                c.speculate(c.reify(w0)),
                                c.speculate(c.reify(w1)),
                                c.speculate(c.reify(w2)),
                            ],
                        ),
                        move |patches| seed.apply_ready_patches(patches),
                    )
                },
            )
        }))
    };

    let mut c9_clock = RevClock::new();
    let rev1 = c9_clock.advance();
    let out1 = run_round(
        rev1.clone(),
        &mut cache_slot,
        &mut flight,
        Some(TestEffect::NeedFontify(1)),
        Some(TestEffect::NeedEvalDisplay(2)),
    );
    assert_eq!(
        out1,
        IncSignal::Abort(IncAbort::Effect(TestEffect::NeedFontify(1)))
    );
    assert!(cache_slot.peek_value().is_none());
    assert_eq!(wal_applied_count.load(Ordering::SeqCst), 1);
    assert_eq!(hooks.count(0), 1, "第 1 轮块 0 已完成并缓存在 FlightScope");

    // 同 rev=1 重试：不得触发误环检测，且块 0 命中缓存 0 重算！
    let out2 = run_round(
        rev1,
        &mut cache_slot,
        &mut flight,
        None,
        Some(TestEffect::NeedEvalDisplay(2)),
    );
    assert_eq!(
        out2,
        IncSignal::Abort(IncAbort::Effect(TestEffect::NeedEvalDisplay(2)))
    );
    assert_eq!(hooks.count(0), 1, "第 2 轮块 0 必须复用 FlightScope 同 rev 缓存（0 重算）");
    assert_eq!(hooks.count(1), 1, "第 2 轮块 1 已完成并缓存在 FlightScope");
    assert_eq!(wal_applied_count.load(Ordering::SeqCst), 1);

    // 第 3 轮收敛：块 0/1 全命中缓存 0 重算，块 2 算完，全视口 Ready！
    let out3 = run_round(c9_clock.advance(), &mut cache_slot, &mut flight, None, None);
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
    assert!(flight.total_cache_hits() >= 3);
}

#[test]
fn c10_join_concurrent_launch_partial_merge_and_speculative_multi_wave_reflect() {
    let hooks_a = Arc::new(RopeHooks::default());
    let hooks_b = Arc::new(RopeHooks::default());
    let slow_gate_a1 = Gate::new();
    hooks_a.set_gate(1, Arc::clone(&slow_gate_a1));

    let exec = Arc::new(ThreadChunkExecutor);
    let clock = Arc::new(SystemClock);
    let mut flight = FlightScope::new();
    let mut budgeted = BudgetedFrameInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        Instant::now() + Duration::from_millis(25),
        exec.clone(),
        &mut flight,
        clock.clone(),
        None,
    );
    let c = budgeted.dsl();

    let sig = budgeted.eval(c.join(
        rope_viewport_expr(
            c,
            RopeView::new_unmeasured(4, Arc::clone(&hooks_a)),
            101,
            ViewportDemand::new(0, 2),
        ),
        rope_viewport_expr(
            c,
            RopeView::new_unmeasured(2, Arc::clone(&hooks_b)),
            102,
            ViewportDemand::new(0, 1),
        ),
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
    assert_eq!(flight.in_flight_count(), 1);
    slow_gate_a1.open();

    // ★ 多波投机 reflect 验证：波 1 超时时不启动波 2；切 ImmediateInterp 时连续跑完波 1 + 波 2！
    let wave1_gate = Gate::new();
    let wave2_started = Arc::new(AtomicBool::new(false));
    let mut wave_flight = FlightScope::new();

    let make_waves = |g: Arc<Gate>, w2_flag: Arc<AtomicBool>| {
        move || {
            let g1 = Arc::clone(&g);
            let f2 = Arc::clone(&w2_flag);
            (g1, f2)
        }
    };

    let (g1_b, f2_b) = make_waves(Arc::clone(&wave1_gate), Arc::clone(&wave2_started))();
    let mut bud2 = BudgetedFrameInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        Instant::now() + Duration::from_millis(15),
        exec.clone(),
        &mut wave_flight,
        clock.clone(),
        None,
    );
    let cb = bud2.dsl();
    let k1 = WorkKey::new(200, 1, 0, 1);
    let k2 = WorkKey::new(200, 1, 1, 2);
    let w_sig1 = bud2.eval(cb.reflect(
        cb.reify_keyed(k1, move |cancel| {
            if !g1_b.wait_or_cancel(cancel) {
                return Err(IncAbort::Preempted(NackReason::Cancelled));
            }
            Ok(10u32)
        }),
        move |v1| {
            cb.reify_keyed(k2, move |_| {
                f2_b.store(true, Ordering::SeqCst);
                Ok(v1 + 32)
            })
        },
        |()| cb.pure(999u32),
    ));
    assert_eq!(
        w_sig1,
        IncSignal::Degraded {
            value: Some(999),
            in_flight: true
        }
    );
    // 同步验证 Church encoding 还原回数据版 `reflect_result()` 的语义等价性！
    let mut bud_res = BudgetedFrameInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        Instant::now() + Duration::from_millis(10),
        exec.clone(),
        &mut wave_flight,
        clock.clone(),
        None,
    );
    let cbr = bud_res.dsl();
    let g1_r = Arc::clone(&wave1_gate);
    let res_sig = bud_res.eval(cbr.reflect_result(cbr.reify_keyed(k1, move |cancel| {
        if !g1_r.wait_or_cancel(cancel) {
            return Err(IncAbort::Preempted(NackReason::Cancelled));
        }
        Ok(10u32)
    })));
    assert_eq!(
        res_sig,
        IncSignal::Degraded {
            value: Some(Err(())),
            in_flight: true
        }
    );
    assert!(
        !wave2_started.load(Ordering::SeqCst),
        "波 1 预算超时后 reflect 走 on_pending 止步，绝不可启动波 2"
    );

    // 放行波 1 后切 ImmediateInterp 复用 wave_flight：接管波 1（0 双发）并顺利进入波 2 得 42！
    let g1_open = Arc::clone(&wave1_gate);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        g1_open.open();
    });
    let g1_i = Arc::clone(&wave1_gate);
    let f2_i = Arc::clone(&wave2_started);
    let mut imm2 = ImmediateInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        exec,
        &mut wave_flight,
        clock,
        None,
    );
    let ci = imm2.dsl();
    let w_sig2 = imm2.eval(ci.reflect(
        ci.reify_keyed(k1, move |cancel| {
            if !g1_i.wait_or_cancel(cancel) {
                return Err(IncAbort::Preempted(NackReason::Cancelled));
            }
            Ok(10u32)
        }),
        move |v1| {
            ci.reify_keyed(k2, move |_| {
                f2_i.store(true, Ordering::SeqCst);
                Ok(v1 + 32)
            })
        },
        |never: core::convert::Infallible| match never {},
    ));
    assert_eq!(w_sig2, IncSignal::Ready(42));
    assert!(wave2_started.load(Ordering::SeqCst));
    assert_eq!(wave_flight.total_dispatched(), 2, "波 1 接管 0 双发，波 2 派发 1 次");
}

#[test]
fn c11_viewport_hot_switch_flight_scope_mark_and_sweep_and_chunk_early_cutoff() {
    let hooks = Arc::new(RopeHooks::default());
    let slow_old_vp = Gate::new();
    hooks.set_gate(2, Arc::clone(&slow_old_vp));
    hooks.set_gate(3, Arc::clone(&slow_old_vp));

    let mut flight = FlightScope::new();
    let exec = Arc::new(ThreadChunkExecutor);
    let clock = Arc::new(SystemClock);

    // 1. 完成初始视口 [0..2]。
    let init_view = RopeView::new_unmeasured(60, Arc::clone(&hooks));
    let mut imm = ImmediateInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        exec.clone(),
        &mut flight,
        clock.clone(),
        None,
    );
    let c_imm = imm.dsl();
    let IncSignal::Ready(v1) = imm.eval(rope_viewport_expr(
        c_imm,
        init_view,
        ROPE_WORK_TAG,
        ViewportDemand::new(0, 2),
    )) else {
        panic!("期望初始视口 Ready");
    };
    let old_b0 = Arc::clone(v1.measured_block(0).unwrap());
    let old_b1 = Arc::clone(v1.measured_block(1).unwrap());

    // 2. 发起旧视口 [2..4] 后台停泊任务（被门栓阻塞停泊于 FlightScope）。
    let mut bud = BudgetedFrameInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        Instant::now() + Duration::from_millis(12),
        exec.clone(),
        &mut flight,
        clock.clone(),
        None,
    );
    let c_bud = bud.dsl();
    let _ = bud.eval(rope_viewport_expr(
        c_bud,
        v1.clone(),
        ROPE_WORK_TAG,
        ViewportDemand::new(2, 4),
    ));
    assert_eq!(flight.in_flight_count(), 2, "旧视口块 2/3 应在途停泊");

    // 3. 中段 [20..21] WAL splice + 用户瞬间滚到新视口 [50..52]：
    //    FlightScope 帧末 mark-and-sweep 自动取消未再触及的离屏块 2/3（无需业务手写 retains_in_flight！）
    let spliced = v1.splice_dirty_range(20, 21, 9);
    let mut imm2 = ImmediateInterp::<AtomicDepToken, TestEffect, IncError>::new(
        fresh_lease(),
        exec,
        &mut flight,
        clock,
        None,
    );
    let c_imm2 = imm2.dsl();
    let IncSignal::Ready(v3) = imm2.eval(rope_viewport_expr(
        c_imm2,
        spliced,
        ROPE_WORK_TAG,
        ViewportDemand::new(50, 52),
    )) else {
        panic!("期望新视口 [50..52] 立即聚焦收敛");
    };

    assert!(Arc::ptr_eq(v3.measured_block(0).unwrap(), &old_b0));
    assert!(Arc::ptr_eq(v3.measured_block(1).unwrap(), &old_b1));
    assert_eq!(hooks.count(0), 1);
    assert_eq!(hooks.count(1), 1);
    assert_eq!(flight.in_flight_count(), 0, "离屏块 2/3 必须由 FlightScope 自动清扫取消");
    assert_eq!(flight.total_cancelled(), 2);
    assert!(v3.measured_block(50).is_some());
    assert!(v3.measured_block(51).is_some());

    // 4. 块级 Early Cutoff 验证。
    let b50_before = Arc::clone(v3.measured_block(50).unwrap());
    hooks.set_fixed_output(50, b50_before.height, b50_before.text_hash);
    let equiv_patch = RopeChunkWork {
        tag: ROPE_WORK_TAG,
        rev: 9,
        idx: 50,
        block_id: 9999,
        hooks: Arc::clone(&hooks),
        effect_if_unready: None,
    }
    .run(&neomacs_inc::NeverCancel)
    .unwrap();
    let (v4, changed) = v3.merge_chunk(equiv_patch);
    assert!(!changed, "等价块重测必须命中块级 Early Cutoff");
    assert!(Arc::ptr_eq(v4.measured_block(50).unwrap(), &b50_before));

    slow_old_vp.open();
}

// ============================================================================
// 形式化代数定律 + FastPathOnly 特化 + 策略合流元律 + CoalescedBg 公平轮转 + WindowManager E2E
// ============================================================================

#[test]
fn law_core_inc_reflect_algebraic_contracts_and_fast_path_only() {
    let mut rev_clock = RevClock::new();
    let mut interp = Pull::new(rev_clock.advance());
    let c = interp.dsl();

    // (L-Fun) 恒等律与复合律
    let f = |x: i32| x + 3;
    let g = |x: i32| x * 2;
    assert_eq!(interp.eval(c.map(c.pure(7), |x| x)), interp.eval(c.pure(7)));
    assert_eq!(
        interp.eval(c.map(c.map(c.pure(7), f), g)),
        interp.eval(c.map(c.pure(7), move |x| g(f(x))))
    );

    // (L-App) join 左右幺元与结合律
    assert_eq!(
        interp.eval(c.map(c.join(c.pure(()), c.pure(42)), |((), v)| v)),
        interp.eval(c.pure(42))
    );
    assert_eq!(
        interp.eval(c.map(c.join(c.pure(42), c.pure(())), |(v, ())| v)),
        interp.eval(c.pure(42))
    );
    assert_eq!(
        interp.eval(c.map(
            c.join(c.join(c.pure(1), c.pure(2)), c.pure(3)),
            |((a, b), d)| (a, (b, d))
        )),
        interp.eval(c.join(c.pure(1), c.join(c.pure(2), c.pure(3))))
    );

    // (L-Mon) bind 左右幺元与中止左零律
    assert_eq!(
        interp.eval(c.bind(c.pure(5), |x| c.pure(x + 1))),
        IncSignal::Ready(6)
    );
    assert_eq!(
        interp.eval(c.bind(c.pure(5), |x| c.pure(x))),
        IncSignal::Ready(5)
    );
    let called = Rc::new(AtomicBool::new(false));
    let called_c = Rc::clone(&called);
    assert_eq!(
        interp.eval(c.bind(c.effect::<i32>(TestEffect::NeedFontify(0)), move |x| {
            called_c.store(true, Ordering::SeqCst);
            c.pure(x + 1)
        })),
        IncSignal::Abort(IncAbort::Effect(TestEffect::NeedFontify(0)))
    );
    assert!(!called.load(Ordering::SeqCst));

    // (L-Track) 原子先验活律：dep 已脏时 read() 调用次数严格为 0！
    let dirty_dep = AtomicDepSource::new();
    let stale_tok = dirty_dep.token();
    dirty_dep.bump();
    let read_called = Rc::new(AtomicBool::new(false));
    let read_c = Rc::clone(&read_called);
    assert_eq!(
        interp.eval(c.track(stale_tok, move || {
            read_c.store(true, Ordering::SeqCst);
            123
        })),
        IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled))
    );
    assert!(!read_called.load(Ordering::SeqCst), "dep 已脏时 track 绝不可调用 read()");

    // (L-Ifte) 值域 Option 分流 + 下游不回溯（伪定律反证）
    assert_eq!(
        interp.eval(c.or_else(c.pure::<Option<i32>>(None), || c.pure(99))),
        IncSignal::Ready(99)
    );
    let fb_hit = Rc::new(AtomicBool::new(false));
    let fb_hit_c = Rc::clone(&fb_hit);
    assert_eq!(
        interp.eval(c.ifte(
            c.pure(Some(1i32)),
            |_| c.pure::<Option<i32>>(None),
            move || {
                fb_hit_c.store(true, Ordering::SeqCst);
                c.pure(Some(99))
            }
        )),
        IncSignal::Ready(None)
    );
    assert!(!fb_hit.load(Ordering::SeqCst), "on_some 内部产出 None 严禁回溯 on_none");

    // (L-Memo #4) 运行期环检测
    let mut cycle_slot: IncSlot<i32, AtomicDepToken, i32> = IncSlot::new();
    assert!(cycle_slot.test_enter_blackhole(interp.rev_lease()).is_ok());
    let cyc_res = interp.eval(c.memo(&mut cycle_slot, |v| Some(*v), || c.pure(1)));
    assert_eq!(
        cyc_res,
        IncSignal::Abort(IncAbort::Backend(IncError::CycleDetected))
    );
    cycle_slot.test_leave_blackhole();

    // ★ FastPathOnlyInterp 特化 ifte：快路径返 None 时拒绝进慢路径，外层 memo 自动走旧缓存 SWR！
    let mut swr_slot: IncSlot<u32, AtomicDepToken, u32> = IncSlot::new();
    let d = AtomicDepSource::new();
    let _ = interp.eval(c.memo(&mut swr_slot, |v| Some(*v), || {
        c.track(d.token(), || 55u32)
    }));
    d.bump();
    let slow_entered = Arc::new(AtomicBool::new(false));
    let slow_ref = Arc::clone(&slow_entered);
    let mut flight = FlightScope::new();
    let mut fast_only = FastPathOnlyInterp::<AtomicDepToken, TestEffect, IncError, ManualClock>::new(
        fresh_lease(),
        Arc::new(InlineChunkExecutor),
        &mut flight,
        Arc::new(ManualClock::new(0)),
        None,
    );
    let cf = fast_only.dsl();
    let tok = d.token();
    let swr_res = fast_only.eval(cf.memo(&mut swr_slot, |v| Some(*v), move || {
        cf.ifte(
            cf.track(tok, || None::<u32>),
            move |x| cf.pure(x),
            move || {
                slow_ref.store(true, Ordering::SeqCst);
                cf.pure(999u32)
            },
        )
    }));
    assert!(!slow_entered.load(Ordering::SeqCst), "FastPathOnly 绝不可进入慢路径");
    assert_eq!(
        swr_res,
        IncSignal::Degraded {
            value: Some(MemoVal {
                value: 55,
                changed: false,
                epoch: 1
            }),
            in_flight: false
        }
    );
}

#[test]
fn meta_law_strategy_confluence_across_all_four_executors() {
    fn sample_program<'a, S>(
        c: S,
        slot: &'a mut IncSlot<u32, AtomicDepToken, u32>,
        dep: AtomicDepToken,
        hooks: Arc<RopeHooks>,
    ) -> Expr<'a, S::ReprF, (u32, u32)>
    where
        S: ReflectAlgebra<Dep = AtomicDepToken, Effect = TestEffect, Error = IncError> + 'a,
        S::ReprF: 'a,
    {
        let left = c.map(
            c.memo(slot, |v| Some(*v), move || c.track(dep, || 10u32)),
            |mv| mv.value,
        );
        let right = c.map(
            c.ifte(
                c.pure::<Option<RopeView>>(None),
                move |fast| c.pure(fast),
                move || {
                    rope_viewport_expr(
                        c,
                        RopeView::new_unmeasured(2, hooks),
                        ROPE_WORK_TAG,
                        ViewportDemand::new(0, 2),
                    )
                },
            ),
            |rope| rope.summary().height,
        );
        c.join(left, right)
    }

    let dep = AtomicDepSource::new();
    let exec = Arc::new(InlineChunkExecutor);
    let clock = Arc::new(ManualClock::new(0));

    let mut s1 = IncSlot::new();
    let mut p1 = Pull::new(fresh_lease());
    let cp1 = p1.dsl();
    let out_pull = p1.eval(sample_program(
        cp1,
        &mut s1,
        dep.token(),
        Arc::new(RopeHooks::default()),
    ));

    let mut s2 = IncSlot::new();
    let mut f2 = FlightScope::new();
    let mut imm = ImmediateInterp::<AtomicDepToken, TestEffect, IncError, ManualClock>::new(
        fresh_lease(),
        exec.clone(),
        &mut f2,
        clock.clone(),
        None,
    );
    let c_imm = imm.dsl();
    let out_imm = imm.eval(sample_program(
        c_imm,
        &mut s2,
        dep.token(),
        Arc::new(RopeHooks::default()),
    ));

    let mut s3 = IncSlot::new();
    let mut f3 = FlightScope::new();
    let mut bud = BudgetedFrameInterp::<AtomicDepToken, TestEffect, IncError, ManualClock>::new(
        fresh_lease(),
        100,
        exec.clone(),
        &mut f3,
        clock.clone(),
        None,
    );
    let c_bud = bud.dsl();
    let out_bud = bud.eval(sample_program(
        c_bud,
        &mut s3,
        dep.token(),
        Arc::new(RopeHooks::default()),
    ));

    let mut s4 = IncSlot::new();
    let mut f4 = FlightScope::new();
    let input_flag = Arc::new(AtomicBool::new(false));
    let mut bg = CoalescedBgInterp::<AtomicDepToken, TestEffect, IncError, ManualClock>::new(
        fresh_lease(),
        Some(100),
        input_flag,
        exec,
        &mut f4,
        clock,
        None,
    );
    let c_bg = bg.dsl();
    let out_bg = bg.eval(sample_program(
        c_bg,
        &mut s4,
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
    let exec = ManualExecutor::new();
    let input_preempt = Arc::new(AtomicBool::new(false));
    let hooks_big = Arc::new(RopeHooks::default());
    let hooks_small = Arc::new(RopeHooks::default());
    let mut flight = FlightScope::new();

    struct PreemptAfterTicksClock {
        now: AtomicU64,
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
            let _ = self.exec.run_one();
            if tick == 4 {
                self.input_preempt.store(true, Ordering::Release);
            }
            WaitStatus::Woke
        }
    }

    let step_clock = Arc::new(PreemptAfterTicksClock {
        now: AtomicU64::new(0),
        exec: Arc::clone(&exec),
        input_preempt: Arc::clone(&input_preempt),
    });

    let mut bg = CoalescedBgInterp::<
        AtomicDepToken,
        TestEffect,
        IncError,
        PreemptAfterTicksClock,
    >::new(
        fresh_lease(),
        None,
        Arc::clone(&input_preempt),
        exec.clone(),
        &mut flight,
        step_clock,
        None,
    );
    let c = bg.dsl();

    let sig = bg.eval(c.join(
        rope_viewport_expr(
            c,
            RopeView::new_unmeasured(6, Arc::clone(&hooks_big)),
            301,
            ViewportDemand::new(0, 6),
        ),
        rope_viewport_expr(
            c,
            RopeView::new_unmeasured(2, Arc::clone(&hooks_small)),
            302,
            ViewportDemand::new(0, 2),
        ),
    ));

    assert_eq!(sig, IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled)));
    assert_eq!(flight.in_flight_count(), 0);
    let small_done = hooks_small.count(0) + hooks_small.count(1);
    assert_eq!(
        small_done, 2,
        "2 块小视图必须在 ≤ 4 量子内完成（实测 small_done={small_done}），证实 join 按量子公平防队头阻塞"
    );
    assert!(
        hooks_big.count(4) + hooks_big.count(5) == 0,
        "被抢占后大视图未轮到的尾部块绝不提前派发执行"
    );
    let _ = exec.run_all();
}

#[test]
fn e2e_window_manager_three_buckets_flight_scope_and_raii_cleanup() {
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
        flight: FlightScope,
    }
    impl StaleRootDroppable for WindowIncState {
        fn drop_stale_gc_roots(&mut self) -> usize {
            usize::from(self.body_slot.drop_value_keep_cutoff_if_stale())
        }
    }

    let mut mgr: IncrementalWindowManager<u32, u32, u32, FrameIncState, BufferIncState, WindowIncState> =
        IncrementalWindowManager::new();
    mgr.insert_frame(1, FrameIncState { face_slot: IncSlot::new() });
    mgr.insert_buffer(10, BufferIncState { syntax_slot: IncSlot::new() });
    mgr.insert_window(
        100,
        WindowIncState {
            body_slot: IncSlot::new(),
            flight: FlightScope::new(),
        },
    );
    mgr.insert_window(
        101,
        WindowIncState {
            body_slot: IncSlot::new(),
            flight: FlightScope::new(),
        },
    );

    let face_dep = AtomicDepSource::new();
    let buf_dep = AtomicDepSource::new();

    // 1. 共享 Frame / Buffer 桶求值
    let rev1 = mgr.advance_rev();
    let mut pull = Pull::new(rev1);
    let cp = pull.dsl();
    let face_mv = match pull.eval(cp.memo(
        &mut mgr.frame_mut(&1).unwrap().face_slot,
        |s| Some(s.len() as u128),
        || cp.track(face_dep.token(), || Arc::new("dark-theme".to_owned())),
    )) {
        IncSignal::Ready(mv) => mv,
        other => panic!("unexpected: {other:?}"),
    };
    let syn_mv = match pull.eval(cp.memo(
        &mut mgr.buffer_mut(&10).unwrap().syntax_slot,
        |s| Some(s.len() as u64),
        || cp.track(buf_dep.token(), || Arc::new("rust-ast".to_owned())),
    )) {
        IncSignal::Ready(mv) => mv,
        other => panic!("unexpected: {other:?}"),
    };
    assert_eq!(face_mv.epoch, 1);
    assert_eq!(syn_mv.epoch, 1);

    // 2. 窗口 100 停泊后台块并测试 remove_window RAII 自动取消 FlightScope！
    let exec = ManualExecutor::new();
    let clock = Arc::new(ManualClock::new(0));
    let hooks_a = Arc::new(RopeHooks::default());
    let rev2 = mgr.advance_rev();
    {
        let w100 = mgr.window_mut(&100).unwrap();
        let mut bud = BudgetedFrameInterp::<AtomicDepToken, TestEffect, IncError, ManualClock>::new(
            rev2,
            10,
            exec.clone(),
            &mut w100.flight,
            clock,
            None,
        );
        let c_bud = bud.dsl();
        let sig = bud.eval(rope_viewport_expr(
            c_bud,
            RopeView::new_unmeasured(2, Arc::clone(&hooks_a)),
            ROPE_WORK_TAG,
            ViewportDemand::new(0, 1),
        ));
        assert!(matches!(sig, IncSignal::Degraded { in_flight: true, .. }));
    }
    assert_eq!(exec.pending_len(), 1);

    // 3. 关窗 remove_window(100) -> FlightScope::drop 自动取消在途作业；GC 弃根保留 cutoff_key！
    let removed = mgr.remove_window(&100);
    assert!(removed.is_some());
    drop(removed);
    face_dep.bump();
    assert_eq!(mgr.drop_stale_gc_roots(), 1);
    assert!(mgr.frame_mut(&1).unwrap().face_slot.peek_value().is_none());
    assert!(mgr.frame_mut(&1).unwrap().face_slot.peek_cutoff_key().is_some());

    // 排空执行器时，窗口 100 已取消的块在入口立刻短路，不执行实际计算！
    assert_eq!(exec.run_all(), 1);
    assert_eq!(hooks_a.count(0), 0);
    assert_eq!(hooks_a.cancelled_in_worker.load(Ordering::SeqCst), 1);
}

#[test]
fn same_rev_dep_invalidation_recomputes_instead_of_returning_stale_cancelled() {
    let dep_src = AtomicDepSource::new();
    let mut slot: IncSlot<u32, AtomicDepToken, u32> = IncSlot::new();
    let mut clock = RevClock::new();
    let rev = clock.advance();

    // 1. 同 rev 首次求值并提交
    let mut pull1 = Pull::new(rev.clone());
    let c1 = pull1.dsl();
    let d1 = dep_src.token();
    let sig1 = pull1.eval(c1.memo(&mut slot, |v| Some(*v), move || {
        c1.map(c1.depend(d1), |()| 10u32)
    }));
    assert!(matches!(sig1, IncSignal::Ready(ref m) if m.value == 10 && m.changed));

    // 2. 同一 StabilizeRev 内上游依赖发生 bump（模拟同帧多窗先后拍到同一 Buffer 的不同 LSN）
    dep_src.bump();

    // try_green(rev) 绝不可因 verified_rev == rev 而无视已失效的 DepToken 返回旧缓存！
    assert!(
        slot.try_green().is_none(),
        "依赖已失效时，即使 verified_rev == rev，try_green 也必须未命中"
    );

    // 3. 同一 rev 下再次用 PullDemandInterp 求值必须干净重算返回 Ready(20)，绝不可报 Cancelled！
    let mut pull2 = Pull::new(rev.clone());
    let c2 = pull2.dsl();
    let d2 = dep_src.token();
    let sig2 = pull2.eval(c2.memo(&mut slot, |v| Some(*v), move || {
        c2.map(c2.depend(d2), |()| 20u32)
    }));
    assert!(
        matches!(sig2, IncSignal::Ready(ref m) if m.value == 20 && m.changed),
        "同 rev 依赖失效后 PullDemandInterp 应重算返回 Ready(20)，实际: {sig2:?}"
    );

    // 4. 同一 rev 下再次 bump 并经 ImmediateInterp（CmlStrategyInterp）求值，同样必须重算返回 Ready(30)
    dep_src.bump();
    let exec = ManualExecutor::new();
    let mut flight = FlightScope::new();
    let clock = Arc::new(ManualClock::new(0));
    let mut imm = ImmediateInterp::<AtomicDepToken, TestEffect, IncError, ManualClock>::new(
        rev.clone(),
        exec,
        &mut flight,
        clock,
        None,
    );
    let c3 = imm.dsl();
    let d3 = dep_src.token();
    let sig3 = imm.eval(c3.memo(&mut slot, |v| Some(*v), move || {
        c3.map(c3.depend(d3), |()| 30u32)
    }));
    assert!(
        matches!(sig3, IncSignal::Ready(ref m) if m.value == 30 && m.changed),
        "同 rev 依赖失效后 ImmediateInterp 应重算返回 Ready(30)，实际: {sig3:?}"
    );
}


#[test]
fn rev_clock_advance_auto_invalidates_old_lease_blackhole_and_aborts_stale_commit() {
    let mut rev_clock = RevClock::new();
    let lease1 = rev_clock.advance();
    assert!(lease1.is_live());

    // 1. 在 lease1 上开启 ForceGuard（进入 Blackhole）并验证同轮次重入直接报 Cycle
    let dep = AtomicDepSource::new();
    let mut slot: IncSlot<u32, AtomicDepToken, u32> = IncSlot::new();
    let _ = slot.force_sync(dep.token(), |v| Some(*v), || 100u32);
    dep.bump();

    // 模拟外部 Blackhole：同 lease1 活跃时 begin_force 必报 Cycle
    assert!(slot.test_enter_blackhole(&lease1).is_ok());
    assert!(matches!(slot.begin_force(&lease1), ForceEntry::Cycle));

    // 2. 推进 RevClock -> 旧 lease1 自动失效，旧 Blackhole 自动解封且不丢 previous！
    let lease2 = rev_clock.advance();
    assert!(!lease1.is_live(), "推进 RevClock 后旧 RevLease 必须自动失效");
    assert!(lease2.is_live());

    // 持旧 lease1 的解释器立即被短路中止（Abort(Preempted(Cancelled))）
    let mut stale_pull = Pull::new(lease1.clone());
    let cs = stale_pull.dsl();
    assert_eq!(
        stale_pull.eval(cs.pure(1u32)),
        IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled))
    );

    // 持新 lease2 调用 begin_force：自动接管已失效 Blackhole 并保全原 previous（100）
    let ForceEntry::Force(guard2) = slot.begin_force(&lease2) else {
        panic!("旧 lease1 失效后，新 lease2 必须自动接管而非永久 Cycle");
    };
    assert_eq!(guard2.peek_previous_value(), Some(&100));

    // 3. 若在持有 guard2 期间时钟再次推进，try_commit 必须自动拒交并无损还原 previous！
    let lease3 = rev_clock.advance();
    assert!(!lease2.is_live());
    let mut deps = smallvec::SmallVec::new();
    deps.push(dep.token());
    assert!(guard2.try_commit(deps, 200u32, Some(200)).is_err());
    // Drop 自动零拷贝还原了旧值 100 与旧 cutoff_key 100！
    assert_eq!(slot.peek_value(), Some(&100));
    assert_eq!(slot.peek_cutoff_key(), Some(&100));

    // 4. 在最新 lease3 下可干净提交新值并触发 Early Cutoff（100 == 100 不推 epoch）
    let mut pull3 = Pull::new(lease3);
    let c3 = pull3.dsl();
    let tok = dep.token();
    let sig = pull3.eval(c3.memo(&mut slot, |v| Some(*v), move || {
        c3.map(c3.depend(tok), |()| 100u32)
    }));
    assert!(matches!(sig, IncSignal::Ready(ref m) if m.value == 100 && !m.changed && m.epoch == 1));
}

#[test]
fn force_guard_drop_restores_previous_swr_value_and_cutoff_key_zero_leak() {
    let mut rev_clock = RevClock::new();
    let lease = rev_clock.advance();
    let dep = AtomicDepSource::new();
    let mut slot: IncSlot<u64, AtomicDepToken, u64> = IncSlot::new();

    // 初次同步 force 提交 777
    let (m0, recomputed0) = slot.force_sync(dep.token(), |v| Some(*v), || 777u64);
    assert!(recomputed0 && m0.changed && m0.value == 777 && m0.epoch == 1);
    // 再次调用应命中 Green，零重算
    let (m1, recomputed1) = slot.force_sync(dep.token(), |v| Some(*v), || 999u64);
    assert!(!recomputed1 && !m1.changed && m1.value == 777 && m1.epoch == 1);

    // 标脏后进入 Forcing，中途不调 commit/abort 直接 Drop ForceGuard（模拟早退或 unwind）
    dep.bump();
    {
        let ForceEntry::Force(guard) = slot.begin_force(&lease) else {
            panic!("预期进入 Force 态");
        };
        assert_eq!(guard.peek_previous_value(), Some(&777));
        // 直接离开作用域触发 Drop
    }

    // Drop 后绝不残留 Blackhole：再次用同一 lease 可立即重新进入，且旧值 777 与 cutoff_key 完整保留！
    assert_eq!(slot.peek_value(), Some(&777));
    assert_eq!(slot.peek_cutoff_key(), Some(&777));
    let ForceEntry::Force(guard2) = slot.begin_force(&lease) else {
        panic!("ForceGuard Drop 必须自动退出 Blackhole，绝不残留 Cycle");
    };
    let (swr, epoch) = guard2.degrade();
    assert_eq!(swr, Some(777));
    assert_eq!(epoch, 1);

    // Rank-2 generativity advance_with 签发独立名义能力 RevCap<'id>
    let rev_raw = rev_clock.advance_with(|cap| {
        assert!(cap.is_live());
        let _l = cap.lease();
        cap.rev_id().raw()
    });
    assert!(rev_raw > 0);
}

#[test]
fn mlmod_endo_functor_compose_and_rev_cap_generative_fresh_isolation() {
    // 1. 定义保持全部 sharing 约束的 0 字节 EndoFunctor 并用 Compose 复合，直接无损混拼并喂给 PullDemandInterp::eval
    module! {
        module IdentityReflect(inner: S: ReflectAlgebra) as IdReflector :> ReflectAlgebra with ..S {
            include inner;
        }
    }

    assert_eq!(core::mem::size_of::<IdReflector>(), 0);
    assert_eq!(core::mem::size_of::<Compose<IdReflector, IdReflector>>(), 0);

    let mut rev_clock = RevClock::new();
    let mut pull = Pull::new(rev_clock.advance());
    let base_mod = pull.dsl();
    let pipe = Compose(IdReflector, IdReflector);
    let wrapped = pipe.apply_endo(base_mod);

    // 因为 EndoFunctor 保持 ReprF = PullModReprFamily，wrapped 与 base_mod 的 Expr 零转换互通
    let mixed = wrapped.map(wrapped.join(base_mod.pure(19u32), wrapped.pure(23u32)), |(a, b)| a + b);
    assert_eq!(pull.eval(mixed), IncSignal::Ready(42));

    // 2. 用统一后的 RevClock::advance_with 铸造 RevCap<'id>，直接驱动 ReflectAlgebraFreshen::new(cap.brand())
    let out = rev_clock.advance_with(|cap| {
        let mut pull_in_rev = Pull::new(cap.lease());
        let freshen = ReflectAlgebraFreshen::new(cap.brand());
        assert_eq!(core::mem::size_of_val(&freshen), 0);

        let fresh_mod = freshen.apply(pull_in_rev.dsl());
        assert_eq!(core::mem::size_of_val(&fresh_mod), 0);

        // #[generative(Repr)] 保留 PendingF = NeverFamily（Infallible 编译期证伪），仅品牌化 ReprF
        let branded_expr = fresh_mod.reflect(
            fresh_mod.map(fresh_mod.pure(21u32), |x| x * 2),
            |v| fresh_mod.pure(v),
            |never: core::convert::Infallible| match never {},
        );
        // 用本轮次不可伪造品牌拆封后直接送入 PullDemandInterp::eval
        let raw_expr = Expr::from_repr(branded_expr.into_repr().into_inner(cap.brand()));
        pull_in_rev.eval(raw_expr)
    });
    assert_eq!(out, IncSignal::Ready(42));
}
