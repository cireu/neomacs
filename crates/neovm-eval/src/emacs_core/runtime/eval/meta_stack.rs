//! Meta-Continuation 控制栈、统一 `ContinuationBarrier` 与显式栈回写控制流协议。
//!
//! 职责：
//! 1. 管理与执行帧栈分离的 [`MetaStack`]（[`MetaFrame::Prompt`] 与 [`MetaFrame::Barrier`]）；
//! 2. 定义全 VM 化与 Subr 显式栈回写的统一控制流代数类型 [`Trap`]、[`VmResult`] 与 [`StepControl`]；
//! 3. 严格区分：
//!    - **`suspend`（非破坏性摘栈）**：受 [`MetaFrame::Barrier`] 阻拦，swap-out 动态绑定但跳过 `UnwindProtect`；
//!    - **`abort`（销毁退栈）**：允许穿透 [`MetaFrame::Barrier`]，并触发沿途 `UnwindProtect`。

use neovm_value::error::Flow;
use neovm_value::value::Value;
use std::convert::Infallible;

/// 触发离开当前 VM 执行栈的效应代数（冷路径装箱）。
#[derive(Debug)]
pub enum VmEffect {
    /// 非破坏性摘栈挂起到目标 `tag` 的最近 `Prompt`。
    SuspendToPrompt {
        tag: Value,
        args: Vec<Value>,
    },
    /// 单向销毁退栈到目标 `tag` 的最近 `Prompt`（触发沿途 `unwind-protect`）。
    AbortToPrompt {
        tag: Value,
        args: Vec<Value>,
    },
}

/// 区分“非局部异常退栈（零堆分配）”与“可挂起效应控制流（冷路径装箱）”的统一陷阱类型。
#[derive(Debug)]
pub enum Trap<E = Infallible> {
    /// Lisp 异常信号 / `throw` / `kill-emacs`（底层为单字 tagged `Flow`，零额外堆分配）。
    Flow(Flow),
    /// 控制流挂起或外部调度效应。当 `E = Infallible` 时该分支在编译期彻底消除。
    Perform(Box<E>),
}

impl<E> From<Flow> for Trap<E> {
    #[inline]
    fn from(flow: Flow) -> Self {
        Self::Flow(flow)
    }
}

/// 带编译期能力证明的求值结果：
/// - `VmResult<Infallible>` 静态证明纯 Leaf（绝不挂起、绝不重入）；
/// - `VmResult<VmEffect>` 允许尾位置发起挂起或退栈效应。
pub type VmResult<E = Infallible> = Result<Value, Trap<E>>;

/// 显式栈回写（In-place Stack Return）约定下的 VM 步进控制指令。
///
/// 调用前栈顶布局为 `[... | callee (result_slot) | arg_0 | ... | arg_{n-1}]`。
#[derive(Debug)]
pub enum StepControl {
    /// 被调方已将返回值写入 `bc_buf[result_slot]` 并收缩栈顶至 `result_slot + 1`，
    /// VM Trampoline 直接推进调用方下一条字节码指令。
    Returned,
    /// 被调方未直接返回标量结果，而是向迭代帧栈压入了新帧（或原地替换为尾调用帧），
    /// VM Trampoline 在单层 Rust 循环内无缝接管，零原生递归栈增长。
    PushedFrame,
    /// 挂起或退栈到目标 Prompt / 顶层 Scheduler。
    Perform(Box<VmEffect>),
    /// 发生 Lisp 异常信号或 `throw`。
    Flow(Flow),
}

/// 建立 `MetaFrame::Barrier` 的具体来源，用于诊断与错误信息报告。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierReason {
    /// 外部 C 动态模块（`emacs-module` `env->funcall`）原生栈边界。
    DynamicModule,
    /// 显示引擎安全回调（`dsafe_call` / redisplay 保护求值）边界。
    DisplaySafe,
    /// Lisp 用户代码显式调用 `(neovm-call-with-continuation-barrier thunk)`。
    UserExplicit,
    /// 尚未平铺为显式 VM 帧的传统 Rust 重入回调边界。
    LegacyNativeReentry,
}

impl BarrierReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DynamicModule => "dynamic-module",
            Self::DisplaySafe => "redisplay-safe-call",
            Self::UserExplicit => "continuation-barrier",
            Self::LegacyNativeReentry => "native-reentry",
        }
    }
}

/// 定界 Prompt 在各运行时栈上的坐标快照。
#[derive(Clone, Copy, Debug)]
pub struct PromptMark {
    /// 定界标签（`Value::NIL` 表示全局默认 Prompt Tag；否则按 `eq` 身份匹配）。
    pub tag: Value,
    /// 截获 `abort` 或 `suspend` 后的处理函数（`Value::NIL` 表示使用默认处理策略）。
    pub handler: Value,
    /// 进入 Prompt 时存入 `parent_segments` 的父段下标。
    pub bc_depth: usize,
    /// 进入 Prompt 时的 VM 迭代调用帧深度。
    pub frame_depth: usize,
    /// 进入 Prompt 时的 `specpdl` 深度。
    pub specpdl_depth: usize,
    /// 进入 Prompt 时的 `condition_stack` 深度。
    pub cond_depth: usize,
    /// 所属迭代 VM `run_loop` 实例 ID（防止非法跨越中间原生 Rust 帧挂起）。
    pub driver_id: u64,
}

/// 跨控制流边界的 Prompt 传递载荷（通过不可伪造私有 `transfer_sentinel` 路由，绝不与用户 `catch` 碰撞）。
#[derive(Debug)]
pub(crate) enum PromptTransfer {
    /// `(neovm-abort-to-prompt TAG &rest VALS)` 单向销毁退栈。
    Abort {
        tag: Value,
        values: Vec<Value>,
    },
    /// `(neovm-suspend-to-prompt TAG &rest VALS)` 1-shot 非破坏性摘栈。
    Suspend {
        tag: Value,
        continuation: Value,
        values: Vec<Value>,
    },
}

/// Meta-Continuation 控制栈帧。
#[derive(Clone, Copy, Debug)]
pub enum MetaFrame {
    Prompt(PromptMark),
    Barrier(BarrierReason),
}

/// 面向 `suspend`（及 `neovm-prompt-available-p`）的 Prompt 查找结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuspendPromptLookup {
    Found {
        meta_index: usize,
    },
    BlockedByBarrier(BarrierReason),
    NotFound,
}

/// 按 `Prompt` 物理分段的 0 基独立执行栈段（Zero-Copy 1-Shot Delimited Continuation 载体）。
///
/// 当某一段处于最内层活跃态时，其 `bc_buf` 与 `cond_frames` 通过 `std::mem::swap` 24B 胖指针头
/// 直接驻留在 `Context.bc_buf` 与 `Context.condition_stack` 上（双层 JIT 与字节码 VM 热路径零间接寻址、零偏移变动）；
/// 进入子 `Prompt`、触发 `neovm-suspend-to-prompt` 或 `neovm-call-in-continuation` 时，
/// 仅 $O(1)$ 交换 `Vec` 胖指针头完成拆链与挂链——**0 字节栈内存拷贝，0 次帧槽与 `ResumeTarget` 重定位**。
#[derive(Debug, Default)]
pub struct StackSegment {
    pub bc_buf: Vec<Value>,
    pub cond_frames: Vec<super::ConditionFrame>,
}

impl StackSegment {
    pub fn with_default_capacity() -> Self {
        Self {
            bc_buf: Vec::with_capacity(64),
            cond_frames: Vec::new(),
        }
    }

    #[inline]
    pub fn clear_keep_capacity(&mut self) {
        self.bc_buf.clear();
        self.cond_frames.clear();
    }

    #[inline]
    pub fn backing_bytes(&self) -> usize {
        self.bc_buf.capacity() * std::mem::size_of::<Value>()
            + self.cond_frames.capacity() * std::mem::size_of::<super::ConditionFrame>()
    }

    pub fn trace_roots(&self, visit: &mut dyn FnMut(Value)) {
        for &v in &self.bc_buf {
            visit(v);
        }
        for frame in &self.cond_frames {
            match frame {
                super::ConditionFrame::Catch { tag, .. } => visit(*tag),
                super::ConditionFrame::ConditionCase { conditions, .. } => visit(*conditions),
                super::ConditionFrame::HandlerBind {
                    conditions,
                    handler,
                    ..
                } => {
                    visit(*conditions);
                    visit(*handler);
                }
                super::ConditionFrame::SkipConditions { .. } => {}
            }
        }
    }
}

/// 空闲 `StackSegment` 容量复用池，避免高频 `call-with-prompt` / `yield` 触发 `malloc/free` 抖动。
#[derive(Debug, Default)]
pub struct SegmentPool {
    free: Vec<StackSegment>,
}

impl SegmentPool {
    const MAX_CACHED: usize = 32;

    #[inline]
    pub const fn new() -> Self {
        Self { free: Vec::new() }
    }

    #[inline]
    pub fn acquire(&mut self) -> StackSegment {
        self.free
            .pop()
            .unwrap_or_else(StackSegment::with_default_capacity)
    }

    #[inline]
    pub fn recycle(&mut self, mut seg: StackSegment) {
        seg.clear_keep_capacity();
        if self.free.len() < Self::MAX_CACHED {
            self.free.push(seg);
        }
    }
}

/// 被 1-shot `ContinuationPayload` 独占持有的挂起 `StackSegment` 链（顺序：从目标 Prompt 子段到最内层活跃热段）。
#[derive(Debug)]
pub struct CapturedSegmentChain {
    /// 非空段序列；最后一个元素对应挂起瞬间的最内层热段。
    pub segments: Vec<StackSegment>,
    /// 间嵌于该段链内部的子 `PromptMark` 记录（跨越嵌套 Prompt 捕获时一并迁移）。
    pub inner_prompts: Vec<PromptMark>,
}

impl neovm_value::heap_types::continuation::ContinuationTraceable for CapturedSegmentChain {
    fn visit_children(&self, visitor: &mut dyn FnMut(Value)) {
        for seg in &self.segments {
            seg.trace_roots(visitor);
        }
        for mark in &self.inner_prompts {
            visitor(mark.tag);
            visitor(mark.handler);
        }
    }

    fn backing_bytes(&self) -> usize {
        self.segments.iter().map(StackSegment::backing_bytes).sum::<usize>()
            + self.inner_prompts.capacity() * std::mem::size_of::<PromptMark>()
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

/// 与执行值栈分离的 Meta-Continuation 控制栈（同时托管父级 `StackSegment` 链与 `SegmentPool`）。
#[derive(Debug, Default)]
pub struct MetaStack {
    frames: Vec<MetaFrame>,
    parent_segments: Vec<StackSegment>,
    pool: SegmentPool,
    /// 词法私有、Lisp 侧不可获取的控制流转移哨兵（确保 `abort`/`suspend` 永不被用户 `catch` 截胡）。
    transfer_sentinel: Option<Value>,
    /// 词法私有、供 `neovm-call-in-continuation` 挂链使用的内部段边界哨兵。
    graft_sentinel: Option<Value>,
    /// 正在向上传播的 `Abort` / `Suspend` 载荷。
    pending_transfer: Option<PromptTransfer>,
    /// 单调递增的迭代 VM driver ID 计数器与活跃 driver 栈。
    next_driver_id: u64,
    active_drivers: Vec<u64>,
}

impl MetaStack {
    #[inline]
    pub const fn new() -> Self {
        Self {
            frames: Vec::new(),
            parent_segments: Vec::new(),
            pool: SegmentPool::new(),
            transfer_sentinel: None,
            graft_sentinel: None,
            pending_transfer: None,
            next_driver_id: 0,
            active_drivers: Vec::new(),
        }
    }

    /// 懒分配不可伪造的私有 `PromptTag` 转移哨兵。
    pub(crate) fn transfer_sentinel(&mut self) -> Value {
        if let Some(s) = self.transfer_sentinel {
            return s;
        }
        let s = Value::make_prompt_tag(Value::NIL);
        self.transfer_sentinel = Some(s);
        s
    }

    /// 懒分配供挂链段边界使用的不可伪造私有 `PromptTag`。
    pub(crate) fn graft_sentinel(&mut self) -> Value {
        if let Some(s) = self.graft_sentinel {
            return s;
        }
        let s = Value::make_prompt_tag(Value::NIL);
        self.graft_sentinel = Some(s);
        s
    }

    #[inline]
    pub(crate) fn has_pending_suspend_transfer(&self) -> bool {
        matches!(self.pending_transfer, Some(PromptTransfer::Suspend { .. }))
    }

    #[inline]
    pub(crate) fn is_transfer_sentinel(&self, tag: Value) -> bool {
        self.transfer_sentinel
            .is_some_and(|s| s.bits() == tag.bits())
    }

    pub(crate) fn set_pending_transfer(&mut self, transfer: PromptTransfer) {
        self.pending_transfer = Some(transfer);
    }

    pub(crate) fn take_matching_transfer(&mut self, expected_tag: Value) -> Option<PromptTransfer> {
        let matches = match &self.pending_transfer {
            Some(PromptTransfer::Abort { tag, .. })
            | Some(PromptTransfer::Suspend { tag, .. }) => Self::tags_match(*tag, expected_tag),
            None => false,
        };
        if matches {
            self.pending_transfer.take()
        } else {
            None
        }
    }

    pub(crate) fn allocate_driver_id(&mut self) -> u64 {
        self.next_driver_id = self.next_driver_id.wrapping_add(1).max(1);
        self.next_driver_id
    }

    pub(crate) fn push_active_driver(&mut self, id: u64) {
        self.active_drivers.push(id);
    }

    pub(crate) fn pop_active_driver(&mut self) {
        let _ = self.active_drivers.pop();
    }

    #[inline]
    pub(crate) fn current_driver_id(&self) -> Option<u64> {
        self.active_drivers.last().copied()
    }

    pub(crate) fn set_prompt_driver_id(&mut self, meta_index: usize, driver_id: u64) {
        if let Some(MetaFrame::Prompt(mark)) = self.frames.get_mut(meta_index) {
            mark.driver_id = driver_id;
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    #[inline]
    pub fn frames(&self) -> &[MetaFrame] {
        &self.frames
    }

    #[inline]
    pub fn parent_segment_count(&self) -> usize {
        self.parent_segments.len()
    }

    /// 压入一道统一的 `ContinuationBarrier`，返回压入前的栈深供 RAII 恢复。
    #[inline]
    pub fn push_barrier(&mut self, reason: BarrierReason) -> usize {
        let saved = self.frames.len();
        self.frames.push(MetaFrame::Barrier(reason));
        saved
    }

    /// 压入一个定界 `PromptMark`，返回压入前的栈深。
    #[inline]
    pub fn push_prompt(&mut self, mark: PromptMark) -> usize {
        let saved = self.frames.len();
        self.frames.push(MetaFrame::Prompt(mark));
        saved
    }

    /// 恢复 `MetaStack` 控制帧至指定深度。
    #[inline]
    pub fn truncate(&mut self, depth: usize) {
        self.frames.truncate(depth);
    }

    /// 读取指定下标处的 `PromptMark`。
    #[inline]
    pub fn prompt_at(&self, index: usize) -> Option<PromptMark> {
        match self.frames.get(index) {
            Some(MetaFrame::Prompt(mark)) => Some(*mark),
            _ => None,
        }
    }

    /// 判断两个 Prompt Tag 是否按 `eq` 语义匹配。
    #[inline]
    pub fn tags_match(a: Value, b: Value) -> bool {
        a.bits() == b.bits()
    }

    /// 为 `neovm-suspend-to-prompt` 与 `neovm-prompt-available-p` 从栈顶向下查找最近匹配的 `Prompt`。
    ///
    /// 若在命中匹配 `Prompt` 之前先遇到任何 [`MetaFrame::Barrier`]，立即返回 [`SuspendPromptLookup::BlockedByBarrier`]。
    pub fn lookup_for_suspend(&self, tag: Value) -> SuspendPromptLookup {
        let mut first_barrier: Option<BarrierReason> = None;
        for (idx, frame) in self.frames.iter().enumerate().rev() {
            match frame {
                MetaFrame::Barrier(reason) => {
                    if first_barrier.is_none() {
                        first_barrier = Some(*reason);
                    }
                }
                MetaFrame::Prompt(mark) => {
                    if Self::tags_match(mark.tag, tag) {
                        return match first_barrier {
                            Some(reason) => SuspendPromptLookup::BlockedByBarrier(reason),
                            None => SuspendPromptLookup::Found { meta_index: idx },
                        };
                    }
                }
            }
        }
        SuspendPromptLookup::NotFound
    }

    /// 为 `neovm-abort-to-prompt` 从栈顶向下查找最近匹配的 `Prompt`。
    ///
    /// 单向销毁退栈允许穿透 [`MetaFrame::Barrier`]（与 `signal` / `throw` 一致）。
    pub fn lookup_for_abort(&self, tag: Value) -> Option<(usize, PromptMark)> {
        for (idx, frame) in self.frames.iter().enumerate().rev() {
            if let MetaFrame::Prompt(mark) = frame
                && Self::tags_match(mark.tag, tag)
            {
                return Some((idx, *mark));
            }
        }
        None
    }

    /// 精确枚举所有活跃 `PromptMark` 以及挂在底下的父级 `StackSegment` 中的全部 Lisp 根。
    pub fn trace_roots(&self, visit: &mut dyn FnMut(Value)) {
        for frame in &self.frames {
            if let MetaFrame::Prompt(mark) = frame {
                visit(mark.tag);
                visit(mark.handler);
            }
        }
        for seg in &self.parent_segments {
            seg.trace_roots(visit);
        }
        if let Some(s) = self.transfer_sentinel {
            visit(s);
        }
        if let Some(s) = self.graft_sentinel {
            visit(s);
        }
        match &self.pending_transfer {
            Some(PromptTransfer::Abort { tag, values }) => {
                visit(*tag);
                for &v in values {
                    visit(v);
                }
            }
            Some(PromptTransfer::Suspend {
                tag,
                continuation,
                values,
            }) => {
                visit(*tag);
                visit(*continuation);
                for &v in values {
                    visit(v);
                }
            }
            None => {}
        }
    }
}

impl super::Context {
    #[inline]
    pub(crate) fn meta_stack_mut(&mut self) -> &mut MetaStack {
        self.meta_stack.get_or_insert_with(|| Box::new(MetaStack::new()))
    }

    #[inline]
    pub(crate) fn meta_stack_ref(&self) -> Option<&MetaStack> {
        self.meta_stack.as_deref()
    }

    /// 在原生同步边界（C 动态模块、`dsafe_call`、`neovm-call-with-continuation-barrier` 等）安装 RAII 屏障。
    #[inline]
    pub fn with_continuation_barrier<R>(
        &mut self,
        reason: BarrierReason,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        struct Guard(*mut MetaStack, usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                // SAFETY: `Guard` 生命周期严格受限于当前栈帧，`MetaStack` Box 堆地址在 `f` 期间稳定存活。
                unsafe { (*self.0).truncate(self.1) };
            }
        }
        let meta = self.meta_stack_mut();
        let saved = meta.push_barrier(reason);
        let ptr: *mut MetaStack = meta;
        let _guard = Guard(ptr, saved);
        f(self)
    }

    /// 检查给定 `tag` 是否存在可安全挂起（未被任何 [`MetaFrame::Barrier`] 阻断）的 `Prompt`。
    #[inline]
    pub fn is_prompt_available_for_suspend(&self, tag: Value) -> bool {
        matches!(
            self.meta_stack_ref().map(|m| m.lookup_for_suspend(tag)),
            Some(SuspendPromptLookup::Found { .. })
        )
    }

    /// 进入新的 Zero-Copy `Prompt` 独立栈段：
    /// 从 `SegmentPool` 借出空段并通过 24B `Vec` 胖指针头 `std::mem::swap` 将父段存入 `parent_segments`（0 字节栈拷贝）。
    pub fn enter_zero_copy_prompt_segment(&mut self, tag: Value, handler: Value) -> usize {
        let frame_depth = self.bc_frames.len();
        let specpdl_depth = self.specpdl.len();
        let mut fresh = self.meta_stack_mut().pool.acquire();
        std::mem::swap(&mut self.bc_buf, &mut fresh.bc_buf);
        std::mem::swap(&mut self.condition_stack, &mut fresh.cond_frames);
        // 此时 `fresh` 持有父段的原 `Vec` 缓冲区头，而 `self.bc_buf` / `self.condition_stack` 已切换为 0 基新段。
        let meta = self.meta_stack_mut();
        let parent_idx = meta.parent_segments.len();
        meta.parent_segments.push(fresh);
        meta.push_prompt(PromptMark {
            tag,
            handler,
            bc_depth: parent_idx,
            frame_depth,
            specpdl_depth,
            cond_depth: 0,
            driver_id: 0,
        })
    }

    /// 正常退出顶层 Zero-Copy `Prompt` 段：无拷贝换回父段，并将排空的子段归还 `SegmentPool` 复用。
    pub fn leave_zero_copy_prompt_segment(&mut self, expected_meta_index: usize) {
        let mut parent = {
            let meta = self.meta_stack_mut();
            debug_assert_eq!(meta.frames.len(), expected_meta_index + 1);
            meta.frames.pop();
            meta.parent_segments
                .pop()
                .expect("leave_zero_copy_prompt_segment: missing parent segment")
        };
        std::mem::swap(&mut self.bc_buf, &mut parent.bc_buf);
        std::mem::swap(&mut self.condition_stack, &mut parent.cond_frames);
        self.meta_stack_mut().pool.recycle(parent);
    }

    /// Zero-Copy 摘链：将 `[meta_index .. 当前热段]` 之间的所有 `StackSegment` $O(1)$ 移入 [`CapturedSegmentChain`]，
    /// 并恢复目标 `Prompt` 外层的父段至 `self.bc_buf` / `self.condition_stack`（0 字节栈拷贝）。
    pub fn detach_segments_to_prompt(&mut self, meta_index: usize) -> CapturedSegmentChain {
        let (parent_seg_base, mut middle_segments, inner_prompts, mut outer_parent) = {
            let meta = self.meta_stack_mut();
            let mark = meta
                .prompt_at(meta_index)
                .expect("detach_segments_to_prompt: meta_index is not a Prompt");
            let parent_base = mark.bc_depth;
            let mut inner_prompts = Vec::new();
            for frame in meta.frames.drain(meta_index..) {
                if let MetaFrame::Prompt(inner) = frame
                    && !Self::same_prompt_mark(&inner, &mark)
                {
                    inner_prompts.push(inner);
                }
            }
            let mut tail: Vec<StackSegment> = meta.parent_segments.drain(parent_base..).collect();
            let outer = tail.remove(0);
            (parent_base, tail, inner_prompts, outer)
        };
        let _ = parent_seg_base;
        // `outer_parent` 原本持有外层父段的 `Vec` 头；与 `self` 交换后，`outer_parent` 接走了当前最内层热段的 `Vec` 头！
        std::mem::swap(&mut self.bc_buf, &mut outer_parent.bc_buf);
        std::mem::swap(&mut self.condition_stack, &mut outer_parent.cond_frames);
        middle_segments.push(outer_parent);
        CapturedSegmentChain {
            segments: middle_segments,
            inner_prompts,
        }
    }

    /// Zero-Copy 挂链：将线性消费出的 [`CapturedSegmentChain`] $O(1)$ 接回当前上下文顶部（0 字节栈拷贝）。
    /// 返回本次挂链对应的隐式恢复边界 `Prompt` 在 `MetaStack` 中的下标。
    pub fn graft_captured_segments(
        &mut self,
        mut chain: CapturedSegmentChain,
        resume_tag: Value,
    ) -> usize {
        let frame_depth = self.bc_frames.len();
        let specpdl_depth = self.specpdl.len();
        let mut hot = chain
            .segments
            .pop()
            .expect("CapturedSegmentChain must contain at least one hot segment");
        // 交换后：`self.bc_buf` 无拷贝恢复为挂起时的热段缓冲区，而 `hot` 装走了当前调用者段的 `Vec` 头！
        std::mem::swap(&mut self.bc_buf, &mut hot.bc_buf);
        std::mem::swap(&mut self.condition_stack, &mut hot.cond_frames);

        let meta = self.meta_stack_mut();
        let caller_parent_idx = meta.parent_segments.len();
        meta.parent_segments.push(hot);
        let resume_meta_idx = meta.push_prompt(PromptMark {
            tag: resume_tag,
            handler: Value::NIL,
            bc_depth: caller_parent_idx,
            frame_depth,
            specpdl_depth,
            cond_depth: 0,
            driver_id: 0,
        });
        for (seg, mut inner_mark) in chain.segments.into_iter().zip(chain.inner_prompts) {
            let idx = meta.parent_segments.len();
            meta.parent_segments.push(seg);
            inner_mark.bc_depth = idx;
            meta.push_prompt(inner_mark);
        }
        resume_meta_idx
    }

    /// 退出顶层由 `neovm-call-in-continuation` 挂入的段边界：恢复 `bc_frames` 深度并无拷贝换回调用者段。
    pub fn leave_top_grafted_segment(&mut self) {
        let top = self
            .meta_stack_ref()
            .and_then(|m| {
                let len = m.len();
                if len == 0 {
                    return None;
                }
                let idx = len - 1;
                m.prompt_at(idx).map(|mark| (idx, mark.frame_depth))
            });
        if let Some((idx, frame_depth)) = top {
            self.bc_frames.truncate(frame_depth);
            self.leave_zero_copy_prompt_segment(idx);
        }
    }

    /// 当未捕获的异常信号退出 Zero-Copy `StackSegment` 返回父段后，重置 `search_complete`
    /// 并针对已换回的父段 `condition_stack` 重新派发，确保外层 `condition-case` 精确匹配。
    pub(crate) fn redispatch_signal_after_segment_exit(
        &mut self,
        result: neovm_value::error::EvalResult,
    ) -> neovm_value::error::EvalResult {
        neovm_value::error::with_signal_result!(result, sig => {
            let mut sig = sig;
            if sig.selected_resume().is_none() {
                *sig.search_complete_mut() = false;
            }
            match self.dispatch_signal_if_needed(sig) {
                Ok(dispatched) => Err(Flow::signal_boxed(dispatched)),
                Err(flow) => Err(flow),
            }
        })
    }

    #[inline]
    fn same_prompt_mark(a: &PromptMark, b: &PromptMark) -> bool {
        a.tag.bits() == b.tag.bits()
            && a.bc_depth == b.bc_depth
            && a.frame_depth == b.frame_depth
            && a.specpdl_depth == b.specpdl_depth
    }
}

/// `(neovm-make-prompt-tag &optional NAME)` 的 `SubrFn::StackProtocol` 显式栈回写实现。
pub(crate) fn builtin_neovm_make_prompt_tag_stack(
    ctx: &mut super::Context,
    result_slot: usize,
    nargs: usize,
) -> StepControl {
    let name = if nargs >= 1 {
        ctx.bc_buf
            .get(result_slot + 1)
            .copied()
            .unwrap_or(Value::NIL)
    } else {
        Value::NIL
    };
    let tag = Value::make_prompt_tag(name);
    ctx.bc_buf[result_slot] = tag;
    ctx.bc_buf.truncate(result_slot + 1);
    StepControl::Returned
}

/// `(neovm-prompt-available-p PROMPT-TAG)` 实现。
pub(crate) fn builtin_neovm_prompt_available_p(
    ctx: &mut super::Context,
    tag: Value,
) -> neovm_value::error::EvalResult {
    if !tag.is_nil() && !tag.is_prompt_tag() {
        return Err(neovm_value::error::signal(
            neovm_value::error::LispCondition::WrongTypeArgument,
            vec![Value::symbol("neovm-prompt-tag-p"), tag],
        ));
    }
    Ok(Value::bool_val(ctx.is_prompt_available_for_suspend(tag)))
}

/// `(neovm-call-with-continuation-barrier THUNK)` 实现。
pub(crate) fn builtin_neovm_call_with_continuation_barrier(
    ctx: &mut super::Context,
    thunk: Value,
) -> neovm_value::error::EvalResult {
    ctx.with_continuation_barrier(BarrierReason::UserExplicit, |ctx| {
        ctx.apply(thunk, Vec::new())
    })
}

/// 校验 Prompt Tag 参数合法性（`nil` 或 `neovm-prompt-tag-p`）。
fn validate_prompt_tag(tag: Value) -> Result<(), Flow> {
    if !tag.is_nil() && !tag.is_prompt_tag() {
        return Err(neovm_value::error::signal(
            neovm_value::error::LispCondition::WrongTypeArgument,
            vec![Value::symbol("neovm-prompt-tag-p"), tag],
        ));
    }
    Ok(())
}

/// `(neovm-abort-to-prompt TAG &rest VALS)` 实现：
/// 单向销毁退栈，允许穿透 `MetaFrame::Barrier`，完整执行沿途 `unwind-protect`。
pub(crate) fn builtin_neovm_abort_to_prompt(
    ctx: &mut super::Context,
    args: &[Value],
) -> neovm_value::error::EvalResult {
    let tag = args.first().copied().unwrap_or(Value::NIL);
    validate_prompt_tag(tag)?;
    let has_prompt = ctx
        .meta_stack_ref()
        .and_then(|m| m.lookup_for_abort(tag))
        .is_some();
    if !has_prompt {
        return Err(neovm_value::error::signal(
            "no-continuation-prompt",
            vec![tag],
        ));
    }
    let values = args[1..].to_vec();
    let sentinel = ctx.meta_stack_mut().transfer_sentinel();
    ctx.meta_stack_mut()
        .set_pending_transfer(PromptTransfer::Abort { tag, values });
    Err(Flow::throw(sentinel, Value::NIL))
}

/// `(neovm-suspend-to-prompt TAG &rest VALS)` 兜底原生入口：
/// 当脱离平铺迭代 VM（或跨越原生 Rust 栈帧）调用时，按规范返回精确错误。
pub(crate) fn builtin_neovm_suspend_to_prompt(
    ctx: &mut super::Context,
    args: &[Value],
) -> neovm_value::error::EvalResult {
    let tag = args.first().copied().unwrap_or(Value::NIL);
    validate_prompt_tag(tag)?;
    match ctx.meta_stack_ref().map(|m| m.lookup_for_suspend(tag)) {
        Some(SuspendPromptLookup::BlockedByBarrier(reason)) => Err(neovm_value::error::signal(
            "continuation-barrier-violation",
            vec![Value::string(reason.as_str())],
        )),
        Some(SuspendPromptLookup::Found { .. }) => Err(neovm_value::error::signal(
            "continuation-barrier-violation",
            vec![Value::string(BarrierReason::LegacyNativeReentry.as_str())],
        )),
        Some(SuspendPromptLookup::NotFound) | None => Err(neovm_value::error::signal(
            "no-continuation-prompt",
            vec![tag],
        )),
    }
}

/// `(neovm-call-with-prompt TAG THUNK HANDLER)` 实现：
/// 开启 Zero-Copy 独立 `StackSegment` 定界段执行 `THUNK`，截获 `abort` 或 1-shot `suspend` 并委派 `HANDLER`。
pub(crate) fn builtin_neovm_call_with_prompt(
    ctx: &mut super::Context,
    args: &[Value],
) -> neovm_value::error::EvalResult {
    let tag = args[0];
    let thunk = args[1];
    let handler = args[2];
    validate_prompt_tag(tag)?;

    let meta_idx = ctx.enter_zero_copy_prompt_segment(tag, handler);
    let driver_id = ctx.meta_stack_mut().allocate_driver_id();
    ctx.meta_stack_mut().set_prompt_driver_id(meta_idx, driver_id);

    let outcome = crate::emacs_core::bytecode::Vm::execute_prompt_thunk(ctx, thunk, driver_id);

    // 正常返回：归还 0 基段给 SegmentPool
    if let Ok(val) = outcome {
        if ctx.meta_stack_ref().is_some_and(|m| m.len() == meta_idx + 1) {
            ctx.leave_zero_copy_prompt_segment(meta_idx);
        }
        return Ok(val);
    }

    let flow = outcome.unwrap_err();
    let is_sentinel = match flow.kind() {
        neovm_value::error::FlowRef::Throw(t) => ctx
            .meta_stack_ref()
            .is_some_and(|m| m.is_transfer_sentinel(t.tag)),
        _ => false,
    };

    if is_sentinel {
        if let Some(transfer) = ctx.meta_stack_mut().take_matching_transfer(tag) {
            match transfer {
                PromptTransfer::Abort { values, .. } => {
                    if ctx.meta_stack_ref().is_some_and(|m| m.len() == meta_idx + 1) {
                        ctx.leave_zero_copy_prompt_segment(meta_idx);
                    }
                    return if handler.is_nil() {
                        Ok(values.into_iter().next().unwrap_or(Value::NIL))
                    } else {
                        ctx.apply(handler, values)
                    };
                }
                PromptTransfer::Suspend {
                    continuation,
                    values,
                    ..
                } => {
                    // `detach_segments_to_prompt` 已在摘链瞬间把父段零拷贝换回 `ctx.bc_buf`！
                    let mut h_args = Vec::with_capacity(1 + values.len());
                    h_args.push(continuation);
                    h_args.extend(values);
                    return if handler.is_nil() {
                        Ok(continuation)
                    } else {
                        ctx.apply(handler, h_args)
                    };
                }
            }
        }
    }

    // 未匹配的内部转移（穿透本层 Prompt）或普通 signal/throw：若本段尚未被拆走则归还父段，继续向上传播。
    if ctx.meta_stack_ref().is_some_and(|m| m.len() == meta_idx + 1) {
        ctx.leave_zero_copy_prompt_segment(meta_idx);
    }
    ctx.redispatch_signal_after_segment_exit(Err(flow))
}

/// `(neovm-call-in-continuation K THUNK)` 实现：
/// 线性消耗 1-shot 续体 `K`，Zero-Copy 挂回 `StackSegment`、恢复动态绑定与 `UnwindProtect`，
/// 并在断点执行 `THUNK`（正常返回则接续执行，异常则按 `discontinue` 触发单次 `UnwindProtect` 清理）。
pub(crate) fn builtin_neovm_call_in_continuation(
    ctx: &mut super::Context,
    args: &[Value],
) -> neovm_value::error::EvalResult {
    let cont = args[0];
    let thunk = args[1];
    if !cont.is_continuation() {
        return Err(neovm_value::error::signal(
            neovm_value::error::LispCondition::WrongTypeArgument,
            vec![Value::symbol("neovm-continuation-p"), cont],
        ));
    }
    let boxed = match cont.consume_continuation() {
        Ok(b) => b,
        Err(neovm_value::heap_types::continuation::ContinuationConsumeError::AlreadyConsumed) => {
            return Err(neovm_value::error::signal(
                "continuation-already-resumed",
                vec![cont],
            ));
        }
        Err(neovm_value::heap_types::continuation::ContinuationConsumeError::NotAContinuation) => {
            return Err(neovm_value::error::signal(
                neovm_value::error::LispCondition::WrongTypeArgument,
                vec![Value::symbol("neovm-continuation-p"), cont],
            ));
        }
    };
    crate::emacs_core::bytecode::Vm::resume_captured_continuation(ctx, boxed, thunk)
}

/// 逐项将 `bindings` alist（形如 `((SYM . VAL) ...)`）按 GNU `specbind` 浅绑定语义压入 `ctx.specpdl`。
///
/// 供 `neovm--with-specbinds` 的原生兜底路径与 VM 迭代扁平路径共享，完整支持
/// buffer-local、C forwarder、常量符号校验与 `variable-watcher`。
pub(crate) fn apply_specbinds_alist(
    ctx: &mut super::Context,
    bindings: Value,
) -> Result<(), Flow> {
    let mut cur = bindings;
    while !cur.is_nil() {
        if !cur.is_cons() {
            return Err(neovm_value::error::signal(
                neovm_value::error::LispCondition::WrongTypeArgument,
                vec![Value::symbol("listp"), bindings],
            ));
        }
        let pair = cur.cons_car();
        cur = cur.cons_cdr();
        if !pair.is_cons() {
            return Err(neovm_value::error::signal(
                neovm_value::error::LispCondition::WrongTypeArgument,
                vec![Value::symbol("consp"), pair],
            ));
        }
        let sym_val = pair.cons_car();
        let val = pair.cons_cdr();
        let Some(sym_id) = sym_val.as_symbol_id(ctx.symbol_mode()) else {
            return Err(neovm_value::error::signal(
                neovm_value::error::LispCondition::WrongTypeArgument,
                vec![Value::symbol("symbolp"), sym_val],
            ));
        };
        if sym_val.is_nil() || sym_val.is_t() || ctx.obarray.is_constant_id(sym_id) {
            return Err(neovm_value::error::signal(
                neovm_value::error::LispCondition::SettingConstant,
                vec![sym_val],
            ));
        }
        ctx.try_specbind(sym_id, val)?;
    }
    Ok(())
}

/// `(neovm--with-specbinds BINDINGS THUNK)` 原生兜底入口：
/// 按 GNU `specpdl` 浅绑定语义绑定运行期 alist `BINDINGS` 后执行 0 参 `THUNK` 并自动解绑。
/// 在迭代字节码 VM 中会被平铺为单层帧（零 Rust 栈增长，且与 1-shot 续体 `swap_out`/`swap_in` 无缝协作）。
pub(crate) fn builtin_neovm_with_specbinds(
    ctx: &mut super::Context,
    bindings: Value,
    thunk: Value,
) -> neovm_value::error::EvalResult {
    let base = ctx.specpdl.len();
    if let Err(flow) = apply_specbinds_alist(ctx, bindings) {
        return ctx.unbind_to_with_result(base, Err(flow));
    }
    let result = ctx.apply(thunk, Vec::new());
    ctx.unbind_to_with_result(base, result)
}

/// `(neovm--closure-parts OBJECT)`：解构真实 GNU 解释型闭包或 `(lambda ...)` / `(closure ...)` 列表，
/// 返回 `(ARGLIST BODY ENV)` 三元列表；若非解释型闭包则返回 `nil`。
pub(crate) fn builtin_neovm_closure_parts(
    _ctx: &mut super::Context,
    obj: Value,
) -> neovm_value::error::EvalResult {
    use crate::emacs_core::bytecode::value_api::TaggedValueBytecodeExt;
    if obj.get_bytecode_data().is_some() {
        return Ok(Value::NIL);
    }
    if let Some(slots) = obj.closure_slots() {
        if let (Some(arglist), Some(body)) = (
            slots.get(neovm_value::tagged::header::CLOSURE_ARGLIST),
            slots.get(neovm_value::tagged::header::CLOSURE_CODE),
        ) {
            let env = slots
                .get(neovm_value::tagged::header::CLOSURE_CONSTANTS)
                .unwrap_or(Value::NIL);
            return Ok(Value::list(vec![arglist, body, env]));
        }
        return Ok(Value::NIL);
    }
    if obj.is_cons() {
        let head = obj.cons_car();
        let tail = obj.cons_cdr();
        if head.is_bare_symbol_named("lambda") && tail.is_cons() {
            let arglist = tail.cons_car();
            let body = tail.cons_cdr();
            return Ok(Value::list(vec![arglist, body, Value::NIL]));
        }
        if head.is_bare_symbol_named("closure") && tail.is_cons() {
            let env = tail.cons_car();
            let rest = tail.cons_cdr();
            if rest.is_cons() {
                let arglist = rest.cons_car();
                let body = rest.cons_cdr();
                return Ok(Value::list(vec![arglist, body, env]));
            }
        }
    }
    Ok(Value::NIL)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emacs_core::eval::Context;
    use neovm_value::heap_types::continuation::ContinuationConsumeError;

    #[test]
    fn prompt_tag_and_one_shot_continuation_gc_and_linear_consume() {
        crate::test_utils::init_test_tracing();
        let mut ctx = Context::new(crate::test_utils::unit_runtime());
        let tag = Value::make_prompt_tag(Value::symbol("gen-tag"));
        assert!(tag.is_prompt_tag());
        assert!(!tag.is_continuation());

        let meta_idx = ctx.enter_zero_copy_prompt_segment(tag, Value::NIL);
        ctx.bc_buf.push(Value::string("only-reachable-inside-suspended-segment"));
        ctx.bc_buf.push(Value::cons(Value::fixnum(7), Value::string("pair-tail")));
        let hot_buf_ptr = ctx.bc_buf.as_ptr();

        let chain = ctx.detach_segments_to_prompt(meta_idx);
        let cont = Value::make_continuation(tag, Box::new(chain));
        assert!(cont.is_continuation());
        assert_eq!(cont.as_continuation_info().map(|(_, s, _)| s), Some(true));

        ctx.set_variable("neovm--test-held-cont", cont);
        ctx.gc_collect();
        ctx.gc_collect();

        let boxed = cont
            .consume_continuation()
            .expect("first 1-shot consume must succeed");
        assert_eq!(cont.as_continuation_info().map(|(_, s, _)| s), Some(false));
        assert_eq!(
            cont.consume_continuation().err(),
            Some(ContinuationConsumeError::AlreadyConsumed)
        );

        let recovered = *boxed
            .into_any()
            .downcast::<CapturedSegmentChain>()
            .expect("CapturedSegmentChain payload");
        let resume_idx = ctx.graft_captured_segments(recovered, tag);
        assert_eq!(
            ctx.bc_buf.as_ptr(),
            hot_buf_ptr,
            "Zero-Copy StackSegment must preserve exact heap buffer pointer across suspend & resume"
        );
        assert_eq!(ctx.bc_buf.len(), 2);
        assert_eq!(
            ctx.bc_buf[0].as_lisp_string().map(|s| s.as_bytes()),
            Some("only-reachable-inside-suspended-segment".as_bytes())
        );
        assert_eq!(ctx.bc_buf[1].cons_car(), Value::fixnum(7));

        ctx.bc_buf.clear();
        ctx.leave_zero_copy_prompt_segment(resume_idx);
    }

    #[test]
    fn continuation_barrier_blocks_suspend_but_allows_abort_and_neovm_builtins() {
        crate::test_utils::init_test_tracing();
        let mut ctx = Context::new(crate::test_utils::unit_runtime());

        let tag = ctx
            .eval_str("(neovm-make-prompt-tag 'worker)")
            .expect("neovm-make-prompt-tag");
        assert!(tag.is_prompt_tag());
        ctx.set_variable("neovm--test-tag", tag);

        let printed = ctx
            .eval_str("(list (neovm-prompt-tag-p neovm--test-tag) (neovm-continuation-p neovm--test-tag) (type-of neovm--test-tag))")
            .map(|v| crate::emacs_core::print::print_value(&v))
            .expect("type predicates");
        assert_eq!(printed, "(t nil continuation-prompt-tag)");

        assert_eq!(
            ctx.eval_str("(neovm-prompt-available-p neovm--test-tag)").expect("avail nil"),
            Value::NIL
        );

        let p_idx = ctx.enter_zero_copy_prompt_segment(tag, Value::NIL);
        assert_eq!(
            ctx.eval_str("(neovm-prompt-available-p neovm--test-tag)").expect("avail t"),
            Value::T
        );
        assert_eq!(
            ctx.eval_str(
                "(neovm-call-with-continuation-barrier (lambda () (neovm-prompt-available-p neovm--test-tag)))"
            )
            .expect("avail blocked by barrier"),
            Value::NIL
        );
        let abort_crosses_barrier = ctx.with_continuation_barrier(
            BarrierReason::UserExplicit,
            |ctx| ctx.meta_stack_ref().and_then(|m| m.lookup_for_abort(tag)).is_some(),
        );
        assert!(abort_crosses_barrier);
        assert_eq!(
            ctx.eval_str(
                "(catch 'across-barrier (neovm-call-with-continuation-barrier (lambda () (throw 'across-barrier 99))))"
            )
            .expect("throw across barrier"),
            Value::fixnum(99)
        );
        ctx.leave_zero_copy_prompt_segment(p_idx);
    }

    fn make_test_bc(
        required: usize,
        ops: Vec<crate::emacs_core::bytecode::Op>,
        constants: Vec<Value>,
        max_stack: usize,
    ) -> Value {
        use crate::emacs_core::bytecode::value_api::TaggedValueBytecodeExt;
        use crate::emacs_core::bytecode::*;
        use neovm_value::intern::intern;
        use neovm_value::value::LambdaParams;
        let mut bc = ByteCodeFunction::new(LambdaParams {
            required: (0..required)
                .map(|i| intern(&format!("cont-arg-{i}")))
                .collect(),
            optional: Vec::new(),
            rest: None,
        });
        bc.set_lexical(true);
        bc.set_arglist(Value::fixnum((required | (required << 8)) as i64));
        bc.set_ops(ops);
        bc.set_constants(constants.into());
        bc.set_max_stack(StackDepth::for_test(max_stack));
        bc.seal_hand_assembled_ops_for_test();
        Value::make_bytecode(bc)
    }

    #[test]
    fn abort_crosses_barrier_and_runs_unwind_protect() {
        crate::test_utils::init_test_tracing();
        let mut ctx = Context::new(crate::test_utils::unit_runtime());
        let res = ctx
            .eval_str(
                r#"
                (let ((tag (neovm-make-prompt-tag 'abort-tag))
                      (cleaned 0))
                  (let ((v (neovm-call-with-prompt
                             tag
                             (lambda ()
                               (unwind-protect
                                   (neovm-call-with-continuation-barrier
                                     (lambda ()
                                       (neovm-abort-to-prompt tag 10 32)))
                                 (setq cleaned (1+ cleaned))))
                             (lambda (a b) (+ a b)))))
                    (list v cleaned)))
                "#,
            )
            .expect("abort across barrier");
        assert_eq!(
            crate::emacs_core::print::print_value(&res),
            "(42 1)",
            "abort must cross barrier, run unwind-protect once, and pass values to handler"
        );
    }

    #[test]
    fn suspend_resume_dynamic_let_unwind_protect_gc_and_double_resume() {
        use crate::emacs_core::bytecode::Op;
        crate::test_utils::init_test_tracing();
        let mut ctx = Context::new(crate::test_utils::unit_runtime());

        ctx.set_variable("neovm--dyn-var", Value::symbol("outer"));
        ctx.set_variable("neovm--uwp-count", Value::fixnum(0));
        let tag = Value::make_prompt_tag(Value::symbol("susp-tag"));
        ctx.set_variable("neovm--susp-tag", tag);

        // cleanup: (setq neovm--uwp-count (1+ neovm--uwp-count))
        let cleanup_bc = make_test_bc(
            0,
            vec![
                Op::VarRef(0),
                Op::Add1,
                Op::VarSet(0),
                Op::Return,
            ],
            vec![Value::symbol("neovm--uwp-count")],
            4,
        );

        // inner: (+ (neovm-suspend-to-prompt tag "live-heap-str" neovm--dyn-var) 100)
        // 并用动态绑定 (let ((neovm--dyn-var 'inner)) ...) 和 unwind-protect 包裹
        let body_bc = make_test_bc(
            0,
            vec![
                // (let ((neovm--dyn-var 'inner))
                Op::Constant(0), // 'inner
                Op::VarBind(1),  // neovm--dyn-var
                //   (unwind-protect ... cleanup_bc)
                Op::Constant(2), // cleanup_bc
                Op::UnwindProtectPop,
                //   在堆栈上压入一个堆分配字符串用于验证 GC 保活
                Op::Constant(3), // "stack-pinned-str"
                //   (neovm-suspend-to-prompt tag neovm--dyn-var)
                Op::Constant(4), // 'neovm-suspend-to-prompt
                Op::Constant(5), // tag
                Op::VarRef(1),   // neovm--dyn-var ('inner)
                Op::Call(2),
                //   恢复后把返回值、动态变量值与栈上字符串拼成 list
                Op::VarRef(1),   // neovm--dyn-var (应恢复为 'inner)
                Op::List(3),     // (list "stack-pinned-str" resumed-val neovm--dyn-var)
                Op::Unbind(2),   // 弹出 unwind-protect（执行 cleanup_bc 一次）与 VarBind
                Op::Return,
            ],
            vec![
                Value::symbol("inner"),
                Value::symbol("neovm--dyn-var"),
                cleanup_bc,
                Value::string("stack-pinned-str"),
                Value::symbol("neovm-suspend-to-prompt"),
                tag,
            ],
            8,
        );
        ctx.obarray.set_symbol_function("neovm--test-body", body_bc);

        // 启动 prompt 并截获 (k . dyn-at-suspend)
        let pair = ctx
            .eval_str(
                r#"
                (neovm-call-with-prompt
                  neovm--susp-tag
                  #'neovm--test-body
                  (lambda (k yielded-dyn)
                    (list k yielded-dyn neovm--dyn-var neovm--uwp-count)))
                "#,
            )
            .expect("suspend must yield continuation");
        let items = crate::emacs_core::eval::list_to_vec(&pair).expect("result list");
        assert_eq!(items.len(), 4);
        let k = items[0];
        assert!(k.is_continuation(), "first handler arg must be continuation");
        assert_eq!(items[1], Value::symbol("inner"), "yielded dyn inside coroutine");
        assert_eq!(
            items[2],
            Value::symbol("outer"),
            "dynamic binding MUST be swapped out to outer while suspended"
        );
        assert_eq!(
            items[3],
            Value::fixnum(0),
            "unwind-protect MUST NOT run on suspend"
        );

        // 挂起态强压 GC，验证续体内部 bc_buf/specpdl/bc_frames 根不丢失
        ctx.set_variable("neovm--held-k", k);
        ctx.gc_collect();
        ctx.gc_collect();

        // 恢复续体
        let resumed = ctx
            .eval_str("(neovm-call-in-continuation neovm--held-k (lambda () 777))")
            .expect("resume continuation");
        assert_eq!(
            crate::emacs_core::print::print_value(&resumed),
            "(\"stack-pinned-str\" 777 inner)"
        );
        assert_eq!(
            ctx.eval_str("neovm--dyn-var").unwrap(),
            Value::symbol("outer"),
            "outer dynamic binding restored after coroutine returns"
        );
        assert_eq!(
            ctx.eval_str("neovm--uwp-count").unwrap(),
            Value::fixnum(1),
            "unwind-protect must execute exactly once on normal completion"
        );

        // 二次恢复同一 1-shot 续体必须触发 continuation-already-resumed
        let double_err = ctx
            .eval_str(
                "(condition-case err (neovm-call-in-continuation neovm--held-k (lambda () 1)) (continuation-already-resumed (car err)))",
            )
            .expect("catch double resume");
        assert_eq!(double_err, Value::symbol("continuation-already-resumed"));
    }

    #[test]
    fn suspend_discontinue_runs_unwind_protect_exactly_once() {
        use crate::emacs_core::bytecode::Op;
        crate::test_utils::init_test_tracing();
        let mut ctx = Context::new(crate::test_utils::unit_runtime());

        ctx.set_variable("neovm--disc-uwp", Value::fixnum(0));
        let tag = Value::make_prompt_tag(Value::symbol("disc-tag"));
        ctx.set_variable("neovm--disc-tag", tag);

        let cleanup_bc = make_test_bc(
            0,
            vec![Op::VarRef(0), Op::Add1, Op::VarSet(0), Op::Return],
            vec![Value::symbol("neovm--disc-uwp")],
            4,
        );
        let body_bc = make_test_bc(
            0,
            vec![
                Op::Constant(0), // cleanup_bc
                Op::UnwindProtectPop,
                Op::Constant(1), // 'neovm-suspend-to-prompt
                Op::Constant(2), // tag
                Op::Constant(3), // 'paused
                Op::Call(2),
                Op::Unbind(1),
                Op::Return,
            ],
            vec![
                cleanup_bc,
                Value::symbol("neovm-suspend-to-prompt"),
                tag,
                Value::symbol("paused"),
            ],
            6,
        );
        ctx.obarray.set_symbol_function("neovm--disc-body", body_bc);

        let k = ctx
            .eval_str("(neovm-call-with-prompt neovm--disc-tag #'neovm--disc-body (lambda (k _v) k))")
            .expect("capture k");
        assert!(k.is_continuation());
        assert_eq!(ctx.eval_str("neovm--disc-uwp").unwrap(), Value::fixnum(0));
        ctx.set_variable("neovm--disc-k", k);

        // 通过向续体注入异常实现 discontinue：必须精确执行 1 次 unwind-protect 并把异常传出
        let caught = ctx
            .eval_str(
                r#"
                (condition-case err
                    (neovm-call-in-continuation neovm--disc-k (lambda () (signal 'error '("cancelled"))))
                  (error (car (cdr err))))
                "#,
            )
            .expect("discontinue signal caught");
        assert_eq!(
            crate::emacs_core::print::print_value(&caught),
            "\"cancelled\""
        );
        assert_eq!(
            ctx.eval_str("neovm--disc-uwp").unwrap(),
            Value::fixnum(1),
            "discontinue must execute unwind-protect exactly once"
        );
    }

    #[test]
    fn multi_step_generator_repeated_suspend_and_resume_across_prompts() {
        use crate::emacs_core::bytecode::Op;
        crate::test_utils::init_test_tracing();
        let mut ctx = Context::new(crate::test_utils::unit_runtime());

        let tag = Value::make_prompt_tag(Value::symbol("gen"));
        ctx.set_variable("neovm--gen-tag", tag);

        // 两步生成器字节码：
        // x = (neovm-suspend-to-prompt tag 1)
        // y = (neovm-suspend-to-prompt tag (+ x 10))
        // return (+ x y)
        let gen_bc = make_test_bc(
            0,
            vec![
                Op::Constant(0), // 'neovm-suspend-to-prompt
                Op::Constant(1), // tag
                Op::Constant(2), // 1
                Op::Call(2),     // stack: [x]
                Op::Constant(0), // 'neovm-suspend-to-prompt
                Op::Constant(1), // tag
                Op::StackRef(2), // x
                Op::Constant(3), // 10
                Op::Add,         // (+ x 10)
                Op::Call(2),     // stack: [x, y]
                Op::Add,         // (+ x y)
                Op::Return,
            ],
            vec![
                Value::symbol("neovm-suspend-to-prompt"),
                tag,
                Value::fixnum(1),
                Value::fixnum(10),
            ],
            8,
        );
        ctx.obarray.set_symbol_function("neovm--gen-body", gen_bc);

        // 驱动器字节码：接收 (k val)，在同层 driver 内调用 (neovm-call-in-continuation k (lambda () val))
        // 注意：为避免嵌套解释器帧，使用一个 0 参字节码 thunk 读取全局变量 neovm--send-val
        let send_thunk_bc = make_test_bc(
            0,
            vec![Op::VarRef(0), Op::Return],
            vec![Value::symbol("neovm--send-val")],
            2,
        );
        let resume_step_bc = make_test_bc(
            0,
            vec![
                Op::Constant(0), // 'neovm-call-in-continuation
                Op::VarRef(1),   // neovm--cur-k
                Op::Constant(2), // send_thunk_bc
                Op::Call(2),
                Op::Return,
            ],
            vec![
                Value::symbol("neovm-call-in-continuation"),
                Value::symbol("neovm--cur-k"),
                send_thunk_bc,
            ],
            6,
        );
        ctx.obarray
            .set_symbol_function("neovm--resume-step", resume_step_bc);

        // Step 1: 启动生成器 -> yield 1
        let s1 = ctx
            .eval_str("(neovm-call-with-prompt neovm--gen-tag #'neovm--gen-body (lambda (k v) (cons k v)))")
            .expect("step 1");
        let k1 = s1.cons_car();
        assert!(k1.is_continuation());
        assert_eq!(s1.cons_cdr(), Value::fixnum(1));

        // Step 2: 送入 x=5 -> 第二次 yield (+ 5 10) = 15
        ctx.set_variable("neovm--cur-k", k1);
        ctx.set_variable("neovm--send-val", Value::fixnum(5));
        let s2 = ctx
            .eval_str("(neovm-call-with-prompt neovm--gen-tag #'neovm--resume-step (lambda (k v) (cons k v)))")
            .expect("step 2");
        let k2 = s2.cons_car();
        assert!(k2.is_continuation());
        assert_eq!(s2.cons_cdr(), Value::fixnum(15));

        // Step 3: 送入 y=20 -> 生成器结束返回 (+ 5 20) = 25
        ctx.set_variable("neovm--cur-k", k2);
        ctx.set_variable("neovm--send-val", Value::fixnum(20));
        let s3 = ctx
            .eval_str("(neovm-call-with-prompt neovm--gen-tag #'neovm--resume-step (lambda (k v) (cons k v)))")
            .expect("step 3");
        assert_eq!(s3, Value::fixnum(25));
    }

    #[test]
    fn suspend_errors_for_missing_prompt_and_barrier_violation() {
        use crate::emacs_core::bytecode::Op;
        crate::test_utils::init_test_tracing();
        let mut ctx = Context::new(crate::test_utils::unit_runtime());
        let tag = Value::make_prompt_tag(Value::symbol("err-tag"));
        ctx.set_variable("neovm--err-tag", tag);

        let susp_bc = make_test_bc(
            0,
            vec![
                Op::Constant(0),
                Op::Constant(1),
                Op::Call(1),
                Op::Return,
            ],
            vec![Value::symbol("neovm-suspend-to-prompt"), tag],
            4,
        );
        ctx.obarray.set_symbol_function("neovm--do-susp", susp_bc);

        // 无匹配 Prompt -> no-continuation-prompt
        let no_prompt = ctx
            .eval_str("(condition-case e (neovm--do-susp) (no-continuation-prompt (car e)))")
            .expect("no-prompt");
        assert_eq!(no_prompt, Value::symbol("no-continuation-prompt"));

        // 跨越 ContinuationBarrier -> continuation-barrier-violation
        let barrier_bc = make_test_bc(
            0,
            vec![
                Op::Constant(0), // 'neovm-call-with-continuation-barrier
                Op::Constant(1), // susp_bc
                Op::Call(1),
                Op::Return,
            ],
            vec![
                Value::symbol("neovm-call-with-continuation-barrier"),
                susp_bc,
            ],
            4,
        );
        ctx.obarray
            .set_symbol_function("neovm--barrier-susp", barrier_bc);
        let barrier_err = ctx
            .eval_str(
                "(condition-case e (neovm-call-with-prompt neovm--err-tag #'neovm--barrier-susp (lambda (k) k)) (continuation-barrier-violation (car e)))",
            )
            .expect("barrier violation");
        assert_eq!(barrier_err, Value::symbol("continuation-barrier-violation"));
    }
}
