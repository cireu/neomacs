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
    /// 进入 Prompt 时的 `bc_buf` 深度。
    pub bc_depth: usize,
    /// 进入 Prompt 时的 VM 迭代调用帧深度。
    pub frame_depth: usize,
    /// 进入 Prompt 时的 `specpdl` 深度。
    pub specpdl_depth: usize,
    /// 进入 Prompt 时的 `condition_stack` 深度。
    pub cond_depth: usize,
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
}

impl MetaStack {
    #[inline]
    pub const fn new() -> Self {
        Self {
            frames: Vec::new(),
            parent_segments: Vec::new(),
            pool: SegmentPool::new(),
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
        });
        for (seg, mut inner_mark) in chain.segments.into_iter().zip(chain.inner_prompts) {
            let idx = meta.parent_segments.len();
            meta.parent_segments.push(seg);
            inner_mark.bc_depth = idx;
            meta.push_prompt(inner_mark);
        }
        resume_meta_idx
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
}
