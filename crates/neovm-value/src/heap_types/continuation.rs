//! 1-Shot Delimited Continuation 与 Prompt Tag 的堆载荷定义。
//!
//! 设计要点：
//! 1. [`PromptTagPayload`] 分配后完全不可变（全局唯一 [`PromptTagId`] + 可选名称 [`TaggedValue`]），
//!    作为词法私有、外部不可伪造的定界标签。
//! 2. [`ContinuationPayload`] 采用强类型 [`ContinuationState`] 表达线性单次（1-shot）生命周期：
//!    - [`ContinuationState::Suspended`] 独占持有上层求值器实现的 [`ContinuationTraceable`] 切片；
//!    - [`ContinuationState::Consumed`] 表示已被 `neovm-call-in-continuation` 线性消耗，非法重入在类型层不可构造。

use crate::tagged::value::TaggedValue;
use std::any::Any;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_PROMPT_TAG_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_CONTINUATION_ID: AtomicU64 = AtomicU64::new(1);

/// 进程内单调递增的 Prompt Tag 唯一标识。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PromptTagId(NonZeroU64);

impl PromptTagId {
    /// 分配一个新的全局唯一 Prompt Tag ID。
    pub fn fresh() -> Self {
        let raw = NEXT_PROMPT_TAG_ID.fetch_add(1, Ordering::Relaxed);
        Self(NonZeroU64::new(raw).expect("PromptTagId counter overflow"))
    }

    #[inline]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// 进程内单调递增的 Continuation 调试/打印编号。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ContinuationId(NonZeroU64);

impl ContinuationId {
    /// 分配一个新的全局唯一 Continuation ID。
    pub fn fresh() -> Self {
        let raw = NEXT_CONTINUATION_ID.fetch_add(1, Ordering::Relaxed);
        Self(NonZeroU64::new(raw).expect("ContinuationId counter overflow"))
    }

    #[inline]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// Prompt Tag 堆对象载荷（分配后不可变）。
#[derive(Debug)]
pub struct PromptTagPayload {
    id: PromptTagId,
    /// 可选的可读名称（通常为 symbol、string 或 `NIL`），供打印与调试使用。
    name: TaggedValue,
}

impl PromptTagPayload {
    pub fn new(name: TaggedValue) -> Self {
        Self {
            id: PromptTagId::fresh(),
            name,
        }
    }

    #[inline]
    pub const fn id(&self) -> PromptTagId {
        self.id
    }

    #[inline]
    pub const fn name(&self) -> TaggedValue {
        self.name
    }

    #[inline]
    pub fn visit_children(&self, visitor: &mut dyn FnMut(TaggedValue)) {
        visitor(self.name);
    }
}

/// 由上层 `neovm-eval` 实现的挂起续体切片特征。
///
/// # GC 不变量
/// 实现者必须在 [`Self::visit_children`] 中完整枚举切片持有的全部 [`TaggedValue`]
///（包括字节码帧函数对象、操作数栈槽、`specpdl` 动态绑定值、`UnwindProtect` 清理体与异常栈标签）。
pub trait ContinuationTraceable: 'static {
    /// 精确枚举该续体切片内部保存的所有 Lisp 值，供精确 GC 标记与 SATB 写屏障使用。
    fn visit_children(&self, visitor: &mut dyn FnMut(TaggedValue));

    /// 返回堆外挂载切片占用的近似字节数，供 GC 内存记账与步进器使用。
    fn backing_bytes(&self) -> usize;

    /// 消费并转换为 `Box<dyn Any>`，供上层求值器还原具体帧结构。
    fn into_any(self: Box<Self>) -> Box<dyn Any>;
}

/// 1-shot Delimited Continuation 的线性状态机。
pub enum ContinuationState {
    /// 挂起待恢复态：独占持有一段 `[prompt .. top]` 执行帧与动态环境切片。
    Suspended(Box<dyn ContinuationTraceable>),
    /// 已通过 `neovm-call-in-continuation` 线性消耗。
    Consumed,
}

/// 线性消费 `Continuation` 时的失败原因。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinuationConsumeError {
    /// 传入对象不是 `VecLikeType::Continuation` 或不属于当前堆。
    NotAContinuation,
    /// 该 1-shot 续体已被消费过一次（对应 `continuation-already-resumed` 错误信号）。
    AlreadyConsumed,
}

/// 1-shot Delimited Continuation 堆对象载荷。
pub struct ContinuationPayload {
    id: ContinuationId,
    /// 捕获该续体时关联的目標 Prompt Tag（`NIL` 表示全局默认 Prompt Tag）。
    prompt_tag: TaggedValue,
    state: ContinuationState,
}

impl ContinuationPayload {
    pub fn new_suspended(
        prompt_tag: TaggedValue,
        captured: Box<dyn ContinuationTraceable>,
    ) -> Self {
        Self {
            id: ContinuationId::fresh(),
            prompt_tag,
            state: ContinuationState::Suspended(captured),
        }
    }

    #[inline]
    pub const fn id(&self) -> ContinuationId {
        self.id
    }

    #[inline]
    pub const fn prompt_tag(&self) -> TaggedValue {
        self.prompt_tag
    }

    #[inline]
    pub const fn is_suspended(&self) -> bool {
        matches!(self.state, ContinuationState::Suspended(_))
    }

    #[inline]
    pub fn backing_bytes(&self) -> usize {
        match &self.state {
            ContinuationState::Suspended(captured) => captured.backing_bytes(),
            ContinuationState::Consumed => 0,
        }
    }

    #[inline]
    pub fn logical_backing_bytes(&self) -> usize {
        self.backing_bytes()
    }

    /// 精确枚举该对象持有的所有 Lisp 子引用。
    pub fn visit_children(&self, visitor: &mut dyn FnMut(TaggedValue)) {
        visitor(self.prompt_tag);
        if let ContinuationState::Suspended(captured) = &self.state {
            captured.visit_children(visitor);
        }
    }

    /// 线性取出挂起切片并将状态永久置为 [`ContinuationState::Consumed`]。
    ///
    /// 调用方（`TaggedHeap::consume_continuation`）在调用本方法前必须已触发 pre-write SATB 屏障。
    pub(crate) fn take_suspended(&mut self) -> Result<Box<dyn ContinuationTraceable>, ContinuationConsumeError> {
        match std::mem::replace(&mut self.state, ContinuationState::Consumed) {
            ContinuationState::Suspended(captured) => Ok(captured),
            ContinuationState::Consumed => Err(ContinuationConsumeError::AlreadyConsumed),
        }
    }
}
