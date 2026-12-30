//! 主事件循环专用的零堆分配 Tagless Final CML 解释器。
//!
//! [`neomacs_cml::EventSync`] 通过 `Event<'a, B, T>` 装箱闭包树支持任意一等事件组合；而在
//! `wait_reading_process_output` 的两条热路径上，事件源集固定、无捕获型 `.wrap()`、且
//! `with_nack` / `guard` 均为零大小闭包。本模块直接基于统一的 [`CmlBackend`] 与 `neomacs_mlmod::module!`
//! 提供两个零堆分配特化解释器：
//! - [`NonblockingPassInterp`]：面向非阻塞轮询（`Time = ()`），将所有 `always` / `deadline`
//!   代数折叠为单个槽位，所有源臂压入定长栈数组，热路径严格 **0 次堆分配**；
//! - [`BlockingWaitInterp`]：面向阻塞等待（`Time = Instant`），定长栈数组承载所有源与
//!   `deadline` 臂并做安全支配剪枝，热路径同样严格 **0 次堆分配**。
//!
//! 当遇到超出内联容量（超过 12 臂、超过 1 层 `with_nack`、`choose` 含嵌套 `guard` 或
//! 任意 `.wrap()` / `try_guard`）的通用 Tagless Final 程序时，两者自动无缝退化至共享的
//! 64 层 `with_nack` 慢路径引擎，保证与 [`neomacs_cml::EventSync`] 100% 语义等价且全程无 `unsafe`。

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

use neomacs_cml::{
    CmlAlgebra, CmlBackend, CmlInterpreter, CmlSyncError, EventPriority, Expr, MAX_NACK_SCOPES,
    NackReason, SourceAlgebra, WaitStatus, module,
};

// ============================================================================
// 慢路径通用回退引擎（64 层 LIFO with_nack / 任意深度 guard / 捕获型 wrap）
// ============================================================================

type NackCb<'a, Interp> = Box<dyn FnOnce(&mut Interp, NackReason) + 'a>;

struct SlowNackTable<'a, Interp: 'a> {
    callbacks: Vec<Option<NackCb<'a, Interp>>>,
    cur_mask: u64,
    all_mask: u64,
}

impl<'a, Interp: 'a> SlowNackTable<'a, Interp> {
    fn new() -> Self {
        Self {
            callbacks: Vec::new(),
            cur_mask: 0,
            all_mask: 0,
        }
    }

    fn push<E>(&mut self, cb: NackCb<'a, Interp>) -> Result<u64, CmlSyncError<E>> {
        if self.callbacks.len() >= MAX_NACK_SCOPES {
            return Err(CmlSyncError::TooManyNackScopes);
        }
        let bit = self.callbacks.len() as u32;
        self.callbacks.push(Some(cb));
        let mask = 1_u64 << bit;
        self.all_mask |= mask;
        Ok(mask)
    }

    fn fire_lifo(&mut self, interp: &mut Interp, mask: u64, reason: NackReason) {
        if mask == 0 {
            return;
        }
        for bit in (0..self.callbacks.len()).rev() {
            if (mask & (1_u64 << bit)) != 0
                && let Some(cb) = self.callbacks[bit].take()
            {
                cb(interp, reason);
            }
        }
    }
}

enum SlowArmKind<'a, Ops: CmlBackend + 'a, T: 'a> {
    Always(Box<dyn FnOnce() -> T + 'a>),
    Deadline {
        at: Ops::Time,
        produce: Box<dyn FnOnce() -> T + 'a>,
    },
    Source {
        source: Ops::Source,
        wrap: Box<dyn FnOnce(Ops::Payload) -> T + 'a>,
    },
}

struct SlowArm<'a, Ops: CmlBackend + 'a, T: 'a> {
    priority: EventPriority,
    owner_nack_mask: u64,
    kind: SlowArmKind<'a, Ops, T>,
}

impl<'a, Ops: CmlBackend + 'a, T: 'a> SlowArm<'a, Ops, T> {
    fn map_output<U: 'a>(self, f: impl FnOnce(T) -> U + 'a) -> SlowArm<'a, Ops, U> {
        let kind = match self.kind {
            SlowArmKind::Always(prod) => SlowArmKind::Always(Box::new(move || f(prod()))),
            SlowArmKind::Deadline { at, produce } => SlowArmKind::Deadline {
                at,
                produce: Box::new(move || f(produce())),
            },
            SlowArmKind::Source { source, wrap } => SlowArmKind::Source {
                source,
                wrap: Box::new(move |payload| f(wrap(payload))),
            },
        };
        SlowArm {
            priority: self.priority,
            owner_nack_mask: self.owner_nack_mask,
            kind,
        }
    }
}

type SlowExpandFn<'a, Interp, Ops, T> = Box<
    dyn FnOnce(
            &mut Interp,
            &mut SlowNackTable<'a, Interp>,
            &mut Vec<SlowArm<'a, Ops, T>>,
        ) -> Result<(), CmlSyncError<<Ops as CmlBackend>::Error>>
        + 'a,
>;

pub(super) struct FallbackEvent<'a, Interp, Ops: CmlBackend + 'a, T: 'a> {
    expand: SlowExpandFn<'a, Interp, Ops, T>,
}

impl<'a, Interp, Ops, T> FallbackEvent<'a, Interp, Ops, T>
where
    Interp: DerefMut<Target = Ops> + 'a,
    Ops: CmlBackend + 'a,
    T: 'a,
{
    fn never() -> Self {
        Self {
            expand: Box::new(|_, _, _| Ok(())),
        }
    }

    fn choose_pair(first: Self, second: Self) -> Self {
        let f1 = first.expand;
        let f2 = second.expand;
        Self {
            expand: Box::new(move |interp, nacks, arms| {
                f1(interp, nacks, arms)?;
                f2(interp, nacks, arms)
            }),
        }
    }

    fn try_guard(
        f: impl FnOnce(&mut Interp) -> Result<Self, Ops::Error> + 'a,
    ) -> Self {
        Self {
            expand: Box::new(move |interp, nacks, arms| {
                let inner = f(interp).map_err(CmlSyncError::Backend)?;
                (inner.expand)(interp, nacks, arms)
            }),
        }
    }

    fn wrap<U: 'a>(self, f: impl FnOnce(T) -> U + 'a) -> FallbackEvent<'a, Interp, Ops, U> {
        let inner = self.expand;
        FallbackEvent {
            expand: Box::new(move |interp, nacks, out_arms| {
                let mut sub_arms = Vec::new();
                inner(interp, nacks, &mut sub_arms)?;
                if sub_arms.len() == 1 {
                    let arm = sub_arms.pop().expect("single arm");
                    out_arms.push(arm.map_output(f));
                } else if !sub_arms.is_empty() {
                    let shared = Rc::new(RefCell::new(Some(f)));
                    for arm in sub_arms {
                        let slot = Rc::clone(&shared);
                        out_arms.push(arm.map_output(move |v| {
                            let func = slot
                                .borrow_mut()
                                .take()
                                .expect("winning CML wrap invoked once");
                            func(v)
                        }));
                    }
                }
                Ok(())
            }),
        }
    }

    fn with_nack(self, on_nack: impl FnOnce(&mut Interp, NackReason) + 'a) -> Self {
        let inner = self.expand;
        Self {
            expand: Box::new(move |interp, nacks, arms| {
                let bit = nacks.push(Box::new(on_nack))?;
                let prev = nacks.cur_mask;
                nacks.cur_mask = prev | bit;
                let res = inner(interp, nacks, arms);
                nacks.cur_mask = prev;
                res
            }),
        }
    }

    fn sync(self, interp: &mut Interp) -> Result<T, CmlSyncError<Ops::Error>> {
        let mut nacks = SlowNackTable::<Interp>::new();
        let mut arms = Vec::<SlowArm<'a, Ops, T>>::new();

        if let Err(err) = (self.expand)(interp, &mut nacks, &mut arms) {
            let all = nacks.all_mask;
            nacks.fire_lifo(interp, all, NackReason::Unwound);
            return Err(err);
        }

        if arms.is_empty() {
            let all = nacks.all_mask;
            nacks.fire_lifo(interp, all, NackReason::Closed);
            return Err(CmlSyncError::NoArmedEvents);
        }

        arms.sort_by_key(|arm| arm.priority);

        let min_deadline = arms
            .iter()
            .filter_map(|arm| match arm.kind {
                SlowArmKind::Deadline { at, .. } => Some(at),
                SlowArmKind::Always(_) | SlowArmKind::Source { .. } => None,
            })
            .min();
        let mut armed_sources = Vec::new();
        for arm in &arms {
            if let SlowArmKind::Source { source, .. } = arm.kind
                && !armed_sources.contains(&source)
            {
                armed_sources.push(source);
            }
        }

        let mut last_wait_status: Option<WaitStatus> = None;
        let (winner_idx, winner_payload) = loop {
            let poll_now = match (last_wait_status, min_deadline) {
                (Some(WaitStatus::DeadlineElapsed), Some(target)) => interp.now().max(target),
                _ => interp.now(),
            };

            let mut ready = None;
            for (idx, arm) in arms.iter().enumerate() {
                match arm.kind {
                    SlowArmKind::Always(_) => {
                        ready = Some((idx, None));
                        break;
                    }
                    SlowArmKind::Deadline { at, .. } if poll_now >= at => {
                        ready = Some((idx, None));
                        break;
                    }
                    SlowArmKind::Deadline { .. } => {}
                    SlowArmKind::Source { source, .. } => match interp.try_poll(source, poll_now) {
                        Ok(Some(payload)) => {
                            ready = Some((idx, Some(payload)));
                            break;
                        }
                        Ok(None) => {}
                        Err(err) => {
                            let all = nacks.all_mask;
                            nacks.fire_lifo(interp, all, NackReason::Unwound);
                            return Err(CmlSyncError::Backend(err));
                        }
                    },
                }
            }

            if let Some(hit) = ready {
                break hit;
            }

            match interp.wait_until(min_deadline, &armed_sources) {
                Ok(status) => last_wait_status = Some(status),
                Err(err) => {
                    let all = nacks.all_mask;
                    nacks.fire_lifo(interp, all, NackReason::Unwound);
                    return Err(CmlSyncError::Backend(err));
                }
            }
        };

        let winner = arms.swap_remove(winner_idx);
        let lost_mask = nacks.all_mask & !winner.owner_nack_mask;
        nacks.fire_lifo(interp, lost_mask, NackReason::LostChoice);

        let output = match winner.kind {
            SlowArmKind::Always(prod) | SlowArmKind::Deadline { produce: prod, .. } => prod(),
            SlowArmKind::Source { wrap, .. } => {
                wrap(winner_payload.expect("winning source arm carries payload"))
            }
        };
        Ok(output)
    }
}

/// 稳定插入排序（小数组 ≤ 12 元素零堆分配，严格保持同优先级注册顺序）。
#[inline]
fn stable_sort_by_priority<A>(slice: &mut [Option<A>], priority_of: impl Fn(&A) -> EventPriority) {
    for i in 1..slice.len() {
        let mut j = i;
        while j > 0 {
            let p_prev = priority_of(slice[j - 1].as_ref().expect("populated arm"));
            let p_cur = priority_of(slice[j].as_ref().expect("populated arm"));
            if p_prev > p_cur {
                slice.swap(j - 1, j);
                j -= 1;
            } else {
                break;
            }
        }
    }
}

// ============================================================================
// 特化解释器 1：非阻塞轮询（`run_cml_nonblocking_pass`，Time = ()）
// ============================================================================

/// 覆盖 `run_cml_nonblocking_pass` 全部 11 个 `PassSrc` + 1 个 `PassComplete` 臂。
const PASS_INLINE_ARMS: usize = 12;

/// 面向非阻塞事件轮询的零堆分配 Tagless Final 解释器。
pub(super) struct NonblockingPassInterp<B>(pub B);

impl<B> Deref for NonblockingPassInterp<B> {
    type Target = B;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<B> DerefMut for NonblockingPassInterp<B> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[derive(Clone, Copy)]
enum PassArmKind<S: Copy> {
    Source(S),
    Always,
}

#[derive(Clone, Copy)]
struct PassArm<S: Copy> {
    priority: EventPriority,
    /// `0` 表示不在内联 `nack0` 作用域内，`1` 表示归属 `nack0`。
    nack_mask: u8,
    kind: PassArmKind<S>,
}

pub(super) struct PassInlinePlan<'a, B: CmlBackend<Time = ()> + 'a, T: 'a> {
    arms: [Option<PassArm<B::Source>>; PASS_INLINE_ARMS],
    arm_len: u8,
    /// `Time = ()` 下所有 `always` / `deadline` 折叠为唯一可能胜出的那一个值。
    always_val: Option<T>,
    /// 仅当存在 `Source` 臂时非空，由 `SourceAlgebra::base` 写入恒等函数 `|p| p`。
    source_map: Option<fn(B::Payload) -> T>,
    /// 单层内联 `with_nack` 回调槽（无捕获 ZST 闭包经 `Box::new` 零堆分配）。
    nack0: Option<NackCb<'a, NonblockingPassInterp<B>>>,
}

impl<'a, B: CmlBackend<Time = ()> + 'a, T: 'a> PassInlinePlan<'a, B, T> {
    #[inline]
    fn empty() -> Self {
        Self {
            arms: [None; PASS_INLINE_ARMS],
            arm_len: 0,
            always_val: None,
            source_map: None,
            nack0: None,
        }
    }

    #[inline]
    fn find_always_index(&self) -> Option<usize> {
        let len = usize::from(self.arm_len);
        self.arms[..len]
            .iter()
            .position(|slot| matches!(slot, Some(PassArm { kind: PassArmKind::Always, .. })))
    }

    /// 尝试零堆分配合并 `other`；若超过内联容量或含双层 `with_nack`，将 `other` 原样退回给调用方转入慢路径。
    fn try_merge(&mut self, mut other: Self) -> Result<(), Self> {
        if self.nack0.is_some() && other.nack0.is_some() {
            return Err(other);
        }

        let self_always = self.find_always_index();
        let other_always = other.find_always_index();
        let self_len = usize::from(self.arm_len);
        let other_len = usize::from(other.arm_len);

        let merged_len = match (self_always, other_always) {
            (Some(_), Some(_)) => self_len + other_len - 1,
            _ => self_len + other_len,
        };
        if merged_len > PASS_INLINE_ARMS {
            return Err(other);
        }

        // 先合并 `nack0`：即使 `other` 的 `always` 被更高优先级支配而丢弃，其 `with_nack` 仍须保留并触发。
        if self.nack0.is_none() {
            self.nack0 = other.nack0.take();
        }
        if self.source_map.is_none() {
            self.source_map = other.source_map;
        }

        let mut skip_other_always = false;
        if let (Some(si), Some(oi)) = (self_always, other_always) {
            let sp = self.arms[si].expect("self always").priority;
            let op = other.arms[oi].expect("other always").priority;
            if op < sp {
                // `other` 的 `always` 优先级严格更高：移除旧 `always` 位并按注册顺序追加 `other`。
                for k in si..(self_len - 1) {
                    self.arms[k] = self.arms[k + 1];
                }
                self.arms[self_len - 1] = None;
                self.arm_len -= 1;
                self.always_val = other.always_val.take();
            } else {
                // `self` 的 `always` 优先级更高或同级更早注册：严格支配 `other` 的 `always`。
                skip_other_always = true;
                let _ = other.always_val.take();
            }
        } else if other_always.is_some() {
            self.always_val = other.always_val.take();
        }

        for idx in 0..other_len {
            let arm = other.arms[idx].expect("other populated arm");
            if skip_other_always && matches!(arm.kind, PassArmKind::Always) {
                continue;
            }
            let pos = usize::from(self.arm_len);
            self.arms[pos] = Some(arm);
            self.arm_len += 1;
        }
        Ok(())
    }

    fn into_fallback(self) -> FallbackEvent<'a, NonblockingPassInterp<B>, B, T> {
        FallbackEvent {
            expand: Box::new(move |interp, nacks, out_arms| {
                let _ = interp;
                let inner_bit = match self.nack0 {
                    Some(cb) => nacks.push(cb)?,
                    None => 0,
                };
                let base_mask = nacks.cur_mask;
                let mut always_val = self.always_val;
                let source_map = self.source_map;
                let len = usize::from(self.arm_len);
                for slot in &self.arms[..len] {
                    let arm = slot.expect("populated arm");
                    let owner_nack_mask = if arm.nack_mask != 0 {
                        base_mask | inner_bit
                    } else {
                        base_mask
                    };
                    let kind = match arm.kind {
                        PassArmKind::Always => {
                            let val = always_val.take().expect("single always value");
                            SlowArmKind::Always(Box::new(move || val))
                        }
                        PassArmKind::Source(source) => {
                            let map = source_map.expect("source_map present for source arm");
                            SlowArmKind::Source {
                                source,
                                wrap: Box::new(map),
                            }
                        }
                    };
                    out_arms.push(SlowArm {
                        priority: arm.priority,
                        owner_nack_mask,
                        kind,
                    });
                }
                Ok(())
            }),
        }
    }
}

pub(super) enum PassRepr<'a, B: CmlBackend<Time = ()> + 'a, T: 'a> {
    Empty,
    Inline(PassInlinePlan<'a, B, T>),
    Guard(Box<dyn FnOnce(&mut NonblockingPassInterp<B>) -> Self + 'a>),
    Fallback(FallbackEvent<'a, NonblockingPassInterp<B>, B, T>),
}

impl<'a, B: CmlBackend<Time = ()> + 'a, T: 'a> PassRepr<'a, B, T> {
    fn into_fallback(self) -> FallbackEvent<'a, NonblockingPassInterp<B>, B, T> {
        match self {
            Self::Empty => FallbackEvent::never(),
            Self::Inline(plan) => plan.into_fallback(),
            Self::Guard(f) => FallbackEvent {
                expand: Box::new(move |interp, nacks, arms| {
                    let inner = f(interp).into_fallback();
                    (inner.expand)(interp, nacks, arms)
                }),
            },
            Self::Fallback(fb) => fb,
        }
    }
}

module! {
    /// [`NonblockingPassInterp<B>`] 对应的 0 字节 ZST ML 模块 witness。
    pub(super) module NonblockingPassMod<B: CmlBackend<Time = ()>> : SourceAlgebra {
        type Repr<'a, T: 'a> = PassRepr<'a, B, T>;
        type Host = NonblockingPassInterp<B>;
        type Time = ();
        type Error = B::Error;
        type Source = B::Source;
        type Payload = B::Payload;

        #[inline]
        fn never<'a, T: 'a>(self) -> Expr<'a, Self::ReprF, T> {
            Expr(PassRepr::Empty)
        }

        #[inline]
        fn always<'a, T: 'a>(
            self,
            priority: EventPriority,
            value: T,
        ) -> Expr<'a, Self::ReprF, T> {
            let mut plan = PassInlinePlan::empty();
            plan.arms[0] = Some(PassArm {
                priority,
                nack_mask: 0,
                kind: PassArmKind::Always,
            });
            plan.arm_len = 1;
            plan.always_val = Some(value);
            Expr(PassRepr::Inline(plan))
        }

        #[inline]
        fn deadline<'a, T: 'a>(
            self,
            priority: EventPriority,
            _at: (),
            value: T,
        ) -> Expr<'a, Self::ReprF, T> {
            // `Time = ()` 下 `now >= ()` 恒成立，故 `deadline` 与 `always` 代数等价。
            self.always(priority, value)
        }

        #[inline]
        fn choose<'a, T: 'a>(
            self,
            events: impl IntoIterator<Item = Expr<'a, Self::ReprF, T>>,
        ) -> Expr<'a, Self::ReprF, T> {
            enum Acc<'a, B: CmlBackend<Time = ()> + 'a, T: 'a> {
                Inline(PassInlinePlan<'a, B, T>),
                Fallback(FallbackEvent<'a, NonblockingPassInterp<B>, B, T>),
            }

            let mut acc = Acc::Inline(PassInlinePlan::empty());
            for ev in events.into_iter().map(Expr::into_repr) {
                if matches!(ev, PassRepr::Empty) {
                    continue;
                }
                acc = match (acc, ev) {
                    (Acc::Inline(mut plan), PassRepr::Inline(other)) => match plan.try_merge(other) {
                        Ok(()) => Acc::Inline(plan),
                        Err(other) => Acc::Fallback(FallbackEvent::choose_pair(
                            plan.into_fallback(),
                            other.into_fallback(),
                        )),
                    },
                    (Acc::Inline(plan), other) => Acc::Fallback(FallbackEvent::choose_pair(
                        plan.into_fallback(),
                        other.into_fallback(),
                    )),
                    (Acc::Fallback(fb), other) => {
                        Acc::Fallback(FallbackEvent::choose_pair(fb, other.into_fallback()))
                    }
                };
            }

            let repr = match acc {
                Acc::Inline(plan) if plan.arm_len == 0 && plan.nack0.is_none() => PassRepr::Empty,
                Acc::Inline(plan) => PassRepr::Inline(plan),
                Acc::Fallback(fb) => PassRepr::Fallback(fb),
            };
            Expr(repr)
        }

        #[inline]
        fn guard<'a, T: 'a>(
            self,
            f: impl FnOnce(&mut NonblockingPassInterp<B>) -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(PassRepr::Guard(Box::new(move |host| f(host).into_repr())))
        }

        #[inline]
        fn try_guard<'a, T: 'a>(
            self,
            f: impl FnOnce(&mut NonblockingPassInterp<B>) -> Result<Expr<'a, Self::ReprF, T>, B::Error> + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(PassRepr::Fallback(FallbackEvent::try_guard(move |interp| {
                f(interp).map(|e| e.into_repr().into_fallback())
            })))
        }

        #[inline]
        fn wrap<'a, This: 'a, U: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            f: impl FnOnce(This) -> U + 'a,
        ) -> Expr<'a, Self::ReprF, U> {
            let repr = match this.into_repr() {
                PassRepr::Empty => PassRepr::Empty,
                other => PassRepr::Fallback(other.into_fallback().wrap(f)),
            };
            Expr(repr)
        }

        #[inline]
        fn with_nack<'a, This: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            on_nack: impl FnOnce(&mut NonblockingPassInterp<B>, NackReason) + 'a,
        ) -> Expr<'a, Self::ReprF, This> {
            let repr = match this.into_repr() {
                PassRepr::Empty => {
                    let mut plan = PassInlinePlan::empty();
                    plan.nack0 = Some(Box::new(on_nack));
                    PassRepr::Inline(plan)
                }
                PassRepr::Inline(mut plan) if plan.nack0.is_none() => {
                    let len = usize::from(plan.arm_len);
                    for slot in &mut plan.arms[..len] {
                        if let Some(arm) = slot {
                            arm.nack_mask = 1;
                        }
                    }
                    plan.nack0 = Some(Box::new(on_nack));
                    PassRepr::Inline(plan)
                }
                other => PassRepr::Fallback(other.into_fallback().with_nack(on_nack)),
            };
            Expr(repr)
        }

        #[inline]
        fn base<'a>(
            self,
            priority: EventPriority,
            source: B::Source,
        ) -> Expr<'a, Self::ReprF, B::Payload>
        where
            B::Payload: 'a,
        {
            let mut plan = PassInlinePlan::empty();
            plan.arms[0] = Some(PassArm {
                priority,
                nack_mask: 0,
                kind: PassArmKind::Source(source),
            });
            plan.arm_len = 1;
            plan.source_map = Some(|payload| payload);
            Expr(PassRepr::Inline(plan))
        }
    }
}

impl<B: CmlBackend<Time = ()>> NonblockingPassInterp<B> {
    fn sync_inline<'a, T: 'a>(
        &mut self,
        mut plan: PassInlinePlan<'a, B, T>,
    ) -> Result<T, CmlSyncError<B::Error>>
    where
        B: 'a,
    {
        let len = usize::from(plan.arm_len);
        if len == 0 {
            if let Some(nack) = plan.nack0.take() {
                nack(self, NackReason::Closed);
            }
            return Err(CmlSyncError::NoArmedEvents);
        }

        stable_sort_by_priority(&mut plan.arms[..len], |arm| arm.priority);

        loop {
            for idx in 0..len {
                let arm = plan.arms[idx].expect("populated arm");
                match arm.kind {
                    PassArmKind::Always => {
                        if arm.nack_mask == 0
                            && let Some(nack) = plan.nack0.take()
                        {
                            nack(self, NackReason::LostChoice);
                        }
                        return Ok(plan.always_val.take().expect("always value present"));
                    }
                    PassArmKind::Source(source) => match self.0.try_poll(source, ()) {
                        Ok(Some(payload)) => {
                            if arm.nack_mask == 0
                                && let Some(nack) = plan.nack0.take()
                            {
                                nack(self, NackReason::LostChoice);
                            }
                            let map = plan.source_map.expect("source_map present");
                            return Ok(map(payload));
                        }
                        Ok(None) => {}
                        Err(err) => {
                            if let Some(nack) = plan.nack0.take() {
                                nack(self, NackReason::Unwound);
                            }
                            return Err(CmlSyncError::Backend(err));
                        }
                    },
                }
            }

            // 仅当调用方未提供保底 `always` 臂时才会进入此处；按栈数组去重源后等待。
            let first_src = plan.arms[..len].iter().find_map(|slot| match slot {
                Some(PassArm {
                    kind: PassArmKind::Source(src),
                    ..
                }) => Some(*src),
                _ => None,
            });
            let wait_res = if let Some(first) = first_src {
                let mut armed = [first; PASS_INLINE_ARMS];
                let mut armed_len = 0;
                for slot in &plan.arms[..len] {
                    if let Some(PassArm {
                        kind: PassArmKind::Source(src),
                        ..
                    }) = slot
                        && !armed[..armed_len].contains(src)
                    {
                        armed[armed_len] = *src;
                        armed_len += 1;
                    }
                }
                self.0.wait_until(None, &armed[..armed_len])
            } else {
                self.0.wait_until(None, &[])
            };
            if let Err(err) = wait_res {
                if let Some(nack) = plan.nack0.take() {
                    nack(self, NackReason::Unwound);
                }
                return Err(CmlSyncError::Backend(err));
            }
        }
    }
}

impl<B: CmlBackend<Time = ()>> CmlInterpreter for NonblockingPassInterp<B> {
    type Mod = NonblockingPassMod<B>;

    #[inline]
    fn sync<'a, T: 'a>(
        &mut self,
        expr: Expr<'a, NonblockingPassModReprFamily<B>, T>,
    ) -> Result<T, CmlSyncError<B::Error>>
    where
        Self: 'a,
        Self::Mod: 'a,
        NonblockingPassModReprFamily<B>: 'a,
    {
        let mut current = expr.into_repr();
        loop {
            match current {
                PassRepr::Empty => return Err(CmlSyncError::NoArmedEvents),
                PassRepr::Guard(f) => current = f(self),
                PassRepr::Inline(plan) => return self.sync_inline(plan),
                PassRepr::Fallback(fb) => return fb.sync(self),
            }
        }
    }
}

// ============================================================================
// 特化解释器 2：阻塞等待（`wait_reading_process_output_inner`，Time = Instant）
// ============================================================================

/// 覆盖 `wait_reading_process_output_inner` 全部 2 个 `BlockWaitSrc` + 8 个 `opt_deadline` 臂。
const BLOCK_INLINE_ARMS: usize = 10;

/// 面向阻塞等待阶段的多截止时间零堆分配 Tagless Final 解释器。
pub(super) struct BlockingWaitInterp<B>(pub B);

impl<B> Deref for BlockingWaitInterp<B> {
    type Target = B;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<B> DerefMut for BlockingWaitInterp<B> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

enum BlockingArmKind<S, Time, T> {
    Always(T),
    Deadline { at: Time, value: T },
    Source(S),
}

struct BlockingArm<S, Time, T> {
    priority: EventPriority,
    /// `0` 表示不在内联 `nack0` 作用域内，`1` 表示归属 `nack0`。
    nack_mask: u8,
    kind: BlockingArmKind<S, Time, T>,
}

pub(super) struct BlockingInlinePlan<'a, B: CmlBackend + 'a, T: 'a> {
    arms: [Option<BlockingArm<B::Source, B::Time, T>>; BLOCK_INLINE_ARMS],
    arm_len: u8,
    source_map: Option<fn(B::Payload) -> T>,
    nack0: Option<NackCb<'a, BlockingWaitInterp<B>>>,
}

impl<'a, B: CmlBackend + 'a, T: 'a> BlockingInlinePlan<'a, B, T> {
    #[inline]
    fn empty() -> Self {
        Self {
            arms: std::array::from_fn(|_| None),
            arm_len: 0,
            source_map: None,
            nack0: None,
        }
    }

    /// 检查一个已先注册的臂集合是否对新臂 `(priority, at)` 构成全时刻严格支配：
    /// 若已存在更早注册的 `Always(p <= priority)` 或 `Deadline(p <= priority, t <= at)`，
    /// 则新臂在任意 `poll_now` 下都不可能胜出且不影响 `min_deadline`。
    #[inline]
    fn is_strictly_dominated(&self, priority: EventPriority, at: Option<B::Time>) -> bool {
        let len = usize::from(self.arm_len);
        self.arms[..len].iter().any(|slot| {
            let Some(existing) = slot else {
                return false;
            };
            if existing.priority > priority {
                return false;
            }
            match (&existing.kind, at) {
                (BlockingArmKind::Always(_), _) => true,
                (BlockingArmKind::Deadline { at: existing_at, .. }, Some(new_at)) => {
                    *existing_at <= new_at
                }
                _ => false,
            }
        })
    }

    fn try_merge(&mut self, mut other: Self) -> Result<(), Self> {
        if self.nack0.is_some() && other.nack0.is_some() {
            return Err(other);
        }

        // 先统计合并后实际需要保留的臂数（跳过严格被已有更早臂支配的 Always/Deadline），
        // 避免超限时修改 `self`。
        let other_len = usize::from(other.arm_len);
        let mut needed = 0usize;
        for slot in &other.arms[..other_len] {
            let arm = slot.as_ref().expect("other populated arm");
            let dominated = match arm.kind {
                BlockingArmKind::Always(_) => self.is_strictly_dominated(arm.priority, None),
                BlockingArmKind::Deadline { at, .. } => {
                    self.is_strictly_dominated(arm.priority, Some(at))
                }
                BlockingArmKind::Source(_) => false,
            };
            if !dominated {
                needed += 1;
            }
        }
        if usize::from(self.arm_len) + needed > BLOCK_INLINE_ARMS {
            return Err(other);
        }

        if self.nack0.is_none() {
            self.nack0 = other.nack0.take();
        }
        if self.source_map.is_none() {
            self.source_map = other.source_map;
        }

        for idx in 0..other_len {
            let arm = other.arms[idx].take().expect("other populated arm");
            let dominated = match arm.kind {
                BlockingArmKind::Always(_) => self.is_strictly_dominated(arm.priority, None),
                BlockingArmKind::Deadline { at, .. } => {
                    self.is_strictly_dominated(arm.priority, Some(at))
                }
                BlockingArmKind::Source(_) => false,
            };
            if dominated {
                continue;
            }
            let pos = usize::from(self.arm_len);
            self.arms[pos] = Some(arm);
            self.arm_len += 1;
        }
        Ok(())
    }

    fn into_fallback(self) -> FallbackEvent<'a, BlockingWaitInterp<B>, B, T> {
        FallbackEvent {
            expand: Box::new(move |interp, nacks, out_arms| {
                let _ = interp;
                let inner_bit = match self.nack0 {
                    Some(cb) => nacks.push(cb)?,
                    None => 0,
                };
                let base_mask = nacks.cur_mask;
                let source_map = self.source_map;
                let len = usize::from(self.arm_len);
                let mut arms = self.arms;
                for slot in &mut arms[..len] {
                    let arm = slot.take().expect("populated arm");
                    let owner_nack_mask = if arm.nack_mask != 0 {
                        base_mask | inner_bit
                    } else {
                        base_mask
                    };
                    let kind = match arm.kind {
                        BlockingArmKind::Always(val) => {
                            SlowArmKind::Always(Box::new(move || val))
                        }
                        BlockingArmKind::Deadline { at, value } => SlowArmKind::Deadline {
                            at,
                            produce: Box::new(move || value),
                        },
                        BlockingArmKind::Source(source) => {
                            let map = source_map.expect("source_map present for source arm");
                            SlowArmKind::Source {
                                source,
                                wrap: Box::new(map),
                            }
                        }
                    };
                    out_arms.push(SlowArm {
                        priority: arm.priority,
                        owner_nack_mask,
                        kind,
                    });
                }
                Ok(())
            }),
        }
    }
}

pub(super) enum BlockingRepr<'a, B: CmlBackend + 'a, T: 'a> {
    Empty,
    Inline(BlockingInlinePlan<'a, B, T>),
    Guard(Box<dyn FnOnce(&mut BlockingWaitInterp<B>) -> Self + 'a>),
    Fallback(FallbackEvent<'a, BlockingWaitInterp<B>, B, T>),
}

impl<'a, B: CmlBackend + 'a, T: 'a> BlockingRepr<'a, B, T> {
    fn into_fallback(self) -> FallbackEvent<'a, BlockingWaitInterp<B>, B, T> {
        match self {
            Self::Empty => FallbackEvent::never(),
            Self::Inline(plan) => plan.into_fallback(),
            Self::Guard(f) => FallbackEvent {
                expand: Box::new(move |interp, nacks, arms| {
                    let inner = f(interp).into_fallback();
                    (inner.expand)(interp, nacks, arms)
                }),
            },
            Self::Fallback(fb) => fb,
        }
    }
}

module! {
    /// [`BlockingWaitInterp<B>`] 对应的 0 字节 ZST ML 模块 witness。
    pub(super) module BlockingWaitMod<B: CmlBackend> : SourceAlgebra {
        type Repr<'a, T: 'a> = BlockingRepr<'a, B, T>;
        type Host = BlockingWaitInterp<B>;
        type Time = B::Time;
        type Error = B::Error;
        type Source = B::Source;
        type Payload = B::Payload;

        #[inline]
        fn never<'a, T: 'a>(self) -> Expr<'a, Self::ReprF, T> {
            Expr(BlockingRepr::Empty)
        }

        #[inline]
        fn always<'a, T: 'a>(
            self,
            priority: EventPriority,
            value: T,
        ) -> Expr<'a, Self::ReprF, T> {
            let mut plan = BlockingInlinePlan::empty();
            plan.arms[0] = Some(BlockingArm {
                priority,
                nack_mask: 0,
                kind: BlockingArmKind::Always(value),
            });
            plan.arm_len = 1;
            Expr(BlockingRepr::Inline(plan))
        }

        #[inline]
        fn deadline<'a, T: 'a>(
            self,
            priority: EventPriority,
            at: B::Time,
            value: T,
        ) -> Expr<'a, Self::ReprF, T> {
            let mut plan = BlockingInlinePlan::empty();
            plan.arms[0] = Some(BlockingArm {
                priority,
                nack_mask: 0,
                kind: BlockingArmKind::Deadline { at, value },
            });
            plan.arm_len = 1;
            Expr(BlockingRepr::Inline(plan))
        }

        #[inline]
        fn choose<'a, T: 'a>(
            self,
            events: impl IntoIterator<Item = Expr<'a, Self::ReprF, T>>,
        ) -> Expr<'a, Self::ReprF, T> {
            enum Acc<'a, B: CmlBackend + 'a, T: 'a> {
                Inline(BlockingInlinePlan<'a, B, T>),
                Fallback(FallbackEvent<'a, BlockingWaitInterp<B>, B, T>),
            }

            let mut acc = Acc::Inline(BlockingInlinePlan::empty());
            for ev in events.into_iter().map(Expr::into_repr) {
                if matches!(ev, BlockingRepr::Empty) {
                    continue;
                }
                acc = match (acc, ev) {
                    (Acc::Inline(mut plan), BlockingRepr::Inline(other)) => match plan.try_merge(other) {
                        Ok(()) => Acc::Inline(plan),
                        Err(other) => Acc::Fallback(FallbackEvent::choose_pair(
                            plan.into_fallback(),
                            other.into_fallback(),
                        )),
                    },
                    (Acc::Inline(plan), other) => Acc::Fallback(FallbackEvent::choose_pair(
                        plan.into_fallback(),
                        other.into_fallback(),
                    )),
                    (Acc::Fallback(fb), other) => {
                        Acc::Fallback(FallbackEvent::choose_pair(fb, other.into_fallback()))
                    }
                };
            }

            let repr = match acc {
                Acc::Inline(plan) if plan.arm_len == 0 && plan.nack0.is_none() => BlockingRepr::Empty,
                Acc::Inline(plan) => BlockingRepr::Inline(plan),
                Acc::Fallback(fb) => BlockingRepr::Fallback(fb),
            };
            Expr(repr)
        }

        #[inline]
        fn guard<'a, T: 'a>(
            self,
            f: impl FnOnce(&mut BlockingWaitInterp<B>) -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(BlockingRepr::Guard(Box::new(move |host| f(host).into_repr())))
        }

        #[inline]
        fn try_guard<'a, T: 'a>(
            self,
            f: impl FnOnce(&mut BlockingWaitInterp<B>) -> Result<Expr<'a, Self::ReprF, T>, B::Error> + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(BlockingRepr::Fallback(FallbackEvent::try_guard(move |interp| {
                f(interp).map(|e| e.into_repr().into_fallback())
            })))
        }

        #[inline]
        fn wrap<'a, This: 'a, U: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            f: impl FnOnce(This) -> U + 'a,
        ) -> Expr<'a, Self::ReprF, U> {
            let repr = match this.into_repr() {
                BlockingRepr::Empty => BlockingRepr::Empty,
                other => BlockingRepr::Fallback(other.into_fallback().wrap(f)),
            };
            Expr(repr)
        }

        #[inline]
        fn with_nack<'a, This: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            on_nack: impl FnOnce(&mut BlockingWaitInterp<B>, NackReason) + 'a,
        ) -> Expr<'a, Self::ReprF, This> {
            let repr = match this.into_repr() {
                BlockingRepr::Empty => {
                    let mut plan = BlockingInlinePlan::empty();
                    plan.nack0 = Some(Box::new(on_nack));
                    BlockingRepr::Inline(plan)
                }
                BlockingRepr::Inline(mut plan) if plan.nack0.is_none() => {
                    let len = usize::from(plan.arm_len);
                    for slot in &mut plan.arms[..len] {
                        if let Some(arm) = slot {
                            arm.nack_mask = 1;
                        }
                    }
                    plan.nack0 = Some(Box::new(on_nack));
                    BlockingRepr::Inline(plan)
                }
                other => BlockingRepr::Fallback(other.into_fallback().with_nack(on_nack)),
            };
            Expr(repr)
        }

        #[inline]
        fn base<'a>(
            self,
            priority: EventPriority,
            source: B::Source,
        ) -> Expr<'a, Self::ReprF, B::Payload>
        where
            B::Payload: 'a,
        {
            let mut plan = BlockingInlinePlan::empty();
            plan.arms[0] = Some(BlockingArm {
                priority,
                nack_mask: 0,
                kind: BlockingArmKind::Source(source),
            });
            plan.arm_len = 1;
            plan.source_map = Some(|payload| payload);
            Expr(BlockingRepr::Inline(plan))
        }
    }
}

impl<B: CmlBackend> BlockingWaitInterp<B> {
    fn sync_inline<'a, T: 'a>(
        &mut self,
        mut plan: BlockingInlinePlan<'a, B, T>,
    ) -> Result<T, CmlSyncError<B::Error>>
    where
        B: 'a,
    {
        let len = usize::from(plan.arm_len);
        if len == 0 {
            if let Some(nack) = plan.nack0.take() {
                nack(self, NackReason::Closed);
            }
            return Err(CmlSyncError::NoArmedEvents);
        }

        stable_sort_by_priority(&mut plan.arms[..len], |arm| arm.priority);

        let min_deadline = plan.arms[..len]
            .iter()
            .filter_map(|slot| match slot.as_ref().expect("populated arm").kind {
                BlockingArmKind::Deadline { at, .. } => Some(at),
                BlockingArmKind::Always(_) | BlockingArmKind::Source(_) => None,
            })
            .min();

        // 在栈上零分配去重全部活跃源。
        let first_src = plan.arms[..len].iter().find_map(|slot| match slot {
            Some(BlockingArm {
                kind: BlockingArmKind::Source(src),
                ..
            }) => Some(*src),
            _ => None,
        });
        let mut armed_buf = first_src.map(|first| [first; BLOCK_INLINE_ARMS]);
        let mut armed_len = 0usize;
        if let Some(buf) = armed_buf.as_mut() {
            for slot in &plan.arms[..len] {
                if let Some(BlockingArm {
                    kind: BlockingArmKind::Source(src),
                    ..
                }) = slot
                    && !buf[..armed_len].contains(src)
                {
                    buf[armed_len] = *src;
                    armed_len += 1;
                }
            }
        }

        let mut last_wait_status: Option<WaitStatus> = None;
        let (winner_idx, winner_payload) = loop {
            let poll_now = match (last_wait_status, min_deadline) {
                (Some(WaitStatus::DeadlineElapsed), Some(target)) => self.0.now().max(target),
                _ => self.0.now(),
            };

            let mut ready = None;
            for idx in 0..len {
                let arm = plan.arms[idx].as_ref().expect("populated arm");
                match arm.kind {
                    BlockingArmKind::Always(_) => {
                        ready = Some((idx, None));
                        break;
                    }
                    BlockingArmKind::Deadline { at, .. } if poll_now >= at => {
                        ready = Some((idx, None));
                        break;
                    }
                    BlockingArmKind::Deadline { .. } => {}
                    BlockingArmKind::Source(source) => match self.0.try_poll(source, poll_now) {
                        Ok(Some(payload)) => {
                            ready = Some((idx, Some(payload)));
                            break;
                        }
                        Ok(None) => {}
                        Err(err) => {
                            if let Some(nack) = plan.nack0.take() {
                                nack(self, NackReason::Unwound);
                            }
                            return Err(CmlSyncError::Backend(err));
                        }
                    },
                }
            }

            if let Some(hit) = ready {
                break hit;
            }

            let armed_slice = armed_buf
                .as_ref()
                .map_or(&[][..], |buf| &buf[..armed_len]);
            match self.0.wait_until(min_deadline, armed_slice) {
                Ok(status) => last_wait_status = Some(status),
                Err(err) => {
                    if let Some(nack) = plan.nack0.take() {
                        nack(self, NackReason::Unwound);
                    }
                    return Err(CmlSyncError::Backend(err));
                }
            }
        };

        let winner = plan.arms[winner_idx].take().expect("winning arm");
        if winner.nack_mask == 0
            && let Some(nack) = plan.nack0.take()
        {
            nack(self, NackReason::LostChoice);
        }

        let output = match winner.kind {
            BlockingArmKind::Always(val) | BlockingArmKind::Deadline { value: val, .. } => val,
            BlockingArmKind::Source(_) => {
                let map = plan.source_map.expect("source_map present");
                map(winner_payload.expect("winning source arm carries payload"))
            }
        };
        Ok(output)
    }
}

impl<B: CmlBackend> CmlInterpreter for BlockingWaitInterp<B> {
    type Mod = BlockingWaitMod<B>;

    #[inline]
    fn sync<'a, T: 'a>(
        &mut self,
        expr: Expr<'a, BlockingWaitModReprFamily<B>, T>,
    ) -> Result<T, CmlSyncError<B::Error>>
    where
        Self: 'a,
        Self::Mod: 'a,
        BlockingWaitModReprFamily<B>: 'a,
    {
        let mut current = expr.into_repr();
        loop {
            match current {
                BlockingRepr::Empty => return Err(CmlSyncError::NoArmedEvents),
                BlockingRepr::Guard(f) => current = f(self),
                BlockingRepr::Inline(plan) => return self.sync_inline(plan),
                BlockingRepr::Fallback(fb) => return fb.sync(self),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neomacs_cml::prelude::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static COUNTING: Cell<bool> = const { Cell::new(false) };
        static REQUESTS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    }

    struct CountingAllocator;

    fn record_alloc(bytes: usize) {
        if COUNTING.try_with(Cell::get).unwrap_or(false) {
            let _ = REQUESTS.try_with(|req| {
                let (calls, total) = req.get();
                req.set((calls + 1, total + bytes));
            });
        }
    }

    // SAFETY: 仅在 `neovm-system --lib` 单测二进制中安装，原样委托给 `std::alloc::System`，
    // 仅在显式开启线程局部计数开关时记录请求次数与字节数。
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record_alloc(layout.size());
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record_alloc(layout.size());
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record_alloc(new_size);
            unsafe { System.realloc(ptr, layout, new_size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

    fn measured<T>(f: impl FnOnce() -> T) -> (T, (usize, usize)) {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                COUNTING.with(|c| c.set(false));
            }
        }
        REQUESTS.with(|r| r.set((0, 0)));
        COUNTING.with(|c| assert!(!c.replace(true)));
        let _guard = Reset;
        let out = f();
        drop(_guard);
        (out, REQUESTS.with(Cell::get))
    }

    // ---- 非阻塞轮询测试夹具（精确复刻 run_cml_nonblocking_pass 11 源 + 1 保底 + 1 nack 形态）----

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MockPassSrc {
        AfterBlockStatus,
        PostBlockRequeued,
        SpecialInput,
        TimerDue,
        CommandInputRequeued,
        CommandInputStaged,
        BeforeBlockStatus,
        TargetTerminated,
        ProcessIo,
        IncrementalHostEffect,
        IncrementalViewReady,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MockPassEv {
        Src(MockPassSrc),
        PassComplete,
    }

    #[derive(Clone)]
    struct MockPassState {
        armed_all: bool,
        ready_src: Option<MockPassSrc>,
        fail_src: Option<MockPassSrc>,
        nack_reasons: [Option<NackReason>; 8],
        nack_len: usize,
    }

    impl MockPassState {
        fn new(ready_src: Option<MockPassSrc>, fail_src: Option<MockPassSrc>) -> Self {
            Self {
                armed_all: true,
                ready_src,
                fail_src,
                nack_reasons: [None; 8],
                nack_len: 0,
            }
        }

        fn push_nack(&mut self, reason: NackReason) {
            self.nack_reasons[self.nack_len] = Some(reason);
            self.nack_len += 1;
        }

        fn nacks(&self) -> &[Option<NackReason>] {
            &self.nack_reasons[..self.nack_len]
        }
    }

    trait PassHooks {
        fn armed_all(&self) -> bool;
        fn on_process_nack(&mut self, reason: NackReason);
    }

    impl PassHooks for EventSync<MockPassState> {
        fn armed_all(&self) -> bool {
            self.0.armed_all
        }
        fn on_process_nack(&mut self, reason: NackReason) {
            self.0.push_nack(reason);
        }
    }

    impl PassHooks for NonblockingPassInterp<MockPassState> {
        fn armed_all(&self) -> bool {
            self.0.armed_all
        }
        fn on_process_nack(&mut self, reason: NackReason) {
            self.0.push_nack(reason);
        }
    }

    impl CmlBackend for MockPassState {
        type Time = ();
        type Source = MockPassSrc;
        type Payload = MockPassEv;
        type Error = &'static str;

        fn now(&mut self) {}

        fn try_poll(
            &mut self,
            source: MockPassSrc,
            _now: (),
        ) -> Result<Option<MockPassEv>, &'static str> {
            if self.fail_src == Some(source) {
                return Err("poll-err");
            }
            Ok((self.ready_src == Some(source)).then_some(MockPassEv::Src(source)))
        }

        fn wait_until(
            &mut self,
            _min_deadline: Option<()>,
            _armed_sources: &[MockPassSrc],
        ) -> Result<WaitStatus, &'static str> {
            unreachable!("nonblocking pass never blocks")
        }
    }

    fn build_nonblocking_pass_program<'a, M>(c: M) -> Expr<'a, M::ReprF, MockPassEv>
    where
        M: SourceAlgebra<Source = MockPassSrc, Payload = MockPassEv>
            + CmlAlgebra<Time = (), Error = &'static str>
            + 'a,
        M::Host: PassHooks,
        M::ReprF: 'a,
    {
        c.guard(move |b| {
            let all = b.armed_all();
            c.choose([
                c.opt(all.then(|| c.base(EventPriority::UserInput, MockPassSrc::AfterBlockStatus))),
                c.opt(
                    all.then(|| c.base(EventPriority::UserInput, MockPassSrc::PostBlockRequeued)),
                ),
                c.opt(
                    all.then(|| {
                        c.base(EventPriority::SystemNotification, MockPassSrc::SpecialInput)
                    }),
                ),
                c.opt(all.then(|| c.base(EventPriority::Timer, MockPassSrc::TimerDue))),
                c.base(EventPriority::Timer, MockPassSrc::CommandInputRequeued),
                c.opt(all.then(|| c.base(EventPriority::Timer, MockPassSrc::CommandInputStaged))),
                c.opt(
                    all.then(|| c.base(EventPriority::ProcessIo, MockPassSrc::BeforeBlockStatus)),
                ),
                c.opt(all.then(|| {
                    c.choose([
                        c.base(EventPriority::ProcessIo, MockPassSrc::TargetTerminated),
                        c.with_nack(
                            c.base(EventPriority::ProcessIo, MockPassSrc::ProcessIo),
                            |b, reason| b.on_process_nack(reason),
                        ),
                    ])
                })),
                c.opt(all.then(|| {
                    c.base(EventPriority::ProcessIo, MockPassSrc::IncrementalHostEffect)
                })),
                c.opt(all.then(|| {
                    c.base(EventPriority::Render, MockPassSrc::IncrementalViewReady)
                })),
                c.always(EventPriority::Render, MockPassEv::PassComplete),
            ])
        })
    }

    #[test]
    fn nonblocking_pass_interp_is_strictly_zero_alloc_and_matches_default_event() {
        assert!(
            std::mem::size_of::<PassRepr<'_, MockPassState, MockPassEv>>() <= 128,
            "PassRepr must remain stack-compact, got {} bytes",
            std::mem::size_of::<PassRepr<'_, MockPassState, MockPassEv>>()
        );

        let scenarios = [
            (Some(MockPassSrc::TimerDue), None),
            (Some(MockPassSrc::ProcessIo), None),
            (Some(MockPassSrc::IncrementalHostEffect), None),
            (Some(MockPassSrc::IncrementalViewReady), None),
            (None, None),
            (None, Some(MockPassSrc::SpecialInput)),
        ];

        for (ready, fail) in scenarios {
            let mut default_interp = EventSync(MockPassState::new(ready, fail));
            let (default_res, (default_calls, _)) = measured(|| {
                default_interp.sync(build_nonblocking_pass_program(EventSyncMod::NEW))
            });
            assert!(
                default_calls > 0,
                "default Event interpreter should allocate on 12-arm choose"
            );

            let mut fast_interp = NonblockingPassInterp(MockPassState::new(ready, fail));
            let (fast_res, (fast_calls, fast_bytes)) = measured(|| {
                fast_interp.sync(build_nonblocking_pass_program(NonblockingPassMod::NEW))
            });

            assert_eq!(fast_res, default_res);
            assert_eq!(fast_interp.0.nacks(), default_interp.0.nacks());
            assert_eq!(
                (fast_calls, fast_bytes),
                (0, 0),
                "NonblockingPassInterp must perform 0 heap allocations for ready={ready:?} fail={fail:?}"
            );
        }

        // never().with_nack(...) 也必须 0 堆分配并触发 NackReason::Closed。
        let mut fast_empty = NonblockingPassInterp(MockPassState::new(None, None));
        let (res, allocs) = measured(|| {
            let c = NonblockingPassMod::<MockPassState>::NEW;
            fast_empty.sync(c.with_nack(c.never::<MockPassEv>(), |b, r| b.on_process_nack(r)))
        });
        assert_eq!(res, Err(CmlSyncError::NoArmedEvents));
        assert_eq!(fast_empty.0.nacks(), &[Some(NackReason::Closed)]);
        assert_eq!(allocs, (0, 0));
    }

    // ---- 阻塞等待测试夹具（精确复刻 wait_reading_process_output_inner 2 源 + 8 deadline 形态）----

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MockBlockSrc {
        PendingQuitChar,
        OsBlock,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MockBlockTurn {
        ImmediateQuit,
        Deadline(&'static str),
        Blocked,
    }

    #[derive(Clone, Copy)]
    enum MockWaitBehavior {
        WakeOsBlock(u64),
        AdvanceToDeadline,
    }

    #[derive(Clone)]
    struct MockBlockState {
        now: u64,
        quit_ready: bool,
        os_ready: bool,
        wait_behavior: MockWaitBehavior,
        last_wait: Option<(Option<u64>, [Option<MockBlockSrc>; 2], usize)>,
    }

    impl MockBlockState {
        fn new(now: u64, quit_ready: bool, wait_behavior: MockWaitBehavior) -> Self {
            Self {
                now,
                quit_ready,
                os_ready: false,
                wait_behavior,
                last_wait: None,
            }
        }
    }

    impl CmlBackend for MockBlockState {
        type Time = u64;
        type Source = MockBlockSrc;
        type Payload = MockBlockTurn;
        type Error = &'static str;

        fn now(&mut self) -> u64 {
            self.now
        }

        fn try_poll(
            &mut self,
            source: MockBlockSrc,
            _now: u64,
        ) -> Result<Option<MockBlockTurn>, &'static str> {
            match source {
                MockBlockSrc::PendingQuitChar => {
                    Ok(self.quit_ready.then_some(MockBlockTurn::ImmediateQuit))
                }
                MockBlockSrc::OsBlock => Ok(self.os_ready.then_some(MockBlockTurn::Blocked)),
            }
        }

        fn wait_until(
            &mut self,
            min_deadline: Option<u64>,
            armed_sources: &[MockBlockSrc],
        ) -> Result<WaitStatus, &'static str> {
            let mut copy = [None; 2];
            for (slot, src) in copy.iter_mut().zip(armed_sources.iter().copied()) {
                *slot = Some(src);
            }
            self.last_wait = Some((min_deadline, copy, armed_sources.len()));
            match self.wait_behavior {
                MockWaitBehavior::WakeOsBlock(at) => {
                    self.now = self.now.max(at);
                    self.os_ready = true;
                    Ok(WaitStatus::Woke)
                }
                MockWaitBehavior::AdvanceToDeadline => {
                    let target = min_deadline.expect("deadline required");
                    self.now = self.now.max(target);
                    Ok(WaitStatus::DeadlineElapsed)
                }
            }
        }
    }

    fn build_blocking_wait_program<'a, M>(
        c: M,
        deadlines: [Option<u64>; 8],
    ) -> Expr<'a, M::ReprF, MockBlockTurn>
    where
        M: SourceAlgebra<Source = MockBlockSrc, Payload = MockBlockTurn>
            + CmlAlgebra<Time = u64, Error = &'static str>
            + 'a,
        M::ReprF: 'a,
    {
        c.choose([
            c.base(EventPriority::Critical, MockBlockSrc::PendingQuitChar),
            c.base(EventPriority::UserInput, MockBlockSrc::OsBlock),
            c.opt_deadline(
                EventPriority::Timer,
                deadlines[0],
                MockBlockTurn::Deadline("caller"),
            ),
            c.opt_deadline(
                EventPriority::Timer,
                deadlines[1],
                MockBlockTurn::Deadline("key-echo"),
            ),
            c.opt_deadline(
                EventPriority::Timer,
                deadlines[2],
                MockBlockTurn::Deadline("auto-save"),
            ),
            c.opt_deadline(
                EventPriority::Timer,
                deadlines[3],
                MockBlockTurn::Deadline("coalesce"),
            ),
            c.opt_deadline(
                EventPriority::Timer,
                deadlines[4],
                MockBlockTurn::Deadline("gnu-timer"),
            ),
            c.opt_deadline(
                EventPriority::ProcessIo,
                deadlines[5],
                MockBlockTurn::Deadline("periodic-poll"),
            ),
            c.opt_deadline(
                EventPriority::ProcessIo,
                deadlines[6],
                MockBlockTurn::Deadline("adaptive-read"),
            ),
            c.opt_deadline(
                EventPriority::Render,
                deadlines[7],
                MockBlockTurn::Deadline("display-idle"),
            ),
        ])
    }

    #[test]
    fn blocking_wait_interp_is_strictly_zero_alloc_and_matches_default_event() {
        let cases = [
            // 1. P0 Quit 立即抢占
            (
                0,
                true,
                MockWaitBehavior::AdvanceToDeadline,
                [
                    Some(50),
                    Some(40),
                    Some(30),
                    Some(20),
                    Some(10),
                    Some(15),
                    Some(25),
                    Some(5),
                ],
            ),
            // 2. 全部未到期 -> 聚合最早 min_deadline=5 (Render) 唤醒结算
            (
                0,
                false,
                MockWaitBehavior::AdvanceToDeadline,
                [
                    Some(50),
                    Some(40),
                    Some(30),
                    Some(20),
                    Some(10),
                    Some(15),
                    Some(25),
                    Some(5),
                ],
            ),
            // 3. 全部已过期（now=100）-> 同优先级按注册顺序保序，caller (at=90) 必须赢过 gnu-timer (at=10)
            (
                100,
                false,
                MockWaitBehavior::AdvanceToDeadline,
                [
                    Some(90),
                    Some(80),
                    Some(70),
                    Some(60),
                    Some(10),
                    Some(5),
                    Some(3),
                    Some(1),
                ],
            ),
            // 4. OsBlock 在最短截止前被外部唤醒
            (
                0,
                false,
                MockWaitBehavior::WakeOsBlock(8),
                [
                    Some(50),
                    Some(40),
                    Some(30),
                    Some(20),
                    Some(10),
                    Some(15),
                    Some(25),
                    Some(12),
                ],
            ),
        ];

        for (now, quit, behavior, deadlines) in cases {
            let mut default_interp = EventSync(MockBlockState::new(now, quit, behavior));
            let (default_res, (default_calls, _)) = measured(|| {
                default_interp.sync(build_blocking_wait_program(EventSyncMod::NEW, deadlines))
            });
            assert!(
                default_calls > 0,
                "default Event interpreter should allocate on 10-arm choose"
            );

            let mut fast_interp = BlockingWaitInterp(MockBlockState::new(now, quit, behavior));
            let (fast_res, (fast_calls, fast_bytes)) = measured(|| {
                fast_interp.sync(build_blocking_wait_program(BlockingWaitMod::NEW, deadlines))
            });

            assert_eq!(fast_res, default_res);
            assert_eq!(fast_interp.0.last_wait, default_interp.0.last_wait);
            assert_eq!(
                (fast_calls, fast_bytes),
                (0, 0),
                "BlockingWaitInterp must perform 0 heap allocations (now={now}, quit={quit})"
            );
        }
    }

    #[test]
    fn specialized_interpreters_fallback_preserves_full_cml_algebra_semantics() {
        // 1. 嵌套多层 with_nack + 捕获型 wrap + 内部 guard：验证 NonblockingPassInterp 与默认 Event 完全等价。
        fn complex_pass<'a, M>(
            c: M,
            prefix: String,
            wrap_hits: Rc<RefCell<usize>>,
        ) -> Expr<'a, M::ReprF, String>
        where
            M: SourceAlgebra<Source = MockPassSrc, Payload = MockPassEv>
                + CmlAlgebra<Time = (), Error = &'static str>
                + 'a,
            M::Host: PassHooks,
            M::ReprF: 'a,
        {
            let hits_loser = Rc::clone(&wrap_hits);
            let hits_outer = Rc::clone(&wrap_hits);
            let winner_arm = c.wrap(
                c.with_nack(
                    c.base(EventPriority::UserInput, MockPassSrc::AfterBlockStatus),
                    |b, r| b.on_process_nack(r),
                ),
                move |ev| format!("{prefix}:{ev:?}"),
            );
            let loser_arm = c.with_nack(
                c.wrap(
                    c.with_nack(
                        c.always(EventPriority::Render, "fallback"),
                        |b, r| b.on_process_nack(r),
                    ),
                    move |s| {
                        *hits_loser.borrow_mut() += 1;
                        s.to_string()
                    },
                ),
                |b, r| b.on_process_nack(r),
            );
            let guarded_never = c.with_nack(
                c.guard(move |_| c.never::<String>()),
                |b, r| b.on_process_nack(r),
            );
            c.wrap(
                c.choose([winner_arm, loser_arm, guarded_never]),
                move |s| {
                    *hits_outer.borrow_mut() += 1;
                    format!("{s}!")
                },
            )
        }

        let hits_default = Rc::new(RefCell::new(0));
        let mut default_p = EventSync(MockPassState::new(
            Some(MockPassSrc::AfterBlockStatus),
            None,
        ));
        let default_out = default_p
            .sync(complex_pass(
                EventSyncMod::NEW,
                "p".to_string(),
                Rc::clone(&hits_default),
            ))
            .unwrap();

        let hits_fast = Rc::new(RefCell::new(0));
        let mut fast_p = NonblockingPassInterp(MockPassState::new(
            Some(MockPassSrc::AfterBlockStatus),
            None,
        ));
        let fast_out = fast_p
            .sync(complex_pass(
                NonblockingPassMod::NEW,
                "p".to_string(),
                Rc::clone(&hits_fast),
            ))
            .unwrap();

        assert_eq!(fast_out, default_out);
        assert_eq!(*hits_fast.borrow(), 1);
        assert_eq!(*hits_fast.borrow(), *hits_default.borrow());
        assert_eq!(fast_p.0.nacks(), default_p.0.nacks());
        assert_eq!(fast_p.0.nacks().len(), 3);

        // 2. 超过 10 臂溢出的 BlockingWaitInterp + losing always 带 with_nack。
        let mut fast_b = BlockingWaitInterp(MockBlockState::new(
            0,
            false,
            MockWaitBehavior::AdvanceToDeadline,
        ));
        let nack_log = Rc::new(RefCell::new(Vec::new()));
        let nl1 = Rc::clone(&nack_log);
        let nl2 = Rc::clone(&nack_log);
        let c = BlockingWaitMod::<MockBlockState>::NEW;
        let mut arms = Vec::new();
        for i in 0..14_u64 {
            arms.push(c.deadline(EventPriority::Timer, 100 - i, i));
        }
        arms.push(c.with_nack(
            c.always(EventPriority::Render, 999),
            move |_, r| nl1.borrow_mut().push(("render", r)),
        ));
        arms.push(c.with_nack(
            c.always(EventPriority::Critical, 777),
            move |_, r| nl2.borrow_mut().push(("critical", r)),
        ));
        assert_eq!(fast_b.sync(c.choose(arms)).unwrap(), 777);
        assert_eq!(*nack_log.borrow(), vec![("render", NackReason::LostChoice)]);
    }
}
