//! 一等值 Concurrent ML (`CML`) 组合子引擎与单线程优先级调度器。
//!
//! 为 Neomacs 单线程事件循环与底层 `wait_reading_process_output` / `read_char`
//! 提供真正的一等可组合事件抽象：
//! - [`NackGuard`]：纵向单作用域线性负确认 RAII 守卫，覆盖早退、`Flow` 展开与 panic；
//! - [`Event`]：类型擦除的一等 CML 事件值，可在 `sync()` 外部自由构造、存储、跨函数返回，
//!   并通过 `always`、`never`、`base`、`deadline`、`choose`、`guard`、`try_guard`、
//!   可捕获闭包的 `wrap` 以及就地闭包式 `with_nack`（支持 64 层 `u64` 位掩码嵌套）任意组合；
//! - [`Event::sync`]：严格执行四步纯 Rust 调度（Step 1 懒展开 -> Step 2 按
//!   [`EventPriority`] 稳定轮询 -> Step 3 汇总 `min_deadline` 与去重源阻塞 -> Step 4a
//!   按 LIFO 逆序触发落败子树 `NackReason::LostChoice` -> Step 4b 仅对唯一胜出臂执行
//!   `wrap`），Step 5 Lisp 安全点严格留在 `sync()` 之外；
//! - [`CmlAlgebra`] / [`SourceAlgebra`] / [`CmlInterpreter`] / [`EventSyncMod`] / [`Expr`]：基于
//!   [`neomacs_mlmod`]（`signature!` / `module!`）与 [`neomacs_tagless`] 构建的 ZST ML 模块
//!   Tagless Final 代数层，由 0 字节 `Copy` 模块 witness 统一构造、[`Expr<'a, F, T>`] 仅绑定表示家族、
//!   [`EventSync<B>`] 作为任意 [`CmlBackend`] 的标准同步求值宿主。

use smallvec::SmallVec;
use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

pub use neomacs_mlmod::{
    AsBrand, Branded, Compose, Family1, FamilyLt1, FreshFamily, Guard, InvariantBrand, mdl, module,
    sig, signature, with_fresh,
};
pub use neomacs_tagless::{Bound, Expr, tagless_do};

/// 给定 [`CmlInterpreter`] 宿主，投影其对应的 0 字节 `Copy` ZST 模块 witness 类型。
pub type Cml<Interp> = <Interp as CmlInterpreter>::Mod;

/// 单次 `Event::sync` 内支持的 `with_nack` 作用域上限（对应 `u64` 位掩码宽度）。
pub const MAX_NACK_SCOPES: usize = 64;

/// CML 多路选择（`choose`）的显式事件优先级层级（数值越小优先级越高）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EventPriority {
    /// P0 最高优先级：挂起 `C-g`、退出请求与未屏蔽中断信号。
    Critical = 0,
    /// P1 交互用户输入：键盘、宏、`unread-command-events`、IME 提交与目标进程终止排空。
    UserInput = 1,
    /// P2 系统状态与前端事件：窗口焦点/缩放、线程事件、`file-notify`、`dbus` 与 `eval_tasks`。
    SystemNotification = 2,
    /// P3 定时器域：调用者超时、回显、自动保存、重绘合并与 GNU 普通/空闲定时器。
    Timer = 3,
    /// P4 进程 I/O 域：子进程状态通知（Sentinel）、TLS 握手、进程读写（Filter/Accept）与轮询补偿。
    ProcessIo = 4,
    /// P5 最低优先级：显示空闲维护、`MINIMUM` 排空收敛、帧重绘与动画步进。
    Render = 5,
}

/// CML `with_nack` 负确认回调触发原因。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NackReason {
    /// 同级 `choose` 竞争中另一分支胜出，当前分支落败被负确认。
    LostChoice,
    /// 显式取消（例如用户按 `C-g` 或被更高优先级分支抢占）。
    Cancelled,
    /// 等待超时（例如防抖或读键超时）。
    TimedOut,
    /// 作用域因异常控制流（Lisp `signal`/`throw` 等）非局部展开而退出。
    Unwound,
    /// 输入流结束、宏耗尽、无可执行分支或对应窗口/宿主关闭。
    Closed,
}

/// 零堆分配、栈托管的纵向单作用域 CML `withNack` RAII 守卫。
///
/// - 正常完成调用 [`Self::commit`]：抑制 `on_nack` 并交回内部状态 `S`；
/// - 显式取消调用 [`Self::cancel`]：按给定 [`NackReason`] 触发一次 `on_nack`；
/// - 任意早退 / `?` / `Flow` 展开丢弃：[`Drop`] 自动按预设（默认 `Unwound`）触发一次 `on_nack`。
#[must_use = "NackGuard 必须被持有直至作用域结束并显式 commit() 或 cancel()"]
pub struct NackGuard<S, F: FnOnce(S, NackReason)> {
    inner: Option<(S, F)>,
    default_reason: NackReason,
}

impl<S, F: FnOnce(S, NackReason)> NackGuard<S, F> {
    #[inline]
    pub fn new(state: S, on_nack: F) -> Self {
        Self {
            inner: Some((state, on_nack)),
            default_reason: NackReason::Unwound,
        }
    }

    #[inline]
    pub fn state(&self) -> &S {
        &self.inner.as_ref().expect("NackGuard settled").0
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut S {
        &mut self.inner.as_mut().expect("NackGuard settled").0
    }

    #[inline]
    pub fn set_default_nack_reason(&mut self, reason: NackReason) {
        self.default_reason = reason;
    }

    #[inline]
    pub fn commit(mut self) -> S {
        self.inner.take().expect("NackGuard committed twice").0
    }

    #[inline]
    pub fn cancel(mut self, reason: NackReason) {
        if let Some((state, on_nack)) = self.inner.take() {
            on_nack(state, reason);
        }
    }
}

impl<S, F: FnOnce(S, NackReason)> Drop for NackGuard<S, F> {
    #[inline]
    fn drop(&mut self) {
        if let Some((state, on_nack)) = self.inner.take() {
            on_nack(state, self.default_reason);
        }
    }
}

/// [`CmlBackend::wait_until`] 的单次阻塞返回状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitStatus {
    /// 事件源或外部唤醒触发，回到 Step 2 按优先级重新轮询。
    Woke,
    /// 到达最早截止时间 `min_deadline`，回到 Step 2 结算到期时间臂。
    DeadlineElapsed,
}

/// [`Event::sync`] 错误类型。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CmlSyncError<E> {
    /// 后端在 `try_guard`、`try_poll` 或 `wait_until` 中返回错误（已按 LIFO 触发 `Unwound`）。
    Backend(E),
    /// 展开后没有任何可执行臂（例如仅含 `never`；已按 LIFO 触发 `Closed`）。
    NoArmedEvents,
    /// 单次 `sync()` 内 `with_nack` 超过 64 层上限（已按 LIFO 触发 `Unwound`）。
    TooManyNackScopes,
}

/// 跨线程无锁唤醒句柄：后台工作线程产出增量结果或 HostEffect 请求时，
/// 用于唤醒正在 OS 休眠的主事件循环（`ControlWake`）或同步试等阻塞点（`Condvar`）。
///
/// 契约：实现必须幂等、非阻塞、绝不触发任何 Lisp 或重锁。
pub trait WakeNotifier: Send + Sync + std::fmt::Debug {
    fn wake(&self);
}

impl<W: WakeNotifier + ?Sized> WakeNotifier for std::sync::Arc<W> {
    #[inline]
    fn wake(&self) {
        (**self).wake();
    }
}

/// CML 同步等待后端：仅绑定时钟、事件源轮询与阻塞原语；负确认逻辑由调用方在 `with_nack` 就地闭包声明。
pub trait CmlBackend {
    type Time: Copy + Ord + std::fmt::Debug;
    type Source: Copy + Eq + std::fmt::Debug;
    type Payload;
    type Error;

    fn now(&mut self) -> Self::Time;

    fn try_poll(
        &mut self,
        source: Self::Source,
        now: Self::Time,
    ) -> Result<Option<Self::Payload>, Self::Error>;

    fn wait_until(
        &mut self,
        min_deadline: Option<Self::Time>,
        armed_sources: &[Self::Source],
    ) -> Result<WaitStatus, Self::Error>;
}

type NackCallback<'a, B> = Box<dyn FnOnce(&mut B, NackReason) + 'a>;

struct NackTable<'a, B: CmlBackend + 'a> {
    callbacks: SmallVec<[Option<NackCallback<'a, B>>; 8]>,
    cur_mask: u64,
    all_mask: u64,
}

impl<'a, B: CmlBackend + 'a> NackTable<'a, B> {
    fn new() -> Self {
        Self {
            callbacks: SmallVec::new(),
            cur_mask: 0,
            all_mask: 0,
        }
    }

    fn push(&mut self, cb: NackCallback<'a, B>) -> Result<u64, CmlSyncError<B::Error>> {
        if self.callbacks.len() >= MAX_NACK_SCOPES {
            return Err(CmlSyncError::TooManyNackScopes);
        }
        let bit = self.callbacks.len() as u32;
        self.callbacks.push(Some(cb));
        let bit_mask = 1_u64 << bit;
        self.all_mask |= bit_mask;
        Ok(bit_mask)
    }

    fn fire_lifo(&mut self, backend: &mut B, mask: u64, reason: NackReason) {
        if mask == 0 {
            return;
        }
        for bit in (0..self.callbacks.len()).rev() {
            if (mask & (1_u64 << bit)) != 0
                && let Some(cb) = self.callbacks[bit].take()
            {
                cb(backend, reason);
            }
        }
    }
}

enum ArmKind<'a, B: CmlBackend + 'a, T: 'a> {
    Always(Box<dyn FnOnce() -> T + 'a>),
    Deadline {
        at: B::Time,
        produce: Box<dyn FnOnce() -> T + 'a>,
    },
    Source {
        source: B::Source,
        wrap: Box<dyn FnOnce(B::Payload) -> T + 'a>,
    },
}

struct ArmedBranch<'a, B: CmlBackend + 'a, T: 'a> {
    priority: EventPriority,
    owner_nack_mask: u64,
    kind: ArmKind<'a, B, T>,
}

impl<'a, B: CmlBackend + 'a, T: 'a> ArmedBranch<'a, B, T> {
    fn map_output<U: 'a>(self, f: impl FnOnce(T) -> U + 'a) -> ArmedBranch<'a, B, U> {
        let kind = match self.kind {
            ArmKind::Always(prod) => ArmKind::Always(Box::new(move || f(prod()))),
            ArmKind::Deadline { at, produce } => ArmKind::Deadline {
                at,
                produce: Box::new(move || f(produce())),
            },
            ArmKind::Source { source, wrap } => ArmKind::Source {
                source,
                wrap: Box::new(move |payload| f(wrap(payload))),
            },
        };
        ArmedBranch {
            priority: self.priority,
            owner_nack_mask: self.owner_nack_mask,
            kind,
        }
    }
}

type ArmList<'a, B, T> = SmallVec<[ArmedBranch<'a, B, T>; 8]>;

type ExpandFn<'a, B, T> = Box<
    dyn FnOnce(&mut B, &mut NackTable<'a, B>, &mut ArmList<'a, B, T>) -> Result<(), CmlSyncError<<B as CmlBackend>::Error>>
        + 'a,
>;

/// 真正的一等 Concurrent ML 事件值。
///
/// 与泛型 AST 方案不同，`Event<'a, B, T>` 经单次类型擦除装箱后类型完全扁平：
/// 可在 `sync()` 外部自由构造、作为函数返回值传递、放入 `Vec` 动态拼装，
/// 支持捕获局部变量的 `.wrap(...)` 与就地声明回滚闭包的 `.with_nack(...)`。
pub struct Event<'a, B: CmlBackend + 'a, T: 'a> {
    expand: ExpandFn<'a, B, T>,
}

impl<'a, B: CmlBackend + 'a, T: 'a> Event<'a, B, T> {
    /// 永不就绪事件（`choose` 幺元，展开时零臂剪枝）。
    pub fn never() -> Self {
        Self {
            expand: Box::new(|_, _, _| Ok(())),
        }
    }

    /// 立即就绪事件（CML `always`）。
    pub fn always(priority: EventPriority, value: T) -> Self {
        Self {
            expand: Box::new(move |_, nacks, arms| {
                arms.push(ArmedBranch {
                    priority,
                    owner_nack_mask: nacks.cur_mask,
                    kind: ArmKind::Always(Box::new(move || value)),
                });
                Ok(())
            }),
        }
    }

    /// 单调时钟截止事件（CML `atTimeEvt`）。
    pub fn deadline(priority: EventPriority, at: B::Time, value: T) -> Self {
        Self {
            expand: Box::new(move |_, nacks, arms| {
                arms.push(ArmedBranch {
                    priority,
                    owner_nack_mask: nacks.cur_mask,
                    kind: ArmKind::Deadline {
                        at,
                        produce: Box::new(move || value),
                    },
                });
                Ok(())
            }),
        }
    }

    /// 可选截止事件：`None` 等价于 [`Self::never`]。
    pub fn opt_deadline(priority: EventPriority, at: Option<B::Time>, value: T) -> Self {
        match at {
            Some(at) => Self::deadline(priority, at, value),
            None => Self::never(),
        }
    }

    /// 可选事件：`None` 等价于 [`Self::never`]。
    pub fn opt(event: Option<Self>) -> Self {
        event.unwrap_or_else(Self::never)
    }

    /// 多路互斥选择（CML `choose`）：接受任意长度事件序列（数组或 `Vec`）。
    pub fn choose(events: impl IntoIterator<Item = Self>) -> Self {
        let list: SmallVec<[Self; 8]> = events.into_iter().collect();
        Self {
            expand: Box::new(move |backend, nacks, arms| {
                for ev in list {
                    (ev.expand)(backend, nacks, arms)?;
                }
                Ok(())
            }),
        }
    }

    /// 懒求值事件构造（CML `guard`）：闭包仅在 [`Self::sync`] Step 1 才执行。
    pub fn guard(f: impl FnOnce(&mut B) -> Self + 'a) -> Self {
        Self {
            expand: Box::new(move |backend, nacks, arms| {
                let ev = f(backend);
                (ev.expand)(backend, nacks, arms)
            }),
        }
    }

    /// 可失败懒求值事件构造：若 `f` 返回 `Err(e)`，所有已注册 `with_nack` 按 LIFO 触发 `Unwound`。
    pub fn try_guard(f: impl FnOnce(&mut B) -> Result<Self, B::Error> + 'a) -> Self {
        Self {
            expand: Box::new(move |backend, nacks, arms| {
                let ev = f(backend).map_err(CmlSyncError::Backend)?;
                (ev.expand)(backend, nacks, arms)
            }),
        }
    }

    /// 胜出后纯变换（CML `wrap`）：支持捕获局部变量，且严格仅对唯一胜出臂执行一次。
    pub fn wrap<U: 'a>(self, f: impl FnOnce(T) -> U + 'a) -> Event<'a, B, U> {
        let inner = self.expand;
        Event {
            expand: Box::new(move |backend, nacks, out_arms| {
                let mut sub_arms = SmallVec::new();
                inner(backend, nacks, &mut sub_arms)?;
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

    /// 就地负确认作用域（CML `withNack`）：支持任意嵌套并穿透 `wrap` / `choose` / `guard`；
    /// 仅当胜出臂不属于当前子树（或同步因错误/空集退出）时按全局 LIFO 逆序调用 `on_nack`。
    pub fn with_nack(self, on_nack: impl FnOnce(&mut B, NackReason) + 'a) -> Self {
        let inner = self.expand;
        Self {
            expand: Box::new(move |backend, nacks, arms| {
                let bit_mask = nacks.push(Box::new(on_nack))?;
                let prev = nacks.cur_mask;
                nacks.cur_mask = prev | bit_mask;
                let res = inner(backend, nacks, arms);
                nacks.cur_mask = prev;
                res
            }),
        }
    }

    /// 同步执行事件（DESIGN §3.3 Step 1–4；Step 5 Lisp 安全点严格留给调用方）。
    pub fn sync(self, backend: &mut B) -> Result<T, CmlSyncError<B::Error>> {
        let mut nacks = NackTable::<B>::new();
        let mut arms = ArmList::<B, T>::new();

        // Step 1: Expand & Guard（懒展开事件树与 with_nack 位掩码）
        if let Err(err) = (self.expand)(backend, &mut nacks, &mut arms) {
            let all = nacks.all_mask;
            nacks.fire_lifo(backend, all, NackReason::Unwound);
            return Err(err);
        }

        if arms.is_empty() {
            let all = nacks.all_mask;
            nacks.fire_lifo(backend, all, NackReason::Closed);
            return Err(CmlSyncError::NoArmedEvents);
        }

        // 按 EventPriority 稳定排序（同优先级严格保持注册顺序）。
        arms.sort_by_key(|arm| arm.priority);

        let min_deadline = arms
            .iter()
            .filter_map(|arm| match arm.kind {
                ArmKind::Deadline { at, .. } => Some(at),
                ArmKind::Always(_) | ArmKind::Source { .. } => None,
            })
            .min();
        let mut armed_sources = SmallVec::<[B::Source; 8]>::new();
        for arm in &arms {
            if let ArmKind::Source { source, .. } = arm.kind
                && !armed_sources.contains(&source)
            {
                armed_sources.push(source);
            }
        }

        let mut last_wait_status: Option<WaitStatus> = None;

        // Step 2 (Priority Poll) <-> Step 3 (Arm & OS Wait)
        let (winner_idx, winner_payload) = loop {
            let poll_now = match (last_wait_status, min_deadline) {
                (Some(WaitStatus::DeadlineElapsed), Some(target)) => backend.now().max(target),
                _ => backend.now(),
            };

            let mut ready = None;
            for (idx, arm) in arms.iter().enumerate() {
                match arm.kind {
                    ArmKind::Always(_) => {
                        ready = Some((idx, None));
                        break;
                    }
                    ArmKind::Deadline { at, .. } if poll_now >= at => {
                        ready = Some((idx, None));
                        break;
                    }
                    ArmKind::Deadline { .. } => {}
                    ArmKind::Source { source, .. } => match backend.try_poll(source, poll_now) {
                        Ok(Some(payload)) => {
                            ready = Some((idx, Some(payload)));
                            break;
                        }
                        Ok(None) => {}
                        Err(err) => {
                            let all = nacks.all_mask;
                            nacks.fire_lifo(backend, all, NackReason::Unwound);
                            return Err(CmlSyncError::Backend(err));
                        }
                    },
                }
            }

            if let Some(hit) = ready {
                break hit;
            }

            // Step 3: 统一按最早截止时刻与去重活跃源阻塞
            match backend.wait_until(min_deadline, &armed_sources) {
                Ok(status) => last_wait_status = Some(status),
                Err(err) => {
                    let all = nacks.all_mask;
                    nacks.fire_lifo(backend, all, NackReason::Unwound);
                    return Err(CmlSyncError::Backend(err));
                }
            }
        };

        // Step 4a: 严格按 LIFO 逆序负确认所有落败子树
        let winner = arms.swap_remove(winner_idx);
        let lost_mask = nacks.all_mask & !winner.owner_nack_mask;
        nacks.fire_lifo(backend, lost_mask, NackReason::LostChoice);

        // Step 4b: 仅对唯一胜出臂执行 wrap 变换并返回强类型结果
        let output = match winner.kind {
            ArmKind::Always(prod) | ArmKind::Deadline { produce: prod, .. } => prod(),
            ArmKind::Source { wrap, .. } => {
                wrap(winner_payload.expect("winning source arm carries payload"))
            }
        };
        Ok(output)
    }
}

impl<'a, B: CmlBackend + 'a> Event<'a, B, B::Payload>
where
    B::Payload: 'a,
{
    /// 基础事件源（CML `base`），产出 `B::Payload`，可继续链式 `.wrap(...)` 变换。
    pub fn base(priority: EventPriority, source: B::Source) -> Self {
        Self {
            expand: Box::new(move |_, nacks, arms| {
                arms.push(ArmedBranch {
                    priority,
                    owner_nack_mask: nacks.cur_mask,
                    kind: ArmKind::Source {
                        source,
                        wrap: Box::new(|payload| payload),
                    },
                });
                Ok(())
            }),
        }
    }
}

signature! {
    /// CML 核心 Tagless Final 代数签名（0 字节 `Copy` ZST 模块 witness）。
    ///
    /// - `Repr<'a, T>` 自动抽取为标准 [`FamilyLt1`] 关联类型 `ReprF`，跨 `EndoFunctor` 零转换互通；
    /// - `Host` 指向外部 `&mut` 求值宿主（如 [`EventSync<B>`]），使模块 witness 本身保持严格 0 字节 ZST；
    /// - `opt` / `opt_deadline` 作为签名默认方法（open recursion），不再需要独立外挂 trait。
    pub sig CmlAlgebra {
        type Repr<'a, T: 'a>;
        type Host;
        type Time: Copy + Ord + std::fmt::Debug;
        type Error;

        fn never<'a, T: 'a>(self) -> Expr<'a, Self::ReprF, T>;
        fn always<'a, T: 'a>(
            self,
            priority: EventPriority,
            value: T,
        ) -> Expr<'a, Self::ReprF, T>;
        fn deadline<'a, T: 'a>(
            self,
            priority: EventPriority,
            at: Self::Time,
            value: T,
        ) -> Expr<'a, Self::ReprF, T>;
        fn choose<'a, T: 'a>(
            self,
            events: impl IntoIterator<Item = Expr<'a, Self::ReprF, T>>,
        ) -> Expr<'a, Self::ReprF, T>;
        fn guard<'a, T: 'a>(
            self,
            f: impl FnOnce(&mut Self::Host) -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, T>;
        fn try_guard<'a, T: 'a>(
            self,
            f: impl FnOnce(&mut Self::Host) -> Result<Expr<'a, Self::ReprF, T>, Self::Error> + 'a,
        ) -> Expr<'a, Self::ReprF, T>;
        fn wrap<'a, This: 'a, U: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            f: impl FnOnce(This) -> U + 'a,
        ) -> Expr<'a, Self::ReprF, U>;
        fn with_nack<'a, This: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            on_nack: impl FnOnce(&mut Self::Host, NackReason) + 'a,
        ) -> Expr<'a, Self::ReprF, This>;

        /// 派生组合子：将 `Option<Expr>` 规约为 `never()` 或原表达式。
        #[inline]
        fn opt<'a, T: 'a>(
            self,
            expr: Option<Expr<'a, Self::ReprF, T>>,
        ) -> Expr<'a, Self::ReprF, T> {
            expr.unwrap_or_else(|| self.never())
        }

        /// 派生组合子：将可选截止时刻规约为 `deadline(...)` 或 `never()`。
        #[inline]
        fn opt_deadline<'a, T: 'a>(
            self,
            priority: EventPriority,
            at: Option<Self::Time>,
            value: T,
        ) -> Expr<'a, Self::ReprF, T> {
            match at {
                Some(at) => self.deadline(priority, at, value),
                None => self.never(),
            }
        }
    }

    /// 模块化子签名：为 [`CmlAlgebra`] 扩展基于离散事件源的 `base` 原语。
    pub sig SourceAlgebra : CmlAlgebra {
        type Source: Copy + Eq + std::fmt::Debug;
        type Payload;

        fn base<'a>(
            self,
            priority: EventPriority,
            source: Self::Source,
        ) -> Expr<'a, Self::ReprF, Self::Payload>
        where
            Self::Payload: 'a;
    }
}

/// Tagless Final 解释器执行宿主契约：将对应 ZST 模块构造出的 [`Expr`] 结算为唯一胜出值。
pub trait CmlInterpreter: Sized {
    /// 与当前执行宿主配对的 0 字节 ZST 代数模块 witness。
    type Mod: CmlAlgebra<Host = Self>;

    /// 将表达式结算为唯一胜出值。
    fn sync<'a, T: 'a>(
        &mut self,
        expr: Expr<'a, <Self::Mod as CmlAlgebra>::ReprF, T>,
    ) -> Result<T, CmlSyncError<<Self::Mod as CmlAlgebra>::Error>>
    where
        Self: 'a,
        Self::Mod: 'a,
        <Self::Mod as CmlAlgebra>::ReprF: 'a;
}

/// 面向任意 [`CmlBackend`] 的标准通用同步求值宿主包装（以 [`Event`] 为语义域表示）。
///
/// 采用显式新类型包装而非对所有 `B: CmlBackend` 做 blanket impl，既遵守 Rust orphan 规则，
/// 又允许下游为同一 [`CmlBackend`] 自由编写零堆分配特化解释器而无 coherence 冲突；
/// 同时实现 [`Deref`] / [`DerefMut`] 透传底层后端方法。
#[derive(Debug)]
pub struct EventSync<B>(pub B);

impl<B> EventSync<B> {
    #[inline]
    pub fn into_inner(self) -> B {
        self.0
    }
}

impl<B: CmlBackend> EventSync<B> {
    /// 便捷返回与本宿主配对的 0 字节 ZST 模块 witness。
    #[inline]
    pub const fn witness(&self) -> EventSyncMod<B> {
        EventSyncMod::NEW
    }
}

impl<B> Deref for EventSync<B> {
    type Target = B;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<B> DerefMut for EventSync<B> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<B: CmlBackend> CmlBackend for EventSync<B> {
    type Time = B::Time;
    type Source = B::Source;
    type Payload = B::Payload;
    type Error = B::Error;

    #[inline]
    fn now(&mut self) -> Self::Time {
        self.0.now()
    }

    #[inline]
    fn try_poll(
        &mut self,
        source: Self::Source,
        now: Self::Time,
    ) -> Result<Option<Self::Payload>, Self::Error> {
        self.0.try_poll(source, now)
    }

    #[inline]
    fn wait_until(
        &mut self,
        min_deadline: Option<Self::Time>,
        armed_sources: &[Self::Source],
    ) -> Result<WaitStatus, Self::Error> {
        self.0.wait_until(min_deadline, armed_sources)
    }
}

module! {
    /// [`EventSync<B>`] 对应的 0 字节 ZST ML 模块 witness（自动拆分生成 `CmlAlgebra` 与 `SourceAlgebra` 实现）。
    pub module EventSyncMod<B: CmlBackend> : SourceAlgebra {
        type Repr<'a, T: 'a> = Event<'a, EventSync<B>, T>;
        type Host = EventSync<B>;
        type Time = B::Time;
        type Error = B::Error;
        type Source = B::Source;
        type Payload = B::Payload;

        #[inline]
        fn never<'a, T: 'a>(self) -> Expr<'a, Self::ReprF, T> {
            Expr(Event::never())
        }

        #[inline]
        fn always<'a, T: 'a>(
            self,
            priority: EventPriority,
            value: T,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(Event::always(priority, value))
        }

        #[inline]
        fn deadline<'a, T: 'a>(
            self,
            priority: EventPriority,
            at: Self::Time,
            value: T,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(Event::deadline(priority, at, value))
        }

        #[inline]
        fn choose<'a, T: 'a>(
            self,
            events: impl IntoIterator<Item = Expr<'a, Self::ReprF, T>>,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(Event::choose(events.into_iter().map(Expr::into_repr)))
        }

        #[inline]
        fn guard<'a, T: 'a>(
            self,
            f: impl FnOnce(&mut Self::Host) -> Expr<'a, Self::ReprF, T> + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(Event::guard(move |host| f(host).into_repr()))
        }

        #[inline]
        fn try_guard<'a, T: 'a>(
            self,
            f: impl FnOnce(&mut Self::Host) -> Result<Expr<'a, Self::ReprF, T>, Self::Error> + 'a,
        ) -> Expr<'a, Self::ReprF, T> {
            Expr(Event::try_guard(move |host| f(host).map(Expr::into_repr)))
        }

        #[inline]
        fn wrap<'a, This: 'a, U: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            f: impl FnOnce(This) -> U + 'a,
        ) -> Expr<'a, Self::ReprF, U> {
            Expr(this.into_repr().wrap(f))
        }

        #[inline]
        fn with_nack<'a, This: 'a>(
            self,
            this: Expr<'a, Self::ReprF, This>,
            on_nack: impl FnOnce(&mut Self::Host, NackReason) + 'a,
        ) -> Expr<'a, Self::ReprF, This> {
            Expr(this.into_repr().with_nack(on_nack))
        }

        #[inline]
        fn base<'a>(
            self,
            priority: EventPriority,
            source: Self::Source,
        ) -> Expr<'a, Self::ReprF, Self::Payload>
        where
            Self::Payload: 'a,
        {
            Expr(Event::base(priority, source))
        }
    }
}

impl<B: CmlBackend> CmlInterpreter for EventSync<B> {
    type Mod = EventSyncMod<B>;

    #[inline]
    fn sync<'a, T: 'a>(
        &mut self,
        expr: Expr<'a, EventSyncModReprFamily<B>, T>,
    ) -> Result<T, CmlSyncError<B::Error>>
    where
        Self: 'a,
        Self::Mod: 'a,
        EventSyncModReprFamily<B>: 'a,
    {
        expr.into_repr().sync(self)
    }
}

/// 便捷 prelude：一次性导入 CML 全部签名、模块 witness、表达式与调度原语。
pub mod prelude {
    pub use crate::{
        Cml, CmlAlgebra, CmlBackend, CmlInterpreter, CmlSyncError, EventPriority, EventSync,
        EventSyncMod, EventSyncModReprFamily, Expr, NackGuard, NackReason, SourceAlgebra,
        WaitStatus,
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::marker::PhantomData;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MockSrc {
        Quit,
        Input,
        Resize,
    }

    enum MockStep {
        Deliver {
            at: u64,
            src: MockSrc,
            payload: &'static str,
        },
        AdvanceToDeadline,
        Fail(&'static str),
    }

    struct MockBackend {
        now: u64,
        ready: VecDeque<(MockSrc, &'static str)>,
        script: VecDeque<MockStep>,
        wait_calls: Vec<(Option<u64>, Vec<MockSrc>)>,
        log: Vec<String>,
    }

    impl MockBackend {
        fn new(now: u64) -> Self {
            Self {
                now,
                ready: VecDeque::new(),
                script: VecDeque::new(),
                wait_calls: Vec::new(),
                log: Vec::new(),
            }
        }

        fn note_nack(&mut self, tag: &str, reason: NackReason) {
            self.log.push(format!("{tag}:{reason:?}"));
        }
    }

    impl CmlBackend for MockBackend {
        type Time = u64;
        type Source = MockSrc;
        type Payload = &'static str;
        type Error = &'static str;

        fn now(&mut self) -> u64 {
            self.now
        }

        fn try_poll(
            &mut self,
            source: MockSrc,
            _now: u64,
        ) -> Result<Option<&'static str>, &'static str> {
            if let Some(pos) = self.ready.iter().position(|(s, _)| *s == source) {
                Ok(Some(self.ready.remove(pos).unwrap().1))
            } else {
                Ok(None)
            }
        }

        fn wait_until(
            &mut self,
            min_deadline: Option<u64>,
            armed_sources: &[MockSrc],
        ) -> Result<WaitStatus, &'static str> {
            self.wait_calls.push((min_deadline, armed_sources.to_vec()));
            match self.script.pop_front().expect("script exhausted") {
                MockStep::Deliver { at, src, payload } => {
                    self.now = self.now.max(at);
                    self.ready.push_back((src, payload));
                    Ok(WaitStatus::Woke)
                }
                MockStep::AdvanceToDeadline => {
                    let target = min_deadline.expect("deadline required");
                    self.now = self.now.max(target);
                    Ok(WaitStatus::DeadlineElapsed)
                }
                MockStep::Fail(err) => Err(err),
            }
        }
    }

    #[test]
    fn nack_guard_commit_cancel_and_lifo_unwind() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let l1 = Rc::clone(&log);
        let mut g = NackGuard::new(41_u32, move |v, r| l1.borrow_mut().push((v, r)));
        *g.state_mut() += 1;
        assert_eq!(g.commit(), 42);
        assert!(log.borrow().is_empty());

        let l2 = Rc::clone(&log);
        NackGuard::new(7, move |v, r| l2.borrow_mut().push((v, r))).cancel(NackReason::Cancelled);
        assert_eq!(*log.borrow(), vec![(7, NackReason::Cancelled)]);

        log.borrow_mut().clear();
        let run = || -> Result<(), &'static str> {
            let lo = Rc::clone(&log);
            let _outer = NackGuard::new(1, move |v, r| lo.borrow_mut().push((v, r)));
            let li = Rc::clone(&log);
            let mut inner = NackGuard::new(2, move |v, r| li.borrow_mut().push((v, r)));
            inner.set_default_nack_reason(NackReason::TimedOut);
            Err("err")?;
            Ok(())
        };
        assert_eq!(run(), Err("err"));
        assert_eq!(
            *log.borrow(),
            vec![(2, NackReason::TimedOut), (1, NackReason::Unwound)]
        );
    }

    #[test]
    fn first_class_events_compose_outside_sync_with_capturing_wrap() {
        // 模拟不同模块各自在 sync() 外部构造并返回值，最后经 capturing wrap 汇入顶层 choose。
        fn make_input_evt<'a>(prefix: String) -> Event<'a, MockBackend, String> {
            Event::base(EventPriority::UserInput, MockSrc::Input)
                .wrap(move |key| format!("{prefix}:{key}"))
        }

        fn make_timer_evt<'a>(at: u64, label: String) -> Event<'a, MockBackend, String> {
            Event::deadline(EventPriority::Timer, at, label)
        }

        let wrap_calls = Rc::new(RefCell::new(0_usize));
        let wc_loser = Rc::clone(&wrap_calls);
        let wc_outer = Rc::clone(&wrap_calls);

        let e_input = make_input_evt("kbd".to_string());
        let e_timer = make_timer_evt(50, "timeout".to_string()).wrap(move |s| {
            *wc_loser.borrow_mut() += 1;
            format!("loser:{s}")
        });
        // 对整个 choose 施加外层 capturing wrap，验证仅胜出臂触发 1 次。
        let suffix = String::from("!");
        let combined = Event::choose([e_timer, e_input]).wrap(move |s| {
            *wc_outer.borrow_mut() += 1;
            format!("{s}{suffix}")
        });

        let mut b = MockBackend::new(100);
        b.ready.push_back((MockSrc::Input, "C-x"));
        let out = combined.sync(&mut b).unwrap();
        assert_eq!(out, "kbd:C-x!");
        assert_eq!(*wrap_calls.borrow(), 1);
    }

    #[test]
    fn priority_ordering_prunes_never_and_preserves_same_priority_order() {
        assert!(EventPriority::Critical < EventPriority::UserInput);
        assert!(EventPriority::UserInput < EventPriority::SystemNotification);
        assert!(EventPriority::SystemNotification < EventPriority::Timer);
        assert!(EventPriority::Timer < EventPriority::ProcessIo);
        assert!(EventPriority::ProcessIo < EventPriority::Render);

        let mut b = MockBackend::new(100);
        b.ready.push_back((MockSrc::Input, "a"));
        b.ready.push_back((MockSrc::Quit, "C-g"));
        let winner = Event::choose([
            Event::never(),
            Event::always(EventPriority::Render, "render"),
            Event::deadline(EventPriority::Timer, 50, "timer"),
            Event::base(EventPriority::UserInput, MockSrc::Input),
            Event::base(EventPriority::Critical, MockSrc::Quit),
        ])
        .sync(&mut b)
        .unwrap();
        assert_eq!(winner, "C-g");
        assert!(b.wait_calls.is_empty());

        // 同优先级按注册顺序保序。
        let tie = Event::choose([
            Event::deadline(EventPriority::Timer, 90, "first"),
            Event::deadline(EventPriority::Timer, 10, "second"),
        ])
        .sync(&mut b)
        .unwrap();
        assert_eq!(tie, "first");
    }

    #[test]
    fn nested_with_nack_penetrates_wrap_and_fires_only_losing_subtrees_lifo() {
        let mut b = MockBackend::new(0);
        b.ready.push_back((MockSrc::Input, "k"));

        let winner_branch = Event::base(EventPriority::UserInput, MockSrc::Input)
            .with_nack(|b: &mut MockBackend, r| b.note_nack("winner-nack", r))
            .wrap(|s| format!("got:{s}"));
        let loser_branch = Event::deadline(EventPriority::Timer, 500, "timeout")
            .with_nack(|b: &mut MockBackend, r| b.note_nack("loser-inner", r))
            .wrap(|s| s.to_string())
            .with_nack(|b: &mut MockBackend, r| b.note_nack("loser-outer", r));
        let sibling_never = Event::<MockBackend, String>::never()
            .with_nack(|b: &mut MockBackend, r| b.note_nack("sibling-never", r));

        let ev = Event::choose([winner_branch, loser_branch, sibling_never])
            .with_nack(|b: &mut MockBackend, r| b.note_nack("shared-outer", r));

        let out = ev.sync(&mut b).unwrap();
        assert_eq!(out, "got:k");
        assert_eq!(
            b.log,
            vec![
                "sibling-never:LostChoice",
                "loser-inner:LostChoice",
                "loser-outer:LostChoice",
            ]
        );
    }

    #[test]
    fn blocking_wait_aggregates_min_deadline_and_unwinds_on_error_or_empty() {
        let mut b = MockBackend::new(100);
        b.script.push_back(MockStep::AdvanceToDeadline);

        let ev = Event::choose([
            Event::base(EventPriority::UserInput, MockSrc::Input)
                .with_nack(|b: &mut MockBackend, r| b.note_nack("input", r)),
            Event::opt_deadline(EventPriority::Timer, Some(500), "caller"),
            Event::opt_deadline(EventPriority::Timer, Some(120), "key-echo")
                .with_nack(|b: &mut MockBackend, r| b.note_nack("echo", r)),
            Event::opt_deadline(EventPriority::Render, Some(120), "display-idle")
                .with_nack(|b: &mut MockBackend, r| b.note_nack("idle", r)),
        ]);
        let out = ev.sync(&mut b).unwrap();
        assert_eq!(out, "key-echo");
        assert_eq!(b.wait_calls, vec![(Some(120), vec![MockSrc::Input])]);
        assert_eq!(b.log, vec!["idle:LostChoice", "input:LostChoice"]);

        // 后端报错 -> 所有已挂载 nack 按 LIFO 触发 Unwound。
        b.log.clear();
        b.script.push_back(MockStep::Fail("lisp-throw"));
        let err = Event::base(EventPriority::UserInput, MockSrc::Resize)
            .with_nack(|b: &mut MockBackend, r| b.note_nack("inner", r))
            .with_nack(|b: &mut MockBackend, r| b.note_nack("outer", r))
            .sync(&mut b)
            .unwrap_err();
        assert_eq!(err, CmlSyncError::Backend("lisp-throw"));
        assert_eq!(b.log, vec!["inner:Unwound", "outer:Unwound"]);

        // 仅含 never -> 触发 Closed 并返回 NoArmedEvents。
        b.log.clear();
        let empty = Event::<MockBackend, ()>::never()
            .with_nack(|b: &mut MockBackend, r| b.note_nack("only-never", r))
            .sync(&mut b)
            .unwrap_err();
        assert_eq!(empty, CmlSyncError::NoArmedEvents);
        assert_eq!(b.log, vec!["only-never:Closed"]);
    }

    #[test]
    fn guard_is_lazy_and_borrowed_backend_lifetimes_work_cleanly() {
        // 1. 构造 guard 但不 sync -> 闭包绝不执行。
        let ran = Rc::new(RefCell::new(false));
        let ran_c = Rc::clone(&ran);
        let unused = Event::guard(move |_b: &mut MockBackend| {
            *ran_c.borrow_mut() = true;
            Event::always(EventPriority::Timer, 1)
        });
        drop(unused);
        assert!(!*ran.borrow());

        // 1b. 实际 sync() 时懒求值 guard，经阻塞 wait_until(Deliver) 唤醒并胜出。
        let mut mb = MockBackend::new(10);
        mb.script.push_back(MockStep::Deliver {
            at: 25,
            src: MockSrc::Input,
            payload: "woke",
        });
        let woke = Event::guard(|b: &mut MockBackend| {
            let now = b.now();
            Event::choose([
                Event::opt((now > 100).then(|| Event::always(EventPriority::Critical, "skipped"))),
                Event::deadline(EventPriority::Timer, now + 50, "late"),
                Event::base(EventPriority::UserInput, MockSrc::Input),
            ])
        })
        .sync(&mut mb)
        .unwrap();
        assert_eq!(woke, "woke");
        assert_eq!(mb.now, 25);

        // 2. 验证带栈引用的 CmlBackend<'ctx> 与 Event<'a, B, T> 无生命周期阻碍。
        struct BorrowedBackend<'ctx> {
            state: &'ctx mut Vec<String>,
        }
        impl CmlBackend for BorrowedBackend<'_> {
            type Time = u64;
            type Source = u8;
            type Payload = u8;
            type Error = ();
            fn now(&mut self) -> u64 {
                0
            }
            fn try_poll(&mut self, source: u8, _now: u64) -> Result<Option<u8>, ()> {
                Ok((source == 1).then_some(42))
            }
            fn wait_until(&mut self, _: Option<u64>, _: &[u8]) -> Result<WaitStatus, ()> {
                unreachable!()
            }
        }

        let mut log = Vec::new();
        let mut borrowed = BorrowedBackend { state: &mut log };
        let ev = Event::choose([
            Event::base(EventPriority::UserInput, 1),
            Event::base(EventPriority::ProcessIo, 2)
                .with_nack(|b: &mut BorrowedBackend<'_>, r| b.state.push(format!("p2:{r:?}"))),
        ]);
        assert_eq!(ev.sync(&mut borrowed).unwrap(), 42);
        assert_eq!(log, vec!["p2:LostChoice"]);
    }

    #[test]
    fn tagless_final_same_program_runs_on_sync_and_explain_interpreters() {
        // 领域能力 Trait：业务事件仅依赖能力与代数，完全不耦合具体 Backend。
        trait AuditOps {
            fn prefix(&self) -> &'static str;
            fn enable_resize(&self) -> bool;
            fn record_nack(&mut self, tag: &str, reason: NackReason);
        }

        impl AuditOps for EventSync<MockBackend> {
            fn prefix(&self) -> &'static str {
                "live"
            }
            fn enable_resize(&self) -> bool {
                false
            }
            fn record_nack(&mut self, tag: &str, reason: NackReason) {
                self.note_nack(tag, reason);
            }
        }

        // 一段完全解释器无关的 Tagless Final 事件程序（直接接收 0 字节 Copy 模块 witness `c: M`）。
        fn build_race<'a, M>(c: M, at: u64) -> Expr<'a, M::ReprF, String>
        where
            M: SourceAlgebra<Source = MockSrc, Payload = &'static str>
                + CmlAlgebra<Time = u64>
                + 'a,
            M::Host: AuditOps,
            M::ReprF: 'a,
        {
            c.guard(move |interp| {
                let prefix = interp.prefix();
                c.choose([
                    c.wrap(
                        c.base(EventPriority::UserInput, MockSrc::Input),
                        move |k| format!("{prefix}:{k}"),
                    ),
                    c.opt(interp.enable_resize().then(|| {
                        c.wrap(
                            c.base(EventPriority::SystemNotification, MockSrc::Resize),
                            |k| k.to_string(),
                        )
                    })),
                    c.with_nack(
                        c.deadline(EventPriority::Timer, at, "timeout".to_string()),
                        |interp, r| interp.record_nack("timer", r),
                    ),
                ])
            })
        }

        // 1. 交给标准同步执行宿主（EventSync<MockBackend> 配对 0 字节 EventSyncMod）。
        let mut live = EventSync(MockBackend::new(10));
        live.ready.push_back((MockSrc::Input, "C-c"));
        let out = live.sync(build_race(live.witness(), 50)).unwrap();
        assert_eq!(out, "live:C-c");
        assert_eq!(live.log, vec!["timer:LostChoice"]);

        // 2. 同一份程序原封不动交给干跑 Explain 解释器（使用 `module!` 声明 0 字节 witness）。
        #[derive(Debug, PartialEq, Eq)]
        enum PlanNode {
            Never,
            Always(EventPriority),
            Base(EventPriority, MockSrc),
            Deadline(EventPriority, u64),
            Choose(Vec<PlanNode>),
            Guard(Box<PlanNode>),
            WithNack(Box<PlanNode>),
        }

        struct ExplainRepr<'a, Host, T> {
            run: Box<dyn FnOnce(&mut Host) -> PlanNode + 'a>,
            _marker: PhantomData<fn() -> T>,
        }

        struct ExplainInterp {
            enable_resize: bool,
        }

        impl AuditOps for ExplainInterp {
            fn prefix(&self) -> &'static str {
                "dry-run"
            }
            fn enable_resize(&self) -> bool {
                self.enable_resize
            }
            fn record_nack(&mut self, _tag: &str, _reason: NackReason) {}
        }

        module! {
            module ExplainMod : SourceAlgebra {
                type Repr<'a, T: 'a> = ExplainRepr<'a, ExplainInterp, T>;
                type Host = ExplainInterp;
                type Time = u64;
                type Error = &'static str;
                type Source = MockSrc;
                type Payload = &'static str;

                fn never<'a, T: 'a>(self) -> Expr<'a, Self::ReprF, T> {
                    Expr(ExplainRepr {
                        run: Box::new(|_| PlanNode::Never),
                        _marker: PhantomData,
                    })
                }
                fn always<'a, T: 'a>(self, priority: EventPriority, _value: T) -> Expr<'a, Self::ReprF, T> {
                    Expr(ExplainRepr {
                        run: Box::new(move |_| PlanNode::Always(priority)),
                        _marker: PhantomData,
                    })
                }
                fn deadline<'a, T: 'a>(self, priority: EventPriority, at: u64, _value: T) -> Expr<'a, Self::ReprF, T> {
                    Expr(ExplainRepr {
                        run: Box::new(move |_| PlanNode::Deadline(priority, at)),
                        _marker: PhantomData,
                    })
                }
                fn choose<'a, T: 'a>(
                    self,
                    events: impl IntoIterator<Item = Expr<'a, Self::ReprF, T>>,
                ) -> Expr<'a, Self::ReprF, T> {
                    let list: Vec<_> = events.into_iter().map(Expr::into_repr).collect();
                    Expr(ExplainRepr {
                        run: Box::new(move |i| {
                            PlanNode::Choose(list.into_iter().map(|e| (e.run)(i)).collect())
                        }),
                        _marker: PhantomData,
                    })
                }
                fn guard<'a, T: 'a>(
                    self,
                    f: impl FnOnce(&mut ExplainInterp) -> Expr<'a, Self::ReprF, T> + 'a,
                ) -> Expr<'a, Self::ReprF, T> {
                    Expr(ExplainRepr {
                        run: Box::new(move |i| {
                            let inner = f(i).into_repr();
                            PlanNode::Guard(Box::new((inner.run)(i)))
                        }),
                        _marker: PhantomData,
                    })
                }
                fn try_guard<'a, T: 'a>(
                    self,
                    f: impl FnOnce(&mut ExplainInterp) -> Result<Expr<'a, Self::ReprF, T>, &'static str> + 'a,
                ) -> Expr<'a, Self::ReprF, T> {
                    Expr(ExplainRepr {
                        run: Box::new(move |i| match f(i) {
                            Ok(inner) => PlanNode::Guard(Box::new((inner.into_repr().run)(i))),
                            Err(_) => PlanNode::Never,
                        }),
                        _marker: PhantomData,
                    })
                }
                fn wrap<'a, This: 'a, U: 'a>(
                    self,
                    this: Expr<'a, Self::ReprF, This>,
                    _f: impl FnOnce(This) -> U + 'a,
                ) -> Expr<'a, Self::ReprF, U> {
                    Expr(ExplainRepr {
                        run: this.into_repr().run,
                        _marker: PhantomData,
                    })
                }
                fn with_nack<'a, This: 'a>(
                    self,
                    this: Expr<'a, Self::ReprF, This>,
                    _on_nack: impl FnOnce(&mut ExplainInterp, NackReason) + 'a,
                ) -> Expr<'a, Self::ReprF, This> {
                    Expr(ExplainRepr {
                        run: Box::new(move |i| PlanNode::WithNack(Box::new((this.into_repr().run)(i)))),
                        _marker: PhantomData,
                    })
                }
                fn base<'a>(self, priority: EventPriority, source: MockSrc) -> Expr<'a, Self::ReprF, &'static str> {
                    Expr(ExplainRepr {
                        run: Box::new(move |_| PlanNode::Base(priority, source)),
                        _marker: PhantomData,
                    })
                }
            }
        }

        impl ExplainInterp {
            fn explain<'a, T: 'a>(&mut self, expr: Expr<'a, ExplainModReprFamily, T>) -> PlanNode {
                (expr.into_repr().run)(self)
            }
        }

        let mut dry = ExplainInterp {
            enable_resize: true,
        };
        assert_eq!(
            dry.explain(build_race(ExplainMod::NEW, 50)),
            PlanNode::Guard(Box::new(PlanNode::Choose(vec![
                PlanNode::Base(EventPriority::UserInput, MockSrc::Input),
                PlanNode::Base(EventPriority::SystemNotification, MockSrc::Resize),
                PlanNode::WithNack(Box::new(PlanNode::Deadline(EventPriority::Timer, 50))),
            ])))
        );
    }

    #[test]
    fn tagless_final_modular_incremental_algebra_switches_strategy_by_interpreter() {
        // 领域扩展子签名：基于 `signature!` 直接继承 `CmlAlgebra`
        signature! {
            sig IncrementalAlgebra : CmlAlgebra {
                fn on_dirty<'a, T: 'a>(self, priority: EventPriority, value: T) -> Expr<'a, Self::ReprF, T>;
                fn apply_changes<'a, T: 'a>(self, priority: EventPriority, value: T) -> Expr<'a, Self::ReprF, T>;
                fn sync_budget<'a, T: 'a>(
                    self,
                    priority: EventPriority,
                    budget_ms: u64,
                    value: T,
                ) -> Expr<'a, Self::ReprF, T>;
            }
        }

        // 同一份增量推进程序：不写死 Push-Immediately 还是超预算滑入后台。
        fn sync_view_program<'a, M>(c: M, budget_ms: u64) -> Expr<'a, M::ReprF, &'static str>
        where
            M: IncrementalAlgebra + CmlAlgebra<Time = u64, Error = ()> + 'a,
            M::ReprF: 'a,
        {
            c.choose([
                c.on_dirty(EventPriority::Critical, "downgraded-to-dirty"),
                c.apply_changes(EventPriority::SystemNotification, "committed-delta"),
                c.sync_budget(EventPriority::Timer, budget_ms, "deferred-in-background"),
            ])
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum MvSrc {
            Dirty,
            DeltaDone,
        }

        // 策略解释器：根据 allow_budget_defer 把同一份程序解释为
        // Push-Immediately（忽略预算放弃臂，同步等完）或 BudgetedIncremental（超时滑入后台）。
        struct MvPolicyInterp {
            now: u64,
            dirty: bool,
            delta_ready_at: u64,
            allow_budget_defer: bool,
        }

        impl CmlBackend for MvPolicyInterp {
            type Time = u64;
            type Source = MvSrc;
            type Payload = ();
            type Error = ();

            fn now(&mut self) -> u64 {
                self.now
            }

            fn try_poll(&mut self, source: MvSrc, now: u64) -> Result<Option<()>, ()> {
                match source {
                    MvSrc::Dirty => Ok(self.dirty.then_some(())),
                    MvSrc::DeltaDone => Ok((now >= self.delta_ready_at).then_some(())),
                }
            }

            fn wait_until(
                &mut self,
                min_deadline: Option<u64>,
                _armed_sources: &[MvSrc],
            ) -> Result<WaitStatus, ()> {
                if let Some(d) = min_deadline
                    && d < self.delta_ready_at
                {
                    self.now = d;
                    return Ok(WaitStatus::DeadlineElapsed);
                }
                self.now = self.delta_ready_at;
                Ok(WaitStatus::Woke)
            }
        }

        impl IncrementalAlgebra for EventSyncMod<MvPolicyInterp> {
            fn on_dirty<'a, T: 'a>(
                self,
                priority: EventPriority,
                value: T,
            ) -> Expr<'a, Self::ReprF, T>
            where
                Self: 'a,
                Self::ReprF: 'a,
            {
                Expr(Event::base(priority, MvSrc::Dirty).wrap(move |()| value))
            }

            fn apply_changes<'a, T: 'a>(
                self,
                priority: EventPriority,
                value: T,
            ) -> Expr<'a, Self::ReprF, T>
            where
                Self: 'a,
                Self::ReprF: 'a,
            {
                Expr(Event::base(priority, MvSrc::DeltaDone).wrap(move |()| value))
            }

            fn sync_budget<'a, T: 'a>(
                self,
                priority: EventPriority,
                budget_ms: u64,
                value: T,
            ) -> Expr<'a, Self::ReprF, T>
            where
                Self: 'a,
                Self::ReprF: 'a,
            {
                Expr(Event::guard(move |interp: &mut EventSync<MvPolicyInterp>| {
                    if interp.allow_budget_defer {
                        Event::deadline(priority, interp.now + budget_ms, value)
                    } else {
                        Event::never()
                    }
                }))
            }
        }

        // 1. BudgetedIncremental（1ms 预算 < 5ms 耗时 -> 平滑让渡到后台）
        let mut frame_interp = EventSync(MvPolicyInterp {
            now: 0,
            dirty: false,
            delta_ready_at: 5,
            allow_budget_defer: true,
        });
        assert_eq!(
            frame_interp.sync(sync_view_program(frame_interp.witness(), 1)).unwrap(),
            "deferred-in-background"
        );

        // 2. PushImmediately（同一份程序、忽略放弃预算 -> 同步等到 5ms 直出）
        let mut urgent_interp = EventSync(MvPolicyInterp {
            now: 0,
            dirty: false,
            delta_ready_at: 5,
            allow_budget_defer: false,
        });
        assert_eq!(
            urgent_interp.sync(sync_view_program(urgent_interp.witness(), 1)).unwrap(),
            "committed-delta"
        );

        // 3. Push-Dirty 失效抢占（最高优先级直接降级）
        let mut dirty_interp = EventSync(MvPolicyInterp {
            now: 0,
            dirty: true,
            delta_ready_at: 5,
            allow_budget_defer: false,
        });
        assert_eq!(
            dirty_interp.sync(sync_view_program(dirty_interp.witness(), 1)).unwrap(),
            "downgraded-to-dirty"
        );
    }
}
