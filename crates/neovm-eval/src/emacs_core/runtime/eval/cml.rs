//! 栈托管零分配 Concurrent ML (`CML`) 组合子与单线程优先级调度引擎。
//!
//! 设计参考 John Reppy *Concurrent Programming in ML* 与 eXene，并针对 Neomacs
//! 单线程求值器与渲染线程事件循环做了零堆分配特化：
//! - **一等可组合事件代数**：提供 `never`、`always`、`base`、`deadline`、`guard`、
//!   `wrap`、`with_nack`、`with_nack_scope`、`choose`、`choose_all`、`either` 与
//!   `Option<E>`，全部在调用栈上单态化展开，热路径（≤ 8 个活跃叶子与 ≤ 64 层
//!   `with_nack` 作用域）零堆分配；
//! - **五步同步执行模型**（[`CmlReactor::sync`]）：
//!   1. **Expand & Guard**：展平嵌套 `choose` 树到栈上 [`SmallVec`]，剪枝 `never`，
//!      懒求值 `guard` / `with_nack_scope`，为每层 `with_nack` 分配 `u64` 位索引，
//!      给其子树叶子打上 `owner_nack_mask`；
//!   2. **Priority Poll**：按 [`EventPriority`] 从高到低（同优先级按注册顺序稳定保序）
//!      无阻塞轮询，命中即跳过系统调用；
//!   3. **Arm & OS Wait**：自动汇总所有活跃 `Deadline` 的最早时刻 `min_deadline` 与
//!      去重事件源列表，单次委托给 [`CmlBackend::wait_until`]；
//!   4. **Commit & Nack**：计算 `lost = all_nack_mask & !winner_nack_mask`，严格按
//!      全局 LIFO 逆序触发落败臂的 [`NackReason::LostChoice`]；仅对唯一胜出臂执行
//!      `wrap` 变换并返回纯 Rust 结果（绝不在 `sync()` 内重入 Elisp）；
//!   5. **Lisp Safepoint**：由外层调用循环在安全点执行 Lisp 回调；若回调递归进入
//!      `sit-for`/`read-char`，各自在栈上拥有完全独立的 `sync()` 帧；若回调抛异常
//!      或非局部跳转，外层 [`NackGuard`] 通过 RAII `Drop` 确定性回滚。

use std::marker::PhantomData;

use smallvec::SmallVec;

/// 单次 `CmlReactor::sync` 内支持的 `with_nack` 作用域上限（对应 `u64` 位掩码宽度）。
pub const MAX_NACK_SCOPES: usize = 64;

/// 展开后的叶子唯一编号。
pub type LeafId = u16;

/// `with_nack` 位掩码索引（`0..64`）。
pub type NackBit = u8;

/// CML 风格多路选择（`choose`）的显式事件优先级层级（数值越小优先级越高）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EventPriority {
    /// 最高优先级：退出请求与 `C-g` 中断信号。
    Critical = 0,
    /// 交互用户输入：键盘、指针、IME 提交与菜单选择。
    UserInput = 1,
    /// 系统状态变更通知：窗口焦点、DPI 缩放、显示器拓扑、键盘布局变更、打断维护。
    SystemNotification = 2,
    /// 定时器、读键超时、延迟按键回显、空闲自动保存与后台进程输出。
    Timer = 3,
    /// 最低优先级：显示空闲维护、帧重绘与动画步进。
    Render = 4,
}

/// CML `withNack` 负确认回调触发原因。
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

/// 零堆分配、栈托管的 CML `withNack` 守卫。
///
/// 持有作用域状态 `S` 与负确认回调 `F`：
/// - 当对应操作成功提交时调用 [`Self::commit`]，消费自身并返回状态 `S`，抑制 `on_nack`；
/// - 当分支被显式取消时调用 [`Self::cancel`]，立即按给定 [`NackReason`] 触发一次 `on_nack`；
/// - 若作用域因任何 `?` / `return` / 非局部跳转提前丢弃而既未 `commit` 也未 `cancel`，
///   [`Drop`] 会自动以预设（默认 [`NackReason::Unwound`]）原因执行一次 `on_nack`。
#[must_use = "NackGuard 必须被持有直至作用域结束并显式 commit() 或 cancel()"]
pub struct NackGuard<S, F: FnOnce(S, NackReason)> {
    inner: Option<(S, F)>,
    default_reason: NackReason,
}

impl<S, F: FnOnce(S, NackReason)> NackGuard<S, F> {
    /// 创建新的栈托管 `NackGuard`，默认未提交丢弃原因为 [`NackReason::Unwound`]。
    #[inline]
    pub fn new(state: S, on_nack: F) -> Self {
        Self {
            inner: Some((state, on_nack)),
            default_reason: NackReason::Unwound,
        }
    }

    /// 读取守卫内部状态。
    #[inline]
    pub fn state(&self) -> &S {
        &self
            .inner
            .as_ref()
            .expect("NackGuard state accessed after settlement")
            .0
    }

    /// 可变借用守卫内部状态。
    #[inline]
    pub fn state_mut(&mut self) -> &mut S {
        &mut self
            .inner
            .as_mut()
            .expect("NackGuard state accessed after settlement")
            .0
    }

    /// 更新未显式 `commit`/`cancel` 而在 `Drop` 时使用的默认 [`NackReason`]。
    #[inline]
    pub fn set_default_nack_reason(&mut self, reason: NackReason) {
        self.default_reason = reason;
    }

    /// 提交当前分支：抑制 `on_nack` 回调并交回内部状态 `S`。
    #[inline]
    pub fn commit(mut self) -> S {
        let (state, _on_nack) = self
            .inner
            .take()
            .expect("NackGuard committed more than once");
        state
    }

    /// 显式按指定原因取消当前分支：立即触发一次 `on_nack`，后续 `Drop` 不再重复触发。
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
    /// 至少一个事件源或外部唤醒信号变为就绪，回到 Step 2 按优先级重新轮询。
    Woke,
    /// 到达本次 `choose` 的最早截止时间 `min_deadline`，回到 Step 2 结算到期时间臂。
    DeadlineElapsed,
}

/// [`CmlReactor::sync`] 的错误类型。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CmlSyncError<E> {
    /// 底层后端在 `guard`、`try_poll` 或 `wait_until` 中返回了错误（所有已挂载的
    /// `with_nack` 均已按 LIFO 顺序以 [`NackReason::Unwound`] 结算）。
    Backend(E),
    /// 展平后的事件树不包含任何可执行叶子（例如纯 `never()`；所有已挂载的 `with_nack`
    /// 均已按 LIFO 顺序以 [`NackReason::Closed`] 结算）。
    NoArmedEvents,
    /// 单次 `sync()` 内的 `with_nack` 数量超过 64 位掩码上限（已挂载项均已按 LIFO
    /// 顺序以 [`NackReason::Unwound`] 结算）。
    TooManyNackScopes,
}

/// CML 同步等待后端抽象：将事件源轮询与截止时间阻塞解耦于具体运行时。
pub trait CmlBackend {
    /// 单调时钟类型（生产路径为 `std::time::Instant`，单测可用 `u64` 逻辑时钟）。
    type Time: Copy + Ord + std::fmt::Debug;
    /// 基础事件源标识（通常为轻量 `Copy` 枚举）。
    type Source: Copy + Eq + std::fmt::Debug;
    /// 基础事件源就绪后产出的原始负载。
    type Payload;
    /// 后端在展开、轮询或等待期间返回的错误（如 `Flow` 或 `std::convert::Infallible`）。
    type Error;

    /// 获取当前单调时刻。
    fn now(&mut self) -> Self::Time;

    /// Step 2：非阻塞探测某个基础事件源是否已就绪；就绪则消费并返回 `Ok(Some(payload))`。
    fn try_poll(
        &mut self,
        source: Self::Source,
        now: Self::Time,
    ) -> Result<Option<Self::Payload>, Self::Error>;

    /// Step 3：当所有已展开叶子均未就绪时，阻塞等待直至 `min_deadline` 或任一活跃源就绪。
    fn wait_until(
        &mut self,
        min_deadline: Option<Self::Time>,
        armed_sources: &[Self::Source],
    ) -> Result<WaitStatus, Self::Error>;
}

/// 展平后的单个活跃叶子类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafKind<T, S> {
    /// 立即就绪（`always`）。
    Always,
    /// 单调时钟截止点（`deadline`）。
    Deadline(T),
    /// 外部或运行时事件源（`base`）。
    Source(S),
}

/// 展平后存放在栈上 [`EventPlan`] 中的单个叶子描述。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmedLeaf<T, S> {
    pub id: LeafId,
    pub priority: EventPriority,
    pub kind: LeafKind<T, S>,
    /// 该叶子所属的全部祖先 `with_nack` 位掩码集合。
    pub owner_nack_mask: u64,
}

/// 唯一胜出叶子在 Step 2 产出的原始结果，在 Step 4 交由胜出路径上的 `wrap` 链变换。
#[derive(Debug)]
pub enum LeafOutcome<T, P> {
    Always,
    Deadline(T),
    Source(P),
}

/// Step 1 在栈上构造的事件展开计划（≤ 8 个叶子零堆分配）。
pub struct EventPlan<T, S> {
    leaves: SmallVec<[ArmedLeaf<T, S>; 8]>,
    next_leaf_id: LeafId,
    nack_count: NackBit,
    all_nack_mask: u64,
}

impl<T: Copy + Ord, S: Copy + Eq> EventPlan<T, S> {
    #[inline]
    pub fn new() -> Self {
        Self {
            leaves: SmallVec::new(),
            next_leaf_id: 0,
            nack_count: 0,
            all_nack_mask: 0,
        }
    }

    /// 登记一个活跃叶子并返回其唯一 [`LeafId`]。
    #[inline]
    pub fn push_leaf(
        &mut self,
        priority: EventPriority,
        kind: LeafKind<T, S>,
        owner_nack_mask: u64,
    ) -> LeafId {
        let id = self.next_leaf_id;
        self.next_leaf_id = self
            .next_leaf_id
            .checked_add(1)
            .expect("CML leaf count overflowed u16");
        self.leaves.push(ArmedLeaf {
            id,
            priority,
            kind,
            owner_nack_mask,
        });
        id
    }

    /// 分配下一个 `with_nack` 位索引，并在 `all_nack_mask` 中登记。
    #[inline]
    pub fn alloc_nack_slot<E>(&mut self) -> Result<NackBit, CmlSyncError<E>> {
        if usize::from(self.nack_count) >= MAX_NACK_SCOPES {
            return Err(CmlSyncError::TooManyNackScopes);
        }
        let bit = self.nack_count;
        self.nack_count += 1;
        self.all_nack_mask |= 1_u64 << bit;
        Ok(bit)
    }

    /// 汇总所有活跃 `Deadline` 叶子的最早截止时刻。
    #[inline]
    pub fn min_deadline(&self) -> Option<T> {
        self.leaves
            .iter()
            .filter_map(|leaf| match leaf.kind {
                LeafKind::Deadline(at) => Some(at),
                LeafKind::Always | LeafKind::Source(_) => None,
            })
            .min()
    }
}

impl<T: Copy + Ord, S: Copy + Eq> Default for EventPlan<T, S> {
    fn default() -> Self {
        Self::new()
    }
}

/// 一等 CML 事件核心 Trait。
///
/// 所有组合子节点都在调用栈上单态化保存自身状态（闭包、已展开子树、`LeafId`/`NackBit`），
/// 使 [`CmlReactor::sync`] 能够在不分配堆内存的前提下完成展平、优先级仲裁、负确认回滚与
/// 胜出路径变换。
pub trait CmlEvent<B: CmlBackend> {
    /// 该事件提交后产出的强类型结果。
    type Output;

    /// Step 1：展平事件树、懒求值 `guard`、分配 `with_nack` 位索引并向 `plan` 登记叶子。
    fn expand(
        &mut self,
        backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>>;

    /// Step 4a / 异常展开：定向触发位号为 `bit` 的 `with_nack` 回调。
    fn fire_nack_bit(&mut self, bit: NackBit, backend: &mut B, reason: NackReason);

    /// Step 4b：仅对唯一胜出叶子 `winner_id` 执行 `wrap` 链并交回最终输出。
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output>;
}

/// 标记所有原生 CML 组合子节点，避免为标准库类型（如 `Option`）引入 `.or()` 方法名冲突。
pub trait CmlCombinators: Sized {
    /// 仅在当前分支胜出时对产出执行纯函数变换（对应 CML `wrap`）。
    #[inline]
    fn wrap<F>(self, f: F) -> Wrap<Self, F> {
        wrap(self, f)
    }

    /// 为当前分支挂载负确认回滚回调（对应 CML `withNack`）。
    #[inline]
    fn with_nack<F>(self, on_nack: F) -> WithNack<Self, F> {
        with_nack(self, on_nack)
    }

    /// 与另一条事件分支组成二元多路选择（对应 CML `choose [self, other]`）。
    #[inline]
    fn or<R>(self, other: R) -> Choose<(Self, R)> {
        choose((self, other))
    }
}

/// 永不就绪的事件（`choose` 的幺元，Step 1 中直接剪枝）。
pub struct Never<T>(PhantomData<fn() -> T>);

/// 构造永不就绪事件（CML `never`）。
#[inline]
pub fn never<T>() -> Never<T> {
    Never(PhantomData)
}

impl<T> CmlCombinators for Never<T> {}

impl<B: CmlBackend, T> CmlEvent<B> for Never<T> {
    type Output = T;

    #[inline]
    fn expand(
        &mut self,
        _backend: &mut B,
        _plan: &mut EventPlan<B::Time, B::Source>,
        _owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        Ok(())
    }

    #[inline]
    fn fire_nack_bit(&mut self, _bit: NackBit, _backend: &mut B, _reason: NackReason) {}

    #[inline]
    fn commit(
        &mut self,
        _winner_id: LeafId,
        _outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        None
    }
}

/// 立即就绪事件（CML `always`），携带显式优先级参与多路竞争。
pub struct Always<T> {
    priority: EventPriority,
    value: Option<T>,
    leaf_id: Option<LeafId>,
}

/// 构造立即就绪事件（CML `always`）。
#[inline]
pub fn always<T>(priority: EventPriority, value: T) -> Always<T> {
    Always {
        priority,
        value: Some(value),
        leaf_id: None,
    }
}

impl<T> CmlCombinators for Always<T> {}

impl<B: CmlBackend, T> CmlEvent<B> for Always<T> {
    type Output = T;

    #[inline]
    fn expand(
        &mut self,
        _backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        self.leaf_id = Some(plan.push_leaf(self.priority, LeafKind::Always, owner_nack_mask));
        Ok(())
    }

    #[inline]
    fn fire_nack_bit(&mut self, _bit: NackBit, _backend: &mut B, _reason: NackReason) {}

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        if self.leaf_id == Some(winner_id) {
            let _ = outcome.take();
            self.value.take()
        } else {
            None
        }
    }
}

/// 基础事件源叶子（轮询并等待 [`CmlBackend::Source`]）。
pub struct Base<S> {
    priority: EventPriority,
    source: S,
    leaf_id: Option<LeafId>,
}

/// 构造基础事件源事件。
#[inline]
pub fn base<S>(priority: EventPriority, source: S) -> Base<S> {
    Base {
        priority,
        source,
        leaf_id: None,
    }
}

impl<S> CmlCombinators for Base<S> {}

impl<B: CmlBackend> CmlEvent<B> for Base<B::Source> {
    type Output = B::Payload;

    #[inline]
    fn expand(
        &mut self,
        _backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        self.leaf_id = Some(plan.push_leaf(
            self.priority,
            LeafKind::Source(self.source),
            owner_nack_mask,
        ));
        Ok(())
    }

    #[inline]
    fn fire_nack_bit(&mut self, _bit: NackBit, _backend: &mut B, _reason: NackReason) {}

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        if self.leaf_id == Some(winner_id) {
            match outcome.take() {
                Some(LeafOutcome::Source(payload)) => Some(payload),
                _ => unreachable!("Base leaf must commit with LeafOutcome::Source"),
            }
        } else {
            None
        }
    }
}

/// 单调时钟截止事件（当 `now >= at` 时就绪，产出 `at`）。
pub struct Deadline<T> {
    priority: EventPriority,
    at: T,
    leaf_id: Option<LeafId>,
}

/// 构造截止时间事件（CML `atTimeEvt`）。
#[inline]
pub fn deadline<T>(priority: EventPriority, at: T) -> Deadline<T> {
    Deadline {
        priority,
        at,
        leaf_id: None,
    }
}

impl<T> CmlCombinators for Deadline<T> {}

impl<B: CmlBackend> CmlEvent<B> for Deadline<B::Time> {
    type Output = B::Time;

    #[inline]
    fn expand(
        &mut self,
        _backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        self.leaf_id = Some(plan.push_leaf(
            self.priority,
            LeafKind::Deadline(self.at),
            owner_nack_mask,
        ));
        Ok(())
    }

    #[inline]
    fn fire_nack_bit(&mut self, _bit: NackBit, _backend: &mut B, _reason: NackReason) {}

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        if self.leaf_id == Some(winner_id) {
            match outcome.take() {
                Some(LeafOutcome::Deadline(at)) => Some(at),
                _ => unreachable!("Deadline leaf must commit with LeafOutcome::Deadline"),
            }
        } else {
            None
        }
    }
}

/// 延迟构造事件（CML `guard`）：构造时不执行任何副作用，仅在进入 [`CmlReactor::sync`] Step 1
/// 时才执行 `build(backend)`，并将生成的子事件内联保存在栈上 `expanded` 槽位中。
pub struct Guard<G, E> {
    build: Option<G>,
    expanded: Option<E>,
}

/// 构造延迟求值事件（CML `guard`）。
#[inline]
pub fn guard<G, E>(build: G) -> Guard<G, E> {
    Guard {
        build: Some(build),
        expanded: None,
    }
}

impl<G, E> CmlCombinators for Guard<G, E> {}

impl<B, G, E> CmlEvent<B> for Guard<G, E>
where
    B: CmlBackend,
    E: CmlEvent<B>,
    G: FnOnce(&mut B) -> Result<E, B::Error>,
{
    type Output = E::Output;

    #[inline]
    fn expand(
        &mut self,
        backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        let build = self.build.take().expect("CML Guard expanded more than once");
        let inner = build(backend).map_err(CmlSyncError::Backend)?;
        let slot = self.expanded.insert(inner);
        slot.expand(backend, plan, owner_nack_mask)
    }

    #[inline]
    fn fire_nack_bit(&mut self, bit: NackBit, backend: &mut B, reason: NackReason) {
        if let Some(inner) = self.expanded.as_mut() {
            inner.fire_nack_bit(bit, backend, reason);
        }
    }

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        self.expanded
            .as_mut()
            .and_then(|inner| inner.commit(winner_id, outcome))
    }
}

/// 胜出后纯变换组合子（CML `wrap`）：变换函数 `f` 仅在当前分支胜出时执行，落败分支绝不调用。
pub struct Wrap<E, F> {
    inner: E,
    f: Option<F>,
}

/// 构造胜出变换事件（CML `wrap`）。
#[inline]
pub fn wrap<E, F>(inner: E, f: F) -> Wrap<E, F> {
    Wrap { inner, f: Some(f) }
}

impl<E, F> CmlCombinators for Wrap<E, F> {}

impl<B, E, U, F> CmlEvent<B> for Wrap<E, F>
where
    B: CmlBackend,
    E: CmlEvent<B>,
    F: FnOnce(E::Output) -> U,
{
    type Output = U;

    #[inline]
    fn expand(
        &mut self,
        backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        self.inner.expand(backend, plan, owner_nack_mask)
    }

    #[inline]
    fn fire_nack_bit(&mut self, bit: NackBit, backend: &mut B, reason: NackReason) {
        self.inner.fire_nack_bit(bit, backend, reason);
    }

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        let inner_out = self.inner.commit(winner_id, outcome)?;
        let f = self.f.take().expect("CML Wrap committed more than once");
        Some(f(inner_out))
    }
}

/// 负确认作用域组合子（CML `withNack`）：为子树分配唯一 `owner_nack_mask` 位；
/// 当同级其他分支胜出或等待异常展开时，严格按全局 LIFO 逆序触发 `on_nack`。
pub struct WithNack<E, F> {
    inner: E,
    on_nack: Option<F>,
    nack_bit: Option<NackBit>,
}

/// 构造负确认事件（CML `withNack`）。
#[inline]
pub fn with_nack<E, F>(inner: E, on_nack: F) -> WithNack<E, F> {
    WithNack {
        inner,
        on_nack: Some(on_nack),
        nack_bit: None,
    }
}

impl<E, F> CmlCombinators for WithNack<E, F> {}

impl<B, E, F> CmlEvent<B> for WithNack<E, F>
where
    B: CmlBackend,
    E: CmlEvent<B>,
    F: FnOnce(&mut B, NackReason),
{
    type Output = E::Output;

    #[inline]
    fn expand(
        &mut self,
        backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        let bit = plan.alloc_nack_slot()?;
        self.nack_bit = Some(bit);
        self.inner
            .expand(backend, plan, owner_nack_mask | (1_u64 << bit))
    }

    #[inline]
    fn fire_nack_bit(&mut self, bit: NackBit, backend: &mut B, reason: NackReason) {
        if self.nack_bit == Some(bit) {
            if let Some(on_nack) = self.on_nack.take() {
                on_nack(backend, reason);
            }
        } else {
            self.inner.fire_nack_bit(bit, backend, reason);
        }
    }

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        let out = self.inner.commit(winner_id, outcome)?;
        // 胜出分支显式解除回滚回调。
        self.on_nack = None;
        Some(out)
    }
}

/// 组合 `guard` 与线性资源所有权的 `withNack` 事务臂：
/// - Step 1 才懒执行 `acquire(backend)` 获取资源状态 `S` 与子事件 `E`；
/// - 若落败或展开，将 `S` 的所有权连同 [`NackReason`] 交还 `on_nack(backend, state, reason)`；
/// - 若胜出，将 `(state, inner_output)` 交给调用方。
pub struct WithNackScope<A, E, S, F> {
    acquire: Option<A>,
    state: Option<S>,
    expanded: Option<E>,
    on_nack: Option<F>,
    nack_bit: Option<NackBit>,
}

/// 构造有状态懒加载负确认事务臂（`guard` + 线性 `withNack`）。
#[inline]
pub fn with_nack_scope<A, E, S, F>(acquire: A, on_nack: F) -> WithNackScope<A, E, S, F> {
    WithNackScope {
        acquire: Some(acquire),
        state: None,
        expanded: None,
        on_nack: Some(on_nack),
        nack_bit: None,
    }
}

impl<A, E, S, F> CmlCombinators for WithNackScope<A, E, S, F> {}

impl<B, A, E, S, F> CmlEvent<B> for WithNackScope<A, E, S, F>
where
    B: CmlBackend,
    E: CmlEvent<B>,
    A: FnOnce(&mut B) -> Result<(S, E), B::Error>,
    F: FnOnce(&mut B, S, NackReason),
{
    type Output = (S, E::Output);

    #[inline]
    fn expand(
        &mut self,
        backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        let acquire = self
            .acquire
            .take()
            .expect("CML WithNackScope expanded more than once");
        let (state, inner) = acquire(backend).map_err(CmlSyncError::Backend)?;
        let bit = match plan.alloc_nack_slot() {
            Ok(bit) => bit,
            Err(err) => {
                // 位掩码耗尽时立即回收已获取的 state，绝不泄漏。
                if let Some(on_nack) = self.on_nack.take() {
                    on_nack(backend, state, NackReason::Unwound);
                }
                return Err(err);
            }
        };
        self.nack_bit = Some(bit);
        self.state = Some(state);
        let slot = self.expanded.insert(inner);
        slot.expand(backend, plan, owner_nack_mask | (1_u64 << bit))
    }

    #[inline]
    fn fire_nack_bit(&mut self, bit: NackBit, backend: &mut B, reason: NackReason) {
        if self.nack_bit == Some(bit) {
            if let (Some(state), Some(on_nack)) = (self.state.take(), self.on_nack.take()) {
                on_nack(backend, state, reason);
            }
        } else if let Some(inner) = self.expanded.as_mut() {
            inner.fire_nack_bit(bit, backend, reason);
        }
    }

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        let out = self
            .expanded
            .as_mut()
            .and_then(|inner| inner.commit(winner_id, outcome))?;
        self.on_nack = None;
        let state = self
            .state
            .take()
            .expect("CML WithNackScope committed without acquired state");
        Some((state, out))
    }
}

/// 异构条件分支组合子：允许 `guard` 依据运行时条件返回两种不同具体类型的事件。
pub enum Either<L, R> {
    Left(L),
    Right(R),
}

/// 构造 `Either::Left` 分支。
#[inline]
pub fn either_left<L, R>(left: L) -> Either<L, R> {
    Either::Left(left)
}

/// 构造 `Either::Right` 分支。
#[inline]
pub fn either_right<L, R>(right: R) -> Either<L, R> {
    Either::Right(right)
}

impl<L, R> CmlCombinators for Either<L, R> {}

impl<B, L, R, Out> CmlEvent<B> for Either<L, R>
where
    B: CmlBackend,
    L: CmlEvent<B, Output = Out>,
    R: CmlEvent<B, Output = Out>,
{
    type Output = Out;

    #[inline]
    fn expand(
        &mut self,
        backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        match self {
            Self::Left(left) => left.expand(backend, plan, owner_nack_mask),
            Self::Right(right) => right.expand(backend, plan, owner_nack_mask),
        }
    }

    #[inline]
    fn fire_nack_bit(&mut self, bit: NackBit, backend: &mut B, reason: NackReason) {
        match self {
            Self::Left(left) => left.fire_nack_bit(bit, backend, reason),
            Self::Right(right) => right.fire_nack_bit(bit, backend, reason),
        }
    }

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        match self {
            Self::Left(left) => left.commit(winner_id, outcome),
            Self::Right(right) => right.commit(winner_id, outcome),
        }
    }
}

/// 可选事件臂：`None` 等价于 [`Never`]（Step 1 零开销剪枝），`Some(e)` 透明委托给 `e`。
impl<B, E> CmlEvent<B> for Option<E>
where
    B: CmlBackend,
    E: CmlEvent<B>,
{
    type Output = E::Output;

    #[inline]
    fn expand(
        &mut self,
        backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        if let Some(inner) = self.as_mut() {
            inner.expand(backend, plan, owner_nack_mask)?;
        }
        Ok(())
    }

    #[inline]
    fn fire_nack_bit(&mut self, bit: NackBit, backend: &mut B, reason: NackReason) {
        if let Some(inner) = self.as_mut() {
            inner.fire_nack_bit(bit, backend, reason);
        }
    }

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        self.as_mut()
            .and_then(|inner| inner.commit(winner_id, outcome))
    }
}

/// 静态异构多路选择组合子（CML `choose`），支持 2..=8 元组零分配展平，也可任意嵌套。
pub struct Choose<T> {
    arms: T,
}

/// 构造多路选择事件（CML `choose`）。
#[inline]
pub fn choose<T>(arms: T) -> Choose<T> {
    Choose { arms }
}

impl<T> CmlCombinators for Choose<T> {}

macro_rules! impl_choose_tuple {
    ($($idx:tt : $T:ident),+ $(,)?) => {
        impl<B, Out, $($T),+> CmlEvent<B> for Choose<($($T,)+)>
        where
            B: CmlBackend,
            $($T: CmlEvent<B, Output = Out>,)+
        {
            type Output = Out;

            #[inline]
            fn expand(
                &mut self,
                backend: &mut B,
                plan: &mut EventPlan<B::Time, B::Source>,
                owner_nack_mask: u64,
            ) -> Result<(), CmlSyncError<B::Error>> {
                $(
                    self.arms.$idx.expand(backend, plan, owner_nack_mask)?;
                )+
                Ok(())
            }

            #[inline]
            fn fire_nack_bit(&mut self, bit: NackBit, backend: &mut B, reason: NackReason) {
                $(
                    self.arms.$idx.fire_nack_bit(bit, backend, reason);
                )+
            }

            #[inline]
            fn commit(
                &mut self,
                winner_id: LeafId,
                outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
            ) -> Option<Self::Output> {
                $(
                    if let Some(out) = self.arms.$idx.commit(winner_id, outcome) {
                        return Some(out);
                    }
                )+
                None
            }
        }
    };
}

impl_choose_tuple!(0: E0, 1: E1);
impl_choose_tuple!(0: E0, 1: E1, 2: E2);
impl_choose_tuple!(0: E0, 1: E1, 2: E2, 3: E3);
impl_choose_tuple!(0: E0, 1: E1, 2: E2, 3: E3, 4: E4);
impl_choose_tuple!(0: E0, 1: E1, 2: E2, 3: E3, 4: E4, 5: E5);
impl_choose_tuple!(0: E0, 1: E1, 2: E2, 3: E3, 4: E4, 5: E5, 6: E6);
impl_choose_tuple!(0: E0, 1: E1, 2: E2, 3: E3, 4: E4, 5: E5, 6: E6, 7: E7);

/// 动态同构多路选择组合子（≤ 8 个分支驻留栈上 `SmallVec`，零堆分配）。
pub struct ChooseAll<E> {
    arms: SmallVec<[E; 8]>,
}

/// 从任意同构事件迭代器构造动态多路选择事件。
#[inline]
pub fn choose_all<E>(arms: impl IntoIterator<Item = E>) -> ChooseAll<E> {
    ChooseAll {
        arms: arms.into_iter().collect(),
    }
}

impl<E> CmlCombinators for ChooseAll<E> {}

impl<B, E> CmlEvent<B> for ChooseAll<E>
where
    B: CmlBackend,
    E: CmlEvent<B>,
{
    type Output = E::Output;

    #[inline]
    fn expand(
        &mut self,
        backend: &mut B,
        plan: &mut EventPlan<B::Time, B::Source>,
        owner_nack_mask: u64,
    ) -> Result<(), CmlSyncError<B::Error>> {
        for arm in &mut self.arms {
            arm.expand(backend, plan, owner_nack_mask)?;
        }
        Ok(())
    }

    #[inline]
    fn fire_nack_bit(&mut self, bit: NackBit, backend: &mut B, reason: NackReason) {
        for arm in &mut self.arms {
            arm.fire_nack_bit(bit, backend, reason);
        }
    }

    #[inline]
    fn commit(
        &mut self,
        winner_id: LeafId,
        outcome: &mut Option<LeafOutcome<B::Time, B::Payload>>,
    ) -> Option<Self::Output> {
        for arm in &mut self.arms {
            if let Some(out) = arm.commit(winner_id, outcome) {
                return Some(out);
            }
        }
        None
    }
}

/// 按全局 LIFO 逆序（从最高位索引递减至 0）触发掩码中的全部 `with_nack` 回调。
#[inline]
fn fire_mask_lifo<B, E>(
    event: &mut E,
    backend: &mut B,
    mask: u64,
    nack_count: NackBit,
    reason: NackReason,
) where
    B: CmlBackend,
    E: CmlEvent<B>,
{
    if mask == 0 {
        return;
    }
    for bit in (0..nack_count).rev() {
        if (mask & (1_u64 << bit)) != 0 {
            event.fire_nack_bit(bit, backend, reason);
        }
    }
}

/// 单线程零分配 CML 同步执行器（执行 DESIGN §3.3 的 Step 1–4；Step 5 Lisp 安全点留给调用方）。
pub struct CmlReactor;

impl CmlReactor {
    /// 同步执行任意一等 CML 事件表达式直至唯一分支提交或返回错误。
    pub fn sync<B, E>(backend: &mut B, mut event: E) -> Result<E::Output, CmlSyncError<B::Error>>
    where
        B: CmlBackend,
        E: CmlEvent<B>,
    {
        let mut plan = EventPlan::<B::Time, B::Source>::new();

        // Step 1: Expand & Guard（剪枝 Never、懒求值 Guard、分配 WithNack 位掩码）
        if let Err(err) = event.expand(backend, &mut plan, 0) {
            fire_mask_lifo(
                &mut event,
                backend,
                plan.all_nack_mask,
                plan.nack_count,
                NackReason::Unwound,
            );
            return Err(err);
        }

        if plan.leaves.is_empty() {
            fire_mask_lifo(
                &mut event,
                backend,
                plan.all_nack_mask,
                plan.nack_count,
                NackReason::Closed,
            );
            return Err(CmlSyncError::NoArmedEvents);
        }

        // 按 EventPriority 稳定排序（同优先级严格保持注册顺序）。
        plan.leaves.sort_by_key(|leaf| leaf.priority);

        // 汇总本次 choose 的最早截止时间与去重活跃事件源列表（栈上 SmallVec）。
        let min_deadline = plan.min_deadline();
        let mut armed_sources = SmallVec::<[B::Source; 8]>::new();
        for leaf in &plan.leaves {
            if let LeafKind::Source(src) = leaf.kind
                && !armed_sources.contains(&src)
            {
                armed_sources.push(src);
            }
        }

        let mut last_wait_status: Option<WaitStatus> = None;

        // Step 2 (Priority Poll) <-> Step 3 (Arm & OS Wait)
        let (winner_id, winner_nack_mask, outcome) = loop {
            // 若后端回报已达 min_deadline，用 max(now, target) 吸收微小 OS 定时器提前误差，
            // 保证至少最早到期的时间臂能够立刻结算，不会空转死循环。
            let poll_now = match (last_wait_status, min_deadline) {
                (Some(WaitStatus::DeadlineElapsed), Some(target)) => backend.now().max(target),
                _ => backend.now(),
            };

            let mut ready_winner = None;
            for leaf in &plan.leaves {
                match leaf.kind {
                    LeafKind::Always => {
                        ready_winner = Some((leaf.id, leaf.owner_nack_mask, LeafOutcome::Always));
                        break;
                    }
                    LeafKind::Deadline(at) => {
                        if poll_now >= at {
                            ready_winner =
                                Some((leaf.id, leaf.owner_nack_mask, LeafOutcome::Deadline(at)));
                            break;
                        }
                    }
                    LeafKind::Source(src) => match backend.try_poll(src, poll_now) {
                        Ok(Some(payload)) => {
                            ready_winner = Some((
                                leaf.id,
                                leaf.owner_nack_mask,
                                LeafOutcome::Source(payload),
                            ));
                            break;
                        }
                        Ok(None) => {}
                        Err(err) => {
                            fire_mask_lifo(
                                &mut event,
                                backend,
                                plan.all_nack_mask,
                                plan.nack_count,
                                NackReason::Unwound,
                            );
                            return Err(CmlSyncError::Backend(err));
                        }
                    },
                }
            }

            if let Some(winner) = ready_winner {
                break winner;
            }

            // Step 3: Arm & OS Wait
            match backend.wait_until(min_deadline, &armed_sources) {
                Ok(status) => {
                    last_wait_status = Some(status);
                }
                Err(err) => {
                    fire_mask_lifo(
                        &mut event,
                        backend,
                        plan.all_nack_mask,
                        plan.nack_count,
                        NackReason::Unwound,
                    );
                    return Err(CmlSyncError::Backend(err));
                }
            }
        };

        // Step 4a: 计算落败掩码并按 LIFO 逆序触发 NackReason::LostChoice。
        let lost_mask = plan.all_nack_mask & !winner_nack_mask;
        fire_mask_lifo(
            &mut event,
            backend,
            lost_mask,
            plan.nack_count,
            NackReason::LostChoice,
        );

        // Step 4b: 仅对唯一胜出臂执行 wrap 变换并返回强类型结果。
        let mut outcome_slot = Some(outcome);
        let output = event
            .commit(winner_id, &mut outcome_slot)
            .expect("winning CML leaf must commit exactly once");
        Ok(output)
    }
}

/// [`CmlReactor::sync`] 的顶层便捷入口（对应 CML `sync`）。
#[inline]
pub fn sync<B, E>(backend: &mut B, event: E) -> Result<E::Output, CmlSyncError<B::Error>>
where
    B: CmlBackend,
    E: CmlEvent<B>,
{
    CmlReactor::sync(backend, event)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MockSrc {
        Quit,
        Input,
        Resize,
        Process,
    }

    enum MockStep {
        /// 推进虚拟时钟到 `at` 并使指定源就绪。
        Deliver {
            at: u64,
            src: MockSrc,
            payload: &'static str,
        },
        /// 推进虚拟时钟直至触发最早 deadline。
        AdvanceToDeadline,
        /// 在等待期间模拟底层错误（例如 Lisp `Flow::Signal` / `Quit`）。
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

        fn push_ready(&mut self, src: MockSrc, payload: &'static str) {
            self.ready.push_back((src, payload));
        }

        fn push_step(&mut self, step: MockStep) {
            self.script.push_back(step);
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
                let (_, payload) = self.ready.remove(pos).unwrap();
                Ok(Some(payload))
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
            match self
                .script
                .pop_front()
                .expect("MockBackend wait script exhausted")
            {
                MockStep::Deliver { at, src, payload } => {
                    self.now = self.now.max(at);
                    self.ready.push_back((src, payload));
                    Ok(WaitStatus::Woke)
                }
                MockStep::AdvanceToDeadline => {
                    let target = min_deadline.expect("AdvanceToDeadline requires a deadline arm");
                    self.now = self.now.max(target);
                    Ok(WaitStatus::DeadlineElapsed)
                }
                MockStep::Fail(err) => Err(err),
            }
        }
    }

    // -----------------------------------------------------------------------
    // NackGuard 基础语义测试（Phase 2 既有契约）
    // -----------------------------------------------------------------------

    #[test]
    fn commit_suppresses_nack_and_returns_state() {
        let fired = Rc::new(RefCell::new(Vec::new()));
        let fired_clone = Rc::clone(&fired);
        let mut guard = NackGuard::new(41_u32, move |val, reason| {
            fired_clone.borrow_mut().push((val, reason));
        });
        *guard.state_mut() += 1;
        let committed = guard.commit();
        assert_eq!(committed, 42);
        assert!(fired.borrow().is_empty());
    }

    #[test]
    fn drop_without_commit_invokes_nack_once_with_unwound() {
        let fired = Rc::new(RefCell::new(Vec::new()));
        {
            let fired_clone = Rc::clone(&fired);
            let _guard = NackGuard::new("ime-lease", move |val, reason| {
                fired_clone.borrow_mut().push((val, reason));
            });
        }
        assert_eq!(*fired.borrow(), vec![("ime-lease", NackReason::Unwound)]);
    }

    #[test]
    fn explicit_cancel_fires_once_with_given_reason() {
        let fired = Rc::new(RefCell::new(Vec::new()));
        let fired_clone = Rc::clone(&fired);
        let guard = NackGuard::new(7_i32, move |val, reason| {
            fired_clone.borrow_mut().push((val, reason));
        });
        guard.cancel(NackReason::Cancelled);
        assert_eq!(*fired.borrow(), vec![(7, NackReason::Cancelled)]);
    }

    #[test]
    fn nested_guards_unwind_in_strict_lifo_order_on_early_error() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let run = || -> Result<(), &'static str> {
            let log1 = Rc::clone(&log);
            let _outer = NackGuard::new("outer", move |name, reason| {
                log1.borrow_mut().push((name, reason));
            });
            let log2 = Rc::clone(&log);
            let mut inner = NackGuard::new("inner", move |name, reason| {
                log2.borrow_mut().push((name, reason));
            });
            inner.set_default_nack_reason(NackReason::TimedOut);
            Err("simulated-lisp-error")?;
            Ok(())
        };
        assert_eq!(run(), Err("simulated-lisp-error"));
        assert_eq!(
            *log.borrow(),
            vec![
                ("inner", NackReason::TimedOut),
                ("outer", NackReason::Unwound),
            ]
        );
    }

    #[test]
    fn event_priority_orders_critical_above_user_input_and_render() {
        assert!(EventPriority::Critical < EventPriority::UserInput);
        assert!(EventPriority::UserInput < EventPriority::SystemNotification);
        assert!(EventPriority::SystemNotification < EventPriority::Timer);
        assert!(EventPriority::Timer < EventPriority::Render);
    }

    // -----------------------------------------------------------------------
    // 完整一等 CML 组合子与 CmlReactor::sync 测试（Phase 4）
    // -----------------------------------------------------------------------

    #[test]
    fn never_is_pruned_and_alone_fires_nack_with_closed() {
        let mut backend = MockBackend::new(0);
        let ev = with_nack(never::<u32>(), |b: &mut MockBackend, reason| {
            b.log.push(format!("never-nack:{reason:?}"));
        });
        let err = sync(&mut backend, ev).unwrap_err();
        assert_eq!(err, CmlSyncError::NoArmedEvents);
        assert_eq!(backend.log, vec!["never-nack:Closed"]);
        assert!(backend.wait_calls.is_empty());
    }

    #[test]
    fn choose_respects_priority_over_registration_order_and_prunes_never() {
        let mut backend = MockBackend::new(100);
        backend.push_ready(MockSrc::Input, "key-a");
        backend.push_ready(MockSrc::Quit, "C-g");
        backend.push_ready(MockSrc::Resize, "resize");

        // 刻意把低优先级注册在前面，验证 Step 2 严格按 EventPriority 仲裁。
        let ev = choose((
            never(),
            always(EventPriority::Render, "render-always"),
            deadline(EventPriority::Timer, 50).wrap(|_| "expired-timer"),
            base(EventPriority::SystemNotification, MockSrc::Resize),
            base(EventPriority::UserInput, MockSrc::Input),
            base(EventPriority::Critical, MockSrc::Quit),
        ));

        let winner = sync(&mut backend, ev).expect("Critical must win");
        assert_eq!(winner, "C-g");
        assert!(
            backend.wait_calls.is_empty(),
            "ready leaf must settle in Step 2 with zero OS wait"
        );
    }

    #[test]
    fn same_priority_uses_stable_registration_order_and_wrap_only_runs_on_winner() {
        let mut backend = MockBackend::new(100);
        let loser_wrapped = Rc::new(RefCell::new(false));
        let loser_flag = Rc::clone(&loser_wrapped);

        let ev = choose((
            deadline(EventPriority::Timer, 80).wrap(|at| format!("caller-timeout@{at}")),
            deadline(EventPriority::Timer, 50).wrap(move |at| {
                *loser_flag.borrow_mut() = true;
                format!("key-echo@{at}")
            }),
        ));

        let winner = sync(&mut backend, ev).expect("first registered Timer arm wins tie");
        assert_eq!(winner, "caller-timeout@80");
        assert!(
            !*loser_wrapped.borrow(),
            "wrap must NEVER execute on a losing arm"
        );
    }

    #[test]
    fn guard_is_strictly_lazy_until_sync_begins() {
        let mut backend = MockBackend::new(10);
        let built = Rc::new(RefCell::new(false));
        let built_flag = Rc::clone(&built);

        let ev = guard(move |b: &mut MockBackend| {
            *built_flag.borrow_mut() = true;
            let now = b.now();
            b.log.push(format!("guard@{now}"));
            Ok(always(EventPriority::UserInput, 99_u32))
        });

        assert!(
            !*built.borrow(),
            "guard closure must not execute at event construction time"
        );
        let out = sync(&mut backend, ev).expect("guarded always");
        assert!(
            *built.borrow(),
            "guard closure must execute during sync Step 1"
        );
        assert_eq!(out, 99);
        assert_eq!(backend.log, vec!["guard@10"]);
    }

    #[test]
    fn nested_with_nack_fires_only_losing_subtrees_in_strict_lifo_order() {
        let mut backend = MockBackend::new(0);
        backend.push_ready(MockSrc::Input, "k");

        // 共享祖先 shared-outer 同时包裹胜出臂（Input）与落败臂（Timer）；
        // Input 胜出时：
        // - shared-outer 位于胜出路径上（owner_nack_mask 包含该位），绝不触发！
        // - loser-outer -> loser-inner 均位于落败路径上，必须按严格 LIFO 顺序
        //   （loser-inner 先、loser-outer 后）以 NackReason::LostChoice 触发！
        // - sibling-never 虽无叶子，也属于落败分支，必须按 LIFO 触发 LostChoice！
        let ev = with_nack(
            choose((
                with_nack(
                    base(EventPriority::UserInput, MockSrc::Input),
                    |b: &mut MockBackend, r| b.log.push(format!("winner-nack:{r:?}")),
                ),
                with_nack(
                    with_nack(
                        deadline(EventPriority::Timer, 500).wrap(|_| "timeout"),
                        |b: &mut MockBackend, r| b.log.push(format!("loser-inner:{r:?}")),
                    ),
                    |b: &mut MockBackend, r| b.log.push(format!("loser-outer:{r:?}")),
                ),
                with_nack(never(), |b: &mut MockBackend, r| {
                    b.log.push(format!("sibling-never:{r:?}"));
                }),
            )),
            |b: &mut MockBackend, r| b.log.push(format!("shared-outer:{r:?}")),
        );

        let out = sync(&mut backend, ev).expect("Input wins");
        assert_eq!(out, "k");
        assert_eq!(
            backend.log,
            vec![
                "sibling-never:LostChoice",
                "loser-inner:LostChoice",
                "loser-outer:LostChoice",
            ]
        );
    }

    #[test]
    fn blocking_wait_aggregates_min_deadline_and_nacks_losing_arms() {
        let mut backend = MockBackend::new(100);
        // 第 1 次阻塞时先推进到最早 deadline（120ms，对应 KeyEcho）。
        backend.push_step(MockStep::AdvanceToDeadline);

        let caller_deadline = Some(500_u64);
        let key_echo_deadline = Some(120_u64);
        let auto_save_deadline = Some(300_u64);
        let display_idle_deadline = Some(120_u64);

        let ev = choose((
            with_nack(
                base(EventPriority::UserInput, MockSrc::Input).wrap(|s| format!("input:{s}")),
                |b: &mut MockBackend, r| b.log.push(format!("input-nack:{r:?}")),
            ),
            caller_deadline.map(|at| {
                deadline(EventPriority::Timer, at).wrap(|_| "caller-timeout".to_string())
            }),
            key_echo_deadline.map(|at| {
                with_nack(
                    deadline(EventPriority::Timer, at).wrap(|_| "key-echo".to_string()),
                    |b: &mut MockBackend, r| b.log.push(format!("echo-nack:{r:?}")),
                )
            }),
            auto_save_deadline.map(|at| {
                with_nack(
                    deadline(EventPriority::Timer, at).wrap(|_| "auto-save".to_string()),
                    |b: &mut MockBackend, r| b.log.push(format!("autosave-nack:{r:?}")),
                )
            }),
            display_idle_deadline.map(|at| {
                with_nack(
                    deadline(EventPriority::Render, at).wrap(|_| "display-idle".to_string()),
                    |b: &mut MockBackend, r| b.log.push(format!("idle-nack:{r:?}")),
                )
            }),
        ));

        let out = sync(&mut backend, ev).expect("KeyEcho beats DisplayIdle at 120ms");
        assert_eq!(out, "key-echo");
        assert_eq!(backend.wait_calls, vec![(Some(120), vec![MockSrc::Input])]);
        // KeyEcho 胜出，Input / AutoSave / DisplayIdle 均按 LIFO 收到 LostChoice。
        assert_eq!(
            backend.log,
            vec![
                "idle-nack:LostChoice",
                "autosave-nack:LostChoice",
                "input-nack:LostChoice",
            ]
        );
    }

    #[test]
    fn backend_error_during_wait_unwinds_all_armed_nacks_in_lifo_order() {
        let mut backend = MockBackend::new(0);
        backend.push_step(MockStep::Fail("lisp-throw"));

        let ev = with_nack(
            choose((
                with_nack_scope(
                    |b: &mut MockBackend| {
                        b.log.push("acquire:ime".to_string());
                        Ok(("ime-lease", base(EventPriority::UserInput, MockSrc::Input)))
                    },
                    |b: &mut MockBackend, lease, r| {
                        b.log.push(format!("rollback:{lease}:{r:?}"));
                    },
                )
                .wrap(|(_, s)| s),
                with_nack(
                    deadline(EventPriority::Timer, 200).wrap(|_| "timeout"),
                    |b: &mut MockBackend, r| b.log.push(format!("timer-nack:{r:?}")),
                ),
            )),
            |b: &mut MockBackend, r| b.log.push(format!("outer-nack:{r:?}")),
        );

        let err = sync(&mut backend, ev).unwrap_err();
        assert_eq!(err, CmlSyncError::Backend("lisp-throw"));
        assert_eq!(
            backend.log,
            vec![
                "acquire:ime",
                "timer-nack:Unwound",
                "rollback:ime-lease:Unwound",
                "outer-nack:Unwound",
            ]
        );
    }

    #[test]
    fn with_nack_scope_transfers_state_on_win_and_rolls_back_on_loss() {
        // 1. 胜出路径：将获取的 lease 所有权随输出一并交还调用方，绝不调用 on_nack。
        let mut backend = MockBackend::new(0);
        backend.push_step(MockStep::Deliver {
            at: 15,
            src: MockSrc::Input,
            payload: "f",
        });

        let ev_win = choose((
            with_nack_scope(
                |b: &mut MockBackend| {
                    b.log.push("acquire:popup".to_string());
                    Ok((42_u32, base(EventPriority::UserInput, MockSrc::Input)))
                },
                |b: &mut MockBackend, token, reason| {
                    b.log.push(format!("hide:{token}:{reason:?}"));
                },
            )
            .wrap(|(token, key)| format!("selected:{token}:{key}")),
            deadline(EventPriority::Timer, 50).wrap(|_| "timed-out".to_string()),
        ));

        assert_eq!(sync(&mut backend, ev_win).unwrap(), "selected:42:f");
        assert_eq!(backend.log, vec!["acquire:popup"]);

        // 2. 落败路径：超时先到 -> 线性归还 token 给 on_nack(LostChoice)。
        let mut backend2 = MockBackend::new(0);
        backend2.push_step(MockStep::AdvanceToDeadline);

        let ev_lose = choose((
            with_nack_scope(
                |b: &mut MockBackend| {
                    b.log.push("acquire:popup".to_string());
                    Ok((99_u32, base(EventPriority::UserInput, MockSrc::Input)))
                },
                |b: &mut MockBackend, token, reason| {
                    b.log.push(format!("hide:{token}:{reason:?}"));
                },
            )
            .wrap(|(token, key)| format!("selected:{token}:{key}")),
            deadline(EventPriority::Timer, 50).wrap(|_| "timed-out".to_string()),
        ));

        assert_eq!(sync(&mut backend2, ev_lose).unwrap(), "timed-out");
        assert_eq!(backend2.log, vec!["acquire:popup", "hide:99:LostChoice"]);
    }

    #[test]
    fn choose_all_and_either_support_dynamic_homogeneous_and_conditional_arms() {
        let mut backend = MockBackend::new(10);
        backend.push_step(MockStep::Deliver {
            at: 25,
            src: MockSrc::Process,
            payload: "proc-out",
        });

        let arms = [MockSrc::Resize, MockSrc::Process]
            .into_iter()
            .map(|src| {
                let prio = if src == MockSrc::Resize {
                    EventPriority::SystemNotification
                } else {
                    EventPriority::Timer
                };
                base(prio, src)
            });

        let ev = choose((
            choose_all(arms),
            guard(|b: &mut MockBackend| {
                if b.now() > 100 {
                    Ok(either_left(always(EventPriority::Critical, "late")))
                } else {
                    Ok(either_right(
                        deadline(EventPriority::Timer, 200).wrap(|_| "deadline"),
                    ))
                }
            }),
        ));

        let out = sync(&mut backend, ev).expect("process output arrives before deadline");
        assert_eq!(out, "proc-out");
    }

    #[test]
    fn nested_reentrant_sync_frames_remain_isolated_on_stack() {
        // 模拟 Step 5 Lisp 安全点（如 sit-for 回调中递归调 read-char）：
        // 外层与内层各自在栈上独立执行 CmlReactor::sync，互不污染掩码或状态。
        let mut backend = MockBackend::new(0);
        backend.push_step(MockStep::AdvanceToDeadline);
        let outer_timer = sync(
            &mut backend,
            with_nack(
                deadline(EventPriority::Timer, 10).wrap(|_| "outer-tick"),
                |b: &mut MockBackend, r| b.log.push(format!("outer-nack:{r:?}")),
            ),
        )
        .unwrap();
        assert_eq!(outer_timer, "outer-tick");

        // 模拟回调内打开一个全新内层 sync() 帧。
        backend.push_ready(MockSrc::Quit, "inner-quit");
        let inner = sync(
            &mut backend,
            choose((
                base(EventPriority::Critical, MockSrc::Quit),
                with_nack(
                    deadline(EventPriority::Timer, 50).wrap(|_| "inner-timeout"),
                    |b: &mut MockBackend, r| b.log.push(format!("inner-nack:{r:?}")),
                ),
            )),
        )
        .unwrap();
        assert_eq!(inner, "inner-quit");
        assert_eq!(backend.log, vec!["inner-nack:LostChoice"]);
    }
}
