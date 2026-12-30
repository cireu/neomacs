//! 增量计算底层无关契约、三态控制通道、精确作业键与基础取消/依赖原语。

use core::fmt;
use smallvec::SmallVec;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub use neomacs_cml::{NackReason, WakeNotifier};
pub use neomacs_mlmod::{AsBrand, Branded, Guard, InvariantBrand, with_fresh, with_fresh_state};

/// 内部只读轮次序号（私有构造，禁止外部伪造 `RevId(42)`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RevId(u64);

impl RevId {
    /// 只读导出序号（仅供 `WorkKey` 去重与遥测展示，不可反向伪造能力）。
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// 跨帧/跨线程自失效轮次租约（不可伪造；推进 [`RevClock`] 后自动 `!is_live()`）。
///
/// 天然实现 [`DepToken`]，推进后所有历史租约瞬间自动失效，无需手工传递并比对 `verified_rev`。
#[derive(Clone, Debug)]
pub struct RevLease {
    epoch: Arc<AtomicU64>,
    expected: u64,
}

impl RevLease {
    /// O(1) 原子检查该轮次是否仍为当前最新活跃轮次；时钟一旦推进即自动返回 `false`。
    #[inline]
    pub fn is_live(&self) -> bool {
        self.epoch.load(Ordering::Acquire) == self.expected
    }

    /// 获取该租约绑定的只读轮次序号。
    #[inline]
    pub const fn rev_id(&self) -> RevId {
        RevId(self.expected)
    }
}

impl DepToken for RevLease {
    #[inline]
    fn is_valid(&self) -> bool {
        self.is_live()
    }
}

/// 不可伪造、不可复制的线性名义轮次能力（Unforgeable Affine Nominal Capability）：
/// - 仅能由 [`RevClock::advance_with`] 或 [`RevClock::advance_with_state`] 在 Rank-2 `for<'id>` 作用域内签发；
/// - 不可 `Copy` / `Clone`，无法逃逸出作用域，且 `'id` 严格不变，跨轮绝不可混用。
#[derive(Debug)]
pub struct RevCap<'id> {
    lease: RevLease,
    _brand: InvariantBrand<'id>,
}

impl<'id> RevCap<'id> {
    /// 铸造绑定到本轮次的自失效租约（`Arc::clone`，零堆分配）。
    #[inline]
    pub fn lease(&self) -> RevLease {
        self.lease.clone()
    }

    /// 获取当前只读轮次序号。
    #[inline]
    pub const fn rev_id(&self) -> RevId {
        self.lease.rev_id()
    }

    /// 取出本轮次的零大小不变品牌见证。
    #[inline]
    pub const fn brand(&self) -> InvariantBrand<'id> {
        self._brand
    }

    /// 当前能力是否仍为最新活跃轮次。
    #[inline]
    pub fn is_live(&self) -> bool {
        self.lease.is_live()
    }
}

impl<'id> AsBrand<'id> for RevCap<'id> {
    #[inline]
    fn as_brand(&self) -> InvariantBrand<'id> {
        self._brand
    }
}

/// 根单调名义时钟（由宿主独占）：
/// - 只允许单调推进（跳过 0），绝不允许回退或外部指定数值；
/// - 每次推进自动令所有历史 [`RevLease`] 原子失效。
#[derive(Debug)]
pub struct RevClock {
    epoch: Arc<AtomicU64>,
}

impl Default for RevClock {
    fn default() -> Self {
        Self::new()
    }
}

impl RevClock {
    /// 创建初始根时钟（起始轮次 1）。
    pub fn new() -> Self {
        Self {
            epoch: Arc::new(AtomicU64::new(1)),
        }
    }

    /// 单调递增内部代际（立即令全部历史 [`RevLease`] 自动失效）。
    #[inline]
    fn bump_epoch(&mut self) -> u64 {
        let mut next = self.epoch.load(Ordering::Relaxed).wrapping_add(1);
        if next == 0 {
            next = 1;
        }
        self.epoch.store(next, Ordering::Release);
        next
    }

    /// 推进到下一轮次并立即令全部旧 [`RevLease`] 自动失效，返回新轮次租约（零堆分配）。
    #[inline]
    pub fn advance(&mut self) -> RevLease {
        let expected = self.bump_epoch();
        RevLease {
            epoch: Arc::clone(&self.epoch),
            expected,
        }
    }

    /// 立即推进时钟以令全部旧 [`RevLease`] 失效（常用于进入写阶段时撤销上一轮只读租约）。
    #[inline]
    pub fn invalidate(&mut self) {
        let _ = self.bump_epoch();
    }

    /// 读取当前活跃轮次的租约（不推进时钟，零堆分配）。
    #[inline]
    pub fn current_lease(&self) -> RevLease {
        let expected = self.epoch.load(Ordering::Acquire);
        RevLease {
            epoch: Arc::clone(&self.epoch),
            expected,
        }
    }

    /// 只读查看当前轮次序号（供遥测与断言使用）。
    #[inline]
    pub fn current_rev_id(&self) -> RevId {
        RevId(self.epoch.load(Ordering::Acquire))
    }

    /// Rank-2 `generativity` 推进入口（0 `unsafe`）：
    /// 推进时钟失效所有旧租约，并在 `for<'id>` 作用域内签发全新不可逃逸的名义能力 [`RevCap<'id>`]。
    #[inline]
    pub fn advance_with<R>(&mut self, f: impl for<'id> FnOnce(RevCap<'id>) -> R) -> R {
        let lease = self.advance();
        with_fresh(move |guard| {
            f(RevCap {
                lease,
                _brand: guard.brand(),
            })
        })
    }

    /// 宿主内嵌时钟的 Rank-2 `generativity` 推进入口（0 `unsafe`、零借用冲突）：
    /// 先经 `clock_of(&mut state)` 推进宿主内部时钟并释放 `&mut RevClock` 借用，
    /// 再将完整 `state` 连同全新不变名义品牌 [`RevCap<'id>`] 移入 `for<'id>` 闭包。
    #[inline]
    pub fn advance_with_state<S, R>(
        mut state: S,
        clock_of: impl FnOnce(&mut S) -> &mut RevClock,
        f: impl for<'id> FnOnce(S, RevCap<'id>) -> R,
    ) -> R {
        let lease = clock_of(&mut state).advance();
        with_fresh_state(state, move |state, guard| {
            f(
                state,
                RevCap {
                    lease,
                    _brand: guard.brand(),
                },
            )
        })
    }
}

/// 精确无碰撞语义作业身份键（24 字节 `Copy`，零堆分配）：
/// - 供并发解释器私有 [`crate::FlightScope`] 跨帧去重、同 `rev` 完成缓存复用与跨解释器接管；
/// - 串行解释器直接忽略；
/// - 不同业务模块以 `tag` 隔离命名空间，同一 `FlightScope` 可安全托管任意输出类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkKey {
    pub tag: u32,
    pub rev: u64,
    pub lo: u64,
    pub hi: u64,
}

impl WorkKey {
    #[inline]
    pub const fn new(tag: u32, rev: u64, lo: u64, hi: u64) -> Self {
        Self { tag, rev, lo, hi }
    }
}

/// 1-Slot Push-Dirty 依赖凭证抽象（生产侧由 `neovm_value::WatchGuard` / `DepGuard` 实现）。
///
/// 契约：[`Self::is_valid`] 必须在主线程与任意后台 worker 线程上均无锁、无 TLS 安全。
pub trait DepToken: Clone + Send + Sync + fmt::Debug + 'static {
    /// O(1) 判脏（返回 `true` 表示自捕获以来未失效）。
    fn is_valid(&self) -> bool;
}

/// 运行期环检测错误构造契约：允许各解释器在检测到跨槽间接环时生成对应的后端错误值。
pub trait FromCycleError {
    fn cycle_detected() -> Self;
}

/// 标准增量计算错误包装：显式区分运行期环检测与业务后端自定义错误。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IncError<E = ()> {
    /// 同一稳定化轮次内重入正在计算中的 `IncSlot`。
    CycleDetected,
    /// 业务/执行后端返回的自定义错误。
    Backend(E),
}

impl<E> FromCycleError for IncError<E> {
    #[inline]
    fn cycle_detected() -> Self {
        Self::CycleDetected
    }
}

impl FromCycleError for &'static str {
    #[inline]
    fn cycle_detected() -> Self {
        "cycle detected in incremental slot"
    }
}

impl FromCycleError for String {
    #[inline]
    fn cycle_detected() -> Self {
        "cycle detected in incremental slot".to_owned()
    }
}

/// 依赖捕获作用域抽象：保证“先 arm/record → 后 read → 提交前统一重验”。
pub trait DepScope: Sized {
    type Token: DepToken;

    /// 将一个正向依赖登记到当前作用域。
    fn record(&mut self, dep: Self::Token);

    /// 校验当前作用域内已登记的全部依赖是否仍然有效且未被显式取消。
    fn is_valid(&self) -> bool;

    /// 若计算期间未发生并发写撕裂则提交全部依赖凭证；否则返回 `None` 并在 `Drop` 时自动取消。
    fn commit(self) -> Option<SmallVec<[Self::Token; 4]>>;

    /// 显式取消本作用域。
    fn cancel(&self);
}

/// 轻量内置原子依赖源（适用于独立模块与单测，零 GC/堆耦合）。
#[derive(Clone, Debug)]
pub struct AtomicDepSource {
    epoch: Arc<AtomicU64>,
}

impl Default for AtomicDepSource {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicDepSource {
    pub fn new() -> Self {
        Self {
            epoch: Arc::new(AtomicU64::new(1)),
        }
    }

    /// 递增版本号，立即使所有旧 [`AtomicDepToken`] 失效。
    #[inline]
    pub fn bump(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
    }

    /// 当前版本号。
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// 捕获当前版本的依赖凭证。
    #[inline]
    pub fn token(&self) -> AtomicDepToken {
        AtomicDepToken {
            epoch: Arc::clone(&self.epoch),
            expected: self.epoch(),
        }
    }
}

/// 基于单原子代际号的 [`DepToken`] 实现（`Clone` 仅增加 `Arc` 计数，零额外堆分配）。
#[derive(Clone, Debug)]
pub struct AtomicDepToken {
    epoch: Arc<AtomicU64>,
    expected: u64,
}

impl AtomicDepToken {
    /// 构造一个永不失效的常亮依赖凭证。
    pub fn always_valid() -> Self {
        static ALWAYS: std::sync::OnceLock<Arc<AtomicU64>> = std::sync::OnceLock::new();
        let epoch = Arc::clone(ALWAYS.get_or_init(|| Arc::new(AtomicU64::new(0))));
        Self { epoch, expected: 0 }
    }
}

impl DepToken for AtomicDepToken {
    #[inline]
    fn is_valid(&self) -> bool {
        self.epoch.load(Ordering::Acquire) == self.expected
    }
}

/// 通用内存依赖作用域（栈内联 4 项常见依赖，支持提交前全量重验）。
#[derive(Debug)]
pub struct SimpleDepScope<D: DepToken> {
    deps: SmallVec<[D; 4]>,
    cancelled: Arc<AtomicBool>,
    committed: bool,
}

impl<D: DepToken> Default for SimpleDepScope<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: DepToken> SimpleDepScope<D> {
    pub fn new() -> Self {
        Self {
            deps: SmallVec::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
            committed: false,
        }
    }

    pub fn deps(&self) -> &[D] {
        &self.deps
    }
}

impl<D: DepToken> DepScope for SimpleDepScope<D> {
    type Token = D;

    #[inline]
    fn record(&mut self, dep: Self::Token) {
        self.deps.push(dep);
    }

    #[inline]
    fn is_valid(&self) -> bool {
        !self.cancelled.load(Ordering::Acquire) && self.deps.iter().all(DepToken::is_valid)
    }

    #[inline]
    fn commit(mut self) -> Option<SmallVec<[Self::Token; 4]>> {
        if self.is_valid() {
            self.committed = true;
            Some(core::mem::take(&mut self.deps))
        } else {
            None
        }
    }

    #[inline]
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

impl<D: DepToken> Drop for SimpleDepScope<D> {
    fn drop(&mut self) {
        if !self.committed {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

/// 协作式取消错误标记。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

/// 无锁协作取消探测接口（跨线程零 TLS，供 [`crate::WorkUnit::run`] 协作轮询）。
pub trait CancelCheck: Send + Sync {
    fn is_cancelled(&self) -> bool;

    #[inline]
    fn check(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }
}

/// 永不取消的零大小哨兵（用于纯同步无取消路径）。
#[derive(Clone, Copy, Debug, Default)]
pub struct NeverCancel;

impl CancelCheck for NeverCancel {
    #[inline]
    fn is_cancelled(&self) -> bool {
        false
    }
}

/// 复合协作取消检查器：同时监听显式取消标志与一组上游 [`DepToken`]。
#[derive(Clone, Debug)]
pub struct CompositeCancelCheck<D: DepToken> {
    cancelled: Arc<AtomicBool>,
    deps: SmallVec<[D; 4]>,
}

impl<D: DepToken> CompositeCancelCheck<D> {
    pub fn new(cancelled: Arc<AtomicBool>, deps: SmallVec<[D; 4]>) -> Self {
        Self { cancelled, deps }
    }
}

impl<D: DepToken> CancelCheck for CompositeCancelCheck<D> {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire) || !self.deps.iter().all(DepToken::is_valid)
    }
}

/// 提升到解释器 `Repr` 层的三态控制信号：
/// - `Ready(T)`：正常收敛；
/// - `Degraded`：非中止降级（如帧预算超时），在 `join` 中与兄弟臂经张量积合并而不取消，
///   可被 [`crate::ReflectAlgebra::reflect`] 观测反思；
/// - `Abort`：纯粹硬中止控制流，穿透 `ifte` / `reflect` 并在 `join` 中立即短路取消兄弟在途作业。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IncSignal<T, H, E> {
    Ready(T),
    Degraded { value: Option<T>, in_flight: bool },
    Abort(IncAbort<H, E>),
}

/// 中止细分原因（纯 3 态，优先级全序：`Preempted ≺ Effect ≺ Backend`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IncAbort<H, E> {
    /// 代数效应中止（如纯 Rust 路径遇未着色区间或动态 `:eval`，或不可缓存早退），穿透一切组合子直达安全点。
    Effect(H),
    /// 被高优事件（`P0 Quit` / `P0 UpstreamDirty` / `P1 UserInput`）抢占，已取消在途作业。
    Preempted(NackReason),
    /// 底层执行/后端错误或运行期环检测报错。
    Backend(E),
}

impl<H, E> IncAbort<H, E> {
    /// 中止优先级全序（数值越小越优先）：`Preempted ≺ Effect ≺ Backend`。
    #[inline]
    pub fn priority_rank(&self) -> u8 {
        match self {
            Self::Preempted(_) => 0,
            Self::Effect(_) => 1,
            Self::Backend(_) => 2,
        }
    }

    /// 按全序保留更高优先级的中止原因（同级保持左偏确定性）。
    #[inline]
    pub fn higher_priority(self, other: Self) -> Self {
        if self.priority_rank() <= other.priority_rank() {
            self
        } else {
            other
        }
    }

    /// 将中止原因映射为底层取消使用的 [`NackReason`]。
    #[inline]
    pub fn to_nack_reason(&self) -> NackReason {
        match self {
            Self::Preempted(r) => *r,
            Self::Effect(_) => NackReason::LostChoice,
            Self::Backend(_) => NackReason::Unwound,
        }
    }
}

impl<T, H, E> IncSignal<T, H, E> {
    #[inline]
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    #[inline]
    pub fn is_degraded(&self) -> bool {
        matches!(self, Self::Degraded { .. })
    }

    #[inline]
    pub fn is_abort(&self) -> bool {
        matches!(self, Self::Abort(_))
    }

    /// Functor 映射（保持控制通道不变）。
    #[inline]
    pub fn map<B>(self, f: impl FnOnce(T) -> B) -> IncSignal<B, H, E> {
        match self {
            Self::Ready(v) => IncSignal::Ready(f(v)),
            Self::Degraded { value, in_flight } => IncSignal::Degraded {
                value: value.map(f),
                in_flight,
            },
            Self::Abort(a) => IncSignal::Abort(a),
        }
    }

    /// 降级通道保真染色（`reflect` 的 `on_pending` 专用）：
    /// 将 `Ready(b)` 保持在 `Degraded { value: Some(b), in_flight }` 通道内，
    /// 绝不洗白为 `Ready` 误提交外层 `memo`，同时原样穿透 `Abort`。
    #[inline]
    pub fn taint_degraded(self, parent_in_flight: bool) -> Self {
        match self {
            Self::Ready(v) => Self::Degraded {
                value: Some(v),
                in_flight: parent_in_flight,
            },
            Self::Degraded { value, in_flight } => Self::Degraded {
                value,
                in_flight: parent_in_flight || in_flight,
            },
            Self::Abort(a) => Self::Abort(a),
        }
    }

    /// 控制通道张量积 $\otimes$：刻画 `join(a, b)` 的三态合并语义。
    #[inline]
    pub fn tensor_join<B>(self, other: IncSignal<B, H, E>) -> IncSignal<(T, B), H, E> {
        match (self, other) {
            (Self::Ready(a), IncSignal::Ready(b)) => IncSignal::Ready((a, b)),
            (Self::Ready(a), IncSignal::Degraded { value, in_flight }) => IncSignal::Degraded {
                value: value.map(|b| (a, b)),
                in_flight,
            },
            (Self::Degraded { value, in_flight }, IncSignal::Ready(b)) => IncSignal::Degraded {
                value: value.map(|a| (a, b)),
                in_flight,
            },
            (
                Self::Degraded {
                    value: va,
                    in_flight: fa,
                },
                IncSignal::Degraded {
                    value: vb,
                    in_flight: fb,
                },
            ) => IncSignal::Degraded {
                value: va.zip(vb),
                in_flight: fa || fb,
            },
            (Self::Abort(a), IncSignal::Abort(b)) => IncSignal::Abort(a.higher_priority(b)),
            (Self::Abort(a), _) => IncSignal::Abort(a),
            (_, IncSignal::Abort(b)) => IncSignal::Abort(b),
        }
    }
}

/// 编译期零字节闭包防回归断言（要求 Rust 1.79+ inline `const` 块）。
///
/// 用于热路径特化场景，静态保证闭包未隐式捕获任何堆或栈状态。
#[inline(always)]
pub fn zst<F>(f: F) -> F {
    const {
        assert!(
            core::mem::size_of::<F>() == 0,
            "closure captured non-ZST state"
        );
    }
    f
}
