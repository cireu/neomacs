//! 跨边界增量派生计算底座：`DepGuard` / `DepRegistrar` / `WatchDepScope` / `DerivedSlot<Q>`。
//!
//! 站在 `!Send` 可变 Lisp 堆（`WatchScope` / `WatchSignal` / `DomainMask`）与纯值派生世界
//! （`neomacs_inc::IncSlot` / `PullDemandInterp`）之间，统一提供：
//! - **栈内联零分配依赖合取**（[`DepGuard`]：融合粗域、精确 `WatchSignal`、上游派生信号与静态原子代际）；
//! - **事务式 R2→R3 防撕裂**（[`DepRegistrar`] + [`WatchScope::commit`]，计算期间并发修改 fail-closed 不入缓存）；
//! - **Salsa Early Cutoff + GC 弃根解耦**（复用 [`neomacs_inc::IncSlot`] 独立无根 `cutoff_key`，
//!   GC 弃根后重算等价值仍可截断下游，绝不误触发 [`WatchSignal::bump`]）；
//! - **99% Green 零堆分配快路径**（支持借用直返与 `PullDemandInterp` Tagless Final 组合求值）。

use std::sync::atomic::{AtomicU64, Ordering};

use neomacs_inc::{
    CancelCheck, CoreExprExt, DepScope, DepToken, Inc, IncAbort, IncDerivedOps, IncError, IncOps,
    IncSignal, IncSlot, MemoVal, NackReason, PullDemandInterp,
};
use smallvec::{SmallVec, smallvec};

use super::watch_lot::{
    DomainMask, HeapWatchTarget, SymbolSlot, WatchGuard, WatchResult, WatchScope, WatchSignal,
    watch_domain, watch_domain_graph,
};
use crate::intern::SymId;
use crate::symbol::Obarray;
use crate::tagged::SymbolMode;
use crate::tagged::value::TaggedValue;

/// 静态外部原子代际探针（兼容尚未迁入 `WatchParkingLot` 的全局/静态原子时钟，
/// 如 `CHAR_TABLE_WRITE_TICK`、`FONTSET_REGISTRY.generation`、`KEYMAP_MUTATION_EPOCH`）。
#[derive(Clone, Copy, Debug)]
pub struct StaticEpochDep {
    ptr: &'static AtomicU64,
    base: u64,
}

impl StaticEpochDep {
    /// 捕获静态原子时钟当前的代际号作为依赖基线（`Acquire`）。
    #[inline]
    pub fn capture(ptr: &'static AtomicU64) -> Self {
        Self {
            ptr,
            base: ptr.load(Ordering::Acquire),
        }
    }

    /// 以显式基线构造静态代际探针。
    #[inline]
    pub const fn from_base(ptr: &'static AtomicU64, base: u64) -> Self {
        Self { ptr, base }
    }

    /// 检查静态原子时钟是否仍停留在基线代际。
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.ptr.load(Ordering::Acquire) == self.base
    }

    /// 读取捕获时的基线代际号。
    #[inline]
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// 返回底层静态原子指针引用。
    #[inline]
    pub const fn atomic(&self) -> &'static AtomicU64 {
        self.ptr
    }
}

/// 跨边界依赖合取凭证（CML `choose` 析取的精确对偶：任一依赖变脏即整体失效）。
///
/// 栈内联 `SmallVec`，常见 1~2 项额外信号与 1~2 项静态时钟零堆分配，
/// 同时实现 [`neomacs_inc::DepToken`] 与 [`neomacs_inc::CancelCheck`]。
#[derive(Clone, Debug, Default)]
pub struct DepGuard {
    watch: Option<WatchGuard>,
    extra_signals: SmallVec<[(WatchSignal, u64); 2]>,
    static_epochs: SmallVec<[StaticEpochDep; 2]>,
}

static_assertions::assert_impl_all!(DepGuard: Clone, Send, Sync);

impl DepGuard {
    /// 构造空依赖凭证（恒有效）。
    #[inline]
    pub fn empty() -> Self {
        Self {
            watch: None,
            extra_signals: SmallVec::new(),
            static_epochs: SmallVec::new(),
        }
    }

    /// 仅由一枚 [`WatchGuard`] 构造依赖凭证。
    #[inline]
    pub fn from_watch(watch: WatchGuard) -> Self {
        Self {
            watch: Some(watch),
            extra_signals: SmallVec::new(),
            static_epochs: SmallVec::new(),
        }
    }

    /// 仅由一枚精确 [`WatchSignal`]（以当前代际为基线）构造依赖凭证。
    #[inline]
    pub fn from_signal(signal: WatchSignal) -> Self {
        Self::from_watch(WatchGuard::from_signal(signal))
    }

    /// 仅由一枚精确 [`WatchSignal`] 与显式基线代际构造依赖凭证。
    #[inline]
    pub fn from_signal_at(signal: WatchSignal, base_epoch: u64) -> Self {
        let mut guard = Self::empty();
        guard.extra_signals.push((signal, base_epoch));
        guard
    }

    /// 仅由一枚静态原子代际探针构造依赖凭证。
    #[inline]
    pub fn from_static_epoch(dep: StaticEpochDep) -> Self {
        let mut guard = Self::empty();
        guard.static_epochs.push(dep);
        guard
    }

    /// 追加一枚上游 [`WatchSignal`]（捕获当前代际为基线）。
    #[inline]
    pub fn push_signal(&mut self, signal: WatchSignal) {
        let base = signal.epoch();
        self.extra_signals.push((signal, base));
    }

    /// 追加一枚带显式基线的上游 [`WatchSignal`]。
    #[inline]
    pub fn push_signal_at(&mut self, signal: WatchSignal, base_epoch: u64) {
        self.extra_signals.push((signal, base_epoch));
    }

    /// 追加一枚静态原子代际探针。
    #[inline]
    pub fn push_static_epoch(&mut self, dep: StaticEpochDep) {
        self.static_epochs.push(dep);
    }

    /// 是否未挂载任何依赖项。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.watch.is_none() && self.extra_signals.is_empty() && self.static_epochs.is_empty()
    }

    /// 主线程 99% Green 快路径：纯内联原子比对，零分配、零锁、零引用计数写入；
    /// 同时校验粗域快照是否归属当前线程已安装的 `TaggedHeap`（防跨 World/跨堆串台）。
    #[inline]
    pub fn is_valid(&self) -> bool {
        if let Some(w) = &self.watch
            && !w.is_valid()
        {
            return false;
        }
        for (sig, base) in &self.extra_signals {
            if sig.epoch() != *base {
                return false;
            }
        }
        for dep in &self.static_epochs {
            if !dep.is_valid() {
                return false;
            }
        }
        true
    }

    /// 跨线程无锁、无 TLS 判脏变体（供 Rayon `MvComputePool` worker 与通用 `DepToken` 调用）：
    /// 所属 Lisp 堆销毁后自动 fail-closed 返回 `false`。
    #[inline]
    pub fn is_valid_cross_thread(&self) -> bool {
        if let Some(w) = &self.watch
            && !w.is_valid_cross_thread()
        {
            return false;
        }
        for (sig, base) in &self.extra_signals {
            if sig.epoch() != *base {
                return false;
            }
        }
        for dep in &self.static_epochs {
            if !dep.is_valid() {
                return false;
            }
        }
        true
    }
}

impl DepToken for DepGuard {
    #[inline]
    fn is_valid(&self) -> bool {
        self.is_valid_cross_thread()
    }
}

impl CancelCheck for DepGuard {
    #[inline]
    fn is_cancelled(&self) -> bool {
        !self.is_valid_cross_thread()
    }
}

/// 派生计算事务内的依赖登记器：强制“先登记/挂监视 → 后读输入（R2→R3）”。
pub struct DepRegistrar<'a> {
    scope: &'a WatchScope,
    extra_signals: SmallVec<[(WatchSignal, u64); 2]>,
    static_epochs: SmallVec<[StaticEpochDep; 2]>,
    tainted: bool,
}

impl<'a> DepRegistrar<'a> {
    /// 绑定到当前词法 [`WatchScope`] 构造依赖登记器。
    #[inline]
    pub fn new(scope: &'a WatchScope) -> Self {
        Self {
            scope,
            extra_signals: SmallVec::new(),
            static_epochs: SmallVec::new(),
            tainted: false,
        }
    }

    /// 获取当前事务共享的精确 [`WatchSignal`]，便于直接调用高级监视助手。
    #[inline]
    pub fn signal(&self) -> &WatchSignal {
        self.scope.signal()
    }

    /// 严格模式监听单个堆对象或其槽位。
    #[inline]
    pub fn watch_heap(&self, target: HeapWatchTarget) -> WatchResult {
        self.scope.signal().watch(target)
    }

    /// 保真模式监听单个堆对象或其槽位（被粘性抑制时自动降级整对象监听）。
    #[inline]
    pub fn watch_heap_or_object(&self, target: HeapWatchTarget) -> WatchResult {
        self.scope.signal().watch_or_object(target)
    }

    /// 监听 `LispSymbol` 指定槽位（可变 `&mut Obarray`）。
    #[inline]
    pub fn watch_symbol(&self, obarray: &mut Obarray, id: SymId, slot: SymbolSlot) {
        self.scope.signal().watch_symbol(obarray, id, slot);
    }

    /// 监听已建槽 `LispSymbol` 指定槽位（只读 `&Obarray`）。
    #[inline]
    pub fn watch_existing_symbol(&self, obarray: &Obarray, id: SymId, slot: SymbolSlot) -> bool {
        self.scope.signal().watch_existing_symbol(obarray, id, slot)
    }

    /// 沿 `parent` 链监听 `CharTable` 纯 ASCII 路径。
    #[inline]
    pub fn watch_char_table_ascii(&self, table: TaggedValue, mode: SymbolMode) {
        self.scope.signal().watch_char_table_ascii(table, mode);
    }

    /// 沿 `parent` 链监听 `CharTable` 纯 ASCII 路径及 0..128 槽内 Cons 条目。
    #[inline]
    pub fn watch_char_table_ascii_with_cons(&self, table: TaggedValue, mode: SymbolMode) {
        self.scope
            .signal()
            .watch_char_table_ascii_with_cons(table, mode);
    }

    /// 沿 `parent` 链监听 `CharTable` 整表写入（含深层子表冒泡）。
    #[inline]
    pub fn watch_char_table_whole(&self, table: TaggedValue, mode: SymbolMode) {
        self.scope.signal().watch_char_table_whole(table, mode);
    }

    /// 沿 `parent` 链监听 `CharTable` 单字符路径。
    #[inline]
    pub fn watch_char_table_char(&self, table: TaggedValue, ch: i64, mode: SymbolMode) {
        self.scope.signal().watch_char_table_char(table, ch, mode);
    }

    /// 为单节点点亮 Layer 1 粗域监视位。
    #[inline]
    pub fn watch_domain(&self, value: TaggedValue, domains: DomainMask) {
        watch_domain(value, domains);
    }

    /// 为可达堆对象图点亮 Layer 1 粗域监视位；若触发有界图溢出则自动标脏本事务（fail-closed）。
    #[inline]
    pub fn watch_domain_graph(&mut self, value: TaggedValue, domains: DomainMask) -> bool {
        let ok = watch_domain_graph(value, domains);
        if !ok {
            self.tainted = true;
        }
        ok
    }

    /// 订阅外部或上游 [`DerivedSlot::output_signal`] 的当前代际基线（用于多级增量级联）。
    #[inline]
    pub fn subscribe_signal(&mut self, signal: &WatchSignal) {
        let base = signal.epoch();
        self.extra_signals.push((signal.clone(), base));
    }

    /// 订阅外部 [`WatchSignal`] 的指定基线代际。
    #[inline]
    pub fn subscribe_signal_at(&mut self, signal: WatchSignal, base_epoch: u64) {
        self.extra_signals.push((signal, base_epoch));
    }

    /// 捕获并订阅外部静态原子时钟。
    #[inline]
    pub fn watch_static_epoch(&mut self, ptr: &'static AtomicU64) {
        self.static_epochs.push(StaticEpochDep::capture(ptr));
    }

    /// 显式标记本轮结果不可缓存（fail-closed：计算可返回降级值，但绝不发布进槽位）。
    #[inline]
    pub fn mark_uncacheable(&mut self) {
        self.tainted = true;
    }

    /// 本事务是否已被标为不可缓存。
    #[inline]
    pub const fn is_tainted(&self) -> bool {
        self.tainted
    }

    /// 校验到目前为止登记的全部依赖是否仍然有效且未被标脏。
    #[inline]
    pub fn is_valid(&self) -> bool {
        if self.tainted || !self.scope.is_valid() {
            return false;
        }
        for (sig, base) in &self.extra_signals {
            if sig.epoch() != *base {
                return false;
            }
        }
        for dep in &self.static_epochs {
            if !dep.is_valid() {
                return false;
            }
        }
        true
    }

    #[inline]
    fn into_parts(
        self,
    ) -> (
        SmallVec<[(WatchSignal, u64); 2]>,
        SmallVec<[StaticEpochDep; 2]>,
        bool,
    ) {
        (self.extra_signals, self.static_epochs, self.tainted)
    }
}

/// 面向 [`neomacs_inc::DepScope`] 契约的 [`WatchScope`] 适配器，
/// 支持同时追踪主事务监视与额外 [`DepGuard`] 依赖并在提交前统一防撕裂校验。
#[derive(Debug)]
pub struct WatchDepScope {
    scope: WatchScope,
    extra_deps: SmallVec<[DepGuard; 4]>,
}

impl Default for WatchDepScope {
    fn default() -> Self {
        Self::new()
    }
}

impl WatchDepScope {
    /// 创建纯精确信号依赖作用域（无需已安装堆）。
    #[inline]
    pub fn new() -> Self {
        Self {
            scope: WatchScope::new(),
            extra_deps: SmallVec::new(),
        }
    }

    /// 创建绑定 Layer 1 粗域快照的依赖作用域（未安装堆时返回 `None`）。
    #[inline]
    pub fn with_domains(domains: DomainMask) -> Option<Self> {
        Some(Self {
            scope: WatchScope::with_domains(domains)?,
            extra_deps: SmallVec::new(),
        })
    }

    /// 获取底层 [`WatchScope`]，便于挂载堆/符号/表监视或构造 [`DepRegistrar`]。
    #[inline]
    pub fn watch_scope(&self) -> &WatchScope {
        &self.scope
    }
}

impl DepScope for WatchDepScope {
    type Token = DepGuard;

    #[inline]
    fn record(&mut self, dep: Self::Token) {
        self.extra_deps.push(dep);
    }

    #[inline]
    fn is_valid(&self) -> bool {
        self.scope.is_valid() && self.extra_deps.iter().all(DepGuard::is_valid)
    }

    #[inline]
    fn commit(self) -> Option<SmallVec<[Self::Token; 4]>> {
        if !self.extra_deps.iter().all(DepGuard::is_valid) {
            return None;
        }
        let guard = self.scope.commit()?;
        let mut deps = self.extra_deps;
        deps.insert(0, DepGuard::from_watch(guard));
        Some(deps)
    }

    #[inline]
    fn cancel(&self) {
        self.scope.cancel();
    }
}

/// 跨边界派生查询契约：站在 `!Send` Lisp 堆与纯值派生缓存之间。
pub trait DerivedQuery {
    /// 单次查询输入（允许借用 Lisp 堆值、符号表或上下文）。
    type Input<'a>;
    /// 输出结果：推荐 `Copy`、`u32` ID 或不可变 `Arc<T>`；`PartialEq` 驱动 Salsa Early Cutoff。
    type Output: Clone + PartialEq + 'static;
    /// 独立于 `Output` 的无 GC 根截断凭证（无需 GC 弃根保 Cutoff 时设为 `()`）。
    type CutoffKey: PartialEq + 'static;

    /// 声明关心的 Layer 1 粗域（`DomainMask::NONE` 表示仅需精确信号或静态原子时钟）。
    const DOMAINS: DomainMask = DomainMask::NONE;

    /// 从输出中提取无 GC 根截断凭证；默认 `None` 表示仅使用 `Output: PartialEq`。
    #[inline]
    fn cutoff_key(_output: &Self::Output) -> Option<Self::CutoffKey> {
        None
    }

    /// 在 [`WatchScope`] 事务内执行计算：必须先向 `reg` 挂载依赖，再读取输入计算输出。
    /// 返回 `None` 表示无法产出结果或放弃缓存（fail-closed）。
    fn compute(input: Self::Input<'_>, reg: &mut DepRegistrar<'_>) -> Option<Self::Output>;
}

/// [`DerivedSlot::get_or_compute_owned`] 的结构化返回结果，显式区分是否成功发布进缓存。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivedOutcome<T> {
    /// 本次查询得到的有效值（即使因并发写撕裂未入缓存，仍是本次计算结果）。
    pub value: T,
    /// 当前槽位变更纪元（Early Cutoff 命中或未入缓存时保持不变）。
    pub epoch: u64,
    /// 结果是否已有效驻留于槽位缓存中（`false` 表示撕裂或不可缓存，本次 fail-closed 未入缓存）。
    pub cached: bool,
    /// 本次提交是否绕过 Early Cutoff 发生了实质值变更并推进了 `downstream` 信号。
    pub changed: bool,
}

/// 持久化跨边界派生槽：桥接 `WatchScope` 与 [`neomacs_inc::IncSlot`]。
///
/// 特性保证：
/// 1. 99% Green 命中纯原子比对，严格零堆分配、零闭包调用；
/// 2. 重算全程受 [`WatchScope`] 保护，并发修改或图溢出 fail-closed 绝不发布撕裂态；
/// 3. [`Self::drop_value_keep_cutoff_if_stale`] 可在 GC 根扫描前弃掉过期强根并保留无根 `cutoff_key`，
///    下轮重算产出等价值时依然命中 Early Cutoff，绝不误唤醒下游 [`WatchSignal`]。
#[derive(Debug)]
pub struct DerivedSlot<Q: DerivedQuery> {
    slot: IncSlot<Q::Output, DepGuard, Q::CutoffKey>,
    downstream: WatchSignal,
}

impl<Q: DerivedQuery> Default for DerivedSlot<Q> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Q: DerivedQuery> DerivedSlot<Q> {
    /// 创建空的持久化派生槽。
    #[inline]
    pub fn new() -> Self {
        Self {
            slot: IncSlot::new(),
            downstream: WatchSignal::new(),
        }
    }

    /// 暴露下游通知信号：仅当新结果绕过 Early Cutoff 发生实质变更时才 `bump()`，
    /// 可直接接入二级 `DerivedSlot`（`DepRegistrar::subscribe_signal`）或下游 `MvSlot`。
    #[inline]
    pub fn output_signal(&self) -> &WatchSignal {
        &self.downstream
    }

    /// 当前单调变更纪元（Early Cutoff 命中时不递增）。
    #[inline]
    pub fn changed_epoch(&self) -> u64 {
        self.slot.changed_epoch()
    }

    /// 只读窥视当前缓存值（不做失效检查）。
    #[inline]
    pub fn peek_value(&self) -> Option<&Q::Output> {
        self.slot.peek_value()
    }

    /// 只读窥视保留的无 GC 根截断凭证。
    #[inline]
    pub fn peek_cutoff_key(&self) -> Option<&Q::CutoffKey> {
        self.slot.peek_cutoff_key()
    }

    /// 暴露底层 [`IncSlot`] 只读引用（供诊断或与 `neomacs-inc` 解释器协同使用）。
    #[inline]
    pub fn inc_slot(&self) -> &IncSlot<Q::Output, DepGuard, Q::CutoffKey> {
        &self.slot
    }

    /// 暴露底层 [`IncSlot`] 可变引用。
    #[inline]
    pub fn inc_slot_mut(&mut self) -> &mut IncSlot<Q::Output, DepGuard, Q::CutoffKey> {
        &mut self.slot
    }

    /// 主线程本地 Green 校验（同时检验当前堆身份与全部依赖项，零堆分配、零原子写）。
    #[inline]
    pub fn is_green(&self) -> bool {
        self.slot.peek_value().is_some()
            && self
                .slot
                .peek_deps()
                .is_some_and(|deps| deps.iter().all(DepGuard::is_valid))
    }

    /// 当前槽位是否已过期或尚未填充。
    #[inline]
    pub fn is_stale(&self) -> bool {
        !self.is_green()
    }

    /// 失效即弃根（专供 GC 根扫描前解除过期强引用）：
    /// 若当前缓存值已过期，清空 `value` 与过期依赖，但完整保留无 GC 根 `cutoff_key` 与 `changed_epoch`。
    #[inline]
    pub fn drop_value_keep_cutoff_if_stale(&mut self) -> bool {
        if self.slot.peek_value().is_some() && self.is_stale() {
            return self.slot.drop_value_keep_cutoff();
        }
        false
    }

    /// 无条件丢弃当前缓存值与依赖，但保留无根 `cutoff_key` 与 `changed_epoch`。
    #[inline]
    pub fn drop_value_keep_cutoff(&mut self) -> bool {
        self.slot.drop_value_keep_cutoff()
    }

    /// 彻底清空槽位缓存值、依赖与截断凭证（保留既有 `downstream` 信号对象）。
    #[inline]
    pub fn clear(&mut self) {
        self.slot = IncSlot::new();
    }

    /// 借用版严格缓存入口：
    /// - Green 命中：零堆分配、零 `Clone` 直返 `Some((&value, changed_epoch))`；
    /// - 脏/冷路径：在 [`WatchScope`] 事务内重算并提交；若计算返回 `None`、事务被标脏或期间发生
    ///   并发修改（`scope.commit() == None`），清理旧脏值（保留 `cutoff_key`）并 fail-closed 返回 `None`。
    pub fn get_or_compute(&mut self, input: Q::Input<'_>) -> Option<(&Q::Output, u64)> {
        if self.is_green() {
            return Some((self.slot.peek_value().unwrap(), self.slot.changed_epoch()));
        }

        let scope = if Q::DOMAINS.is_empty() {
            WatchScope::new()
        } else {
            WatchScope::with_domains(Q::DOMAINS)?
        };
        let mut reg = DepRegistrar::new(&scope);
        let computed = Q::compute(input, &mut reg)?;
        let (extra_signals, static_epochs, tainted) = reg.into_parts();
        if tainted {
            self.slot.drop_value_keep_cutoff();
            return None;
        }

        let Some(watch_guard) = scope.commit() else {
            self.slot.drop_value_keep_cutoff();
            return None;
        };
        let new_dep = DepGuard {
            watch: Some(watch_guard),
            extra_signals,
            static_epochs,
        };
        if !new_dep.is_valid() {
            self.slot.drop_value_keep_cutoff();
            return None;
        }

        let new_key = Q::cutoff_key(&computed);
        let Ok((changed, epoch)) =
            self.slot
                .commit_verified(smallvec![new_dep], computed, new_key)
        else {
            self.slot.drop_value_keep_cutoff();
            return None;
        };
        if changed {
            self.downstream.bump();
        }
        Some((self.slot.peek_value().unwrap(), epoch))
    }

    /// 所有权降级安全入口（适合撕裂时仍需向调用方返回本次算得结果的生产查询）：
    /// - Green 命中：零堆分配克隆输出返回 `cached: true, changed: false`；
    /// - 脏/冷路径提交成功：返回 `cached: true` 与 Early Cutoff 后的 `changed`；
    /// - 脏/冷路径发生并发写撕裂或被标不可缓存：绝不发布进槽位并清理过期旧值（保留 `cutoff_key`），
    ///   同时将本次算得的 `value` 以 `cached: false` 返回给调用方，避免误中断上层流程。
    pub fn get_or_compute_owned(
        &mut self,
        input: Q::Input<'_>,
    ) -> Option<DerivedOutcome<Q::Output>> {
        if self.is_green() {
            return Some(DerivedOutcome {
                value: self.slot.peek_value().unwrap().clone(),
                epoch: self.slot.changed_epoch(),
                cached: true,
                changed: false,
            });
        }

        let scope = if Q::DOMAINS.is_empty() {
            WatchScope::new()
        } else {
            WatchScope::with_domains(Q::DOMAINS)?
        };
        let mut reg = DepRegistrar::new(&scope);
        let computed = Q::compute(input, &mut reg)?;
        let (extra_signals, static_epochs, tainted) = reg.into_parts();
        if tainted {
            self.slot.drop_value_keep_cutoff();
            return Some(DerivedOutcome {
                value: computed,
                epoch: self.slot.changed_epoch(),
                cached: false,
                changed: false,
            });
        }

        let Some(watch_guard) = scope.commit() else {
            self.slot.drop_value_keep_cutoff();
            return Some(DerivedOutcome {
                value: computed,
                epoch: self.slot.changed_epoch(),
                cached: false,
                changed: false,
            });
        };
        let new_dep = DepGuard {
            watch: Some(watch_guard),
            extra_signals,
            static_epochs,
        };
        if !new_dep.is_valid() {
            self.slot.drop_value_keep_cutoff();
            return Some(DerivedOutcome {
                value: computed,
                epoch: self.slot.changed_epoch(),
                cached: false,
                changed: false,
            });
        }

        let new_key = Q::cutoff_key(&computed);
        let (changed, epoch) = match self
            .slot
            .commit_verified(smallvec![new_dep], computed, new_key)
        {
            Ok(ok) => ok,
            Err(value) => {
                self.slot.drop_value_keep_cutoff();
                return Some(DerivedOutcome {
                    value,
                    epoch: self.slot.changed_epoch(),
                    cached: false,
                    changed: false,
                });
            }
        };
        if changed {
            self.downstream.bump();
        }
        Some(DerivedOutcome {
            value: self.slot.peek_value().unwrap().clone(),
            epoch,
            cached: true,
            changed,
        })
    }

    /// 通过 `neomacs-inc` 的 [`PullDemandInterp`] Tagless Final `Inc::memo` 代数求值：
    /// - Green 命中走 `PullRepr::Immediate` 栈上直返，严格零堆分配、零闭包执行；
    /// - 脏重算复用 `WatchScope` + `DepRegistrar` + `Inc::depend` 事务防撕裂与 Early Cutoff，
    ///   并在 `changed == true` 时自动推进 `downstream` 信号。
    pub fn eval_pull<'a>(
        &'a mut self,
        interp: &mut PullDemandInterp<DepGuard, (), IncError<()>>,
        input: Q::Input<'a>,
    ) -> IncSignal<MemoVal<Q::Output>, (), IncError<()>> {
        // 先校验主线程本地堆身份（防同线程换堆后跨线程弱引用仍存活导致串台）。
        if self.slot.peek_value().is_some() && !self.is_green() {
            self.slot.drop_value_keep_cutoff();
        }

        let dsl = Inc::<PullDemandInterp<DepGuard, (), IncError<()>>>::NEW;
        let expr = dsl.memo(
            &mut self.slot,
            Q::cutoff_key,
            move || {
                let scope = if Q::DOMAINS.is_empty() {
                    WatchScope::new()
                } else {
                    let Some(s) = WatchScope::with_domains(Q::DOMAINS) else {
                        return dsl.effect(());
                    };
                    s
                };
                let mut reg = DepRegistrar::new(&scope);
                let Some(computed) = Q::compute(input, &mut reg) else {
                    return dsl.effect(());
                };
                let (extra_signals, static_epochs, tainted) = reg.into_parts();
                if tainted {
                    return dsl.effect(());
                }
                let Some(watch_guard) = scope.commit() else {
                    // 并发写撕裂：返回明确被取消的中止信号，绝不提交。
                    let mut cancelled_dep = DepGuard::empty();
                    let sig = WatchSignal::new();
                    let base = sig.epoch();
                    sig.bump();
                    cancelled_dep.push_signal_at(sig, base);
                    return dsl.depend(cancelled_dep).map(|()| computed);
                };
                let new_dep = DepGuard {
                    watch: Some(watch_guard),
                    extra_signals,
                    static_epochs,
                };
                dsl.depend(new_dep).map(|()| computed)
            },
        );

        let signal = interp.eval(expr);
        match &signal {
            IncSignal::Ready(mv) => {
                if mv.changed {
                    self.downstream.bump();
                }
            }
            IncSignal::Abort(IncAbort::Preempted(NackReason::Cancelled))
            | IncSignal::Abort(IncAbort::Effect(())) => {
                self.slot.drop_value_keep_cutoff();
            }
            _ => {}
        }
        signal
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tagged::gc::{TestHeap, set_tagged_heap, tagged_heap_is_installed};
    use crate::tagged::mutate::set_cons_car;
    use crate::tagged::value::TaggedValue;
    use std::cell::Cell;

    fn with_fresh_heap<R>(f: impl FnOnce() -> R) -> R {
        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);
        f()
    }

    struct ConsCarParityQuery;

    struct ConsInput<'a> {
        cell: TaggedValue,
        calls: &'a Cell<usize>,
        tear_during_compute: bool,
    }

    impl DerivedQuery for ConsCarParityQuery {
        type Input<'a> = ConsInput<'a>;
        /// 模拟带强引用语义的产出（实际以 `(Value, parity)` 模拟带根载荷 + 语义摘要）。
        type Output = (TaggedValue, i64);
        /// 无 GC 根截断凭证：只存奇偶语义结果，不持有任何 `TaggedValue`。
        type CutoffKey = i64;

        fn cutoff_key(output: &Self::Output) -> Option<Self::CutoffKey> {
            Some(output.1)
        }

        fn compute(input: Self::Input<'_>, reg: &mut DepRegistrar<'_>) -> Option<Self::Output> {
            input.calls.set(input.calls.get() + 1);
            // R2 -> R3：先挂载堆对象监视再读取。
            let _ = reg.watch_heap_or_object(HeapWatchTarget::Object(input.cell));
            let car = input.cell.cons_car().as_fixnum()?;
            if input.tear_during_compute {
                // 模拟计算期间发生并发写撕裂。
                assert!(set_cons_car(input.cell, TaggedValue::fixnum(car + 100)));
            }
            Some((input.cell, car & 1))
        }
    }

    struct DownstreamDoubleQuery;

    struct DownstreamInput<'a> {
        upstream_signal: &'a WatchSignal,
        upstream_parity: i64,
        calls: &'a Cell<usize>,
    }

    impl DerivedQuery for DownstreamDoubleQuery {
        type Input<'a> = DownstreamInput<'a>;
        type Output = i64;
        type CutoffKey = ();

        fn compute(input: Self::Input<'_>, reg: &mut DepRegistrar<'_>) -> Option<Self::Output> {
            input.calls.set(input.calls.get() + 1);
            reg.subscribe_signal(input.upstream_signal);
            Some(input.upstream_parity * 10 + 1)
        }
    }

    #[test]
    fn derived_slot_green_hit_and_invalidation_on_heap_write() {
        with_fresh_heap(|| {
            assert!(tagged_heap_is_installed());
            let cell = TaggedValue::cons(TaggedValue::fixnum(2), TaggedValue::NIL);
            let calls = Cell::new(0);
            let mut slot = DerivedSlot::<ConsCarParityQuery>::new();

            let (v1, e1) = slot
                .get_or_compute(ConsInput {
                    cell,
                    calls: &calls,
                    tear_during_compute: false,
                })
                .expect("first compute");
            assert_eq!(v1.1, 0);
            assert_eq!(e1, 1);
            assert_eq!(calls.get(), 1);

            // Green 命中：零重算。
            let (v2, e2) = slot
                .get_or_compute(ConsInput {
                    cell,
                    calls: &calls,
                    tear_during_compute: false,
                })
                .expect("green hit");
            assert_eq!(v2.1, 0);
            assert_eq!(e2, 1);
            assert_eq!(calls.get(), 1);

            // 修改 car 为奇数：立刻失效并推进 epoch。
            assert!(set_cons_car(cell, TaggedValue::fixnum(3)));
            assert!(slot.is_stale());
            let (v3, e3) = slot
                .get_or_compute(ConsInput {
                    cell,
                    calls: &calls,
                    tear_during_compute: false,
                })
                .expect("recompute after mutation");
            assert_eq!(v3.1, 1);
            assert_eq!(e3, 2);
            assert_eq!(calls.get(), 2);
        });
    }

    #[test]
    fn derived_slot_fail_closed_on_concurrent_write_tear() {
        with_fresh_heap(|| {
            let cell = TaggedValue::cons(TaggedValue::fixnum(2), TaggedValue::NIL);
            let calls = Cell::new(0);
            let mut slot = DerivedSlot::<ConsCarParityQuery>::new();

            // 1. 严格版：计算期间发生并发写撕裂，必须 fail-closed 返回 None 且不入缓存。
            let torn = slot.get_or_compute(ConsInput {
                cell,
                calls: &calls,
                tear_during_compute: true,
            });
            assert!(torn.is_none(), "并发写撕裂时 get_or_compute 必须返回 None");
            assert!(slot.peek_value().is_none(), "撕裂态绝不能发布进缓存");

            // 2. 降级安全版：同样绝不入缓存，但允许把本次算得结果以 cached=false 返回。
            let outcome = slot
                .get_or_compute_owned(ConsInput {
                    cell,
                    calls: &calls,
                    tear_during_compute: true,
                })
                .expect("owned fallback returns computed value");
            assert!(!outcome.cached, "撕裂态 cached 必须为 false");
            assert!(slot.peek_value().is_none(), "撕裂态仍不得驻留缓存");

            // 3. 稳定后再算一次即可正常入缓存并命中 Green。
            let (ok, epoch) = slot
                .get_or_compute(ConsInput {
                    cell,
                    calls: &calls,
                    tear_during_compute: false,
                })
                .expect("stable compute succeeds");
            assert_eq!(ok.1, 0);
            assert_eq!(epoch, 1);
            assert!(slot.is_green());
        });
    }

    #[test]
    fn derived_slot_gc_root_drop_preserves_cutoff_key_and_upstream_downstream_cascade() {
        with_fresh_heap(|| {
            let cell = TaggedValue::cons(TaggedValue::fixnum(2), TaggedValue::NIL);
            let up_calls = Cell::new(0);
            let down_calls = Cell::new(0);
            let mut upstream = DerivedSlot::<ConsCarParityQuery>::new();
            let mut downstream = DerivedSlot::<DownstreamDoubleQuery>::new();

            // 初次计算上游（2 -> parity 0）与下游（0 -> 1）。
            let (u1, ue1) = upstream
                .get_or_compute(ConsInput {
                    cell,
                    calls: &up_calls,
                    tear_during_compute: false,
                })
                .unwrap();
            let u1_parity = u1.1;
            let up_sig_epoch_1 = upstream.output_signal().epoch();
            let (d1, de1) = downstream
                .get_or_compute(DownstreamInput {
                    upstream_signal: upstream.output_signal(),
                    upstream_parity: u1_parity,
                    calls: &down_calls,
                })
                .unwrap();
            assert_eq!(*d1, 1);
            assert_eq!(ue1, 1);
            assert_eq!(de1, 1);
            assert_eq!(up_calls.get(), 1);
            assert_eq!(down_calls.get(), 1);

            // 修改 car 为另一个偶数（4 -> parity 仍为 0）。
            assert!(set_cons_car(cell, TaggedValue::fixnum(4)));
            assert!(upstream.is_stale());

            // 模拟 GC 根扫描前弃掉上游过期强根，但保留无根 cutoff_key！
            assert!(upstream.drop_value_keep_cutoff_if_stale());
            assert!(upstream.peek_value().is_none(), "GC 过期强根已释放");
            assert_eq!(
                upstream.peek_cutoff_key(),
                Some(&0),
                "无 GC 根 cutoff_key 必须保留"
            );

            // 上游重算：虽已弃根，仍命中 cutoff_key == 0 触发 Early Cutoff！
            let (u2, ue2) = upstream
                .get_or_compute(ConsInput {
                    cell,
                    calls: &up_calls,
                    tear_during_compute: false,
                })
                .unwrap();
            let u2_parity = u2.1;
            assert_eq!(u2_parity, 0);
            assert_eq!(ue2, 1, "命中 cutoff_key Early Cutoff 时 epoch 不得递增");
            assert_eq!(
                upstream.output_signal().epoch(),
                up_sig_epoch_1,
                "Early Cutoff 命中时绝不得 bump 下游 WatchSignal"
            );
            assert_eq!(up_calls.get(), 2);

            // 下游直接命中 Green：0 次重算！
            assert!(downstream.is_green());
            let (d2, de2) = downstream
                .get_or_compute(DownstreamInput {
                    upstream_signal: upstream.output_signal(),
                    upstream_parity: u2_parity,
                    calls: &down_calls,
                })
                .unwrap();
            assert_eq!(*d2, 1);
            assert_eq!(de2, 1);
            assert_eq!(down_calls.get(), 1, "下游必须被 Early Cutoff 截断保护，0 次重算");

            // 再改为奇数（5 -> parity 1）：绕过 Early Cutoff，推进下游 WatchSignal 并触发下游重算。
            assert!(set_cons_car(cell, TaggedValue::fixnum(5)));
            let (u3, ue3) = upstream
                .get_or_compute(ConsInput {
                    cell,
                    calls: &up_calls,
                    tear_during_compute: false,
                })
                .unwrap();
            let u3_parity = u3.1;
            assert_eq!(u3_parity, 1);
            assert_eq!(ue3, 2);
            assert_ne!(upstream.output_signal().epoch(), up_sig_epoch_1);
            assert!(downstream.is_stale());

            let (d3, de3) = downstream
                .get_or_compute(DownstreamInput {
                    upstream_signal: upstream.output_signal(),
                    upstream_parity: u3_parity,
                    calls: &down_calls,
                })
                .unwrap();
            assert_eq!(*d3, 11);
            assert_eq!(de3, 2);
            assert_eq!(down_calls.get(), 2);
        });
    }

    #[test]
    fn derived_slot_eval_pull_and_static_epoch_cross_thread() {
        static TEST_EPOCH: AtomicU64 = AtomicU64::new(7);

        struct StaticQuery;
        impl DerivedQuery for StaticQuery {
            type Input<'a> = &'a Cell<usize>;
            type Output = u64;
            type CutoffKey = ();

            fn compute(calls: Self::Input<'_>, reg: &mut DepRegistrar<'_>) -> Option<Self::Output> {
                calls.set(calls.get() + 1);
                reg.watch_static_epoch(&TEST_EPOCH);
                Some(TEST_EPOCH.load(Ordering::Acquire))
            }
        }

        let calls = Cell::new(0);
        let mut slot = DerivedSlot::<StaticQuery>::new();
        let mut rev_clock = neomacs_inc::RevClock::new();
        let mut interp = PullDemandInterp::<DepGuard, (), IncError<()>>::new(rev_clock.advance());

        let sig1 = slot.eval_pull(&mut interp, &calls);
        assert_eq!(
            sig1,
            IncSignal::Ready(MemoVal {
                value: 7,
                changed: true,
                epoch: 1,
            })
        );
        assert_eq!(calls.get(), 1);

        // Green 命中（跨 `PullDemandInterp`）：不调用 compute。
        let sig2 = slot.eval_pull(&mut interp, &calls);
        assert_eq!(
            sig2,
            IncSignal::Ready(MemoVal {
                value: 7,
                changed: false,
                epoch: 1,
            })
        );
        assert_eq!(calls.get(), 1);

        // 外部跨线程检查 DepGuard 有效性与失效响应。
        let dep = slot.inc_slot().peek_deps().unwrap()[0].clone();
        let still_valid = std::thread::spawn(move || {
            let before = dep.is_valid_cross_thread() && !dep.is_cancelled();
            TEST_EPOCH.fetch_add(1, Ordering::Release);
            let after = dep.is_valid_cross_thread() || !dep.is_cancelled();
            (before, after)
        })
        .join()
        .unwrap();
        assert_eq!(still_valid, (true, false));

        // 回到主线程，推进 rev 后重算。
        interp.set_rev_lease(rev_clock.advance());
        let sig3 = slot.eval_pull(&mut interp, &calls);
        assert_eq!(
            sig3,
            IncSignal::Ready(MemoVal {
                value: 8,
                changed: true,
                epoch: 2,
            })
        );
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn watch_dep_scope_commits_and_rejects_torn_writes() {
        with_fresh_heap(|| {
            let cell = TaggedValue::cons(TaggedValue::fixnum(10), TaggedValue::NIL);
            let scope = WatchDepScope::with_domains(DomainMask::FACE).expect("heap installed");
            let _ = scope
                .watch_scope()
                .signal()
                .watch_or_object(HeapWatchTarget::Object(cell));
            let deps = scope.commit().expect("clean scope commits");
            assert_eq!(deps.len(), 1);
            assert!(deps[0].is_valid());
            assert!(deps[0].is_valid_cross_thread());

            // 修改 cell 后提交的 DepGuard 立即在主线程与后台线程均判脏。
            assert!(set_cons_car(cell, TaggedValue::fixnum(20)));
            assert!(!deps[0].is_valid());
            assert!(!deps[0].is_valid_cross_thread());

            // 事务期间发生修改时 commit() 必须返回 None。
            let torn_scope = WatchDepScope::new();
            let _ = torn_scope
                .watch_scope()
                .signal()
                .watch_or_object(HeapWatchTarget::Object(cell));
            assert!(set_cons_car(cell, TaggedValue::fixnum(30)));
            assert!(torn_scope.commit().is_none());
        });
    }
}
