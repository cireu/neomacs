//! 持久化记忆槽（`IncSlot`）：解耦 GC 强根释放与 Early Cutoff 截断凭证，内置运行期环检测。

use crate::contracts::{DepToken, StabilizeRev};
use smallvec::SmallVec;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// 槽位运行期重入循环错误标记。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CycleDetected;

/// 槽位运行态哨兵（捕捉 Rust 借用检查器不可见的跨槽间接环）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlotRunState {
    #[default]
    Idle,
    /// 当前正在指定稳定化轮次中求值。
    InProgress(StabilizeRev),
}

/// `memo` 节点输出的带变更语义值。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoVal<T> {
    /// 收敛后的缓存值。
    pub value: T,
    /// 本次求值相对上次提交是否绕过 Early Cutoff 发生了实质变更。
    pub changed: bool,
    /// 单调递增变更纪元（Early Cutoff 命中时保持不变）。
    pub epoch: u64,
}

/// 持久化增量记忆槽：将“依赖有效性”、“缓存值本体（可能含 GC 强根）”与
/// “无 GC 根截断凭证 `cutoff_key`”拆分为三个正交维度。
#[derive(Debug)]
pub struct IncSlot<T, D: DepToken, K = ()> {
    value: Option<T>,
    /// 独立于 `value` 的无 GC 根截断凭证：`drop_value_keep_cutoff_if_stale` 清掉 `value` 时仍保留。
    cutoff_key: Option<K>,
    deps: Option<SmallVec<[D; 4]>>,
    verified_rev: StabilizeRev,
    run_state: SlotRunState,
    /// Salsa 风格 `changed_at`：仅当新结果绕过 Early Cutoff 时单调递增。
    changed_epoch: u64,
    downstream_epoch: Arc<AtomicU64>,
}

impl<T, D: DepToken, K> Default for IncSlot<T, D, K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, D: DepToken, K> IncSlot<T, D, K> {
    /// 创建空的持久化记忆槽。
    pub fn new() -> Self {
        Self {
            value: None,
            cutoff_key: None,
            deps: None,
            verified_rev: StabilizeRev(0),
            run_state: SlotRunState::Idle,
            changed_epoch: 0,
            downstream_epoch: Arc::new(AtomicU64::new(0)),
        }
    }

    /// 99% Green 快路径（纯原子读、零分配、零闭包）。
    ///
    /// 注意：即使 `self.verified_rev == rev`，仍必须验证全部 `deps` 依然有效——
    /// 同一 `StabilizeRev` 内上游依赖若已被 `bump`（如单帧内两窗先后拍到同一缓冲的新旧 LSN），
    /// 绝不可跳过 `DepToken::is_valid()` 返回携带已失效依赖的旧缓存，否则会污染上层并触发误 `Cancelled`。
    #[inline]
    pub fn try_green(&self, _rev: StabilizeRev) -> Option<(&T, u64, &[D])> {
        let val = self.value.as_ref()?;
        let deps = self.deps.as_ref()?;
        if deps.iter().all(DepToken::is_valid) {
            return Some((val, self.changed_epoch, deps.as_slice()));
        }
        None
    }

    /// 无需 `rev` 的 Green 快路径（供构造阶段零堆分配直返使用）。
    #[inline]
    pub fn try_green_by_dep(&self) -> Option<(&T, u64, &[D])> {
        let val = self.value.as_ref()?;
        let deps = self.deps.as_ref()?;
        if deps.iter().all(DepToken::is_valid) {
            return Some((val, self.changed_epoch, deps.as_slice()));
        }
        None
    }

    /// 最近一次已验证或提交的稳定化轮次。
    #[inline]
    pub fn verified_rev(&self) -> StabilizeRev {
        self.verified_rev
    }

    /// 只读查看当前缓存值（含已过期旧视图基准，供 `try_wal`、`Degraded` 降级帧或 `CachedExplain` 使用）。
    #[inline]
    pub fn peek_value(&self) -> Option<&T> {
        self.value.as_ref()
    }

    /// 只读查看保留的无 GC 根截断凭证。
    #[inline]
    pub fn peek_cutoff_key(&self) -> Option<&K> {
        self.cutoff_key.as_ref()
    }

    /// 只读查看上次提交时记录的依赖集合。
    #[inline]
    pub fn peek_deps(&self) -> Option<&[D]> {
        self.deps.as_deref()
    }

    /// 当前变更纪元。
    #[inline]
    pub fn changed_epoch(&self) -> u64 {
        self.changed_epoch
    }

    /// 暴露下游通知原子纪元，供外部监听。
    #[inline]
    pub fn downstream_epoch(&self) -> &Arc<AtomicU64> {
        &self.downstream_epoch
    }

    /// 检查当前槽位是否已过期（无值、无依赖或任一依赖失效）。
    #[inline]
    pub fn is_stale(&self) -> bool {
        match (&self.value, &self.deps) {
            (Some(_), Some(deps)) => !deps.iter().all(DepToken::is_valid),
            _ => true,
        }
    }

    /// 失效即弃根（供 GC 根扫描前解除强引用 / 释放大内存）：
    /// 仅清空 `value` 与过期 `deps`，**完整保留 `cutoff_key` 与 `changed_epoch`**，
    /// 确保下次重算若产出等价值仍可命中 Early Cutoff。
    #[inline]
    pub fn drop_value_keep_cutoff_if_stale(&mut self) -> bool {
        if self.value.is_some()
            && self
                .deps
                .as_ref()
                .is_none_or(|deps| !deps.iter().all(DepToken::is_valid))
        {
            return self.drop_value_keep_cutoff();
        }
        false
    }

    /// 无条件丢弃当前缓存值与依赖，同时完整保留无 GC 根截断凭证 `cutoff_key` 与 `changed_epoch`。
    /// 供内存泄压、并发写撕裂清理或跨堆切换时安全释放强根。
    #[inline]
    pub fn drop_value_keep_cutoff(&mut self) -> bool {
        let had = self.value.is_some();
        self.value = None;
        self.deps = None;
        self.verified_rev = StabilizeRev(0);
        had
    }

    /// 进入重算保护区：若同 `rev` 已处于 `InProgress` 则判定循环依赖返回 `Err(CycleDetected)`。
    #[inline]
    pub fn enter_compute(&mut self, rev: StabilizeRev) -> Result<(), CycleDetected> {
        if rev.0 != 0 && self.run_state == SlotRunState::InProgress(rev) {
            return Err(CycleDetected);
        }
        self.run_state = SlotRunState::InProgress(rev);
        Ok(())
    }

    /// 退出重算保护区（正常返回、降级或中止路径均须调用，避免残留哨兵）。
    #[inline]
    pub fn leave_compute(&mut self) {
        self.run_state = SlotRunState::Idle;
    }

    /// 仅更新已验证轮次（不修改值、不推进纪元）。
    #[inline]
    pub fn mark_verified(&mut self, rev: StabilizeRev) {
        if rev.0 != 0 {
            self.verified_rev = rev;
        }
    }

    /// 提交新计算结果并执行 Salsa Early Cutoff：
    /// 1. 若旧 `value` 仍在，优先直接 `PartialEq` 比对；
    /// 2. 若旧 `value` 已被 GC 弃根，则用保留的无根 `cutoff_key` 判定是否等价。
    pub fn commit_with_cutoff(
        &mut self,
        rev: StabilizeRev,
        deps: SmallVec<[D; 4]>,
        new_val: T,
        new_key: Option<K>,
    ) -> (&T, bool, u64)
    where
        T: PartialEq,
        K: PartialEq,
    {
        self.deps = Some(deps);
        self.verified_rev = rev;
        self.run_state = SlotRunState::Idle;

        let unchanged = match (&self.value, &self.cutoff_key, &new_key) {
            (Some(old), _, _) => *old == new_val,
            (None, Some(old_k), Some(new_k)) => old_k == new_k,
            (None, _, _) => false,
        };

        self.value = Some(new_val);
        if new_key.is_some() {
            self.cutoff_key = new_key;
        }
        if !unchanged {
            self.changed_epoch = self.changed_epoch.wrapping_add(1);
            self.downstream_epoch.fetch_add(1, Ordering::Release);
        }
        (self.value.as_ref().unwrap(), !unchanged, self.changed_epoch)
    }
}
