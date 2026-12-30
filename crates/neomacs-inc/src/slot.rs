//! 持久化增量 Promise 记忆槽（`IncSlot`）：
//!
//! 本质上是带依赖失效、Early Cutoff 与弱化弃根的 **Scheme Promise / GHC Blackholing Thunk**：
//! - 单一互斥 3 态状态机（`Pending` ↔ `Forcing` ↔ `Forced`），彻底消除松散字段非法组合；
//! - 通过借用期线性 Typestate 守卫 [`ForceGuard`] 驱动所有合法状态迁移，`Drop` 自动零拷贝还原
//!   `previous`，永久消灭忘记退出 Blackhole 导致的死锁与 SWR 旧值丢失；
//! - 不再存储手工比对的 `verified_rev`：Green 判活仅由 O(1) 原子 `deps` 决定，`Forcing` 持有
//!   自失效 [`RevLease`]，轮次推进后自动失效。

use crate::contracts::{Cancelled, DepToken, RevLease};
use smallvec::SmallVec;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// 槽位运行期重入循环错误标记（对应 GHC Blackhole `<<loop>>`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CycleDetected;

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

/// 进入 `Forcing`（Blackhole）前被零拷贝暂存的旧态：
/// 用于提交时 Early Cutoff 比对、降级时 SWR 读旧值与中止/Drop 时无损复原。
#[derive(Debug)]
enum PreviousState<T, D: DepToken, K> {
    Pending {
        cutoff_key: Option<K>,
    },
    Forced {
        value: T,
        cutoff_key: Option<K>,
        deps: SmallVec<[D; 4]>,
    },
}

impl<T, D: DepToken, K> PreviousState<T, D, K> {
    #[inline]
    fn into_promise_state(self) -> PromiseState<T, D, K> {
        match self {
            Self::Pending { cutoff_key } => PromiseState::Pending { cutoff_key },
            Self::Forced {
                value,
                cutoff_key,
                deps,
            } => PromiseState::Forced {
                value,
                cutoff_key,
                deps,
            },
        }
    }
}

/// 增量 Promise 的单一互斥 3 态状态机。
#[derive(Debug)]
enum PromiseState<T, D: DepToken, K> {
    /// 未求值（`cutoff_key: None`）或已 GC 弃根（`cutoff_key: Some(k)`）。
    Pending { cutoff_key: Option<K> },
    /// Blackhole：正在 `rev_lease` 所属轮次内 force 中。
    /// 同活体轮次重入直接判 `Cycle`；推进到新轮次后旧 `rev_lease` 自动 `!is_live()` 失效。
    Forcing {
        rev_lease: RevLease,
        previous: PreviousState<T, D, K>,
    },
    /// 已记忆化：`value` 与 `deps` 强制同生共死；全部 `deps` 有效时 O(1) 直返 Green。
    Forced {
        value: T,
        cutoff_key: Option<K>,
        deps: SmallVec<[D; 4]>,
    },
}

/// 持久化增量记忆槽（单一 3 态增量 Promise）：
/// 将“依赖有效性”、“缓存值本体（可能含 GC 强根）”与“无 GC 根截断凭证 `cutoff_key`”收口为
/// 严格互斥的 3 态状态机。
#[derive(Debug)]
pub struct IncSlot<T, D: DepToken, K = ()> {
    state: PromiseState<T, D, K>,
    /// Salsa 风格 `changed_at`：仅当新结果绕过 Early Cutoff 时单调递增。
    changed_epoch: u64,
    downstream_epoch: Arc<AtomicU64>,
}

impl<T, D: DepToken, K> Default for IncSlot<T, D, K> {
    fn default() -> Self {
        Self::new()
    }
}

/// 进入 [`IncSlot::begin_force`] 后的穷尽三态迁移结果。
pub enum ForceEntry<'a, T, D: DepToken, K> {
    /// 命中 Green：当前处于 `Forced` 且全部 `deps` 有效，直接借出不可变值与依赖切片。
    Green {
        value: &'a T,
        epoch: u64,
        deps: &'a [D],
    },
    /// 未命中且已切入 `Forcing`（Blackhole）：持有线性守卫，必须通过守卫完成终态迁移。
    Force(ForceGuard<'a, T, D, K>),
    /// 当前活体轮次内重入处于 `Forcing` 态的槽位（Blackhole 环检测）。
    Cycle,
}

/// 增量 Promise 求值权线性 Typestate 守卫。
///
/// 不变量：
/// 1. 存活期间 `self.slot.state` 必为 `PromiseState::Forcing { rev_lease, previous }`；
/// 2. 只有消费 `self` 的 [`Self::try_commit`] 可提交为新 `Forced`，且强制同时校验 `rev_lease.is_live()`
///    与 `deps.all(is_valid)`；
/// 3. [`Self::degrade`] / [`Self::abort`] 或任意早退 / `Drop` / panic 路径均由 `Drop` 自动零拷贝还原
///    `previous`，永久消灭 Blackhole 泄漏与 SWR 旧值丢失。
pub struct ForceGuard<'a, T, D: DepToken, K> {
    slot: &'a mut IncSlot<T, D, K>,
}

impl<'a, T, D: DepToken, K> ForceGuard<'a, T, D, K> {
    /// 当前单调变更纪元。
    #[inline]
    pub fn changed_epoch(&self) -> u64 {
        self.slot.changed_epoch
    }

    /// 穿透 `Forcing { previous }` 读取上一版本旧值（供 SWR 降级与诊断使用）。
    #[inline]
    pub fn peek_previous_value(&self) -> Option<&T> {
        self.slot.peek_value()
    }

    /// 唯一合法的精确提交出口：
    /// 同时检查 `rev_lease.is_live()`（当前轮次未被推进失效）与 `deps.all(is_valid)`（细粒度依赖未脏）；
    /// 通过则与 `previous` 比对执行 Early Cutoff 并切为新 `Forced`，否则由 `Drop` 零拷贝还原 `previous`。
    pub fn try_commit(
        self,
        deps: SmallVec<[D; 4]>,
        new_val: T,
        new_key: Option<K>,
    ) -> Result<(MemoVal<T>, SmallVec<[D; 4]>), Cancelled>
    where
        T: Clone + PartialEq,
        K: PartialEq,
    {
        let lease_live = match &self.slot.state {
            PromiseState::Forcing { rev_lease, .. } => rev_lease.is_live(),
            _ => false,
        };
        if !lease_live || !deps.iter().all(DepToken::is_valid) {
            return Err(Cancelled);
        }
        let prev = match core::mem::replace(
            &mut self.slot.state,
            PromiseState::Pending { cutoff_key: None },
        ) {
            PromiseState::Forcing { previous, .. } => previous,
            other => {
                self.slot.state = other;
                unreachable!("ForceGuard invariant violated: slot must be in Forcing state")
            }
        };
        let (stored, changed, epoch) =
            self.slot
                .commit_against_previous(prev, deps.clone(), new_val, new_key);
        let memo = MemoVal {
            value: stored.clone(),
            changed,
            epoch,
        };
        core::mem::forget(self);
        Ok((memo, deps))
    }

    /// 降级终态出口：类型上禁止提交为 `Forced`，读取 `previous` 的 SWR 旧值与当前纪元，
    /// 随后由 `Drop` 自动零拷贝还原 `previous`。
    #[inline]
    pub fn degrade(self) -> (Option<T>, u64)
    where
        T: Clone,
    {
        let fallback = self.slot.peek_value().cloned();
        let epoch = self.slot.changed_epoch;
        (fallback, epoch)
    }

    /// 显式中止出口（等价于 `drop(self)`，自动零拷贝还原 `previous`）。
    #[inline]
    pub fn abort(self) {}
}

impl<T, D: DepToken, K> Drop for ForceGuard<'_, T, D, K> {
    #[inline]
    fn drop(&mut self) {
        let cur = core::mem::replace(
            &mut self.slot.state,
            PromiseState::Pending { cutoff_key: None },
        );
        self.slot.state = match cur {
            PromiseState::Forcing { previous, .. } => previous.into_promise_state(),
            other => other,
        };
    }
}

impl<T, D: DepToken, K> IncSlot<T, D, K> {
    /// 创建空的持久化增量 Promise 槽。
    pub fn new() -> Self {
        Self {
            state: PromiseState::Pending { cutoff_key: None },
            changed_epoch: 0,
            downstream_epoch: Arc::new(AtomicU64::new(0)),
        }
    }

    /// 99% Green 快路径（纯原子读、零分配、零闭包）：
    /// 仅当处于 `Forced` 且全部 `deps` 均有效时命中。
    #[inline]
    pub fn try_green(&self) -> Option<(&T, u64, &[D])> {
        match &self.state {
            PromiseState::Forced { value, deps, .. } if deps.iter().all(DepToken::is_valid) => {
                Some((value, self.changed_epoch, deps.as_slice()))
            }
            _ => None,
        }
    }

    /// 兼容别名：供零分配构造期直返路径调用。
    #[inline]
    pub fn try_green_by_dep(&self) -> Option<(&T, u64, &[D])> {
        self.try_green()
    }

    /// 单一状态机求值入口：穷尽返回 `Green` / `Force(ForceGuard)` / `Cycle`。
    ///
    /// - 命中 `Forced` 且全部 `deps` 有效 → 直接返回 [`ForceEntry::Green`]；
    /// - 当前处于 `Forcing` 且旧 `rev_lease.is_live()` → 同活体轮次重入，返回 [`ForceEntry::Cycle`]；
    /// - 其余情形（`Pending`、已过期的 `Forced`、或旧 `rev_lease` 已因时钟推进自动失效的 `Forcing`）→
    ///   零拷贝暂存旧态进入 `Forcing` 并返回线性守卫 [`ForceEntry::Force`]。
    pub fn begin_force(&mut self, rev_lease: &RevLease) -> ForceEntry<'_, T, D, K> {
        if let PromiseState::Forced { deps, .. } = &self.state
            && deps.iter().all(DepToken::is_valid)
        {
            let PromiseState::Forced { value, deps, .. } = &self.state else {
                unreachable!()
            };
            return ForceEntry::Green {
                value,
                epoch: self.changed_epoch,
                deps: deps.as_slice(),
            };
        }
        if let PromiseState::Forcing {
            rev_lease: existing,
            ..
        } = &self.state
            && existing.is_live()
        {
            return ForceEntry::Cycle;
        }

        let cur = core::mem::replace(&mut self.state, PromiseState::Pending { cutoff_key: None });
        let previous = match cur {
            PromiseState::Pending { cutoff_key } => PreviousState::Pending { cutoff_key },
            PromiseState::Forced {
                value,
                cutoff_key,
                deps,
            } => PreviousState::Forced {
                value,
                cutoff_key,
                deps,
            },
            PromiseState::Forcing { previous, .. } => previous,
        };
        self.state = PromiseState::Forcing {
            rev_lease: rev_lease.clone(),
            previous,
        };
        ForceEntry::Force(ForceGuard { slot: self })
    }

    /// 私有单输入纯同步 `force`（类型上永不返回 `Abort`/`Degraded`，严格零堆分配）。
    ///
    /// 适用于调用方独占输入写权、无 `Effect` 且无重入的同步聚合槽（如 `FrameIncState` / `BufferIncState`）。
    /// 返回 `(MemoVal<T>, did_recompute)`。
    pub fn force_sync(
        &mut self,
        dep: D,
        key_fn: fn(&T) -> Option<K>,
        compute: impl FnOnce() -> T,
    ) -> (MemoVal<T>, bool)
    where
        T: Clone + PartialEq,
        K: PartialEq,
    {
        if let Some((val, epoch, _)) = self.try_green() {
            return (
                MemoVal {
                    value: val.clone(),
                    changed: false,
                    epoch,
                },
                false,
            );
        }
        let new_val = compute();
        let new_key = key_fn(&new_val);
        let mut deps = SmallVec::new();
        deps.push(dep);
        let prev = self.take_previous_for_direct_commit();
        let (stored, changed, epoch) = self.commit_against_previous(prev, deps, new_val, new_key);
        (
            MemoVal {
                value: stored.clone(),
                changed,
                epoch,
            },
            true,
        )
    }

    /// 原子验活直提交入口（供 `DerivedSlot` 等外置事务作用域使用）：
    /// 提交前强制校验 `deps.iter().all(DepToken::is_valid)`，通过则执行 Early Cutoff 并切为 `Forced`，
    /// 返回 `Ok((changed, changed_epoch))`；若依赖在提交前已失效，原样退回 `Err(new_val)` 供调用方降级使用。
    pub fn commit_verified(
        &mut self,
        deps: SmallVec<[D; 4]>,
        new_val: T,
        new_key: Option<K>,
    ) -> Result<(bool, u64), T>
    where
        T: PartialEq,
        K: PartialEq,
    {
        if !deps.iter().all(DepToken::is_valid) {
            return Err(new_val);
        }
        let prev = self.take_previous_for_direct_commit();
        let (_, changed, epoch) = self.commit_against_previous(prev, deps, new_val, new_key);
        Ok((changed, epoch))
    }

    #[inline]
    fn take_previous_for_direct_commit(&mut self) -> PreviousState<T, D, K> {
        let cur = core::mem::replace(&mut self.state, PromiseState::Pending { cutoff_key: None });
        match cur {
            PromiseState::Pending { cutoff_key } => PreviousState::Pending { cutoff_key },
            PromiseState::Forced {
                value,
                cutoff_key,
                deps,
            } => PreviousState::Forced {
                value,
                cutoff_key,
                deps,
            },
            PromiseState::Forcing { previous, .. } => previous,
        }
    }

    fn commit_against_previous(
        &mut self,
        prev: PreviousState<T, D, K>,
        deps: SmallVec<[D; 4]>,
        new_val: T,
        new_key: Option<K>,
    ) -> (&T, bool, u64)
    where
        T: PartialEq,
        K: PartialEq,
    {
        let unchanged = match (&prev, &new_key) {
            (PreviousState::Forced { value: old, .. }, _) => *old == new_val,
            (PreviousState::Pending { cutoff_key: Some(old_k) }, Some(new_k)) => old_k == new_k,
            _ => false,
        };
        let retained_key = new_key.or_else(|| match prev {
            PreviousState::Forced { cutoff_key, .. } | PreviousState::Pending { cutoff_key } => {
                cutoff_key
            }
        });
        if !unchanged {
            self.changed_epoch = self.changed_epoch.wrapping_add(1);
            self.downstream_epoch.fetch_add(1, Ordering::Release);
        }
        self.state = PromiseState::Forced {
            value: new_val,
            cutoff_key: retained_key,
            deps,
        };
        let PromiseState::Forced { value, .. } = &self.state else {
            unreachable!()
        };
        (value, !unchanged, self.changed_epoch)
    }

    /// 只读查看当前缓存值（含 `Forcing` 期间保留的上一版本旧值，供 SWR 降级与诊断使用）。
    #[inline]
    pub fn peek_value(&self) -> Option<&T> {
        match &self.state {
            PromiseState::Forced { value, .. } => Some(value),
            PromiseState::Forcing {
                previous: PreviousState::Forced { value, .. },
                ..
            } => Some(value),
            _ => None,
        }
    }

    /// 只读查看保留的无 GC 根截断凭证。
    #[inline]
    pub fn peek_cutoff_key(&self) -> Option<&K> {
        match &self.state {
            PromiseState::Pending { cutoff_key } | PromiseState::Forced { cutoff_key, .. } => {
                cutoff_key.as_ref()
            }
            PromiseState::Forcing { previous, .. } => match previous {
                PreviousState::Pending { cutoff_key }
                | PreviousState::Forced { cutoff_key, .. } => cutoff_key.as_ref(),
            },
        }
    }

    /// 只读查看上次提交时记录的依赖集合（仅 `Forced` 态返回 `Some`）。
    #[inline]
    pub fn peek_deps(&self) -> Option<&[D]> {
        match &self.state {
            PromiseState::Forced { deps, .. } => Some(deps.as_slice()),
            _ => None,
        }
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

    /// 检查当前槽位是否已过期（非 `Forced` 或任一依赖失效）。
    #[inline]
    pub fn is_stale(&self) -> bool {
        self.try_green().is_none()
    }

    /// 失效即弃根（供 GC 根扫描前解除强引用 / 释放大内存）：
    /// 仅当处于过期 `Forced` 态时降级回 `Pending { cutoff_key }`，完整保留无 GC 根截断键与 `changed_epoch`。
    #[inline]
    pub fn drop_value_keep_cutoff_if_stale(&mut self) -> bool {
        if let PromiseState::Forced { deps, .. } = &self.state
            && !deps.iter().all(DepToken::is_valid)
        {
            return self.drop_value_keep_cutoff();
        }
        false
    }

    /// 无条件丢弃当前缓存值与依赖，回退至 `Pending { cutoff_key }` 并保留 `changed_epoch`。
    #[inline]
    pub fn drop_value_keep_cutoff(&mut self) -> bool {
        match &self.state {
            PromiseState::Forced { .. } => {
                let cur = core::mem::replace(
                    &mut self.state,
                    PromiseState::Pending { cutoff_key: None },
                );
                if let PromiseState::Forced { cutoff_key, .. } = cur {
                    self.state = PromiseState::Pending { cutoff_key };
                }
                true
            }
            _ => false,
        }
    }

    /// 测试专用：人工将槽位置入 Blackhole（`Forcing`）态，用于集成测试验证跨槽间接环检测与轮次推进自动失效。
    #[doc(hidden)]
    pub fn test_enter_blackhole(&mut self, rev_lease: &RevLease) -> Result<(), CycleDetected> {
        if let PromiseState::Forcing {
            rev_lease: existing,
            ..
        } = &self.state
            && existing.is_live()
        {
            return Err(CycleDetected);
        }
        let previous = self.take_previous_for_direct_commit();
        self.state = PromiseState::Forcing {
            rev_lease: rev_lease.clone(),
            previous,
        };
        Ok(())
    }

    /// 测试专用：显式退出人工置入的 Blackhole 态并还原 `previous`。
    #[doc(hidden)]
    pub fn test_leave_blackhole(&mut self) {
        let cur = core::mem::replace(&mut self.state, PromiseState::Pending { cutoff_key: None });
        self.state = match cur {
            PromiseState::Forcing { previous, .. } => previous.into_promise_state(),
            other => other,
        };
    }
}
