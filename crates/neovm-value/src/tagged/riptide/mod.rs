//! Neomacs Riptide-Style 并发 GC 引擎模块（Neomacs 默认并发 GC）。
//!
//! 组成：
//! - [`cell_state`]：单字节 `DEFINITELY_WHITE / POSSIBLY_GREY / POSSIBLY_BLACK / PERMANENT_BLACK` 状态机；
//! - [`membarrier`]：Linux `SYS_membarrier` / Windows `FlushProcessWriteBuffers` 零热路径 Fence 握手；
//! - [`barrier`]：分代与并发二合一的 3 指令软件写屏障 + 256 批量 `MarkBuffer`；
//! - [`scheduler`]：`SpaceTimeMutatorScheduler`（绿/黄/红三段式防跑飞节流 + Sticky Eden/Full 决策）。

pub mod barrier;
pub mod cell_state;
pub mod membarrier;
pub mod scheduler;

pub use barrier::{
    MARK_BUFFER_BATCH_CAP, RiptideBarrierState, RiptideMarkInbox, needs_barrier_child,
};
pub use cell_state::{
    DEFAULT_BLACK_THRESHOLD, DEFINITELY_WHITE, GC_HEADER_RIPTIDE_STATE_OFFSET, PERMANENT_BLACK,
    POSSIBLY_BLACK, POSSIBLY_GREY, load_noncons_state, marker_blacken_before_scan,
    reset_for_full_gc, store_noncons_state, try_re_grey_atomic,
};
pub use membarrier::{handshake_count, membarrier_expedited, register_membarrier_once};
pub use scheduler::{RiptideCycleKind, ScheduleDecision, SchedulerStats, SpaceTimeScheduler};

/// 挂载在 `TaggedHeap` 尾部的 Riptide 运行时状态总成。
pub struct RiptideState {
    pub barrier: RiptideBarrierState,
    pub scheduler: SpaceTimeScheduler,
    /// 本轮年轻代新分配的 `VectorObj` 地址列表（供真并发 Eden 以 O(年轻 Vector) 构造 Tier-B 快照）。
    pub young_vectors: Vec<usize>,
    /// 仅在 `NEOVM_GC_VERIFY_GENERATIONAL=1` 校验模式下记录本轮 Minor 已排空恢复黑态的脏父对象 bits，
    /// 供晋升前老→新边完整性校验使用；常规模式始终为空且零堆分配。
    pub verify_drained_dirty: rustc_hash::FxHashSet<usize>,
}

impl RiptideState {
    pub fn new() -> Self {
        register_membarrier_once();
        Self {
            barrier: RiptideBarrierState::new(),
            scheduler: SpaceTimeScheduler::new(),
            young_vectors: Vec::new(),
            verify_drained_dirty: rustc_hash::FxHashSet::default(),
        }
    }

    /// 导出当前 Riptide 关键统计快照（供测试、benchmark 与诊断打印使用）。
    pub fn stats_summary(&self) -> RiptideStatsSummary {
        RiptideStatsSummary {
            scheduler: self.scheduler.stats,
            barrier_slow_hits: self.barrier.slow_hits(),
            root_write_hits: self.barrier.root_write_hits(),
            newborn_grey_hits: self.barrier.newborn_grey_hits(),
            membarrier_handshakes: handshake_count(),
            pending_dirty: self.barrier.pending_dirty_count(),
        }
    }
}

impl Default for RiptideState {
    fn default() -> Self {
        Self::new()
    }
}

/// Riptide GC 运行时汇总指标。
#[derive(Clone, Copy, Debug)]
pub struct RiptideStatsSummary {
    pub scheduler: SchedulerStats,
    pub barrier_slow_hits: u64,
    pub root_write_hits: u64,
    pub newborn_grey_hits: u64,
    pub membarrier_handshakes: u64,
    pub pending_dirty: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tagged::header::{GcHeader, HeapObjectKind};
    use crate::tagged::value::{TAG_STRING, TAG_VECLIKE, TaggedValue};
    use std::sync::atomic::{AtomicU8, Ordering};

    #[test]
    fn riptide_barrier_ignores_white_and_regreys_black_once() {
        let mut state = RiptideBarrierState::new();
        let hdr = GcHeader::new(HeapObjectKind::String);
        let owner = unsafe { TaggedValue::from_bits((&hdr as *const GcHeader as usize) | TAG_STRING) };
        let fake_heap_child = unsafe { TaggedValue::from_bits(0x1000_0000usize | TAG_VECLIKE) };

        // 新生白对象写入堆引用：不触发慢路径
        assert!(!unsafe { state.barrier_noncons_slot(owner, &hdr, fake_heap_child) });
        assert_eq!(state.slow_hits(), 0);
        assert_eq!(state.pending_dirty_count(), 0);

        // 标黑后写入立即数（fixnum）：仍不触发慢路径
        marker_blacken_before_scan(&hdr.riptide_state);
        assert_eq!(hdr.riptide_state.load(Ordering::Relaxed), POSSIBLY_BLACK);
        assert!(!unsafe { state.barrier_noncons_slot(owner, &hdr, TaggedValue::fixnum(42)) });
        assert_eq!(state.slow_hits(), 0);

        // 标黑后写入堆指针：命中慢路径，降灰并入队
        assert!(unsafe { state.barrier_noncons_slot(owner, &hdr, fake_heap_child) });
        assert_eq!(hdr.riptide_state.load(Ordering::Relaxed), POSSIBLY_GREY);
        assert_eq!(state.slow_hits(), 1);
        assert_eq!(state.pending_dirty_count(), 1);

        // 再次写入同一已降灰对象：自动去重，不重复入队
        assert!(!unsafe { state.barrier_noncons_slot(owner, &hdr, fake_heap_child) });
        assert_eq!(state.slow_hits(), 1);
        assert_eq!(state.pending_dirty_count(), 1);

        // 排空检查
        let mut drained = Vec::new();
        let n = state.drain_all_into(|v| drained.push(v.bits()));
        assert_eq!(n, 1);
        assert_eq!(drained, vec![owner.bits()]);
    }

    #[test]
    fn riptide_newborn_rule_preserves_tricolor_invariant() {
        let mut state = RiptideBarrierState::new();
        let slot_leaf = AtomicU8::new(0);
        let slot_branch = AtomicU8::new(0);
        let obj1 = unsafe { TaggedValue::from_bits(0x2000_0000usize | TAG_VECLIKE) };
        let obj2 = unsafe { TaggedValue::from_bits(0x2000_0040usize | TAG_VECLIKE) };

        // 并发标记期间：无堆子引用新生对象直接出生为 Black，不入队
        state.stamp_newborn(obj1, &slot_leaf, true, false);
        assert_eq!(slot_leaf.load(Ordering::Relaxed), POSSIBLY_BLACK);
        assert_eq!(state.pending_dirty_count(), 0);

        // 并发标记期间：带堆子引用新生对象出生为 Grey 并入队
        state.stamp_newborn(obj2, &slot_branch, true, true);
        assert_eq!(slot_branch.load(Ordering::Relaxed), POSSIBLY_GREY);
        assert_eq!(state.pending_dirty_count(), 1);
        assert_eq!(state.newborn_grey_hits(), 1);
    }

    #[test]
    fn spacetime_scheduler_smooth_three_zone_transitions() {
        let mut sched = SpaceTimeScheduler::new();
        sched.begin_cycle(RiptideCycleKind::Eden, 0, 10 * 1024 * 1024);
        // budget = 30 MiB
        // 绿区：10 MiB (p = 0.33)
        assert_eq!(
            sched.evaluate_safepoint(10 * 1024 * 1024, false, 0),
            ScheduleDecision::Continue
        );
        assert!(sched.mutator_can_skip_safepoint(10 * 1024 * 1024, false, 0));

        // 黄区低压力：18 MiB (p = 0.60)
        let d1 = sched.evaluate_safepoint(18 * 1024 * 1024, false, 0);
        // 黄区高压力：25 MiB (p = 0.83)
        let d2 = sched.evaluate_safepoint(25 * 1024 * 1024, false, 0);
        match (d1, d2) {
            (
                ScheduleDecision::AssistMark { budget_objects: b1 },
                ScheduleDecision::AssistMark { budget_objects: b2 },
            ) => {
                assert!(b2 > b1, "压力越高协助预算应越大: b1={b1}, b2={b2}");
            }
            other => panic!("期望黄区 AssistMark，实际: {other:?}"),
        }

        // 红区：28 MiB (p = 0.93) -> 强制 FinishStw 保证收敛不 OOM
        assert_eq!(
            sched.evaluate_safepoint(28 * 1024 * 1024, false, 0),
            ScheduleDecision::FinishStw {
                forced_by_pressure: true
            }
        );
        assert_eq!(sched.stats.forced_stw_finishes, 1);
    }

    #[test]
    fn membarrier_handshake_runs_cleanly() {
        register_membarrier_once();
        let before = handshake_count();
        let _ = membarrier_expedited();
        assert!(handshake_count() > before);
    }

    #[test]
    fn full_gc_mark_for_gc_restores_black_state_while_alloc_stays_white() {
        use crate::tagged::header::MarkParity;

        // 空闲期新分配（set_marked）应保持 DEFINITELY_WHITE，避免年轻容器写屏障误报
        let mut hdr = GcHeader::new(HeapObjectKind::VecLike);
        hdr.set_marked(MarkParity::One);
        assert_eq!(hdr.riptide_state.load(Ordering::Relaxed), DEFINITELY_WHITE);

        // 晋升老年代后变为 POSSIBLY_BLACK
        hdr.promote_to_old_generation();
        assert_eq!(hdr.riptide_state.load(Ordering::Relaxed), POSSIBLY_BLACK);

        // Full GC 重置为白态后，STW 标记（mark_for_gc）必须为已晋升老年代恢复 POSSIBLY_BLACK
        reset_for_full_gc(&hdr.riptide_state);
        assert_eq!(hdr.riptide_state.load(Ordering::Relaxed), DEFINITELY_WHITE);
        hdr.mark_for_gc(MarkParity::Two);
        assert_eq!(hdr.riptide_state.load(Ordering::Relaxed), POSSIBLY_BLACK);
        assert!(hdr.is_marked_at(MarkParity::Two));
    }
}
