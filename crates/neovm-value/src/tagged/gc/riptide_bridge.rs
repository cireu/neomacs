//! `TaggedHeap` 与 Riptide GC 引擎的桥接层（仅在 `feature = "gc-riptide"` 下编译）。
//!
//! 将 Riptide 三态机写屏障、新生对象三色着色、`membarrier` 握手以及
//! `SpaceTimeMutatorScheduler` 接入 `TaggedHeap` 生命周期，同时复用现有 46 个
//! `alloc_*` 分配入口、弱表、终结器与 pdump 基础设施。

use super::*;
use crate::tagged::riptide::{
    PERMANENT_BLACK, RiptideCycleKind, RiptideStatsSummary, ScheduleDecision, handshake_count,
    marker_blacken_before_scan, membarrier_expedited,
};

impl TaggedHeap {
    /// 获取当前 Riptide 统计快照（供外部诊断与压测验证）。
    pub fn riptide_stats(&self) -> RiptideStatsSummary {
        self.riptide.stats_summary()
    }

    /// 记账外部 Rust 内存分配（纳入 `SpaceTimeMutatorScheduler` 空间压力计算）。
    #[inline]
    pub fn riptide_report_external_alloc(&mut self, bytes: usize) {
        self.riptide.scheduler.report_external_alloc(bytes);
    }

    /// 记账外部 Rust 内存释放。
    #[inline]
    pub fn riptide_report_external_free(&mut self, bytes: usize) {
        self.riptide.scheduler.report_external_free(bytes);
    }

    /// Riptide 统一软件写屏障：槽位写入（支持在写前或写后调用）。
    ///
    /// - 立即数直接跳过；
    /// - Cons 走 64 KiB 块对齐 O(1) 侧表 `riptide_state`；
    /// - 非 Cons 直接读 `GcHeader::riptide_state`（offset 4）；
    /// - 命中黑对象（`state >= black_threshold`）时：降灰父对象并将父对象 + 新子对象入队
    ///   `RiptideMarkBuffer`（既充当 Eden Remembered Set，又保证预写路径下无 Store-Load 漏标）。
    #[inline(always)]
    pub(crate) fn riptide_note_slot_write(&mut self, owner: TaggedValue, child: TaggedValue) {
        if !owner.is_heap_object() || !child.is_heap_object() {
            return;
        }
        let addr = owner.bits() & !crate::tagged::value::TAG_MASK;
        if owner.is_cons() {
            let block_base = ConsBlock::block_base_for_ptr(addr as *const ConsCell);
            if self.cons_block_index_by_base.contains_key(&block_base) {
                let idx = ConsBlock::index_of_ptr(addr as *const ConsCell);
                // SAFETY: `cons_block_index_by_base` 证明 `block_base` 属于本堆存活 ConsBlock。
                let trailer = unsafe { ConsBlockTrailer::from_block_base(block_base) };
                let slot = trailer.riptide_state(idx);
                if self.riptide.barrier.barrier_cons_slot(owner, slot, child) {
                    // Dijkstra 插入保护：把新写入的堆子对象一并入队，消除写前调用窗口竞态。
                    self.riptide.barrier.record_dirty_bits(child.bits());
                }
            } else if self.owner_is_mapped(owner) {
                // pdump 映射 Cons 视作 PERMANENT_BLACK，写入堆子对象直接入 Remembered Set。
                self.riptide.barrier.record_dirty_bits(owner.bits());
                self.riptide.barrier.record_dirty_bits(child.bits());
            }
            return;
        }

        let header = addr as *const GcHeader;
        // SAFETY: 非 Cons 堆对象指针均指向存活的 `GcHeader` 起始地址。
        if unsafe { self.riptide.barrier.barrier_noncons_slot(owner, header, child) } {
            self.riptide.barrier.record_dirty_bits(child.bits());
        }
    }

    /// Riptide 统一软件写屏障：批量写入（如 VectorBulk、HashTable、CharTable、String intervals）。
    #[inline(always)]
    pub(crate) fn riptide_note_bulk_write(&mut self, owner: TaggedValue) {
        if !owner.is_heap_object() {
            return;
        }
        let addr = owner.bits() & !crate::tagged::value::TAG_MASK;
        if owner.is_cons() {
            let block_base = ConsBlock::block_base_for_ptr(addr as *const ConsCell);
            if self.cons_block_index_by_base.contains_key(&block_base) {
                let idx = ConsBlock::index_of_ptr(addr as *const ConsCell);
                // SAFETY: `block_base` 属于本堆存活 ConsBlock。
                let trailer = unsafe { ConsBlockTrailer::from_block_base(block_base) };
                let _ = self
                    .riptide
                    .barrier
                    .barrier_cons_bulk(owner, trailer.riptide_state(idx));
            } else if self.owner_is_mapped(owner) {
                self.riptide.barrier.record_dirty_bits(owner.bits());
            }
            return;
        }

        let header = addr as *const GcHeader;
        // SAFETY: 非 Cons 堆对象指针均指向存活 `GcHeader`。
        let _ = unsafe { self.riptide.barrier.barrier_noncons_bulk(owner, header) };
    }

    /// 根槽位（symbol value / function / plist）在并发标记期间写入新值时的 Dijkstra 根屏障。
    #[inline]
    pub(crate) fn riptide_note_root_write(&mut self, new_value: TaggedValue) {
        if self.concurrent_mark_running() {
            self.riptide.barrier.record_root_new_value(new_value);
        }
    }

    /// 新生 Cons 着色：
    /// - 空闲期：`DEFINITELY_WHITE`（年轻代零写屏障命中）；
    /// - 并发标记期：若 `car`/`cdr` 含堆引用则 `POSSIBLY_GREY` 并入队，否则 `POSSIBLY_BLACK`。
    #[inline(always)]
    pub(crate) fn riptide_stamp_newborn_cons(
        &mut self,
        cell_ptr: *const ConsCell,
        owner: TaggedValue,
        car: TaggedValue,
        cdr: TaggedValue,
    ) {
        let block_base = ConsBlock::block_base_for_ptr(cell_ptr);
        let idx = ConsBlock::index_of_ptr(cell_ptr);
        // SAFETY: `cell_ptr` 刚由本堆 ConsBlock 分配器切出，必然合法。
        let trailer = unsafe { ConsBlockTrailer::from_block_base(block_base) };
        let concurrent = self.concurrent_mark_running();
        let has_heap_children = car.is_heap_object() || cdr.is_heap_object();
        self.riptide.barrier.stamp_newborn(
            owner,
            trailer.riptide_state(idx),
            concurrent,
            has_heap_children,
        );
    }

    /// 新生非 Cons 对象着色。
    #[inline(always)]
    pub(crate) fn riptide_stamp_newborn_noncons(
        &mut self,
        header: *const GcHeader,
        owner: TaggedValue,
        has_heap_children: bool,
    ) {
        let concurrent = self.concurrent_mark_running();
        // SAFETY: `header` 刚由本堆分配初始化。
        let slot = unsafe { &(*header).riptide_state };
        self.riptide
            .barrier
            .stamp_newborn(owner, slot, concurrent, has_heap_children);
    }

    /// Steele/Riptide 标黑顺序：Marker 在扫描对象子字段前将其置为 `POSSIBLY_BLACK`（Release）。
    #[inline(always)]
    pub(crate) fn riptide_blacken_before_scan(&self, val: TaggedValue) {
        if !val.is_heap_object() {
            return;
        }
        let addr = val.bits() & !crate::tagged::value::TAG_MASK;
        if val.is_cons() {
            let block_base = ConsBlock::block_base_for_ptr(addr as *const ConsCell);
            if self.cons_block_index_by_base.contains_key(&block_base) {
                let idx = ConsBlock::index_of_ptr(addr as *const ConsCell);
                // SAFETY: `block_base` 属于本堆 ConsBlock。
                let trailer = unsafe { ConsBlockTrailer::from_block_base(block_base) };
                marker_blacken_before_scan(trailer.riptide_state(idx));
            }
            return;
        }
        if !self.owner_is_mapped(val) {
            let header = addr as *const GcHeader;
            // SAFETY: 本堆管理的非 Cons 堆对象头部均有效。
            marker_blacken_before_scan(unsafe { &(*header).riptide_state });
        }
    }

    /// Full GC 开始前，重置所有非 `PERMANENT_BLACK` 对象的 Riptide 状态为 `DEFINITELY_WHITE`。
    pub(crate) fn riptide_reset_states_for_full_gc(&mut self) {
        for block in &self.cons_blocks {
            block.trailer().clear_riptide_states(block.next_index());
        }
        let mut cur = self.all_objects;
        while !cur.is_null() {
            // SAFETY: `all_objects` 链表仅包含存活的堆对象头。
            unsafe {
                crate::tagged::riptide::reset_for_full_gc(&(*cur).riptide_state);
                cur = (*cur).next;
            }
        }
        let mut old = self.tenured_objects;
        while !old.is_null() {
            // SAFETY: `tenured_objects` 链表仅包含存活的老年代/常驻对象头。
            unsafe {
                crate::tagged::riptide::reset_for_full_gc(&(*old).riptide_state);
                old = (*old).next;
            }
        }
        // 重置各 size-class arena 页内对象的 riptide_state
        macro_rules! reset_arena {
            ($arena:expr) => {
                $arena.for_each_allocated_slot(&mut |hdr| {
                    // SAFETY: `for_each_allocated_slot` 仅回调存活槽位的 GcHeader 指针。
                    unsafe {
                        crate::tagged::riptide::reset_for_full_gc(&(*hdr).riptide_state);
                    }
                });
            };
        }
        reset_arena!(self.float_arena);
        reset_arena!(self.string_arena);
        reset_arena!(self.vector_arena);
        reset_arena!(self.bytecode_arena);
        reset_arena!(self.lambda_arena);
        reset_arena!(self.macro_arena);
        reset_arena!(self.record_arena);
        reset_arena!(self.symbol_with_pos_arena);
        reset_arena!(self.marker_arena);
        reset_arena!(self.bignum_arena);
        reset_arena!(self.bool_vector_arena);
    }

    /// 在一轮并发或 STW 回收启动时通知 `SpaceTimeMutatorScheduler`。
    pub fn riptide_begin_cycle(&mut self, force_full: bool) -> RiptideCycleKind {
        let kind = self.riptide.scheduler.choose_cycle_kind(
            force_full,
            self.live_bytes,
            self.bootstrap_collected,
        );
        self.riptide
            .scheduler
            .begin_cycle(kind, self.bytes_since_gc(), self.gc_threshold);
        if kind == RiptideCycleKind::Full {
            self.riptide_reset_states_for_full_gc();
        }
        kind
    }

    /// 在并发标记安全点热路径判断 Mutator 是否可以直接跳过安全点（绿区快速返回）。
    #[inline]
    pub fn riptide_mutator_can_skip_safepoint(&self) -> bool {
        self.riptide.scheduler.mutator_can_skip_safepoint(
            self.bytes_since_gc(),
            self.concurrent_mark_done(),
            self.riptide.barrier.pending_dirty_count(),
        )
    }

    /// 并发标记安全点执行 `SpaceTimeMutatorScheduler` 调度决策：
    /// - 绿区：直接返回 `Continue`；
    /// - 黄区：执行 `membarrier_expedited()` 握手，把 Mutator 脏对象批量送入并发 Marker 并计入协助；
    /// - 红区 / Marker 已完成：执行最后握手并排空脏缓冲，返回 `FinishStw` 进入 Final Mark STW。
    pub fn riptide_step_concurrent_safepoint(&mut self) -> ScheduleDecision {
        let mark_done = self.concurrent_mark_done();
        let pending_dirty = self.riptide.barrier.pending_dirty_count();
        let decision = self.riptide.scheduler.evaluate_safepoint(
            self.bytes_since_gc(),
            mark_done,
            pending_dirty,
        );

        match decision {
            ScheduleDecision::Continue => {}
            ScheduleDecision::AssistMark { budget_objects } => {
                // 黄区协作：执行一次 OS 级 membarrier 握手冲刷 Store Buffer，
                // 把本轮脏对象移交给并发 Marker 并记录重扫轮次。
                let _ = membarrier_expedited();
                let mut batch = Vec::new();
                let drained = self.riptide.barrier.drain_all_into(|v| batch.push(v));
                if drained > 0 {
                    self.feed_satb_roots(&batch);
                    self.riptide.scheduler.note_rescan_round();
                    self.riptide
                        .scheduler
                        .note_assist_work(drained.min(budget_objects));
                }
            }
            ScheduleDecision::FinishStw { forced_by_pressure } => {
                if forced_by_pressure {
                    self.note_must_finish();
                }
                let _ = membarrier_expedited();
                let mut batch = Vec::new();
                let drained = self.riptide.barrier.drain_all_into(|v| batch.push(v));
                if drained > 0 {
                    self.feed_satb_roots(&batch);
                }
            }
        }
        decision
    }

    /// Final Mark STW（或 STW 开始时）把 `RiptideBarrierState` 中残余的脏对象全部倒入 `gray_queue`。
    pub(crate) fn riptide_drain_dirty_into_gray_queue(&mut self) -> usize {
        let _ = membarrier_expedited();
        let mut drained = Vec::new();
        let n = self.riptide.barrier.drain_all_into(|v| drained.push(v));
        for val in drained {
            // 确保重新扫该父对象或其新子对象
            self.gray_queue.push(val);
        }
        n
    }

    /// 本轮回收完成，记录最终存活字节数与统计数据。
    pub fn riptide_finish_cycle(&mut self) {
        let slow_hits = self.riptide.barrier.slow_hits();
        let handshakes = handshake_count();
        self.riptide
            .scheduler
            .finish_cycle(self.live_bytes, slow_hits, handshakes);
    }

    /// 供 `GcHeader::make_permanent` 后同步常驻黑状态。
    #[inline]
    pub(crate) fn riptide_mark_permanent_header(header: &GcHeader) {
        header.riptide_state.store(PERMANENT_BLACK, Ordering::Release);
    }
}
