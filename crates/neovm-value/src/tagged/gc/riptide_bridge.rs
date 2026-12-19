//! `TaggedHeap` 与 Riptide GC 引擎的桥接层。
//!
//! 明确划清两条职责边界：
//! - **一、全时期核心（Always-On / STW）**：
//!   - 写后软件屏障（空闲期零 CAS、零 Mutex、零 compiler_fence，仅推 `owner` 1 条进本地 `Vec`）；
//!   - pdump 映射/永久对象写屏障持久登记 `mapped_remembered`；
//!   - STW Minor / STW Full 排空本地脏缓冲（零 `membarrier`）。
//! - **二、仅并发标记期（Concurrent-Only）**：
//!   - `SYS_membarrier` / `FlushProcessWriteBuffers` 跨核 Store-Load 冲刷握手；
//!   - `SpaceTimeMutatorScheduler` 绿/黄/红三段安全点节流与协助；
//!   - 根槽位新值写入屏障（`riptide_note_root_write`）；
//!   - 并发期新生 Cons 含子引用入队（`riptide_note_newborn_cons_concurrent`）；
//!   - 并发期批量写（写前调用）保底入队。

use super::*;
use crate::tagged::riptide::{
    RiptideCycleKind, RiptideStatsSummary, ScheduleDecision, handshake_count,
    marker_blacken_before_scan, membarrier_expedited, needs_barrier_child,
};

/// 排空 Riptide 脏对象缓冲时的同步模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RiptideDrainSync {
    /// STW 单线程模式（Minor / STW Full）：无后台 Marker，**不发 `SYS_membarrier` IPI**。
    StwNoFence,
    /// 并发收口模式（Final Mark STW）：先执行 `membarrier_expedited()` 冲刷 CPU 写缓冲再排空。
    ConcurrentHandshake,
}

impl TaggedHeap {
    // =========================================================================
    // 一、全时期核心（Always-On：分代 Remembered Set + 并发共用同一写屏障）
    // =========================================================================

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

    /// Riptide 统一软件写后屏障：槽位写入（写入 `owner.slot = child` 之后调用）。
    ///
    /// - 立即数与 `nil`/`t` 直接跳过（保留未驻留符号 `SymId`）；
    /// - 运行时 Cons 通过 `addr & !(65536 - 1)` O(1) 访问块尾 `age`（即 `riptide_state`）侧表；
    /// - 运行时非 Cons 直接读 `GcHeader::riptide_state`（offset 4）；
    /// - 因已改为真正的 post-store 屏障，只需入队 `owner` 1 条记录（不再重复塞入 `child`）。
    #[inline(always)]
    pub(crate) fn riptide_note_slot_write(&mut self, owner: TaggedValue, child: TaggedValue) {
        if !owner.is_heap_object() || !needs_barrier_child(child) {
            return;
        }
        let concurrent = self.concurrent_mark_running();
        let addr = owner.bits() & !crate::tagged::value::TAG_MASK;
        if owner.is_cons() {
            if addr < self.dump_addr_lo || addr >= self.dump_addr_hi {
                // 空闲期若地址落在全年轻块（无老 cell）的快速证书内，直接零访存跳过。
                if !concurrent && self.region_book.no_old_cons_block_contains(addr) {
                    return;
                }
                let ptr = addr as *const ConsCell;
                let block_base = ConsBlock::block_base_for_ptr(ptr);
                // O(1) 归属校验：先比对打开的分配游标，再查 chunk_map（关闭时回退 base 表），
                // 防止外源/伪造 Cons 越界读取不存在的 64 KiB 块尾侧表。
                let cur = self.jit.cons_cur();
                let owned = (cur != 0
                    && ConsBlock::block_base_for_ptr(cur as *const ConsCell) == block_base)
                    || match self.chunk_map.as_ref() {
                        Some(map) => map.get(addr).is(ChunkClass::Cons),
                        None => self.cons_block_index_by_base.contains_key(&block_base),
                    };
                if !owned {
                    return;
                }
                debug_assert!(ConsBlock::ptr_is_cell_aligned(ptr));
                let idx = ConsBlock::index_of_ptr(ptr);
                // SAFETY: 已证明 `block_base` 属于本堆存活的 64 KiB 对齐 ConsBlock。
                let trailer = unsafe { ConsBlockTrailer::from_block_base(block_base) };
                let _ = self.riptide.barrier.barrier_cons_slot_in_mode(
                    owner,
                    trailer.riptide_state(idx),
                    child,
                    concurrent,
                );
                return;
            }
            self.riptide_note_mapped_or_fallback_cons_slot(owner, addr, child, concurrent);
            return;
        }

        if addr >= self.dump_addr_lo && addr < self.dump_addr_hi {
            self.riptide_note_mapped_or_fallback_noncons_slot(owner, addr, child, concurrent);
            return;
        }

        let header = addr as *const GcHeader;
        // SAFETY: 非映射区非 Cons 堆对象指针均指向存活的 `GcHeader` 起始地址。
        if unsafe {
            self.riptide
                .barrier
                .barrier_noncons_slot_in_mode(owner, header, child, concurrent)
        } && unsafe { (*header).is_permanent() }
        {
            self.mapped_remembered.insert(owner.bits());
        }
    }

    #[cold]
    #[inline(never)]
    fn riptide_note_mapped_or_fallback_cons_slot(
        &mut self,
        owner: TaggedValue,
        addr: usize,
        child: TaggedValue,
        concurrent: bool,
    ) {
        let block_base = ConsBlock::block_base_for_ptr(addr as *const ConsCell);
        if self.cons_block_index_by_base.contains_key(&block_base) {
            let idx = ConsBlock::index_of_ptr(addr as *const ConsCell);
            // SAFETY: `cons_block_index_by_base` 证明 `block_base` 属于本堆存活 ConsBlock。
            let trailer = unsafe { ConsBlockTrailer::from_block_base(block_base) };
            let _ = self.riptide.barrier.barrier_cons_slot_in_mode(
                owner,
                trailer.riptide_state(idx),
                child,
                concurrent,
            );
        } else if self.owner_is_mapped(owner) {
            self.mapped_remembered.insert(owner.bits());
            self.riptide
                .barrier
                .record_dirty_bits_in_mode(owner.bits(), concurrent);
        }
    }

    #[cold]
    #[inline(never)]
    fn riptide_note_mapped_or_fallback_noncons_slot(
        &mut self,
        owner: TaggedValue,
        addr: usize,
        child: TaggedValue,
        concurrent: bool,
    ) {
        if self.owner_is_mapped(owner) {
            self.mapped_remembered.insert(owner.bits());
            self.riptide
                .barrier
                .record_dirty_bits_in_mode(owner.bits(), concurrent);
            return;
        }
        let header = addr as *const GcHeader;
        // SAFETY: 落入映射包围盒间隙里的自有堆对象，头有效。
        if unsafe {
            self.riptide
                .barrier
                .barrier_noncons_slot_in_mode(owner, header, child, concurrent)
        } && unsafe { (*header).is_permanent() }
        {
            self.mapped_remembered.insert(owner.bits());
        }
    }

    /// Riptide 统一软件写屏障：批量写入（如 VectorBulk、HashTable、CharTable、String intervals）。
    #[inline(always)]
    pub(crate) fn riptide_note_bulk_write(&mut self, owner: TaggedValue) {
        if !owner.is_heap_object() {
            return;
        }
        let concurrent = self.concurrent_mark_running();
        let addr = owner.bits() & !crate::tagged::value::TAG_MASK;
        if addr >= self.dump_addr_lo && addr < self.dump_addr_hi && self.owner_is_mapped(owner) {
            self.mapped_remembered.insert(owner.bits());
            self.riptide
                .barrier
                .record_dirty_bits_in_mode(owner.bits(), concurrent);
            return;
        }
        // [Concurrent-Only] 批量写入口仍在写前调用：并发标记期间去重记入脏缓冲，避免对同一大 HashTable 重复入队。
        if concurrent {
            self.riptide
                .barrier
                .record_bulk_dirty_dedup(owner.bits(), true);
        }
        if owner.is_cons() {
            if let Some((trailer, idx)) = self.old_cons_trailer(owner) {
                let state_slot = trailer.riptide_state(idx) as *const std::sync::atomic::AtomicU8;
                // SAFETY: `trailer` 来自本堆持有的 ConsBlock，`riptide.barrier` 与 `cons_blocks` 字段不重叠。
                let _ = self.riptide.barrier.barrier_cons_bulk_in_mode(
                    owner,
                    unsafe { &*state_slot },
                    concurrent,
                );
            }
            return;
        }

        let header = addr as *const GcHeader;
        // SAFETY: 非映射区非 Cons 堆对象指针均指向存活 `GcHeader`。
        if unsafe {
            self.riptide
                .barrier
                .barrier_noncons_bulk_in_mode(owner, header, concurrent)
        } && unsafe { (*header).is_permanent() }
        {
            self.mapped_remembered.insert(owner.bits());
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
                crate::tagged::riptide::reset_for_full_gc(&(*cur).veclike.gc.riptide_state);
                cur = (*cur).next;
            }
        }
        let mut old = self.tenured_objects;
        while !old.is_null() {
            // SAFETY: `tenured_objects` 链表仅包含存活的常驻对象头。
            unsafe {
                crate::tagged::riptide::reset_for_full_gc(&(*old).veclike.gc.riptide_state);
                old = (*old).next;
            }
        }
        let mut gen_old = self.generational.old_objects;
        while !gen_old.is_null() {
            // SAFETY: `generational.old_objects` 链表仅包含存活的普通老年代 Box 对象头。
            unsafe {
                crate::tagged::riptide::reset_for_full_gc(&(*gen_old).veclike.gc.riptide_state);
                gen_old = (*gen_old).next;
            }
        }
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

    /// 启动 Full 回收周期（重置非永久对象状态并通知调度器）。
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
            // Full GC 将从全量根集重扫所有普通老年代对象，空闲期为 Minor/Eden 累积的脏缓冲必须清空，
            // 否则已丢弃但曾写过的老年代对象（含弱表）会在 STW Full 或 Concurrent Major 收口时被误当根保活。
            // 永久/pdump 映射对象的记住集仍由 `mapped_remembered` 独立持久维护。
            self.riptide.barrier.clear_dirty_buffers();
            self.riptide_reset_states_for_full_gc();
        }
        kind
    }

    /// 启动 STW Full 回收周期：无需全堆刷白（STW 无并发 Mutator），仅排空空闲期脏缓冲并将
    /// 曾被降灰的老年代对象恢复为 `POSSIBLY_BLACK`（不推入 `gray_queue`，由全量根集决定存活）。
    pub fn riptide_begin_stw_full_cycle(&mut self) {
        self.riptide.scheduler.begin_cycle(
            RiptideCycleKind::Full,
            self.bytes_since_gc(),
            self.gc_threshold,
        );
        let mut drained = Vec::new();
        let _ = self.riptide.barrier.drain_all_into(|v| drained.push(v));
        for val in drained {
            if val.is_heap_object() {
                self.riptide_restore_black_state(val);
            }
        }
    }

    /// 启动 STW Minor（Sticky Eden）回收周期：绝不重置老年代黑对象状态。
    pub fn riptide_begin_eden_cycle(&mut self) {
        self.riptide.scheduler.begin_cycle(
            RiptideCycleKind::Eden,
            self.bytes_since_gc(),
            self.gc_threshold,
        );
    }

    /// 排空 Riptide 脏对象缓冲并无条件展开直接子引用送入 `gray_queue`：
    /// - `RiptideDrainSync::StwNoFence`（STW Minor / STW Full）：**零 `membarrier` IPI**；
    /// - `RiptideDrainSync::ConcurrentHandshake`（并发 Final Mark）：先执行 `membarrier_expedited()`。
    pub(crate) fn riptide_drain_dirty_into_gray_queue(&mut self, sync: RiptideDrainSync) -> usize {
        if sync == RiptideDrainSync::ConcurrentHandshake {
            let _ = membarrier_expedited();
        }
        let mut drained = Vec::new();
        let n = self.riptide.barrier.drain_all_into(|v| drained.push(v));
        if drained.len() > 1 {
            // 原地去重：保证任何大 HashTable / Vector / CharTable 在同一次排空中只展开一次子引用。
            drained.sort_unstable_by_key(|v| v.bits());
            drained.dedup_by_key(|v| v.bits());
        }
        for val in drained {
            if !val.is_heap_object() {
                if matches!(val.gc_kind(), crate::tagged::value::ValueKind::Symbol(_)) {
                    self.gray_queue.push(val);
                }
                continue;
            }
            // 先恢复为 POSSIBLY_BLACK 再展开子引用（Steele 顺序）
            if self.generational.verify {
                self.riptide.verify_drained_dirty.insert(val.bits());
            }
            self.riptide_restore_black_state(val);
            // 也把对象自身推入队列（应对并发根写入的新值或新生灰对象本身尚未打 mark bit）
            self.gray_queue.push(val);
            // 无条件展开直接子引用（突破老年代 black_by_generation 短路）
            if val.is_cons() {
                let ptr = val.gc_cons_ptr();
                // SAFETY: 脏 Cons 尚未被清扫，读取其 car/cdr 合法。
                let (car, cdr) = unsafe { ((*ptr).load_car(), (*ptr).load_cdr()) };
                self.mark_or_push_child(car, "riptide-dirty-car");
                self.mark_or_push_child(cdr, "riptide-dirty-cdr");
            } else if val.is_string() {
                if let Some(ptr) = val.gc_string_ptr() {
                    let ptr = ptr as *const StringObj;
                    // SAFETY: 脏 String 尚未被清扫，遍历其文本属性根合法。
                    unsafe {
                        let intervals = (*ptr).data.intervals();
                        if !intervals.is_empty() {
                            intervals.for_each_root(|root| {
                                self.mark_or_push_child(root, "riptide-dirty-string-interval");
                            });
                        }
                    }
                }
            } else if val.is_veclike() {
                if let Some(ptr) = val.gc_veclike_ptr() {
                    // SAFETY: 脏 VecLike 尚未被清扫，`trace_veclike` 覆盖全部 46 种类型。
                    unsafe {
                        self.trace_veclike(ptr as *mut VecLikeHeader);
                    }
                }
            }
        }
        n
    }

    /// 排空脏对象时把被降灰的父对象恢复为 `POSSIBLY_BLACK`（O(1) 无哈希表查询）。
    #[inline(always)]
    pub(super) fn riptide_restore_black_state(&self, val: TaggedValue) {
        let addr = val.bits() & !crate::tagged::value::TAG_MASK;
        if addr >= self.dump_addr_lo && addr < self.dump_addr_hi && self.owner_is_mapped(val) {
            return;
        }
        if val.is_cons() {
            if let Some((trailer, idx)) = self.old_cons_trailer(val) {
                marker_blacken_before_scan(trailer.riptide_state(idx));
            }
        } else if let Some(heap_addr) = Self::value_heap_addr(val) {
            let header = heap_addr as *const GcHeader;
            // SAFETY: 非映射区非 Cons 脏对象头部有效。
            marker_blacken_before_scan(unsafe { &(*header).riptide_state });
        }
    }

    /// 检查 `owner` 在当前 Riptide 写屏障下是否已处于待重扫脏态（供验证器与单元测试使用）：
    /// - 映射/永久对象查 `mapped_remembered`；
    /// - 自有 Cons 查块尾 `riptide_state == POSSIBLY_GREY` 或并行 `major_cons_writes`；
    /// - 自有非 Cons 堆对象查 `GcHeader::riptide_state == POSSIBLY_GREY` 或 `mapped_remembered`。
    pub(crate) fn riptide_owner_is_dirty(&self, owner: TaggedValue) -> bool {
        if !owner.is_heap_object() {
            return false;
        }
        if self.owner_is_mapped(owner) {
            return self.mapped_remembered.contains(&owner.bits());
        }
        if owner.is_cons() {
            if let Some((trailer, idx)) = self.old_cons_trailer(owner) {
                if trailer.riptide_state(idx).load(Ordering::Relaxed)
                    == crate::tagged::riptide::POSSIBLY_GREY
                {
                    return true;
                }
            }
            return self.mutators().any(|m| {
                m.major_cons_writes
                    .iter()
                    .any(|v| v.bits() == owner.bits())
            });
        }
        if let Some(addr) = Self::value_heap_addr(owner)
            && self.owns_heap_value_object(owner, addr)
        {
            let header = addr as *const GcHeader;
            // SAFETY: 已确认 `owner` 属于本堆存活非 Cons 对象，头部有效。
            return unsafe {
                (*header).riptide_state.load(Ordering::Relaxed)
                    == crate::tagged::riptide::POSSIBLY_GREY
            } || self.mapped_remembered.contains(&owner.bits());
        }
        false
    }

    /// 本轮回收完成，更新调度器存活基线与统计信息。
    pub fn riptide_finish_cycle(&mut self) {
        let slow_hits = self.riptide.barrier.slow_hits();
        let handshakes = handshake_count();
        self.riptide
            .scheduler
            .finish_cycle(self.live_bytes, slow_hits, handshakes);
    }

    // =========================================================================
    // 二、仅并发标记期（Concurrent-Only：后台 Marker 线程存活期间才调用）
    // =========================================================================

    /// [Concurrent-Only] 根槽位（symbol value / function / plist）写入新值时的 Dijkstra 根屏障。
    #[inline]
    pub(crate) fn riptide_note_root_write(&mut self, new_value: TaggedValue) {
        debug_assert!(self.concurrent_mark_running());
        self.riptide.barrier.record_root_new_value(new_value);
    }

    /// [Concurrent-Only] 并发标记期新生 Cons 冷路径：
    /// Region 切出时 `mark_run(..., true)` 已将整段槽位批量置为 `POSSIBLY_BLACK`，
    /// 因此无需访问块尾侧表，只在 `car`/`cdr` 携带需追踪子引用时推入 `RiptideMarkBuffer`。
    #[cold]
    #[inline(never)]
    pub(crate) fn riptide_note_newborn_cons_concurrent(
        &mut self,
        owner: TaggedValue,
        car: TaggedValue,
        cdr: TaggedValue,
    ) {
        if needs_barrier_child(car) || needs_barrier_child(cdr) {
            self.riptide
                .barrier
                .record_dirty_bits_in_mode(owner.bits(), true);
        }
    }

    /// [Concurrent-Only] 安全点热路径快速判断是否可跳过（绿区或黄区冷却期内直接放行）。
    #[inline]
    pub fn riptide_mutator_can_skip_safepoint(&self) -> bool {
        self.riptide.scheduler.mutator_can_skip_safepoint(
            self.bytes_since_gc(),
            self.concurrent_mark_done(),
            self.riptide.barrier.pending_dirty_count(),
        )
    }

    /// [Concurrent-Only] 并发标记安全点执行 `SpaceTimeMutatorScheduler` 三段式调度：
    /// - 绿区：直接 `Continue`；
    /// - 黄区（按 256 KiB Allocation Tax 步长冷却）：执行 `membarrier_expedited()` 握手，
    ///   对脏父对象**先恢复 `POSSIBLY_BLACK`**，再把其直接子节点喂给后台并发 Marker（而非把已标黑的
    ///   父对象直接塞给会跳过已标对象的 SATB 入口）；复杂 VecLike 留到 Final Mark STW 展开；
    /// - 红区 / `mark_done`：保留 `RiptideMarkBuffer` 交由紧随其后的 `reseed_runtime_and_remembered_roots`
    ///   （Final Mark STW）走 `riptide_drain_dirty_into_gray_queue(ConcurrentHandshake)` 完整展开。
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
                let _ = membarrier_expedited();
                let mut dirty_owners = Vec::new();
                let drained = self
                    .riptide
                    .barrier
                    .drain_all_into(|v| dirty_owners.push(v));
                if drained > 0 {
                    let mut children_to_feed = Vec::with_capacity(drained * 2);
                    let mut deferred_complex = Vec::new();
                    for val in dirty_owners {
                        if !val.is_heap_object() {
                            if matches!(val.gc_kind(), crate::tagged::value::ValueKind::Symbol(_)) {
                                children_to_feed.push(val);
                            }
                            continue;
                        }
                        if val.is_cons() {
                            // 先恢复 POSSIBLY_BLACK，确保后续再次写入此 Cons 会重新命中写屏障
                            self.riptide_restore_black_state(val);
                            // 同时喂入 val 本身（兼容并发根写入的新未标 Cons）和其 car/cdr（兼容已标黑父 Cons）
                            children_to_feed.push(val);
                            let ptr = val.gc_cons_ptr();
                            // SAFETY: 当前位于 Mutator 安全点，脏 Cons 存活且无并发修改。
                            let (car, cdr) = unsafe { ((*ptr).load_car(), (*ptr).load_cdr()) };
                            if needs_barrier_child(car) {
                                children_to_feed.push(car);
                            }
                            if needs_barrier_child(cdr) {
                                children_to_feed.push(cdr);
                            }
                        } else if val.is_veclike() {
                            if let Some(ptr) = val.gc_veclike_ptr() {
                                let hdr = ptr as *const VecLikeHeader;
                                // SAFETY: 脏 VecLike 存活，读取 type_tag 安全。
                                if unsafe { (*hdr).type_tag } == VecLikeType::Vector {
                                    self.riptide_restore_black_state(val);
                                    children_to_feed.push(val);
                                    let vec_obj = ptr as *const VectorObj;
                                    // SAFETY: 已确认为 VectorObj。
                                    for elem in unsafe { (*vec_obj).data.iter_atomic() } {
                                        if needs_barrier_child(elem) {
                                            children_to_feed.push(elem);
                                        }
                                    }
                                } else {
                                    // 其余复杂 VecLike（HashTable/CharTable/ByteCode 等）保留到 Final STW 完整 trace_veclike
                                    deferred_complex.push(val.bits());
                                }
                            }
                        } else {
                            // String / Float 等保留到 Final STW 处理（String 可能带 intervals）
                            deferred_complex.push(val.bits());
                        }
                    }
                    for bits in deferred_complex {
                        self.riptide.barrier.record_dirty_bits_in_mode(bits, true);
                    }
                    if !children_to_feed.is_empty() {
                        self.feed_satb_roots(&children_to_feed);
                        self.riptide.scheduler.note_rescan_round();
                        self.riptide
                            .scheduler
                            .note_assist_work(children_to_feed.len().min(budget_objects));
                    }
                }
            }
            ScheduleDecision::FinishStw { forced_by_pressure } => {
                if forced_by_pressure {
                    self.note_must_finish();
                }
                // 不在此处排空到 SATB 队列：紧随其后的 terminate_concurrent_mark ->
                // reseed_runtime_and_remembered_roots 会执行 ConcurrentHandshake 并完整展开所有脏父对象。
            }
        }
        decision
    }
}
