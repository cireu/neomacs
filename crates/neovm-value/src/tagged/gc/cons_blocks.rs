//! The cons block allocator: 64 KB-aligned blocks of ConsCell with packed mark bits, GNU alloc.c's cons_block shape.
//!
//! Moved out of `gc.rs` unchanged; a child module so it keeps the
//! parent's view of its private items (`use super::*`).

use super::*;

/// GNU Emacs keeps conses in fixed-size aligned blocks and derives the owning
/// block/index directly from the cons pointer. Keep the same shape here so
/// mark/ownership checks stay O(1) instead of linearly scanning `cons_blocks`.
pub(super) const CONS_BLOCK_ALIGN: usize = CONS_BLOCK_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ConsBlockCacheEntry {
    pub(super) block_base: usize,
    pub(super) block_index: usize,
}

impl ConsBlockCacheEntry {
    pub(super) fn new(block_base: usize, block_index: usize) -> Self {
        Self {
            block_base,
            block_index,
        }
    }
}

/// A GNU-shaped cons block with cells at the front of a fixed-size aligned
/// storage area, followed by the mark bitmap and the cells' age bytes.
///
/// Both fields are private so safe code in `gc` cannot forge a `ConsBlock`
/// literal with a foreign `storage` pointer or an out-of-bounds `next_index`;
/// `trailer()`, sweeps, and `Drop` rely exclusively on the invariants
/// established by [`Self::new`] and maintained by [`Self::reserve_tail`] and
/// [`Self::rewind_tail`].
pub(super) struct ConsBlock {
    /// Aligned raw storage for cons cells plus `ConsBlockTrailer`.
    /// Allocated by [`Self::new`] via `alloc_zeroed(Self::layout())` and freed
    /// once by [`Drop`].
    storage: *mut u8,
    /// Index of the first never-allocated cell in this block (`<= CONS_BLOCK_SIZE`).
    next_index: u16,
}

impl ConsBlock {
    pub(super) fn layout() -> Layout {
        Layout::from_size_align(CONS_BLOCK_BYTES, CONS_BLOCK_ALIGN).expect("cons block layout")
    }

    /// Allocate a fresh, zero-initialized, `CONS_BLOCK_ALIGN`-aligned cons block.
    ///
    /// Correctness invariants established here and relied upon by `trailer()`,
    /// sweeps, and `Drop`:
    /// - `storage` is a non-null, uniquely owned allocation of `Self::layout()`
    ///   (`CONS_BLOCK_BYTES` bytes, `CONS_BLOCK_ALIGN`-aligned) with cells at
    ///   offset `0..CONS_CELLS_BYTES` and zeroed `ConsBlockTrailer` metadata
    ///   afterward.
    /// - Observation bits for this block's address range are cleared before
    ///   publication so address reuse from a prior foreign cons starts unobserved.
    /// - `next_index` starts at `0` and stays within `0..=CONS_BLOCK_SIZE`
    ///   through `reserve_tail` and `rewind_tail`.
    pub(super) fn new() -> Self {
        let layout = Self::layout();
        // 由 `neovm-valloc` 64 MiB 对齐段统一分配 64 KiB 清零块，彻底摆脱全局分配器 over-aligned 囤积。
        let storage = neovm_valloc::GcBlockHeap::global()
            .alloc_64k_block(
                neovm_valloc::PageOwnerKind::GcCons,
                neovm_valloc::PageMeta::NO_OWNER_INDEX,
                true,
            )
            .unwrap_or_else(|_| alloc::handle_alloc_error(layout))
            .as_ptr();
        // A fresh owned allocation may reuse an address once occupied by a
        // foreign cons; its object lifetime starts with no observation.
        clear_cons_observed_block(storage as usize);
        Self {
            storage,
            next_index: 0,
        }
    }

    /// Index of the first never-allocated cell in this block (`0..=CONS_BLOCK_SIZE`).
    #[inline]
    pub(super) fn next_index(&self) -> usize {
        self.next_index as usize
    }

    #[inline]
    pub(super) fn base_addr(&self) -> usize {
        self.storage as usize
    }

    #[inline]
    pub(super) fn cells_ptr(&self) -> *mut ConsCell {
        self.storage.cast()
    }

    #[inline]
    pub(super) fn trailer(&self) -> &ConsBlockTrailer {
        // SAFETY: the block owns this storage for the duration of the borrow.
        unsafe { ConsBlockTrailer::from_block_base(self.base_addr()) }
    }

    #[inline]
    pub(super) fn block_base_for_ptr(ptr: *const ConsCell) -> usize {
        (ptr as usize) & !(CONS_BLOCK_ALIGN - 1)
    }

    #[inline]
    pub(super) fn ptr_offset(ptr: *const ConsCell) -> usize {
        (ptr as usize).saturating_sub(Self::block_base_for_ptr(ptr))
    }

    #[inline]
    pub(super) fn ptr_is_cell_aligned(ptr: *const ConsCell) -> bool {
        let offset = Self::ptr_offset(ptr);
        offset < CONS_CELLS_BYTES && offset.is_multiple_of(size_of::<ConsCell>())
    }

    #[inline]
    pub(super) fn index_of_ptr(ptr: *const ConsCell) -> usize {
        Self::ptr_offset(ptr) / size_of::<ConsCell>()
    }

    /// The cell at `index` of the block whose storage begins at `base`.
    ///
    /// # Safety
    /// `base` is a live registered block base of this heap era and `index`
    /// is within `[0, CONS_BLOCK_SIZE)`; the caller owns the returned cell
    /// range exclusively.
    #[inline]
    pub(super) unsafe fn cell_ptr_at(base: usize, index: usize) -> *mut ConsCell {
        debug_assert!(index < CONS_BLOCK_SIZE);
        debug_assert!(Self::ptr_is_cell_aligned(
            (base + index * size_of::<ConsCell>()) as *const ConsCell
        ));
        (base + index * size_of::<ConsCell>()) as *mut ConsCell
    }

    #[inline]
    pub(super) fn mark_bit(index: usize) -> ConsMarkBit {
        ConsBlockTrailer::mark_bit(index)
    }

    /// View a mark-bitmap word as an atomic. The cons mark bits are accessed
    /// atomically (relaxed) so a future concurrent GC thread can set them while
    /// the mutator allocate-blacks / reads them without a data race; on x86 a
    /// relaxed atomic load/store is a plain mov, so this is free single-threaded.
    #[inline]
    pub(super) fn mark_word(&self, word_index: usize) -> &AtomicUsize {
        self.trailer().mark_word(word_index)
    }

    #[inline]
    pub(super) fn is_marked_ptr(&self, ptr: *const ConsCell) -> bool {
        self.trailer().is_marked(Self::index_of_ptr(ptr))
    }

    /// Mark the cell at `offset` bytes into this block's cells, reporting
    /// whether the bit was newly set.
    ///
    /// The caller has already decomposed the address, and the test and the set
    /// share one index and one mark word. Going through `is_marked_ptr` and
    /// then `mark_ptr` recomputed the block base, the offset, the cell index
    /// and the bit mask a second time -- on 26.4M marked conses per
    /// rust-lsp-typing capture.
    #[inline]
    /// VIS row: copied age-byte read for the re-homed cons minor-sweep oracle.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn is_old_for_test(&self, index: usize) -> bool {
        self.trailer().is_old(index)
    }

    /// VIS row: age-byte promotion for the re-homed cons minor-sweep oracle.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn set_old_for_test(&self, index: usize) {
        // SAFETY: `index < CONS_BLOCK_SIZE` 由 `set_old_with_cell` 校验。
        unsafe {
            self.trailer()
                .set_old_with_cell(index, Some(self.cells_ptr().add(index)));
        }
    }

    pub(super) fn mark_cell_offset(&mut self, offset: usize) -> bool {
        assert!(
            offset < CONS_CELLS_BYTES && offset.is_multiple_of(size_of::<ConsCell>()),
            "cons block mark_cell_offset {offset} is out of bounds or unaligned (CONS_CELLS_BYTES = {CONS_CELLS_BYTES})"
        );
        self.trailer().mark_cell(offset / size_of::<ConsCell>())
    }

    /// Reserve up to `want` never-used cells from this block's bump cursor
    /// as one run (an allocation region): answers `(first cell index,
    /// count)`, `count == 0` when the block is full. The cursor only: the
    /// allocator writes car and cdr at hand-out, for cells from every source
    /// (GNU's `cons_block_index` bump is likewise just the cursor).
    #[inline]
    pub(super) fn reserve_tail(&mut self, want: usize) -> (usize, usize) {
        let first = self.next_index as usize;
        let n = want.min(CONS_BLOCK_SIZE - first);
        self.next_index = (first + n) as u16;
        (first, n)
    }

    /// Give the tail `[index, next_index)` back to the bump cursor (an
    /// allocation region's unused tail). Its mark bits must already be
    /// clear: bits at or above `next_index` are never set.
    ///
    /// # Panics
    /// Panics if `index > self.next_index` (which would extend past allocated
    /// cells or past `CONS_BLOCK_SIZE`).
    pub(super) fn rewind_tail(&mut self, index: usize) {
        assert!(
            index <= self.next_index as usize,
            "cons block rewind_tail index {index} exceeds next_index {}",
            self.next_index
        );
        self.next_index = index as u16;
    }

    /// Set (`set_mark == true`) or clear the mark bits of cells
    /// `[start, start + n)` of the block whose storage begins at `base`,
    /// a word at a time with the same relaxed atomics the marker uses
    /// (`mark_cell_offset`): an allocation region pre-marked black at grant,
    /// or its unused tail unmarked at close. Needs no `&mut` block, so a
    /// region names its block by address alone.
    /// # Safety
    /// `base` must be a live cons block base and `start + n <= CONS_BLOCK_SIZE`.
    pub(super) unsafe fn mark_run_at(base: usize, start: usize, n: usize, set_mark: bool) {
        // SAFETY: the allocation region names an owned block held live for
        // the duration of its extent. Its tail ranges stay inside the cells.
        unsafe { ConsBlockTrailer::from_block_base(base) }.mark_run(start, n, set_mark);
    }

    /// Clear all mark bits used by this block. Runs stop-the-world (at
    /// `begin_collection`), but stores atomically so the representation stays
    /// consistent with the concurrent reads/writes elsewhere.
    pub(super) fn clear_marks(&mut self) {
        self.trailer()
            .clear_marks_world_stopped(self.next_index as usize);
    }

    /// Count currently-marked (live) cells via mark-bitmap popcount. Bits at or
    /// above `next_index` are never set, so popcounting the used words is exact.
    /// Cheap O(cells/64); used to recompute the live count after an incremental
    /// sweep without a second cell walk.
    pub(super) fn count_marked(&self) -> usize {
        self.trailer().count_marked(self.next_index as usize)
    }

    /// The minor live count includes untraced old cells as well as marked
    /// young cells. Use this for recounts and empty-block decisions.
    pub(super) fn count_live_generational(&self) -> usize {
        self.trailer()
            .count_live_generational(self.next_index as usize)
    }

    /// Promote marked survivors with every mutator stopped, allocation
    /// regions closed and the concurrent marker's exit handshake complete.
    /// The result is the number of cells entering the old generation.
    /// Promotion ORs marks into the old bitmap without clearing mark words.
    /// A block leaving the young set therefore retains marks on now-old cells:
    /// minors ignore those old cells, and majors clear every block's marks.
    /// GEN1 verification checks marked => old in every non-young block.
    pub(super) fn promote_marked_world_stopped(&self) -> usize {
        // SAFETY: STW 晋升边界，本块 `cells_ptr()` 覆盖 `0..next_index`。
        unsafe {
            self.trailer()
                .promote_marked_world_stopped(self.next_index as usize, self.cells_ptr())
        }
    }

    /// 校验本块所有已分配格的内联 `header.riptide_state` 与块尾 `old` 位图完全一致。
    pub(super) fn ages_match_old_bits(&self) -> bool {
        // SAFETY: STW 校验边界，`cells_ptr()` 覆盖 `0..next_index`。
        unsafe {
            self.trailer()
                .ages_match_old_bits(self.next_index as usize, self.cells_ptr())
        }
    }

    /// Full GC 启动前清空本块所有已分配格的内联 `riptide_state`。
    pub(super) fn clear_riptide_states(&self) {
        // SAFETY: STW Full GC 重置边界，`cells_ptr()` 覆盖 `0..next_index`。
        unsafe {
            self.trailer()
                .clear_riptide_states(self.next_index as usize, self.cells_ptr());
        }
    }

    /// 内部通用清扫内核：按 64-bit 位图字扫描 `0..next_index`，将每段连续死槽合并为 1 个
    /// WebKit JSC 风格 `FreeInterval`（升序链接），写开销由 O(死 cell 数) 降为 O(空闲区间数)。
    /// - `GENERATIONAL == true`：活位为 `old | mark`（Minor/分代清扫）；
    /// - `GENERATIONAL == false`：活位为 `mark`（全量清扫）。
    /// - 当 `watch_lot` 非空且存在堆精确监听条目时，顺带摘除死格的 `WatchParkingLot` 条目防 ABA；
    ///   当无堆精确监听时保持零死格访存快路径。
    fn sweep_intervals<const GENERATIONAL: bool>(
        &mut self,
        free_list: &mut *mut ConsCell,
        mut watch_lot: Option<&mut super::watch_lot::WatchParkingLot>,
    ) -> usize {
        let used = self.next_index as usize;
        clear_cons_observed_dead(self.base_addr(), self.trailer(), used, GENERATIONAL);
        if used == 0 {
            return 0;
        }

        let cells_ptr = self.cells_ptr();
        let trailer = self.trailer();
        let word_count = cons_mark_words(used);
        let mut live = 0usize;

        let mut head: *mut ConsCell = std::ptr::null_mut();
        let mut prev_head: *mut ConsCell = std::ptr::null_mut();
        let mut prev_len: usize = 0;

        let mut open_start: usize = 0;
        let mut open_len: usize = 0;

        // 封口一个完整的连续空闲区间 `[seg_start, seg_start + seg_len)` 并接到升序链表尾部。
        let mut flush_interval = |seg_start: usize, seg_len: usize| {
            // SAFETY: `[seg_start, seg_start + seg_len)` 全部是本块已确认死亡且独占的槽位。
            let seg_ptr = unsafe { cells_ptr.add(seg_start) };
            // 仅在存在堆对象精确监听时检查并摘除死格的 `WatchParkingLot` 侧表条目，防地址复用 ABA。
            if let Some(lot) = watch_lot.as_deref_mut()
                && lot.has_heap_entries()
            {
                for offset in 0..seg_len {
                    // SAFETY: 死区间内每个槽位独占归本次清扫所有。
                    let dead_cell = unsafe { seg_ptr.add(offset) };
                    if unsafe { (*dead_cell).header.has_watch_lot() } {
                        lot.forget_unlocked(super::watch_lot::WatchKey::heap_object(
                            dead_cell as usize,
                        ));
                        unsafe {
                            (*dead_cell)
                                .header
                                .watch_mask()
                                .store(0, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
            // 调试/测试构建下毒化区间内部非首格，维持 UAF 检测（Release 构建编译为空操作）。
            #[cfg(any(debug_assertions, test, feature = "test-support"))]
            for offset in 1..seg_len {
                // SAFETY: 区间内死槽位独占归本次清扫所有。
                let inner_slot = unsafe {
                    crate::tagged::cons_cell::ReclaimedConsSlot::from_raw(seg_ptr.add(offset))
                };
                ConsCell::poison_reclaimed_cell(inner_slot);
            }
            if head.is_null() {
                head = seg_ptr;
            } else {
                // 将前一段区间头链接指向当前新区间首格。
                // SAFETY: `prev_head` 为先前已确认的死区间首格。
                let prev_slot =
                    unsafe { crate::tagged::cons_cell::ReclaimedConsSlot::from_raw(prev_head) };
                ConsCell::link_free_interval(prev_slot, prev_len, seg_ptr);
            }
            prev_head = seg_ptr;
            prev_len = seg_len;
        };

        for w in 0..word_count {
            let word_base = w * CONS_MARK_BITS_PER_WORD;
            let valid_bits = (used - word_base).min(CONS_MARK_BITS_PER_WORD);
            let valid_mask: u64 = if valid_bits == 64 {
                u64::MAX
            } else {
                (1u64 << valid_bits) - 1
            };
            let marked = trailer.mark_word(w).load(Ordering::Relaxed) as u64;
            let live_bits = if GENERATIONAL {
                (trailer.old_word(w) | marked) & valid_mask
            } else {
                marked & valid_mask
            };
            live += live_bits.count_ones() as usize;
            let dead_bits = (!live_bits) & valid_mask;

            if dead_bits == 0 {
                // 整 64 格全活：如有未封口死区间，立刻提交。
                if open_len > 0 {
                    flush_interval(open_start, open_len);
                    open_len = 0;
                }
                continue;
            }

            if dead_bits == valid_mask {
                // 整字全死快捷路径：内联头由下次分配覆写，无需触碰死槽，直接向右延伸当前开放区间。
                if open_len > 0 && open_start + open_len == word_base {
                    open_len += valid_bits;
                } else {
                    if open_len > 0 {
                        flush_interval(open_start, open_len);
                    }
                    open_start = word_base;
                    open_len = valid_bits;
                }
                continue;
            }

            // 一般路径：利用硬件 TZCNT/trailing_ones 逐段切出连续死位区间。
            let mut rem = dead_bits;
            while rem != 0 {
                let tz = rem.trailing_zeros() as usize;
                let run_len = (rem >> tz).trailing_ones() as usize;
                let seg_start = word_base + tz;

                if open_len > 0 && open_start + open_len == seg_start {
                    open_len += run_len;
                } else {
                    if open_len > 0 {
                        flush_interval(open_start, open_len);
                    }
                    open_start = seg_start;
                    open_len = run_len;
                }

                if tz + run_len >= 64 {
                    break;
                }
                rem &= !(((1u64 << run_len) - 1) << tz);
            }
        }

        if open_len > 0 {
            flush_interval(open_start, open_len);
        }

        if !prev_head.is_null() {
            // 尾区间连接到调用方传入的既有链表头（通常为 null 尾哨兵）。
            // SAFETY: `prev_head` 为最后一个死区间首格。
            let last_slot =
                unsafe { crate::tagged::cons_cell::ReclaimedConsSlot::from_raw(prev_head) };
            ConsCell::link_free_interval(last_slot, prev_len, *free_list);
            *free_list = head;
        }

        live
    }

    /// A minor may reclaim only an unmarked young cell. Runs on the mutator
    /// with allocation regions closed and no concurrent marker; old cells
    /// stay intact in a minor; major promotion first replaces old with mark.
    pub(super) fn sweep_generational(&mut self, free_list: &mut *mut ConsCell) -> usize {
        self.sweep_intervals::<true>(free_list, None)
    }

    /// 分代清扫并在需要时同步摘除死格的 `WatchParkingLot` 侧表条目。
    pub(super) fn sweep_generational_with_watch_lot(
        &mut self,
        free_list: &mut *mut ConsCell,
        watch_lot: &mut super::watch_lot::WatchParkingLot,
    ) -> usize {
        self.sweep_intervals::<true>(free_list, Some(watch_lot))
    }

    /// Replace old age with current major liveness at the stop-all boundary.
    #[inline]
    pub(super) fn promote_major_world_stopped(&self) -> usize {
        // SAFETY: STW Major 晋升边界，本块 `cells_ptr()` 覆盖 `0..next_index`。
        unsafe {
            self.trailer()
                .promote_major_world_stopped(self.next_index as usize, self.cells_ptr())
        }
    }

    #[inline]
    pub(super) fn count_old(&self) -> usize {
        self.trailer().count_old(self.next_index as usize)
    }

    /// Sweep: thread reclaimed cells into this block's intrusive interval free list and
    /// return the number of live cells in this block.
    pub(super) fn sweep(&mut self, free_list: &mut *mut ConsCell) -> usize {
        self.sweep_intervals::<false>(free_list, None)
    }
}

impl Drop for ConsBlock {
    fn drop(&mut self) {
        clear_cons_observed_block(self.base_addr());
        if let Some(ptr) = std::ptr::NonNull::new(self.storage) {
            // SAFETY: `self.storage` 由 `neovm-valloc` `GcBlockHeap::global()` 分配，
            // 且 `ConsBlock` 仅在无并发标记读者（STW/sweep 释放或堆销毁）时 Drop。
            unsafe { neovm_valloc::GcBlockHeap::global().retire_64k_block_immediate(ptr) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cons_block_constructor_and_tail_invariants() {
        let mut block = ConsBlock::new();
        assert_eq!(block.next_index(), 0);
        assert_eq!(block.base_addr() % CONS_BLOCK_ALIGN, 0);
        assert_eq!(block.cells_ptr() as usize, block.base_addr());
        assert_eq!(block.count_marked(), 0);
        assert_eq!(block.count_old(), 0);

        let (first, count) = block.reserve_tail(4);
        assert_eq!((first, count), (0, 4));
        assert_eq!(block.next_index(), 4);

        block.rewind_tail(2);
        assert_eq!(block.next_index(), 2);

        let (rest_first, rest_count) = block.reserve_tail(CONS_BLOCK_SIZE + 10);
        assert_eq!(rest_first, 2);
        assert_eq!(rest_count, CONS_BLOCK_SIZE - 2);
        assert_eq!(block.next_index(), CONS_BLOCK_SIZE);
        assert_eq!(block.reserve_tail(1), (CONS_BLOCK_SIZE, 0));
    }

    #[test]
    fn cons_block_rejects_oob_mark_cell_offset_and_rewind_tail() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let mut block = ConsBlock::new();
        assert_eq!(block.reserve_tail(2), (0, 2));
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                block.mark_cell_offset(CONS_CELLS_BYTES)
            }))
            .is_err(),
            "mark_cell_offset(CONS_CELLS_BYTES) must panic"
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| block.mark_cell_offset(1))).is_err(),
            "unaligned mark_cell_offset must panic"
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| block.rewind_tail(3))).is_err(),
            "rewind_tail past next_index must panic"
        );
    }
}

/// Opaque test-support wrapper for the relocated cons minor-sweep oracle.
///
/// V1 (thread-safety UI fixture) owns the textual name `ConsBlock`, so the
/// real block type cannot be A-prime widened. The wrapper keeps the block
/// crate-private and exposes the copied reads and fixture drivers the moved
/// oracle needs; every method is a one-line delegate.
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
mod test_support {
    use super::*;

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) struct SweepBlockHarness(ConsBlock);

    impl SweepBlockHarness {
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn new() -> Self {
            Self(ConsBlock::new())
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn base_addr(&self) -> usize {
            self.0.base_addr()
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn cells_ptr(&self) -> *mut ConsCell {
            self.0.cells_ptr()
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn block_base_for_ptr(ptr: *const ConsCell) -> usize {
            ConsBlock::block_base_for_ptr(ptr)
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn index_of_ptr(ptr: *const ConsCell) -> usize {
            ConsBlock::index_of_ptr(ptr)
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn mark_cell_offset(&mut self, offset: usize) -> bool {
            self.0.mark_cell_offset(offset)
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn reserve_tail(&mut self, want: usize) -> (usize, usize) {
            self.0.reserve_tail(want)
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn clear_marks(&mut self) {
            self.0.clear_marks()
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn count_marked(&self) -> usize {
            self.0.count_marked()
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn count_live_generational(&self) -> usize {
            self.0.count_live_generational()
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn promote_marked_world_stopped(&self) -> usize {
            self.0.promote_marked_world_stopped()
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn sweep_generational(&mut self, free_list: &mut *mut ConsCell) -> usize {
            self.0.sweep_generational(free_list)
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn is_old_for_test(&self, index: usize) -> bool {
            self.0.is_old_for_test(index)
        }
        #[cfg_attr(feature = "test-support", visibility::make(pub))]
        pub(crate) fn set_old_for_test(&self, index: usize) {
            self.0.set_old_for_test(index)
        }
    }
}
