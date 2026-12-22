//! 64 KiB `ConsBlock` 布局单一真相源（Choice A：24B 有头 `ConsCell` + 紧凑 `mark`/`old` 双位图）。
//!
//! 随着 `ConsCell` 升级为 24 字节并自带 4B `GcHeader`（Byte 0 = `riptide_state`，Byte 1 = `watch_mask`），
//! 块尾彻底删除原有的逐格 `age` 字节数组与 `SPREAD_AGES` 展开表，仅保留高密度 `mark` 与 `old`
//! 位图（2 bit/cell），每块精确容纳 `CONS_BLOCK_SIZE = 2702` 个 `ConsCell`（`2702 * 24 + 43 * 16 = 65536`）。

use super::{ConsCell, size_of};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[doc(hidden)]
pub const CONS_BLOCK_BYTES: usize = 64 * 1024;
pub(super) const CONS_MARK_BITS_PER_WORD: usize = usize::BITS as usize;

pub(super) const fn cons_mark_words(cells: usize) -> usize {
    cells.div_ceil(CONS_MARK_BITS_PER_WORD)
}

/// 每个位图字覆盖 64 个 `ConsCell`（1 位 `mark` + 1 位 `old`，合 16 字节/64 格）。
const fn cell_count() -> usize {
    let mut cells = CONS_BLOCK_BYTES / size_of::<ConsCell>();
    while cells * size_of::<ConsCell>()
        + cons_mark_words(cells) * (size_of::<AtomicUsize>() + size_of::<AtomicU64>())
        > CONS_BLOCK_BYTES
    {
        cells -= 1;
    }
    cells
}

#[doc(hidden)]
pub const CONS_BLOCK_SIZE: usize = cell_count();
#[doc(hidden)]
pub const CONS_MARK_WORDS: usize = cons_mark_words(CONS_BLOCK_SIZE);
pub(super) const CONS_CELLS_BYTES: usize = CONS_BLOCK_SIZE * size_of::<ConsCell>();
#[doc(hidden)]
pub const CONS_MARKS_OFFSET: usize = CONS_CELLS_BYTES;
pub(super) const CONS_OLD_OFFSET: usize =
    CONS_MARKS_OFFSET + CONS_MARK_WORDS * size_of::<AtomicUsize>();

/// 兼容旧诊断/测试枚举名；运行时老年代状态已收口至 `ConsCell.header.riptide_state` 与 `old` 位图。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[doc(hidden)]
pub enum ConsAge {
    Young = 0,
    Old = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ConsMarkBit {
    pub(super) word_index: usize,
    pub(super) mask: usize,
}

/// 64 KiB `ConsBlock` 尾部的紧凑位图元数据：`mark` 与 `old`（无 `age` 侧表）。
///
/// 收集器仍以 64 格/字的整字位图高速扫描与清扫；每个活 `ConsCell` 的内联 `header`
/// 在 STW 晋升/降级边界与 `old` 位图同步维护，供写屏障零跳跃单指令直读。
#[repr(C)]
pub(super) struct ConsBlockTrailer {
    mark: [AtomicUsize; CONS_MARK_WORDS],
    old: [AtomicU64; CONS_MARK_WORDS],
}

#[allow(dead_code)]
impl ConsBlockTrailer {
    /// 获取已分配自有 `ConsBlock` 的尾部引用（不与 `ConsCell` 区域别名）。
    ///
    /// # Safety
    /// `base` 必须是已分配的 64 KiB 对齐自有 `ConsBlock` 基址，且块在返回引用生命周期内存活。
    #[inline]
    pub(super) unsafe fn from_block_base<'a>(base: usize) -> &'a Self {
        unsafe { &*((base + CONS_MARKS_OFFSET) as *const Self) }
    }

    #[inline(always)]
    fn assert_cell_index(index: usize) {
        assert!(
            index < CONS_BLOCK_SIZE,
            "cons block cell index {index} out of bounds (CONS_BLOCK_SIZE = {CONS_BLOCK_SIZE})"
        );
    }

    #[inline(always)]
    fn assert_cell_count(cells: usize) {
        assert!(
            cells <= CONS_BLOCK_SIZE,
            "cons block cell count {cells} exceeds CONS_BLOCK_SIZE ({CONS_BLOCK_SIZE})"
        );
    }

    #[inline]
    pub(super) fn mark_bit(index: usize) -> ConsMarkBit {
        ConsMarkBit {
            word_index: index / CONS_MARK_BITS_PER_WORD,
            mask: 1usize << (index % CONS_MARK_BITS_PER_WORD),
        }
    }

    #[inline]
    pub(super) fn mark_word(&self, word_index: usize) -> &AtomicUsize {
        &self.mark[word_index]
    }

    #[inline]
    pub(super) fn is_marked(&self, index: usize) -> bool {
        Self::assert_cell_index(index);
        let bit = Self::mark_bit(index);
        (self.mark_word(bit.word_index).load(Ordering::Relaxed) & bit.mask) != 0
    }

    /// Mutator 标记热路径：先读后 RMW。
    #[inline]
    pub(super) fn mark_cell(&self, index: usize) -> bool {
        Self::assert_cell_index(index);
        let bit = Self::mark_bit(index);
        let word = self.mark_word(bit.word_index);
        if word.load(Ordering::Relaxed) & bit.mask != 0 {
            return false;
        }
        word.fetch_or(bit.mask, Ordering::Relaxed);
        true
    }

    /// 并发标记线程认领 `index`：成功置位 `mark` 后顺手将 `(*cell).header.riptide_state` 染黑。
    ///
    /// # Safety
    /// `cell` 必须指向同块内下标为 `index` 的存活 `ConsCell`。
    #[inline]
    pub(super) unsafe fn try_mark_with_cell(&self, index: usize, cell: *const ConsCell) -> bool {
        Self::assert_cell_index(index);
        let bit = Self::mark_bit(index);
        let claimed = (self
            .mark_word(bit.word_index)
            .fetch_or(bit.mask, Ordering::Relaxed)
            & bit.mask)
            == 0;
        if claimed {
            // SAFETY: 调用方保证 `cell` 为本块存活 `ConsCell`。
            crate::tagged::riptide::marker_blacken_before_scan(unsafe {
                &(*cell).header.riptide_state
            });
        }
        claimed
    }

    /// 批量设置或清除 `[start, start + n)` 的 `mark` 位（内联 `ConsCell.header` 由分配时初始化）。
    pub(super) fn mark_run(&self, start: usize, n: usize, set_mark: bool) {
        assert!(
            start <= CONS_BLOCK_SIZE && n <= CONS_BLOCK_SIZE - start,
            "cons block mark_run range {start}..+{n} exceeds CONS_BLOCK_SIZE ({CONS_BLOCK_SIZE})"
        );
        let end = start + n;
        let mut i = start;
        while i < end {
            let bit = i % CONS_MARK_BITS_PER_WORD;
            let span = (CONS_MARK_BITS_PER_WORD - bit).min(end - i);
            let mask = if span == CONS_MARK_BITS_PER_WORD {
                usize::MAX
            } else {
                ((1usize << span) - 1) << bit
            };
            let word = self.mark_word(i / CONS_MARK_BITS_PER_WORD);
            if set_mark {
                word.fetch_or(mask, Ordering::Relaxed);
            } else {
                word.fetch_and(!mask, Ordering::Relaxed);
            }
            i += span;
        }
    }

    pub(super) fn clear_marks_world_stopped(&self, cells: usize) {
        Self::assert_cell_count(cells);
        for w in 0..cons_mark_words(cells) {
            self.mark_word(w).store(0, Ordering::Relaxed);
        }
    }

    pub(super) fn count_marked(&self, cells: usize) -> usize {
        Self::assert_cell_count(cells);
        (0..cons_mark_words(cells))
            .map(|w| self.mark_word(w).load(Ordering::Relaxed).count_ones() as usize)
            .sum()
    }

    #[inline]
    pub(super) fn is_live_generational(&self, index: usize) -> bool {
        Self::assert_cell_index(index);
        let bit = Self::mark_bit(index);
        let live = self.old_word(bit.word_index)
            | self.mark_word(bit.word_index).load(Ordering::Relaxed) as u64;
        live & bit.mask as u64 != 0
    }

    #[inline]
    pub(super) fn is_live_at(&self, index: usize, generational: bool) -> bool {
        if generational {
            self.is_live_generational(index)
        } else {
            self.is_marked(index)
        }
    }

    pub(super) fn count_live_generational(&self, cells: usize) -> usize {
        Self::assert_cell_count(cells);
        (0..cons_mark_words(cells))
            .map(|w| {
                (self.old_word(w) | self.mark_word(w).load(Ordering::Relaxed) as u64).count_ones()
                    as usize
            })
            .sum()
    }

    #[inline]
    fn old_atomic(&self, word_index: usize) -> &AtomicU64 {
        &self.old[word_index]
    }

    #[inline]
    pub(super) fn old_word(&self, word_index: usize) -> u64 {
        self.old_atomic(word_index).load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn is_old(&self, index: usize) -> bool {
        Self::assert_cell_index(index);
        let bit = Self::mark_bit(index);
        self.old_word(bit.word_index) & bit.mask as u64 != 0
    }

    /// 并发 Full/Major GC 启动前将本块已分配范围内所有非永久 Cons 的内联 `riptide_state` 刷白。
    ///
    /// # Safety
    /// `cells_ptr` 必须指向本块起始 `ConsCell` 数组，且覆盖 `0..len`。
    pub(super) unsafe fn clear_riptide_states(&self, len: usize, cells_ptr: *const ConsCell) {
        let bound = len.min(CONS_BLOCK_SIZE);
        for idx in 0..bound {
            // SAFETY: `idx < bound <= CONS_BLOCK_SIZE`，槽位位于本块有效载荷区。
            let hdr = unsafe { &(*cells_ptr.add(idx)).header };
            crate::tagged::riptide::reset_for_full_gc(&hdr.riptide_state);
        }
    }

    /// 仅供测试夹具：同时更新 `old` 位图与内联 `ConsCell.header`。
    ///
    /// # Safety
    /// `cell` 若为 `Some`，须指向下标 `index` 处的 `ConsCell`。
    #[cfg(any(test, feature = "test-support"))]
    pub(super) unsafe fn set_old_with_cell(&self, index: usize, cell: Option<*const ConsCell>) {
        Self::assert_cell_index(index);
        let bit = Self::mark_bit(index);
        self.old_atomic(bit.word_index)
            .fetch_or(bit.mask as u64, Ordering::Relaxed);
        if let Some(cell) = cell {
            unsafe { (*cell).header.promote_cons_old_world_stopped() };
        }
    }

    /// 仅供测试夹具：同时清除 `old` 位图与内联 `ConsCell.header` 的老年代状态。
    #[cfg(any(test, feature = "test-support"))]
    pub(super) unsafe fn clear_old_with_cell(&self, index: usize, cell: Option<*const ConsCell>) {
        Self::assert_cell_index(index);
        let bit = Self::mark_bit(index);
        self.old_atomic(bit.word_index)
            .fetch_and(!(bit.mask as u64), Ordering::Relaxed);
        if let Some(cell) = cell {
            unsafe { (*cell).header.demote_cons_young_world_stopped() };
        }
    }

    /// 校验每个格子的内联 `header.riptide_state` 与块尾 `old` 位图严格一致（GEN1 verify）。
    ///
    /// # Safety
    /// `cells_ptr` 必须指向本块起始 `ConsCell` 数组，且覆盖 `0..cells`。
    pub(super) unsafe fn ages_match_old_bits(
        &self,
        cells: usize,
        cells_ptr: *const ConsCell,
    ) -> bool {
        Self::assert_cell_count(cells);
        for idx in 0..cells {
            let is_old = self.is_old(idx);
            // SAFETY: `idx < cells <= CONS_BLOCK_SIZE`，属于本块已分配槽位。
            let hdr = unsafe { &(*cells_ptr.add(idx)).header };
            let state = hdr.riptide_state.load(Ordering::Relaxed);
            if is_old {
                if state != crate::tagged::riptide::POSSIBLY_BLACK {
                    return false;
                }
            } else if state != crate::tagged::riptide::DEFINITELY_WHITE {
                return false;
            }
        }
        // `cells..CONS_BLOCK_SIZE` 从未分配过，`old` 位必须全为 0。
        for idx in cells..CONS_BLOCK_SIZE {
            if self.is_old(idx) {
                return false;
            }
        }
        true
    }

    /// STW Minor 晋升：将本周期新存活的年轻 Cons 并入 `old` 位图，并同步染黑其内联 `header`。
    ///
    /// # Safety
    /// 须在 STW 且关闭分配 Region、无并发 Marker 时调用；`cells_ptr` 覆盖 `0..cells`。
    #[cold]
    #[inline(never)]
    pub(super) unsafe fn promote_marked_world_stopped(
        &self,
        cells: usize,
        cells_ptr: *const ConsCell,
    ) -> usize {
        Self::assert_cell_count(cells);
        let mut promoted = 0usize;
        for w in 0..cons_mark_words(cells) {
            let marked = self.mark_word(w).load(Ordering::Relaxed) as u64;
            let previous_old = self.old_word(w);
            let newly_old = marked & !previous_old;
            if newly_old == 0 {
                continue;
            }
            promoted += newly_old.count_ones() as usize;
            let old = previous_old | marked;
            self.old_atomic(w).store(old, Ordering::Relaxed);
            #[cfg(any(test, feature = "test-support"))]
            if mirror_fault::is(mirror_fault::MirrorFault::SkipPromotionLanes) {
                continue;
            }
            let word_base = w * CONS_MARK_BITS_PER_WORD;
            let mut rem = newly_old;
            while rem != 0 {
                let b = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let idx = word_base + b;
                debug_assert!(idx < cells);
                // SAFETY: `idx < cells` 属于本次新晋升的存活 `ConsCell`。
                unsafe { (*cells_ptr.add(idx)).header.promote_cons_old_world_stopped() };
            }
        }
        promoted
    }

    /// STW Major 晋升：用本周期全量 `mark` 位图替换 `old` 位图，并同步所有存活格（置黑）
    /// 与刚死亡老年代格（清白降回 Young）的内联 `header`。
    ///
    /// # Safety
    /// 须在 STW 且关闭分配 Region、无并发 Marker 时调用；`cells_ptr` 覆盖 `0..cells`。
    #[cold]
    #[inline(never)]
    pub(super) unsafe fn promote_major_world_stopped(
        &self,
        cells: usize,
        cells_ptr: *const ConsCell,
    ) -> usize {
        Self::assert_cell_count(cells);
        let mut promoted = 0usize;
        #[cfg(any(test, feature = "test-support"))]
        let skip_clear = mirror_fault::is(mirror_fault::MirrorFault::SkipMajorClear);
        #[cfg(not(any(test, feature = "test-support")))]
        let skip_clear = false;

        for w in 0..cons_mark_words(cells) {
            let marked = self.mark_word(w).load(Ordering::Relaxed) as u64;
            let previous_old = self.old_word(w);
            promoted += (marked & !previous_old).count_ones() as usize;
            if marked != previous_old {
                self.old_atomic(w).store(marked, Ordering::Relaxed);
            }
            let word_base = w * CONS_MARK_BITS_PER_WORD;
            // 1. 存活格全部补齐老年代与 POSSIBLY_BLACK（应对并发 Major 启动时的全堆刷白）。
            let mut live_rem = marked;
            while live_rem != 0 {
                let b = live_rem.trailing_zeros() as usize;
                live_rem &= live_rem - 1;
                let idx = word_base + b;
                if idx < cells {
                    // SAFETY: `idx < cells` 为本周期存活 `ConsCell`。
                    unsafe { (*cells_ptr.add(idx)).header.promote_cons_old_world_stopped() };
                }
            }
            // 2. 死亡的老年代格清零为 DEFINITELY_WHITE（保留 watch_mask 待 sweep 清理侧表）。
            if !skip_clear {
                let mut died_rem = previous_old & !marked;
                while died_rem != 0 {
                    let b = died_rem.trailing_zeros() as usize;
                    died_rem &= died_rem - 1;
                    let idx = word_base + b;
                    if idx < cells {
                        // SAFETY: `idx < cells` 为刚死亡老年代 `ConsCell`。
                        unsafe { (*cells_ptr.add(idx)).header.demote_cons_young_world_stopped() };
                    }
                }
            }
        }
        promoted
    }

    pub(super) fn count_old(&self, cells: usize) -> usize {
        Self::assert_cell_count(cells);
        (0..cons_mark_words(cells))
            .map(|w| self.old_word(w).count_ones() as usize)
            .sum()
    }

    /// Diagnostic live-word view; all generation arithmetic stays here.
    pub(super) fn live_word(&self, word: usize, minor: bool) -> usize {
        let marked = self.mark_word(word).load(Ordering::Relaxed);
        if minor {
            marked | self.old_word(word) as usize
        } else {
            marked
        }
    }
}

/// 测试故障注入：让晋升路径故意跳过内联头镜像写入，以验证 GEN1 校验器能捕获漏写。
#[cfg(any(test, feature = "test-support"))]
pub(super) mod mirror_fault {
    use std::cell::Cell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub(crate) enum MirrorFault {
        None = 0,
        /// Minor 晋升只更新 `old` 位图，不更新内联头 `riptide_state`。
        SkipPromotionLanes = 1,
        /// Major 晋升保留死亡老年代格的内联头 `riptide_state`。
        SkipMajorClear = 2,
    }

    thread_local! {
        static FAULT: Cell<MirrorFault> = const { Cell::new(MirrorFault::None) };
    }

    pub(crate) fn set(fault: MirrorFault) {
        FAULT.with(|current| current.set(fault));
    }

    pub(super) fn is(fault: MirrorFault) -> bool {
        FAULT.with(Cell::get) == fault
    }
}

const _: () = {
    assert!(usize::BITS == u64::BITS);
    assert!(size_of::<ConsCell>() == 24);
    assert!(CONS_BLOCK_SIZE == 2702);
    assert!(CONS_MARK_WORDS == 43);
    assert!(CONS_CELLS_BYTES + size_of::<ConsBlockTrailer>() == CONS_BLOCK_BYTES);
    assert!(CONS_OLD_OFFSET == CONS_CELLS_BYTES + std::mem::offset_of!(ConsBlockTrailer, old));
};

#[cfg(test)]
#[path = "tests/cons_trailer_test.rs"]
mod cons_trailer_tests;
