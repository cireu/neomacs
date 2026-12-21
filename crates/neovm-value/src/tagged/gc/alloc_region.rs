//! Allocation regions: conses and floats are handed out from bump regions —
//! a cursor and a limit per class in `JitHeapState`, shared by the Rust
//! allocator and compiled code — instead of one free-list pop or block bump
//! (and its bookkeeping) per object.
//!
//! **Where a region comes from.** A refill (cold) takes one contiguous run
//! in GNU `Fcons`/`make_float`'s source order: for conses the head of the
//! free list (and every cell after it that is the next address, up to the
//! budget), else the newest block's bump tail, else a fresh block; for
//! floats the first partial page's free-list run, else the newest page's
//! bump tail, else a new page (`ObjectArena::reserve_run`). A float
//! region's slots get their full header at the grant (born at the current
//! parity), so "alloc bit set implies a readable header" holds for every
//! reserved slot, handed out or not.
//!
//! **Allocate-black is a property of the region.** A region granted while
//! the heap allocates black (a deferred sweep or a concurrent mark is in
//! flight) has all its cells pre-marked, so a hand-out never tests the
//! phase. Every assignment to a flag that changes the phase —
//! `mark_parity`, `concurrent_mark_running`, `sweep_in_progress` — is
//! preceded by [`TaggedHeap::close_alloc_regions`], so a region never
//! outlives the phase it was granted in (CONCURRENT_GC.md invariant I1).
//!
//! **Counters are charged once per region.** Granting charges
//! `memory-use-counts`, `allocated_count`, `cons_live_count` and
//! `bytes_since_gc` for the whole run; closing refunds the unused tail. The
//! exact views (`memory_use_counts_snapshot`, `allocated_count()`,
//! `bytes_since_gc_exact`, `total_allocated_bytes`) subtract the open
//! region's unused cells, so Lisp reads exact counts at any moment;
//! `bytes_since_gc()` — the pacing gates — reads the charged value, never
//! below the exact one, and [`TaggedHeap::region_budget`] keeps a grant from
//! charging past the threshold, so a collection comes when it did before
//! (at most one region early, never late).
//!
//! **Collector code never sees an open region** (I2): every collector entry
//! and walker closes them first. An open free-list region whose reserved
//! cells were swept would hand them out twice.

use super::cons_allocator::{ConsCarveAge, ReservedConsIntervals};
use super::*;

const CONS_RECORDING_INACTIVE: usize = 2;
const CONS_RECORDING_MIXED: usize = 4;

#[path = "owner_era_reserve.rs"]
pub(super) mod owner_era_reserve;

/// The most cells one cons region takes (2 KiB).
pub(super) const CONS_REGION_MAX_CELLS: usize = 128;
/// The most slots one float region takes (2 KiB of slots, 1.5 KiB charged:
/// a float is charged `size_of::<FloatObj>()`, 24 bytes).
pub(super) const FLOAT_REGION_MAX_SLOTS: usize = 64;
/// A float slot's stride.
const FLOAT_SLOT: usize = <FloatObj as PagedObject>::SLOT_BYTES;

/// Where the open cons region's cells came from, which decides how its
/// unused tail goes back at close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConsRegionSource {
    /// No region is open.
    Closed,
    /// A run of address-adjacent cells from the head of the free list.
    FreeListRun,
    /// The bump tail of the block at this `cons_blocks` index.
    BlockTail { block: usize },
}

/// Where the open float region's slots came from: which page, and whether
/// its unhanded tail rewinds that page's bump cursor or goes back on its
/// free list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FloatRegionSource {
    Closed,
    Run { page: usize, source: ArenaRunSource },
}

/// The collector color the open region's cells were born with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RegionColor {
    /// Granted while the heap allocates white: cells unmarked.
    White,
    /// Granted while a deferred sweep or a concurrent mark was in flight:
    /// every cell pre-marked, as `alloc_cons` used to mark each one.
    Black,
}

/// The open regions' bookkeeping that only Rust reads. Keep the previous
/// footprint and cache a canonical recorded-block proof with the phase color.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct RegionBook {
    pub(super) cons: ConsRegionSource,
    /// Floats have no color: a slot is born at the current parity, which a
    /// region cannot outlive (it closes before every parity flip).
    pub(super) float: FloatRegionSource,
    /// Successfully recorded canonical block plus color in bit0 and a mixed
    /// old/young classification in bit2. Bit1 means inactive, even for base0.
    /// This is an allocation-epoch certificate, not a second young registry.
    /// Every collector entry closes it before changing ages/counts. Mixed
    /// blocks have an unaligned encoded base, so the store predicate below
    /// remains conservative without another hot-path branch.
    pub(super) cons_block_and_color: usize,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(CONS_BLOCK_ALIGN == 1 << 16);
    assert!(std::mem::size_of::<RegionBook>() == 40);
    assert!(std::mem::align_of::<RegionBook>() == 8);
    assert!(std::mem::offset_of!(RegionBook, cons) == 0);
    assert!(std::mem::offset_of!(RegionBook, float) == 16);
    assert!(std::mem::offset_of!(RegionBook, cons_block_and_color) == 32);
};

impl RegionBook {
    pub(super) const fn new() -> Self {
        Self {
            cons: ConsRegionSource::Closed,
            float: FloatRegionSource::Closed,
            cons_block_and_color: CONS_RECORDING_INACTIVE,
        }
    }

    #[inline(always)]
    pub(super) fn no_old_cons_block_contains(&self, addr: usize) -> bool {
        (addr & !(CONS_BLOCK_ALIGN - 1)) == (self.cons_block_and_color & !1)
    }

    #[inline]
    pub(super) fn cons_color(&self) -> RegionColor {
        if self.cons_block_and_color & 1 == 0 {
            RegionColor::White
        } else {
            RegionColor::Black
        }
    }

    #[inline]
    pub(super) fn set_cons_block_and_color(
        &mut self,
        no_old_block: Option<usize>,
        color: RegionColor,
    ) {
        debug_assert!(no_old_block.is_none_or(|base| base & (CONS_BLOCK_ALIGN - 1) == 0));
        let color_bit = match color {
            RegionColor::White => 0,
            RegionColor::Black => 1,
        };
        self.cons_block_and_color = no_old_block.unwrap_or(CONS_RECORDING_INACTIVE) | color_bit;
    }

    #[inline]
    pub(super) fn clear_cons_block(&mut self) {
        self.cons_block_and_color = (self.cons_block_and_color & 1) | CONS_RECORDING_INACTIVE;
    }

    #[inline]
    fn recorded_cons_age(word: usize, base: usize) -> Option<ConsCarveAge> {
        if word & CONS_RECORDING_INACTIVE != 0 || word & !(CONS_BLOCK_ALIGN - 1) != base {
            return None;
        }
        Some(if word & CONS_RECORDING_MIXED == 0 {
            ConsCarveAge::NoOldOwners
        } else {
            ConsCarveAge::MayHaveOldOwners
        })
    }

    #[inline]
    fn set_cons_recording_and_color(
        &mut self,
        recorded: Option<(usize, ConsCarveAge)>,
        color: RegionColor,
    ) {
        self.set_cons_block_and_color(recorded.map(|(base, _)| base), color);
        if let Some((_, ConsCarveAge::MayHaveOldOwners)) = recorded {
            self.cons_block_and_color |= CONS_RECORDING_MIXED;
        }
    }
}

/// Region refill statistics since the last collection finished, traced
/// under `RUST_LOG=neovm::gc::region=debug` and then reset: how often each
/// source refilled, how long the runs were, how many were short (fewer than
/// 8 cells: a fragmented free list makes nearly every allocation a refill),
/// and how many regions closed with an unused tail.
// Production keeps the historical crate-private surface. The test-support
// dependency build needs a nameable, readable copy for the fence observers,
// so the declaration is cfg-split exactly like the ledgered field pairs.
// Neither arm carries doc metadata: the B3 promotion bijection must not see
// two hidden declarations of one identity, and the plain-pub scan skips the
// test-gated arm.
#[cfg(not(feature = "test-support"))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RegionStats {
    pub(crate) cons_refills: u64,
    pub(crate) cons_cells_granted: u64,
    pub(crate) cons_short_runs: u64,
    pub(crate) cons_from_free_list: u64,
    pub(crate) cons_from_block_tail: u64,
    pub(crate) cons_from_fresh_block: u64,
    pub(crate) cons_tail_closes: u64,
    pub(crate) float_refills: u64,
    pub(crate) float_slots_granted: u64,
    pub(crate) float_short_runs: u64,
    pub(crate) float_tail_closes: u64,
}

#[cfg(feature = "test-support")]
#[derive(Clone, Copy, Debug, Default)]
pub struct RegionStats {
    pub(crate) cons_refills: u64,
    pub(crate) cons_cells_granted: u64,
    pub(crate) cons_short_runs: u64,
    pub(crate) cons_from_free_list: u64,
    pub(crate) cons_from_block_tail: u64,
    pub(crate) cons_from_fresh_block: u64,
    pub(crate) cons_tail_closes: u64,
    pub(crate) float_refills: u64,
    pub(crate) float_slots_granted: u64,
    pub(crate) float_short_runs: u64,
    pub(crate) float_tail_closes: u64,
}

impl TaggedHeap {
    /// A cell for a new cons: first bump inside the active interval `[cons_cur, cons_lim)`,
    /// else hop inline to `cons_next_interval` (same block, across live-cell gaps), else refill.
    /// The only cons source; `alloc_cons` and `list_from_slice` write car
    /// and cdr. Nothing is charged or marked per cell (the region was).
    #[inline(always)]
    pub(super) fn take_cons_cell(&mut self) -> *mut ConsCell {
        if let Some(cur) = self.jit.take_cons_cell() {
            return cur as *mut ConsCell;
        }
        if let Some(cur) = self.take_cons_cell_next_interval() {
            return cur;
        }
        self.refill_cons_region()
    }

    /// 第二级内联分配：当前连续空闲区间耗尽时，若同 region 还挂有下一段空闲区间
    /// （`cons_next_interval != 0`），直接解码跳入下一段区间并切出首格，避免回落 `refill_cons_region`。
    #[inline]
    fn take_cons_cell_next_interval(&mut self) -> Option<*mut ConsCell> {
        let head_addr = self.cons_next_interval.get();
        if head_addr == 0 {
            return None;
        }
        let head = head_addr as *mut ConsCell;
        // SAFETY: `head` 是当前打开的 cons 分配区域独占持有的同块空闲区间头，
        // 在 `close_cons_region` 前始终存活且无并发访问。
        let (len_bytes, next_ptr) = unsafe { ConsCell::decode_free_interval(head) };
        debug_assert!(
            len_bytes >= size_of::<ConsCell>()
                && len_bytes.is_multiple_of(size_of::<ConsCell>())
        );
        // SAFETY: `[head + 16, head + len_bytes)` 为本次独占区间余部。
        unsafe {
            self.jit
                .install_cons_region(head_addr + size_of::<ConsCell>(), head_addr + len_bytes);
        }
        self.cons_next_interval.set(next_ptr as usize);
        Some(head)
    }

    /// The open region is exhausted (or none is open): close it, grant a new
    /// one — charged, pre-marked when the heap allocates black — and hand
    /// out its first cell.
    #[cold]
    #[inline(never)]
    fn refill_cons_region(&mut self) -> *mut ConsCell {
        // Only this non-safepoint refill may carry a certificate over its own
        // close. Collector/admission closes leave no certificate to copy.
        // A reserved run stays registered/retained throughout this extent;
        // other mutators cannot reset canonical logs/ages before stop-all.
        let previous_recording = self.region_book.cons_block_and_color;
        self.close_cons_region();
        let want = self.region_budget(size_of::<ConsCell>(), CONS_REGION_MAX_CELLS);
        let (reserved, source) = self.reserve_cons_run(want);
        let ReservedConsIntervals {
            first,
            first_len,
            next_interval,
            total_cells,
        } = reserved;
        debug_assert!(first_len >= 1 && total_cells >= first_len && total_cells <= want);
        let recorded_block = {
            // All three sources prove retained, registered storage before
            // returning a run. Record it before initializing/publishing cells,
            // unless this same epoch already recorded the identical block.
            let base = ConsBlockBase::of_cell(first);
            let identity = self.heap_identity();
            #[cfg(any(test, feature = "test-support"))]
            let can_cache = !cons_allocator::carve_fault_active();
            #[cfg(not(any(test, feature = "test-support")))]
            let can_cache = true;
            let recorded = match self._satb_layout_reserve.current_young_log_mut() {
                Ok(log) if log.id().heap_identity() != identity => {
                    Err(young_registry::YoungRegistryError::WrongHeap)
                }
                Ok(log) => {
                    // Even a hit must borrow the CURRENT resident, active log
                    // and validate its domain before publishing a grant. The
                    // canonical entry may belong to another mutator's log.
                    if can_cache
                        && let Some(age) =
                            RegionBook::recorded_cons_age(previous_recording, base.addr())
                    {
                        Ok(age)
                    } else {
                        self.cons_allocator.note_carve(base, log)
                    }
                }
                Err(error) => Err(error),
            };
            match recorded {
                // Faults must still exercise the real canonical path on the
                // next grant; SkipCarveRecording is not a successful record.
                Ok(age) => can_cache.then_some((base.addr(), age)),
                Err(error) => {
                    // No cell was initialized, marked, charged or handed out.
                    // SAFETY: reserve_cons_run gave us this entire exclusive,
                    // unmarked/young interval chain in a still-owned registered block.
                    unsafe {
                        self.cons_allocator.return_unused_intervals(
                            first,
                            first_len,
                            next_interval,
                            total_cells,
                        )
                    };
                    panic!("canonical young recording refused an unhanded cons grant: {error:?}");
                }
            }
        };
        let color = if self.allocates_black() {
            let base = ConsBlock::block_base_for_ptr(first);
            let set_riptide_black = self.concurrent_mark_running();
            // SAFETY: `base` is an owned live `ConsBlock` and every reserved interval lies within its payload cells.
            unsafe {
                ConsBlock::mark_run_at(
                    base,
                    ConsBlock::index_of_ptr(first),
                    first_len,
                    true,
                    set_riptide_black,
                );
            }
            if next_interval.is_null() {
                self.note_black_cons_region_start(first);
            } else {
                if set_riptide_black {
                    debug_assert!(self.open_black_cons_intervals.is_empty());
                    self.open_black_cons_intervals.push((
                        first as usize,
                        first as usize + first_len * size_of::<ConsCell>(),
                    ));
                }
                let mut cursor = next_interval;
                while !cursor.is_null() {
                    // SAFETY: `cursor` 为本次独占借出的同块空闲区间头。
                    let (iv_bytes, iv_next) = unsafe { ConsCell::decode_free_interval(cursor) };
                    let iv_len = iv_bytes / size_of::<ConsCell>();
                    unsafe {
                        ConsBlock::mark_run_at(
                            base,
                            ConsBlock::index_of_ptr(cursor),
                            iv_len,
                            true,
                            set_riptide_black,
                        );
                    }
                    if set_riptide_black {
                        self.open_black_cons_intervals
                            .push((cursor as usize, cursor as usize + iv_bytes));
                    }
                    cursor = iv_next;
                }
            }
            RegionColor::Black
        } else {
            RegionColor::White
        };
        self.charge_conses(total_cells);
        self.region_book.cons = source;
        let stats = &mut self.region_stats;
        stats.cons_refills += 1;
        stats.cons_cells_granted += total_cells as u64;
        stats.cons_short_runs += u64::from(total_cells < 8);
        let first_addr = first as usize;
        self.region_book
            .set_cons_recording_and_color(recorded_block, color);
        // SAFETY: `reserve_cons_run` granted `[first, first + first_len)` plus
        // `next_interval` exclusively in a live owned cons block; `first` is handed
        // out now and the remainder is closed via `close_cons_region` before any
        // collector phase change.
        unsafe {
            self.jit.install_cons_region(
                first_addr + size_of::<ConsCell>(),
                first_addr + first_len * size_of::<ConsCell>(),
            );
        }
        self.cons_next_interval.set(next_interval as usize);
        first
    }

    /// One grant of up to `want` (at least one) cells, in GNU `Fcons`'s
    /// source order: one or more free intervals from the head ready block,
    /// else the newest block's bump tail, else a fresh block.
    fn reserve_cons_run(&mut self, want: usize) -> (ReservedConsIntervals, ConsRegionSource) {
        // SAFETY: this heap retains every registered block and owns all
        // allocation regions. Sole access or the admitted-mode mutex reserves
        // an exclusive interval chain for us.
        if let Some(reserved) = unsafe { self.cons_allocator.reserve_intervals(want) } {
            self.region_stats.cons_from_free_list += 1;
            return (reserved, ConsRegionSource::FreeListRun);
        }
        if let Some(block) = self.cons_blocks.len().checked_sub(1)
            && self
                .cons_allocator
                .is_ready(ConsBlockBase::of(&self.cons_blocks[block]))
        {
            let (first, n) = self.cons_blocks[block].reserve_tail(want);
            if n > 0 {
                self.region_stats.cons_from_block_tail += 1;
                // SAFETY: `first` is below the block's cell count.
                let cell = unsafe { self.cons_blocks[block].cells_ptr().add(first) };
                return (
                    ReservedConsIntervals {
                        first: cell,
                        first_len: n,
                        next_interval: std::ptr::null_mut(),
                        total_cells: n,
                    },
                    ConsRegionSource::BlockTail { block },
                );
            }
        }
        self.region_stats.cons_from_fresh_block += 1;
        let (cell, n, source) = self.reserve_cons_run_in_fresh_block(want);
        (
            ReservedConsIntervals {
                first: cell,
                first_len: n,
                next_interval: std::ptr::null_mut(),
                total_cells: n,
            },
            source,
        )
    }

    /// Every block is full and nothing was reclaimed: open a fresh block
    /// (GNU's `cons_block` rollover) and take the run from its start.
    fn reserve_cons_run_in_fresh_block(
        &mut self,
        want: usize,
    ) -> (*mut ConsCell, usize, ConsRegionSource) {
        let mut block = ConsBlock::new();
        let block_base = block.base_addr();
        let (first, n) = block.reserve_tail(want);
        debug_assert!(first == 0 && n >= 1, "a fresh block has room");
        let cell = block.cells_ptr();
        self.cons_allocator.register(&block);
        self.cons_blocks.push(block);
        let block_index = self.cons_blocks.len() - 1;
        self.cons_block_index_by_base
            .insert(block_base, block_index);
        if let Some(map) = self.chunk_map.as_deref() {
            map.set(block_base, ChunkEntry::new(ChunkClass::Cons, block_index));
        }
        (cell, n, ConsRegionSource::BlockTail { block: block_index })
    }

    /// How many objects of `size` bytes the next region may take, at most
    /// `max`: never enough to charge the consing counter past the collection
    /// threshold while the region is open, so the charged counter crosses it
    /// on the same allocation the exact one would. Already over (a
    /// collection pending or inhibited, or a mark running): `max`.
    pub(super) fn region_budget(&self, size: usize, max: usize) -> usize {
        let remaining = self.pacing_budget_remaining();
        if remaining == 0 {
            max
        } else {
            ((remaining - 1) / size).clamp(1, max)
        }
    }

    /// Charge a granted region of `n` conses to every consing counter.
    fn charge_conses(&mut self, n: usize) {
        self.add_memory_use_count(MemoryUseCountSlot::ConsCells, n as u64);
        self.current_mutator_gc_mut().allocated_count += n;
        self.cons_live_count += n;
        self.note_allocation_bytes(n * size_of::<ConsCell>());
    }

    /// Refund `m` never-handed-out conses of a closing region.
    fn refund_conses(&mut self, m: usize) {
        let index = MemoryUseCountSlot::ConsCells.index();
        self.current_mutator_gc_mut().memory_use_counts[index] =
            self.current_mutator_gc().memory_use_counts[index].wrapping_sub(m as u64);
        self.current_mutator_gc_mut().allocated_count -= m;
        self.cons_live_count -= m;
        let refund_bytes = m * size_of::<ConsCell>();
        self.current_mutator_gc_mut().bytes_since_gc -= refund_bytes;
        if let Some(shared) = &self.era_pool_shared {
            shared.refund_unused_region_bytes(refund_bytes, self.gc_threshold);
        }
    }

    /// Cells of the open cons region not handed out yet (0 when closed),
    /// including both the active interval `[cons_cur, cons_lim)` and any
    /// queued intervals in `cons_next_interval`.
    #[inline]
    pub(super) fn open_cons_unused(&self) -> usize {
        let mut unused = (self.jit.cons_lim() - self.jit.cons_cur()) / size_of::<ConsCell>();
        let mut next = self.cons_next_interval.get() as *const ConsCell;
        while !next.is_null() {
            // SAFETY: `next` 指向当前打开 region 独占持有的区间链表头。
            let (len_bytes, after) = unsafe { ConsCell::decode_free_interval(next) };
            unused += len_bytes / size_of::<ConsCell>();
            next = after;
        }
        unused
    }

    /// 检查地址 `addr` 是否落在当前打开 cons region 尚未发出的任何空闲槽位内
    /// （当前活跃区间 `[cons_cur, cons_lim)` 或待跳区间链表 `cons_next_interval`）。
    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn open_cons_contains_unused(&self, addr: usize) -> bool {
        if (self.jit.cons_cur()..self.jit.cons_lim()).contains(&addr) {
            return true;
        }
        let mut next = self.cons_next_interval.get() as *const ConsCell;
        while !next.is_null() {
            // SAFETY: `next` 指向当前打开 region 独占持有的区间链表头。
            let (len_bytes, after) = unsafe { ConsCell::decode_free_interval(next) };
            let start = next as usize;
            if (start..start + len_bytes).contains(&addr) {
                return true;
            }
            next = after;
        }
        false
    }

    /// Slots of the open float region not handed out yet (0 when closed).
    #[inline]
    pub(super) fn open_float_unused(&self) -> usize {
        (self.jit.float_lim() - self.jit.float_cur()) / FLOAT_SLOT
    }

    /// Whether any allocation region is open.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn alloc_regions_open(&self) -> bool {
        self.region_book.cons != ConsRegionSource::Closed
            || self.region_book.float != FloatRegionSource::Closed
    }

    /// Close every open allocation region: refund, un-mark and give back its
    /// unused tail. Called before every change of collector phase and at the
    /// top of every collector walker; cheap when nothing is open.
    #[inline]
    #[doc(hidden)]
    pub fn close_alloc_regions(&mut self) {
        if self.region_book.cons != ConsRegionSource::Closed {
            self.close_cons_region();
        }
        if self.region_book.float != FloatRegionSource::Closed {
            self.close_float_region();
        }
    }

    /// A slot for a new float: the open region's next slot (its header
    /// already written), else a refill.
    #[inline(always)]
    pub(super) fn take_float_slot(&mut self) -> *mut FloatObj {
        if let Some(cur) = self.jit.take_float_slot() {
            return cur as *mut FloatObj;
        }
        self.refill_float_region()
    }

    /// The open float region is exhausted (or none is open): close it,
    /// reserve a new run, write every slot's full header born at the current
    /// parity, charge the run, and hand out its first slot.
    #[cold]
    #[inline(never)]
    fn refill_float_region(&mut self) -> *mut FloatObj {
        self.close_float_region();
        let want = self.region_budget(size_of::<FloatObj>(), FLOAT_REGION_MAX_SLOTS);
        // SAFETY: the loop immediately below writes a full initialized `FloatObj`
        // header and payload into every slot in `0..run.count` before yielding.
        let run = unsafe { self.float_arena.reserve_run(want) };
        debug_assert!(run.count >= 1 && run.count <= want);
        let parity = self.mark_parity;
        let page = &self.float_arena.pages[run.page];
        assert!(
            run.first
                .checked_add(run.count)
                .is_some_and(|end| end <= ObjectPage::<FloatObj>::SLOTS),
            "reserved float run {}..+{} exceeds page SLOTS {}",
            run.first,
            run.count,
            ObjectPage::<FloatObj>::SLOTS
        );
        let first = page.slot_ptr(run.first);
        for i in 0..run.count {
            // SAFETY: `run.first + run.count <= SLOTS` was verified once above,
            // so `first + i * FLOAT_SLOT` stays within the 64KB page storage.
            let slot = unsafe { (first as *mut u8).add(i * FLOAT_SLOT).cast::<FloatObj>() };
            // SAFETY: a reserved slot of an owned page. FULL-HEADER WRITE:
            // never partially reuse prior slot bytes (see `alloc_float`).
            unsafe {
                std::ptr::write(slot, FloatObj::new_marked(0.0, parity));
            }
        }
        self.note_black_float_region_start(first);
        self.charge_floats(run.count);
        self.region_book.float = FloatRegionSource::Run {
            page: run.page,
            source: run.source,
        };
        let stats = &mut self.region_stats;
        stats.float_refills += 1;
        stats.float_slots_granted += run.count as u64;
        stats.float_short_runs += u64::from(run.count < 8);
        let first_addr = first as usize;
        // SAFETY: `float_arena.reserve_run` granted `0..run.count` exclusively
        // and the loop above initialized every slot's full `FloatObj` header;
        // `close_float_region` closes the region before any phase flip or sweep.
        unsafe {
            self.jit
                .install_float_region(first_addr + FLOAT_SLOT, first_addr + run.count * FLOAT_SLOT);
        }
        first
    }

    /// Charge a granted region of `n` floats.
    fn charge_floats(&mut self, n: usize) {
        self.add_memory_use_count(MemoryUseCountSlot::Floats, n as u64);
        self.current_mutator_gc_mut().allocated_count += n;
        self.note_allocation_bytes(n * size_of::<FloatObj>());
    }

    /// Refund `m` never-handed-out floats of a closing region.
    fn refund_floats(&mut self, m: usize) {
        let index = MemoryUseCountSlot::Floats.index();
        self.current_mutator_gc_mut().memory_use_counts[index] =
            self.current_mutator_gc().memory_use_counts[index].wrapping_sub(m as u64);
        self.current_mutator_gc_mut().allocated_count -= m;
        let refund_bytes = m * size_of::<FloatObj>();
        self.current_mutator_gc_mut().bytes_since_gc -= refund_bytes;
        if let Some(shared) = &self.era_pool_shared {
            shared.refund_unused_region_bytes(refund_bytes, self.gc_threshold);
        }
    }

    /// Close the float region: refund its unhanded slots and give them back
    /// to their page (`ObjectArena::give_back_run`).
    #[inline(never)]
    fn close_float_region(&mut self) {
        let book = self.region_book.float;
        let (cur, lim) = self.jit.clear_float_region();
        self.close_black_float_region(cur);
        self.region_book.float = FloatRegionSource::Closed;
        let FloatRegionSource::Run { page, source } = book else {
            debug_assert!(cur == 0 && lim == 0, "a closed region has no cursor");
            return;
        };
        let unused = (lim - cur) / FLOAT_SLOT;
        if unused == 0 {
            return;
        }
        self.region_stats.float_tail_closes += 1;
        self.refund_floats(unused);
        let base = self.float_arena.pages[page].base_addr();
        debug_assert!(cur >= base && lim <= base + OBJECT_PAGE_BYTES);
        let first = (cur - base) / FLOAT_SLOT;
        self.float_arena.give_back_run(page, first, unused, source);
    }

    /// Close the cons region (see [`Self::close_alloc_regions`]). The unused
    /// cells — both the active interval tail `[cur, lim)` and any queued
    /// intervals in `cons_next_interval` — go back where they came from: a
    /// single-interval block tail still ending at `lim` rewinds its bump
    /// cursor (after un-marking); anything else is linked back to that block's
    /// interval free list in O(remaining intervals) without cell-by-cell relinking.
    #[inline(never)]
    fn close_cons_region(&mut self) {
        let source = self.region_book.cons;
        let (cur, lim) = self.jit.clear_cons_region();
        let next_iv_addr = self.cons_next_interval.replace(0);
        if !self.open_black_cons_intervals.is_empty() {
            self.close_black_cons_intervals(cur, next_iv_addr);
        } else {
            self.close_black_cons_region(cur);
        }
        self.region_book.clear_cons_block();
        self.region_book.cons = ConsRegionSource::Closed;
        if source == ConsRegionSource::Closed {
            debug_assert!(
                cur == 0 && lim == 0 && next_iv_addr == 0,
                "a closed region has no cursor or queued interval"
            );
            return;
        }
        debug_assert_eq!(
            self.region_book.cons_color(),
            if self.allocates_black() {
                RegionColor::Black
            } else {
                RegionColor::White
            },
            "a cons region outlived the collector phase it was granted in"
        );
        let tail_unused = (lim - cur) / size_of::<ConsCell>();
        let next_iv_ptr = next_iv_addr as *mut ConsCell;
        let is_black = self.region_book.cons_color() == RegionColor::Black;
        let mut next_unused = 0usize;
        if !next_iv_ptr.is_null() {
            let base = ConsBlock::block_base_for_ptr(next_iv_ptr);
            let mut cursor = next_iv_ptr;
            while !cursor.is_null() {
                // SAFETY: `cursor` 为当前关闭 region 独占持有的剩余未消费区间头。
                let (iv_bytes, iv_next) = unsafe { ConsCell::decode_free_interval(cursor) };
                let iv_len = iv_bytes / size_of::<ConsCell>();
                next_unused += iv_len;
                if is_black {
                    // SAFETY: `base` 为本堆存活 ConsBlock，反标黑未消费区间的 mark/riptide 位。
                    unsafe {
                        ConsBlock::mark_run_at(
                            base,
                            ConsBlock::index_of_ptr(cursor),
                            iv_len,
                            false,
                            false,
                        );
                    }
                }
                cursor = iv_next;
            }
        }
        let total_unused = tail_unused + next_unused;
        if total_unused == 0 {
            return;
        }
        self.region_stats.cons_tail_closes += 1;
        self.refund_conses(total_unused);
        let first = cur as *mut ConsCell;
        if tail_unused > 0 {
            let base = ConsBlock::block_base_for_ptr(first);
            let start = ConsBlock::index_of_ptr(first);
            if is_black {
                // SAFETY: `base` is an owned live `ConsBlock` and the marked slot run lies within its payload cells.
                unsafe { ConsBlock::mark_run_at(base, start, tail_unused, false, false) };
            }
            if next_iv_ptr.is_null()
                && let ConsRegionSource::BlockTail { block } = source
                && let Some(owner) = self.cons_blocks.get_mut(block)
                && owner.base_addr() == base
                && owner.next_index() == start + tail_unused
            {
                owner.rewind_tail(start);
                return;
            }
        }
        // SAFETY: 所有剩余区间均属同一存活已注册块且未发出，mark/age 已清零，
        // 关闭动作先于清扫发生。
        unsafe {
            self.cons_allocator
                .return_unused_intervals(first, tail_unused, next_iv_ptr, total_unused);
        }
    }

    /// Trace and reset the refill statistics (once per finished collection).
    pub(super) fn trace_region_stats(&mut self) {
        let stats = std::mem::take(&mut self.region_stats);
        if stats.cons_refills == 0 && stats.float_refills == 0 {
            return;
        }
        tracing::debug!(
            target: "neovm::gc::region",
            cons_refills = stats.cons_refills,
            cons_mean_run = if stats.cons_refills == 0 {
                0.0
            } else {
                stats.cons_cells_granted as f64 / stats.cons_refills as f64
            },
            cons_short_run_share = if stats.cons_refills == 0 {
                0.0
            } else {
                stats.cons_short_runs as f64 / stats.cons_refills as f64
            },
            cons_from_free_list = stats.cons_from_free_list,
            cons_from_block_tail = stats.cons_from_block_tail,
            cons_from_fresh_block = stats.cons_from_fresh_block,
            cons_tail_closes = stats.cons_tail_closes,
            float_refills = stats.float_refills,
            float_mean_run = if stats.float_refills == 0 {
                0.0
            } else {
                stats.float_slots_granted as f64 / stats.float_refills as f64
            },
            float_short_run_share = if stats.float_refills == 0 {
                0.0
            } else {
                stats.float_short_runs as f64 / stats.float_refills as f64
            },
            float_tail_closes = stats.float_tail_closes,
            "allocation regions since the last collection"
        );
    }

    /// Test hook: flip the deferred-sweep flag the way `incremental_finish`
    /// and `finish_incremental_sweep` do, closing the regions first.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn set_sweep_in_progress_for_test(&mut self, on: bool) {
        self.close_alloc_regions();
        self.sweep_in_progress = on;
    }

    /// Test hook: the open cons region, `(cursor, limit)` (zeros when closed).
    ///
    /// Copied cursors only. The live region catalog stays internal.
    /// TEST-SUPPORT-VIS: eval's admission allocator oracle reads this pair.
    /// No public path returns it. `RunAccess::cons_region_for_test` is a
    /// different owner and a 3-tuple.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_region_for_test(&self) -> (usize, usize) {
        (self.jit.cons_cur(), self.jit.cons_lim())
    }

    /// Test hook: the open cons region's queued next free-interval head (0 when none).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_next_interval_for_test(&self) -> usize {
        self.cons_next_interval.get()
    }

    /// Test hook: the open float region, `(cursor, limit)` (zeros when
    /// closed).
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn float_region_for_test(&self) -> (usize, usize) {
        (self.jit.float_cur(), self.jit.float_lim())
    }

    /// Return the live-cons count, excluding unused cells in an open region.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_live_count_exact(&self) -> usize {
        self.cons_live_count - self.open_cons_unused()
    }
}

#[cfg(test)]
#[path = "tests/cons_region_recording_cache_test.rs"]
mod recording_cache_tests;

/// VIS read rows (lead #1052): the region counters stay private in every
/// arm; these copy getters are the cross-crate test route and the value
/// crate's own unit-test route.
#[cfg(any(test, feature = "test-support"))]
impl RegionStats {
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_refills(&self) -> u64 {
        self.cons_refills
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_cells_granted(&self) -> u64 {
        self.cons_cells_granted
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_short_runs(&self) -> u64 {
        self.cons_short_runs
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_from_free_list(&self) -> u64 {
        self.cons_from_free_list
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_from_block_tail(&self) -> u64 {
        self.cons_from_block_tail
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_from_fresh_block(&self) -> u64 {
        self.cons_from_fresh_block
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn cons_tail_closes(&self) -> u64 {
        self.cons_tail_closes
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn float_refills(&self) -> u64 {
        self.float_refills
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn float_slots_granted(&self) -> u64 {
        self.float_slots_granted
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn float_short_runs(&self) -> u64 {
        self.float_short_runs
    }
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn float_tail_closes(&self) -> u64 {
        self.float_tail_closes
    }
}
