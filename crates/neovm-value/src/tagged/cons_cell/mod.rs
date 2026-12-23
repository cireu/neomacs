//! Sealed cons-cell storage, non-live GC capabilities, and live write permit.
//!
//! All live cons writes funnel through `permit::store_cons_slot` (the sole
//! legal ancestor-to-child caller of `ConsWord::store_atomic_private` and
//! `ConsCdrWord::store_atomic_private`). Fresh allocation and free-list sweep
//! use distinct crate-internal slot witnesses that cannot accept a live
//! `TaggedValue` or `&ConsCell`.

use super::header::{GcHeader, HeapObjectKind};
use super::value::TaggedValue;
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

pub(crate) mod permit;
pub(crate) mod sink;

/// A cons cell word's cdr/next-free/free-interval union.
#[derive(Clone, Copy)]
#[repr(C)]
pub union ConsCdrOrNext {
    pub cdr: TaggedValue,
    pub(crate) next_free: *mut ConsCell,
    /// 空闲区间链表头（WebKit JSC `FreeCell` 风格）：
    /// - 高 32 位：`len_bytes: u32`（当前连续空闲区间的字节长度，`>= 24` 且为 24 的倍数）；
    /// - 低 32 位：`offset_to_next: i32`（到下一段同块空闲区间头的有符号字节偏移，24 的倍数；`0` 表示尾哨兵）。
    ///
    /// 因偏移量必为 24（8 的倍数）的整数倍（含 `0`），低 3 位恒为 `0b000`（`TAG_SYMBOL`），
    /// 既保证与历史空槽检查兼容，又让 JIT 两级内联分配只需一次 64 位读取即可完成跳转。
    pub(crate) free_interval: u64,
}

/// One cons cell word: an interior-mutable, atomically writable place.
///
/// Write methods are private to `tagged::cons_cell`; all live mutations pass
/// through `permit::store_cons_slot`.
#[repr(transparent)]
pub struct ConsWord(UnsafeCell<TaggedValue>);

impl ConsWord {
    #[inline(always)]
    const fn new(value: TaggedValue) -> Self {
        Self(UnsafeCell::new(value))
    }

    /// Plain owner read.
    ///
    /// Sound while the only concurrent access is the marker's atomic load:
    /// two reads never conflict. A thread that writes this word must also be
    /// the thread that reads it plainly (the single-owner contract).
    #[inline(always)]
    pub fn get(&self) -> TaggedValue {
        // SAFETY: reads through an UnsafeCell are always allowed; the owner
        // contract above bounds concurrent writers.
        unsafe { *self.0.get() }
    }

    /// Atomic (relaxed) read through the interior-mutable cell.
    #[inline(always)]
    pub fn load_relaxed(&self) -> TaggedValue {
        // SAFETY: the cell is live and aligned; `UnsafeCell` supplies interior
        // mutability for atomic loads alongside single-slot atomic stores.
        let word =
            unsafe { AtomicUsize::from_ptr(self.0.get().cast::<usize>()).load(Ordering::Relaxed) };
        unsafe {
            /* SAFETY: value-internal construction from a real Value */
            TaggedValue::from_bits(word)
        }
    }

    /// Atomic (acquire) read for the concurrent marker.
    #[inline]
    pub fn load_atomic(&self) -> TaggedValue {
        // SAFETY: the cell is live and aligned; concurrent access is atomic.
        let word =
            unsafe { AtomicUsize::from_ptr(self.0.get().cast::<usize>()).load(Ordering::Acquire) };
        unsafe {
            /* SAFETY: value-internal construction from a real Value */
            TaggedValue::from_bits(word)
        }
    }

    /// Private atomic (release) store — callable only inside `tagged::cons_cell`.
    #[inline(always)]
    fn store_atomic_private(&self, value: TaggedValue) {
        // SAFETY: the cell is live and aligned, and all concurrent writes use
        // this atomic path. `UnsafeCell` supplies the write permission.
        unsafe {
            AtomicUsize::from_ptr(self.0.get().cast::<usize>())
                .store(value.bits(), Ordering::Release)
        };
    }

    /// Private plain store for unshared/reclaimed cells only.
    #[inline(always)]
    fn set_plain_private(&mut self, value: TaggedValue) {
        *self.0.get_mut() = value;
    }
}

impl std::ops::Deref for ConsWord {
    type Target = TaggedValue;

    #[inline(always)]
    fn deref(&self) -> &TaggedValue {
        // SAFETY: see `ConsWord::get`; the cell is live for `&self`'s lifetime.
        unsafe { &*self.0.get() }
    }
}

impl PartialEq<TaggedValue> for ConsWord {
    #[inline(always)]
    fn eq(&self, other: &TaggedValue) -> bool {
        self.get() == *other
    }
}

impl std::fmt::Debug for ConsWord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.get(), f)
    }
}

/// The cons cell's cdr/next-free union word, sealed like [`ConsWord`].
#[repr(transparent)]
pub struct ConsCdrWord(UnsafeCell<ConsCdrOrNext>);

impl ConsCdrWord {
    #[inline(always)]
    const fn new(cdr: TaggedValue) -> Self {
        Self(UnsafeCell::new(ConsCdrOrNext { cdr }))
    }

    /// Plain owner read of the live `cdr` member.
    #[inline(always)]
    pub fn get(&self) -> TaggedValue {
        // SAFETY: the caller keeps `cdr` the active member; every bit pattern
        // of the union's first word is a valid TaggedValue.
        unsafe { (*self.0.get()).cdr }
    }

    /// Atomic (acquire) read of the cdr word for the concurrent marker.
    #[inline]
    pub fn load_atomic(&self) -> TaggedValue {
        // SAFETY: the cell is live and aligned; concurrent access is atomic.
        let word =
            unsafe { AtomicUsize::from_ptr(self.0.get().cast::<usize>()).load(Ordering::Acquire) };
        unsafe {
            /* SAFETY: value-internal construction from a real Value */
            TaggedValue::from_bits(word)
        }
    }

    /// Private atomic (release) store of the cdr word.
    #[inline(always)]
    fn store_atomic_private(&self, value: TaggedValue) {
        // SAFETY: as `ConsWord::store_atomic_private`.
        unsafe {
            AtomicUsize::from_ptr(self.0.get().cast::<usize>())
                .store(value.bits(), Ordering::Release)
        };
    }

    /// Plain read of the free-list link from a reclaimed cell.
    ///
    /// # Safety
    /// `self` must be a free cons cell, making `next_free` the active member.
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) unsafe fn free_next(&self) -> *mut ConsCell {
        // SAFETY: the caller proves the union holds `next_free`.
        unsafe { (*self.0.get()).next_free }
    }

    /// 读取空闲区间头中的 64 位压缩编码词（`len_bytes << 32 | offset_to_next_i32`）。
    ///
    /// # Safety
    /// `self` 必须是位于空闲区间链表中的区间头格，当前活跃 union 字段为 `free_interval`。
    #[inline(always)]
    pub(crate) unsafe fn free_interval_word(&self) -> u64 {
        // SAFETY: 调用方保证该格为有效空闲区间头。
        unsafe { (*self.0.get()).free_interval }
    }

    /// Private plain overwrite of the whole union word for a reclaimed cell.
    #[inline(always)]
    fn set_plain_private(&mut self, word: ConsCdrOrNext) {
        *self.0.get_mut() = word;
    }
}

impl PartialEq<TaggedValue> for ConsCdrWord {
    #[inline(always)]
    fn eq(&self, other: &TaggedValue) -> bool {
        self.get() == *other
    }
}

impl std::fmt::Debug for ConsCdrWord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.get(), f)
    }
}

/// 24 字节有头 `ConsCell`（`4B GcHeader + 4B aux + 8B car + 8B cdr_or_next`）。
///
/// 与所有堆对象（`StringObj` / `FloatObj` / `VecLikeHeader`）共享统一的偏移 0..4 `GcHeader`
/// （Byte 0 = `riptide_state`, Byte 1 = `watch_mask`），从而消除块尾 `age` 侧表并允许
/// 统一 16-bit 合并写屏障。`car` 与 `cdr_or_next` 保持私有，所有活写操作必须经
/// `tagged::mutate::store_cons_slot`。
#[repr(C)]
pub struct ConsCell {
    /// 统一 4 字节 GC/Watch 对象头（偏移 0..4）。
    pub header: GcHeader,
    /// 4 字节保留辅助槽（Phase 1 保持零初始化）。
    pub aux: AtomicU32,
    car: ConsWord,
    cdr_or_next: ConsCdrWord,
}

static_assertions::assert_eq_size!(ConsCell, [usize; 3]);
static_assertions::assert_eq_align!(ConsCell, usize);
static_assertions::assert_eq_size!(ConsWord, TaggedValue);
static_assertions::assert_eq_align!(ConsWord, TaggedValue);
static_assertions::assert_eq_size!(ConsCdrWord, ConsCdrOrNext);
static_assertions::assert_eq_align!(ConsCdrWord, ConsCdrOrNext);
const _: () = assert!(std::mem::offset_of!(ConsCell, header) == 0);
const _: () = assert!(std::mem::offset_of!(ConsCell, aux) == 4);
const _: () = assert!(std::mem::offset_of!(ConsCell, car) == 8);
const _: () = assert!(std::mem::offset_of!(ConsCell, cdr_or_next) == 16);

/// `ConsCell::aux`（偏移 4..8，位于 `GcHeader::watch_mask` 之外）位定义：
/// - `bit 0`: `CONS_AUX_SLOT_WATCH_INHIBITED`（粘性禁用 Car/Cdr 局部槽位监听）
pub const CONS_AUX_SLOT_WATCH_INHIBITED: u32 = 1 << 0;

impl ConsCell {
    /// Byte offset of `car` within [`ConsCell`] (pinned at 8 for JIT loads).
    pub const CAR_OFFSET: usize = std::mem::offset_of!(ConsCell, car);
    /// Byte offset of `cdr_or_next` within [`ConsCell`] (pinned at 16 for JIT loads).
    pub const CDR_OFFSET: usize = std::mem::offset_of!(ConsCell, cdr_or_next);
    /// 本 ConsCell 是否已因高频无关槽写被粘性禁用局部槽位监听。
    #[inline(always)]
    pub fn is_slot_watch_inhibited(&self) -> bool {
        (self.aux.load(Ordering::Relaxed) & CONS_AUX_SLOT_WATCH_INHIBITED) != 0
    }
    /// 粘性置位 `CONS_AUX_SLOT_WATCH_INHIBITED`（随对象死亡/块复用由 64-bit 头初始化自动归零）。
    #[inline(always)]
    pub fn set_slot_watch_inhibited(&self) {
        self.aux
            .fetch_or(CONS_AUX_SLOT_WATCH_INHIBITED, Ordering::Release);
    }
    /// 新生白 ConsCell 的前 8 字节（`header` + `aux=0`）整字镜像，供 JIT 单条 64-bit store 初始化。
    pub const CONS_WHITE_HEADER_WORD: u64 = u64::from_ne_bytes([
        crate::tagged::riptide::DEFINITELY_WHITE,
        0,
        0,
        HeapObjectKind::Cons as u8,
        0,
        0,
        0,
        0,
    ]);
    /// 并发标记期新生黑 ConsCell 的前 8 字节（`riptide_state=POSSIBLY_BLACK` + `aux=0`）整字镜像。
    pub const CONS_BLACK_HEADER_WORD: u64 = u64::from_ne_bytes([
        crate::tagged::riptide::POSSIBLY_BLACK,
        0,
        0,
        HeapObjectKind::Cons as u8,
        0,
        0,
        0,
        0,
    ]);

    /// Plain owner read of `car`.
    #[inline(always)]
    pub fn car(&self) -> TaggedValue {
        self.car.get()
    }

    /// Atomic (relaxed) read of `car`.
    #[inline(always)]
    pub fn load_car_relaxed(&self) -> TaggedValue {
        self.car.load_relaxed()
    }

    /// Atomic (acquire) read of `car`.
    #[inline]
    pub fn load_car_atomic(&self) -> TaggedValue {
        self.car.load_atomic()
    }

    /// Read the live cons cell's cdr union member.
    ///
    /// # Safety
    /// `self` must represent an allocated cons cell, so `cdr_or_next.cdr` is
    /// the active union field rather than `next_free`.
    #[inline(always)]
    pub unsafe fn cdr(&self) -> TaggedValue {
        self.cdr_or_next.get()
    }

    /// Atomic (acquire) read of `car` — used by GC tracing.
    ///
    /// # Safety
    /// `self` must point to a live cons cell.
    #[inline]
    pub(crate) unsafe fn load_car(&self) -> TaggedValue {
        self.car.load_atomic()
    }

    /// Atomic (acquire) read of `cdr` (the cdr/next-free union word).
    ///
    /// # Safety
    /// `self` must represent a live cons cell, making `cdr` the active union field.
    #[inline]
    pub unsafe fn load_cdr(&self) -> TaggedValue {
        self.cdr_or_next.load_atomic()
    }

    /// Read the free-list link from a reclaimed cons cell.
    ///
    /// # Safety
    /// `self` must be a free cons cell, making `next_free` the active union field.
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) unsafe fn free_next(&self) -> *mut ConsCell {
        unsafe { self.cdr_or_next.free_next() }
    }

    /// 将空闲区间头编码为 64 位压缩字：`((len_bytes as u64) << 32) | (offset_to_next as u32 as u64)`。
    #[inline(always)]
    fn pack_free_interval(head: *const ConsCell, cell_count: usize, next: *mut ConsCell) -> u64 {
        debug_assert!(cell_count >= 1, "空闲区间至少包含 1 个 ConsCell");
        let len_bytes = cell_count
            .checked_mul(std::mem::size_of::<ConsCell>())
            .and_then(|b| u32::try_from(b).ok())
            .expect("空闲区间字节长度超出 64 KiB 块范围");
        let offset_to_next: i32 = if next.is_null() {
            0
        } else {
            let diff = (next as isize) - (head as isize);
            debug_assert!(
                diff != 0 && diff % (std::mem::size_of::<ConsCell>() as isize) == 0,
                "同块空闲区间偏移必须非零且按 ConsCell 对齐: diff={diff}"
            );
            i32::try_from(diff).expect("同块空闲区间偏移超出 i32 范围")
        };
        ((len_bytes as u64) << 32) | (offset_to_next as u32 as u64)
    }

    /// 解码空闲区间头，返回 `(区间字节长度, 下一段空闲区间头指针或 null)`。
    ///
    /// # Safety
    /// `head` 必须指向同块内一个合法且独占持有的空闲区间头格。
    #[inline(always)]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) unsafe fn decode_free_interval(head: *const ConsCell) -> (usize, *mut ConsCell) {
        debug_assert!(!head.is_null());
        // SAFETY: 调用方保证 `head` 为有效区间头。
        let word = unsafe { (*head).cdr_or_next.free_interval_word() };
        let len_bytes = (word >> 32) as usize;
        let off = (word as u32) as i32 as isize;
        let next = if off == 0 {
            std::ptr::null_mut()
        } else {
            // 与 `head` 同属一个 64 KiB `ConsBlock` 的有效指针算术，保留 provenance。
            unsafe { (head as *mut u8).offset(off).cast::<ConsCell>() }
        };
        (len_bytes, next)
    }

    /// 将被回收区间的首格写入空闲区间头（`car = DEAD`，`cdr_or_next = packed_interval`）。
    /// Release 构建下清扫/归还只需写区间首格 16 字节，实现 O(区间数) 写开销。
    #[inline(always)]
    pub(in crate::tagged) fn link_free_interval(
        slot: ReclaimedConsSlot<'_>,
        cell_count: usize,
        next: *mut ConsCell,
    ) {
        let head_ptr = slot.cell as *const ConsCell;
        let packed = Self::pack_free_interval(head_ptr, cell_count, next);
        slot.cell.car.set_plain_private(TaggedValue::DEAD);
        slot.cell
            .cdr_or_next
            .set_plain_private(ConsCdrOrNext { free_interval: packed });
    }

    /// 调试/测试构建下毒化空闲区间内部非首格，使任意越界 UAF 检查依然读到 `car == DEAD` 且 `cdr` 保持 `TAG_SYMBOL` 对齐。
    #[cfg(any(debug_assertions, test, feature = "test-support"))]
    #[inline(always)]
    pub(in crate::tagged) fn poison_reclaimed_cell(slot: ReclaimedConsSlot<'_>) {
        slot.cell.car.set_plain_private(TaggedValue::DEAD);
        slot.cell
            .cdr_or_next
            .set_plain_private(ConsCdrOrNext { free_interval: 0 });
    }

    /// Initialize an unpublished freshly allocated cons cell using Release stores
    /// (preserving `TaggedHeap::alloc_cons` / `list_from_slice` ordering).
    #[inline(always)]
    pub(in crate::tagged) fn init_fresh_release(
        slot: FreshConsSlot<'_>,
        car: TaggedValue,
        cdr: TaggedValue,
        concurrent_black: bool,
    ) -> TaggedValue {
        let cell = slot.ptr;
        // SAFETY: `FreshConsSlot` proves exclusive ownership of an unpublished,
        // live, cell-aligned slot reserved from a cons block.
        unsafe {
            let hdr = GcHeader::new(HeapObjectKind::Cons);
            if concurrent_black {
                hdr.riptide_state
                    .store(crate::tagged::riptide::POSSIBLY_BLACK, Ordering::Relaxed);
            }
            std::ptr::addr_of_mut!((*cell).header).write(hdr);
            std::ptr::addr_of_mut!((*cell).aux).write(AtomicU32::new(0));
            (*cell).car.store_atomic_private(car);
            (*cell).cdr_or_next.store_atomic_private(cdr);
            TaggedValue::from_cons_ptr(cell)
        }
    }

    /// Initialize an unpublished freshly allocated cons cell with a plain
    /// whole-cell write (preserving owner-region bump initialization).
    #[inline(always)]
    pub(in crate::tagged) fn init_fresh_plain(
        slot: FreshConsSlot<'_>,
        car: TaggedValue,
        cdr: TaggedValue,
    ) -> TaggedValue {
        let cell = slot.ptr;
        // SAFETY: `FreshConsSlot` proves exclusive ownership of an unpublished
        // cons cell slot with no concurrent marker reading it.
        unsafe {
            cell.write(ConsCell {
                header: GcHeader::new(HeapObjectKind::Cons),
                aux: AtomicU32::new(0),
                car: ConsWord::new(car),
                cdr_or_next: ConsCdrWord::new(cdr),
            });
            TaggedValue::from_cons_ptr(cell)
        }
    }

    /// Convert a single reclaimed cons cell into a 1-cell free-interval node (GNU `sweep_conses`).
    #[inline(always)]
    pub(in crate::tagged) fn link_free_list(slot: ReclaimedConsSlot<'_>, next: *mut ConsCell) {
        Self::link_free_interval(slot, 1, next);
    }

    /// Test-only constructor for standalone synthetic `ConsCell` fixtures.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    #[inline(always)]
    pub const fn new_unattached_for_test(car: TaggedValue, cdr: TaggedValue) -> Self {
        Self {
            header: GcHeader::new(HeapObjectKind::Cons),
            aux: AtomicU32::new(0),
            car: ConsWord::new(car),
            cdr_or_next: ConsCdrWord::new(cdr),
        }
    }

    /// Test-only plain car overwrite for GC unit tests mutating unattached/reclaimed fixtures.
    #[cfg(any(test, feature = "test-support"))]
    #[inline(always)]
    pub(crate) fn set_car_plain_for_test(&mut self, value: TaggedValue) {
        self.car.set_plain_private(value);
    }

    /// Test-only Release car overwrite for internal GC unit tests.
    #[cfg(any(test, feature = "test-support"))]
    #[inline(always)]
    pub(crate) fn store_car_for_gc_test(&self, value: TaggedValue) {
        self.car.store_atomic_private(value);
    }

    /// Test-only Release cdr overwrite for internal GC unit tests.
    #[cfg(any(test, feature = "test-support"))]
    #[inline(always)]
    pub(crate) fn store_cdr_for_gc_test(&self, value: TaggedValue) {
        self.cdr_or_next.store_atomic_private(value);
    }

    /// Test-only fresh cons initialization for unpublished cons cells carved
    /// directly from a test `OwnerAllocRegion`.
    ///
    /// # Safety
    /// `cell` must point to an aligned, uniquely owned, unpublished cons slot.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    #[inline(always)]
    pub unsafe fn init_fresh_cons_for_test(
        cell: *mut ConsCell,
        car: TaggedValue,
        cdr: TaggedValue,
    ) -> TaggedValue {
        // SAFETY: caller proves `cell` is an unpublished fresh cons slot.
        let slot = unsafe { FreshConsSlot::from_raw(cell) };
        Self::init_fresh_release(slot, car, cdr, false)
    }
}

/// Crate-private GC witness for an unpublished freshly allocated cons slot.
/// Cannot be constructed from a live `TaggedValue` or `&ConsCell`.
pub(in crate::tagged) struct FreshConsSlot<'a> {
    ptr: *mut ConsCell,
    _marker: PhantomData<&'a mut ConsCell>,
}

impl<'a> FreshConsSlot<'a> {
    /// Mint a fresh-initialization capability for an unpublished cons slot.
    ///
    /// # Safety
    /// `ptr` must point to an aligned, uniquely owned, unpublished cons slot
    /// reserved from an allocation region or cons block for the lifetime `'a`.
    #[inline(always)]
    pub(in crate::tagged) unsafe fn from_raw(ptr: *mut ConsCell) -> Self {
        Self {
            ptr,
            _marker: PhantomData,
        }
    }
}

/// Crate-private GC witness for a reclaimed (unreachable) cons cell being
/// linked onto the free list.
pub(in crate::tagged) struct ReclaimedConsSlot<'a> {
    cell: &'a mut ConsCell,
}

impl<'a> ReclaimedConsSlot<'a> {
    /// Mint a free-list capability for a reclaimed cons cell.
    ///
    /// # Safety
    /// `ptr` must point to an aligned cons cell that is no longer reachable as
    /// a live cons, with exclusive mutable access for lifetime `'a`.
    #[inline(always)]
    pub(in crate::tagged) unsafe fn from_raw(ptr: *mut ConsCell) -> Self {
        // SAFETY: caller proves exclusive access to a reclaimed cell.
        Self {
            cell: unsafe { &mut *ptr },
        }
    }
}

#[cfg(test)]
#[path = "tests/permit_and_seal_test.rs"]
mod permit_and_seal_test;
