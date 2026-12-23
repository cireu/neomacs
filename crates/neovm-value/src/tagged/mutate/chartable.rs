//! Fixed-shape char-table writes. A capability exposes stores, never writable
//! slots or a growable backing. The marker captures backings at the stopped
//! start handshake, so pdump copy-on-write changes only mutator-local metadata.

use std::marker::PhantomData;
use std::ptr::NonNull;

use super::{LispCollectionRevision, note_heap_write_gc_only};
use crate::tagged::gc::{
    CharTableSlot, HeapWriteKind, WatchSlotId, fire_heap_mask_watch_if_needed, range_mask_u64,
};
use crate::tagged::header::{
    AtomicTaggedValue, CharTableObj, GcHeader, LispValueVec, SubCharTableObj,
};
use crate::tagged::value::TaggedValue;

/// The sole slot-store seam. Its constructor is private to the barriered
/// capability constructors below; there is no unbarriered public writer.
#[derive(Debug)]
struct SlotWrite;

impl SlotWrite {
    /// # Safety
    /// `slot` is a live aligned writable word, retained until marker join.
    /// The capability's pre-write barrier has run, with no intervening safe
    /// point. Concurrent marker access uses Acquire atomic loads.
    #[inline(always)]
    unsafe fn publish(&self, slot: *const AtomicTaggedValue, value: TaggedValue) {
        // SAFETY: the capability retains actual cell storage and its barrier.
        // Release also publishes the new pointee's constructor to marker loads.
        unsafe { &*slot }.store_atomic(value);
    }

    #[inline(always)]
    fn backing_slot(&self, backing: &mut LispValueVec, index: usize, value: TaggedValue) -> bool {
        // Fixed-shape writes retain captured owned cells; only immutable
        // mapped storage is copied. Never create an exclusive bulk view here.
        if index < backing.len() {
            backing.store_atomic(index, value);
            true
        } else {
            false
        }
    }
}

/// Barriered, thread-confined writes to a char-table's fixed shape. No method
/// exposes a mutable object, mutable slot, or growable extra-slot vector.
///
/// 在写闭包期间累计 64-bit `dirty_mask`，并于 `Drop`（写后）统一执行 1 次精确掩码 Watch 唤醒，
/// 既保证并发零 Lost Wakeup，又把多次槽写折叠为单次桶锁操作。
#[derive(Debug)]
pub struct CharTableWrite<'a> {
    object: NonNull<CharTableObj>,
    owner_addr: usize,
    dirty_mask: u64,
    slots: SlotWrite,
    _loan: PhantomData<&'a mut CharTableObj>,
}
static_assertions::assert_not_impl_any!(CharTableWrite<'static>: Send, Sync, Clone, Copy);

impl Drop for CharTableWrite<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.dirty_mask != 0 {
            // SAFETY: `self.owner_addr` 由外层 `HeapMutClosureGuard` 保证存活且偏移 0 为 `GcHeader`。
            fire_heap_mask_watch_if_needed(
                self.owner_addr,
                unsafe { &*(self.owner_addr as *const GcHeader) },
                self.dirty_mask,
            );
        }
    }
}

impl CharTableWrite<'_> {
    #[inline(always)]
    pub fn set_default(&mut self, value: TaggedValue) {
        // SAFETY: the capability retains the validated table and its barrier.
        unsafe {
            self.slots.publish(
                std::ptr::addr_of_mut!((*self.object.as_ptr()).defalt),
                value,
            )
        };
        self.dirty_mask |= CharTableSlot::Default.bit_mask();
    }

    #[inline(always)]
    pub fn set_parent(&mut self, value: TaggedValue) {
        // SAFETY: the capability retains the validated table and its barrier.
        unsafe {
            self.slots.publish(
                std::ptr::addr_of_mut!((*self.object.as_ptr()).parent),
                value,
            )
        };
        self.dirty_mask |= CharTableSlot::Parent.bit_mask();
    }

    #[inline(always)]
    pub fn set_purpose(&mut self, value: TaggedValue) {
        // SAFETY: the capability retains the validated table and its barrier.
        unsafe {
            self.slots.publish(
                std::ptr::addr_of_mut!((*self.object.as_ptr()).purpose),
                value,
            )
        };
        self.dirty_mask |= CharTableSlot::Purpose.bit_mask();
    }

    #[inline(always)]
    pub fn set_ascii(&mut self, value: TaggedValue) {
        // SAFETY: the capability retains the validated table and its barrier.
        unsafe {
            self.slots
                .publish(std::ptr::addr_of_mut!((*self.object.as_ptr()).ascii), value)
        };
        self.dirty_mask |= CharTableSlot::Ascii.bit_mask();
    }

    #[inline(always)]
    pub fn set_contents(&mut self, index: usize, value: TaggedValue) {
        if index < crate::tagged::header::CHAR_TABLE_TOP_SLOTS {
            // SAFETY: the bounds check selects a live fixed inline slot;
            // the capability retains the table and its pre-write barrier.
            unsafe {
                self.slots.publish(
                    std::ptr::addr_of_mut!((*self.object.as_ptr()).contents)
                        .cast::<AtomicTaggedValue>()
                        .add(index),
                    value,
                )
            };
            self.dirty_mask |= CharTableSlot::Content(index as u8).bit_mask();
        }
    }

    #[inline]
    pub fn fill_contents(&mut self, value: TaggedValue) {
        for index in 0..crate::tagged::header::CHAR_TABLE_TOP_SLOTS {
            unsafe {
                self.slots.publish(
                    std::ptr::addr_of_mut!((*self.object.as_ptr()).contents)
                        .cast::<AtomicTaggedValue>()
                        .add(index),
                    value,
                )
            };
        }
        self.dirty_mask |= CharTableSlot::ALL_CONTENTS_MASK;
    }

    #[inline(always)]
    pub fn set_extra(&mut self, index: usize, value: TaggedValue) {
        // SAFETY: only the mutator accesses backing metadata; the marker
        // reads its start snapshot. The capability forbids backing growth.
        let backing = unsafe { &mut (*self.object.as_ptr()).extras };
        if self.slots.backing_slot(backing, index, value) {
            self.dirty_mask |=
                CharTableSlot::Extra(index.min(u16::MAX as usize) as u16).bit_mask();
        }
    }

    pub fn copy_contents(
        &mut self,
        values: &[TaggedValue; crate::tagged::header::CHAR_TABLE_TOP_SLOTS],
    ) {
        for (index, &value) in values.iter().enumerate() {
            unsafe {
                self.slots.publish(
                    std::ptr::addr_of_mut!((*self.object.as_ptr()).contents)
                        .cast::<AtomicTaggedValue>()
                        .add(index),
                    value,
                )
            };
        }
        self.dirty_mask |= CharTableSlot::ALL_CONTENTS_MASK;
    }

    pub fn copy_extras(&mut self, values: &[TaggedValue]) {
        for (index, &value) in values.iter().enumerate() {
            self.set_extra(index, value);
        }
    }
}

/// Barriered writes to an interior node. Depth, minimum character and slot
/// count are construction-time metadata, inaccessible to this capability.
///
/// 在写闭包期间累计 64-bit `dirty_mask`，并于 `Drop`（写后）统一执行 1 次精确掩码 Watch 唤醒。
#[derive(Debug)]
pub struct SubCharTableWrite<'a> {
    object: NonNull<SubCharTableObj>,
    owner_addr: usize,
    dirty_mask: u64,
    slots: SlotWrite,
    _loan: PhantomData<&'a mut SubCharTableObj>,
}
static_assertions::assert_not_impl_any!(SubCharTableWrite<'static>: Send, Sync, Clone, Copy);

impl Drop for SubCharTableWrite<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.dirty_mask != 0 {
            // SAFETY: `self.owner_addr` 由外层 `HeapMutClosureGuard` 保证存活且偏移 0 为 `GcHeader`。
            fire_heap_mask_watch_if_needed(
                self.owner_addr,
                unsafe { &*(self.owner_addr as *const GcHeader) },
                self.dirty_mask,
            );
        }
    }
}

impl SubCharTableWrite<'_> {
    #[inline(always)]
    pub fn set_contents(&mut self, index: usize, value: TaggedValue) {
        // SAFETY: backing metadata is mutator-only, and this capability
        // permits only in-place stores (or the immutable pdump COW copy).
        let backing = unsafe { &mut (*self.object.as_ptr()).contents };
        if self.slots.backing_slot(backing, index, value) {
            self.dirty_mask |= WatchSlotId(index as u64).bit_mask();
        }
    }

    /// 连续闭区间 `[start..=end_inclusive]` 批量写：一次能力合并为 1 条 `range_mask_u64` 掩码唤醒。
    #[inline]
    pub fn fill_range(&mut self, start: usize, end_inclusive: usize, value: TaggedValue) {
        let backing = unsafe { &mut (*self.object.as_ptr()).contents };
        let len = backing.len();
        if start >= len || start > end_inclusive {
            return;
        }
        let end = end_inclusive.min(len - 1);
        for index in start..=end {
            backing.store_atomic(index, value);
        }
        self.dirty_mask |= range_mask_u64(start as u64, end as u64);
    }

    pub fn copy_contents(&mut self, values: &[TaggedValue]) {
        for (index, &value) in values.iter().enumerate() {
            self.set_contents(index, value);
        }
    }
}

#[inline]
pub(crate) fn with_char_table_write<R>(
    value: TaggedValue,
    f: impl FnOnce(&mut CharTableWrite<'_>) -> R,
) -> Option<R> {
    if !value.is_veclike() {
        return None;
    }
    let raw = (value.bits() & !crate::tagged::value::TAG_MASK) as usize;
    let _guard = super::HeapMutClosureGuard::enter_object(raw);
    // SAFETY: `is_veclike()` proved `raw` is a live veclike header and `_guard` excludes re-entry.
    if unsafe { super::checked_veclike_type_under_guard(raw) }
        != crate::tagged::header::VecLikeType::CharTable
    {
        return None;
    }
    LispCollectionRevision::changed(value);
    let object = NonNull::new(value.as_veclike_ptr()?.cast_mut().cast::<CharTableObj>())?;
    note_heap_write_gc_only(value, HeapWriteKind::CharTableData);
    let mut writer = CharTableWrite {
        object,
        owner_addr: raw,
        dirty_mask: 0,
        slots: SlotWrite,
        _loan: PhantomData,
    };
    let result = f(&mut writer);
    drop(writer);
    Some(result)
}

#[inline]
pub(crate) fn with_sub_char_table_write<R>(
    value: TaggedValue,
    f: impl FnOnce(&mut SubCharTableWrite<'_>) -> R,
) -> Option<R> {
    if !value.is_veclike() {
        return None;
    }
    let raw = (value.bits() & !crate::tagged::value::TAG_MASK) as usize;
    let _guard = super::HeapMutClosureGuard::enter_object(raw);
    // SAFETY: `is_veclike()` proved `raw` is a live veclike header and `_guard` excludes re-entry.
    if unsafe { super::checked_veclike_type_under_guard(raw) }
        != crate::tagged::header::VecLikeType::SubCharTable
    {
        return None;
    }
    LispCollectionRevision::changed(value);
    let object = NonNull::new(value.as_veclike_ptr()?.cast_mut().cast::<SubCharTableObj>())?;
    note_heap_write_gc_only(value, HeapWriteKind::SubCharTableData);
    let mut writer = SubCharTableWrite {
        object,
        owner_addr: raw,
        dirty_mask: 0,
        slots: SlotWrite,
        _loan: PhantomData,
    };
    let result = f(&mut writer);
    drop(writer);
    Some(result)
}
