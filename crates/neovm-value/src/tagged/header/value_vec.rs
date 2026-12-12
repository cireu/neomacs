//! 针对 `#[repr(C)] LispValueVec` Owned 底层缓冲的独占原位批量视图。
//!
//! `OwnedValueVec` 始终原位操作堆对象内部的 `(ptr, len, cap)`，不移走底层缓冲，
//! 满足并发标记快照退休后的独占可变视图契约且无需额外 `Drop`。

use super::{AtomicTaggedValue, LispValueVec, TaggedValue};
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};

#[inline(always)]
pub(super) fn into_cells(values: Vec<TaggedValue>) -> Vec<AtomicTaggedValue> {
    let mut values = ManuallyDrop::new(values);
    // SAFETY: 两者具有完全相同的尺寸、对齐且均无 drop glue；
    // `AtomicTaggedValue` 是 `UnsafeCell<TaggedValue>` 的透明包装，所有权已完整移交。
    unsafe { Vec::from_raw_parts(values.as_mut_ptr().cast(), values.len(), values.capacity()) }
}

/// 对已确保为 Owned 状态的 `LispValueVec` 的独占原位批量可变视图。
pub struct OwnedValueVec<'a> {
    destination: &'a mut LispValueVec,
}

impl<'a> OwnedValueVec<'a> {
    #[inline(always)]
    pub(super) fn new(destination: &'a mut LispValueVec) -> Self {
        debug_assert!(destination.is_owned());
        Self { destination }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[TaggedValue] {
        self.destination.as_slice()
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [TaggedValue] {
        self.destination.as_owned_mut_slice()
    }

    #[inline(always)]
    pub fn push(&mut self, value: TaggedValue) {
        self.destination.push_owned(value);
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.destination.clear_owned();
    }

    #[inline(always)]
    pub fn truncate(&mut self, len: usize) {
        self.destination.truncate_owned(len);
    }

    #[inline(always)]
    pub fn replace(&mut self, values: Vec<TaggedValue>) {
        self.destination.replace_owned(values);
    }
}

impl Deref for OwnedValueVec<'_> {
    type Target = [TaggedValue];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for OwnedValueVec<'_> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}
