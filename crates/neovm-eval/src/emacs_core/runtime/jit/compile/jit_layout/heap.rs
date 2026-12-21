//! `jit_layout::heap`: the heap object layouts generated code reads and
//! writes in place (p3-0-integration §3.1, §3.2, §3.8; co-owned by P3.2 L1.0
//! and P3.1).
//!
//! * the `GcHeader` byte map, including the sticky collection-observed byte;
//! * the cons-block trailer (the mark bitmap and age bytes after the cells);
//! * a float's value word and slot stride;
//! * the `JitHeapState` words (allocation cursors, barrier window);
//! * the GEN1 card table's published base and index geometry;
//! * the vector-storage probes (`LispValueVec`).
//!
//! The owning modules keep the definitions; this is the JIT's one place to
//! import them from.

use neovm_value::tagged::header::{BoxedVecLikeHeader, GcHeader};
use std::mem::{align_of, offset_of, size_of};

pub(crate) use neovm_value::tagged::gc::{
    CONS_AGE_OFFSET, CONS_BLOCK_BYTES, CONS_BLOCK_CELLS, CONS_MARK_WORDS, CONS_MARKS_OFFSET,
    FLOAT_SLOT_BYTES, HEAP_JIT_BARRIER_LEN, HEAP_JIT_BARRIER_LO, HEAP_JIT_CONS_CUR,
    HEAP_JIT_CONS_LIM, HEAP_JIT_CONS_NEXT_INTERVAL, HEAP_JIT_EXCLUSION_LEN, HEAP_JIT_EXCLUSION_LO,
    HEAP_JIT_FLOAT_CUR, HEAP_JIT_FLOAT_LIM, HEAP_JIT_SINGLE_CONS,
};
/// 空闲区间头中压缩编码词 `(len_bytes << 32 | offset_to_next_i32)` 在 `ConsCell` 中的字节偏移。
pub(crate) const CONS_INTERVAL_HEADER_OFFSET: i32 =
    neovm_value::tagged::header::ConsCell::CDR_OFFSET as i32;
pub(crate) use neovm_value::tagged::header::{
    FLOAT_VALUE_OFFSET, GC_HEADER_COLLECTION_OBSERVED_OFFSET,
};
pub(crate) use neovm_value::tagged::riptide::{GC_HEADER_RIPTIDE_STATE_OFFSET, POSSIBLY_BLACK};

/// 4 字节 `GcHeader` 字节偏移图（JIT 仅直读偏移 0 与偏移 1）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum GcHeaderByte {
    /// Byte 0: Riptide 单字节三态机（White=0 / Grey=1 / Black=2 / PermanentBlack=3）。
    RiptideState = 0,
    /// Byte 1: 粘性集合读取/分类监视标记位。
    CollectionObserved = 1,
    /// Byte 2: 三态并发标记奇偶字节（0=未标，1/2=MarkParity）。
    Marked = 2,
    /// Byte 3: 打包元数据原子字节（kind/gen/boxed/image_resident/remembered/has_props）。
    Meta = 3,
}

impl GcHeaderByte {
    /// The byte's offset within the header.
    #[doc(hidden)]
    pub const fn offset(self) -> usize {
        self as usize
    }
}

/// 残余 Box VecLike 对象头中 `next` 链表指针的字节偏移。
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const BOXED_VECLIKE_NEXT_OFFSET: usize = offset_of!(BoxedVecLikeHeader, next);

const _: () = {
    assert!(size_of::<GcHeader>() == 4);
    assert!(align_of::<GcHeader>() == 1);
    assert!(GC_HEADER_RIPTIDE_STATE_OFFSET == GcHeaderByte::RiptideState.offset());
    assert!(GC_HEADER_COLLECTION_OBSERVED_OFFSET == GcHeaderByte::CollectionObserved.offset());
    assert!(offset_of!(GcHeader, marked) == GcHeaderByte::Marked.offset());
    assert!(GC_HEADER_RIPTIDE_STATE_OFFSET == 0);
    assert!(GC_HEADER_COLLECTION_OBSERVED_OFFSET == 1);
    assert!(size_of::<std::sync::atomic::AtomicU8>() == 1);
    assert!(BOXED_VECLIKE_NEXT_OFFSET == 8);
};

const _: () = {
    // FloatObj 为 16B (align 16)：4B GcHeader + 4B _pad + 8B f64，value 位于偏移 8。
    assert!(FLOAT_VALUE_OFFSET as usize == 8);
    assert!(FLOAT_SLOT_BYTES == 16);
    assert!(FLOAT_SLOT_BYTES >= FLOAT_VALUE_OFFSET as usize + size_of::<f64>());
    // The cons-block trailer: the mark words sit right after the cells,
    // inside the block.
    assert!(CONS_MARKS_OFFSET + CONS_MARK_WORDS * size_of::<usize>() <= CONS_BLOCK_BYTES);
    // ... then the old bitmap and one age byte per cell, which GEN1 stores
    // test.
    assert!(CONS_AGE_OFFSET == CONS_MARKS_OFFSET + 2 * CONS_MARK_WORDS * size_of::<u64>());
    assert!(CONS_AGE_OFFSET + CONS_BLOCK_CELLS <= CONS_BLOCK_BYTES);
    assert!(CONS_BLOCK_BYTES.is_power_of_two());
    assert!(CONS_BLOCK_CELLS > 0);
};

/// `(data pointer, length)` offsets within a `LispValueVec`, shared by its
/// owned and mapped storage (`None` when they differ).
pub(crate) fn value_vec_slice_offsets() -> Option<(usize, usize)> {
    neovm_value::tagged::header::LispValueVec::jit_slice_offsets()
}

/// `(offset, word)` telling a mapped `LispValueVec` from an owned one
/// (`None` when no single word separates them).
pub(crate) fn value_vec_owned_probe() -> Option<(usize, usize)> {
    neovm_value::tagged::header::LispValueVec::jit_owned_probe()
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PlainArrayOffsets {
    pub(crate) type_tag: i32,
    pub(crate) slots: i32,
    pub(crate) length: i32,
    pub(crate) element_shift: i64,
}

const _: () = {
    use neovm_value::tagged::header::{RecordObj, VectorObj};
    assert!(offset_of!(VectorObj, header) == 0);
    assert!(offset_of!(RecordObj, header) == 0);
    assert!(offset_of!(VectorObj, data) == offset_of!(RecordObj, data));
};

/// Checked host-layout composition. LispValueVec's existing two-storage probe
/// compares owned/mapped pointer and length positions. Offsets are relative to
/// the actual VectorObj/RecordObj, whose repr(C) prefix is asserted above.
///
/// Valid storage supports &[TaggedValue]: byte extent <= isize::MAX for both
/// owned Vec and the unsafe mapped-slice contract. Consequently length is
/// <= isize::MAX / sizeof(TaggedValue), strictly within the fixnum domain on
/// this admitted 64-bit one-word layout. Neither a mutable length nor backing
/// pointer is treated as immutable; the emitter reloads them at each access.
pub(crate) fn plain_array_offsets() -> Option<PlainArrayOffsets> {
    use neovm_value::tagged::{
        header::{VecLikeHeader, VectorObj},
        value::TaggedValue,
    };
    if size_of::<usize>() != 8 || size_of::<TaggedValue>() != 8 {
        return None;
    }
    let maximum_length = isize::MAX as usize / size_of::<TaggedValue>();
    if maximum_length > TaggedValue::MOST_POSITIVE_FIXNUM as usize {
        return None;
    }
    let (pointer, length) = value_vec_slice_offsets()?;
    let data = offset_of!(VectorObj, data);
    Some(PlainArrayOffsets {
        type_tag: i32::try_from(offset_of!(VecLikeHeader, type_tag)).ok()?,
        slots: i32::try_from(data.checked_add(pointer)?).ok()?,
        length: i32::try_from(data.checked_add(length)?).ok()?,
        element_shift: i64::from(size_of::<TaggedValue>().trailing_zeros()),
    })
}
