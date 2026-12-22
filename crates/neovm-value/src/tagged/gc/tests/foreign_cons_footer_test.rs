//! Valid foreign cells need no owned-block payload geometry.

use super::*;
use crate::tagged::gc::knobs::set_chunk_map_for_test;
use crate::tagged::mutate::{set_cons_car, set_cons_cdr};
use crate::tagged::value::TAG_MASK;
use std::sync::atomic::Ordering;

// Both live cells lie beyond the owned allocator's payload limit. Reading
// an owned age byte before proving ownership would use an invalid index.
// One cell has only the eight-byte alignment from_cons_ptr promises.
#[repr(C, align(65536))]
struct ForeignFooterConses {
    // 65464 % 24 == 16（仅 8 字节对齐，非 24B cell 对齐），65464 + 24 + 8 = 65496（65496 % 24 == 0，24B cell 对齐）。
    prefix: [u8; CONS_BLOCK_BYTES - 2 * size_of::<ConsCell>() - size_of::<u64>() - 16],
    eight_aligned: ConsCell,
    spacer: u64,
    aligned: ConsCell,
    tail: [u8; 16],
}

impl ForeignFooterConses {
    fn new() -> Box<Self> {
        // 直接堆分配初始化，避免 Windows x64 在栈上对齐 64 KiB 结构体触发 `and rsp, -65536` 越过栈保护页。
        let cell = || ConsCell::new_unattached_for_test(TaggedValue::NIL, TaggedValue::NIL);
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: `layout` 大小非零，分配成功后对每个字段执行完整初始化再转交 `Box::from_raw`。
        unsafe {
            let raw = std::alloc::alloc(layout).cast::<Self>();
            if raw.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            std::ptr::write_bytes(raw.cast::<u8>(), 1, layout.size());
            std::ptr::addr_of_mut!((*raw).eight_aligned).write(cell());
            std::ptr::addr_of_mut!((*raw).spacer).write(0);
            std::ptr::addr_of_mut!((*raw).aligned).write(cell());
            Box::from_raw(raw)
        }
    }

    fn owners(&mut self) -> [TaggedValue; 2] {
        // SAFETY: derive writable raw pointers from this exclusive borrow.
        // The fields stay live and eight-byte aligned for the fixture's
        // lifetime; neither belongs to a GC-owned ConsBlock.
        unsafe {
            [
                TaggedValue::from_cons_ptr(std::ptr::addr_of_mut!(self.eight_aligned).cast_const()),
                TaggedValue::from_cons_ptr(std::ptr::addr_of_mut!(self.aligned).cast_const()),
            ]
        }
    }
}

impl Drop for ForeignFooterConses {
    fn drop(&mut self) {
        // Foreign storage does not run ConsBlock's observation cleanup.
        // Retire only these objects' sticky bits before address reuse.
        for owner in self.owners() {
            let (word, mask) = cons_collection_observed_word(owner.bits());
            if word.fetch_and(!mask, Ordering::Release) & mask != 0 {
                advance_collection_observation_epoch();
            }
        }
    }
}

#[test]
fn generational_slot_barrier_rejects_foreign_footer_cells_before_age_access() {
    assert_eq!(size_of::<ForeignFooterConses>(), CONS_BLOCK_BYTES);
    for chunk_map in [false, true] {
        for closed_region in [false, true] {
            set_chunk_map_for_test(Some(chunk_map));
            let mut heap = Box::new(TaggedHeap::new());
            set_chunk_map_for_test(None);
            // SAFETY: serial fixture heap; the caller holds the only heap view and no
            // collector or compiled leaf runs.
            set_tagged_heap(&mut heap);
            assert_eq!(heap.chunk_map.is_some(), chunk_map);
            let child = heap.alloc_cons(TaggedValue::T, TaggedValue::NIL);
            if closed_region {
                heap.close_alloc_regions();
            }

            let mut cells = ForeignFooterConses::new();
            let owners = cells.owners();
            assert_eq!(
                ((owners[0].bits() & !TAG_MASK) & (CONS_BLOCK_ALIGN - 1)) % size_of::<ConsCell>(),
                16
            );
            assert_eq!(
                ((owners[1].bits() & !TAG_MASK) & (CONS_BLOCK_ALIGN - 1)) % size_of::<ConsCell>(),
                0
            );
            for owner in owners {
                let addr = owner.bits() & !TAG_MASK;
                assert!(addr & (CONS_BLOCK_ALIGN - 1) >= CONS_CELLS_BYTES);
                assert!(!heap.owner_is_mapped(owner));
                assert!(!heap.owner_card_is_dirty_for_test(owner));
                assert!(set_cons_car(owner, child));
                assert!(set_cons_cdr(owner, TaggedValue::T));
                assert_eq!(owner.cons_car(), child);
                assert_eq!(owner.cons_cdr(), TaggedValue::T);
                assert!(!heap.owner_card_is_dirty_for_test(owner));
                assert!(heap.current_mutator_gc().remset.is_empty());
            }
        }
    }
}
