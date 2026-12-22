//! Unit tests for `store_cons_slot`, per-heap `verify_cons_affinity`, and
//! unified `WatchParkingLot` / `DomainWatchEpochs` cons-write wakeup.

use super::permit::{ConsWriteError, store_cons_slot};
use super::sink::{ConsAffinityError, ConsSlot};
use crate::tagged::gc::{
    TaggedHeap, WatchSignal, clear_tagged_heap_if_installed, set_tagged_heap, with_store_state,
};
use crate::tagged::header::WATCH_FACE;
use crate::tagged::value::TaggedValue;

#[test]
fn store_cons_slot_rejects_non_cons_and_mutates_car_and_cdr() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    let cell = heap.alloc_cons(TaggedValue::fixnum(1), TaggedValue::fixnum(2));

    with_store_state(|store| {
        assert_eq!(
            store_cons_slot(
                store,
                TaggedValue::fixnum(7),
                ConsSlot::Car,
                TaggedValue::NIL
            ),
            Err(ConsWriteError::NotACons)
        );
        assert_eq!(
            store_cons_slot(store, cell, ConsSlot::Car, TaggedValue::fixnum(10)),
            Ok(())
        );
        assert_eq!(
            store_cons_slot(store, cell, ConsSlot::Cdr, TaggedValue::fixnum(20)),
            Ok(())
        );
    });
    assert_eq!(cell.cons_car(), TaggedValue::fixnum(10));
    assert_eq!(cell.cons_cdr(), TaggedValue::fixnum(20));

    unsafe { clear_tagged_heap_if_installed(&heap) };
}

#[test]
fn store_cons_slot_wakes_watch_lot_and_coarse_domain_epoch() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    let cell = heap.alloc_cons(TaggedValue::fixnum(1), TaggedValue::fixnum(2));
    let ptr = cell.as_cons_ptr().expect("cons ptr");

    let sig = WatchSignal::new();
    unsafe {
        heap.watch_lot()
            .watch_heap_object(ptr as usize, &(*ptr).header, sig.handle());
    }
    assert!(!sig.is_dirty());
    with_store_state(|store| {
        store_cons_slot(store, cell, ConsSlot::Car, TaggedValue::fixnum(42))
            .expect("car store succeeds");
    });
    assert!(sig.is_dirty(), "watched cons car store must wake WatchSignal");

    let face_before = heap.watch_epochs().face_shard_epoch(ptr as usize);
    unsafe {
        (*ptr).header.set_watch_bits(WATCH_FACE);
    }
    with_store_state(|store| {
        store_cons_slot(store, cell, ConsSlot::Cdr, TaggedValue::fixnum(99))
            .expect("cdr store succeeds");
    });
    assert!(
        heap.watch_epochs().face_shard_epoch(ptr as usize) > face_before,
        "WATCH_FACE cons cdr store must bump DomainWatchEpochs::face"
    );

    unsafe { clear_tagged_heap_if_installed(&heap) };
}

#[test]
fn verify_cons_affinity_distinguishes_owned_non_cons_and_foreign_heap() {
    let mut heap_a = TaggedHeap::new();
    let mut heap_b = TaggedHeap::new();
    let cell_a = heap_a.alloc_cons(TaggedValue::fixnum(1), TaggedValue::NIL);
    let cell_b = heap_b.alloc_cons(TaggedValue::fixnum(2), TaggedValue::NIL);

    assert_eq!(
        heap_a.verify_cons_affinity(cell_a),
        Ok(heap_a.heap_identity())
    );
    assert_eq!(
        heap_a.verify_cons_affinity(TaggedValue::NIL),
        Err(ConsAffinityError::NotACons)
    );
    assert_eq!(
        heap_a.verify_cons_affinity(cell_b),
        Err(ConsAffinityError::ForeignHeap {
            expected: heap_a.heap_identity(),
        })
    );
}
