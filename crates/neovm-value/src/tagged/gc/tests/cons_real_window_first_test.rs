//! Actual pointer stores must preserve real-window obligations before GEN1's
//! ALL-length sentinel is considered.

use super::*;
use crate::tagged::gc::barrier_window::{published_barrier_window, published_cons_barrier_window};
use crate::tagged::gc::knobs::set_chunk_map_for_test;
use crate::tagged::mutate::set_cons_car;

fn installed_heap(chunk_map: bool) -> Box<TaggedHeap> {
    set_chunk_map_for_test(Some(chunk_map));
    let mut heap = Box::new(TaggedHeap::new());
    set_chunk_map_for_test(None);
    heap.partition_dump = false;
    heap.dump_blackened = false;
    heap.gc_threshold = usize::MAX / 4;
    assert_eq!(heap.chunk_map.is_some(), chunk_map);
    set_tagged_heap(&mut heap);
    heap
}

fn slow_calls() -> usize {
    BARRIER_SLOW_CALLS.with(Cell::get)
}

fn minor(heap: &mut TaggedHeap, roots: &[TaggedValue]) {
    heap.begin_minor_collection_for_test().unwrap();
    for &root in roots {
        heap.seed_root(root);
    }
    heap.complete_minor_collection_for_test();
    heap.finish_incremental_sweep_now_for_test();
    heap.gc_threshold = usize::MAX / 4;
}

fn promote_owner(heap: &mut TaggedHeap, owner: TaggedValue) {
    // Real promotion keeps canonical block counts/logs coherent. The owner
    // retains every payload through each policy-dependent minor.
    for _ in 0..3 {
        if heap.cons_age_is_old_for_test(owner) {
            break;
        }
        minor(heap, &[owner]);
    }
    assert!(heap.cons_age_is_old_for_test(owner));
    assert_eq!(heap.cons_region_for_test(), (0, 0));
}

#[test]
fn cons_real_window_first_old_pointer_card_survives_two_minors_after_all_disarms() {
    for chunk_map in [false, true] {
        let mut heap = installed_heap(chunk_map);
        let old_child = heap.alloc_cons(TaggedValue::fixnum(307), TaggedValue::NIL);
        let owner = heap.alloc_cons(old_child, TaggedValue::NIL);
        promote_owner(&mut heap, owner);
        assert!(!heap.owner_card_is_dirty_for_test(owner));

        heap.set_write_tracking_mode(WriteTrackingMode::OwnersAndRecords);
        assert_eq!(published_barrier_window(), BarrierWindow::ALL);
        // Use a YOUNG owner during ALL so an already dirty old-owner card
        // cannot conceal a missing card mark after the real window disarms.
        let probe_child = heap.alloc_cons(TaggedValue::fixnum(311), TaggedValue::NIL);
        let probe = heap.alloc_cons(TaggedValue::NIL, TaggedValue::NIL);
        let before = slow_calls();
        assert!(set_cons_car(probe, probe_child));
        assert_eq!(slow_calls(), before + 1);
        assert!(heap.is_dirty_owner(probe));
        assert!(!heap.owner_card_is_dirty_for_test(owner));
        heap.set_write_tracking_mode(WriteTrackingMode::Disabled);
        assert_eq!(published_barrier_window(), BarrierWindow::NONE);
        assert_eq!(published_cons_barrier_window(), BarrierWindow::ALL);

        let child = heap.alloc_cons(TaggedValue::fixnum(313), TaggedValue::NIL);
        assert!(!heap.cons_age_is_old_for_test(child));
        let before = slow_calls();
        assert!(set_cons_car(owner, child));
        assert_eq!(slow_calls(), before);
        assert_eq!(owner.cons_car(), child);
        assert!(heap.owner_card_is_dirty_for_test(owner));
        for _ in 0..2 {
            // Only the old owner is rooted. No extra store can repair the
            // edge between these minors if survivors stay young for a cycle.
            minor(&mut heap, &[owner]);
            assert_eq!(owner.cons_car(), child);
            assert_eq!(child.cons_car(), TaggedValue::fixnum(313));
            assert_eq!(child.cons_cdr(), TaggedValue::NIL);
        }
    }
}
