//! Root-owning heap fixture for tests that alternate direct and TLS access.
//!
//! The owner, every view, and TLS all derive from AliasableBox's single root.
//! A helper that crosses TLS/barriers must borrow TestHeap, not TaggedHeap:
//! keeping a payload loan alive across a root-derived sibling is still invalid.

use super::*;

/// A consistent no-worker SATB scope for native/Lisp store probes. Automatic
/// collection must remain inhibited; the probe must not force an explicit GC.
/// The heap pointer and thread marker keep restoration on the installing owner.
///
/// The evaluator `Context` stays with the caller. This crate cannot name it, so
/// [`Self::enter`] takes the heap pointer and the inhibit depth the caller read
/// from that context. The public route is the authority fence.
#[doc(hidden)]
pub(crate) struct SyntheticConcurrentBarrier {
    heap: *mut TaggedHeap,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

static_assertions::assert_not_impl_any!(SyntheticConcurrentBarrier: Send, Sync);

impl SyntheticConcurrentBarrier {
    /// # Safety
    /// `heap` stays valid until this guard drops. No concurrent marker has been
    /// launched on it and none can run during the guard's life. The caller may
    /// mutably use that heap while the guard is alive; this pointer is touched
    /// only here and in [`Drop`].
    pub(crate) unsafe fn enter(heap: *mut TaggedHeap, gc_inhibit_depth: usize) -> Self {
        assert!(
            gc_inhibit_depth > 0,
            "synthetic barriers require GC inhibition"
        );
        // SAFETY: the caller upholds the pointer contract above.
        let heap_ref = unsafe { &mut *heap };
        assert_eq!(heap_ref.mark_phase(), MarkPhase::Idle);
        heap_ref.mark_in_progress = true;
        // SAFETY: serial test heap; no concurrent marker has been launched and
        // none can run during the call.
        unsafe { heap_ref.set_concurrent_active_for_test(true) };
        Self {
            heap,
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for SyntheticConcurrentBarrier {
    fn drop(&mut self) {
        // SAFETY: serial test heap; no concurrent marker has been launched and
        // none can run during the call. `heap` stays valid until drop.
        unsafe {
            let heap = &mut *self.heap;
            heap.set_concurrent_active_for_test(false);
            heap.mark_in_progress = false;
        }
    }
}

#[test]
fn heapborrow_r7_fixture_owner_and_tls_share_root() {
    let mut heap = TestHeap::new();
    let first = heap.alloc_cons(TaggedValue::fixnum(61), TaggedValue::NIL);
    let second = TaggedValue::cons(first, TaggedValue::NIL);
    heap.alloc_vector(vec![second]);
    heap.install();
    let third = TaggedValue::cons(second, TaggedValue::NIL);
    assert_eq!(
        third.cons_car().cons_car().cons_car(),
        TaggedValue::fixnum(61)
    );
    assert!(tagged_heap_is_current(&heap));
    drop(heap);
    assert!(!tagged_heap_is_installed());
}

#[test]
fn heapborrow_r7_displaced_fixture_drop_preserves_new_installation() {
    let first = TestHeap::new();
    // SAFETY: bare `TestHeap` fixture cleared before installing `second`;
    // dropping `first` must still preserve `second`'s installation.
    unsafe { clear_tagged_heap_if_installed(&first) };
    let second = TestHeap::new();
    drop(first);
    assert!(tagged_heap_is_current(&second));
    drop(second);
    assert!(!tagged_heap_is_installed());
}

#[test]
fn heapborrow_r7_stress_fixtures_do_not_reintroduce_borrow_installers() {
    for (path, source) in [
        (
            "concurrent_major_worker_test.rs",
            include_str!("concurrent_major_worker_test.rs"),
        ),
        (
            "concurrent_hash_worker_tests.rs",
            include_str!("concurrent_hash_worker_tests.rs"),
        ),
        (
            "concurrent_leaf_claim_tests.rs",
            include_str!("concurrent_leaf_claim_tests.rs"),
        ),
        (
            "chartable_concurrent_write_test.rs",
            include_str!("chartable_concurrent_write_test.rs"),
        ),
    ] {
        assert!(
            !source.contains(concat!("set_tagged", "_heap(")),
            "{path} must install TLS through its TestHeap root"
        );
    }
}
