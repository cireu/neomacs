//! The write barrier's owner window: the one address range whose owners must
//! leave the inline barrier for its out-of-line part.
//!
//! Every state that makes `record_heap_write` do something is folded into a
//! single `(lo, len)` range over owner addresses:
//!
//! - **ALL** while a concurrent mark runs (the SATB log) or owner tracking is
//!   on (the dirty-owner tables): every heap write is recorded. Also ALL for
//!   the whole life of a heap under the census's remembered-set probe
//!   (`census.rs`), which must see every store.
//! - **The dump span** when only the dump partition is active (the steady
//!   state of a session with a loaded pdump): a write by a mapped owner may
//!   add it to the remembered set.
//! - **EMPTY** otherwise.
//!
//! An owner at address `a` needs the out-of-line barrier iff
//! `a.wrapping_sub(lo) < len`, or its 16-bit `(watch_mask << 8) | riptide_state`
//! header word indicates `>= POSSIBLY_BLACK` or `watch_mask != 0`.
//!
//! The window is PROTOCOL STATE, like `TAGGED_HEAP_CONCURRENT_ACTIVE`: it is
//! recomputed and republished by [`TaggedHeap::publish_barrier_window`] at
//! every writer of one of its inputs (`set_write_tracking_mode`,
//! `extend_dump_span`, `launch_concurrent_mark`, `join_concurrent_mark`), and
//! re-derived whenever a heap is (re)installed on a thread
//! (`set_tagged_heap`).

use super::*;

/// An owner-address range tested with one wrapping subtraction and unsigned
/// compare.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[doc(hidden)]
pub struct BarrierWindow {
    lo: usize,
    len: usize,
}

impl BarrierWindow {
    /// No owner is covered.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) const NONE: Self = Self { lo: 0, len: 0 };
    /// Every owner is covered (heap addresses are 8-aligned, so the one
    /// address `usize::MAX` this leaves out is never an owner).
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) const ALL: Self = Self {
        lo: 0,
        len: usize::MAX,
    };

    /// The window over `[lo, hi)`; empty when `hi <= lo`.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn span(lo: usize, hi: usize) -> Self {
        if hi <= lo {
            Self::NONE
        } else {
            Self { lo, len: hi - lo }
        }
    }

    pub(crate) const fn from_lo_len(lo: usize, len: usize) -> Self {
        Self { lo, len }
    }

    /// Whether an owner at `addr` must take the out-of-line barrier.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline(always)]
    pub(crate) fn covers(self, addr: usize) -> bool {
        addr.wrapping_sub(self.lo) < self.len
    }

    /// Whether every address in `other` is already covered by this arc.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn contains_window(self, other: Self) -> bool {
        other.len == 0
            || (other.len <= self.len && other.lo.wrapping_sub(self.lo) <= self.len - other.len)
    }

    /// The window's first address (what compiled code subtracts).
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline(always)]
    pub(crate) const fn lo(&self) -> usize {
        self.lo
    }

    /// The window's length in bytes (what compiled code compares against).
    #[inline(always)]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn len(self) -> usize {
        self.len
    }
}

impl TaggedHeap {
    /// The window this heap's current state implies (see the module doc).
    pub(crate) fn barrier_window(&self) -> BarrierWindow {
        if self.concurrent_mark_running()
            || self.write_tracking_mode != WriteTrackingMode::Disabled
            || self.census.as_deref().is_some_and(GenCensus::remset_probe)
        {
            BarrierWindow::ALL
        } else if self.partition_dump {
            debug_assert!(self.dump_addr_lo < self.dump_addr_hi);
            BarrierWindow::span(self.dump_addr_lo, self.dump_addr_hi)
        } else {
            BarrierWindow::NONE
        }
    }

    /// Derive the Rust cons protocol mirror once per publication.
    pub(super) fn cons_barrier_window(&self, _ordinary: BarrierWindow) -> BarrierWindow {
        BarrierWindow::ALL
    }

    /// Publish the compiled barrier window into `JitHeapState`.
    pub(super) fn set_compiled_barrier_window(&self, ordinary: BarrierWindow) {
        self.jit.set_barrier_window(ordinary);
    }

    /// THE publisher of the barrier window: recompute it from this heap's
    /// state and store it where the barriers read it — the thread-local
    /// mirror the Rust stores test and the heap field compiled code tests
    /// (`JitHeapState`). Called at every writer of an input.
    ///
    /// # Safety
    /// The caller must be this heap's executing mutator (its exclusive
    /// borrow), or a collector holding the world's stopped handshake.
    pub(super) unsafe fn publish_barrier_window(&mut self) {
        let window = self.barrier_window();
        self.set_compiled_barrier_window(window);
        TAGGED_HEAP_BARRIER_WINDOW.with(|w| w.set(window));
        TAGGED_HEAP_CONS_BARRIER_WINDOW.with(|w| w.set(self.cons_barrier_window(window)));
        let owner = self._satb_layout_reserve.observations();
        if owner.is_detached() {
            let store = unsafe { owner.root().as_ref() };
            store.publish_windows(self.cons_barrier_window(window), window);
        } else {
            let store = unsafe { self.store.assume_init_ref() };
            store.publish_windows(self.cons_barrier_window(window), window);
        }
    }

    /// Test hook: republish the barrier window after a serial fixture mutates
    /// one of its inputs, exactly as the production writers do.
    ///
    /// # Safety
    /// The caller must be this heap's executing mutator (its exclusive
    /// borrow), or a collector holding the world's stopped handshake.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) unsafe fn publish_barrier_window_for_test(&mut self) {
        unsafe { self.publish_barrier_window() }
    }

    /// Test hook: arm or disarm the concurrent SATB barrier without a GC thread.
    ///
    /// # Safety
    /// No concurrent marker has been launched on this heap and none can run
    /// during the call (serial synthetic fixture only).
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) unsafe fn set_concurrent_active_for_test(&mut self, on: bool) {
        self.close_alloc_regions();
        unsafe { self.concurrent_mark_running.set(on) };
        TAGGED_HEAP_CONCURRENT_ACTIVE.with(|c| c.set(on));
        if tagged_heap_is_current(self) {
            TAGGED_HEAP_CONCURRENT_HASH_ACTIVE.with(|active| {
                active.set(
                    on && self.concurrent_claims() && self.concurrent_hash_snapshot().is_some(),
                );
            });
        }
        unsafe { self.publish_barrier_window() };
    }
}

#[cfg(any(test, feature = "test-support"))]
impl TaggedHeap {
    /// Read the current synthetic fixture's words without consuming them.
    pub(super) fn satb_words_for_test(&self) -> Vec<super::mark_word::MarkWord> {
        let mut words = self.satb_handoff.snapshot_words_for_test().unwrap();
        for mutator in self.mutator_satb_states() {
            words.extend_from_slice(mutator.satb.words_for_test());
        }
        words
    }

    /// Test hook: is `value` a tenured (old-generation) heap object?
    pub(crate) fn is_tenured_for_test(&self, value: TaggedValue) -> bool {
        self.value_is_tenured(value)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn is_persistently_remembered_for_test(&self, owner: TaggedValue) -> bool {
        self.mapped_remembered.contains(&owner.bits())
            || self
                .mutators()
                .any(|mutator| mutator.r_mapped_seen.contains(&owner.bits()))
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn is_claimed_remembered_for_test(&self, owner: TaggedValue) -> bool {
        self.generational
            .r_seed
            .iter()
            .any(|value| value.bits() == owner.bits())
            || self.mutators().any(|mutator| {
                mutator
                    .remset
                    .iter()
                    .any(|value| value.bits() == owner.bits())
            })
    }

    pub(crate) unsafe fn take_satb_shared_for_test(&mut self) -> Vec<TaggedValue> {
        let (mutator, handoff) = self.satb_parts();
        mutator.satb.publish_partial(handoff).unwrap();
        handoff
            .take_all()
            .unwrap()
            .into_iter()
            .flat_map(satb::SatbChunk::into_words)
            .map(|word| unsafe { word.value() })
            .collect()
    }

    /// Test hook: the window compiled code tests (`JitHeapState`).
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn jit_barrier_window_for_test(&self) -> BarrierWindow {
        self.jit.barrier_window()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn dump_blackened_for_test(&self) -> bool {
        self.dump_blackened
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn mapped_remembered_contains_for_test(&self, bits: usize) -> bool {
        self.mapped_remembered.contains(&bits)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn marked_symbols_contains_for_test(&self, id: crate::intern::SymId) -> bool {
        self.marked_symbols.contains(id)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn is_remembered_for_test(&self, owner: TaggedValue) -> bool {
        self.mapped_remembered.contains(&owner.bits())
            || (!owner.is_cons() && self.riptide_owner_is_dirty(owner))
            || self
                .generational
                .r_seed
                .iter()
                .any(|value| value.bits() == owner.bits())
            || self.mutators().any(|mutator| {
                mutator
                    .remset
                    .iter()
                    .any(|value| value.bits() == owner.bits())
                    || mutator.r_mapped_seen.contains(&owner.bits())
            })
    }
}

/// The barrier window this thread's stores currently test.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn published_barrier_window() -> BarrierWindow {
    TAGGED_HEAP_BARRIER_WINDOW.with(|w| w.get())
}

/// The protocol window Rust cons stores currently test.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn published_cons_barrier_window() -> BarrierWindow {
    TAGGED_HEAP_CONS_BARRIER_WINDOW.with(|w| w.get())
}

#[cfg(test)]
#[path = "tests/barrier_window_test.rs"]
mod tests;
