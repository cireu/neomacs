//! Cons-slot selector and per-heap cons ownership affinity error.

use crate::tagged::gc::HeapIdentity;

/// Which word of a [`super::ConsCell`] is being mutated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ConsSlot {
    Car = 0,
    Cdr = 1,
}

/// Dedicated error type for `TaggedHeap::verify_cons_affinity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsAffinityError {
    NotACons,
    ForeignHeap { expected: HeapIdentity },
}
