//! Tagged pointer value system — replaces ObjId-based Value enum.
//!
//! Every Lisp value fits in a single `usize` (8 bytes on 64-bit).
//! The low 3 bits encode the type tag; heap pointers are 8-byte aligned
//! so those bits are always zero and available for tagging.
//!
//! This matches GNU Emacs's `Lisp_Object` design exactly.

#[doc(hidden)]
pub mod bytecode;
pub mod collection_reads;
mod cons_cell;
pub mod gc;
pub mod riptide;
pub mod header;
pub mod heap_ref;
pub mod mutate;
#[doc(hidden)]
pub mod pdump_image;
mod slice_view;
pub(crate) mod symbol_marks;
pub mod transport;
pub mod value;
pub use value::SymbolMode;

/// 统一 Watch 安全对外模块（聚合 Layer 1 粗域 `DomainMask` + Layer 2 精确 `WatchSignal` / 64-bit 槽位 Bloom + `WatchGuard` / `WatchScope`）。
pub mod watch {
    pub use super::cons_cell::sink::ConsSlot;
    pub use super::gc::{
        CharTableSlot, DepGuard, DepRegistrar, DerivedOutcome, DerivedQuery, DerivedSlot,
        DisplayEpochSnapshot, DisplayWatchSnapshot, DomainMask, DomainWatchEpochs, HeapWatchTarget,
        StaticEpochDep, StringSlot, SymbolSlot, WATCH_SHARDS, WatchDepScope, WatchGuard,
        WatchHandle, WatchKey, WatchParkingLot, WatchResult, WatchScope, WatchSignal, WatchSlotId,
        range_mask_u64, watch_domain, watch_domain_graph, watch_heap_graph, watch_heap_object,
        watch_heap_object_domain, watch_heap_object_mask,
    };
}

#[cfg(test)]
#[path = "tests/tagged_test.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/pdump_image_test.rs"]
mod pdump_image_tests;
