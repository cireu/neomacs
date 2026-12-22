//! Per-heap cons ownership affinity checks (`verify_cons_affinity`).
//!
//! Keep this domain implementation outside the `TaggedHeap` layout facade.

use super::{ChunkClass, ConsBlock, ConsCell, HeapIdentity, TaggedHeap, TaggedValue};

impl TaggedHeap {
    /// Validate that `cell` is a live cons cell owned by this heap (owned cons
    /// block or mapped pdump cons range) and return its checked `HeapIdentity`.
    pub fn verify_cons_affinity(
        &self,
        cell: TaggedValue,
    ) -> Result<HeapIdentity, crate::tagged::cons_cell::sink::ConsAffinityError> {
        // SAFETY: `self` is a valid shared reference to a live `TaggedHeap`.
        unsafe { Self::verify_cons_affinity_from_raw(self as *const Self, cell) }
    }

    /// Raw-place cons affinity check (L3, value-gc C4): projects only the
    /// ownership-oracle fields via `addr_of!` without materializing `&TaggedHeap`.
    ///
    /// # Safety
    /// `heap` must point to a live `TaggedHeap` installed on the calling mutator thread.
    pub(in crate::tagged) unsafe fn verify_cons_affinity_from_raw(
        heap: *const Self,
        cell: TaggedValue,
    ) -> Result<HeapIdentity, crate::tagged::cons_cell::sink::ConsAffinityError> {
        use crate::tagged::cons_cell::sink::ConsAffinityError;
        if !cell.is_cons() {
            return Err(ConsAffinityError::NotACons);
        }
        let addr = cell.bits() & !crate::tagged::value::TAG_MASK;
        let ptr = addr as *const ConsCell;
        let identity = unsafe { std::ptr::read(std::ptr::addr_of!((*heap).identity)) };
        if ConsBlock::ptr_is_cell_aligned(ptr) {
            let owned = unsafe {
                let chunk_map = &*std::ptr::addr_of!((*heap).chunk_map);
                match chunk_map.as_ref() {
                    Some(map) => map.get(addr).is(ChunkClass::Cons),
                    None => {
                        let base = ConsBlock::block_base_for_ptr(ptr);
                        (*std::ptr::addr_of!((*heap).cons_block_index_by_base)).contains_key(&base)
                    }
                }
            };
            if owned {
                return Ok(identity);
            }
        }
        let mapped = unsafe {
            let lo = std::ptr::read(std::ptr::addr_of!((*heap).dump_addr_lo));
            let hi = std::ptr::read(std::ptr::addr_of!((*heap).dump_addr_hi));
            if addr >= lo
                && addr < hi
                && (*std::ptr::addr_of!((*heap).mapped_spans)).contains_in_bounds(addr)
            {
                true
            } else {
                (*std::ptr::addr_of!((*heap).mapped_cons_ranges))
                    .iter()
                    .any(|range| range.contains_ptr(ptr))
            }
        };
        if mapped {
            Ok(identity)
        } else {
            Err(ConsAffinityError::ForeignHeap { expected: identity })
        }
    }
}
