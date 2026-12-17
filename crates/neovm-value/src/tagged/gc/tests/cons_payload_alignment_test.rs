//! ConsBlock 槽位对齐与下标计算边界验证（不解引用任何地址）。

use super::{CONS_BLOCK_ALIGN, CONS_CELLS_BYTES, ConsBlock, ConsCell};
use std::mem::size_of;

#[test]
fn cons_payload_alignment_offset_matches_original_gate_at_every_granule_offset() {
    let mask = CONS_BLOCK_ALIGN - 1;
    let mut bases = vec![
        0,
        CONS_BLOCK_ALIGN,
        (1usize << (usize::BITS - 1)) & !mask,
        usize::MAX & !mask,
    ];
    bases.sort_unstable();
    bases.dedup();
    for base in bases {
        for offset in 0..CONS_BLOCK_ALIGN {
            let addr = base + offset;
            let ptr = addr as *const ConsCell;
            let aligned = ConsBlock::ptr_is_cell_aligned(ptr);
            let expected = offset < CONS_CELLS_BYTES && offset % size_of::<ConsCell>() == 0;
            assert_eq!(aligned, expected, "base={base:#x}, offset={offset:#x}");
            if aligned {
                assert_eq!(offset / size_of::<ConsCell>(), ConsBlock::index_of_ptr(ptr));
            }
        }
    }
}
