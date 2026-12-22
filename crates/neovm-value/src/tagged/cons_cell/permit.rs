//! Checked one-shot live cons store (`store_cons_slot`).
//!
//! 全部运行时 cons 槽位写入经由 `store_cons_slot` 统一执行：
//! 1. 校验 `TAG_CONS`；
//! 2. 执行唯一私有 `Release` 原子写（`ConsWord::store_atomic_private` / `ConsCdrWord::store_atomic_private`）；
//! 3. 触发统一 GC 屏障（Riptide 降灰）与 `GcHeader::watch_mask` 粗/精两层 Watch 唤醒。

use super::ConsCell;
use super::sink::ConsSlot;
use crate::tagged::collection_reads::StoreState;
use crate::tagged::gc::{
    HeapWriteKind, note_heap_slot_write_in_store, note_mapped_cons_write_post_store,
};
use crate::tagged::value::{TAG_MASK, TaggedValue};

/// Error returned by [`store_cons_slot`].
///
/// Mirrors GNU `Fsetcar`/`Fsetcdr` (`src/data.c:695-711`): `NotACons` is the
/// only recoverable error (`CHECK_CONS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsWriteError {
    NotACons,
}

/// Checked one-shot live cons store.
///
/// Validates `cell.is_cons()`, executes the sole private `Release` store, and
/// fires the unified Riptide GC + `WatchParkingLot` / `DomainWatchEpochs`
/// post-store barrier.
#[inline(always)]
pub fn store_cons_slot(
    store: &StoreState,
    cell: TaggedValue,
    slot: ConsSlot,
    value: TaggedValue,
) -> Result<(), ConsWriteError> {
    if !cell.is_cons() {
        return Err(ConsWriteError::NotACons);
    }
    let (kind, slot_idx) = match slot {
        ConsSlot::Car => (HeapWriteKind::ConsCar, 0usize),
        ConsSlot::Cdr => (HeapWriteKind::ConsCdr, 1usize),
    };
    let owner = (cell.bits() & !TAG_MASK) as *const ConsCell;
    // SAFETY: `cell.is_cons()` was verified above; `owner` points to a live headed `ConsCell`.
    unsafe {
        match slot {
            ConsSlot::Car => (*owner).car.store_atomic_private(value),
            ConsSlot::Cdr => (*owner).cdr_or_next.store_atomic_private(value),
        }
    }
    let hit_real_window = note_heap_slot_write_in_store(store, cell, kind, slot_idx, value);
    if hit_real_window {
        note_mapped_cons_write_post_store(cell);
    }
    Ok(())
}
