//! Proof 2 layout pins for the hash-table object.
//!
//! The authority word and the user-test depth live on `HashTableObj`, beside
//! the payload. The JIT reads `switch_epoch` through
//! [`super::switch_plan::SWITCH_EPOCH_OFFSET`], which is `offset_of` the real
//! field. The numbers below are pinned so a reorder fails here.

use super::*;

/// The authority word's reserved bits, as in `table_authority.rs`.
const WRITER: u64 = 1 << 63;

#[test]
fn p2ht_layout_pins_the_jit_read_offset() {
    use std::mem::{offset_of, size_of};

    // 冷字段装箱到 `Option<AuxBox<HashTableExtra>>`（-64B）、移除废弃的
    // `rehash_size`/`rehash_threshold` 字段（-16B）并叠加缩减后的 16B `BoxedVecLikeHeader`：
    // HashTableStorage 192 → 128，LispHashTable 264 → 184，HashTableObj 304 → 216。
    assert_eq!(size_of::<HashTableObj>(), 216);
    assert!(
        size_of::<HashTableObj>() <= 248,
        "HashTableObj 紧凑布局应控制在 256 字节分配档以内"
    );
    assert_eq!(size_of::<LispHashTable>(), 184);
    assert_eq!(size_of::<HashTableStorage>(), 128);

    let epoch_offset = offset_of!(HashTableObj, table.data.switch_epoch);
    assert_eq!(
        switch_plan::SWITCH_EPOCH_OFFSET,
        epoch_offset,
        "the JIT const must name the real field"
    );
    assert_eq!(offset_of!(HashTableObj, authority), 200);
    assert_eq!(offset_of!(HashTableObj, test_depth), 208);
}

#[test]
fn p2ht_payload_replace_keeps_writer_and_depth_and_a_new_object_starts_clear() {
    let mut object = HashTableObj::new(LispHashTable::new_with_options(
        HashTableTest::Eq,
        0,
        None,
        1.5,
        0.8125,
    ));
    object
        .authority
        .store(WRITER | 7, std::sync::atomic::Ordering::Relaxed);
    object
        .test_depth
        .store(2, std::sync::atomic::Ordering::Relaxed);
    object.table = LispHashTable::new(HashTableTest::Eql);
    assert_eq!(
        object.authority.load(std::sync::atomic::Ordering::Relaxed),
        WRITER | 7,
        "replacing the payload keeps the writer word"
    );
    assert_eq!(
        object.test_depth.load(std::sync::atomic::Ordering::Relaxed),
        2,
        "replacing the payload keeps the user-test depth"
    );
    assert_eq!(object.table.test, HashTableTest::Eql);

    // A cloned payload wrapped in a new object starts quiescent and at
    // depth zero. The copy does not inherit this object's in-flight state.
    let fresh = HashTableObj::new(object.table.clone());
    assert_eq!(
        fresh.authority.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    assert_eq!(
        fresh.test_depth.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
}

#[test]
fn p2ht_fresh_constructions_are_quiescent() {
    // Every constructor the engine reaches a new table through starts the
    // object word and the depth at zero.
    let fresh = HashTableObj::new(LispHashTable::new_with_options(
        HashTableTest::Eq,
        4,
        None,
        1.5,
        0.8125,
    ));
    assert_eq!(
        fresh.authority.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    assert_eq!(
        fresh.test_depth.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
}

/// B5r: `sealed_storage_bytes` must count the growth sources that
/// `known_storage_bytes`'s Vec-capacity accounting misses — the user-hash
/// memo maps (slots, and the boxed content of their keys) and the boxed
/// `HashKey` materialization behind index entries. These are the bytes a
/// sealed lease charges its owner (§4 Rev R3); `eq`-test keys must stay at
/// zero so the common tables charge exactly their Vec growth.
#[test]
fn p2ht_sealed_storage_bytes_counts_memo_maps_and_boxed_keys() {
    let mut storage = HashTableStorage::default();
    let base = storage.sealed_storage_bytes();
    assert_eq!(base, storage.known_storage_bytes());

    // An eq-test key never materializes heap bytes.
    assert_eq!(HashKey::Int(7).heap_bytes(), 0);
    assert_eq!(HashKey::Ptr(0x1234).heap_bytes(), 0);

    // A boxed key in the index: 33 bignum limbs are 264 heap bytes the
    // index's capacity accounting cannot see.
    let bignum = HashKey::Bignum(vec![1u64; 33].into());
    assert_eq!(bignum.heap_bytes(), 33 * 8);
    storage.index.insert_new(7, bignum, 0);
    let with_index = storage.sealed_storage_bytes();
    assert!(with_index >= base + 33 * 8);

    // The user-hash memo maps: their slots and the boxed content of their
    // keys are both outside `known_storage_bytes` (a user-test table's
    // growth source). One remembered Text key under one bucket.
    let text = HashKey::Text("abcdefgh".into());
    assert_eq!(text.heap_bytes(), 8);
    storage.set_user_hash(text, 7);
    let with_memos = storage.sealed_storage_bytes();
    assert!(with_memos > with_index);
    // The boxed text is present somewhere in the delta (memo key content).
    assert!(with_memos >= with_index + 8);
}

#[test]
fn hash_table_storage_allocates_in_neovm_valloc_auxiliary_heap() {
    // 验证 HashTableStorage 的 index / slots / free_slots / user_hashes / user_buckets /
    // pending 以及并发 CoW 退休缓冲全部落入 neovm-valloc 域 2 (AuxiliaryHeap)。
    let before = neovm_valloc::AuxiliaryHeap::global().live_bytes();

    let mut table = LispHashTable::new_with_options(HashTableTest::Eq, 0, None, 1.5, 0.8125);
    let pending: Vec<(HashKey, Value, Option<Value>)> = (0..1024i64)
        .map(|i| (HashKey::Int(i), Value::fixnum(i * 3), Some(Value::fixnum(i))))
        .collect();
    table.set_pending_dump_entries(pending);
    let after_pending = neovm_valloc::AuxiliaryHeap::global().live_bytes();
    assert!(
        after_pending > before,
        "pending dump entries should allocate from AuxiliaryHeap (before={before}, after={after_pending})"
    );

    table.hydrate_pending();
    assert_eq!(table.data.len(), 1024);

    // 写入 user_hashes / user_buckets 与 free_slots，并触发一次并发 CoW 槽位克隆。
    for i in 0..256i64 {
        table.data.set_user_hash(HashKey::Int(i), i * 17);
    }
    let retired = table.data.clone_slots_for_concurrent_mark();
    assert_eq!(retired.len(), 1024);
    for i in 0..256i64 {
        assert_eq!(table.data.remove(&HashKey::Int(i)), Some(Value::fixnum(i * 3)));
    }
    let peak = neovm_valloc::AuxiliaryHeap::global().live_bytes();
    assert!(
        peak >= before + 64 * 1024,
        "hydrated HashTable + CoW retired slots should charge >= 64 KiB in AuxiliaryHeap (before={before}, peak={peak})"
    );

    drop(retired);
    drop(table);
    let after_drop = neovm_valloc::AuxiliaryHeap::global().live_bytes();
    assert!(
        after_drop < peak,
        "dropping HashTableStorage and retired slots must return bytes to AuxiliaryHeap (peak={peak}, after_drop={after_drop})"
    );
}
