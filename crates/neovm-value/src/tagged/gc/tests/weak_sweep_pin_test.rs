//! Lock: the serial stop keeps weak-table entries by GNU's rule, and repeats
//! that rule until marking stops.
//!
//! `complete_collection` is the serial stop. GNU `keep_entry_p` (fns.c)
//! keeps a key entry when the key is strong, a value entry when the value
//! is strong, a key-or-value entry when either is, and a key-and-value
//! entry when both are. GNU `mark_and_sweep_weak_table_contents` (alloc.c,
//! the comment above the fixpoint) is a value-weak table A holding X -> Y
//! and a later key-weak table B holding Z -> Y. Z is rooted. One pass would
//! drop X -> Y before B marks Y. The repeat keeps both entries.
//!
//! The gray worklist is a stack. Seeding B, then A, then Z records A before B.

use super::*;
use crate::value::{HashTableTest, HashTableWeakness, LispHashTable};
use std::collections::BTreeSet;

fn cons(heap: &mut TaggedHeap, car: i64) -> TaggedValue {
    heap.alloc_cons(TaggedValue::fixnum(car), TaggedValue::NIL)
}

fn weak_table(heap: &mut TaggedHeap, weakness: HashTableWeakness) -> TaggedValue {
    heap.alloc_hash_table(LispHashTable::new_with_options(
        HashTableTest::Eq,
        8,
        Some(weakness),
        1.5,
        0.8,
    ))
}

fn insert(table: TaggedValue, key: TaggedValue, value: TaggedValue) {
    crate::tagged::mutate::with_hash_table_mut(table, |table| {
        table.insert(key.to_hash_key(&HashTableTest::Eq), key, value);
    })
    .expect("insert into a weak table");
}

fn pairs(table: TaggedValue) -> BTreeSet<(i64, i64)> {
    table
        .as_hash_table()
        .expect("hash table")
        .data
        .entries_in_slot_order()
        .map(|entry| {
            (
                entry.key.cons_car().as_fixnum().expect("key car"),
                entry.value.cons_car().as_fixnum().expect("value car"),
            )
        })
        .collect()
}

fn fresh() -> Box<TaggedHeap> {
    let mut heap = Box::new(TaggedHeap::new());
    set_tagged_heap(&mut heap);
    heap
}

/// Four entries on one table. Cars 1/2 are both strong, 3/4 is a strong key
/// and a dead value, 5/6 is a dead key and a strong value, 7/8 are both dead.
fn sweep_one(weakness: HashTableWeakness) -> BTreeSet<(i64, i64)> {
    let mut heap = fresh();
    let table = weak_table(&mut heap, weakness);
    let both_key = cons(&mut heap, 1);
    let both_value = cons(&mut heap, 2);
    let strong_key = cons(&mut heap, 3);
    let dead_value = cons(&mut heap, 4);
    let dead_key = cons(&mut heap, 5);
    let strong_value = cons(&mut heap, 6);
    let neither_key = cons(&mut heap, 7);
    let neither_value = cons(&mut heap, 8);
    insert(table, both_key, both_value);
    insert(table, strong_key, dead_value);
    insert(table, dead_key, strong_value);
    insert(table, neither_key, neither_value);
    heap.collect_rooted([table, both_key, both_value, strong_key, strong_value].into_iter());
    pairs(table)
}

#[test]
fn serial_weak_sweep_keeps_each_weakness() {
    assert_eq!(
        sweep_one(HashTableWeakness::Key),
        BTreeSet::from([(1, 2), (3, 4)]),
        "key weakness keeps the two strong keys"
    );
    assert_eq!(
        sweep_one(HashTableWeakness::Value),
        BTreeSet::from([(1, 2), (5, 6)]),
        "value weakness keeps the two strong values"
    );
    assert_eq!(
        sweep_one(HashTableWeakness::KeyOrValue),
        BTreeSet::from([(1, 2), (3, 4), (5, 6)]),
        "key-or-value drops only the entry whose key and value are both dead"
    );
    assert_eq!(
        sweep_one(HashTableWeakness::KeyAndValue),
        BTreeSet::from([(1, 2)]),
        "key-and-value keeps only the entry whose key and value are both strong"
    );
}

/// A is recorded before B. Z is the only rooted payload. Both entries stay.
#[test]
fn serial_weak_sweep_keeps_a_value_reachable_from_a_later_key_weak_table() {
    let mut heap = fresh();
    let table_a = weak_table(&mut heap, HashTableWeakness::Value);
    let table_b = weak_table(&mut heap, HashTableWeakness::Key);
    let x = cons(&mut heap, 11);
    let y = cons(&mut heap, 12);
    let z = cons(&mut heap, 13);
    insert(table_a, x, y);
    insert(table_b, z, y);

    heap.begin_stw_collection_for_test();
    heap.seed_root(table_b);
    heap.seed_root(table_a);
    heap.seed_root(z);
    heap.mark_all();
    let recorded: Vec<usize> = heap
        .weak_hash_tables
        .iter()
        .map(|ptr| *ptr as usize)
        .collect();
    assert_eq!(
        recorded,
        vec![
            table_a.as_veclike_ptr().expect("table A") as usize,
            table_b.as_veclike_ptr().expect("table B") as usize,
        ],
        "the value-weak table is recorded before the key-weak table"
    );
    heap.complete_collection_for_test();

    assert_eq!(pairs(table_a), BTreeSet::from([(11, 12)]));
    assert_eq!(pairs(table_b), BTreeSet::from([(13, 12)]));
}

#[cfg(feature = "gc-riptide")]
fn table_len(table: TaggedValue) -> usize {
    table
        .as_hash_table()
        .expect("hash table")
        .data
        .len()
}

/// 回归测试（Bug #1，仅 `gc-riptide`）：
/// 首次 pdump 分区周期中晋升为普通老年代（非 permanent）的弱表在后续 Full GC 变成不可达时，
/// 绝不能因位于 `always_swept_weak_tables` 而被当作活表扫描——否则会把独占 Value 强行多保活一轮，
/// 且当死表内含自引用 `(live_key -> (cons dead_table secret))` 时会导致死表永生自复活。
/// 同时验证：嵌套存活的老年代弱表仍通过不动点传播正常保活其 Value。
#[cfg(feature = "gc-riptide")]
#[test]
fn riptide_dead_old_weak_table_does_not_revive_self_or_retain_value() {
    let mut heap = fresh();
    // 启用 dump partition，使首次 collect_rooted 走 promote_and_blacken_world_stopped
    heap.extend_dump_span(4096, 16);

    let live_key = cons(&mut heap, 100);
    let obs_t1 = weak_table(&mut heap, HashTableWeakness::Key);
    let obs_v1 = weak_table(&mut heap, HashTableWeakness::Key);
    let obs_t2 = weak_table(&mut heap, HashTableWeakness::Key);
    let obs_v2 = weak_table(&mut heap, HashTableWeakness::Key);
    let obs_inner = weak_table(&mut heap, HashTableWeakness::Key);
    let obs_v_inner = weak_table(&mut heap, HashTableWeakness::Key);

    let t1 = weak_table(&mut heap, HashTableWeakness::Key);
    let v1 = heap.alloc_vector(vec![TaggedValue::fixnum(1)]);
    insert(obs_t1, t1, TaggedValue::T);
    insert(obs_v1, v1, TaggedValue::T);
    insert(t1, live_key, v1);

    let t2 = weak_table(&mut heap, HashTableWeakness::Key);
    let v2 = heap.alloc_vector(vec![TaggedValue::fixnum(2)]);
    let self_pair = heap.alloc_cons(t2, v2);
    insert(obs_t2, t2, TaggedValue::T);
    insert(obs_v2, v2, TaggedValue::T);
    insert(t2, live_key, self_pair);

    // 嵌套存活对照组：t_outer 存活并引用老年代弱表 t_inner（无外部直接根）
    let t_outer = weak_table(&mut heap, HashTableWeakness::Key);
    let t_inner = weak_table(&mut heap, HashTableWeakness::Key);
    let v_inner = heap.alloc_vector(vec![TaggedValue::fixnum(3)]);
    insert(obs_inner, t_inner, TaggedValue::T);
    insert(obs_v_inner, v_inner, TaggedValue::T);
    insert(t_inner, live_key, v_inner);
    insert(t_outer, live_key, t_inner);

    // GC #1（first partition）：全部存活，t1/t2/t_inner 成为普通老年代并进入 always_swept_weak_tables
    heap.collect_rooted(
        [
            live_key,
            obs_t1,
            obs_v1,
            obs_t2,
            obs_v2,
            obs_inner,
            obs_v_inner,
            t1,
            t2,
            t_outer,
        ]
        .into_iter(),
    );
    assert_eq!(table_len(obs_t1), 1);
    assert_eq!(table_len(obs_v1), 1);
    assert_eq!(table_len(obs_t2), 1);
    assert_eq!(table_len(obs_v2), 1);
    assert_eq!(table_len(obs_inner), 1);
    assert_eq!(table_len(obs_v_inner), 1);

    // GC #2：彻底丢弃外部对 t1 与 t2 的强引用，保留 live_key、观测表和 t_outer
    heap.collect_rooted(
        [
            live_key,
            obs_t1,
            obs_v1,
            obs_t2,
            obs_v2,
            obs_inner,
            obs_v_inner,
            t_outer,
        ]
        .into_iter(),
    );
    assert_eq!(table_len(obs_t1), 0, "死弱表 t1 应在当轮 Full GC 立刻回收");
    assert_eq!(
        table_len(obs_v1),
        0,
        "死弱表 t1 的独占值 v1 不得被死表强行多保活一轮"
    );
    assert_eq!(
        table_len(obs_t2),
        0,
        "自引用死弱表 t2 应在当轮 Full GC 立刻回收，不得自复活"
    );
    assert_eq!(
        table_len(obs_v2),
        0,
        "自引用死弱表 t2 的独占值 v2 应在当轮 Full GC 立刻回收"
    );
    assert_eq!(
        table_len(obs_inner),
        1,
        "通过存活弱表 t_outer 嵌套可达的老年代弱表 t_inner 必须存活"
    );
    assert_eq!(
        table_len(obs_v_inner),
        1,
        "嵌套存活弱表 t_inner 的有效条目值 v_inner 必须被不动点保活"
    );
}

/// 回归测试（Bug #2，仅 `gc-riptide`）：
/// 老年代弱表在空闲期被写入（进入 Riptide 脏缓冲）后立即丢弃强引用，
/// 随后的 STW Full GC 必须立即回收该弱表及其独占 Value，不得把空闲期脏老年代对象当作根推入 gray_queue。
#[cfg(feature = "gc-riptide")]
#[test]
fn riptide_stw_full_gc_does_not_keep_dropped_dirty_old_weak_table() {
    let mut heap = fresh();
    // 先跑一次空分区周期，使后续新建对象走常规普通老年代晋升（不进入 always_swept_weak_tables）
    heap.extend_dump_span(4096, 16);
    heap.collect_rooted(std::iter::empty());

    let live_key = cons(&mut heap, 200);
    let obs_t = weak_table(&mut heap, HashTableWeakness::Key);
    let obs_v = weak_table(&mut heap, HashTableWeakness::Key);
    let dirty_t = weak_table(&mut heap, HashTableWeakness::Key);
    insert(obs_t, dirty_t, TaggedValue::T);

    // 经一次 Full GC 让 dirty_t 晋升为老年代黑对象（POSSIBLY_BLACK）
    heap.collect_rooted([live_key, obs_t, obs_v, dirty_t].into_iter());
    assert!(heap.value_is_old_for_test(dirty_t));

    // 空闲期写入老年代弱表 -> 命中 Riptide 写屏障进入 local_buffer
    let secret = heap.alloc_vector(vec![TaggedValue::fixnum(42)]);
    insert(obs_v, secret, TaggedValue::T);
    insert(dirty_t, live_key, secret);
    assert!(
        heap.riptide_stats().pending_dirty > 0,
        "老年代弱表写入后应命中 Riptide 写屏障进入脏缓冲"
    );

    // 立刻丢弃外部对 dirty_t 的全部强引用并执行 STW Full GC
    heap.collect_rooted([live_key, obs_t, obs_v].into_iter());
    assert_eq!(
        table_len(obs_t),
        0,
        "空闲期刚写过即丢弃的老年代弱表应在当轮 STW Full GC 立刻回收"
    );
    assert_eq!(
        table_len(obs_v),
        0,
        "已丢弃脏弱表的独占 Value 不得在 STW Full GC 被意外保活"
    );
}
