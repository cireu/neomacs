//! Allocation regions (`alloc_region.rs`): where a region's cells come from,
//! how its unused tail goes back, how the counters stay exact through the
//! views, how allocate-black follows the region across every collector
//! phase, and that every collector entry closes it.

use super::*;

fn cell_addr(value: TaggedValue) -> usize {
    value.as_cons_ptr().expect("a cons") as usize
}

fn is_black(heap: &TaggedHeap, value: TaggedValue) -> bool {
    let ptr = value.as_cons_ptr().expect("a cons");
    let base = ConsBlock::block_base_for_ptr(ptr);
    let index = heap.cons_block_index_by_base[&base];
    heap.cons_blocks[index].is_marked_ptr(ptr)
}

/// Is the cell at `addr` marked in its block's bitmap?
fn addr_marked(heap: &TaggedHeap, addr: usize) -> bool {
    let ptr = addr as *const ConsCell;
    let base = ConsBlock::block_base_for_ptr(ptr);
    let index = heap.cons_block_index_by_base[&base];
    heap.cons_blocks[index].is_marked_ptr(ptr)
}

fn cons(heap: &mut TaggedHeap, n: i64) -> TaggedValue {
    heap.alloc_cons(TaggedValue::fixnum(n), TaggedValue::NIL)
}

fn free_list(heap: &TaggedHeap) -> Vec<usize> {
    let mut out = Vec::new();
    for mut cell in heap.cons_allocator.free_heads() {
        while !cell.is_null() {
            let (len_bytes, next) = unsafe { ConsCell::decode_free_interval(cell) };
            let len_cells = len_bytes / size_of::<ConsCell>();
            for offset in 0..len_cells {
                out.push(cell as usize + offset * size_of::<ConsCell>());
            }
            cell = next;
        }
    }
    out
}

fn counts(heap: &TaggedHeap) -> (u64, usize, usize, usize) {
    (
        heap.memory_use_counts_snapshot()[MemoryUseCountSlot::ConsCells.index()],
        heap.allocated_count(),
        heap.bytes_since_gc_exact(),
        heap.cons_live_count_exact(),
    )
}

/// A fresh heap's first region is a fresh block's head, then its bump tail:
/// consecutive cells, one region per `CONS_REGION_MAX_CELLS`.
#[test]
fn regions_bump_a_block_tail_in_order() {
    let mut heap = TaggedHeap::new();
    let first = cons(&mut heap, 0);
    let (cur, lim) = heap.cons_region_for_test();
    assert_eq!(cur, cell_addr(first) + size_of::<ConsCell>());
    assert_eq!(
        lim - cell_addr(first),
        CONS_REGION_MAX_CELLS * size_of::<ConsCell>()
    );
    assert_eq!(
        heap.region_book.cons,
        ConsRegionSource::BlockTail { block: 0 }
    );
    let mut prev = cell_addr(first);
    for i in 1..(3 * CONS_REGION_MAX_CELLS) as i64 {
        let next = cell_addr(cons(&mut heap, i));
        assert_eq!(next, prev + size_of::<ConsCell>(), "cell {i} follows");
        prev = next;
    }
    assert_eq!(heap.region_stats.cons_refills(), 3);
    assert_eq!(heap.cons_blocks.len(), 1);
    assert_eq!(
        heap.cons_blocks[0].next_index(),
        3 * CONS_REGION_MAX_CELLS,
        "the third region was used up exactly"
    );
}

/// A block's end caps the region; the next comes from a fresh block.
#[test]
fn a_full_block_rolls_over_into_a_fresh_block() {
    let mut heap = TaggedHeap::new();
    for i in 0..CONS_BLOCK_SIZE as i64 {
        cons(&mut heap, i);
    }
    assert_eq!(heap.cons_blocks.len(), 1);
    assert_eq!(heap.cons_blocks[0].next_index(), CONS_BLOCK_SIZE);
    let (cur, lim) = heap.cons_region_for_test();
    assert_eq!(cur, lim, "the region ended with the block");
    let next = cons(&mut heap, -1);
    assert_eq!(heap.cons_blocks.len(), 2);
    assert_eq!(cell_addr(next), heap.cons_blocks[1].base_addr());
    assert_eq!(
        heap.region_book.cons,
        ConsRegionSource::BlockTail { block: 1 }
    );
}

/// Interval-based free-list regions: a single refill claims the head interval
/// plus subsequent same-block intervals up to the budget; exhausting the first
/// interval hops inline across live-cell gaps without another refill.
#[test]
fn a_free_list_region_is_one_adjacent_run() {
    let mut heap = TaggedHeap::new();
    // 64 cells; keep 0..10, 20, 40..64. Dead: 10..20 and 21..40.
    let cells: Vec<TaggedValue> = (0..64).map(|i| cons(&mut heap, i)).collect();
    let kept: Vec<TaggedValue> = cells
        .iter()
        .enumerate()
        .filter(|(i, _)| *i < 10 || *i == 20 || *i >= 40)
        .map(|(_, c)| *c)
        .collect();
    heap.collect_rooted(kept.iter().copied());
    assert!(
        !heap.alloc_regions_open(),
        "the collection closed the region"
    );
    let list = free_list(&heap);
    assert!(list.windows(2).all(|w| w[0] < w[1]), "the list ascends");
    assert_eq!(list[0], cell_addr(cells[10]), "lowest dead cell first");
    assert_eq!(list.len(), 10 + 19, "every dead cell, nothing else");

    let refills_before = heap.region_stats.cons_refills();
    let got = cons(&mut heap, 100);
    assert_eq!(cell_addr(got), cell_addr(cells[10]));
    assert_eq!(heap.region_book.cons, ConsRegionSource::FreeListRun);
    assert_eq!(heap.region_stats.cons_refills(), refills_before + 1);
    let (cur, lim) = heap.cons_region_for_test();
    assert_eq!(cur, cell_addr(cells[11]));
    assert_eq!(lim, cell_addr(cells[20]), "the active interval stops at the gap at 20");
    assert_eq!(
        heap.cons_next_interval_for_test(),
        cell_addr(cells[21]),
        "the subsequent interval after gap 20 is queued inline for zero-refill hopping"
    );
    assert!(
        heap.cons_allocator.free_heads().is_empty(),
        "both intervals (29 cells <= 128 budget) were claimed in one grant"
    );
    // Exhaust the first interval; crossing gap 20 hops inline with zero additional refill.
    for i in 11..20 {
        assert_eq!(cell_addr(cons(&mut heap, i)), cell_addr(cells[i as usize]));
    }
    let next = cons(&mut heap, 21);
    assert_eq!(cell_addr(next), cell_addr(cells[21]));
    assert_eq!(
        heap.region_stats.cons_refills(),
        refills_before + 1,
        "hopping to [21..40) must not trigger a slow-path refill"
    );
    let (_, lim) = heap.cons_region_for_test();
    assert_eq!(lim, cell_addr(cells[40]));
    assert_eq!(heap.cons_next_interval_for_test(), 0);
}

/// Closing gives back exactly the unused cells: a block tail rewinds its
/// cursor, a free-list run goes back on the list in ascending order with
/// every car `DEAD` again.
#[test]
fn closing_gives_the_unused_tail_back_where_it_came_from() {
    let mut heap = TaggedHeap::new();
    let a = cons(&mut heap, 1);
    let _b = cons(&mut heap, 2);
    heap.close_alloc_regions();
    assert!(!heap.alloc_regions_open());
    assert_eq!(heap.cons_region_for_test(), (0, 0));
    assert_eq!(heap.cons_blocks[0].next_index(), 2, "the bump tail rewound");
    let c = cons(&mut heap, 3);
    assert_eq!(cell_addr(c), cell_addr(a) + 2 * size_of::<ConsCell>());

    // A free-list run of 5, one used, four back.
    let mut heap = TaggedHeap::new();
    let cells: Vec<TaggedValue> = (0..16).map(|i| cons(&mut heap, i)).collect();
    let kept: Vec<TaggedValue> = cells
        .iter()
        .enumerate()
        .filter(|(i, _)| !(3..8).contains(i))
        .map(|(_, c)| *c)
        .collect();
    heap.collect_rooted(kept.iter().copied());
    let before = free_list(&heap);
    let got = cons(&mut heap, 99);
    assert_eq!(cell_addr(got), cell_addr(cells[3]));
    heap.close_alloc_regions();
    let after = free_list(&heap);
    assert_eq!(after, before[1..].to_vec(), "cells 4..8 back, in order");
    for &addr in &after {
        let car = unsafe { (*(addr as *const ConsCell)).car() };
        assert_eq!(car, TaggedValue::DEAD, "a free cell's car is DEAD");
    }
}

/// Every counter view is exact after 1, 127, 128 and 129 allocations, with
/// the region open and after it closes; the charged `bytes_since_gc` is
/// never below the exact count.
#[test]
fn the_counter_views_are_exact_with_the_region_open_or_closed() {
    for n in [1usize, 127, 128, 129, 300] {
        let mut heap = TaggedHeap::new();
        let before = counts(&heap);
        for i in 0..n {
            cons(&mut heap, i as i64);
        }
        let want = (
            before.0 + n as u64,
            before.1 + n,
            before.2 + n * size_of::<ConsCell>(),
            before.3 + n,
        );
        assert_eq!(counts(&heap), want, "{n} conses, region open");
        assert!(heap.bytes_since_gc() >= heap.bytes_since_gc_exact());
        assert_eq!(
            heap.total_allocated_bytes(),
            (n * size_of::<ConsCell>()) as u64
        );
        heap.close_alloc_regions();
        assert_eq!(counts(&heap), want, "{n} conses, region closed");
        assert_eq!(heap.bytes_since_gc(), heap.bytes_since_gc_exact());
        assert_eq!(
            heap.current_mutator_gc().allocated_count,
            heap.allocated_count()
        );
    }
}

/// `region_budget` never lets the charged counter cross the threshold
/// before the exact one would: with a small threshold, `should_collect`
/// turns true on exactly the allocation that makes the exact count reach
/// it.
#[test]
fn a_region_never_brings_a_collection_forward() {
    for threshold in [1usize, 16, 100, 1000, 4096, 5000] {
        let mut heap = TaggedHeap::new();
        heap.set_gc_threshold(threshold);
        for i in 0..400 {
            cons(&mut heap, i);
            let exact_over = heap.bytes_since_gc_exact() >= threshold;
            assert_eq!(
                heap.should_collect(),
                exact_over,
                "threshold {threshold}, cons {i}: charged {} exact {}",
                heap.bytes_since_gc(),
                heap.bytes_since_gc_exact()
            );
            if exact_over {
                break;
            }
        }
    }
}

/// `garbage-collect-maybe`'s FACTOR test and the profiler read the exact
/// count, which a reset banks exactly.
#[test]
fn a_reset_banks_exactly_what_was_handed_out() {
    let mut heap = TaggedHeap::new();
    for i in 0..10 {
        cons(&mut heap, i);
    }
    assert_eq!(heap.bytes_since_gc_exact(), 10 * size_of::<ConsCell>());
    heap.reset_bytes_since_gc();
    assert!(!heap.alloc_regions_open(), "a reset closes the region");
    assert_eq!(heap.bytes_since_gc(), 0);
    assert_eq!(
        heap.total_allocated_bytes(),
        (10 * size_of::<ConsCell>()) as u64
    );
}

/// A region granted while the heap allocates black is pre-marked; when the
/// phase ends the region closes, its unused tail unmarked, and a region
/// granted after is white.
#[test]
fn black_follows_the_region_across_the_phase_flags() {
    let mut heap = TaggedHeap::new();
    let white = cons(&mut heap, 0);
    assert!(!is_black(&heap, white));

    heap.set_sweep_in_progress_for_test(true);
    let during_sweep = cons(&mut heap, 1);
    assert!(is_black(&heap, during_sweep));
    let (cur, lim) = heap.cons_region_for_test();
    assert!(lim > cur, "the region has an unused tail");
    let tail: Vec<usize> = (cur..lim).step_by(size_of::<ConsCell>()).collect();
    assert!(tail.iter().all(|&a| addr_marked(&heap, a)), "pre-marked");
    heap.set_sweep_in_progress_for_test(false);
    assert!(
        is_black(&heap, during_sweep),
        "a handed-out cell stays black"
    );
    assert!(
        tail.iter().all(|&a| !addr_marked(&heap, a)),
        "the unused tail is unmarked at close"
    );

    // SAFETY: serial test heap; no concurrent marker has been launched and none can run during the call.
    unsafe { heap.set_concurrent_active_for_test(true) };
    let during_mark = heap.list_from_slice(&[TaggedValue::fixnum(1); 1000]);
    let mut cursor = during_mark;
    while !cursor.is_nil() {
        assert!(
            is_black(&heap, cursor),
            "a list built during a mark is black"
        );
        cursor = unsafe { (*cursor.as_cons_ptr().unwrap()).cdr() };
    }
    // SAFETY: serial test heap; no concurrent marker has been launched and none can run during the call.
    unsafe { heap.set_concurrent_active_for_test(false) };

    let after = cons(&mut heap, 2);
    assert!(!is_black(&heap, after));
    // Bits at or above a block's cursor are never set.
    for block in &heap.cons_blocks {
        let used = block.next_index();
        let marked_at_or_above = (used..CONS_BLOCK_SIZE).any(|i| {
            let cell = unsafe { block.cells_ptr().add(i) };
            block.is_marked_ptr(cell)
        });
        assert!(!marked_at_or_above, "a mark past the bump cursor");
    }
}

/// Every collector entry closes the open region before it looks at the
/// heap, and each phase flip closes before it flips.
#[test]
fn every_collector_entry_closes_the_region() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    let root = cons(&mut heap, 0);
    let open = |heap: &mut TaggedHeap| {
        cons(heap, 1);
        assert!(heap.alloc_regions_open());
    };

    open(&mut heap);
    heap.collect_rooted(std::iter::once(root));
    assert!(!heap.alloc_regions_open(), "collect_exact");

    open(&mut heap);
    heap.reset_bytes_since_gc();
    assert!(!heap.alloc_regions_open(), "reset_bytes_since_gc");

    // A concurrent cycle, a region open at each step.
    open(&mut heap);
    heap.concurrent_begin();
    assert!(!heap.alloc_regions_open(), "concurrent_begin (parity flip)");
    heap.seed_root(root);
    open(&mut heap);
    heap.launch_concurrent_mark();
    assert!(!heap.alloc_regions_open(), "launch_concurrent_mark");
    open(&mut heap);
    while !heap.concurrent_mark_done() {
        std::thread::yield_now();
    }
    heap.join_concurrent_mark();
    assert!(!heap.alloc_regions_open(), "join_concurrent_mark");
    heap.reseed_runtime_and_remembered_roots();
    heap.seed_root(root);
    heap.incremental_drain_all();
    open(&mut heap);
    let bytes_before = heap.live_bytes();
    heap.incremental_finish_for_test(bytes_before, std::time::Instant::now());
    assert!(!heap.alloc_regions_open(), "incremental_finish");
    assert!(heap.sweep_in_progress());
    open(&mut heap);
    heap.incremental_sweep_slice_for_test(0);
    assert!(!heap.alloc_regions_open(), "incremental_sweep_slice");
    open(&mut heap);
    heap.finish_incremental_sweep_now_for_test();
    assert!(!heap.alloc_regions_open(), "finish_incremental_sweep");
    assert!(!heap.sweep_in_progress());
    assert_eq!(
        unsafe { (*root.as_cons_ptr().unwrap()).load_car() },
        TaggedValue::fixnum(0)
    );
}

/// Conses allocated across a concurrent mark, its termination and every
/// slice of the deferred sweep: each live cons survives with its contents,
/// no cell is handed out twice while live, and the sweep's live recount is
/// exact.
#[test]
fn allocation_across_a_concurrent_cycle_keeps_every_live_cons() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    // Enough blocks that the deferred sweep takes several slices.
    let mut root = TaggedValue::NIL;
    for i in 0..(3 * CONS_BLOCK_SIZE) as i64 {
        let garbage = cons(&mut heap, -i);
        let _ = garbage;
        if i % 3 == 0 {
            root = heap.alloc_cons(TaggedValue::fixnum(i), root);
        }
    }
    heap.collect_rooted(std::iter::once(root)); // the bootstrap cycle
    let mut live: Vec<TaggedValue> = Vec::new();
    let keep = |heap: &mut TaggedHeap, live: &mut Vec<TaggedValue>, n: i64| {
        for i in 0..n {
            let c = heap.alloc_cons(TaggedValue::fixnum(i), TaggedValue::fixnum(-i));
            live.push(c);
            cons(heap, 7); // garbage between the live ones
        }
    };
    heap.concurrent_begin();
    heap.seed_root(root);
    heap.launch_concurrent_mark();
    keep(&mut heap, &mut live, 500);
    while !heap.concurrent_mark_done() {
        keep(&mut heap, &mut live, 5);
        std::thread::yield_now();
    }
    heap.join_concurrent_mark();
    heap.reseed_runtime_and_remembered_roots();
    heap.seed_root(root);
    for &c in &live {
        heap.seed_root(c);
    }
    heap.incremental_drain_all();
    let bytes_before = heap.live_bytes();
    heap.incremental_finish_for_test(bytes_before, std::time::Instant::now());
    while heap.sweep_in_progress() {
        keep(&mut heap, &mut live, 50);
        heap.incremental_sweep_slice_for_test(1);
    }
    let addrs: std::collections::HashSet<usize> = live.iter().map(|c| cell_addr(*c)).collect();
    assert_eq!(addrs.len(), live.len(), "a live cell was handed out twice");
    let mut per_n: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    for &c in &live {
        let (car, cdr) = unsafe {
            let p = c.as_cons_ptr().unwrap();
            ((*p).load_car(), (*p).cdr())
        };
        let n = car.as_fixnum().expect("car intact");
        assert_eq!(cdr, TaggedValue::fixnum(-n), "cdr intact");
        *per_n.entry(n).or_default() += 1;
    }
    // The recount the sweep finished with matches the marks.
    heap.close_alloc_regions();
    let recount: usize = heap.cons_blocks.iter().map(ConsBlock::count_marked).sum();
    assert_eq!(heap.cons_live_count, recount);
    // Everything live survives a full collection too.
    let mut roots = live.clone();
    roots.push(root);
    heap.collect_rooted(roots.into_iter());
    for &c in &live {
        let car = unsafe { (*c.as_cons_ptr().unwrap()).load_car() };
        assert!(car.is_fixnum(), "survived the stop-the-world cycle");
    }
}

/// The layout census closes the region, then counts it exactly.
#[test]
fn the_layout_census_is_exact_after_closing() {
    let mut heap = TaggedHeap::new();
    for i in 0..5 {
        cons(&mut heap, i);
    }
    heap.close_alloc_regions();
    let stats = heap.layout_stats();
    assert_eq!(stats.cons.live_slots, 5);
    assert_eq!(stats.cons.bumped_slots, 5);
}

// ---- float regions ----

fn float_addr(value: TaggedValue) -> usize {
    value.as_float_ptr().expect("a float") as usize
}

fn float_counts(heap: &TaggedHeap) -> (u64, usize, usize) {
    (
        heap.memory_use_counts_snapshot()[MemoryUseCountSlot::Floats.index()],
        heap.allocated_count(),
        heap.bytes_since_gc_exact(),
    )
}

/// A fresh heap's float regions bump a new page's tail in order; every
/// reserved slot has its alloc bit and a full header born at the current
/// parity from the grant on, handed out or not.
#[test]
fn float_regions_bump_a_page_tail_with_headers_written_at_grant() {
    let mut heap = TaggedHeap::new();
    let first = heap.alloc_float(1.5);
    let (cur, lim) = heap.float_region_for_test();
    assert_eq!(cur, float_addr(first) + FLOAT_SLOT_BYTES);
    assert_eq!(
        lim - float_addr(first),
        FLOAT_REGION_MAX_SLOTS * FLOAT_SLOT_BYTES
    );
    assert_eq!(first.xfloat(), 1.5);
    let page = &heap.float_arena.pages[0];
    assert_eq!(page.next_index(), FLOAT_REGION_MAX_SLOTS);
    assert_eq!(page.allocated(), FLOAT_REGION_MAX_SLOTS);
    for index in 0..FLOAT_REGION_MAX_SLOTS {
        assert!(page.is_allocated(index));
        let header = unsafe { &*(page.slot_ptr(index) as *const GcHeader) };
        assert_eq!(header.kind(), HeapObjectKind::Float);
        assert!(!header.is_tenured());
        assert!(header.is_marked_at(heap.mark_parity), "born at parity");
    }
    let mut prev = float_addr(first);
    for i in 1..(2 * FLOAT_REGION_MAX_SLOTS) {
        let f = heap.alloc_float(i as f64);
        assert_eq!(float_addr(f), prev + FLOAT_SLOT_BYTES, "float {i} follows");
        assert_eq!(f.xfloat(), i as f64);
        prev = float_addr(f);
    }
    heap.close_alloc_regions();
    heap.assert_object_arenas_coherent();
}

/// Closing gives the unhanded slots back: a page tail rewinds its cursor
/// and clears their bits; a free-list run goes back on the page's list
/// (descending, as the sweep leaves it) and the page rejoins the partial
/// chain.
#[test]
fn closing_a_float_region_gives_its_tail_back() {
    let mut heap = TaggedHeap::new();
    let a = heap.alloc_float(1.0);
    heap.alloc_float(2.0);
    heap.close_alloc_regions();
    let page = &heap.float_arena.pages[0];
    assert_eq!(page.next_index(), 2, "the bump tail rewound");
    assert_eq!(page.allocated(), 2);
    assert!(!page.is_allocated(2));
    let c = heap.alloc_float(3.0);
    assert_eq!(float_addr(c), float_addr(a) + 2 * FLOAT_SLOT_BYTES);

    // A free-list run: keep 0..4 and 10..16, reclaim 4..10.
    let mut heap = TaggedHeap::new();
    let floats: Vec<TaggedValue> = (0..16).map(|i| heap.alloc_float(i as f64)).collect();
    let kept: Vec<TaggedValue> = floats
        .iter()
        .enumerate()
        .filter(|(i, _)| !(4..10).contains(i))
        .map(|(_, f)| *f)
        .collect();
    heap.collect_rooted(kept.iter().copied());
    let page = &heap.float_arena.pages[0];
    assert_eq!(
        page.collect_free_slots_for_test(),
        vec![4, 5, 6, 7, 8, 9],
        "free bitmap tracks reclaimed slots 4..10"
    );
    let got = heap.alloc_float(99.0);
    assert_eq!(
        float_addr(got),
        float_addr(floats[4]),
        "the run ascends from its bottom"
    );
    let (cur, lim) = heap.float_region_for_test();
    assert_eq!(cur, float_addr(floats[5]));
    assert_eq!(lim, float_addr(floats[10]));
    assert_eq!(heap.float_arena.partial_head, PAGE_NONE, "the page drained");
    heap.close_alloc_regions();
    let page = &heap.float_arena.pages[0];
    assert!(page.on_partial(), "the page is back on the partial chain");
    assert_eq!(page.collect_free_slots_for_test(), vec![5, 6, 7, 8, 9]);
    heap.assert_object_arenas_coherent();
    for (i, f) in floats.iter().enumerate() {
        if !(4..10).contains(&i) {
            assert_eq!(f.xfloat(), i as f64, "survivor {i} intact");
        }
    }
    assert_eq!(got.xfloat(), 99.0);
}

/// The float counter views are exact with the region open or closed.
#[test]
fn the_float_counter_views_are_exact() {
    for n in [1usize, 63, 64, 65, 200] {
        let mut heap = TaggedHeap::new();
        let before = float_counts(&heap);
        for i in 0..n {
            heap.alloc_float(i as f64);
        }
        let want = (
            before.0 + n as u64,
            before.1 + n,
            before.2 + n * size_of::<FloatObj>(),
        );
        assert_eq!(float_counts(&heap), want, "{n} floats, region open");
        heap.close_alloc_regions();
        assert_eq!(float_counts(&heap), want, "{n} floats, region closed");
    }
}

/// Floats born during a concurrent mark and across the deferred sweep's
/// slices survive (born at the flipped parity); what the sweep frees is
/// only what was garbage before the mark.
#[test]
fn float_allocation_across_a_concurrent_cycle_keeps_every_live_float() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    let mut root = TaggedValue::NIL;
    for i in 0..4000 {
        let f = heap.alloc_float(i as f64);
        if i % 4 == 0 {
            root = heap.alloc_cons(f, root);
        }
    }
    heap.collect_rooted(std::iter::once(root));
    let mut live: Vec<TaggedValue> = Vec::new();
    let keep = |heap: &mut TaggedHeap, live: &mut Vec<TaggedValue>, n: usize| {
        for _ in 0..n {
            let v = live.len() as f64 + 0.5;
            live.push(heap.alloc_float(v));
            heap.alloc_float(-1.0); // garbage
        }
    };
    heap.concurrent_begin();
    heap.seed_root(root);
    heap.launch_concurrent_mark();
    keep(&mut heap, &mut live, 300);
    while !heap.concurrent_mark_done() {
        keep(&mut heap, &mut live, 3);
        std::thread::yield_now();
    }
    heap.join_concurrent_mark();
    heap.reseed_runtime_and_remembered_roots();
    heap.seed_root(root);
    heap.incremental_drain_all();
    let bytes_before = heap.live_bytes();
    heap.incremental_finish_for_test(bytes_before, std::time::Instant::now());
    while heap.sweep_in_progress() {
        keep(&mut heap, &mut live, 20);
        heap.incremental_sweep_slice_for_test(1);
    }
    let addrs: std::collections::HashSet<usize> = live.iter().map(|f| float_addr(*f)).collect();
    assert_eq!(addrs.len(), live.len(), "a live float's slot was reused");
    for (i, f) in live.iter().enumerate() {
        assert_eq!(f.xfloat(), i as f64 + 0.5, "live float {i} intact");
    }
    heap.assert_object_arenas_coherent();
}

/// Promotion never tenures a region's unhanded slots or retires a page for
/// them: `promote_and_blacken_world_stopped` closes the regions first.
#[test]
fn promotion_does_not_tenure_a_regions_reserved_slots() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    let _image = super::fake_image::FakeImage::leak(false).register_cons(&mut heap);
    let kept: Vec<TaggedValue> = (0..3).map(|i| heap.alloc_float(i as f64)).collect();
    let (cur, lim) = heap.float_region_for_test();
    assert!(lim > cur);
    // SAFETY: serial fixture; sole owner, no marker, no callback.
    unsafe {
        StoppedWorldProof::with_stopped_world(&mut heap, |heap, stopped| {
            heap.promote_and_blacken_world_stopped(stopped)
        })
    };
    assert!(!heap.alloc_regions_open());
    let page = &heap.float_arena.pages[0];
    assert_eq!(page.allocated(), 3, "only the handed-out floats remain");
    assert!(!page.is_retired());
    for f in &kept {
        // Runtime survivors: tenured old in GEN1, still young in GEN0.
        assert_eq!(heap.value_is_tenured(*f), true);
    }
    for index in 3..FLOAT_REGION_MAX_SLOTS {
        assert!(
            !page.is_allocated(index),
            "reserved slot {index} was freed, not tenured"
        );
    }
}

/// 区间链表清扫：全死（除单哨兵）的大段连续死槽合并为单个区间头，写头开销 O(1)。
#[test]
fn interval_freelist_sweep_coalesces_contiguous_dead_cells_into_one_interval() {
    let mut block = ConsBlock::new();
    let (first, granted) = block.reserve_tail(CONS_BLOCK_SIZE);
    assert_eq!((first, granted), (0, CONS_BLOCK_SIZE));
    let mut head = std::ptr::null_mut();
    let live = block.sweep(&mut head);
    assert_eq!(live, 0);
    assert_eq!(head, block.cells_ptr());
    let (len_bytes, next) = unsafe { ConsCell::decode_free_interval(head) };
    assert_eq!(len_bytes, CONS_BLOCK_SIZE * size_of::<ConsCell>());
    assert!(next.is_null(), "整块连续死槽应合并为单个尾区间");
}

/// 棋盘格碎片块：64 个 1-cell 碎洞被 64 个活对象隔开，单次 refill 即可跨洞内联消费完，
/// 且全程精确记账视图（`counts`）一步不差。
#[test]
fn interval_freelist_checkerboard_hops_without_refills_and_keeps_exact_counts() {
    let mut heap = TaggedHeap::new();
    // 128 格：偶数位保留活对象，奇数位全部死亡（64 个 1-cell 孤立碎洞）。
    let cells: Vec<TaggedValue> = (0..128).map(|i| cons(&mut heap, i)).collect();
    let kept: Vec<TaggedValue> = cells
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 0)
        .map(|(_, c)| *c)
        .collect();
    heap.collect_rooted(kept.iter().copied());

    let refills_before = heap.region_stats.cons_refills();
    let base_counts = counts(&heap);
    for step in 0..64usize {
        let got = cons(&mut heap, 1000 + step as i64);
        assert_eq!(
            cell_addr(got),
            cell_addr(cells[step * 2 + 1]),
            "第 {step} 次分配应精确落入奇数碎洞 {}",
            step * 2 + 1
        );
        assert_eq!(
            heap.region_stats.cons_refills(),
            refills_before + 1,
            "跨过第 {step} 个活对象空洞不得触发额外 refill"
        );
        let expected = (
            base_counts.0 + (step + 1) as u64,
            base_counts.1 + step + 1,
            base_counts.2 + (step + 1) * size_of::<ConsCell>(),
            base_counts.3 + step + 1,
        );
        assert_eq!(counts(&heap), expected, "step {step} 精确记账视图必须一致");
    }
    assert_eq!(heap.cons_next_interval_for_test(), 0);
    // 校验 64 个活对象丝毫未损。
    for (idx, val) in kept.iter().enumerate() {
        assert_eq!(
            unsafe { (*val.as_cons_ptr().unwrap()).car() },
            TaggedValue::fixnum((idx * 2) as i64)
        );
    }
}

/// 多区间 region 在区间中段以及恰好在区间边界（`tail_unused == 0 && next_iv != 0`）关闭后，
/// 正确退款、归还全部剩余区间，并在重开后按序无重无漏继续分配。
#[test]
fn interval_freelist_partial_and_boundary_close_returns_all_remaining_intervals() {
    let mut heap = TaggedHeap::new();
    // 构造 3 段空洞：[2..5) (3格), [6..10) (4格), [12..17) (5格) -> 共 12 个空闲格。
    let cells: Vec<TaggedValue> = (0..20).map(|i| cons(&mut heap, i)).collect();
    let kept: Vec<TaggedValue> = cells
        .iter()
        .enumerate()
        .filter(|(i, _)| !((2..5).contains(i) || (6..10).contains(i) || (12..17).contains(i)))
        .map(|(_, c)| *c)
        .collect();
    heap.collect_rooted(kept.iter().copied());

    // 1. 消费第 1 段中的 2 格（2, 3），在区间中段（剩余 4 + [6..10) + [12..17)）关闭。
    let c0 = cons(&mut heap, 100);
    let c1 = cons(&mut heap, 101);
    assert_eq!(cell_addr(c0), cell_addr(cells[2]));
    assert_eq!(cell_addr(c1), cell_addr(cells[3]));
    let expected_after_2 = counts(&heap);
    heap.close_alloc_regions();
    assert_eq!(heap.cons_region_for_test(), (0, 0));
    assert_eq!(heap.cons_next_interval_for_test(), 0);
    assert_eq!(counts(&heap), expected_after_2);
    assert_eq!(free_list(&heap).len(), 10);
    heap.cons_allocator.verify();

    // 2. 重开并恰好消耗完第 1 段残余的最后 1 格（cell 4），在 `cur == lim && next_iv != 0` 边界关闭。
    let c2 = cons(&mut heap, 102);
    assert_eq!(cell_addr(c2), cell_addr(cells[4]));
    let (cur, lim) = heap.cons_region_for_test();
    assert_eq!(cur, lim, "第一段已用尽，处于区间边界");
    assert_eq!(heap.cons_next_interval_for_test(), cell_addr(cells[6]));
    let expected_after_3 = counts(&heap);
    heap.close_alloc_regions();
    assert_eq!(heap.cons_region_for_test(), (0, 0));
    assert_eq!(heap.cons_next_interval_for_test(), 0);
    assert_eq!(counts(&heap), expected_after_3);
    assert_eq!(free_list(&heap).len(), 9);
    heap.cons_allocator.verify();

    // 3. 重开消耗剩余全部 9 格（[6..10) 与 [12..17)），验证顺序与唯一性。
    let expected_slots = [6usize, 7, 8, 9, 12, 13, 14, 15, 16];
    let refills_before = heap.region_stats.cons_refills();
    for (idx, slot) in expected_slots.iter().enumerate() {
        let got = cons(&mut heap, 200 + idx as i64);
        assert_eq!(cell_addr(got), cell_addr(cells[*slot]));
    }
    assert_eq!(heap.region_stats.cons_refills(), refills_before + 1);
    heap.close_alloc_regions();
    heap.cons_allocator.verify();
}

/// 延迟清扫期（`sweep_in_progress`）借出多区间黑分配 region：
/// 中途关闭后，已发出格保持 marked，未发尾部与未消费后续区间全部反标黑，中间活格不受影响。
#[test]
fn interval_freelist_deferred_sweep_premarks_and_unmarks_unused_intervals() {
    let mut heap = TaggedHeap::new();
    let cells: Vec<TaggedValue> = (0..32).map(|i| cons(&mut heap, i)).collect();
    // 保留 0..4, 10, 20..32；死洞：[4..10) 与 [11..20)。
    let kept: Vec<TaggedValue> = cells
        .iter()
        .enumerate()
        .filter(|(i, _)| *i < 4 || *i == 10 || *i >= 20)
        .map(|(_, c)| *c)
        .collect();
    heap.collect_rooted(kept.iter().copied());

    // 模拟处于延迟清扫期（所有死槽此时 unmarked，活槽 10 是 old 但先确保其 mark 位为 0 以检测误写）。
    heap.cons_blocks[0].clear_marks();
    heap.set_sweep_in_progress_for_test(true);

    // 消耗第 1 段前 2 格（4, 5），此时 [6..10) 与 [11..20) 都应被预标黑，而活格 10 绝不可被误标！
    let a = cons(&mut heap, 500);
    let b = cons(&mut heap, 501);
    assert_eq!(cell_addr(a), cell_addr(cells[4]));
    assert_eq!(cell_addr(b), cell_addr(cells[5]));
    assert!(is_black(&heap, a) && is_black(&heap, b));
    assert!(
        !addr_marked(&heap, cell_addr(cells[10])),
        "多区间预标黑绝不能越界标黑中间的活对象 10"
    );
    for idx in (6..10).chain(11..20) {
        assert!(addr_marked(&heap, cell_addr(cells[idx])), "预留槽 {idx} 应已预标黑");
    }

    // 结束延迟清扫关闭 region：已发 4, 5 保持 marked，未用 [6..10) 与 [11..20) 全部反标黑。
    heap.set_sweep_in_progress_for_test(false);
    assert!(is_black(&heap, a) && is_black(&heap, b));
    for idx in (6..10).chain(11..20) {
        assert!(!addr_marked(&heap, cell_addr(cells[idx])), "归还槽 {idx} 必须已反标黑");
    }
    heap.cons_allocator.verify();
}

/// 并发标记期（`concurrent_mark_running`）在碎片块跨多个活格分配并引用白色子对象：
/// 经过完整并发标记收口与清扫后，跨区间新分配的 cons 及其子引用全部存活，中间既有活对象完好。
#[test]
fn interval_freelist_concurrent_black_mark_preserves_children_across_hopped_intervals() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    // 构造 64 格棋盘格碎片（32 个活对象、32 个 1-cell 孤立空洞）。
    let cells: Vec<TaggedValue> = (0..64).map(|i| cons(&mut heap, i)).collect();
    let kept: Vec<TaggedValue> = cells
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 0)
        .map(|(_, c)| *c)
        .collect();
    heap.collect_rooted(kept.iter().copied());

    // 启动并发标记，把 kept 设为根。
    heap.concurrent_begin();
    for &k in &kept {
        heap.seed_root(k);
    }
    heap.launch_concurrent_mark();

    // 在并发窗口内从棋盘格碎片块跨过 20 个活格连续分配 20 个黑 cons，每个携带一个白色堆字符串子引用。
    let refills_before = heap.region_stats.cons_refills();
    let mut newborn_list = TaggedValue::NIL;
    for i in 0..20usize {
        let s = heap.alloc_string(crate::heap_types::LispString::from_utf8(&format!(
            "iv-black-{i}"
        )));
        newborn_list = heap.alloc_cons(s, newborn_list);
    }
    assert_eq!(
        heap.region_stats.cons_refills(),
        refills_before + 1,
        "并发标记期跨 20 个碎洞分配也应仅触发 1 次 refill"
    );

    while !heap.concurrent_mark_done() {
        std::thread::yield_now();
    }
    heap.join_concurrent_mark();
    heap.reseed_runtime_and_remembered_roots();
    for &k in &kept {
        heap.seed_root(k);
    }
    heap.seed_root(newborn_list);
    heap.incremental_drain_all();
    let bytes_before = heap.live_bytes();
    heap.incremental_finish_for_test(bytes_before, std::time::Instant::now());
    while heap.sweep_in_progress() {
        heap.incremental_sweep_slice_for_test(4);
    }

    // 验证所有新生 cons 及其引用的字符串全部存活且内容完整。
    let mut cur = newborn_list;
    for i in (0..20usize).rev() {
        let ptr = cur.as_cons_ptr().expect("newborn cons must survive");
        let car = unsafe { (*ptr).car() };
        assert!(!car.is_dead());
        assert_eq!(car.as_utf8_str(), Some(format!("iv-black-{i}").as_str()));
        cur = unsafe { (*ptr).cdr() };
    }
    assert!(cur.is_nil());
    // 验证所有旧活格丝毫未损。
    for (idx, val) in kept.iter().enumerate() {
        assert_eq!(
            unsafe { (*val.as_cons_ptr().unwrap()).car() },
            TaggedValue::fixnum((idx * 2) as i64)
        );
    }
}
