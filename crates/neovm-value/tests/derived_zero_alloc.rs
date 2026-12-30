//! 独立集成测试：验证 `neovm_value::tagged::watch::DerivedSlot` 与 `PullDemandInterp`
//! 在 99% Green 快路径上严格 0 次堆分配、0 字节分配、0 次闭包重算。

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use neomacs_inc::{IncError, IncSignal, MemoVal, PullDemandInterp, RevClock};
use neovm_value::tagged::watch::{DepGuard, DepRegistrar, DerivedQuery, DerivedSlot, WatchSignal};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let out = f();
    TRACKING.store(false, Ordering::SeqCst);
    (
        out,
        ALLOC_CALLS.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

static STATIC_CLOCK: AtomicU64 = AtomicU64::new(100);

struct ParityQuery;

struct ParityInput<'a> {
    sig: &'a WatchSignal,
    raw: u64,
    calls: &'a Cell<usize>,
}

impl DerivedQuery for ParityQuery {
    type Input<'a> = ParityInput<'a>;
    type Output = u64;
    type CutoffKey = u64;

    fn cutoff_key(output: &Self::Output) -> Option<Self::CutoffKey> {
        Some(*output)
    }

    fn compute(input: Self::Input<'_>, reg: &mut DepRegistrar<'_>) -> Option<Self::Output> {
        input.calls.set(input.calls.get() + 1);
        reg.subscribe_signal(input.sig);
        reg.watch_static_epoch(&STATIC_CLOCK);
        Some(input.raw & 1)
    }
}

#[test]
fn derived_slot_green_fast_paths_allocate_zero_bytes() {
    let sig = WatchSignal::new();
    let calls = Cell::new(0);
    let mut slot = DerivedSlot::<ParityQuery>::new();
    let mut rev_clock = RevClock::new();
    let mut interp = PullDemandInterp::<DepGuard, (), IncError<()>>::new(rev_clock.advance());

    // 冷启动计算一次。
    let first = slot
        .get_or_compute(ParityInput {
            sig: &sig,
            raw: 42,
            calls: &calls,
        })
        .expect("cold compute");
    assert_eq!(*first.0, 0);
    assert_eq!(first.1, 1);
    assert_eq!(calls.get(), 1);

    // 1. 借用快路径 `get_or_compute`：连续 256 次 Green 命中必须严格 (0 calls, 0 bytes)。
    let (hits_borrow, allocs_1, bytes_1) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..256 {
            let (v, epoch) = slot
                .get_or_compute(ParityInput {
                    sig: &sig,
                    raw: 42,
                    calls: &calls,
                })
                .expect("green borrow");
            acc += *v + epoch;
        }
        acc
    });
    assert_eq!(hits_borrow, 256);
    assert_eq!(calls.get(), 1, "Green 命中不得重算");
    assert_eq!(
        (allocs_1, bytes_1),
        (0, 0),
        "DerivedSlot::get_or_compute Green 快路径必须严格 0 堆分配"
    );

    // 2. 所有权降级快路径 `get_or_compute_owned`：Green 命中严格 0 堆分配。
    let (hits_owned, allocs_2, bytes_2) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..256 {
            let out = slot
                .get_or_compute_owned(ParityInput {
                    sig: &sig,
                    raw: 42,
                    calls: &calls,
                })
                .expect("green owned");
            assert!(out.cached && !out.changed);
            acc += out.value + out.epoch;
        }
        acc
    });
    assert_eq!(hits_owned, 256);
    assert_eq!(calls.get(), 1);
    assert_eq!(
        (allocs_2, bytes_2),
        (0, 0),
        "DerivedSlot::get_or_compute_owned Green 快路径必须严格 0 堆分配"
    );

    // 3. Tagless Final `PullDemandInterp` 路径 `eval_pull`：Green 命中严格 0 堆分配。
    let (hits_pull, allocs_3, bytes_3) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..256 {
            let res = slot.eval_pull(
                &mut interp,
                ParityInput {
                    sig: &sig,
                    raw: 42,
                    calls: &calls,
                },
            );
            assert_eq!(
                res,
                IncSignal::Ready(MemoVal {
                    value: 0,
                    changed: false,
                    epoch: 1,
                })
            );
            acc += 1;
        }
        acc
    });
    assert_eq!(hits_pull, 256);
    assert_eq!(calls.get(), 1);
    assert_eq!(
        (allocs_3, bytes_3),
        (0, 0),
        "DerivedSlot::eval_pull Green 快路径必须严格 0 堆分配"
    );

    // 4. 上游信号变脏 + 弃值保 cutoff_key，重算等价值仍触发 Early Cutoff 且不推下游信号。
    let downstream_before = slot.output_signal().epoch();
    sig.bump();
    assert!(slot.drop_value_keep_cutoff_if_stale());
    assert!(slot.peek_value().is_none());
    assert_eq!(slot.peek_cutoff_key(), Some(&0));

    interp.set_rev_lease(rev_clock.advance());
    let res_cutoff = slot.eval_pull(
        &mut interp,
        ParityInput {
            sig: &sig,
            raw: 44, // 仍为偶数
            calls: &calls,
        },
    );
    assert_eq!(
        res_cutoff,
        IncSignal::Ready(MemoVal {
            value: 0,
            changed: false,
            epoch: 1,
        })
    );
    assert_eq!(calls.get(), 2);
    assert_eq!(slot.output_signal().epoch(), downstream_before);
}
