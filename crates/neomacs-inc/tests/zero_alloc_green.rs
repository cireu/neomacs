//! 独立集成测试二进制：使用专用 `#[global_allocator]`（`CountingAllocator`）
//! 严格实测反例 C4（`PullDemandInterp` Green 命中 0 次计算闭包调用、0 次堆分配、0 字节分配）
//! 与 `zst` 编译期零字节闭包防回归断言。

use neomacs_inc::{
    AtomicDepSource, AtomicDepToken, CoreAlgebra, Inc, IncAlgebra, IncError, IncSignal, IncSlot,
    PullDemandInterp, RevClock, zst,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

struct CountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));
    let calls = ALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, calls, bytes)
}

type Pull = PullDemandInterp<AtomicDepToken, &'static str, IncError>;

#[test]
fn c4_pull_demand_green_memo_join_map_is_strictly_zero_alloc_and_zero_calls() {
    let dep_face = AtomicDepSource::new();
    let dep_var = AtomicDepSource::new();

    let mut face_slot: IncSlot<Arc<Vec<u8>>, AtomicDepToken, u64> = IncSlot::new();
    let mut var_slot: IncSlot<u64, AtomicDepToken, u64> = IncSlot::new();

    // 1. 冷启动预热一次，使两个槽位进入 Green 态。
    let mut rev_clock = RevClock::new();
    let mut interp = Pull::new(rev_clock.advance());
    let c = Inc::<Pull>::NEW;
    let init_res = interp.eval(c.map(
        c.join(
            c.memo(&mut face_slot, |v| Some(v.len() as u64), || {
                c.map(c.depend(dep_face.token()), |()| Arc::new(vec![0xABu8; 4096]))
            }),
            c.memo(&mut var_slot, |v| Some(*v), || {
                c.map(c.depend(dep_var.token()), |()| 42u64)
            }),
        ),
        |(f, v)| (f.epoch, v.epoch, f.value.len(), v.value),
    ));
    assert_eq!(init_res, IncSignal::Ready((1, 1, 4096, 42)));

    // 2. Green 命中路径：即使闭包内有昂贵 Vec 分配，必须 0 次闭包调用、0 次堆分配、0 字节！
    interp.set_rev_lease(rev_clock.advance());
    let face_calls = Cell::new(0usize);
    let var_calls = Cell::new(0usize);

    let (green_res, alloc_calls, alloc_bytes) = measure_allocs(|| {
        let faces = c.memo(&mut face_slot, |v| Some(v.len() as u64), || {
            face_calls.set(face_calls.get() + 1);
            c.map(c.depend(dep_face.token()), |()| {
                Arc::new(vec![0xFFu8; 1024 * 1024])
            })
        });
        let vars = c.memo(&mut var_slot, |v| Some(*v), || {
            var_calls.set(var_calls.get() + 1);
            c.map(c.depend(dep_var.token()), |()| 99u64)
        });
        interp.eval(c.map(
            c.join(faces, vars),
            zst(
                |(f, v): (neomacs_inc::MemoVal<Arc<Vec<u8>>>, neomacs_inc::MemoVal<u64>)| {
                    (f.changed, v.changed, f.epoch, v.epoch, f.value.len(), v.value)
                },
            ),
        ))
    });

    assert_eq!(green_res, IncSignal::Ready((false, false, 1, 1, 4096, 42)));
    assert_eq!(face_calls.get(), 0, "Green 命中不得调用 face 计算闭包");
    assert_eq!(var_calls.get(), 0, "Green 命中不得调用 var 计算闭包");
    assert_eq!(
        (alloc_calls, alloc_bytes),
        (0, 0),
        "PullDemandInterp Green 快路径必须严格 0 次堆分配、0 字节（实测 calls={alloc_calls}, bytes={alloc_bytes}）"
    );
}
