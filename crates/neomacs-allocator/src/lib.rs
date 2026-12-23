//! Neomacs 全平台统一默认全局分配器（`mimalloc`）及可选的零锁分片内存剖析包装层。
//!
//! - 默认（未开启 `profiling` feature）：直接导出全平台统一的 `mimalloc::MiMalloc`，零运行时开销。
//! - 开启 `profiling` feature：将底层分配器包装为 [`ProfilingAllocator`]，使用 64 个
//!   缓存行对齐（64-byte aligned）的原子分片记录分配/释放字节数、次数及实时净占用，
//!   全程不使用 `std::thread_local!` 以彻底避免分配器初始化/线程析构重入死锁。

/// 全局堆分配汇总快照。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocTotals {
    /// 累计分配总字节数（含 realloc 扩容新尺寸）。
    pub alloc_bytes: u64,
    /// 累计释放总字节数（含 realloc 旧尺寸）。
    pub dealloc_bytes: u64,
    /// 当前实时净存活字节数（`alloc_bytes.saturating_sub(dealloc_bytes)`）。
    pub live_bytes: u64,
    /// 进程启动以来观测到的峰值净存活字节数。
    pub peak_live_bytes: u64,
    /// 累计 `alloc` / `alloc_zeroed` 成功次数。
    pub alloc_count: u64,
    /// 累计 `dealloc` 次数。
    pub dealloc_count: u64,
    /// 累计 `realloc` 成功次数。
    pub realloc_count: u64,
}

/// 当前线程所属分片的分配快照，用于计算任意 Span 区间的 Native 堆分配增量。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThreadAllocSnapshot {
    pub alloc_bytes: u64,
    pub dealloc_bytes: u64,
    pub alloc_count: u64,
    pub dealloc_count: u64,
}

impl ThreadAllocSnapshot {
    /// 计算从 `earlier` 到 `self` 期间的增量（分配字节、净增字节、分配次数）。
    #[inline]
    pub fn delta_since(self, earlier: Self) -> (u64, i64, u64) {
        let d_alloc = self.alloc_bytes.saturating_sub(earlier.alloc_bytes);
        let d_dealloc = self.dealloc_bytes.saturating_sub(earlier.dealloc_bytes);
        let net = (d_alloc as i128 - d_dealloc as i128)
            .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        let d_count = self.alloc_count.saturating_sub(earlier.alloc_count);
        (d_alloc, net, d_count)
    }
}

/// 分配抽样回调函数签名：`(trigger_alloc_size, approx_live_bytes)`。
pub type AllocSampleHook = fn(usize, u64);

type InnerAllocator = mimalloc::MiMalloc;
const INNER_ALLOCATOR: InnerAllocator = mimalloc::MiMalloc;

#[cfg(not(feature = "profiling"))]
mod imp {
    use super::{AllocSampleHook, AllocTotals, INNER_ALLOCATOR, InnerAllocator, ThreadAllocSnapshot};

    pub type PlatformAllocator = InnerAllocator;
    pub const PLATFORM_ALLOCATOR: PlatformAllocator = INNER_ALLOCATOR;

    #[inline(always)]
    pub const fn is_profiling_compiled() -> bool {
        false
    }

    #[inline(always)]
    pub fn alloc_totals() -> AllocTotals {
        AllocTotals::default()
    }

    #[inline(always)]
    pub fn thread_alloc_snapshot() -> ThreadAllocSnapshot {
        ThreadAllocSnapshot::default()
    }

    #[inline(always)]
    pub fn set_alloc_sample_hook(_stride_bytes: u64, _hook: Option<AllocSampleHook>) {}
}

#[cfg(feature = "profiling")]
mod imp {
    use std::alloc::{GlobalAlloc, Layout};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};

    use super::{AllocSampleHook, AllocTotals, INNER_ALLOCATOR, ThreadAllocSnapshot};

    const SHARD_COUNT: usize = 64;
    const SHARD_MASK: usize = SHARD_COUNT - 1;
    /// 每跨过 64 KiB 刷新一次全局峰值，避免每次小分配争抢全局原子缓存行。
    const PEAK_REFRESH_QUANTUM: u64 = 64 * 1024;

    #[repr(align(64))]
    struct AllocShard {
        alloc_bytes: AtomicU64,
        dealloc_bytes: AtomicU64,
        alloc_count: AtomicU64,
        dealloc_count: AtomicU64,
        realloc_count: AtomicU64,
        peak_accum: AtomicU64,
        sample_accum: AtomicU64,
        in_hook: AtomicBool,
    }

    impl AllocShard {
        const fn new() -> Self {
            Self {
                alloc_bytes: AtomicU64::new(0),
                dealloc_bytes: AtomicU64::new(0),
                alloc_count: AtomicU64::new(0),
                dealloc_count: AtomicU64::new(0),
                realloc_count: AtomicU64::new(0),
                peak_accum: AtomicU64::new(0),
                sample_accum: AtomicU64::new(0),
                in_hook: AtomicBool::new(false),
            }
        }
    }

    static SHARDS: [AllocShard; SHARD_COUNT] = [const { AllocShard::new() }; SHARD_COUNT];
    static PEAK_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
    static SAMPLE_STRIDE_BYTES: AtomicU64 = AtomicU64::new(0);
    static SAMPLE_HOOK: AtomicPtr<AllocSampleHook> = AtomicPtr::new(ptr::null_mut());

    #[cfg(windows)]
    #[inline(always)]
    fn raw_thread_id() -> usize {
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        // Windows x64 下直接读取 TEB gs:[0x48]，无内核切换。
        unsafe { GetCurrentThreadId() as usize }
    }

    #[cfg(unix)]
    #[inline(always)]
    fn raw_thread_id() -> usize {
        unsafe { libc::pthread_self() as usize }
    }

    #[cfg(not(any(windows, unix)))]
    #[inline(always)]
    fn raw_thread_id() -> usize {
        0
    }

    #[inline(always)]
    fn current_shard() -> &'static AllocShard {
        let h = (raw_thread_id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let idx = ((h >> 58) as usize) & SHARD_MASK;
        &SHARDS[idx]
    }

    #[inline]
    fn compute_live_and_update_peak() -> (u64, u64, u64, u64, u64, u64) {
        let mut a_bytes = 0u64;
        let mut d_bytes = 0u64;
        let mut a_cnt = 0u64;
        let mut d_cnt = 0u64;
        let mut r_cnt = 0u64;
        for s in &SHARDS {
            a_bytes = a_bytes.wrapping_add(s.alloc_bytes.load(Ordering::Relaxed));
            d_bytes = d_bytes.wrapping_add(s.dealloc_bytes.load(Ordering::Relaxed));
            a_cnt = a_cnt.wrapping_add(s.alloc_count.load(Ordering::Relaxed));
            d_cnt = d_cnt.wrapping_add(s.dealloc_count.load(Ordering::Relaxed));
            r_cnt = r_cnt.wrapping_add(s.realloc_count.load(Ordering::Relaxed));
        }
        let live = a_bytes.saturating_sub(d_bytes);
        let prev_peak = PEAK_LIVE_BYTES.fetch_max(live, Ordering::Relaxed);
        let peak = prev_peak.max(live);
        (a_bytes, d_bytes, live, peak, a_cnt, d_cnt)
    }

    #[inline]
    fn on_alloc_growth(shard: &'static AllocShard, added_bytes: usize) {
        if added_bytes == 0 {
            return;
        }
        let add = added_bytes as u64;
        let prev_peak_acc = shard.peak_accum.fetch_add(add, Ordering::Relaxed);
        if prev_peak_acc.wrapping_add(add) >= PEAK_REFRESH_QUANTUM {
            shard.peak_accum.store(0, Ordering::Relaxed);
            let _ = compute_live_and_update_peak();
        }

        let stride = SAMPLE_STRIDE_BYTES.load(Ordering::Relaxed);
        if stride == 0 {
            return;
        }
        let prev = shard.sample_accum.fetch_add(add, Ordering::Relaxed);
        let next = prev.wrapping_add(add);
        if next >= stride {
            shard.sample_accum.store(next % stride, Ordering::Relaxed);
            let hook_ptr = SAMPLE_HOOK.load(Ordering::Acquire);
            if !hook_ptr.is_null() && !shard.in_hook.swap(true, Ordering::Acquire) {
                let (_, _, live, _, _, _) = compute_live_and_update_peak();
                // SAFETY: `set_alloc_sample_hook` 仅存入经 `Box::into_raw` 泄漏的 `'static` 函数指针。
                let hook: AllocSampleHook = unsafe { *hook_ptr };
                hook(added_bytes, live);
                shard.in_hook.store(false, Ordering::Release);
            }
        }
    }

    /// 包装底层平台分配器的零锁剖析分配器。
    pub struct ProfilingAllocator;

    pub type PlatformAllocator = ProfilingAllocator;
    pub const PLATFORM_ALLOCATOR: PlatformAllocator = ProfilingAllocator;

    // SAFETY: 全部内存分配委托给底层 `INNER_ALLOCATOR`，计数仅操作无锁静态原子分片。
    unsafe impl GlobalAlloc for ProfilingAllocator {
        #[inline]
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { INNER_ALLOCATOR.alloc(layout) };
            if !ptr.is_null() {
                let shard = current_shard();
                let size = layout.size();
                shard.alloc_bytes.fetch_add(size as u64, Ordering::Relaxed);
                shard.alloc_count.fetch_add(1, Ordering::Relaxed);
                on_alloc_growth(shard, size);
            }
            ptr
        }

        #[inline]
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            let shard = current_shard();
            shard
                .dealloc_bytes
                .fetch_add(layout.size() as u64, Ordering::Relaxed);
            shard.dealloc_count.fetch_add(1, Ordering::Relaxed);
            unsafe { INNER_ALLOCATOR.dealloc(ptr, layout) };
        }

        #[inline]
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { INNER_ALLOCATOR.alloc_zeroed(layout) };
            if !ptr.is_null() {
                let shard = current_shard();
                let size = layout.size();
                shard.alloc_bytes.fetch_add(size as u64, Ordering::Relaxed);
                shard.alloc_count.fetch_add(1, Ordering::Relaxed);
                on_alloc_growth(shard, size);
            }
            ptr
        }

        #[inline]
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let new_ptr = unsafe { INNER_ALLOCATOR.realloc(ptr, layout, new_size) };
            if !new_ptr.is_null() {
                let shard = current_shard();
                let old_size = layout.size();
                shard
                    .alloc_bytes
                    .fetch_add(new_size as u64, Ordering::Relaxed);
                shard
                    .dealloc_bytes
                    .fetch_add(old_size as u64, Ordering::Relaxed);
                shard.realloc_count.fetch_add(1, Ordering::Relaxed);
                if new_size > old_size {
                    on_alloc_growth(shard, new_size - old_size);
                }
            }
            new_ptr
        }
    }

    #[inline(always)]
    pub const fn is_profiling_compiled() -> bool {
        true
    }

    pub fn alloc_totals() -> AllocTotals {
        let mut a_bytes = 0u64;
        let mut d_bytes = 0u64;
        let mut a_cnt = 0u64;
        let mut d_cnt = 0u64;
        let mut r_cnt = 0u64;
        for s in &SHARDS {
            a_bytes = a_bytes.wrapping_add(s.alloc_bytes.load(Ordering::Relaxed));
            d_bytes = d_bytes.wrapping_add(s.dealloc_bytes.load(Ordering::Relaxed));
            a_cnt = a_cnt.wrapping_add(s.alloc_count.load(Ordering::Relaxed));
            d_cnt = d_cnt.wrapping_add(s.dealloc_count.load(Ordering::Relaxed));
            r_cnt = r_cnt.wrapping_add(s.realloc_count.load(Ordering::Relaxed));
        }
        let live = a_bytes.saturating_sub(d_bytes);
        let peak = PEAK_LIVE_BYTES.fetch_max(live, Ordering::Relaxed).max(live);
        AllocTotals {
            alloc_bytes: a_bytes,
            dealloc_bytes: d_bytes,
            live_bytes: live,
            peak_live_bytes: peak,
            alloc_count: a_cnt,
            dealloc_count: d_cnt,
            realloc_count: r_cnt,
        }
    }

    #[inline]
    pub fn thread_alloc_snapshot() -> ThreadAllocSnapshot {
        let shard = current_shard();
        ThreadAllocSnapshot {
            alloc_bytes: shard.alloc_bytes.load(Ordering::Relaxed),
            dealloc_bytes: shard.dealloc_bytes.load(Ordering::Relaxed),
            alloc_count: shard.alloc_count.load(Ordering::Relaxed),
            dealloc_count: shard.dealloc_count.load(Ordering::Relaxed),
        }
    }

    pub fn set_alloc_sample_hook(stride_bytes: u64, hook: Option<AllocSampleHook>) {
        match hook {
            Some(f) if stride_bytes > 0 => {
                let boxed = Box::into_raw(Box::new(f));
                let _old = SAMPLE_HOOK.swap(boxed, Ordering::AcqRel);
                SAMPLE_STRIDE_BYTES.store(stride_bytes, Ordering::Release);
            }
            _ => {
                SAMPLE_STRIDE_BYTES.store(0, Ordering::Release);
                let _old = SAMPLE_HOOK.swap(ptr::null_mut(), Ordering::AcqRel);
            }
        }
    }
}

pub use imp::{
    PLATFORM_ALLOCATOR, PlatformAllocator, alloc_totals, is_profiling_compiled,
    set_alloc_sample_hook, thread_alloc_snapshot,
};

mod mimalloc_tuning {
    use std::ffi::{c_int, c_long};

    // 与 libmimalloc-sys 0.1.49 (mimalloc v3) `mi_option_e` 严格一致的选项编号：
    const MI_OPTION_ARENA_EAGER_COMMIT: c_int = 4;
    const MI_OPTION_PURGE_DECOMMITS: c_int = 5;
    const MI_OPTION_PURGE_DELAY: c_int = 15;
    const MI_OPTION_ARENA_PURGE_MULT: c_int = 24;
    const MI_OPTION_PAGE_COMMIT_ON_DEMAND: c_int = 40;

    unsafe extern "C" {
        fn mi_option_get(option: c_int) -> c_long;
        fn mi_option_set(option: c_int, value: c_long);
        fn mi_collect(force: bool);
    }

    #[inline]
    fn set_if_env_unset(env_key: &str, option: c_int, value: c_long) {
        if std::env::var_os(env_key).is_none() {
            // SAFETY: 仅应在进程启动单线程阶段调用；mimalloc 选项编号与类型经头文件核对一致。
            unsafe { mi_option_set(option, value) };
        }
    }

    pub(super) fn configure_allocator_defaults() {
        // 禁止提前整块提交 1 GiB arena；开启真正页归还（Windows MEM_DECOMMIT / Unix MADV_DONTNEED）、
        // 缩短 arena 归还延迟（500ms * 2 = 1s），并开启大/中页按 64 KiB 切片按需提交，避免单次
        // 64~512 KiB 分配触发整块 4 MiB Large Page 预提交。用户显式设置的 MIMALLOC_* 环境变量始终优先。
        set_if_env_unset("MIMALLOC_ARENA_EAGER_COMMIT", MI_OPTION_ARENA_EAGER_COMMIT, 0);
        set_if_env_unset("MIMALLOC_PURGE_DECOMMITS", MI_OPTION_PURGE_DECOMMITS, 1);
        set_if_env_unset("MIMALLOC_PURGE_DELAY", MI_OPTION_PURGE_DELAY, 500);
        set_if_env_unset("MIMALLOC_ARENA_PURGE_MULT", MI_OPTION_ARENA_PURGE_MULT, 2);
        set_if_env_unset(
            "MIMALLOC_PAGE_COMMIT_ON_DEMAND",
            MI_OPTION_PAGE_COMMIT_ON_DEMAND,
            1,
        );
    }

    #[cfg(test)]
    pub(super) fn page_commit_on_demand_value() -> c_long {
        // SAFETY: `mi_option_get` 读取只读选项值，选项编号 40 经头文件核对一致。
        unsafe { mi_option_get(MI_OPTION_PAGE_COMMIT_ON_DEMAND) }
    }

    pub(super) fn collect_idle(force: bool) {
        // SAFETY: `mi_collect` 线程安全，可由任意线程在 GC 收尾或内存压力回调时调用。
        unsafe { mi_collect(force) };
    }
}

/// 在进程入口单线程期配置全平台 `mimalloc` 的低基线回收参数（用户显式传入的
/// `MIMALLOC_*` 环境变量仍优先覆盖）。
pub fn configure_allocator_defaults() {
    mimalloc_tuning::configure_allocator_defaults();
}

/// 触发全平台 `mimalloc` 归还闲置提交页（`mi_collect(force)`）。
pub fn collect_idle(force: bool) {
    mimalloc_tuning::collect_idle(force);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_snapshot_delta_computes_net_and_gross() {
        let s0 = ThreadAllocSnapshot {
            alloc_bytes: 1000,
            dealloc_bytes: 400,
            alloc_count: 10,
            dealloc_count: 4,
        };
        let s1 = ThreadAllocSnapshot {
            alloc_bytes: 2500,
            dealloc_bytes: 2100,
            alloc_count: 18,
            dealloc_count: 15,
        };
        let (gross, net, count) = s1.delta_since(s0);
        assert_eq!(gross, 1500);
        assert_eq!(net, -200);
        assert_eq!(count, 8);
    }

    #[test]
    fn configure_defaults_and_collect_idle_work_without_error() {
        configure_allocator_defaults();
        if std::env::var_os("MIMALLOC_PAGE_COMMIT_ON_DEMAND").is_none() {
            assert_eq!(mimalloc_tuning::page_commit_on_demand_value(), 1);
        }
        let buf = vec![0x5Au8; 256 * 1024];
        drop(buf);
        collect_idle(false);
        collect_idle(true);
    }
}
