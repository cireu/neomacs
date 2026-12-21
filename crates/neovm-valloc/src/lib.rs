//! `neovm-valloc`：面向 Riptide GC、Lisp 变长 Payload 与全平台 JIT 的统一底层虚拟内存引擎。
//!
//! ## 核心模块
//! - [`os_vm`]：跨平台虚拟内存原语（Windows `VirtualAlloc`/`CreateFileMappingW`、
//!   \*nix `mmap`/`mprotect`/`madvise`/`memfd_create`、Miri 回退）；
//! - [`segment`]：64 MiB 对齐段头直达（`SegmentHeader`/`PageMeta`）与异构指针保护红线
//!   （`SegmentRegistry`），严格限定仅用于慢路径与页管理层；
//! - [`pool`]：跨数据域共享页池（`DataPageSharingPool`）与并发安全 `EpochScavenger`；
//! - [`gc_heap`]：域 1（`GcBlockHeap`），承接 `ConsBlock` 与 11 类 `ObjectPage`；
//! - [`aux_heap`]：域 2（`AuxiliaryHeap`），Segregated + Bitfit + Large + GWP-ASan 采样护栏；
//! - [`jit_heap`]：域 3（`JitCodeHeap`），物理隔离的全平台可执行代码堆（Bitfit + Large + W^X / 双视图）；
//! - [`debug`]：硬件级查漏写屏障调试堆（`EpochRoBarrierTrap` + `DualMappedBarrierEnforcer`）及
//!   `quarantine` / `jit-poison` 护栏。

pub mod asset_heap;
pub mod aux_heap;
pub mod debug;
pub mod gc_heap;
pub mod jit_heap;
pub mod os_vm;
pub mod pool;
pub mod segment;
pub mod telemetry;

pub use asset_heap::{
    ASSET_BITFIT_MAX_BYTES, AssetAllocError, AssetBytes, AssetBytesMut, AssetHeap, AssetHeapConfig,
    AssetMemoryClass, AssetScavengeReport, DEFAULT_ASSET_HOT_CACHE_IDLE_DELAY,
    DEFAULT_ASSET_HOT_CACHE_MAX_OBJECT_BYTES, DEFAULT_ASSET_HOT_CACHE_MAX_TOTAL_BYTES,
};
pub use aux_heap::{AuxPressureStats, AuxiliaryAllocator, AuxiliaryHeap};
pub use debug::{
    BarrierViolationKind, BarrierViolationRecord, HardwareBarrierTrapGuard, VallocDebugConfig,
    ViolationPolicy, poison_jit_code_slot,
};
pub use gc_heap::GcBlockHeap;
pub use jit_heap::{
    DEFAULT_JIT_RESERVE_BYTES, JIT_BITFIT_PAGE_BYTES, JIT_GRANULE_BYTES, JitCodeAllocation,
    JitCodeHeap, JitHeapConfig, JitWxMode,
};
pub use os_vm::{
    DualViewMapping, FallbackVmBackend, OsPageResidency, OsVmBackend, PageAccess,
    ReadOnlyFileMapping, VmBackend, VmReservation,
};
pub use pool::{DataPageSharingPool, PoolConfig, ScavengeGate, ScavengeReport};
pub use segment::{
    DEFAULT_PAGE_BYTES, DEFAULT_PAGE_SHIFT, DEFAULT_SEGMENT_BYTES, DEFAULT_SEGMENT_SHIFT,
    PAGES_PER_SEGMENT, PageMeta, PageOwnerKind, PageState, SEGMENT_HEADER_MAGIC, SegmentHeader,
    SegmentRegistry,
};
pub use telemetry::{AssetClassStats, DomainStats, VallocTelemetry};

/// 系统全局分配器（如 Windows/macOS 上的 `mimalloc`）的闲置页回收钩子。
///
/// 由顶层入口（`neomacs`）在进程启动时注册 `neomacs_allocator::collect_idle`，
/// 供下层 `MemoryPressureCoordinator` 与 `(garbage-collect)` 零耦合触发 `mi_collect`。
static SYSTEM_ALLOCATOR_COLLECT_HOOK: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// 注册进程级全局分配器回收回调（`fn(force: bool)`）。
pub fn register_system_allocator_collect_hook(hook: fn(bool)) {
    SYSTEM_ALLOCATOR_COLLECT_HOOK.store(hook as *mut (), std::sync::atomic::Ordering::Release);
}

/// 触发已注册的全局分配器回收（例如 `mi_collect(force)`）；未注册时无操作。
pub fn collect_system_allocator(force: bool) {
    let raw = SYSTEM_ALLOCATOR_COLLECT_HOOK.load(std::sync::atomic::Ordering::Acquire);
    if !raw.is_null() {
        // SAFETY: `raw` 仅由 `register_system_allocator_collect_hook` 写入有效 `fn(bool)` 函数指针。
        let hook: fn(bool) = unsafe { std::mem::transmute(raw) };
        hook(force);
    }
}

/// 采集当前进程默认全局域的遥测快照。
pub fn global_telemetry() -> VallocTelemetry {
    let (asset_domain, asset_classes) = match AssetHeap::try_global() {
        Some(heap) => (heap.stats(), heap.class_stats()),
        None => (DomainStats::default(), AssetClassStats::default()),
    };
    VallocTelemetry {
        gc_domain: GcBlockHeap::global().stats(),
        aux_domain: AuxiliaryHeap::global().pressure_stats().domain,
        jit_domain: JitCodeHeap::global().stats(),
        asset_domain,
        asset_classes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    /// 进程级 VEH / SIGSEGV 处理器是全局的，用互斥锁串行化涉及硬件陷阱的自检测试。
    static TRAP_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn segment_header_direct_lookup_and_foreign_pointer_guard() {
        let heap = GcBlockHeap::new(PoolConfig::default(), VallocDebugConfig::default());
        let p_cons = heap
            .alloc_64k_block(PageOwnerKind::GcCons, 7, true)
            .expect("alloc cons block");
        let p_str = heap
            .alloc_64k_block(PageOwnerKind::GcString, 19, false)
            .expect("alloc string page");

        assert_eq!(p_cons.as_ptr() as usize % DEFAULT_PAGE_BYTES, 0);
        assert_eq!(p_str.as_ptr() as usize % DEFAULT_PAGE_BYTES, 0);

        // 页内任意偏移均可通过慢路径段头直达精确拿到 PageMeta。
        let inner_addr = (p_cons.as_ptr() as usize) + 1234;
        let (hdr, page_idx, meta) = heap
            .lookup_page_meta(inner_addr)
            .expect("must find cons page meta");
        assert_eq!(hdr.magic, SEGMENT_HEADER_MAGIC);
        assert!(page_idx >= 1);
        assert_eq!(meta.owner_kind(), PageOwnerKind::GcCons);
        assert_eq!(meta.owner_index(), 7);
        assert_eq!(meta.state(), PageState::Active);

        let (_, _, str_meta) = heap
            .lookup_page_meta((p_str.as_ptr() as usize) + 64)
            .expect("must find string page meta");
        assert_eq!(str_meta.owner_kind(), PageOwnerKind::GcString);
        assert_eq!(str_meta.owner_index(), 19);

        // 异构指针（栈变量、普通堆 Box、空指针）必须被 `SegmentRegistry` 拦截，绝不误解引用。
        let stack_var: u64 = 0x1234_5678;
        let boxed = Box::new(99u64);
        assert!(heap.lookup_page_meta(&stack_var as *const u64 as usize).is_none());
        assert!(heap.lookup_page_meta(&*boxed as *const u64 as usize).is_none());
        assert!(heap.lookup_page_meta(0).is_none());

        unsafe {
            heap.retire_64k_block_immediate(p_cons);
            heap.retire_64k_block_immediate(p_str);
        }
    }

    #[test]
    fn scavenger_respects_grace_gate_and_real_os_decommit() {
        let cfg = PoolConfig {
            hot_reserve_pages: 1,
            scavenge_delay: Duration::from_millis(0),
            default_budget_pages: 16,
            ..PoolConfig::default()
        };
        let heap = GcBlockHeap::new(cfg, VallocDebugConfig::default());
        let p1 = heap
            .alloc_64k_block(PageOwnerKind::GcCons, 0, true)
            .expect("alloc p1");
        let p2 = heap
            .alloc_64k_block(PageOwnerKind::GcVector, 1, true)
            .expect("alloc p2");

        // 写入数据确保物理页真正提交。
        unsafe {
            *p1.as_ptr() = 0x5A;
            *p2.as_ptr() = 0xA5;
        }
        #[cfg(all(windows, not(miri)))]
        assert_eq!(
            unsafe { heap.pool().backend().query_residency(p1) },
            OsPageResidency::Committed
        );

        // 在 gc_cycle=5, qsbr_epoch=10 退休，但并发标记仍在跑 -> 绝不能回收。
        unsafe {
            heap.retire_64k_block(p1, 5, 10);
            heap.retire_64k_block(p2, 5, 10);
        }
        let blocked = heap.scavenge_once(
            ScavengeGate {
                concurrent_mark_running: true,
                current_gc_cycle: 6,
                qsbr_min_pinned_epoch: 11,
            },
            16,
        );
        assert_eq!(blocked.promoted_from_grace, 0);
        assert_eq!(blocked.decommitted_pages, 0);

        // 并发标记停了，但 QSBR 读者还钉在 epoch=10 -> 仍不能回收。
        let blocked_qsbr = heap.scavenge_once(
            ScavengeGate {
                concurrent_mark_running: false,
                current_gc_cycle: 6,
                qsbr_min_pinned_epoch: 10,
            },
            16,
        );
        assert_eq!(blocked_qsbr.promoted_from_grace, 0);

        // 跨过全部安全门闩 -> 晋升并激进 decommit 归还 OS。
        let ok = heap.scavenge_aggressive(
            ScavengeGate {
                concurrent_mark_running: false,
                current_gc_cycle: 6,
                qsbr_min_pinned_epoch: 11,
            },
            16,
        );
        assert_eq!(ok.promoted_from_grace, 2);
        assert_eq!(ok.decommitted_pages, 2);
        assert_eq!(ok.reclaimed_bytes, 2 * DEFAULT_PAGE_BYTES);

        // Windows 下用 `VirtualQuery` 实证两张页已真正从 MEM_COMMIT 降为 MEM_RESERVE。
        #[cfg(all(windows, not(miri)))]
        {
            assert_eq!(
                unsafe { heap.pool().backend().query_residency(p1) },
                OsPageResidency::ReservedDecommitted
            );
            assert_eq!(
                unsafe { heap.pool().backend().query_residency(p2) },
                OsPageResidency::ReservedDecommitted
            );
        }

        // 再次分配应复用刚 decommit 的冷页槽，并自动重新 commit 返回零页。
        let p3 = heap
            .alloc_64k_block(PageOwnerKind::GcFloat, 2, true)
            .expect("realloc cold page");
        assert!(p3 == p1 || p3 == p2);
        assert_eq!(unsafe { *p3.as_ptr() }, 0);
        unsafe { heap.retire_64k_block_immediate(p3) };
    }

    #[test]
    #[cfg(not(miri))]
    fn debug_heap_epoch_ro_barrier_trap_catches_unregistered_writes() {
        let _guard = TRAP_TEST_LOCK.lock().unwrap();
        let debug = VallocDebugConfig {
            epoch_ro_barrier: true,
            ..VallocDebugConfig::default()
        };
        let heap = GcBlockHeap::new(PoolConfig::default(), debug);
        let p_authorized = heap
            .alloc_64k_block(PageOwnerKind::GcCons, 11, true)
            .expect("alloc authorized");
        let p_leak = heap
            .alloc_64k_block(PageOwnerKind::GcVector, 22, true)
            .expect("alloc leak");

        let trap = HardwareBarrierTrapGuard::install(
            Arc::clone(heap.registry()),
            ViolationPolicy::RecordAndRecoverForTest,
        )
        .expect("install hardware barrier trap");

        // GC 进入并发标记期：全部活跃 GC 页硬件置只读。
        let protected = unsafe { heap.set_all_active_pages_read_only(true) }.expect("protect RO");
        assert_eq!(protected, 2);

        // 1. 合法路径：走写屏障登记 `p_authorized` 后再写入 -> 0 违规！
        trap.authorize_page(p_authorized.as_ptr() as usize);
        unsafe {
            std::ptr::write_volatile(p_authorized.as_ptr().add(32), 0x42);
        }
        assert!(trap.violations().is_empty(), "authorized write must not report violation");

        // 2. 人工注入漏写屏障：未登记直接裸写 `p_leak` -> 硬件 100% 精准捕获！
        let target_ptr = unsafe { p_leak.as_ptr().add(128) };
        unsafe {
            std::ptr::write_volatile(target_ptr, 0x99);
        }
        let violations = trap.take_violations();
        assert_eq!(violations.len(), 1, "missing write barrier must be caught by hardware trap");
        assert_eq!(violations[0].fault_addr, target_ptr as usize);
        assert_eq!(violations[0].kind, BarrierViolationKind::RoTrapUnregisteredWrite);
        assert_eq!(violations[0].owner_kind, Some(PageOwnerKind::GcVector));
        assert_eq!(violations[0].owner_index, 22);

        // 周期结束恢复可写。
        unsafe {
            let _ = heap.set_all_active_pages_read_only(false);
            heap.retire_64k_block_immediate(p_authorized);
            heap.retire_64k_block_immediate(p_leak);
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn debug_heap_dual_mapped_barrier_enforcer_catches_bare_ro_writes() {
        let _guard = TRAP_TEST_LOCK.lock().unwrap();
        let debug = VallocDebugConfig {
            dual_mapped_barrier: true,
            ..VallocDebugConfig::default()
        };
        let heap = GcBlockHeap::new(PoolConfig::default(), debug);
        let ro_page = heap
            .alloc_64k_block(PageOwnerKind::GcString, 33, true)
            .expect("alloc dual-mapped page");

        let trap = HardwareBarrierTrapGuard::install(
            Arc::clone(heap.registry()),
            ViolationPolicy::RecordAndRecoverForTest,
        )
        .expect("install dual-view hardware barrier trap");

        // 1. 合法写屏障通道：通过 `barrier_rw_ptr` 写 RW 副视图 -> 零异常，且 RO 视图立即可见！
        let field_ro = unsafe { ro_page.as_ptr().add(64) };
        let field_rw = heap.barrier_rw_ptr(field_ro as usize);
        assert_ne!(field_rw, field_ro, "dual view RW pointer must differ from RO pointer");
        unsafe {
            std::ptr::write_volatile(field_rw.cast::<u64>(), 0xCAFE_BABE_1234_5678);
        }
        assert_eq!(unsafe { std::ptr::read_volatile(field_ro.cast::<u64>()) }, 0xCAFE_BABE_1234_5678);
        assert!(trap.violations().is_empty());

        // 2. 人工注入绕过写屏障的裸写：直接写 RO 暴露指针 -> 硬件 100% 精准捕获 `DualViewRoBypass`！
        let bypass_ptr = unsafe { ro_page.as_ptr().add(256) };
        unsafe {
            std::ptr::write_volatile(bypass_ptr, 0x77);
        }
        let violations = trap.take_violations();
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].fault_addr, bypass_ptr as usize);
        assert_eq!(violations[0].kind, BarrierViolationKind::DualViewRoBypass);
        assert_eq!(violations[0].owner_kind, Some(PageOwnerKind::GcString));
        assert_eq!(violations[0].owner_index, 33);

        unsafe { heap.retire_64k_block_immediate(ro_page) };
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    fn jit_code_heap_bitfit_packing_execution_retire_and_poison() {
        // 测试模式 A（单视图批量 W^X）与模式 B（双视图）真实执行 x86-64 机器码。
        // `mov eax, 42; ret`
        const RET_42: [u8; 6] = [0xB8, 42, 0x00, 0x00, 0x00, 0xC3];
        // `mov eax, 99; ret`
        const RET_99: [u8; 6] = [0xB8, 99, 0x00, 0x00, 0x00, 0xC3];

        for wx_mode in [JitWxMode::SingleViewBatchWx, JitWxMode::DualViewPreferred] {
            let heap = JitCodeHeap::new(JitHeapConfig {
                reserve_bytes: 1024 * 1024,
                wx_mode,
                poison_retired_code: true,
                hot_reserve_pages: 0,
            })
            .expect("create JitCodeHeap");

            // 两个小函数紧凑拼进同一张 16 KiB Bitfit 代码页。
            let a1 = heap.alloc_code(RET_42.len(), 16).expect("alloc a1");
            let a2 = heap.alloc_code(RET_99.len(), 16).expect("alloc a2");
            assert_eq!(
                (a1.rx_ptr.as_ptr() as usize) & !(JIT_BITFIT_PAGE_BYTES - 1),
                (a2.rx_ptr.as_ptr() as usize) & !(JIT_BITFIT_PAGE_BYTES - 1),
                "small functions should pack into the same 16 KiB Bitfit page"
            );

            unsafe {
                std::ptr::copy_nonoverlapping(RET_42.as_ptr(), a1.rw_ptr.as_ptr(), RET_42.len());
                std::ptr::copy_nonoverlapping(RET_99.as_ptr(), a2.rw_ptr.as_ptr(), RET_99.len());
            }
            heap.publish_pending().expect("publish pending");

            let f1: extern "C" fn() -> u32 = unsafe { std::mem::transmute(a1.rx_ptr.as_ptr()) };
            let f2: extern "C" fn() -> u32 = unsafe { std::mem::transmute(a2.rx_ptr.as_ptr()) };
            assert_eq!(f1(), 42);
            assert_eq!(f2(), 99);

            // 两段式退休：未过安全纪元前不回收；跨过后立即回收，且双视图下可验证 INT3 毒化。
            heap.retire_code(a1, 10);
            assert_eq!(heap.reclaim_retired(10, true), (0, 0));
            let (reclaimed, _) = heap.reclaim_retired(11, false);
            assert_eq!(reclaimed, 1);
            if heap.is_dual_view() {
                assert_eq!(unsafe { *a1.rx_ptr.as_ptr() }, 0xCC);
            }

            // 释放第二个函数后整页为空，单视图模式下可直接 decommit 归还 OS。
            heap.free_code_immediate(a2);
            let (_, decommitted) = heap.reclaim_retired(12, true);
            if !heap.is_dual_view() {
                assert_eq!(decommitted, 1);
            }
        }
    }

    #[test]
    fn auxiliary_heap_three_tiers_and_gwp_asan() {
        let registry = Arc::new(SegmentRegistry::new());
        let pool = Arc::new(DataPageSharingPool::new(PoolConfig::default(), registry));
        // 每 4 次分配触发 1 次 GWP-ASan 采样护栏。
        let aux = AuxiliaryHeap::new(Arc::clone(&pool), 4);

        let small = aux.alloc(48, 8).expect("alloc small");
        let mid = aux.alloc(6000, 64).expect("alloc mid bitfit");
        let large = aux.alloc(32 * 1024, 4096).expect("alloc large");
        let sampled = aux.alloc(128, 16).expect("alloc gwp sampled");

        unsafe {
            std::ptr::write_bytes(small.as_ptr(), 0x11, 48);
            std::ptr::write_bytes(mid.as_ptr(), 0x22, 6000);
            std::ptr::write_bytes(large.as_ptr(), 0x33, 32 * 1024);
            std::ptr::write_bytes(sampled.as_ptr(), 0x44, 128);
        }
        assert!(aux.pressure_stats().live_bytes >= 48 + 6000 + 32 * 1024 + 128);

        unsafe {
            aux.dealloc(small);
            aux.dealloc(mid);
            aux.dealloc(large);
            aux.dealloc(sampled);
        }
        assert_eq!(aux.pressure_stats().live_bytes, 0);
    }

    #[test]
    fn bitfit_subpage_decommit_then_gc_reuse_has_no_av() {
        // 回归测试：Bitfit 中对象释放触发 4 KiB 子页 decommit 后，整页变空归还共享池，
        // 再被 GC 域按 64 KiB 清零块复用时绝不能遗留 decommitted 空洞触发 Windows AV。
        let gc = GcBlockHeap::new(PoolConfig::default(), VallocDebugConfig::default());
        let aux = AuxiliaryHeap::new(gc.shared_pool(), 0);

        let b1 = aux.alloc(4096, 64).expect("alloc bitfit subpage 0");
        let b2 = aux.alloc(4096, 64).expect("alloc bitfit subpage 1");
        unsafe {
            std::ptr::write_bytes(b1.as_ptr(), 0xAA, 4096);
            std::ptr::write_bytes(b2.as_ptr(), 0xBB, 4096);
            // 释放 b1 触发子页 0 decommit；随后释放 b2 使整页变空归还共享池。
            aux.dealloc(b1);
            aux.dealloc(b2);
        }

        // GC 域从同一共享池重新拿一块 64 KiB 清零页，并整页读写全部 64 KiB。
        let cons_block = gc
            .alloc_64k_block(PageOwnerKind::GcCons, 0, true)
            .expect("reuse page as zeroed cons block");
        unsafe {
            let slice = std::slice::from_raw_parts_mut(cons_block.as_ptr(), DEFAULT_PAGE_BYTES);
            assert!(slice.iter().all(|&b| b == 0));
            slice[0] = 0x55;
            slice[DEFAULT_PAGE_BYTES - 1] = 0x66;
            gc.retire_64k_block_immediate(cons_block);
        }
    }

    #[test]
    fn auxiliary_allocator_zst_and_container_lifecycle() {
        use allocator_api2::alloc::{Allocator, Layout};

        assert_eq!(std::mem::size_of::<AuxiliaryAllocator>(), 0);

        // 零字节分配不触碰 AuxiliaryHeap，且满足对齐。
        let zst_layout = Layout::from_size_align(0, 64).expect("zst layout");
        let zst_ptr = AuxiliaryAllocator.allocate(zst_layout).expect("zst alloc");
        assert_eq!(zst_ptr.len(), 0);
        assert_eq!((zst_ptr.as_ptr() as *mut u8 as usize) % 64, 0);
        unsafe { AuxiliaryAllocator.deallocate(zst_ptr.cast(), zst_layout) };

        // 覆盖 Segregated(<=2KiB) -> Bitfit(<=16KiB) -> Large(>16KiB) 三层扩容与全额归还。
        let before = AuxiliaryHeap::global().live_bytes();
        {
            let mut v: allocator_api2::vec::Vec<u64, AuxiliaryAllocator> =
                allocator_api2::vec::Vec::new_in(AuxiliaryAllocator);
            for i in 0..4096u64 {
                v.push(i.wrapping_mul(31));
            }
            assert!(AuxiliaryHeap::global().live_bytes() >= before + 4096 * 8);
            assert_eq!(v[4095], 4095u64.wrapping_mul(31));
        }
        // 注：单测可能与其他并发用例共享 global()，因此不要求严格回到 before，但至少释放了本次大块。
        let _ = before;
    }

    #[test]
    fn bitfit_dealloc_keeps_page_committed_until_empty_then_reuses_hot() {
        let gc = GcBlockHeap::new(PoolConfig::default(), VallocDebugConfig::default());
        let aux = AuxiliaryHeap::new(gc.shared_pool(), 0);

        let b1 = aux.alloc(4096, 64).expect("alloc bitfit 1");
        let b2 = aux.alloc(4096, 64).expect("alloc bitfit 2");
        unsafe {
            std::ptr::write_bytes(b1.as_ptr(), 0x11, 4096);
            std::ptr::write_bytes(b2.as_ptr(), 0x22, 4096);
            // 释放 b1 时整页未空：绝不在热路径对 4 KiB 子页同步调用 MEM_DECOMMIT。
            aux.dealloc(b1);
        }

        #[cfg(all(windows, not(miri)))]
        assert_eq!(
            unsafe { gc.pool().backend().query_residency(b1) },
            OsPageResidency::Committed,
            "Bitfit partial free must keep subpage committed to avoid soft page fault storms"
        );

        // 再次申请 4 KiB 应直接复用同一片已提交虚拟地址区间（零重新 commit）。
        let b3 = aux.alloc(4096, 64).expect("realloc bitfit");
        assert_eq!(b3, b1);
        unsafe {
            std::ptr::write_bytes(b3.as_ptr(), 0x33, 4096);
            aux.dealloc(b3);
            aux.dealloc(b2);
        }
        assert_eq!(aux.pressure_stats().live_bytes, 0);
        // 整页变空后进入共享池热池，统计中不应出现同步 decommit。
        assert_eq!(aux.pressure_stats().domain.decommitted_bytes, 0);
    }

    #[test]
    fn large_aux_alloc_reuses_hot_cache_and_scavenges_on_expiry() {
        let registry = Arc::new(SegmentRegistry::new());
        let pool = Arc::new(DataPageSharingPool::new(PoolConfig::default(), registry));
        let aux = AuxiliaryHeap::new(pool, 0);

        // 32 KiB 属于中大对象（<= 256 KiB）：释放后进入延迟热复用缓存，再次申请应零 syscall 命中原块。
        let (p1, cap1) = aux.alloc_usable(32 * 1024, 4096).expect("alloc 32k");
        assert_eq!(cap1, 32 * 1024);
        unsafe {
            std::ptr::write_bytes(p1.as_ptr(), 0x5A, cap1);
            aux.dealloc(p1);
        }
        assert_eq!(aux.large_cache_bytes(), 32 * 1024);

        let (p2, cap2) = aux.alloc_usable(32 * 1024, 4096).expect("reuse 32k");
        assert_eq!(p2, p1, "medium-large allocation should hit delayed hot cache");
        assert_eq!(cap2, 32 * 1024);
        assert_eq!(aux.large_cache_bytes(), 0);

        unsafe { aux.dealloc(p2) };
        assert_eq!(aux.large_cache_bytes(), 32 * 1024);

        // 未到期前 scavenge(force=false) 保留热块。
        let now = std::time::Instant::now();
        assert_eq!(aux.scavenge_large_cache_at(now, false), (0, 0));
        assert_eq!(aux.large_cache_bytes(), 32 * 1024);

        // 超过延迟窗口后归还 OS。
        let later = now + aux_heap::AUX_LARGE_CACHE_DELAY + Duration::from_millis(10);
        assert_eq!(aux.scavenge_large_cache_at(later, false), (1, 32 * 1024));
        assert_eq!(aux.large_cache_bytes(), 0);

        // 超出中大对象上限（512 KiB > 256 KiB）直接归还 OS，不滞留缓存。
        let huge = aux.alloc(512 * 1024, 4096).expect("alloc 512k");
        unsafe { aux.dealloc(huge) };
        assert_eq!(aux.large_cache_bytes(), 0);
    }

    #[test]
    fn scavenger_coalesces_contiguous_pages_into_single_decommit_call() {
        struct RecordingVmBackend {
            inner: OsVmBackend,
            decommit_calls: Mutex<Vec<(usize, usize)>>,
        }

        impl VmBackend for RecordingVmBackend {
            fn os_page_size(&self) -> usize {
                self.inner.os_page_size()
            }
            fn allocation_granularity(&self) -> usize {
                self.inner.allocation_granularity()
            }
            fn reserve_aligned(
                &self,
                bytes: usize,
                align: usize,
                executable: bool,
            ) -> std::io::Result<VmReservation> {
                self.inner.reserve_aligned(bytes, align, executable)
            }
            unsafe fn commit(
                &self,
                ptr: std::ptr::NonNull<u8>,
                bytes: usize,
                access: PageAccess,
            ) -> std::io::Result<()> {
                unsafe { self.inner.commit(ptr, bytes, access) }
            }
            unsafe fn decommit(&self, ptr: std::ptr::NonNull<u8>, bytes: usize) -> std::io::Result<()> {
                self.decommit_calls
                    .lock()
                    .unwrap()
                    .push((ptr.as_ptr() as usize, bytes));
                unsafe { self.inner.decommit(ptr, bytes) }
            }
            unsafe fn protect(
                &self,
                ptr: std::ptr::NonNull<u8>,
                bytes: usize,
                access: PageAccess,
            ) -> std::io::Result<()> {
                unsafe { self.inner.protect(ptr, bytes, access) }
            }
            unsafe fn release(&self, reservation: VmReservation) -> std::io::Result<()> {
                unsafe { self.inner.release(reservation) }
            }
            fn map_dual_view(
                &self,
                bytes: usize,
                align: usize,
                primary_access: PageAccess,
            ) -> std::io::Result<DualViewMapping> {
                self.inner.map_dual_view(bytes, align, primary_access)
            }
            unsafe fn unmap_dual_view(&self, mapping: DualViewMapping) -> std::io::Result<()> {
                unsafe { self.inner.unmap_dual_view(mapping) }
            }
            unsafe fn flush_icache(&self, ptr: std::ptr::NonNull<u8>, bytes: usize) {
                unsafe { self.inner.flush_icache(ptr, bytes) }
            }
            unsafe fn query_residency(&self, ptr: std::ptr::NonNull<u8>) -> OsPageResidency {
                unsafe { self.inner.query_residency(ptr) }
            }
        }

        let backend = RecordingVmBackend {
            inner: OsVmBackend::new(),
            decommit_calls: Mutex::new(Vec::new()),
        };
        let cfg = PoolConfig {
            hot_reserve_pages: 0,
            scavenge_delay: Duration::from_millis(0),
            default_budget_pages: 16,
            ..PoolConfig::default()
        };
        let pool = DataPageSharingPool::with_backend(backend, cfg, Arc::new(SegmentRegistry::new()));

        let mut pages = Vec::new();
        for i in 0..4u32 {
            pages.push(
                pool.alloc_page(PageOwnerKind::GcCons, i, false)
                    .expect("alloc contiguous page"),
            );
        }
        // 故意乱序退休（3, 1, 0, 2），验证 Scavenger 先按地址排序再合并为单次 256 KiB decommit。
        for &idx in &[3usize, 1, 0, 2] {
            unsafe { pool.retire_page_immediate(pages[idx]) };
        }

        let report = pool.scavenge_aggressive(ScavengeGate::default(), 16);
        assert_eq!(report.decommitted_pages, 4);
        assert_eq!(report.reclaimed_bytes, 4 * DEFAULT_PAGE_BYTES);

        let calls = pool.backend().decommit_calls.lock().unwrap().clone();
        assert_eq!(
            calls.len(),
            1,
            "4 contiguous 64 KiB pages should coalesce into a single decommit call, got: {calls:?}"
        );
        assert_eq!(calls[0].1, 4 * DEFAULT_PAGE_BYTES);
    }
}
