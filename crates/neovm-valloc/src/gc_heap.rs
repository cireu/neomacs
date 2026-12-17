//! 域 1：`GcBlockHeap`（Riptide `MarkedBlock` 64 KiB 对齐块分配底座）。
//!
//! 统一承接 `ConsBlock` 与 11 类 `ObjectPage<T>` 的 64 KiB 块存储，
//! 彻底取代原先经由全局分配器 `std::alloc::alloc` 申请 64 KiB 对齐块及 11 份孤立 `spare_storage`。
//!
//! ## 写屏障快/慢路径红线
//! - 写屏障快路径不访问本模块的 `SegmentHeader`；
//! - 本模块提供慢路径 `lookup_page_meta`、页级 `state_epoch` 管理、协作式 `scavenge_once`
//!   及查漏写屏障调试接口（`set_all_active_pages_read_only` / `to_rw_ptr`）。

use std::io;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use crate::debug::VallocDebugConfig;
use crate::os_vm::{OsVmBackend, PageAccess, VmBackend};
use crate::pool::{DataPageSharingPool, PoolConfig, ScavengeGate, ScavengeReport};
use crate::segment::{PageMeta, PageOwnerKind, SegmentHeader, SegmentRegistry};
use crate::telemetry::DomainStats;

/// 域 1 GC 块堆管理器。
pub struct GcBlockHeap<B: VmBackend = OsVmBackend> {
    pool: Arc<DataPageSharingPool<B>>,
    debug: VallocDebugConfig,
}

impl GcBlockHeap<OsVmBackend> {
    /// 按给定配置创建独立的 `GcBlockHeap`（用于隔离单测或独立运行时）。
    pub fn new(mut pool_config: PoolConfig, debug: VallocDebugConfig) -> Self {
        if debug.quarantine_no_access {
            pool_config.quarantine_no_access = true;
        }
        if debug.dual_mapped_barrier {
            pool_config.dual_view_ro_enforcer = true;
        }
        let registry = Arc::new(SegmentRegistry::new());
        Self {
            pool: Arc::new(DataPageSharingPool::new(pool_config, registry)),
            debug,
        }
    }

    /// 进程级默认共享 `GcBlockHeap`（供 `ConsBlock` 与 11 类 `ObjectPage` 无痛接入）。
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<GcBlockHeap<OsVmBackend>> = OnceLock::new();
        GLOBAL.get_or_init(|| {
            let debug = VallocDebugConfig::from_env();
            GcBlockHeap::new(PoolConfig::default(), debug)
        })
    }
}

impl<B: VmBackend> GcBlockHeap<B> {
    pub fn with_backend(
        backend: B,
        mut pool_config: PoolConfig,
        debug: VallocDebugConfig,
        registry: Arc<SegmentRegistry>,
    ) -> Self {
        if debug.quarantine_no_access {
            pool_config.quarantine_no_access = true;
        }
        if debug.dual_mapped_barrier {
            pool_config.dual_view_ro_enforcer = true;
        }
        Self {
            pool: Arc::new(DataPageSharingPool::with_backend(
                backend,
                pool_config,
                registry,
            )),
            debug,
        }
    }

    #[inline]
    pub fn pool(&self) -> &DataPageSharingPool<B> {
        &self.pool
    }

    /// 获取可跨数据域共享的物理页池引用（供域 2 `AuxiliaryHeap` 与域 1 互通复用 64 KiB 页）。
    #[inline]
    pub fn shared_pool(&self) -> Arc<DataPageSharingPool<B>> {
        Arc::clone(&self.pool)
    }

    #[inline]
    pub fn registry(&self) -> &Arc<SegmentRegistry> {
        self.pool.registry()
    }

    #[inline]
    pub fn debug_config(&self) -> VallocDebugConfig {
        self.debug
    }

    /// 分配一块 64 KiB 对齐的 GC 块（`ConsBlock` 或 `ObjectPage<T>`）。
    pub fn alloc_64k_block(
        &self,
        owner_kind: PageOwnerKind,
        owner_index: u32,
        zeroed: bool,
    ) -> io::Result<NonNull<u8>> {
        debug_assert!(owner_kind.is_gc_block());
        self.pool.alloc_page(owner_kind, owner_index, zeroed)
    }

    /// 并发安全退休一张空 GC 块：进入 `GracePending`，待跨过 `retire_gc_cycle` 与
    /// `retire_qsbr_epoch` 后由 Scavenger 回收或 `MEM_DECOMMIT`。
    ///
    /// # Safety
    /// `ptr` 必须由本堆 `alloc_64k_block` 分配且已从上层活跃列表摘除。
    pub unsafe fn retire_64k_block(
        &self,
        ptr: NonNull<u8>,
        retire_gc_cycle: u64,
        retire_qsbr_epoch: u64,
    ) {
        unsafe {
            self.pool
                .retire_page(ptr, retire_gc_cycle, retire_qsbr_epoch);
        }
    }

    /// STW/单线程安全立即归还空块至共享热池（随后由 Scavenger 按热水位与宽限期决定 `decommit`）。
    ///
    /// # Safety
    /// 调用方必须确保当前无任何并发 Marker 或 QSBR 读者仍在访问该块。
    pub unsafe fn retire_64k_block_immediate(&self, ptr: NonNull<u8>) {
        unsafe {
            self.pool.retire_page_immediate(ptr);
        }
    }

    /// 协作式推进 Scavenger 回收冷页（挂在 GC sweep 尾声或空闲 tick）。
    pub fn scavenge_once(&self, gate: ScavengeGate, budget_pages: usize) -> ScavengeReport {
        self.pool.scavenge_once(gate, budget_pages)
    }

    /// 激进推进 Scavenger 归还全部满足安全门闩的空闲页（忽略热保留水位与延迟）。
    pub fn scavenge_aggressive(&self, gate: ScavengeGate, budget_pages: usize) -> ScavengeReport {
        self.pool.scavenge_aggressive(gate, budget_pages)
    }

    /// 慢路径安全反查某指针的 `PageMeta`（先过 `SegmentRegistry` 分流，防异构指针误解引用）。
    #[inline]
    pub fn lookup_page_meta(
        &self,
        addr: usize,
    ) -> Option<(&'static SegmentHeader, usize, &'static PageMeta)> {
        self.pool.registry().lookup_page_meta(addr)
    }

    /// 调试模式（`DualMappedBarrierEnforcer`）：将 RO 暴露指针转换为合法写屏障专用的 RW 别名指针；
    /// 生产模式下恒等返回，零额外开销。
    #[inline]
    pub fn barrier_rw_ptr(&self, addr: usize) -> *mut u8 {
        self.pool.to_rw_ptr(addr)
    }

    /// 调试模式（`EpochRoBarrierTrap`）：GC 周期开始时将全部活跃 GC 页置只读，结束时恢复可写。
    ///
    /// # Safety
    /// 须在无并发非受控写竞争或已安装 [`crate::debug::HardwareBarrierTrapGuard`] 的调试上下文中调用。
    pub unsafe fn set_all_active_pages_read_only(&self, read_only: bool) -> io::Result<usize> {
        unsafe { self.pool.set_all_active_gc_pages_read_only(read_only) }
    }

    /// 调试模式：对单张 GC 页设置权限。
    ///
    /// # Safety
    /// `page_base` 必须为本堆已提交的 64 KiB 对齐页基址。
    pub unsafe fn protect_page(&self, page_base: usize, access: PageAccess) -> io::Result<()> {
        unsafe { self.pool.protect_page(page_base, access) }
    }

    pub fn stats(&self) -> DomainStats {
        self.pool.stats()
    }
}
