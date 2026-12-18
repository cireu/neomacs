//! 共享数据页池与并发安全 Scavenger（`DataPageSharingPool` / `EpochScavenger`）。
//!
//! 严格维护页生命周期状态机与 Windows `MEM_DECOMMIT` 三条并发安全红线：
//! ```text
//! [Active] --retire--> [GracePending] --安全门闩通过--> [EmptyCommitted] --Scavenger--> [Decommitted]
//!    ▲                                                        │                             │
//!    └────────────────── 热复用（零 syscall）──────────────────┴─────── commit（新页/冷页）──┘
//! ```

use std::collections::VecDeque;
use std::io;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::os_vm::{DualViewMapping, OsVmBackend, PageAccess, VmBackend, VmReservation};
use crate::segment::{
    DEFAULT_PAGE_BYTES, DEFAULT_PAGE_SHIFT, DEFAULT_SEGMENT_BYTES, PAGES_PER_SEGMENT, PageMeta,
    PageOwnerKind, PageState, SegmentHeader, SegmentRegistry,
};
use crate::telemetry::{AtomicDomainStats, DomainStats};

/// 并发安全门闩快照：Scavenger 在将 `GracePending` 页转入可回收态之前必须满足全部条件。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScavengeGate {
    /// 当前是否仍有后台并发 Marker 正在运行。
    pub concurrent_mark_running: bool,
    /// 当前已完成或正在进行的 GC 周期号。
    pub current_gc_cycle: u64,
    /// 所有活跃线程/ExportReader 当前钉住的最小 QSBR 纪元号。
    pub qsbr_min_pinned_epoch: u64,
}

impl ScavengeGate {
    /// 判断在 `(retire_gc_cycle, retire_qsbr_epoch)` 退休的页是否已 100% 跨过所有并发读者。
    #[inline]
    pub fn can_reclaim(&self, retire_gc_cycle: u64, retire_qsbr_epoch: u64) -> bool {
        !self.concurrent_mark_running
            && self.current_gc_cycle > retire_gc_cycle
            && self.qsbr_min_pinned_epoch > retire_qsbr_epoch
    }
}

/// `DataPageSharingPool` 与 `EpochScavenger` 的运行配置。
#[derive(Clone, Copy, Debug)]
pub struct PoolConfig {
    /// 热保留水位上限（页数）：超过此水位的 `EmptyCommitted` 页优先被 Scavenger `decommit`。
    pub hot_reserve_pages: usize,
    /// 单张 `EmptyCommitted` 页在热池中闲置超过该时长后，即使低于热水位也允许被 `decommit`。
    pub scavenge_delay: Duration,
    /// 单次协作式 `scavenge_once` 的最大 `decommit` 页数预算（避免拉长 GC 尾延迟）。
    pub default_budget_pages: usize,
    /// 调试隔离开关（`quarantine`）：页进入 `GracePending` 后立刻置 `NoAccess` 并延迟复用。
    pub quarantine_no_access: bool,
    /// 调试模式：为域 1 段启用双视图（主 RO 暴露 + 副 RW 写入）以硬件强制执行写屏障。
    pub dual_view_ro_enforcer: bool,
    /// 所属 `heap_id`（0 表示进程共享池）。
    pub heap_id: u32,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            // 默认保留 64 页（4 MiB）热缓冲避免高频抖动，空闲超过 1 秒平滑批量合并归还 OS。
            hot_reserve_pages: 64,
            scavenge_delay: Duration::from_millis(1000),
            default_budget_pages: 64,
            quarantine_no_access: false,
            dual_view_ro_enforcer: false,
            heap_id: 0,
        }
    }
}

/// 单个 64 MiB 对齐 Segment 的底层所有权记录。
enum SegmentBacking {
    Standard(VmReservation),
    DualView(DualViewMapping),
}

struct ManagedSegment {
    base: NonNull<u8>,
    backing: SegmentBacking,
    /// 指向段头的可写基址（双视图模式下指向 RW 视图的第 0 页，普通模式下等于 `base`）。
    header_rw_base: NonNull<u8>,
    /// 本段下一个从未分配过的页槽索引（从 1 开始，0 是段头）。
    bump_page_idx: usize,
    /// 本段可用页槽总数（1024）。
    page_count: usize,
}

// SAFETY: 由 `PoolState` 的互斥锁保护访问。
unsafe impl Send for ManagedSegment {}

#[derive(Clone, Copy, Debug)]
struct PendingGracePage {
    addr: usize,
    retire_gc_cycle: u64,
    retire_qsbr_epoch: u64,
}

#[derive(Clone, Copy, Debug)]
struct HotEmptyPage {
    addr: usize,
    became_empty_at: Instant,
}

/// 单次 Scavenge 执行报告。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScavengeReport {
    /// 从 `GracePending` 晋升至 `EmptyCommitted`（或直接 `Decommitted`）的页数。
    pub promoted_from_grace: usize,
    /// 本次实际向 OS 执行 `decommit` 的页数。
    pub decommitted_pages: usize,
    /// 本次归还 OS 的字节数。
    pub reclaimed_bytes: usize,
}

struct PoolInner {
    segments: Vec<ManagedSegment>,
    /// 处于并发宽限期的页（严禁复用或 decommit）。
    grace_pending: VecDeque<PendingGracePage>,
    /// 处于热复用池的已提交空页（FIFO：队头最冷，队尾最热）。
    empty_committed: VecDeque<HotEmptyPage>,
    /// 已 `decommit` 的虚拟页地址（保留 VA，下次分配优先 `commit` 复用，不扩新 Segment）。
    decommitted: Vec<usize>,
}

/// 跨 Cons / 11 类 `ObjectArena` / `AuxiliaryHeap` 共享的 64 KiB 物理页池与 Scavenger。
pub struct DataPageSharingPool<B: VmBackend = OsVmBackend> {
    backend: B,
    config: PoolConfig,
    registry: Arc<SegmentRegistry>,
    stats: AtomicDomainStats,
    inner: Mutex<PoolInner>,
}

impl DataPageSharingPool<OsVmBackend> {
    pub fn new(config: PoolConfig, registry: Arc<SegmentRegistry>) -> Self {
        Self::with_backend(OsVmBackend::new(), config, registry)
    }
}

impl<B: VmBackend> DataPageSharingPool<B> {
    pub fn with_backend(backend: B, config: PoolConfig, registry: Arc<SegmentRegistry>) -> Self {
        Self {
            backend,
            config,
            registry,
            stats: AtomicDomainStats::new(),
            inner: Mutex::new(PoolInner {
                segments: Vec::new(),
                grace_pending: VecDeque::new(),
                empty_committed: VecDeque::new(),
                decommitted: Vec::new(),
            }),
        }
    }

    #[inline]
    pub fn config(&self) -> PoolConfig {
        self.config
    }

    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    #[inline]
    pub fn registry(&self) -> &Arc<SegmentRegistry> {
        &self.registry
    }

    pub fn stats(&self) -> DomainStats {
        self.stats.snapshot()
    }

    /// 分配一张 64 KiB 对齐的数据页（按需清零），返回对外暴露的页基址指针。
    ///
    /// - 常规模式下返回 `RW` 可读写页；
    /// - 若启用了 `dual_view_ro_enforcer`，返回 **RO 暴露视图**基址，上层仅可通过
    ///   [`Self::to_rw_ptr`] 走受控写屏障向 RW 视图写入。
    pub fn alloc_page(
        &self,
        owner_kind: PageOwnerKind,
        owner_index: u32,
        zeroed: bool,
    ) -> io::Result<NonNull<u8>> {
        let mut inner = self.inner.lock();

        // 1. 优先从热池 LIFO 弹出最近刚变空的页（缓存最热、零 syscall）。
        //    quarantine 模式下跳过热复用，确保页走完延迟隔离周期。
        if !self.config.quarantine_no_access {
            if let Some(hot) = inner.empty_committed.pop_back() {
                self.stats.sub_pool_committed(DEFAULT_PAGE_BYTES);
                self.stats.add_live(DEFAULT_PAGE_BYTES);
                self.stats.record_pool_reuse();

                // SAFETY: `hot.addr` 来自本池已初始化 Segment。
                let (hdr, _, meta) = unsafe { SegmentHeader::page_meta_writable_unchecked(hot.addr) };
                if zeroed {
                    let rw = hdr.to_rw_ptr(hot.addr);
                    unsafe { std::ptr::write_bytes(rw, 0, DEFAULT_PAGE_BYTES) };
                }
                meta.set_owner_kind(owner_kind);
                meta.set_owner_index(owner_index);
                meta.set_ro_protected(false);
                meta.set_state(PageState::Active);
                return Ok(NonNull::new(hot.addr as *mut u8).expect("page addr non-null"));
            }
        }

        // 2. 其次复用已 `decommit` 的冷虚拟页槽（重新 `commit`，不增加新 Segment 保留量）。
        if let Some(cold_addr) = inner.decommitted.pop() {
            let page_ptr = NonNull::new(cold_addr as *mut u8).expect("cold addr non-null");
            if !self.config.dual_view_ro_enforcer {
                // SAFETY: `cold_addr` 落在已保留 Segment 内且为 64 KiB 对齐页。
                unsafe {
                    self.backend
                        .commit(page_ptr, DEFAULT_PAGE_BYTES, PageAccess::ReadWrite)?;
                }
            } else {
                // 双视图模式下底层由 section 支撑，只需清零并恢复主视图 RO 保护。
                let (hdr, _, _) = unsafe { SegmentHeader::page_meta_writable_unchecked(cold_addr) };
                unsafe {
                    let _ = self
                        .backend
                        .protect(page_ptr, DEFAULT_PAGE_BYTES, PageAccess::ReadOnly);
                    std::ptr::write_bytes(hdr.to_rw_ptr(cold_addr), 0, DEFAULT_PAGE_BYTES);
                }
            }
            self.stats.sub_decommitted(DEFAULT_PAGE_BYTES);
            self.stats.add_committed(DEFAULT_PAGE_BYTES);
            self.stats.add_live(DEFAULT_PAGE_BYTES);

            let (_, _, meta) = unsafe { SegmentHeader::page_meta_writable_unchecked(cold_addr) };
            // Windows `MEM_COMMIT` 与 Linux `MADV_DONTNEED` 后的首次提交均保证零页，
            // 但为了兼容回退后端与防御性安全，若上层要求 zeroed 且使用非零化后端可再清零。
            if cfg!(miri) && zeroed {
                let (hdr, _, _) = unsafe { SegmentHeader::page_meta_writable_unchecked(cold_addr) };
                unsafe { std::ptr::write_bytes(hdr.to_rw_ptr(cold_addr), 0, DEFAULT_PAGE_BYTES) };
            }
            meta.set_owner_kind(owner_kind);
            meta.set_owner_index(owner_index);
            meta.set_ro_protected(self.config.dual_view_ro_enforcer);
            meta.set_state(PageState::Active);
            return Ok(page_ptr);
        }

        // 3. 从当前 Segment 顺序 bump 新页；若所有段都已满则向 OS 保留一段新 64 MiB Segment。
        let addr = self.bump_new_page_locked(&mut inner)?;
        let page_ptr = NonNull::new(addr as *mut u8).expect("bumped page non-null");
        if !self.config.dual_view_ro_enforcer {
            // SAFETY: 新 bump 页落在刚保留的 64 MiB Segment 内。
            unsafe {
                self.backend
                    .commit(page_ptr, DEFAULT_PAGE_BYTES, PageAccess::ReadWrite)?;
            }
        } else {
            let (hdr, _, _) = unsafe { SegmentHeader::page_meta_writable_unchecked(addr) };
            unsafe { std::ptr::write_bytes(hdr.to_rw_ptr(addr), 0, DEFAULT_PAGE_BYTES) };
        }
        self.stats.add_committed(DEFAULT_PAGE_BYTES);
        self.stats.add_live(DEFAULT_PAGE_BYTES);

        let (_, _, meta) = unsafe { SegmentHeader::page_meta_writable_unchecked(addr) };
        meta.set_owner_kind(owner_kind);
        meta.set_owner_index(owner_index);
        meta.set_ro_protected(self.config.dual_view_ro_enforcer);
        meta.set_state(PageState::Active);
        Ok(page_ptr)
    }

    /// 退休一张空页：先从活跃状态转入 `GracePending`（记录安全纪元）；
    /// 若调用方已经处于完全单线程/已过安全点场景，可通过 `retire_page_immediate` 直接进热池。
    ///
    /// # Safety
    /// `ptr` 必须是由本池分配的 64 KiB 页基址，且已从上层活跃结构中摘除。
    pub unsafe fn retire_page(
        &self,
        ptr: NonNull<u8>,
        retire_gc_cycle: u64,
        retire_qsbr_epoch: u64,
    ) {
        let addr = ptr.as_ptr() as usize;
        debug_assert_eq!(addr % DEFAULT_PAGE_BYTES, 0);

        let (_, _, meta) = unsafe { SegmentHeader::page_meta_writable_unchecked(addr) };
        meta.set_owner_index(PageMeta::NO_OWNER_INDEX);
        meta.set_owner_kind(PageOwnerKind::FreeGracePending);
        meta.set_retire_epochs(retire_gc_cycle, retire_qsbr_epoch);
        meta.set_state(PageState::GracePending);

        // 调试隔离模式：进入宽限期即刻打 `NoAccess`，抓并发 Marker / QSBR 提前读。
        if self.config.quarantine_no_access {
            let _ = unsafe {
                self.backend
                    .protect(ptr, DEFAULT_PAGE_BYTES, PageAccess::NoAccess)
            };
        }

        let mut inner = self.inner.lock();
        self.stats.sub_live(DEFAULT_PAGE_BYTES);
        self.stats.add_grace_pending(DEFAULT_PAGE_BYTES);
        inner.grace_pending.push_back(PendingGracePage {
            addr,
            retire_gc_cycle,
            retire_qsbr_epoch,
        });
    }

    /// 在调用方已证明无任何并发读者（例如 STW 结束或单线程测试释放）时直接回收至热池。
    ///
    /// # Safety
    /// `ptr` 必须是由本池分配的 64 KiB 页基址，且此时绝无任何并发线程可能再读写该页。
    pub unsafe fn retire_page_immediate(&self, ptr: NonNull<u8>) {
        if self.config.quarantine_no_access {
            // 调试隔离模式下强制走宽限期打 NoAccess，避免立即热复用掩盖 UAF。
            unsafe { self.retire_page(ptr, 0, 0) };
            return;
        }
        let addr = ptr.as_ptr() as usize;
        debug_assert_eq!(addr % DEFAULT_PAGE_BYTES, 0);

        let (_, _, meta) = unsafe { SegmentHeader::page_meta_writable_unchecked(addr) };
        // 若此前被 `EpochRoBarrierTrap` 设为只读，归还热池前恢复可写。
        if !self.config.dual_view_ro_enforcer && meta.is_ro_protected() {
            let _ = unsafe {
                self.backend
                    .protect(ptr, DEFAULT_PAGE_BYTES, PageAccess::ReadWrite)
            };
            meta.set_ro_protected(false);
        }
        meta.set_owner_index(PageMeta::NO_OWNER_INDEX);
        meta.set_owner_kind(PageOwnerKind::FreeCommitted);
        meta.set_state(PageState::EmptyCommitted);

        let mut inner = self.inner.lock();
        self.stats.sub_live(DEFAULT_PAGE_BYTES);
        self.stats.add_pool_committed(DEFAULT_PAGE_BYTES);
        inner.empty_committed.push_back(HotEmptyPage {
            addr,
            became_empty_at: Instant::now(),
        });
    }

    /// 将已经发生过子页级 `decommit` 的空页整页 `decommit` 并直接归入 `Decommitted` 冷槽，
    /// 严格维护 `empty_committed` 热池中每一张页都必须 100% 全页已提交的不变量（防止 Windows AV）。
    ///
    /// # Safety
    /// `ptr` 必须是由本池分配的 64 KiB 页基址，且当前无任何并发读写者访问该页。
    pub unsafe fn retire_page_decommitted_now(&self, ptr: NonNull<u8>) {
        let addr = ptr.as_ptr() as usize;
        debug_assert_eq!(addr % DEFAULT_PAGE_BYTES, 0);

        if !self.config.dual_view_ro_enforcer {
            // Windows 允许对含部分已 decommit 子页的 64 KiB 区间再次整块调用 MEM_DECOMMIT，
            // Linux 允许整块 madvise(MADV_DONTNEED) + mprotect(PROT_NONE)。
            let _ = unsafe { self.backend.decommit(ptr, DEFAULT_PAGE_BYTES) };
        } else {
            let _ = unsafe {
                self.backend
                    .protect(ptr, DEFAULT_PAGE_BYTES, PageAccess::NoAccess)
            };
        }

        let (_, _, meta) = unsafe { SegmentHeader::page_meta_writable_unchecked(addr) };
        meta.set_owner_index(PageMeta::NO_OWNER_INDEX);
        meta.set_owner_kind(PageOwnerKind::FreeDecommitted);
        meta.set_ro_protected(false);
        meta.set_state(PageState::Decommitted);

        let mut inner = self.inner.lock();
        self.stats.sub_live(DEFAULT_PAGE_BYTES);
        self.stats.sub_committed(DEFAULT_PAGE_BYTES);
        self.stats.add_decommitted(DEFAULT_PAGE_BYTES);
        self.stats.record_scavenge(DEFAULT_PAGE_BYTES);
        inner.decommitted.push(addr);
    }

    /// 协作式推进一轮 Scavenger：
    /// 1. 检查 `GracePending` 中已通过 `gate` 安全门闩的页，晋升至 `EmptyCommitted`；
    /// 2. 在 `budget_pages` 预算内，将超出热保留水位或闲置超时的冷页批量 `decommit` 归还 OS。
    pub fn scavenge_once(&self, gate: ScavengeGate, budget_pages: usize) -> ScavengeReport {
        self.scavenge_at(gate, Instant::now(), budget_pages, false)
    }

    /// 强制回收全部满足安全门闩的空闲页（忽略 `hot_reserve_pages` 与 `scavenge_delay`，用于空闲/内存压力/测试）。
    pub fn scavenge_aggressive(&self, gate: ScavengeGate, budget_pages: usize) -> ScavengeReport {
        self.scavenge_at(gate, Instant::now(), budget_pages, true)
    }

    pub fn scavenge_at(
        &self,
        gate: ScavengeGate,
        now: Instant,
        budget_pages: usize,
        ignore_hot_reserve: bool,
    ) -> ScavengeReport {
        let mut inner = self.inner.lock();
        let mut report = ScavengeReport::default();

        // 1. 仅推进已同时跨过 GC 周期与 QSBR 宽限期的页。
        let pending_len = inner.grace_pending.len();
        for _ in 0..pending_len {
            let Some(item) = inner.grace_pending.pop_front() else {
                break;
            };
            if gate.can_reclaim(item.retire_gc_cycle, item.retire_qsbr_epoch) {
                let page_ptr = NonNull::new(item.addr as *mut u8).expect("grace addr non-null");
                let (_, _, meta) = unsafe { SegmentHeader::page_meta_writable_unchecked(item.addr) };
                if self.config.quarantine_no_access {
                    // 隔离模式下直接 decommit 归还 OS，避免立即回流热池。
                    if !self.config.dual_view_ro_enforcer {
                        let _ = unsafe { self.backend.decommit(page_ptr, DEFAULT_PAGE_BYTES) };
                    }
                    meta.set_owner_kind(PageOwnerKind::FreeDecommitted);
                    meta.set_state(PageState::Decommitted);
                    meta.set_ro_protected(false);
                    self.stats.sub_grace_pending(DEFAULT_PAGE_BYTES);
                    self.stats.sub_committed(DEFAULT_PAGE_BYTES);
                    self.stats.add_decommitted(DEFAULT_PAGE_BYTES);
                    self.stats.record_scavenge(DEFAULT_PAGE_BYTES);
                    inner.decommitted.push(item.addr);
                    report.promoted_from_grace += 1;
                    report.decommitted_pages += 1;
                    report.reclaimed_bytes += DEFAULT_PAGE_BYTES;
                } else {
                    if !self.config.dual_view_ro_enforcer && meta.is_ro_protected() {
                        let _ = unsafe {
                            self.backend
                                .protect(page_ptr, DEFAULT_PAGE_BYTES, PageAccess::ReadWrite)
                        };
                        meta.set_ro_protected(false);
                    }
                    meta.set_owner_kind(PageOwnerKind::FreeCommitted);
                    meta.set_state(PageState::EmptyCommitted);
                    self.stats.sub_grace_pending(DEFAULT_PAGE_BYTES);
                    self.stats.add_pool_committed(DEFAULT_PAGE_BYTES);
                    inner.empty_committed.push_back(HotEmptyPage {
                        addr: item.addr,
                        became_empty_at: now,
                    });
                    report.promoted_from_grace += 1;
                }
            } else {
                inner.grace_pending.push_back(item);
            }
        }

        // 2. 在预算内从热池队头摘出本轮需要 `decommit` 的冷页（随后释放互斥锁，
        //    按地址排序并将同 Segment 内连续页合并为单次 OS 批量 `decommit`，对标 libpas / mimalloc）。
        let max_decommit = if budget_pages == 0 {
            self.config.default_budget_pages
        } else {
            budget_pages
        };
        let mut candidates: Vec<HotEmptyPage> = Vec::new();
        while candidates.len() < max_decommit {
            let should_decommit = match inner.empty_committed.front() {
                None => false,
                Some(oldest) => {
                    ignore_hot_reserve
                        || inner.empty_committed.len() > self.config.hot_reserve_pages
                        || now.saturating_duration_since(oldest.became_empty_at)
                            >= self.config.scavenge_delay
                }
            };
            if !should_decommit {
                break;
            }
            let Some(cold) = inner.empty_committed.pop_front() else {
                break;
            };
            candidates.push(cold);
        }
        drop(inner);

        if candidates.is_empty() {
            return report;
        }

        // 按虚拟地址升序排序，合并同 64 MiB Segment 内连续 64 KiB 页区间，大幅减少
        // Windows `VirtualFree(MEM_DECOMMIT)` 系统调用次数与内核 VAD 锁争用。
        candidates.sort_unstable_by_key(|p| p.addr);

        let mut succeeded: Vec<usize> = Vec::with_capacity(candidates.len());
        let mut failed: Vec<HotEmptyPage> = Vec::new();
        let seg_mask = !(DEFAULT_SEGMENT_BYTES - 1);

        let mut run_start = 0usize;
        while run_start < candidates.len() {
            let base_addr = candidates[run_start].addr;
            let base_seg = base_addr & seg_mask;
            let mut run_end = run_start + 1;
            while run_end < candidates.len() {
                let prev = candidates[run_end - 1].addr;
                let curr = candidates[run_end].addr;
                if curr == prev + DEFAULT_PAGE_BYTES && (curr & seg_mask) == base_seg {
                    run_end += 1;
                } else {
                    break;
                }
            }

            let run_pages = run_end - run_start;
            let run_bytes = run_pages * DEFAULT_PAGE_BYTES;
            let run_ptr = NonNull::new(base_addr as *mut u8).expect("empty run addr non-null");
            let run_ok = if !self.config.dual_view_ro_enforcer {
                unsafe { self.backend.decommit(run_ptr, run_bytes) }.is_ok()
            } else {
                // 双视图模式将主视图置为 NoAccess 标记为未分配态。
                let _ = unsafe { self.backend.protect(run_ptr, run_bytes, PageAccess::NoAccess) };
                true
            };

            if run_ok {
                for cold in &candidates[run_start..run_end] {
                    let (_, _, meta) =
                        unsafe { SegmentHeader::page_meta_writable_unchecked(cold.addr) };
                    meta.set_owner_kind(PageOwnerKind::FreeDecommitted);
                    meta.set_state(PageState::Decommitted);
                    meta.set_ro_protected(false);
                    succeeded.push(cold.addr);
                }
            } else {
                failed.extend_from_slice(&candidates[run_start..run_end]);
            }

            run_start = run_end;
        }

        if !succeeded.is_empty() {
            let reclaimed = succeeded.len() * DEFAULT_PAGE_BYTES;
            self.stats.sub_pool_committed(reclaimed);
            self.stats.sub_committed(reclaimed);
            self.stats.add_decommitted(reclaimed);
            self.stats.record_scavenge(reclaimed);
            report.decommitted_pages += succeeded.len();
            report.reclaimed_bytes += reclaimed;
        }

        let mut inner = self.inner.lock();
        inner.decommitted.extend(succeeded);
        for cold in failed {
            // 罕见情况下 decommit 失败则退回热池，绝不丢失页所有权。
            inner.empty_committed.push_back(cold);
        }

        report
    }

    /// 调试辅助（`EpochRoBarrierTrap`）：批量将当前所有活跃 GC 页切换为只读或恢复可写。
    ///
    /// 返回本次变更权限的页数。
    pub unsafe fn set_all_active_gc_pages_read_only(&self, read_only: bool) -> io::Result<usize> {
        if self.config.dual_view_ro_enforcer {
            // 双视图模式下主视图天生恒为 RO，无需逐页 protect。
            return Ok(0);
        }
        let inner = self.inner.lock();
        let target_access = if read_only {
            PageAccess::ReadOnly
        } else {
            PageAccess::ReadWrite
        };
        let mut changed = 0usize;
        for seg in &inner.segments {
            let hdr = unsafe { &*(seg.header_rw_base.as_ptr() as *const SegmentHeader) };
            for page_idx in 1..seg.bump_page_idx {
                let meta = &hdr.pages[page_idx];
                if meta.state() == PageState::Active && meta.owner_kind().is_gc_block() {
                    let addr = (seg.base.as_ptr() as usize) + (page_idx << DEFAULT_PAGE_SHIFT);
                    let ptr = NonNull::new(addr as *mut u8).expect("active page non-null");
                    unsafe { self.backend.protect(ptr, DEFAULT_PAGE_BYTES, target_access)? };
                    meta.set_ro_protected(read_only);
                    changed += 1;
                }
            }
        }
        Ok(changed)
    }

    /// 调试辅助：单页权限临时切换（例如只读陷阱验证合法写后放行）。
    ///
    /// # Safety
    /// `page_base` 必须为本池中已提交的 64 KiB 对齐页基址。
    pub unsafe fn protect_page(&self, page_base: usize, access: PageAccess) -> io::Result<()> {
        debug_assert_eq!(page_base % DEFAULT_PAGE_BYTES, 0);
        let ptr = NonNull::new(page_base as *mut u8).expect("page_base non-null");
        unsafe { self.backend.protect(ptr, DEFAULT_PAGE_BYTES, access)? };
        let (_, _, meta) = unsafe { SegmentHeader::page_meta_writable_unchecked(page_base) };
        meta.set_ro_protected(access == PageAccess::ReadOnly);
        Ok(())
    }

    /// 将主视图（RO）指针转换为受控写入视图（RW）指针。
    ///
    /// - 在普通模式下恒等返回 `addr as *mut u8`（零开销）；
    /// - 在 `dual_view_ro_enforcer` 模式下返回对应 RW 别名地址，专供合法写屏障使用。
    #[inline]
    pub fn to_rw_ptr(&self, addr: usize) -> *mut u8 {
        if !self.config.dual_view_ro_enforcer {
            return addr as *mut u8;
        }
        if let Some((hdr, _, _)) = self.registry.lookup_page_meta(addr) {
            hdr.to_rw_ptr(addr)
        } else {
            addr as *mut u8
        }
    }

    fn bump_new_page_locked(&self, inner: &mut PoolInner) -> io::Result<usize> {
        for seg in &mut inner.segments {
            if seg.bump_page_idx < seg.page_count {
                let idx = seg.bump_page_idx;
                seg.bump_page_idx += 1;
                return Ok((seg.base.as_ptr() as usize) + (idx << DEFAULT_PAGE_SHIFT));
            }
        }

        // 所有现有 Segment 已满，新建一段 64 MiB 对齐 Segment。
        let seg = self.allocate_segment()?;
        let addr = (seg.base.as_ptr() as usize) + (1 << DEFAULT_PAGE_SHIFT);
        let mut seg = seg;
        seg.bump_page_idx = 2; // 0 = SegmentHeader，1 = 本次分配页
        inner.segments.push(seg);
        Ok(addr)
    }

    fn allocate_segment(&self) -> io::Result<ManagedSegment> {
        if self.config.dual_view_ro_enforcer {
            let dual = self.backend.map_dual_view(
                DEFAULT_SEGMENT_BYTES,
                DEFAULT_SEGMENT_BYTES,
                PageAccess::ReadOnly,
            )?;
            let rw_delta = dual.rw_view_delta();
            let base = dual.primary_base;
            let header_rw_base = dual.secondary_rw_base;
            // SAFETY: 副视图整段 RW 可写，直接在第 0 页初始化 `SegmentHeader`。
            unsafe {
                SegmentHeader::init_in_place(
                    header_rw_base.as_ptr(),
                    self.config.heap_id,
                    DEFAULT_SEGMENT_BYTES,
                    PAGES_PER_SEGMENT,
                    rw_delta,
                );
            }
            self.registry
                .register_segment(base.as_ptr() as usize, DEFAULT_SEGMENT_BYTES);
            self.stats.add_reserved(DEFAULT_SEGMENT_BYTES);
            self.stats.add_committed(DEFAULT_PAGE_BYTES);
            return Ok(ManagedSegment {
                base,
                backing: SegmentBacking::DualView(dual),
                header_rw_base,
                bump_page_idx: 1,
                page_count: PAGES_PER_SEGMENT,
            });
        }

        let resv = self
            .backend
            .reserve_aligned(DEFAULT_SEGMENT_BYTES, DEFAULT_SEGMENT_BYTES, false)?;
        let base = resv.aligned_base;
        // 提交第 0 页用于存放 `SegmentHeader`。
        if let Err(err) = unsafe {
            self.backend
                .commit(base, DEFAULT_PAGE_BYTES, PageAccess::ReadWrite)
        } {
            let _ = unsafe { self.backend.release(resv) };
            return Err(err);
        }
        unsafe {
            SegmentHeader::init_in_place(
                base.as_ptr(),
                self.config.heap_id,
                DEFAULT_SEGMENT_BYTES,
                PAGES_PER_SEGMENT,
                0,
            );
        }
        self.registry
            .register_segment(base.as_ptr() as usize, DEFAULT_SEGMENT_BYTES);
        self.stats.add_reserved(DEFAULT_SEGMENT_BYTES);
        self.stats.add_committed(DEFAULT_PAGE_BYTES);
        Ok(ManagedSegment {
            base,
            backing: SegmentBacking::Standard(resv),
            header_rw_base: base,
            bump_page_idx: 1,
            page_count: PAGES_PER_SEGMENT,
        })
    }
}

impl<B: VmBackend> Drop for DataPageSharingPool<B> {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        for seg in inner.segments.drain(..) {
            let base_addr = seg.base.as_ptr() as usize;
            self.registry.unregister_segment(base_addr);
            match seg.backing {
                SegmentBacking::Standard(resv) => {
                    let _ = unsafe { self.backend.release(resv) };
                }
                SegmentBacking::DualView(dual) => {
                    let _ = unsafe { self.backend.unmap_dual_view(dual) };
                }
            }
        }
    }
}
