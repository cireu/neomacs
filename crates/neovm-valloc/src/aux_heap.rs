//! 域 2：`AuxiliaryHeap`（面向 Lisp 变长 Payload 的三层分配器）。
//!
//! 借鉴 libpas 三层分工并与域 1 物理共用 `DataPageSharingPool`：
//! - **小对象（`<= 2 KiB`）**：Segregated Size Class（等长槽位 + 页内占用位图，按大小类分桶管理，
//!   释放时通过 64 MiB 对齐段头 `PageOwnerKind::AuxSegregated` O(1) 定位页，**零 per-object HashMap**）；
//! - **中对象（`2 KiB < size <= 16 KiB`）**：Bitfit（64B granule 双位图：`alloc_bitmap` + `end_bitmap`，
//!   释放时通过 `SegmentHeader` + `end_bitmap` O(1) 还原长度、零 per-object HashMap，
//!   完整 4 KiB 子页变空时直接子页级 `decommit`）；
//! - **大对象（`> 16 KiB`）**：独立 4 KiB 对齐 Large 分配，释放后直接归还 OS；
//! - **可选 `gwp-asan` 采样护栏**：每 `1/N` 次将分配放入前后夹 `NoAccess` 保护页的采样槽（右对齐抓写越界），
//!   释放后立刻置 `NoAccess` 抓 UAF；
//! - **精确原子字节记账**：`live_bytes()` / `pressure_stats()` 可直接驱动 Riptide `SpaceTimeScheduler`。

use std::collections::HashMap;
use std::io;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::debug::VallocDebugConfig;
use crate::gc_heap::GcBlockHeap;
use crate::os_vm::{OsVmBackend, PageAccess, VmBackend, VmReservation, align_down, align_up};
use crate::pool::{DataPageSharingPool, PoolConfig};
use crate::segment::{DEFAULT_PAGE_BYTES, PageOwnerKind, SegmentRegistry};
use crate::telemetry::{AtomicDomainStats, DomainStats};

/// Segregated 小对象尺寸表（<= 2 KiB，约 12.5%~25% 步进，全为 16B 倍数）。
const SEGREGATED_CLASSES: &[usize] = &[
    16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024,
    1280, 1536, 1792, 2048,
];
const NUM_SEGREGATED_CLASSES: usize = SEGREGATED_CLASSES.len();

/// Bitfit 中对象上限：16 KiB。
pub const AUX_BITFIT_MAX_BYTES: usize = 16 * 1024;
/// Bitfit granule 大小：64 字节（每 64 KiB 页 1024 个 granule = 16 个 u64）。
const AUX_BITFIT_GRANULE: usize = 64;
const AUX_BITFIT_GRANULES_PER_PAGE: usize = DEFAULT_PAGE_BYTES / AUX_BITFIT_GRANULE; // 1024
const AUX_BITFIT_WORDS: usize = AUX_BITFIT_GRANULES_PER_PAGE / 64; // 16

/// `AuxiliaryHeap` 压力统计（供 Riptide `SpaceTimeScheduler` 直接消费）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuxPressureStats {
    pub live_bytes: usize,
    pub alloc_since_gc: usize,
    pub domain: DomainStats,
}

#[derive(Clone, Copy, Debug)]
struct SegregatedPage {
    base: NonNull<u8>,
    class_idx: usize,
    slot_size: usize,
    slot_count: usize,
    used_slots: usize,
    /// 每个 bit 表示对应槽位是否已分配（64 * 64 = 4096 槽位，覆盖最小 16B 类）。
    bitmap: [u64; 64],
}

// SAFETY: 由 `AuxInner` 互斥锁保护。
unsafe impl Send for SegregatedPage {}

impl SegregatedPage {
    fn new(base: NonNull<u8>, class_idx: usize) -> Self {
        let slot_size = SEGREGATED_CLASSES[class_idx];
        let slot_count = DEFAULT_PAGE_BYTES / slot_size;
        Self {
            base,
            class_idx,
            slot_size,
            slot_count,
            used_slots: 0,
            bitmap: [0; 64],
        }
    }

    #[inline]
    fn has_free_slot(&self) -> bool {
        self.used_slots < self.slot_count
    }

    fn alloc_slot(&mut self) -> Option<NonNull<u8>> {
        if self.used_slots >= self.slot_count {
            return None;
        }
        let words = self.slot_count.div_ceil(64);
        for w in 0..words {
            let inv = !self.bitmap[w];
            if inv != 0 {
                let bit = inv.trailing_zeros() as usize;
                let slot = w * 64 + bit;
                if slot < self.slot_count {
                    self.bitmap[w] |= 1u64 << bit;
                    self.used_slots += 1;
                    let ptr = unsafe {
                        NonNull::new_unchecked(self.base.as_ptr().add(slot * self.slot_size))
                    };
                    return Some(ptr);
                }
            }
        }
        None
    }

    fn free_slot(&mut self, addr: usize) -> bool {
        let base = self.base.as_ptr() as usize;
        if addr < base || addr >= base + DEFAULT_PAGE_BYTES {
            return false;
        }
        let offset = addr - base;
        if offset % self.slot_size != 0 {
            return false;
        }
        let slot = offset / self.slot_size;
        if slot >= self.slot_count {
            return false;
        }
        let w = slot >> 6;
        let b = slot & 63;
        debug_assert_ne!(
            self.bitmap[w] & (1u64 << b),
            0,
            "double free in SegregatedPage"
        );
        self.bitmap[w] &= !(1u64 << b);
        self.used_slots -= 1;
        true
    }
}

struct BitfitAuxPage {
    base: NonNull<u8>,
    /// bit = 1 表示该 64B granule 已分配。
    alloc_bitmap: [u64; AUX_BITFIT_WORDS],
    /// bit = 1 表示该 granule 是某对象的最后一个 granule（libpas 同款 2-bit/granule 编码，O(1) 定位对象尾）。
    end_bitmap: [u64; AUX_BITFIT_WORDS],
    used_granules: usize,
    /// 记录哪些 4 KiB 子页已被子页级 `decommit`（16 个 4 KiB 子页对应 16 bits）。
    decommitted_subpages: u16,
}

// SAFETY: 由 `AuxInner` 互斥锁保护。
unsafe impl Send for BitfitAuxPage {}

impl BitfitAuxPage {
    fn new(base: NonNull<u8>) -> Self {
        Self {
            base,
            alloc_bitmap: [0; AUX_BITFIT_WORDS],
            end_bitmap: [0; AUX_BITFIT_WORDS],
            used_granules: 0,
            decommitted_subpages: 0,
        }
    }

    fn find_run(&self, need: usize, align_g: usize) -> Option<usize> {
        if need == 0 || need > AUX_BITFIT_GRANULES_PER_PAGE - self.used_granules {
            return None;
        }
        let step = align_g.max(1);
        let mut start = 0usize;
        while start + need <= AUX_BITFIT_GRANULES_PER_PAGE {
            let mut ok = true;
            let mut fail = start;
            for g in start..(start + need) {
                if (self.alloc_bitmap[g >> 6] & (1u64 << (g & 63))) != 0 {
                    ok = false;
                    fail = g;
                    break;
                }
            }
            if ok {
                return Some(start);
            }
            start = (fail + 1).div_ceil(step) * step;
        }
        None
    }

    fn mark_alloc(&mut self, start: usize, count: usize) {
        debug_assert!(count > 0 && start + count <= AUX_BITFIT_GRANULES_PER_PAGE);
        for g in start..(start + count) {
            self.alloc_bitmap[g >> 6] |= 1u64 << (g & 63);
            self.end_bitmap[g >> 6] &= !(1u64 << (g & 63));
        }
        let end_g = start + count - 1;
        self.end_bitmap[end_g >> 6] |= 1u64 << (end_g & 63);
        self.used_granules += count;
    }

    /// 通过 `end_bitmap` 从 `start` 起 O(1) 扫描对象结束 granule 并释放整段 run，返回释放的 granule 数。
    fn free_run_from(&mut self, start: usize) -> Option<usize> {
        if start >= AUX_BITFIT_GRANULES_PER_PAGE {
            return None;
        }
        debug_assert_ne!(
            self.alloc_bitmap[start >> 6] & (1u64 << (start & 63)),
            0,
            "double free in BitfitAuxPage"
        );
        let mut w = start >> 6;
        let mut mask = !0u64 << (start & 63);
        let mut end_g = None;
        while w < AUX_BITFIT_WORDS {
            let hits = self.end_bitmap[w] & mask;
            if hits != 0 {
                end_g = Some(w * 64 + (hits.trailing_zeros() as usize));
                break;
            }
            w += 1;
            mask = !0u64;
        }
        let end_g = end_g?;
        let count = end_g - start + 1;
        for g in start..=end_g {
            self.alloc_bitmap[g >> 6] &= !(1u64 << (g & 63));
        }
        self.end_bitmap[end_g >> 6] &= !(1u64 << (end_g & 63));
        self.used_granules -= count;
        Some(count)
    }
}

struct GuardedSampleSlot {
    resv: VmReservation,
    payload_page: NonNull<u8>,
    payload_bytes: usize,
    size: usize,
}

// SAFETY: 由 `AuxInner` 互斥锁保护。
unsafe impl Send for GuardedSampleSlot {}

struct LargeAuxAlloc {
    resv: VmReservation,
    size: usize,
}

// SAFETY: 由 `AuxInner` 互斥锁保护。
unsafe impl Send for LargeAuxAlloc {}

struct AuxInner {
    /// 每个 Segregated 大小类的活跃非满页列表（页基址），实现 O(1) 热路径查找。
    seg_active_by_class: [Vec<usize>; NUM_SEGREGATED_CLASSES],
    /// 页基址 -> SegregatedPage（页级映射而非对象级映射：每 64 KiB 仅 1 项）。
    segregated: HashMap<usize, SegregatedPage>,
    /// 页基址 -> BitfitAuxPage。
    bitfit: HashMap<usize, BitfitAuxPage>,
    /// 大对象（> 16 KiB）独立映射表。
    large: HashMap<usize, LargeAuxAlloc>,
    /// GWP-ASan 采样槽表。
    gwp_live: HashMap<usize, GuardedSampleSlot>,
    /// 已释放但暂留 `NoAccess` 的采样槽（延迟释放以抓 UAF）。
    gwp_quarantine: Vec<GuardedSampleSlot>,
}

/// 域 2：Lisp 变长 Payload 分配器。
pub struct AuxiliaryHeap<B: VmBackend = OsVmBackend> {
    pool: Arc<DataPageSharingPool<B>>,
    gwp_sample_rate: usize,
    alloc_counter: AtomicU64,
    alloc_since_gc: AtomicUsize,
    stats: AtomicDomainStats,
    inner: Mutex<AuxInner>,
}

impl AuxiliaryHeap<OsVmBackend> {
    /// 进程级默认共享 `AuxiliaryHeap`：
    /// - 常规模式（含 `ro-barrier`/`quarantine`）直接与域 1 `GcBlockHeap::global()` 共用同一
    ///   `DataPageSharingPool`，跨 Cons / 11 类 ObjectPage / String / Vector 互通复用 64 KiB 物理页；
    /// - 若启用了 `dual-barrier`（域 1 为 RO 双视图），则为域 2 自动分配独立 RW 共享池以免干扰。
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<AuxiliaryHeap<OsVmBackend>> = OnceLock::new();
        GLOBAL.get_or_init(|| {
            let debug = VallocDebugConfig::from_env();
            let gc = GcBlockHeap::global();
            let pool = if gc.debug_config().dual_mapped_barrier {
                let mut cfg = PoolConfig::default();
                cfg.quarantine_no_access = debug.quarantine_no_access;
                Arc::new(DataPageSharingPool::new(
                    cfg,
                    Arc::new(SegmentRegistry::new()),
                ))
            } else {
                gc.shared_pool()
            };
            AuxiliaryHeap::new(pool, debug.gwp_asan_sample_rate)
        })
    }
}

impl<B: VmBackend> AuxiliaryHeap<B> {
    pub fn new(pool: Arc<DataPageSharingPool<B>>, gwp_sample_rate: usize) -> Self {
        Self {
            pool,
            gwp_sample_rate,
            alloc_counter: AtomicU64::new(0),
            alloc_since_gc: AtomicUsize::new(0),
            stats: AtomicDomainStats::new(),
            inner: Mutex::new(AuxInner {
                seg_active_by_class: std::array::from_fn(|_| Vec::new()),
                segregated: HashMap::new(),
                bitfit: HashMap::new(),
                large: HashMap::new(),
                gwp_live: HashMap::new(),
                gwp_quarantine: Vec::new(),
            }),
        }
    }

    /// O(1) 无锁读取当前活跃 Payload 净字节数（供 Riptide `SpaceTimeScheduler` 热路径直读）。
    #[inline]
    pub fn live_bytes(&self) -> usize {
        self.stats.snapshot().live_bytes
    }

    pub fn pressure_stats(&self) -> AuxPressureStats {
        let domain = self.stats.snapshot();
        AuxPressureStats {
            live_bytes: domain.live_bytes,
            alloc_since_gc: self.alloc_since_gc.load(Ordering::Relaxed),
            domain,
        }
    }

    /// GC 周期结束时重置本轮新增外部分配计数。
    pub fn reset_alloc_since_gc(&self) {
        self.alloc_since_gc.store(0, Ordering::Relaxed);
    }

    /// 分配一段至少 `size` 字节、`align` 对齐的变长 Payload 缓冲。
    #[inline]
    pub fn alloc(&self, size: usize, align: usize) -> io::Result<NonNull<u8>> {
        self.alloc_usable(size, align).map(|(ptr, _)| ptr)
    }

    /// 分配缓冲并返回 `(ptr, actual_usable_bytes)`，让 `LispString`/`LispValueVec` 直接利用
    /// Size Class / Granule 对齐后的真实可用容量以减少扩容次数。
    pub fn alloc_usable(&self, size: usize, align: usize) -> io::Result<(NonNull<u8>, usize)> {
        let req_size = size.max(1);
        let eff_align = align.max(1).next_power_of_two();
        let seq = self.alloc_counter.fetch_add(1, Ordering::Relaxed) + 1;

        // 1. 若开启 `gwp-asan` 采样且命中周期，则分配带前后 `NoAccess` Guard Page 的右对齐采样槽。
        let os_page = self.pool.backend().os_page_size().max(4096);
        if self.gwp_sample_rate > 0
            && (seq as usize) % self.gwp_sample_rate == 0
            && req_size <= DEFAULT_PAGE_BYTES
            && eff_align <= os_page
        {
            if let Ok(ptr) = self.alloc_gwp_guarded(req_size, eff_align) {
                return Ok((ptr, req_size));
            }
        }

        let mut inner = self.inner.lock();

        // 2. 小对象（<= 2 KiB）：Segregated Size Class（按大小类 O(1) 命中非满页）。
        if req_size <= 2048 && eff_align <= 2048 {
            if let Some(class_idx) = SEGREGATED_CLASSES
                .iter()
                .position(|&s| s >= req_size && s % eff_align == 0)
            {
                let slot_size = SEGREGATED_CLASSES[class_idx];
                while let Some(&page_base) = inner.seg_active_by_class[class_idx].last() {
                    let alloc_res = inner
                        .segregated
                        .get_mut(&page_base)
                        .and_then(|p| p.alloc_slot().map(|ptr| (ptr, p.has_free_slot())));
                    match alloc_res {
                        Some((ptr, still_has_free)) => {
                            if !still_has_free {
                                inner.seg_active_by_class[class_idx].pop();
                            }
                            self.stats.add_live(slot_size);
                            self.alloc_since_gc.fetch_add(slot_size, Ordering::Relaxed);
                            return Ok((ptr, slot_size));
                        }
                        None => {
                            inner.seg_active_by_class[class_idx].pop();
                        }
                    }
                }

                let page_ptr = self
                    .pool
                    .alloc_page(PageOwnerKind::AuxSegregated, class_idx as u32, false)?;
                let page_base = page_ptr.as_ptr() as usize;
                let mut page = SegregatedPage::new(page_ptr, class_idx);
                let ptr = page.alloc_slot().expect("fresh segregated page has slot");
                let still_has_free = page.has_free_slot();
                inner.segregated.insert(page_base, page);
                if still_has_free {
                    inner.seg_active_by_class[class_idx].push(page_base);
                }
                self.stats.add_committed(DEFAULT_PAGE_BYTES);
                self.stats.add_live(slot_size);
                self.alloc_since_gc.fetch_add(slot_size, Ordering::Relaxed);
                return Ok((ptr, slot_size));
            }
        }

        // 3. 中对象（<= 16 KiB）：Bitfit（双位图 O(1) 释放 + 4 KiB 子页 decommit）。
        if req_size <= AUX_BITFIT_MAX_BYTES && eff_align <= AUX_BITFIT_MAX_BYTES {
            let need_g = align_up(req_size, AUX_BITFIT_GRANULE) / AUX_BITFIT_GRANULE;
            let align_g = (eff_align / AUX_BITFIT_GRANULE).max(1);
            let backend = self.pool.backend();

            for page in inner.bitfit.values_mut() {
                if let Some(start_g) = page.find_run(need_g, align_g) {
                    let first_sub = (start_g * AUX_BITFIT_GRANULE) / 4096;
                    let last_sub = ((start_g + need_g) * AUX_BITFIT_GRANULE - 1) / 4096;
                    for sub in first_sub..=last_sub {
                        if (page.decommitted_subpages & (1u16 << sub)) != 0 {
                            let sub_ptr = unsafe {
                                NonNull::new_unchecked(page.base.as_ptr().add(sub * 4096))
                            };
                            unsafe { backend.commit(sub_ptr, 4096, PageAccess::ReadWrite)? };
                            page.decommitted_subpages &= !(1u16 << sub);
                            self.stats.sub_decommitted(4096);
                            self.stats.add_committed(4096);
                        }
                    }
                    page.mark_alloc(start_g, need_g);
                    let ptr = unsafe {
                        NonNull::new_unchecked(page.base.as_ptr().add(start_g * AUX_BITFIT_GRANULE))
                    };
                    let bytes = need_g * AUX_BITFIT_GRANULE;
                    self.stats.add_live(bytes);
                    self.alloc_since_gc.fetch_add(bytes, Ordering::Relaxed);
                    return Ok((ptr, bytes));
                }
            }

            let page_ptr = self.pool.alloc_page(PageOwnerKind::AuxBitfit, 0, false)?;
            let page_base = page_ptr.as_ptr() as usize;
            let mut page = BitfitAuxPage::new(page_ptr);
            page.mark_alloc(0, need_g);
            let bytes = need_g * AUX_BITFIT_GRANULE;
            inner.bitfit.insert(page_base, page);
            self.stats.add_committed(DEFAULT_PAGE_BYTES);
            self.stats.add_live(bytes);
            self.alloc_since_gc.fetch_add(bytes, Ordering::Relaxed);
            return Ok((page_ptr, bytes));
        }

        // 4. 大对象（> 16 KiB）：直接从后端按 OS 页保留并提交。
        let os_page = self.pool.backend().os_page_size().max(4096);
        let mapped_len = align_up(req_size, os_page);
        let resv = self
            .pool
            .backend()
            .reserve_aligned(mapped_len, eff_align.max(os_page), false)?;
        if let Err(err) = unsafe {
            self.pool
                .backend()
                .commit(resv.aligned_base, mapped_len, PageAccess::ReadWrite)
        } {
            let _ = unsafe { self.pool.backend().release(resv) };
            return Err(err);
        }
        let ptr = resv.aligned_base;
        let addr = ptr.as_ptr() as usize;
        inner.large.insert(
            addr,
            LargeAuxAlloc {
                resv,
                size: mapped_len,
            },
        );
        self.stats.add_reserved(resv.aligned_len);
        self.stats.add_committed(mapped_len);
        self.stats.add_live(mapped_len);
        self.alloc_since_gc.fetch_add(mapped_len, Ordering::Relaxed);
        Ok((ptr, mapped_len))
    }

    /// 释放由本 `AuxiliaryHeap` 分配的缓冲（小/中对象走 64 MiB 段头 O(1) 零对象级 HashMap 定位）。
    ///
    /// # Safety
    /// `ptr` 必须由本堆 `alloc`/`alloc_usable` 返回且尚未释放，释放后不再解引用。
    pub unsafe fn dealloc(&self, ptr: NonNull<u8>) {
        let addr = ptr.as_ptr() as usize;
        let owner_in_seg = self
            .pool
            .registry()
            .lookup_page_meta(addr)
            .map(|(_, _, meta)| meta.owner_kind());

        let mut inner = self.inner.lock();
        match owner_in_seg {
            Some(PageOwnerKind::AuxSegregated) => {
                let page_base = align_down(addr, DEFAULT_PAGE_BYTES);
                let mut empty_base: Option<(NonNull<u8>, usize)> = None;
                let mut reactivate: Option<(usize, usize)> = None;
                if let Some(page) = inner.segregated.get_mut(&page_base) {
                    let was_full = !page.has_free_slot();
                    if page.free_slot(addr) {
                        self.stats.sub_live(page.slot_size);
                        if page.used_slots == 0 {
                            empty_base = Some((page.base, page.class_idx));
                        } else if was_full {
                            reactivate = Some((page.class_idx, page_base));
                        }
                    }
                }
                if let Some((class_idx, base)) = reactivate {
                    inner.seg_active_by_class[class_idx].push(base);
                }
                if let Some((base, class_idx)) = empty_base {
                    inner.segregated.remove(&page_base);
                    inner.seg_active_by_class[class_idx].retain(|&b| b != page_base);
                    self.stats.sub_committed(DEFAULT_PAGE_BYTES);
                    unsafe { self.pool.retire_page_immediate(base) };
                }
            }
            Some(PageOwnerKind::AuxBitfit) => {
                let page_base = align_down(addr, DEFAULT_PAGE_BYTES);
                let start_g = (addr - page_base) / AUX_BITFIT_GRANULE;
                let mut empty_page: Option<(NonNull<u8>, usize)> = None;
                if let Some(page) = inner.bitfit.get_mut(&page_base) {
                    if let Some(count_g) = page.free_run_from(start_g) {
                        let bytes = count_g * AUX_BITFIT_GRANULE;
                        self.stats.sub_live(bytes);
                        if page.used_granules == 0 {
                            let decomm_subs = page.decommitted_subpages.count_ones() as usize;
                            if decomm_subs > 0 {
                                self.stats.sub_decommitted(decomm_subs * 4096);
                            }
                            empty_page = Some((page.base, decomm_subs));
                        } else {
                            // 子页级 `decommit`：若完整 4 KiB 子页全空，立即按 4 KiB 归还 OS。
                            let first_sub = (start_g * AUX_BITFIT_GRANULE) / 4096;
                            let last_sub = ((start_g + count_g) * AUX_BITFIT_GRANULE - 1) / 4096;
                            for sub in first_sub..=last_sub {
                                if page.alloc_bitmap[sub] == 0
                                    && (page.decommitted_subpages & (1u16 << sub)) == 0
                                {
                                    let sub_ptr = unsafe {
                                        NonNull::new_unchecked(page.base.as_ptr().add(sub * 4096))
                                    };
                                    if unsafe { self.pool.backend().decommit(sub_ptr, 4096) }
                                        .is_ok()
                                    {
                                        page.decommitted_subpages |= 1u16 << sub;
                                        self.stats.sub_committed(4096);
                                        self.stats.add_decommitted(4096);
                                        self.stats.record_scavenge(4096);
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((base, decomm_subs)) = empty_page {
                    inner.bitfit.remove(&page_base);
                    let remaining_committed = DEFAULT_PAGE_BYTES - decomm_subs * 4096;
                    if remaining_committed > 0 {
                        self.stats.sub_committed(remaining_committed);
                    }
                    if decomm_subs > 0 {
                        // 带子页空洞的页严禁进 `empty_committed` 热池，整页 decommit 归入冷槽。
                        unsafe { self.pool.retire_page_decommitted_now(base) };
                    } else {
                        unsafe { self.pool.retire_page_immediate(base) };
                    }
                }
            }
            _ => {
                // 不在 64 MiB 数据段内：大对象（> 16 KiB）或 GWP-ASan 采样槽。
                if let Some(large) = inner.large.remove(&addr) {
                    self.stats.sub_live(large.size);
                    self.stats.sub_committed(large.size);
                    self.stats.sub_reserved(large.resv.aligned_len);
                    self.stats.record_scavenge(large.size);
                    let _ = unsafe { self.pool.backend().release(large.resv) };
                } else if let Some(slot) = inner.gwp_live.remove(&addr) {
                    self.stats.sub_live(slot.size);
                    let _ = unsafe {
                        self.pool.backend().protect(
                            slot.payload_page,
                            slot.payload_bytes,
                            PageAccess::NoAccess,
                        )
                    };
                    inner.gwp_quarantine.push(slot);
                    if inner.gwp_quarantine.len() > 32 {
                        let evicted = inner.gwp_quarantine.remove(0);
                        self.stats.sub_committed(evicted.payload_bytes);
                        self.stats.sub_reserved(evicted.resv.aligned_len);
                        let _ = unsafe { self.pool.backend().release(evicted.resv) };
                    }
                } else {
                    debug_assert!(false, "AuxiliaryHeap::dealloc called on unknown pointer");
                }
            }
        }
    }

    fn alloc_gwp_guarded(&self, req_size: usize, eff_align: usize) -> io::Result<NonNull<u8>> {
        let backend = self.pool.backend();
        let os_page = backend.os_page_size().max(4096);
        let payload_bytes = align_up(req_size, os_page);
        let total = os_page + payload_bytes + os_page;
        let resv = backend.reserve_aligned(total, os_page, false)?;
        let payload_page =
            unsafe { NonNull::new_unchecked(resv.aligned_base.as_ptr().add(os_page)) };
        if let Err(err) =
            unsafe { backend.commit(payload_page, payload_bytes, PageAccess::ReadWrite) }
        {
            let _ = unsafe { backend.release(resv) };
            return Err(err);
        }
        let tail_end = (payload_page.as_ptr() as usize) + payload_bytes;
        let user_addr = (tail_end - req_size) & !(eff_align - 1);
        let user_ptr = NonNull::new(user_addr as *mut u8).expect("gwp user ptr non-null");

        let mut inner = self.inner.lock();
        inner.gwp_live.insert(
            user_addr,
            GuardedSampleSlot {
                resv,
                payload_page,
                payload_bytes,
                size: req_size,
            },
        );
        self.stats.add_reserved(resv.aligned_len);
        self.stats.add_committed(payload_bytes);
        self.stats.add_live(req_size);
        self.alloc_since_gc.fetch_add(req_size, Ordering::Relaxed);
        Ok(user_ptr)
    }
}

impl<B: VmBackend> Drop for AuxiliaryHeap<B> {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        for (_, page) in inner.segregated.drain() {
            unsafe { self.pool.retire_page_immediate(page.base) };
        }
        for (_, page) in inner.bitfit.drain() {
            if page.decommitted_subpages != 0 {
                unsafe { self.pool.retire_page_decommitted_now(page.base) };
            } else {
                unsafe { self.pool.retire_page_immediate(page.base) };
            }
        }
        for (_, large) in inner.large.drain() {
            let _ = unsafe { self.pool.backend().release(large.resv) };
        }
        for (_, slot) in inner.gwp_live.drain() {
            let _ = unsafe { self.pool.backend().release(slot.resv) };
        }
        for slot in inner.gwp_quarantine.drain(..) {
            let _ = unsafe { self.pool.backend().release(slot.resv) };
        }
    }
}

/// 面向 Rust 标准容器（`hashbrown::HashTable`、`hashbrown::HashMap`、
/// `allocator_api2::vec::Vec`、`allocator_api2::boxed::Box`）的零大小 `AuxiliaryHeap` 分配器适配器。
///
/// 尺寸严格为 0 字节，可直接替换默认 `Global` 而不改变宿主结构体布局与尺寸。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuxiliaryAllocator;

// SAFETY: `AuxiliaryAllocator` 为无状态 ZST，所有拷贝共享同一进程级 `AuxiliaryHeap::global()`；
// 返回的内存块严格满足 `layout.align()` 且有效长度 `>= layout.size()`，且在显式 `deallocate`
// 之前地址保持稳定（永不隐式移动或失效）。
unsafe impl allocator_api2::alloc::Allocator for AuxiliaryAllocator {
    #[inline]
    fn allocate(
        &self,
        layout: allocator_api2::alloc::Layout,
    ) -> Result<NonNull<[u8]>, allocator_api2::alloc::AllocError> {
        if layout.size() == 0 {
            let align = std::num::NonZeroUsize::new(layout.align())
                .expect("layout alignment must be non-zero");
            let dangling = NonNull::without_provenance(align);
            return Ok(NonNull::slice_from_raw_parts(dangling, 0));
        }
        let (ptr, usable) = AuxiliaryHeap::global()
            .alloc_usable(layout.size(), layout.align())
            .map_err(|_| allocator_api2::alloc::AllocError)?;
        Ok(NonNull::slice_from_raw_parts(ptr, usable))
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: allocator_api2::alloc::Layout) {
        if layout.size() == 0 {
            return;
        }
        // SAFETY: `ptr` 由本 `AuxiliaryAllocator::allocate` 在 `layout.size() > 0` 时返回且尚未释放。
        unsafe { AuxiliaryHeap::global().dealloc(ptr) };
    }
}
