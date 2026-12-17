//! 域 2：`AuxiliaryHeap`（面向 Lisp 变长 Payload 的三层分配器）。
//!
//! 借鉴 libpas 三层分工并直连 `DataPageSharingPool`：
//! - **小对象（`<= 2 KiB`）**：Segregated Size Class（等长槽位 + 页内占用位图，整页空即归还共享池）；
//! - **中对象（`2 KiB < size <= 16 KiB`）**：Bitfit（64B granule 位图，连续空区间跨越完整 4 KiB OS 页时
//!   支持子页级 `decommit`）；
//! - **大对象（`> 16 KiB`）**：独立 4 KiB 对齐 Large 分配，释放后直接归还 OS；
//! - **可选 `gwp-asan` 采样护栏**：每 `1/N` 次将分配放入前后夹 `NoAccess` 保护页的采样槽（右对齐抓写越界），
//!   释放后立刻置 `NoAccess` 抓 UAF；
//! - **精确原子字节记账**：`live_bytes` / `alloc_since_gc` 可直接驱动 Riptide `SpaceTimeScheduler`。

use std::collections::HashMap;
use std::io;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::os_vm::{OsVmBackend, PageAccess, VmBackend, VmReservation, align_up};
use crate::pool::DataPageSharingPool;
use crate::segment::{DEFAULT_PAGE_BYTES, PageOwnerKind};
use crate::telemetry::{AtomicDomainStats, DomainStats};

/// Segregated 小对象尺寸表（<= 2 KiB，约 12.5%~25% 步进，全为 16B 倍数）。
const SEGREGATED_CLASSES: &[usize] = &[
    16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024,
    1280, 1536, 1792, 2048,
];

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
    /// 每个 bit 表示对应槽位是否已分配。
    bitmap: [u64; 64], // 64 * 64 = 4096 槽位，覆盖最小 16B 类（64 KiB / 16 = 4096）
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
                    let ptr = unsafe { NonNull::new_unchecked(self.base.as_ptr().add(slot * self.slot_size)) };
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
        debug_assert_ne!(self.bitmap[w] & (1u64 << b), 0, "double free in SegregatedPage");
        self.bitmap[w] &= !(1u64 << b);
        self.used_slots -= 1;
        true
    }
}

struct BitfitAuxPage {
    base: NonNull<u8>,
    bitmap: [u64; AUX_BITFIT_WORDS],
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
            bitmap: [0; AUX_BITFIT_WORDS],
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
                if (self.bitmap[g >> 6] & (1u64 << (g & 63))) != 0 {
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

    fn mark_run(&mut self, start: usize, count: usize, alloc: bool) {
        for g in start..(start + count) {
            if alloc {
                self.bitmap[g >> 6] |= 1u64 << (g & 63);
            } else {
                self.bitmap[g >> 6] &= !(1u64 << (g & 63));
            }
        }
        if alloc {
            self.used_granules += count;
        } else {
            self.used_granules -= count;
        }
    }
}

struct GuardedSampleSlot {
    resv: VmReservation,
    payload_page: NonNull<u8>,
    payload_bytes: usize,
}

// SAFETY: 由 `AuxInner` 互斥锁保护。
unsafe impl Send for GuardedSampleSlot {}

struct LargeAuxAlloc {
    resv: VmReservation,
    size: usize,
}

// SAFETY: 由 `AuxInner` 互斥锁保护。
unsafe impl Send for LargeAuxAlloc {}

#[derive(Clone, Copy)]
enum AuxAllocMeta {
    Segregated { page_base: usize, slot_size: usize },
    Bitfit { page_base: usize, start_g: u16, count_g: u16 },
    Large { size: usize },
    GwpAsan { size: usize },
}

struct AuxInner {
    segregated: HashMap<usize, SegregatedPage>,
    bitfit: HashMap<usize, BitfitAuxPage>,
    large: HashMap<usize, LargeAuxAlloc>,
    gwp_live: HashMap<usize, GuardedSampleSlot>,
    /// 已释放但暂留 `NoAccess` 的采样槽（延迟释放以抓 UAF）。
    gwp_quarantine: Vec<GuardedSampleSlot>,
    /// 指针 → 分配元数据（供无 layout 释放与调试核对）。
    allocs: HashMap<usize, AuxAllocMeta>,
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

impl<B: VmBackend> AuxiliaryHeap<B> {
    pub fn new(pool: Arc<DataPageSharingPool<B>>, gwp_sample_rate: usize) -> Self {
        Self {
            pool,
            gwp_sample_rate,
            alloc_counter: AtomicU64::new(0),
            alloc_since_gc: AtomicUsize::new(0),
            stats: AtomicDomainStats::new(),
            inner: Mutex::new(AuxInner {
                segregated: HashMap::new(),
                bitfit: HashMap::new(),
                large: HashMap::new(),
                gwp_live: HashMap::new(),
                gwp_quarantine: Vec::new(),
                allocs: HashMap::new(),
            }),
        }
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

    /// 分配一段 `size` 字节、`align` 对齐的变长 Payload 缓冲。
    pub fn alloc(&self, size: usize, align: usize) -> io::Result<NonNull<u8>> {
        let req_size = size.max(1);
        let eff_align = align.max(1).next_power_of_two();
        let seq = self.alloc_counter.fetch_add(1, Ordering::Relaxed) + 1;

        // 1. 若开启 `gwp-asan` 采样且命中周期，则分配带前后 `NoAccess` Guard Page 的右对齐采样槽。
        if self.gwp_sample_rate > 0
            && (seq as usize) % self.gwp_sample_rate == 0
            && req_size <= DEFAULT_PAGE_BYTES
        {
            if let Ok(ptr) = self.alloc_gwp_guarded(req_size, eff_align) {
                return Ok(ptr);
            }
        }

        let mut inner = self.inner.lock();

        // 2. 小对象（<= 2 KiB）：Segregated Size Class。
        if req_size <= 2048 && eff_align <= 2048 {
            if let Some(class_idx) = SEGREGATED_CLASSES
                .iter()
                .position(|&s| s >= req_size && s % eff_align == 0)
            {
                let slot_size = SEGREGATED_CLASSES[class_idx];
                for page in inner.segregated.values_mut() {
                    if page.class_idx == class_idx {
                        if let Some(ptr) = page.alloc_slot() {
                            let page_base = page.base.as_ptr() as usize;
                            inner.allocs.insert(
                                ptr.as_ptr() as usize,
                                AuxAllocMeta::Segregated {
                                    page_base,
                                    slot_size,
                                },
                            );
                            self.stats.add_live(slot_size);
                            self.alloc_since_gc.fetch_add(slot_size, Ordering::Relaxed);
                            return Ok(ptr);
                        }
                    }
                }
                let page_ptr = self
                    .pool
                    .alloc_page(PageOwnerKind::AuxSegregated, class_idx as u32, false)?;
                let page_base = page_ptr.as_ptr() as usize;
                let mut page = SegregatedPage::new(page_ptr, class_idx);
                let ptr = page.alloc_slot().expect("fresh segregated page has slot");
                inner.segregated.insert(page_base, page);
                inner.allocs.insert(
                    ptr.as_ptr() as usize,
                    AuxAllocMeta::Segregated {
                        page_base,
                        slot_size,
                    },
                );
                self.stats.add_committed(DEFAULT_PAGE_BYTES);
                self.stats.add_live(slot_size);
                self.alloc_since_gc.fetch_add(slot_size, Ordering::Relaxed);
                return Ok(ptr);
            }
        }

        // 3. 中对象（<= 16 KiB）：Bitfit（支持 4 KiB 子页 decommit 与按需重新 commit）。
        if req_size <= AUX_BITFIT_MAX_BYTES && eff_align <= AUX_BITFIT_MAX_BYTES {
            let need_g = align_up(req_size, AUX_BITFIT_GRANULE) / AUX_BITFIT_GRANULE;
            let align_g = (eff_align / AUX_BITFIT_GRANULE).max(1);
            let backend = self.pool.backend();

            for (&page_base, page) in inner.bitfit.iter_mut() {
                if let Some(start_g) = page.find_run(need_g, align_g) {
                    // 确保命中的 4 KiB 子页均已重新 commit。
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
                    page.mark_run(start_g, need_g, true);
                    let ptr = unsafe {
                        NonNull::new_unchecked(page.base.as_ptr().add(start_g * AUX_BITFIT_GRANULE))
                    };
                    let bytes = need_g * AUX_BITFIT_GRANULE;
                    inner.allocs.insert(
                        ptr.as_ptr() as usize,
                        AuxAllocMeta::Bitfit {
                            page_base,
                            start_g: start_g as u16,
                            count_g: need_g as u16,
                        },
                    );
                    self.stats.add_live(bytes);
                    self.alloc_since_gc.fetch_add(bytes, Ordering::Relaxed);
                    return Ok(ptr);
                }
            }

            let page_ptr = self
                .pool
                .alloc_page(PageOwnerKind::AuxBitfit, 0, false)?;
            let page_base = page_ptr.as_ptr() as usize;
            let mut page = BitfitAuxPage::new(page_ptr);
            page.mark_run(0, need_g, true);
            let bytes = need_g * AUX_BITFIT_GRANULE;
            inner.bitfit.insert(page_base, page);
            inner.allocs.insert(
                page_base,
                AuxAllocMeta::Bitfit {
                    page_base,
                    start_g: 0,
                    count_g: need_g as u16,
                },
            );
            self.stats.add_committed(DEFAULT_PAGE_BYTES);
            self.stats.add_live(bytes);
            self.alloc_since_gc.fetch_add(bytes, Ordering::Relaxed);
            return Ok(page_ptr);
        }

        // 4. 大对象（> 16 KiB）：直接从后端按 4 KiB 保留并提交。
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
        inner
            .allocs
            .insert(addr, AuxAllocMeta::Large { size: mapped_len });
        self.stats.add_reserved(resv.aligned_len);
        self.stats.add_committed(mapped_len);
        self.stats.add_live(mapped_len);
        self.alloc_since_gc.fetch_add(mapped_len, Ordering::Relaxed);
        Ok(ptr)
    }

    /// 释放由本 `AuxiliaryHeap` 分配的缓冲。
    ///
    /// # Safety
    /// `ptr` 必须由本堆 `alloc` 返回且尚未释放，释放后不再解引用。
    pub unsafe fn dealloc(&self, ptr: NonNull<u8>) {
        let addr = ptr.as_ptr() as usize;
        let mut inner = self.inner.lock();
        let Some(meta) = inner.allocs.remove(&addr) else {
            debug_assert!(false, "AuxiliaryHeap::dealloc called on unknown pointer");
            return;
        };

        match meta {
            AuxAllocMeta::Segregated {
                page_base,
                slot_size,
            } => {
                self.stats.sub_live(slot_size);
                let empty = if let Some(page) = inner.segregated.get_mut(&page_base) {
                    page.free_slot(addr);
                    page.used_slots == 0
                } else {
                    false
                };
                if empty {
                    if let Some(page) = inner.segregated.remove(&page_base) {
                        self.stats.sub_committed(DEFAULT_PAGE_BYTES);
                        unsafe { self.pool.retire_page_immediate(page.base) };
                    }
                }
            }
            AuxAllocMeta::Bitfit {
                page_base,
                start_g,
                count_g,
            } => {
                let bytes = (count_g as usize) * AUX_BITFIT_GRANULE;
                self.stats.sub_live(bytes);
                let mut empty_page: Option<NonNull<u8>> = None;
                if let Some(page) = inner.bitfit.get_mut(&page_base) {
                    page.mark_run(start_g as usize, count_g as usize, false);
                    if page.used_granules == 0 {
                        // 先把此前子页 decommit 过的统计补齐，再整页归还共享池。
                        let decomm_subs = page.decommitted_subpages.count_ones() as usize;
                        if decomm_subs > 0 {
                            self.stats.sub_decommitted(decomm_subs * 4096);
                        }
                        empty_page = Some(page.base);
                    } else {
                        // 子页级 `decommit`：如果某完整 4 KiB 子页（64 个 granule = 1 个 u64 word）
                        // 全为空且未 decommit，直接按 4 KiB 归还 OS。
                        let first_sub = ((start_g as usize) * AUX_BITFIT_GRANULE) / 4096;
                        let last_sub = (((start_g + count_g) as usize) * AUX_BITFIT_GRANULE - 1) / 4096;
                        for sub in first_sub..=last_sub {
                            if page.bitmap[sub] == 0
                                && (page.decommitted_subpages & (1u16 << sub)) == 0
                            {
                                let sub_ptr = unsafe {
                                    NonNull::new_unchecked(page.base.as_ptr().add(sub * 4096))
                                };
                                if unsafe { self.pool.backend().decommit(sub_ptr, 4096) }.is_ok() {
                                    page.decommitted_subpages |= 1u16 << sub;
                                    self.stats.sub_committed(4096);
                                    self.stats.add_decommitted(4096);
                                    self.stats.record_scavenge(4096);
                                }
                            }
                        }
                    }
                }
                if let Some(base) = empty_page {
                    inner.bitfit.remove(&page_base);
                    self.stats.sub_committed(DEFAULT_PAGE_BYTES);
                    unsafe { self.pool.retire_page_immediate(base) };
                }
            }
            AuxAllocMeta::Large { size } => {
                self.stats.sub_live(size);
                if let Some(large) = inner.large.remove(&addr) {
                    self.stats.sub_committed(large.size);
                    self.stats.sub_reserved(large.resv.aligned_len);
                    self.stats.record_scavenge(large.size);
                    let _ = unsafe { self.pool.backend().release(large.resv) };
                }
            }
            AuxAllocMeta::GwpAsan { size } => {
                self.stats.sub_live(size);
                if let Some(slot) = inner.gwp_live.remove(&addr) {
                    // 释放后立刻置 `NoAccess` 抓 UAF，并保留最多 32 个隔离槽。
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
                }
            }
        }
    }

    fn alloc_gwp_guarded(&self, req_size: usize, eff_align: usize) -> io::Result<NonNull<u8>> {
        let backend = self.pool.backend();
        let os_page = backend.os_page_size().max(4096);
        let payload_bytes = align_up(req_size, os_page);
        // 布局：[左 Guard Page (NoAccess)] [Payload Pages (RW)] [右 Guard Page (NoAccess)]
        let total = os_page + payload_bytes + os_page;
        let resv = backend.reserve_aligned(total, os_page, false)?;
        let payload_page = unsafe { NonNull::new_unchecked(resv.aligned_base.as_ptr().add(os_page)) };
        if let Err(err) = unsafe { backend.commit(payload_page, payload_bytes, PageAccess::ReadWrite) }
        {
            let _ = unsafe { backend.release(resv) };
            return Err(err);
        }
        // 右对齐紧贴右侧 Guard Page，任何 +1 字节写越界立刻触发硬件段错误。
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
            },
        );
        inner
            .allocs
            .insert(user_addr, AuxAllocMeta::GwpAsan { size: req_size });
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
            unsafe { self.pool.retire_page_immediate(page.base) };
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
