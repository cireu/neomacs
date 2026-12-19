//! 域 2：`AuxiliaryHeap`（面向 Lisp 变长 Payload 的三层分配器）。
//!
//! 借鉴 libpas 三层分工并与域 1 物理共用 `DataPageSharingPool`：
//! - **小对象（`<= 2 KiB`）**：Segregated Size Class（等长槽位 + 页内占用位图，按大小类分桶管理，
//!   释放时通过 64 MiB 对齐段头 `PageOwnerKind::AuxSegregated` O(1) 定位页，**零 per-object HashMap**）；
//! - **中对象（`2 KiB < size <= 16 KiB`）**：Bitfit（64B granule 双位图：`alloc_bitmap` + `end_bitmap`，
//!   释放时通过 `SegmentHeader` + `end_bitmap` O(1) 还原长度、零 per-object HashMap；
//!   参考 libpas 与 mimalloc 策略，不在 `dealloc` 热路径逐 4 KiB 同步 `decommit`，整页变空后归还共享热池由 Scavenger 延迟批量合并回收）；
//! - **大对象（`> 16 KiB`）**：独立 4 KiB 对齐 Large 分配；对 `<= 256 KiB` 中大对象提供有界延迟热复用缓存（避免高频 `VirtualAlloc`/`VirtualFree` 软页错误风暴），超大或过期块在互斥锁外归还 OS；
//! - **可选 `gwp-asan` 采样护栏**：每 `1/N` 次将分配放入前后夹 `NoAccess` 保护页的采样槽（右对齐抓写越界），
//!   释放后立刻置 `NoAccess` 抓 UAF；
//! - **精确原子字节记账**：`live_bytes()` / `pressure_stats()` 可直接驱动 Riptide `SpaceTimeScheduler`。

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::debug::VallocDebugConfig;
use crate::gc_heap::GcBlockHeap;
use crate::os_vm::{OsVmBackend, PageAccess, VmBackend, VmReservation, align_down, align_up};
use crate::pool::{DataPageSharingPool, PoolConfig};
use crate::segment::{DEFAULT_PAGE_BYTES, PageOwnerKind, SegmentRegistry};
use crate::telemetry::{AtomicDomainStats, DomainStats};

/// 专用于页基址 / 指针 `usize` 键的零开销单乘法哈希（消除热路径 SipHash 损耗）。
#[derive(Default)]
struct FastUsizeHasher(u64);

impl Hasher for FastUsizeHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h ^ (b as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        self.0 = h;
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        // 右移 12 位打散 4 KiB / 64 KiB 页对齐低位，再乘黄金分割常数。
        let mixed = (i as u64).wrapping_shr(12) ^ (i as u64);
        self.0 = mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type FastUsizeMap<V> = HashMap<usize, V, BuildHasherDefault<FastUsizeHasher>>;

/// Segregated 小对象尺寸表（<= 2 KiB，约 12.5%~25% 步进，全为 16B 倍数）。
const SEGREGATED_CLASSES: &[usize] = &[
    16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024,
    1280, 1536, 1792, 2048,
];
const NUM_SEGREGATED_CLASSES: usize = SEGREGATED_CLASSES.len();

/// 编译期预计算 `ceil(req_size / 16) -> class_idx`（`eff_align <= 16` 时 O(1) 查表零循环零除法）。
const SEG_CLASS_LUT: [u8; 129] = {
    let mut lut = [0u8; 129];
    let mut i = 1usize;
    while i <= 128 {
        let bytes = i * 16;
        let mut c = 0usize;
        while c < SEGREGATED_CLASSES.len() && SEGREGATED_CLASSES[c] < bytes {
            c += 1;
        }
        lut[i] = c as u8;
        i += 1;
    }
    lut
};

#[inline(always)]
fn lookup_segregated_class(req_size: usize, eff_align: usize) -> Option<usize> {
    if req_size > 2048 || eff_align > 2048 {
        return None;
    }
    if eff_align <= 16 {
        let idx = (req_size + 15) >> 4;
        return Some(SEG_CLASS_LUT[idx] as usize);
    }
    SEGREGATED_CLASSES
        .iter()
        .position(|&s| s >= req_size && (s & (eff_align - 1)) == 0)
}

/// Bitfit 中对象上限：16 KiB。
pub const AUX_BITFIT_MAX_BYTES: usize = 16 * 1024;
/// Bitfit 最小常规对象颗粒数（`> 2048 B` => 至少 `ceil(2049/64) = 33` 颗粒）。
const AUX_BITFIT_MIN_ACTIVE_FREE_GRANULES: usize = 33;
/// Bitfit granule 大小：64 字节（每 64 KiB 页 1024 个 granule = 16 个 u64）。
const AUX_BITFIT_GRANULE: usize = 64;
const AUX_BITFIT_GRANULES_PER_PAGE: usize = DEFAULT_PAGE_BYTES / AUX_BITFIT_GRANULE; // 1024
const AUX_BITFIT_WORDS: usize = AUX_BITFIT_GRANULES_PER_PAGE / 64; // 16

/// 中大对象（`16 KiB < size <= 256 KiB`）延迟热复用缓存上限与回收延迟。
///
/// 对标 mimalloc purge delay 与 libpas scavenger：避免高频分配/释放 20~256 KiB 字符串/缓冲时
/// 反复陷入 `VirtualAlloc(MEM_COMMIT)` + `VirtualFree(MEM_RELEASE)` 引发软页错误风暴。
pub const AUX_LARGE_CACHE_MAX_OBJECT_BYTES: usize = 256 * 1024;
pub const AUX_LARGE_CACHE_MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;
pub const AUX_LARGE_CACHE_DELAY: Duration = Duration::from_millis(1000);

static GLOBAL_AUX_HEAP: OnceLock<AuxiliaryHeap<OsVmBackend>> = OnceLock::new();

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
    /// 二级摘要位图：第 `w` 位为 1 表示 `bitmap[w]` 尚有空槽（64 位覆盖全部 64 个字）。
    non_full_words: u64,
    /// 每个 bit 表示对应槽位是否已分配（64 * 64 = 4096 槽位，覆盖最小 16B 类）。
    bitmap: [u64; 64],
}

// SAFETY: 由 `AuxInner` 互斥锁保护。
unsafe impl Send for SegregatedPage {}

impl SegregatedPage {
    fn new(base: NonNull<u8>, class_idx: usize) -> Self {
        let slot_size = SEGREGATED_CLASSES[class_idx];
        let slot_count = DEFAULT_PAGE_BYTES / slot_size;
        let words = slot_count.div_ceil(64);
        let non_full_words = if words >= 64 {
            u64::MAX
        } else {
            (1u64 << words) - 1
        };
        Self {
            base,
            class_idx,
            slot_size,
            slot_count,
            used_slots: 0,
            non_full_words,
            bitmap: [0; 64],
        }
    }

    #[inline(always)]
    fn valid_word_mask(&self, w: usize) -> u64 {
        let rem = self.slot_count.saturating_sub(w * 64);
        if rem >= 64 {
            u64::MAX
        } else if rem == 0 {
            0
        } else {
            (1u64 << rem) - 1
        }
    }

    #[inline]
    fn has_free_slot(&self) -> bool {
        self.non_full_words != 0
    }

    #[inline]
    fn alloc_slot(&mut self) -> Option<NonNull<u8>> {
        if self.non_full_words == 0 {
            return None;
        }
        let w = self.non_full_words.trailing_zeros() as usize;
        let valid = self.valid_word_mask(w);
        let free = (!self.bitmap[w]) & valid;
        debug_assert_ne!(free, 0);
        let bit = free.trailing_zeros() as usize;
        let slot = w * 64 + bit;
        self.bitmap[w] |= 1u64 << bit;
        if (self.bitmap[w] & valid) == valid {
            self.non_full_words &= !(1u64 << w);
        }
        self.used_slots += 1;
        let ptr = unsafe { NonNull::new_unchecked(self.base.as_ptr().add(slot * self.slot_size)) };
        Some(ptr)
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
        self.non_full_words |= 1u64 << w;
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
    /// 严格下界提示：`[0, first_free_hint)` 保证全部已分配，使顺序分配 O(1) 命中。
    first_free_hint: usize,
    /// 是否当前挂在 `AuxInner::bitfit_active` 非满页列表中。
    in_active: bool,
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
            first_free_hint: 0,
            in_active: false,
        }
    }

    #[inline]
    fn free_granules(&self) -> usize {
        AUX_BITFIT_GRANULES_PER_PAGE - self.used_granules
    }

    fn find_run(&self, need: usize, align_g: usize) -> Option<usize> {
        if need == 0 || need > self.free_granules() {
            return None;
        }
        let step = align_g.max(1);
        let mut start = self.first_free_hint.div_ceil(step) * step;
        while start + need <= AUX_BITFIT_GRANULES_PER_PAGE {
            let w = start >> 6;
            if self.alloc_bitmap[w] == u64::MAX {
                start = ((w + 1) * 64).div_ceil(step) * step;
                continue;
            }
            let bit = start & 63;
            let shifted = self.alloc_bitmap[w] >> bit;
            if (shifted & 1) != 0 {
                let ones = shifted.trailing_ones() as usize;
                start = (start + ones).div_ceil(step) * step;
                continue;
            }
            let mut ok = true;
            let mut fail = start;
            for g in (start + 1)..(start + need) {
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
        if start == self.first_free_hint {
            self.first_free_hint = start + count;
        }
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
        if start < self.first_free_hint {
            self.first_free_hint = start;
        }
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

struct CachedLargeAlloc {
    resv: VmReservation,
    size: usize,
    freed_at: Instant,
}

// SAFETY: 由 `AuxInner` 互斥锁保护。
unsafe impl Send for CachedLargeAlloc {}

struct AuxInner {
    /// 每个 Segregated 大小类的活跃非满页列表（页基址），实现 O(1) 热路径查找。
    seg_active_by_class: [Vec<usize>; NUM_SEGREGATED_CLASSES],
    /// 页基址 -> SegregatedPage（页级映射而非对象级映射：每 64 KiB 仅 1 项）。
    segregated: FastUsizeMap<SegregatedPage>,
    /// 仍有足够空余颗粒的活跃 Bitfit 页列表（尾部优先命中，避免扫描已满页导致 O(N^2)）。
    bitfit_active: Vec<usize>,
    /// 页基址 -> BitfitAuxPage。
    bitfit: FastUsizeMap<BitfitAuxPage>,
    /// 大对象（> 16 KiB）独立映射表。
    large: FastUsizeMap<LargeAuxAlloc>,
    /// 中大对象（16 KiB < size <= 256 KiB）延迟热复用缓存（FIFO/就近命中，超时或超限后锁外释放）。
    large_cache: Vec<CachedLargeAlloc>,
    large_cache_bytes: usize,
    /// GWP-ASan 采样槽表。
    gwp_live: FastUsizeMap<GuardedSampleSlot>,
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
        GLOBAL_AUX_HEAP.get_or_init(|| {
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

    /// 若全局 `AuxiliaryHeap` 已经初始化则返回引用，避免 Scavenger 在纯 GC 场景中被动初始化域 2。
    #[inline]
    pub fn try_global() -> Option<&'static Self> {
        GLOBAL_AUX_HEAP.get()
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
                segregated: FastUsizeMap::default(),
                bitfit_active: Vec::new(),
                bitfit: FastUsizeMap::default(),
                large: FastUsizeMap::default(),
                large_cache: Vec::new(),
                large_cache_bytes: 0,
                gwp_live: FastUsizeMap::default(),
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

    /// 返回当前滞留在中大对象延迟复用缓存中的已提交字节数。
    pub fn large_cache_bytes(&self) -> usize {
        self.inner.lock().large_cache_bytes
    }

    /// 协作式清理中大对象延迟缓存（归还超时或全部缓存的独立 VM 映射给 OS，在互斥锁外执行 syscall）。
    pub fn scavenge_large_cache(&self, force: bool) -> (usize, usize) {
        self.scavenge_large_cache_at(Instant::now(), force)
    }

    /// 在指定时间点 `now` 清理中大对象延迟缓存，返回 `(释放块数, 归还字节数)`。
    pub fn scavenge_large_cache_at(&self, now: Instant, force: bool) -> (usize, usize) {
        let to_release = {
            let mut inner = self.inner.lock();
            self.drain_expired_large_cache_locked(&mut inner, now, force)
        };
        let count = to_release.len();
        let mut bytes = 0usize;
        let backend = self.pool.backend();
        for item in to_release {
            bytes += item.size;
            let _ = unsafe { backend.release(item.resv) };
        }
        (count, bytes)
    }

    fn drain_expired_large_cache_locked(
        &self,
        inner: &mut AuxInner,
        now: Instant,
        force: bool,
    ) -> Vec<CachedLargeAlloc> {
        let mut evicted = Vec::new();
        let mut idx = 0usize;
        while idx < inner.large_cache.len() {
            let expired = force
                || now.saturating_duration_since(inner.large_cache[idx].freed_at)
                    >= AUX_LARGE_CACHE_DELAY;
            if expired {
                let item = inner.large_cache.remove(idx);
                inner.large_cache_bytes = inner.large_cache_bytes.saturating_sub(item.size);
                self.stats.sub_committed(item.size);
                self.stats.sub_reserved(item.resv.aligned_len);
                self.stats.record_scavenge(item.size);
                evicted.push(item);
            } else {
                idx += 1;
            }
        }
        evicted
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

        // 2. 小对象（<= 2 KiB）：Segregated Size Class（O(1) 查表 + 二级位图 O(1) 命中非满页）。
        if let Some(class_idx) = lookup_segregated_class(req_size, eff_align) {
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

                drop(inner);
                let page_ptr = self
                    .pool
                    .alloc_page(PageOwnerKind::AuxSegregated, class_idx as u32, false)?;
                let page_base = page_ptr.as_ptr() as usize;
                let mut page = SegregatedPage::new(page_ptr, class_idx);
                let ptr = page.alloc_slot().expect("fresh segregated page has slot");
                let still_has_free = page.has_free_slot();
                let mut inner = self.inner.lock();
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

        // 3. 中对象（<= 16 KiB）：Bitfit（活跃页尾部优先 O(1) 命中 + `first_free_hint`；双位图 O(1) 释放）。
        if req_size <= AUX_BITFIT_MAX_BYTES && eff_align <= AUX_BITFIT_MAX_BYTES {
            let need_g = align_up(req_size, AUX_BITFIT_GRANULE) / AUX_BITFIT_GRANULE;
            let align_g = (eff_align / AUX_BITFIT_GRANULE).max(1);

            let mut idx = inner.bitfit_active.len();
            while idx > 0 {
                idx -= 1;
                let page_base = inner.bitfit_active[idx];
                let hit = inner.bitfit.get_mut(&page_base).and_then(|page| {
                    let start_g = page.find_run(need_g, align_g)?;
                    page.mark_alloc(start_g, need_g);
                    let ptr = unsafe {
                        NonNull::new_unchecked(
                            page.base.as_ptr().add(start_g * AUX_BITFIT_GRANULE),
                        )
                    };
                    let still_active =
                        page.free_granules() >= AUX_BITFIT_MIN_ACTIVE_FREE_GRANULES;
                    if !still_active {
                        page.in_active = false;
                    }
                    Some((ptr, still_active))
                });
                if let Some((ptr, still_active)) = hit {
                    if !still_active {
                        inner.bitfit_active.swap_remove(idx);
                    }
                    let bytes = need_g * AUX_BITFIT_GRANULE;
                    self.stats.add_live(bytes);
                    self.alloc_since_gc.fetch_add(bytes, Ordering::Relaxed);
                    return Ok((ptr, bytes));
                }
            }

            if need_g < AUX_BITFIT_MIN_ACTIVE_FREE_GRANULES {
                for page in inner.bitfit.values_mut() {
                    if let Some(start_g) = page.find_run(need_g, align_g) {
                        page.mark_alloc(start_g, need_g);
                        let ptr = unsafe {
                            NonNull::new_unchecked(
                                page.base.as_ptr().add(start_g * AUX_BITFIT_GRANULE),
                            )
                        };
                        let bytes = need_g * AUX_BITFIT_GRANULE;
                        self.stats.add_live(bytes);
                        self.alloc_since_gc.fetch_add(bytes, Ordering::Relaxed);
                        return Ok((ptr, bytes));
                    }
                }
            }

            drop(inner);
            let page_ptr = self.pool.alloc_page(PageOwnerKind::AuxBitfit, 0, false)?;
            let page_base = page_ptr.as_ptr() as usize;
            let mut page = BitfitAuxPage::new(page_ptr);
            page.mark_alloc(0, need_g);
            let push_active = page.free_granules() >= AUX_BITFIT_MIN_ACTIVE_FREE_GRANULES;
            page.in_active = push_active;
            let bytes = need_g * AUX_BITFIT_GRANULE;
            let mut inner = self.inner.lock();
            inner.bitfit.insert(page_base, page);
            if push_active {
                inner.bitfit_active.push(page_base);
            }
            self.stats.add_committed(DEFAULT_PAGE_BYTES);
            self.stats.add_live(bytes);
            self.alloc_since_gc.fetch_add(bytes, Ordering::Relaxed);
            return Ok((page_ptr, bytes));
        }

        // 4. 大对象（> 16 KiB）：先尝试命中中大对象延迟复用缓存（零 syscall），未命中则在锁外向 OS 申请。
        let mapped_len = align_up(req_size, os_page);
        let eff_large_align = eff_align.max(os_page);
        let max_reuse_len = mapped_len.saturating_mul(2);
        let mut best_idx: Option<usize> = None;
        let mut best_size = usize::MAX;
        for (idx, cached) in inner.large_cache.iter().enumerate() {
            let base_addr = cached.resv.aligned_base.as_ptr() as usize;
            if cached.size >= mapped_len
                && cached.size <= max_reuse_len
                && base_addr % eff_large_align == 0
                && cached.size <= best_size
            {
                best_size = cached.size;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            let cached = inner.large_cache.remove(idx);
            inner.large_cache_bytes = inner.large_cache_bytes.saturating_sub(cached.size);
            let ptr = cached.resv.aligned_base;
            let addr = ptr.as_ptr() as usize;
            let usable = cached.size;
            inner.large.insert(
                addr,
                LargeAuxAlloc {
                    resv: cached.resv,
                    size: usable,
                },
            );
            self.stats.add_live(usable);
            self.stats.record_pool_reuse();
            self.alloc_since_gc.fetch_add(usable, Ordering::Relaxed);
            return Ok((ptr, usable));
        }

        // 慢路径未命中缓存：顺带摘除已超时的缓存条目，解锁后在锁外完成释放与新映射。
        let expired = if inner.large_cache.is_empty() {
            Vec::new()
        } else {
            self.drain_expired_large_cache_locked(&mut inner, Instant::now(), false)
        };
        drop(inner);

        let backend = self.pool.backend();
        for item in expired {
            let _ = unsafe { backend.release(item.resv) };
        }

        let resv = backend.reserve_aligned(mapped_len, eff_large_align, false)?;
        if let Err(err) = unsafe { backend.commit(resv.aligned_base, mapped_len, PageAccess::ReadWrite) }
        {
            let _ = unsafe { backend.release(resv) };
            return Err(err);
        }
        let ptr = resv.aligned_base;
        let addr = ptr.as_ptr() as usize;
        let aligned_len = resv.aligned_len;
        let mut inner = self.inner.lock();
        inner.large.insert(
            addr,
            LargeAuxAlloc {
                resv,
                size: mapped_len,
            },
        );
        self.stats.add_reserved(aligned_len);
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

        let mut retire_page: Option<NonNull<u8>> = None;
        let mut release_resvs: Vec<VmReservation> = Vec::new();
        let mut gwp_protect: Option<(NonNull<u8>, usize)> = None;

        {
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
                        retire_page = Some(base);
                    }
                }
                Some(PageOwnerKind::AuxBitfit) => {
                    let page_base = align_down(addr, DEFAULT_PAGE_BYTES);
                    let start_g = (addr - page_base) / AUX_BITFIT_GRANULE;
                    let mut empty_page: Option<(NonNull<u8>, bool)> = None;
                    let mut reactivate = false;
                    if let Some(page) = inner.bitfit.get_mut(&page_base) {
                        if let Some(count_g) = page.free_run_from(start_g) {
                            let bytes = count_g * AUX_BITFIT_GRANULE;
                            self.stats.sub_live(bytes);
                            if page.used_granules == 0 {
                                empty_page = Some((page.base, page.in_active));
                            } else if !page.in_active
                                && page.free_granules() >= AUX_BITFIT_MIN_ACTIVE_FREE_GRANULES
                            {
                                page.in_active = true;
                                reactivate = true;
                            }
                        }
                    }
                    if reactivate {
                        inner.bitfit_active.push(page_base);
                    }
                    if let Some((base, was_active)) = empty_page {
                        inner.bitfit.remove(&page_base);
                        if was_active {
                            if let Some(pos) =
                                inner.bitfit_active.iter().position(|&b| b == page_base)
                            {
                                inner.bitfit_active.swap_remove(pos);
                            }
                        }
                        self.stats.sub_committed(DEFAULT_PAGE_BYTES);
                        retire_page = Some(base);
                    }
                }
                _ => {
                    // 不在 64 MiB 数据段内：大对象（> 16 KiB）或 GWP-ASan 采样槽。
                    if let Some(large) = inner.large.remove(&addr) {
                        self.stats.sub_live(large.size);
                        if large.size <= AUX_LARGE_CACHE_MAX_OBJECT_BYTES
                            && !self.pool.config().quarantine_no_access
                        {
                            let now = Instant::now();
                            // 先清理已过期的老条目，避免高周转但未超总容量时长期滞留提交量。
                            for item in self.drain_expired_large_cache_locked(&mut inner, now, false)
                            {
                                release_resvs.push(item.resv);
                            }
                            inner.large_cache_bytes += large.size;
                            inner.large_cache.push(CachedLargeAlloc {
                                resv: large.resv,
                                size: large.size,
                                freed_at: now,
                            });
                            while inner.large_cache_bytes > AUX_LARGE_CACHE_MAX_TOTAL_BYTES {
                                let evicted = inner.large_cache.remove(0);
                                inner.large_cache_bytes =
                                    inner.large_cache_bytes.saturating_sub(evicted.size);
                                self.stats.sub_committed(evicted.size);
                                self.stats.sub_reserved(evicted.resv.aligned_len);
                                self.stats.record_scavenge(evicted.size);
                                release_resvs.push(evicted.resv);
                            }
                        } else {
                            self.stats.sub_committed(large.size);
                            self.stats.sub_reserved(large.resv.aligned_len);
                            self.stats.record_scavenge(large.size);
                            release_resvs.push(large.resv);
                        }
                    } else if let Some(slot) = inner.gwp_live.remove(&addr) {
                        self.stats.sub_live(slot.size);
                        gwp_protect = Some((slot.payload_page, slot.payload_bytes));
                        inner.gwp_quarantine.push(slot);
                        if inner.gwp_quarantine.len() > 32 {
                            let evicted = inner.gwp_quarantine.remove(0);
                            self.stats.sub_committed(evicted.payload_bytes);
                            self.stats.sub_reserved(evicted.resv.aligned_len);
                            release_resvs.push(evicted.resv);
                        }
                    } else {
                        debug_assert!(false, "AuxiliaryHeap::dealloc called on unknown pointer");
                    }
                }
            }
        }

        // 所有 OS VM 系统调用及共享池归还均在释放 `AuxInner` 锁后执行，消除锁嵌套与持锁 syscall。
        if let Some(base) = retire_page {
            unsafe { self.pool.retire_page_immediate(base) };
        }
        if let Some((payload_page, payload_bytes)) = gwp_protect {
            let _ = unsafe {
                self.pool
                    .backend()
                    .protect(payload_page, payload_bytes, PageAccess::NoAccess)
            };
        }
        if !release_resvs.is_empty() {
            let backend = self.pool.backend();
            for resv in release_resvs {
                let _ = unsafe { backend.release(resv) };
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
            unsafe { self.pool.retire_page_immediate(page.base) };
        }
        for (_, large) in inner.large.drain() {
            let _ = unsafe { self.pool.backend().release(large.resv) };
        }
        for cached in inner.large_cache.drain(..) {
            let _ = unsafe { self.pool.backend().release(cached.resv) };
        }
        inner.large_cache_bytes = 0;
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
        let (ptr, _usable) = AuxiliaryHeap::global()
            .alloc_usable(layout.size(), layout.align())
            .map_err(|_| allocator_api2::alloc::AllocError)?;
        // 严禁把大于 `layout.size()` 的 `usable`（例如 `large_cache` 最高 2x 复用块）
        // 暴露给 `allocator_api2::alloc::Allocator` 消费者：
        // `hashbrown::raw::RawTableInner::new_uninitialized` 会依据返回切片长度自动放大
        // `new_table.bucket_mask`，而 `RawTable::clone` 随后按 `new_table.bucket_mask + 17`
        // 拷贝 `old_table.ctrl`，必然导致跨页越界读崩溃或静默破坏哈希桶映射。
        Ok(NonNull::slice_from_raw_parts(ptr, layout.size()))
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

#[cfg(test)]
mod tests {
    use super::*;
    use allocator_api2::alloc::{Allocator, Layout};

    /// 回归测试：大对象 `large_cache` 命中高达 2x 的复用块时，
    /// `AuxiliaryAllocator::allocate` 返回切片长度必须严格等于 `layout.size()`，
    /// 避免 `hashbrown::RawTableInner::new_uninitialized` 据此擅自翻倍 `bucket_mask`
    /// 进而引发 `RawTable::clone()` 跨页越界读（0xC0000005）或静默破坏哈希表。
    #[test]
    fn aux_allocator_returns_exact_layout_size_on_large_cache_2x_reuse() {
        let alloc = AuxiliaryAllocator;
        // 先申请并释放 0x2a000（42 页）进入 `large_cache`（<= 256 KiB）
        let big_layout = Layout::from_size_align(0x2a000, 16).unwrap();
        let big_slice = alloc.allocate(big_layout).expect("allocate big block");
        assert_eq!(big_slice.len(), big_layout.size());
        unsafe { alloc.deallocate(big_slice.cast::<u8>(), big_layout) };

        // 再申请 2048 桶 * 40B + 2048 + 16 = 0x14810（对齐后 0x15000，恰好 <= 0x2a000 <= 2 * 0x15000）
        let small_layout = Layout::from_size_align(0x14810, 16).unwrap();
        let small_slice = alloc.allocate(small_layout).expect("allocate 2048-bucket table");
        assert_eq!(
            small_slice.len(),
            small_layout.size(),
            "Allocator::allocate 严禁向 hashbrown 暴露超额 usable 长度"
        );
        unsafe { alloc.deallocate(small_slice.cast::<u8>(), small_layout) };
    }
}
