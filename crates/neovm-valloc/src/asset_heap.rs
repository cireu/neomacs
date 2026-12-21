//! 域 4（`AssetHeap`）：面向字体字节、图片编码流、解码像素与 UI/字形位图的独立虚拟内存域。
//!
//! ## 设计定位
//! - 与域 1（`GcBlockHeap`）、域 2（`AuxiliaryHeap`）物理隔离，**绝不触发或污染 Riptide GC 分配压力**。
//! - 面向大块只读/只写一次资产 Payload：
//!   - `<= 16 KiB`：走独立 `DataPageSharingPool` 上的 64 KiB `BitfitAssetPage`（64B granule）；
//!   - `16 KiB < size <= hot_cache_max_object_bytes`（默认 16 MiB）：走按尺寸分档的大块热复用缓存，
//!     规避 Windows 下大块 `VirtualAlloc`/`VirtualFree` 频繁清零缺页抖动；
//!   - `> hot_cache_max_object_bytes`：直接走独立 `VmReservation`，释放即还给 OS。
//! - 内置资产级硬配额（`max_live_bytes` 与 `max_decoded_image_bytes`），超限时返回可恢复的
//!   `AssetAllocError::QuotaExceeded`，防止单张异常巨图拖垮整个编辑器进程。
//! - 不可变冻结句柄 [`AssetBytes`] 实现 `AsRef<[u8]> + Deref<Target = [u8]> + Send + Sync`，
//!   可直接零拷贝传入 `fontdb::Source::SharedFile`、各类解码器与跨线程快照。

use std::borrow::Borrow;
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::ops::Deref;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::os_vm::{OsVmBackend, PageAccess, ReadOnlyFileMapping, VmBackend, VmReservation};
use crate::pool::{DataPageSharingPool, PoolConfig, ScavengeGate};
use crate::segment::{DEFAULT_PAGE_BYTES, PageOwnerKind, SegmentRegistry};
use crate::telemetry::{AssetClassStats, AtomicDomainStats, DomainStats};

/// `BitfitAssetPage` 的 granule 大小（64 字节，与 `AuxiliaryHeap` 对齐）。
const ASSET_BITFIT_GRANULE: usize = 64;
const ASSET_BITFIT_GRANULES_PER_PAGE: usize = DEFAULT_PAGE_BYTES / ASSET_BITFIT_GRANULE; // 1024
const ASSET_BITFIT_WORDS: usize = ASSET_BITFIT_GRANULES_PER_PAGE / 64; // 16

/// Bitfit 小资产上限（16 KiB）；超过此阈值走页对齐独立大块与热复用缓存。
pub const ASSET_BITFIT_MAX_BYTES: usize = 16 * 1024;
/// 大资产热缓存单块上限默认 16 MiB（覆盖 4K RGBA 解码帧与常规字体文件）。
pub const DEFAULT_ASSET_HOT_CACHE_MAX_OBJECT_BYTES: usize = 16 * 1024 * 1024;
/// 大资产热缓存总量上限默认 64 MiB。
pub const DEFAULT_ASSET_HOT_CACHE_MAX_TOTAL_BYTES: usize = 64 * 1024 * 1024;
/// 大资产热缓存空闲超时默认 3 秒，超时后经 `scavenge_idle` 归还 OS。
pub const DEFAULT_ASSET_HOT_CACHE_IDLE_DELAY: Duration = Duration::from_secs(3);

/// 资产内存细分类别（独立计账并支持单类配额限制）。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AssetMemoryClass {
    /// 磁盘字体文件原始字节（TTF / OTF / TTC）。
    FontFileBytes = 0,
    /// 派生字体字节（WOFF / WOFF2 解包成 SFNT、原生框架拷出的内存字体）。
    FontDerivedBytes = 1,
    /// 图片编码流（PNG / JPEG / WebP / GIF / TIFF / SVG / XPM / XBM）。
    ImageEncoded = 2,
    /// 解码后的图片像素（RGBA / 预乘 Pixmap / 动画帧）。
    ImageDecoded = 3,
    /// 小型 UI 位图、Fringe 位图、COLR 彩色字形光栅与 CPU 字形位图。
    UiAndGlyphBitmap = 4,
}

impl AssetMemoryClass {
    pub const COUNT: usize = 5;

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

/// 域 4（`AssetHeap`）配置参数。
#[derive(Clone, Debug)]
pub struct AssetHeapConfig {
    /// 域 4 全部活跃资产硬内存上限（`None` 表示不设硬上限）。
    pub max_live_bytes: Option<usize>,
    /// 解码图片像素（`ImageDecoded`）独立硬内存上限（`None` 表示不单独限制）。
    pub max_decoded_image_bytes: Option<usize>,
    /// 进入大对象热复用缓存的单块容量上限。
    pub hot_cache_max_object_bytes: usize,
    /// 大对象热复用缓存的总提交字节上限。
    pub hot_cache_max_total_bytes: usize,
    /// 大对象热复用缓存空闲多久后可由 `scavenge_idle` 回收归还 OS。
    pub hot_cache_idle_delay: Duration,
    /// 64 KiB 小资产 Bitfit 页池配置。
    pub bitfit_pool_config: PoolConfig,
    /// 对独立大块在 `freeze()` 后是否启用硬件只读保护（`PageAccess::ReadOnly`）。
    /// 默认关闭以省去热回收时的 `VirtualProtect` 系统调用，可通过环境变量或测试开启。
    pub protect_readonly_on_freeze: bool,
}

impl Default for AssetHeapConfig {
    fn default() -> Self {
        let ro_protect = std::env::var("NEOVM_VALLOC_ASSET_RO_PROTECT")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let mut bitfit_pool_config = PoolConfig::default();
        bitfit_pool_config.hot_reserve_pages = 8;
        bitfit_pool_config.scavenge_delay = Duration::from_secs(2);
        Self {
            max_live_bytes: None,
            max_decoded_image_bytes: None,
            hot_cache_max_object_bytes: DEFAULT_ASSET_HOT_CACHE_MAX_OBJECT_BYTES,
            hot_cache_max_total_bytes: DEFAULT_ASSET_HOT_CACHE_MAX_TOTAL_BYTES,
            hot_cache_idle_delay: DEFAULT_ASSET_HOT_CACHE_IDLE_DELAY,
            bitfit_pool_config,
            protect_readonly_on_freeze: ro_protect,
        }
    }
}

/// `AssetHeap` 分配错误类型。
#[derive(Debug)]
pub enum AssetAllocError {
    /// 触发域级或分类硬内存上限（可恢复，供上层降级或触发 `destroy_decoded_data` 后重试）。
    QuotaExceeded {
        class: AssetMemoryClass,
        requested: usize,
        current_bytes: usize,
        limit_bytes: usize,
    },
    /// 底层 OS 虚拟内存分配/提交或文件读取失败。
    Io(io::Error),
}

impl fmt::Display for AssetAllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QuotaExceeded {
                class,
                requested,
                current_bytes,
                limit_bytes,
            } => write!(
                f,
                "asset heap quota exceeded for {class:?}: requested={requested}, current={current_bytes}, limit={limit_bytes}"
            ),
            Self::Io(err) => write!(f, "asset heap I/O or VM error: {err}"),
        }
    }
}

impl std::error::Error for AssetAllocError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::QuotaExceeded { .. } => None,
            Self::Io(err) => Some(err),
        }
    }
}

impl From<io::Error> for AssetAllocError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// 域 4 回收执行结果统计。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssetScavengeReport {
    /// 从大对象热复用缓存释放归还 OS 的块数。
    pub released_large_blocks: usize,
    /// 从大对象热复用缓存归还 OS 的字节数。
    pub released_large_bytes: usize,
    /// 从 64 KiB Bitfit 页池 `decommit` 归还 OS 的页数。
    pub decommitted_bitfit_pages: usize,
}

impl AssetScavengeReport {
    pub const fn total_reclaimed_bytes(self) -> usize {
        self.released_large_bytes + self.decommitted_bitfit_pages * DEFAULT_PAGE_BYTES
    }
}

/// 64 KiB Bitfit 小资产页（64B granule，与 `AuxiliaryHeap` 同款 2-bit/granule 位图编码）。
struct BitfitAssetPage {
    base: NonNull<u8>,
    alloc_bitmap: [u64; ASSET_BITFIT_WORDS],
    end_bitmap: [u64; ASSET_BITFIT_WORDS],
    used_granules: usize,
}

// SAFETY: 所有读写均在 `AssetHeapInner` 互斥锁保护下进行。
unsafe impl Send for BitfitAssetPage {}

impl BitfitAssetPage {
    fn new(base: NonNull<u8>) -> Self {
        Self {
            base,
            alloc_bitmap: [0; ASSET_BITFIT_WORDS],
            end_bitmap: [0; ASSET_BITFIT_WORDS],
            used_granules: 0,
        }
    }

    fn find_run(&self, need: usize) -> Option<usize> {
        if need == 0 || need > ASSET_BITFIT_GRANULES_PER_PAGE - self.used_granules {
            return None;
        }
        let mut start = 0usize;
        while start + need <= ASSET_BITFIT_GRANULES_PER_PAGE {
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
            start = fail + 1;
        }
        None
    }

    fn mark_alloc(&mut self, start: usize, count: usize) {
        debug_assert!(count > 0 && start + count <= ASSET_BITFIT_GRANULES_PER_PAGE);
        for g in start..(start + count) {
            self.alloc_bitmap[g >> 6] |= 1u64 << (g & 63);
            self.end_bitmap[g >> 6] &= !(1u64 << (g & 63));
        }
        let end_g = start + count - 1;
        self.end_bitmap[end_g >> 6] |= 1u64 << (end_g & 63);
        self.used_granules += count;
    }

    fn free_run_from(&mut self, start: usize) -> Option<usize> {
        if start >= ASSET_BITFIT_GRANULES_PER_PAGE {
            return None;
        }
        debug_assert_ne!(
            self.alloc_bitmap[start >> 6] & (1u64 << (start & 63)),
            0,
            "double free in BitfitAssetPage"
        );
        let mut w = start >> 6;
        let mut mask = !0u64 << (start & 63);
        let mut end_g = None;
        while w < ASSET_BITFIT_WORDS {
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

struct CachedLargeAssetBlock {
    resv: VmReservation,
    capacity: usize,
    freed_at: Instant,
    readonly: bool,
}

// SAFETY: 由 `AssetHeapInner` 互斥锁保护。
unsafe impl Send for CachedLargeAssetBlock {}

struct AssetHeapInner {
    bitfit_pages: HashMap<usize, BitfitAssetPage>,
    hot_large_cache: Vec<CachedLargeAssetBlock>,
    hot_large_cache_bytes: usize,
}

/// 域 4：统一资产虚拟内存堆（字体字节、图片编码流、解码像素、UI 位图）。
pub struct AssetHeap<B: VmBackend = OsVmBackend> {
    config: AssetHeapConfig,
    pool: Arc<DataPageSharingPool<B>>,
    stats: AtomicDomainStats,
    class_live_bytes: [AtomicUsize; AssetMemoryClass::COUNT],
    mapped_file_bytes: AtomicUsize,
    hot_cache_bytes: AtomicUsize,
    hot_cache_hits: AtomicU64,
    quota_rejections: AtomicU64,
    inner: Mutex<AssetHeapInner>,
}

static GLOBAL_ASSET_HEAP: OnceLock<Arc<AssetHeap<OsVmBackend>>> = OnceLock::new();

impl AssetHeap<OsVmBackend> {
    /// 获取进程级共享 `AssetHeap` 的 `Arc` 句柄（惰性初始化，首次使用时创建）。
    pub fn global_arc() -> &'static Arc<Self> {
        GLOBAL_ASSET_HEAP.get_or_init(|| Arc::new(Self::new(AssetHeapConfig::default())))
    }

    /// 获取进程级共享 `AssetHeap` 引用。
    pub fn global() -> &'static Self {
        Self::global_arc()
    }

    /// 若全局 `AssetHeap` 尚未初始化则返回 `None`（供全局遥测读取避免被动初始化域 4）。
    #[inline]
    pub fn try_global() -> Option<&'static Self> {
        GLOBAL_ASSET_HEAP.get().map(|arc| arc.as_ref())
    }

    /// 使用默认操作系统虚拟内存后端创建独立 `AssetHeap`（适用于测试或隔离配额实例）。
    pub fn new(config: AssetHeapConfig) -> Self {
        let pool = Arc::new(DataPageSharingPool::new(
            config.bitfit_pool_config.clone(),
            Arc::new(SegmentRegistry::new()),
        ));
        Self::with_pool(config, pool)
    }
}

impl<B: VmBackend> AssetHeap<B> {
    /// 使用指定 `DataPageSharingPool` 创建 `AssetHeap`（支持自定义后端与测试注入）。
    pub fn with_pool(config: AssetHeapConfig, pool: Arc<DataPageSharingPool<B>>) -> Self {
        Self {
            config,
            pool,
            stats: AtomicDomainStats::new(),
            class_live_bytes: std::array::from_fn(|_| AtomicUsize::new(0)),
            mapped_file_bytes: AtomicUsize::new(0),
            hot_cache_bytes: AtomicUsize::new(0),
            hot_cache_hits: AtomicU64::new(0),
            quota_rejections: AtomicU64::new(0),
            inner: Mutex::new(AssetHeapInner {
                bitfit_pages: HashMap::new(),
                hot_large_cache: Vec::new(),
                hot_large_cache_bytes: 0,
            }),
        }
    }

    /// 返回当前配置只读视图。
    pub fn config(&self) -> &AssetHeapConfig {
        &self.config
    }

    /// 采集域 4 汇总 `DomainStats`（包含 Bitfit 共享页池 + 独立大块两部分）。
    pub fn stats(&self) -> DomainStats {
        let mut s = self.stats.snapshot();
        let pool_s = self.pool.stats();
        s.reserved_bytes = s.reserved_bytes.saturating_add(pool_s.reserved_bytes);
        s.committed_bytes = s.committed_bytes.saturating_add(pool_s.committed_bytes);
        s.pool_committed_bytes = s
            .pool_committed_bytes
            .saturating_add(pool_s.pool_committed_bytes)
            .saturating_add(self.hot_cache_bytes.load(Ordering::Relaxed));
        s.decommitted_bytes = s.decommitted_bytes.saturating_add(pool_s.decommitted_bytes);
        s.scavenge_decommits = s
            .scavenge_decommits
            .saturating_add(pool_s.scavenge_decommits);
        s.scavenge_reclaimed_bytes = s
            .scavenge_reclaimed_bytes
            .saturating_add(pool_s.scavenge_reclaimed_bytes);
        s.pool_reuse_hits = s
            .pool_reuse_hits
            .saturating_add(pool_s.pool_reuse_hits)
            .saturating_add(self.hot_cache_hits.load(Ordering::Relaxed));
        s.page_commits = s.page_commits.saturating_add(pool_s.page_commits);
        s
    }

    /// 采集按资产语义分类的活跃字节与热缓存统计快照。
    pub fn class_stats(&self) -> AssetClassStats {
        AssetClassStats {
            font_file_bytes: self.class_live_bytes[AssetMemoryClass::FontFileBytes.as_index()]
                .load(Ordering::Relaxed),
            font_derived_bytes: self.class_live_bytes
                [AssetMemoryClass::FontDerivedBytes.as_index()]
            .load(Ordering::Relaxed),
            image_encoded_bytes: self.class_live_bytes[AssetMemoryClass::ImageEncoded.as_index()]
                .load(Ordering::Relaxed),
            image_decoded_bytes: self.class_live_bytes[AssetMemoryClass::ImageDecoded.as_index()]
                .load(Ordering::Relaxed),
            ui_and_glyph_bitmap_bytes: self.class_live_bytes
                [AssetMemoryClass::UiAndGlyphBitmap.as_index()]
            .load(Ordering::Relaxed),
            hot_cache_bytes: self.hot_cache_bytes.load(Ordering::Relaxed),
            hot_cache_hits: self.hot_cache_hits.load(Ordering::Relaxed),
            quota_rejections: self.quota_rejections.load(Ordering::Relaxed),
        }
    }

    /// O(1) 读取域 4 当前总活跃字节数。
    #[inline]
    pub fn total_live_bytes(&self) -> usize {
        self.stats.snapshot().live_bytes
    }

    /// O(1) 读取指定资产类别当前活跃字节数（含私有提交与只读文件映射）。
    #[inline]
    pub fn live_bytes_for(&self, class: AssetMemoryClass) -> usize {
        self.class_live_bytes[class.as_index()].load(Ordering::Relaxed)
    }

    /// O(1) 读取当前活跃的只读文件映射字节数（`MEM_MAPPED RO`，0 字节私有 Commit）。
    #[inline]
    pub fn mapped_file_bytes(&self) -> usize {
        self.mapped_file_bytes.load(Ordering::Relaxed)
    }

    /// 以只读共享文件映射（`MEM_MAPPED RO`）方式将已打开磁盘文件接入 `AssetBytes`。
    ///
    /// - 计入 `mapped_file_bytes` 与 `class_live_bytes[class]`，但**不消耗私有 `committed_bytes` 与页文件额度**；
    /// - 内核仅在访问表/字形时按需缺页，并在句柄释放时 `UnmapViewOfFile`/`munmap`。
    pub fn map_readonly_file(
        self: &Arc<Self>,
        file: &File,
        len: usize,
        class: AssetMemoryClass,
    ) -> Result<AssetBytes<B>, AssetAllocError> {
        if len == 0 {
            return Ok(AssetBytes {
                heap: Arc::clone(self),
                backing: AssetAllocation::Empty,
                len: 0,
                class,
            });
        }
        let mapping = ReadOnlyFileMapping::map_file(file, len)?;
        self.mapped_file_bytes.fetch_add(len, Ordering::Relaxed);
        self.class_live_bytes[class.as_index()].fetch_add(len, Ordering::Relaxed);
        Ok(AssetBytes {
            heap: Arc::clone(self),
            backing: AssetAllocation::MappedFile(mapping),
            len,
            class,
        })
    }

    /// 分配一段可写资产缓冲，填充完毕后调用 [`AssetBytesMut::freeze`] 转为不可变 [`AssetBytes`]。
    pub fn alloc_bytes_mut(
        self: &Arc<Self>,
        len: usize,
        class: AssetMemoryClass,
    ) -> Result<AssetBytesMut<B>, AssetAllocError> {
        if len == 0 {
            return Ok(AssetBytesMut {
                heap: Arc::clone(self),
                backing: AssetAllocation::Empty,
                len: 0,
                class,
            });
        }

        // 先做域级与分类硬配额预检，超限立刻返回可恢复错误，绝不拖垮整个进程。
        self.check_quota(len, class)?;

        if len <= ASSET_BITFIT_MAX_BYTES {
            let (ptr, cap) = self.alloc_bitfit(len)?;
            self.record_live_add(cap, class);
            return Ok(AssetBytesMut {
                heap: Arc::clone(self),
                backing: AssetAllocation::Bitfit { ptr, capacity: cap },
                len,
                class,
            });
        }

        let (resv, cap) = self.alloc_large(len)?;
        self.record_live_add(cap, class);
        Ok(AssetBytesMut {
            heap: Arc::clone(self),
            backing: AssetAllocation::Large {
                resv: Some(resv),
                capacity: cap,
                readonly: false,
            },
            len,
            class,
        })
    }

    /// 将已有只读字节切片拷入 `AssetHeap` 并冻结为 [`AssetBytes`]。
    pub fn copy_from_slice(
        self: &Arc<Self>,
        src: &[u8],
        class: AssetMemoryClass,
    ) -> Result<AssetBytes<B>, AssetAllocError> {
        let mut buf = self.alloc_bytes_mut(src.len(), class)?;
        buf.as_mut_slice().copy_from_slice(src);
        Ok(buf.freeze())
    }

    /// 一次性将磁盘文件直接读入 `AssetHeap`（按文件大小单次分配，免去中间 `Vec<u8>` 拷贝）。
    pub fn read_file(
        self: &Arc<Self>,
        path: &Path,
        class: AssetMemoryClass,
    ) -> Result<AssetBytes<B>, AssetAllocError> {
        let mut file = File::open(path)?;
        let meta_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        if meta_len > 0 && meta_len <= usize::MAX as u64 {
            let expected = meta_len as usize;
            let mut buf = self.alloc_bytes_mut(expected, class)?;
            let slice = buf.as_mut_slice();
            let mut read_total = 0usize;
            while read_total < expected {
                match file.read(&mut slice[read_total..]) {
                    Ok(0) => break,
                    Ok(n) => read_total += n,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(AssetAllocError::Io(err)),
                }
            }
            // 检查文件在读取过程中是否被并发追加变大：绝大多数只读文件一次 EOF 即完成。
            let mut probe = [0u8; 1];
            loop {
                match file.read(&mut probe) {
                    Ok(0) => {
                        buf.truncate(read_total);
                        return Ok(buf.freeze());
                    }
                    Ok(n) => {
                        let mut grown = Vec::with_capacity(read_total + n + 4096);
                        grown.extend_from_slice(&slice[..read_total]);
                        grown.extend_from_slice(&probe[..n]);
                        file.read_to_end(&mut grown)?;
                        drop(buf);
                        return self.copy_from_slice(&grown, class);
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(AssetAllocError::Io(err)),
                }
            }
        }
        // 特殊文件（如 0 字节文件、管道或 procfs）回退读入。
        let mut tmp = Vec::new();
        file.read_to_end(&mut tmp)?;
        self.copy_from_slice(&tmp, class)
    }

    /// 轻度回收（Tier 1 `NonCritical`）：仅释放超时的大对象热缓存与 Bitfit 池中闲置页。
    pub fn scavenge_idle(&self) -> AssetScavengeReport {
        self.scavenge_at(Instant::now(), false)
    }

    /// 激进回收（Tier 2 `Critical`）：清空全部大对象热缓存并立即 `decommit` 全部空闲 Bitfit 页。
    pub fn scavenge_aggressive(&self) -> AssetScavengeReport {
        self.scavenge_at(Instant::now(), true)
    }

    /// 指定时间点执行清理（供确定性单元测试验证超时与强制回收语义）。
    pub fn scavenge_at(&self, now: Instant, force: bool) -> AssetScavengeReport {
        let to_release = {
            let mut inner = self.inner.lock();
            self.drain_large_cache_locked(&mut inner, now, force)
        };
        let released_large_blocks = to_release.len();
        let mut released_large_bytes = 0usize;
        let backend = self.pool.backend();
        for blk in to_release {
            released_large_bytes += blk.capacity;
            // SAFETY: 映射块已从热缓存摘除且无任何活跃引用。
            let _ = unsafe { backend.release(blk.resv) };
            self.stats.sub_committed(blk.capacity);
            self.stats.sub_reserved(blk.capacity);
            self.stats.record_scavenge(blk.capacity);
        }

        // AssetHeap 不涉及 Lisp GC 并发标记，安全门恒定放行。
        let gate = ScavengeGate {
            concurrent_mark_running: false,
            current_gc_cycle: u64::MAX,
            qsbr_min_pinned_epoch: u64::MAX,
        };
        let pool_report = if force {
            self.pool.scavenge_aggressive(gate, usize::MAX)
        } else {
            self.pool.scavenge_at(gate, now, 64, false)
        };

        AssetScavengeReport {
            released_large_blocks,
            released_large_bytes,
            decommitted_bitfit_pages: pool_report.decommitted_pages,
        }
    }

    fn check_quota(&self, requested: usize, class: AssetMemoryClass) -> Result<(), AssetAllocError> {
        if let Some(limit) = self.config.max_live_bytes {
            let current = self.total_live_bytes();
            if current.saturating_add(requested) > limit {
                self.quota_rejections.fetch_add(1, Ordering::Relaxed);
                return Err(AssetAllocError::QuotaExceeded {
                    class,
                    requested,
                    current_bytes: current,
                    limit_bytes: limit,
                });
            }
        }
        if class == AssetMemoryClass::ImageDecoded
            && let Some(limit) = self.config.max_decoded_image_bytes
        {
            let current = self.live_bytes_for(AssetMemoryClass::ImageDecoded);
            if current.saturating_add(requested) > limit {
                self.quota_rejections.fetch_add(1, Ordering::Relaxed);
                return Err(AssetAllocError::QuotaExceeded {
                    class,
                    requested,
                    current_bytes: current,
                    limit_bytes: limit,
                });
            }
        }
        Ok(())
    }

    #[inline]
    fn record_live_add(&self, bytes: usize, class: AssetMemoryClass) {
        self.stats.add_live(bytes);
        self.class_live_bytes[class.as_index()].fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    fn record_live_sub(&self, bytes: usize, class: AssetMemoryClass) {
        self.stats.sub_live(bytes);
        self.class_live_bytes[class.as_index()].fetch_sub(bytes, Ordering::Relaxed);
    }

    fn alloc_bitfit(&self, len: usize) -> io::Result<(NonNull<u8>, usize)> {
        let need_granules = len.div_ceil(ASSET_BITFIT_GRANULE).max(1);
        let cap = need_granules * ASSET_BITFIT_GRANULE;
        let mut inner = self.inner.lock();
        for page in inner.bitfit_pages.values_mut() {
            if let Some(start) = page.find_run(need_granules) {
                page.mark_alloc(start, need_granules);
                // SAFETY: `start * ASSET_BITFIT_GRANULE + cap <= DEFAULT_PAGE_BYTES`，落在已提交页内。
                let ptr = unsafe {
                    NonNull::new_unchecked(page.base.as_ptr().add(start * ASSET_BITFIT_GRANULE))
                };
                return Ok((ptr, cap));
            }
        }
        // 新向独立 Bitfit 共享池申请 64 KiB 页（不持锁避免跨层阻塞）。
        drop(inner);
        let page_ptr = self.pool.alloc_page(PageOwnerKind::AssetBitfit, 0, false)?;
        let mut page = BitfitAssetPage::new(page_ptr);
        page.mark_alloc(0, need_granules);
        let base_addr = page_ptr.as_ptr() as usize;
        let mut inner = self.inner.lock();
        inner.bitfit_pages.insert(base_addr, page);
        Ok((page_ptr, cap))
    }

    fn free_bitfit(&self, ptr: NonNull<u8>, capacity: usize, class: AssetMemoryClass) {
        let addr = ptr.as_ptr() as usize;
        let page_base = addr & !(DEFAULT_PAGE_BYTES - 1);
        let start_g = (addr - page_base) / ASSET_BITFIT_GRANULE;
        let empty_page = {
            let mut inner = self.inner.lock();
            if let Some(page) = inner.bitfit_pages.get_mut(&page_base) {
                let freed = page.free_run_from(start_g);
                debug_assert_eq!(freed.map(|g| g * ASSET_BITFIT_GRANULE), Some(capacity));
                if page.used_granules == 0 {
                    inner.bitfit_pages.remove(&page_base).map(|p| p.base)
                } else {
                    None
                }
            } else {
                None
            }
        };
        self.record_live_sub(capacity, class);
        if let Some(base) = empty_page {
            // SAFETY: 该 64 KiB 页内全部资产块均已释放且无活跃引用。
            unsafe { self.pool.retire_page_immediate(base) };
        }
    }

    /// 计算大资产分档容量：兼顾热桶复用命中率与低内部碎片（最大浪费 <= 25%）。
    fn large_size_class(&self, len: usize) -> usize {
        let gran = self
            .pool
            .backend()
            .allocation_granularity()
            .max(self.pool.backend().os_page_size())
            .max(DEFAULT_PAGE_BYTES);
        let step = if len <= 256 * 1024 {
            gran
        } else if len <= 2 * 1024 * 1024 {
            (256 * 1024).max(gran)
        } else {
            (1024 * 1024).max(gran)
        };
        len.div_ceil(step) * step
    }

    fn alloc_large(&self, len: usize) -> io::Result<(VmReservation, usize)> {
        let need_cap = self.large_size_class(len);
        let max_acceptable = need_cap.saturating_add(need_cap / 4);

        // 1. 优先从大对象热缓存中命中最佳尺寸槽，零 syscall 复用已提交页。
        let reused = if need_cap <= self.config.hot_cache_max_object_bytes {
            let mut inner = self.inner.lock();
            let best_idx = inner
                .hot_large_cache
                .iter()
                .enumerate()
                .filter(|(_, b)| b.capacity >= need_cap && b.capacity <= max_acceptable)
                .min_by_key(|(_, b)| b.capacity)
                .map(|(i, _)| i);
            best_idx.map(|i| {
                let blk = inner.hot_large_cache.swap_remove(i);
                inner.hot_large_cache_bytes =
                    inner.hot_large_cache_bytes.saturating_sub(blk.capacity);
                self.hot_cache_bytes
                    .store(inner.hot_large_cache_bytes, Ordering::Relaxed);
                blk
            })
        } else {
            None
        };

        if let Some(blk) = reused {
            if blk.readonly {
                // SAFETY: 该块刚从热缓存取出且为独占状态，需恢复可写权限供调用方填充。
                unsafe {
                    self.pool.backend().protect(
                        blk.resv.aligned_base,
                        blk.capacity,
                        PageAccess::ReadWrite,
                    )?;
                }
            }
            self.hot_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok((blk.resv, blk.capacity));
        }

        // 2. 热缓存未命中：直接向 OS 保留并提交对齐大块。
        let backend = self.pool.backend();
        let align = backend.allocation_granularity().max(backend.os_page_size());
        let resv = backend.reserve_aligned(need_cap, align, false)?;
        // SAFETY: `resv` 为刚保留的有效对齐区间。
        if let Err(err) = unsafe {
            backend.commit(resv.aligned_base, need_cap, PageAccess::ReadWrite)
        } {
            let _ = unsafe { backend.release(resv) };
            return Err(err);
        }
        self.stats.add_reserved(need_cap);
        self.stats.add_committed(need_cap);
        Ok((resv, need_cap))
    }

    fn free_large(
        &self,
        resv: VmReservation,
        capacity: usize,
        readonly: bool,
        class: AssetMemoryClass,
    ) {
        self.record_live_sub(capacity, class);

        if capacity <= self.config.hot_cache_max_object_bytes
            && self.config.hot_cache_max_total_bytes >= capacity
        {
            let evicted = {
                let mut inner = self.inner.lock();
                inner.hot_large_cache.push(CachedLargeAssetBlock {
                    resv,
                    capacity,
                    freed_at: Instant::now(),
                    readonly,
                });
                inner.hot_large_cache_bytes = inner.hot_large_cache_bytes.saturating_add(capacity);
                let mut evicted = Vec::new();
                while inner.hot_large_cache_bytes > self.config.hot_cache_max_total_bytes {
                    // 淘汰最老的缓存块（队首最先进入）
                    let old = inner.hot_large_cache.remove(0);
                    inner.hot_large_cache_bytes =
                        inner.hot_large_cache_bytes.saturating_sub(old.capacity);
                    evicted.push(old);
                }
                self.hot_cache_bytes
                    .store(inner.hot_large_cache_bytes, Ordering::Relaxed);
                evicted
            };
            let backend = self.pool.backend();
            for old in evicted {
                // SAFETY: 淘汰块已移出热缓存且无任何活跃引用。
                let _ = unsafe { backend.release(old.resv) };
                self.stats.sub_committed(old.capacity);
                self.stats.sub_reserved(old.capacity);
                self.stats.record_scavenge(old.capacity);
            }
            return;
        }

        // 超出热缓存单块上限或热缓存被禁用：直接归还 OS。
        let backend = self.pool.backend();
        // SAFETY: 独立大块已归零不再被任何句柄持有。
        let _ = unsafe { backend.release(resv) };
        self.stats.sub_committed(capacity);
        self.stats.sub_reserved(capacity);
        self.stats.record_scavenge(capacity);
    }

    fn drain_large_cache_locked(
        &self,
        inner: &mut AssetHeapInner,
        now: Instant,
        force: bool,
    ) -> Vec<CachedLargeAssetBlock> {
        if inner.hot_large_cache.is_empty() {
            return Vec::new();
        }
        let mut to_release = Vec::new();
        let mut keep = Vec::with_capacity(inner.hot_large_cache.len());
        let mut keep_bytes = 0usize;
        for blk in inner.hot_large_cache.drain(..) {
            let expired = force
                || now.saturating_duration_since(blk.freed_at) >= self.config.hot_cache_idle_delay;
            if expired {
                to_release.push(blk);
            } else {
                keep_bytes += blk.capacity;
                keep.push(blk);
            }
        }
        inner.hot_large_cache = keep;
        inner.hot_large_cache_bytes = keep_bytes;
        self.hot_cache_bytes.store(keep_bytes, Ordering::Relaxed);
        to_release
    }

    fn maybe_protect_readonly(&self, alloc: &mut AssetAllocation) {
        if !self.config.protect_readonly_on_freeze {
            return;
        }
        if let AssetAllocation::Large {
            resv: Some(resv),
            capacity,
            readonly,
        } = alloc
            && !*readonly
        {
            // SAFETY: 此时正处于 `freeze()` 独占消费阶段，尚无任何跨线程共享读者。
            if unsafe {
                self.pool
                    .backend()
                    .protect(resv.aligned_base, *capacity, PageAccess::ReadOnly)
            }
            .is_ok()
            {
                *readonly = true;
            }
        }
    }
}

impl<B: VmBackend> Drop for AssetHeap<B> {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        let backend = self.pool.backend();
        for blk in inner.hot_large_cache.drain(..) {
            // SAFETY: `AssetHeap` 自身销毁，已无任何外部句柄引用热缓存中的大块。
            let _ = unsafe { backend.release(blk.resv) };
        }
        inner.hot_large_cache_bytes = 0;
        self.hot_cache_bytes.store(0, Ordering::Relaxed);
        for (_, page) in inner.bitfit_pages.drain() {
            // SAFETY: 清理残留 Bitfit 页归还池。
            unsafe { self.pool.retire_page_immediate(page.base) };
        }
    }
}

enum AssetAllocation {
    Empty,
    Bitfit {
        ptr: NonNull<u8>,
        capacity: usize,
    },
    Large {
        resv: Option<VmReservation>,
        capacity: usize,
        readonly: bool,
    },
    MappedFile(ReadOnlyFileMapping),
}

// SAFETY: `AssetAllocation` 独占其底层虚拟内存区间，且释放时通过线程安全的 `AssetHeap` 归还。
unsafe impl Send for AssetAllocation {}
// SAFETY: 一旦冻结进入 `AssetBytes`，只允许并发只读访问。
unsafe impl Sync for AssetAllocation {}

impl AssetAllocation {
    #[inline]
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Empty => NonNull::dangling().as_ptr(),
            Self::Bitfit { ptr, .. } => ptr.as_ptr(),
            Self::Large { resv, .. } => resv
                .as_ref()
                .map_or(NonNull::dangling().as_ptr(), |r| r.aligned_base.as_ptr()),
            Self::MappedFile(mapping) => mapping.as_ptr(),
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            Self::Empty => NonNull::dangling().as_ptr(),
            Self::Bitfit { ptr, .. } => ptr.as_ptr(),
            Self::Large { resv, .. } => resv
                .as_ref()
                .map_or(NonNull::dangling().as_ptr(), |r| r.aligned_base.as_ptr()),
            Self::MappedFile(_) => unreachable!("MappedFile is read-only and never held by AssetBytesMut"),
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Bitfit { capacity, .. } | Self::Large { capacity, .. } => *capacity,
            Self::MappedFile(mapping) => mapping.len(),
        }
    }

    #[inline]
    fn is_file_mapped(&self) -> bool {
        matches!(self, Self::MappedFile(_))
    }

    fn release<B: VmBackend>(&mut self, heap: &AssetHeap<B>, class: AssetMemoryClass) {
        match std::mem::replace(self, Self::Empty) {
            Self::Empty => {}
            Self::Bitfit { ptr, capacity } => heap.free_bitfit(ptr, capacity, class),
            Self::Large {
                mut resv,
                capacity,
                readonly,
            } => {
                if let Some(r) = resv.take() {
                    heap.free_large(r, capacity, readonly, class);
                }
            }
            Self::MappedFile(mapping) => {
                let len = mapping.len();
                drop(mapping);
                heap.mapped_file_bytes.fetch_sub(len, Ordering::Relaxed);
                heap.class_live_bytes[class.as_index()].fetch_sub(len, Ordering::Relaxed);
            }
        }
    }
}

/// 可写资产缓冲（用于文件读入、图片解码、WOFF2 重打包填充），填充完成后通过 [`freeze`] 冻结。
pub struct AssetBytesMut<B: VmBackend = OsVmBackend> {
    heap: Arc<AssetHeap<B>>,
    backing: AssetAllocation,
    len: usize,
    class: AssetMemoryClass,
}

impl<B: VmBackend> AssetBytesMut<B> {
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.backing.capacity()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.len <= self.backing.capacity()` 且当前 `AssetBytesMut` 独占该区间。
        unsafe { std::slice::from_raw_parts(self.backing.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: `self.len <= self.backing.capacity()` 且当前 `&mut self` 独占该区间。
        unsafe { std::slice::from_raw_parts_mut(self.backing.as_mut_ptr(), self.len) }
    }

    /// 缩短逻辑长度（用于文件实际读出字节少于 `metadata().len()` 时）。
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    /// 冻结为不可变、可跨线程零拷贝共享的 [`AssetBytes`]。
    pub fn freeze(mut self) -> AssetBytes<B> {
        self.heap.maybe_protect_readonly(&mut self.backing);
        let backing = std::mem::replace(&mut self.backing, AssetAllocation::Empty);
        let heap = Arc::clone(&self.heap);
        let len = self.len;
        let class = self.class;
        self.len = 0;
        AssetBytes {
            heap,
            backing,
            len,
            class,
        }
    }
}

impl<B: VmBackend> Drop for AssetBytesMut<B> {
    fn drop(&mut self) {
        self.backing.release(&self.heap, self.class);
    }
}

/// 不可变、跨线程共享的资产字节缓冲（由 `neovm-valloc` 域 4 `AssetHeap` 托管）。
///
/// 实现 `AsRef<[u8]> + Deref<Target = [u8]> + Send + Sync`，可直接以 `Arc<AssetBytes>`
/// 形态传入 `fontdb::Source::SharedFile` / `fontdb::Source::Binary`、解码器与渲染缓存。
pub struct AssetBytes<B: VmBackend = OsVmBackend> {
    heap: Arc<AssetHeap<B>>,
    backing: AssetAllocation,
    len: usize,
    class: AssetMemoryClass,
}

impl AssetBytes<OsVmBackend> {
    /// 使用全局 `AssetHeap` 创建空资产字节缓冲（零分配）。
    pub fn empty(class: AssetMemoryClass) -> Self {
        Self {
            heap: Arc::clone(AssetHeap::global_arc()),
            backing: AssetAllocation::Empty,
            len: 0,
            class,
        }
    }
}

impl<B: VmBackend> AssetBytes<B> {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `AssetBytes` 在整个存活期保持底层区间已提交且只读，`self.len <= capacity`。
        unsafe { std::slice::from_raw_parts(self.backing.as_ptr(), self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 返回底层在 `AssetHeap` 中实际占用的对齐容量（用于精确遥测与调试）。
    #[inline]
    pub fn committed_capacity(&self) -> usize {
        self.backing.capacity()
    }

    #[inline]
    pub fn memory_class(&self) -> AssetMemoryClass {
        self.class
    }

    /// 是否由只读文件内存映射（`MEM_MAPPED RO`）承载，0 字节私有 Commit。
    #[inline]
    pub fn is_file_mapped(&self) -> bool {
        self.backing.is_file_mapped()
    }
}

impl<B: VmBackend> Deref for AssetBytes<B> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl<B: VmBackend> AsRef<[u8]> for AssetBytes<B> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl<B: VmBackend> Borrow<[u8]> for AssetBytes<B> {
    #[inline]
    fn borrow(&self) -> &[u8] {
        self.as_slice()
    }
}

impl<B: VmBackend> PartialEq for AssetBytes<B> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<B: VmBackend> Eq for AssetBytes<B> {}

impl<B: VmBackend> fmt::Debug for AssetBytes<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AssetBytes")
            .field("len", &self.len)
            .field("capacity", &self.backing.capacity())
            .field("class", &self.class)
            .finish()
    }
}

impl<B: VmBackend> Drop for AssetBytes<B> {
    fn drop(&mut self) {
        self.backing.release(&self.heap, self.class);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os_vm::OsPageResidency;

    #[test]
    fn bitfit_and_large_alloc_reuse_and_scavenge() {
        let cfg = AssetHeapConfig {
            hot_cache_idle_delay: Duration::from_secs(2),
            hot_cache_max_total_bytes: 8 * 1024 * 1024,
            ..AssetHeapConfig::default()
        };
        let heap = Arc::new(AssetHeap::new(cfg));

        // 1. 小资产（4 KiB）走 Bitfit 路径并精确分项记账
        let small = heap
            .copy_from_slice(&[0xABu8; 4096], AssetMemoryClass::UiAndGlyphBitmap)
            .expect("small bitfit alloc");
        assert_eq!(small.len(), 4096);
        assert_eq!(small[0], 0xAB);
        assert_eq!(small[4095], 0xAB);
        assert_eq!(
            heap.live_bytes_for(AssetMemoryClass::UiAndGlyphBitmap),
            4096
        );
        drop(small);
        assert_eq!(heap.live_bytes_for(AssetMemoryClass::UiAndGlyphBitmap), 0);

        // 2. 大资产（1 MiB 解码图）释放后进入热桶，二次申请直接命中复用（零新 commit）
        let img1 = heap
            .copy_from_slice(&vec![0x5Au8; 1024 * 1024], AssetMemoryClass::ImageDecoded)
            .expect("large image alloc 1");
        assert_eq!(
            heap.live_bytes_for(AssetMemoryClass::ImageDecoded),
            1024 * 1024
        );
        let commits_before = heap.stats().page_commits;
        drop(img1);
        assert_eq!(heap.live_bytes_for(AssetMemoryClass::ImageDecoded), 0);
        assert_eq!(heap.class_stats().hot_cache_bytes, 1024 * 1024);

        let img2 = heap
            .alloc_bytes_mut(900 * 1024, AssetMemoryClass::ImageDecoded)
            .expect("large image reuse")
            .freeze();
        assert_eq!(heap.class_stats().hot_cache_hits, 1);
        assert_eq!(heap.stats().page_commits, commits_before);
        drop(img2);

        // 3. 未超时前 scavenge_idle 保留热桶，超时或 scavenge_aggressive 归还 OS
        let early = heap.scavenge_at(Instant::now(), false);
        assert_eq!(early.released_large_blocks, 0);
        assert!(heap.class_stats().hot_cache_bytes > 0);

        let forced = heap.scavenge_aggressive();
        assert_eq!(forced.released_large_blocks, 1);
        assert_eq!(forced.released_large_bytes, 1024 * 1024);
        assert_eq!(heap.class_stats().hot_cache_bytes, 0);
        assert_eq!(heap.total_live_bytes(), 0);
    }

    #[test]
    fn hard_quota_firewall_rejects_oversized_allocation_gracefully() {
        let cfg = AssetHeapConfig {
            max_live_bytes: Some(2 * 1024 * 1024),
            max_decoded_image_bytes: Some(1024 * 1024),
            ..AssetHeapConfig::default()
        };
        let heap = Arc::new(AssetHeap::new(cfg));

        // 超过单类 ImageDecoded 1 MiB 上限必须返回 QuotaExceeded 而非 panic
        let err = heap
            .alloc_bytes_mut(1200 * 1024, AssetMemoryClass::ImageDecoded)
            .err()
            .expect("decoded image quota must reject");
        assert!(matches!(
            err,
            AssetAllocError::QuotaExceeded {
                class: AssetMemoryClass::ImageDecoded,
                ..
            }
        ));
        assert_eq!(heap.class_stats().quota_rejections, 1);

        // 字体仍受总配额 2 MiB 保护
        let font = heap
            .alloc_bytes_mut(1500 * 1024, AssetMemoryClass::FontFileBytes)
            .expect("font within total quota")
            .freeze();
        assert!(font.committed_capacity() >= 1500 * 1024);
        let err2 = heap
            .alloc_bytes_mut(1024 * 1024, AssetMemoryClass::FontFileBytes)
            .err()
            .expect("total quota must reject");
        assert!(matches!(err2, AssetAllocError::QuotaExceeded { .. }));
        drop(font);
    }

    #[test]
    fn read_file_loads_directly_into_asset_heap_and_supports_readonly_freeze() {
        let cfg = AssetHeapConfig {
            protect_readonly_on_freeze: true,
            ..AssetHeapConfig::default()
        };
        let heap = Arc::new(AssetHeap::new(cfg));

        let tmp_dir = std::env::temp_dir();
        let tmp_path = tmp_dir.join(format!("neovm_valloc_asset_test_{}.bin", std::process::id()));
        let payload: Vec<u8> = (0..(128 * 1024)).map(|i| (i % 251) as u8).collect();
        std::fs::write(&tmp_path, &payload).expect("write temp file");

        let bytes = heap
            .read_file(&tmp_path, AssetMemoryClass::FontFileBytes)
            .expect("read_file into AssetHeap");
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(bytes.as_slice(), payload.as_slice());
        assert_eq!(bytes.memory_class(), AssetMemoryClass::FontFileBytes);
        #[cfg(all(windows, not(miri)))]
        {
            let ptr = NonNull::new(bytes.as_slice().as_ptr() as *mut u8).unwrap();
            assert_eq!(
                unsafe { heap.pool.backend().query_residency(ptr) },
                OsPageResidency::Committed
            );
        }

        // 释放后再次复用可自动恢复 ReadWrite 而不崩溃
        drop(bytes);
        let mut reused = heap
            .alloc_bytes_mut(128 * 1024, AssetMemoryClass::FontFileBytes)
            .expect("reuse previously readonly block");
        reused.as_mut_slice()[0] = 0x42;
        assert_eq!(reused.as_slice()[0], 0x42);
    }

    #[test]
    fn asset_heap_does_not_affect_aux_gc_pressure() {
        let aux_pool = Arc::new(DataPageSharingPool::new(
            PoolConfig::default(),
            Arc::new(SegmentRegistry::new()),
        ));
        let aux = crate::AuxiliaryHeap::new(aux_pool, 0);
        let aux_before = aux.pressure_stats().alloc_since_gc;

        let heap = Arc::new(AssetHeap::new(AssetHeapConfig::default()));
        let _blob = heap
            .copy_from_slice(&vec![1u8; 512 * 1024], AssetMemoryClass::FontFileBytes)
            .expect("alloc asset blob");

        let aux_after = aux.pressure_stats().alloc_since_gc;
        assert_eq!(
            aux_before, aux_after,
            "AssetHeap 分配绝不可增加 AuxiliaryHeap 的 GC 分配压力计数"
        );
        assert_eq!(heap.live_bytes_for(AssetMemoryClass::FontFileBytes), 512 * 1024);
    }

    #[test]
    #[cfg(all(any(windows, unix), not(miri)))]
    fn map_readonly_file_has_zero_private_commit_and_unmaps_cleanly() {
        let heap = Arc::new(AssetHeap::new(AssetHeapConfig::default()));
        let tmp_path = std::env::temp_dir().join(format!(
            "neovm_valloc_asset_mmap_test_{}.bin",
            std::process::id()
        ));
        let payload: Vec<u8> = (0..(512 * 1024)).map(|i| ((i * 31) % 251) as u8).collect();
        std::fs::write(&tmp_path, &payload).expect("write temp file");

        {
            let file = File::open(&tmp_path).expect("open temp file");
            let mapped = heap
                .map_readonly_file(&file, payload.len(), AssetMemoryClass::FontFileBytes)
                .expect("map readonly file");
            assert!(mapped.is_file_mapped());
            assert_eq!(mapped.as_slice(), payload.as_slice());
            assert_eq!(heap.mapped_file_bytes(), payload.len());
            assert_eq!(heap.live_bytes_for(AssetMemoryClass::FontFileBytes), payload.len());
            // 只读文件映射绝不消耗任何私有 MEM_PRIVATE Commit！
            assert_eq!(heap.stats().committed_bytes, 0);
            assert_eq!(heap.total_live_bytes(), 0);
        }

        // Drop 后已 UnmapViewOfFile/munmap，Windows 下可立刻无冲突删除文件且统计归零。
        assert_eq!(heap.mapped_file_bytes(), 0);
        assert_eq!(heap.live_bytes_for(AssetMemoryClass::FontFileBytes), 0);
        std::fs::remove_file(&tmp_path).expect("remove unmapped file on Windows");
    }
}
