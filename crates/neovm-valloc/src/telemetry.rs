//! `neovm-valloc` 统一遥测统计结构。

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// 单内存域（GC / Auxiliary / JIT）的实时虚拟内存与回收统计快照。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DomainStats {
    /// 向 OS 保留的虚拟地址空间总量（字节）。
    pub reserved_bytes: usize,
    /// 当前向 OS 提交的字节总量（对应 Windows Private Bytes）。
    pub committed_bytes: usize,
    /// 当前被上层业务持有的活跃对象/页/代码净占用（字节）。
    pub live_bytes: usize,
    /// 空闲热池中等待零 syscall 复用的已提交页字节数。
    pub pool_committed_bytes: usize,
    /// 处于并发宽限期（`GracePending`）等待安全点通过的页字节数。
    pub grace_pending_bytes: usize,
    /// 已通过 Scavenger 归还 OS 的虚拟地址总量（字节）。
    pub decommitted_bytes: usize,
    /// 累计执行 `decommit` 的次数。
    pub scavenge_decommits: u64,
    /// 累计通过 Scavenger 归还 OS 的字节总数。
    pub scavenge_reclaimed_bytes: u64,
    /// 热池直接命中复用次数（免 syscall）。
    pub pool_reuse_hits: u64,
    /// 重新 `commit` 冷页或新页的次数。
    pub page_commits: u64,
}

/// 原子遥测计数器，供各域无锁更新并导出快照。
#[derive(Debug, Default)]
pub struct AtomicDomainStats {
    reserved_bytes: AtomicUsize,
    committed_bytes: AtomicUsize,
    live_bytes: AtomicUsize,
    pool_committed_bytes: AtomicUsize,
    grace_pending_bytes: AtomicUsize,
    decommitted_bytes: AtomicUsize,
    scavenge_decommits: AtomicU64,
    scavenge_reclaimed_bytes: AtomicU64,
    pool_reuse_hits: AtomicU64,
    page_commits: AtomicU64,
}

impl AtomicDomainStats {
    pub const fn new() -> Self {
        Self {
            reserved_bytes: AtomicUsize::new(0),
            committed_bytes: AtomicUsize::new(0),
            live_bytes: AtomicUsize::new(0),
            pool_committed_bytes: AtomicUsize::new(0),
            grace_pending_bytes: AtomicUsize::new(0),
            decommitted_bytes: AtomicUsize::new(0),
            scavenge_decommits: AtomicU64::new(0),
            scavenge_reclaimed_bytes: AtomicU64::new(0),
            pool_reuse_hits: AtomicU64::new(0),
            page_commits: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn add_reserved(&self, bytes: usize) {
        self.reserved_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn sub_reserved(&self, bytes: usize) {
        self.reserved_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_committed(&self, bytes: usize) {
        self.committed_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.page_commits.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn sub_committed(&self, bytes: usize) {
        self.committed_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_live(&self, bytes: usize) {
        self.live_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn sub_live(&self, bytes: usize) {
        self.live_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_pool_committed(&self, bytes: usize) {
        self.pool_committed_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn sub_pool_committed(&self, bytes: usize) {
        self.pool_committed_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_grace_pending(&self, bytes: usize) {
        self.grace_pending_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn sub_grace_pending(&self, bytes: usize) {
        self.grace_pending_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_decommitted(&self, bytes: usize) {
        self.decommitted_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn sub_decommitted(&self, bytes: usize) {
        self.decommitted_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_scavenge(&self, bytes: usize) {
        self.scavenge_decommits.fetch_add(1, Ordering::Relaxed);
        self.scavenge_reclaimed_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_pool_reuse(&self) {
        self.pool_reuse_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> DomainStats {
        DomainStats {
            reserved_bytes: self.reserved_bytes.load(Ordering::Relaxed),
            committed_bytes: self.committed_bytes.load(Ordering::Relaxed),
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
            pool_committed_bytes: self.pool_committed_bytes.load(Ordering::Relaxed),
            grace_pending_bytes: self.grace_pending_bytes.load(Ordering::Relaxed),
            decommitted_bytes: self.decommitted_bytes.load(Ordering::Relaxed),
            scavenge_decommits: self.scavenge_decommits.load(Ordering::Relaxed),
            scavenge_reclaimed_bytes: self.scavenge_reclaimed_bytes.load(Ordering::Relaxed),
            pool_reuse_hits: self.pool_reuse_hits.load(Ordering::Relaxed),
            page_commits: self.page_commits.load(Ordering::Relaxed),
        }
    }
}

/// 域 4（`AssetHeap`）按资产语义分类的活跃字节细分快照。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssetClassStats {
    /// 磁盘字体文件字节（TTF/OTF/TTC）。
    pub font_file_bytes: usize,
    /// 派生字体字节（WOFF/WOFF2 解包、原生拷贝内存字体）。
    pub font_derived_bytes: usize,
    /// 图片编码流（PNG/JPEG/SVG/XPM/XBM 等压缩或原始字节）。
    pub image_encoded_bytes: usize,
    /// 解码后图片像素缓冲（RGBA / Pixmap / 动画帧）。
    pub image_decoded_bytes: usize,
    /// 小型 UI 位图、Fringe 位图、COLR 光栅与 CPU 字形位图。
    pub ui_and_glyph_bitmap_bytes: usize,
    /// 当前滞留在大对象热复用桶中等待零 syscall 复用的已提交字节数。
    pub hot_cache_bytes: usize,
    /// 大对象热桶复用命中次数。
    pub hot_cache_hits: u64,
    /// 因触及硬内存配额而被拦截的分配次数。
    pub quota_rejections: u64,
}

impl AssetClassStats {
    /// 所有资产类别活跃字节之和。
    pub const fn total_live_bytes(self) -> usize {
        self.font_file_bytes
            + self.font_derived_bytes
            + self.image_encoded_bytes
            + self.image_decoded_bytes
            + self.ui_and_glyph_bitmap_bytes
    }
}

/// 全局四域汇总遥测快照。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VallocTelemetry {
    pub gc_domain: DomainStats,
    pub aux_domain: DomainStats,
    pub jit_domain: DomainStats,
    pub asset_domain: DomainStats,
    pub asset_classes: AssetClassStats,
}
