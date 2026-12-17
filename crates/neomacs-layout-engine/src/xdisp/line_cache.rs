//! 两级内容寻址排版缓存：整行两帧乒乓 [`LineLayoutCache`]（`< 256B`）与 Safe-to-Break 分段 [`RunCache`]（`>= 256B`）。
//!
//! 设计要点：
//! 1. **严格守住 GNU 宽度语义**：显式区分 [`GlyphWidthKind::OrdinaryChar`]（未塑形单字符独立推进）
//!    与 [`GlyphWidthKind::ShapedSpan`]（HarfBuzz 连字/复杂脚本整段推进），缓存命中时不扭曲光标列位；
//! 2. **两帧乒乓零 LRU 抖动**：普通行（`< 256B`）采用 `current_frame` / `prev_frame` 两表互换，
//!    每帧开始 `O(1)` 轮转，热行零淘汰税、冷行两帧自然回收；
//! 3. **Safe-to-Break 超长行分段**：单行 `>= 256B`（如压缩 JSON / 巨型日志）自动按空白、标点或
//!    256B 边界切成独立可塑形段写入 [`RunCache`]，修改 100 KB 单行中的 1 字符仅重排 1 段（`< 256B`）。

use rustc_hash::{FxHashMap, FxHasher};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// 整行缓存与超长行分段缓存的切换阈值（256 字节）。
pub const LONG_LINE_SPLIT_THRESHOLD: usize = 256;
/// 整行缓存单代条目上限（防极端快速滚屏无界膨胀）。
const LINE_CACHE_MAX_ENTRIES: usize = 4096;
/// 超长行分段缓存单代条目上限。
const RUN_CACHE_MAX_ENTRIES: usize = 2048;

/// 显式区分 GNU 单字符宽度推进与塑形片段宽度推进。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GlyphWidthKind {
    /// 未塑形普通字符：逐字符独立推进，光标可在任意字符间落点。
    OrdinaryChar,
    /// 连字 / 复杂脚本塑形段：按塑形簇宽度推进。
    ShapedSpan,
}

/// 单段可缓存字形度量项。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CachedGlyphAdvance {
    pub ch: char,
    pub byte_len: u8,
    pub width_px: f32,
    pub width_kind: GlyphWidthKind,
}

/// 缓存命中返回的整行（或单段）不可变测量结果。
#[derive(Clone, Debug)]
pub struct CachedLineMetrics {
    pub total_width_px: f32,
    pub height_px: f32,
    pub ascent_px: f32,
    pub descent_px: f32,
    pub visual_row_count: u32,
    pub advances: Vec<CachedGlyphAdvance>,
}

/// 整行缓存查找键（哈希指纹 + 字节长度 + 精确内容防碰撞校验）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LineCacheKey {
    pub font_epoch: u64,
    pub wrap_width_px_bits: u32,
    pub wrap_mode: u8,
    pub tab_width: u16,
    pub style_fingerprint: u64,
    pub content_hash: u64,
    pub byte_len: u16,
}

impl LineCacheKey {
    #[inline]
    pub fn compute(
        font_epoch: u64,
        wrap_width_px: f32,
        wrap_mode: u8,
        tab_width: u16,
        style_fingerprint: u64,
        bytes: &[u8],
    ) -> Self {
        let mut h = FxHasher::default();
        bytes.hash(&mut h);
        Self {
            font_epoch,
            wrap_width_px_bits: wrap_width_px.to_bits(),
            wrap_mode,
            tab_width,
            style_fingerprint,
            content_hash: h.finish(),
            byte_len: bytes.len().min(u16::MAX as usize) as u16,
        }
    }
}

struct LineCacheEntry {
    bytes: Box<[u8]>,
    metrics: Arc<CachedLineMetrics>,
}

/// 缓存命中统计（供单测与性能遥测核验）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub frame_flips: u64,
}

/// 第一级：普通行（`< 256B`）两帧乒乓整行缓存。
#[derive(Default)]
pub struct LineLayoutCache {
    current: FxHashMap<LineCacheKey, LineCacheEntry>,
    previous: FxHashMap<LineCacheKey, LineCacheEntry>,
    stats: CacheStats,
}

impl LineLayoutCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.current.len() + self.previous.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.current.is_empty() && self.previous.is_empty()
    }

    /// 帧切换：$O(1)$ 将当前代降为上一代并清空旧上一代，冷行两帧自动回收。
    pub fn begin_frame(&mut self) {
        self.previous = std::mem::take(&mut self.current);
        self.stats.frame_flips += 1;
    }

    /// 按键 + 精确字节内容查表；若在上一代命中则原地提升至当前代。
    pub fn get_or_insert_with(
        &mut self,
        key: LineCacheKey,
        bytes: &[u8],
        build: impl FnOnce() -> CachedLineMetrics,
    ) -> Arc<CachedLineMetrics> {
        if let Some(entry) = self.current.get(&key)
            && entry.bytes.as_ref() == bytes
        {
            self.stats.hits += 1;
            return Arc::clone(&entry.metrics);
        }
        if let Some(entry) = self.previous.remove(&key)
            && entry.bytes.as_ref() == bytes
        {
            let metrics = Arc::clone(&entry.metrics);
            if self.current.len() < LINE_CACHE_MAX_ENTRIES {
                self.current.insert(key, entry);
            }
            self.stats.hits += 1;
            return metrics;
        }
        self.stats.misses += 1;
        let metrics = Arc::new(build());
        if self.current.len() >= LINE_CACHE_MAX_ENTRIES {
            self.begin_frame();
        }
        self.current.insert(
            key,
            LineCacheEntry {
                bytes: bytes.into(),
                metrics: Arc::clone(&metrics),
            },
        );
        metrics
    }
}

/// Safe-to-Break 切分后的单段缓存键（用于 `>= 256B` 超长行局部复用）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RunCacheKey {
    pub font_epoch: u64,
    pub style_fingerprint: u64,
    pub content_hash: u64,
    pub byte_len: u16,
}

impl RunCacheKey {
    #[inline]
    pub fn compute(font_epoch: u64, style_fingerprint: u64, segment: &[u8]) -> Self {
        let mut h = FxHasher::default();
        segment.hash(&mut h);
        Self {
            font_epoch,
            style_fingerprint,
            content_hash: h.finish(),
            byte_len: segment.len().min(u16::MAX as usize) as u16,
        }
    }
}

/// 第二级：超长行（`>= 256B`）Safe-to-Break 代际分段缓存。
#[derive(Default)]
pub struct RunCache {
    current: FxHashMap<RunCacheKey, LineCacheEntry>,
    previous: FxHashMap<RunCacheKey, LineCacheEntry>,
    stats: CacheStats,
}

impl RunCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    pub fn begin_frame(&mut self) {
        self.previous = std::mem::take(&mut self.current);
        self.stats.frame_flips += 1;
    }

    /// 将超长行按安全塑形边界（ASCII 空白/标点优先，最长不超过 `LONG_LINE_SPLIT_THRESHOLD` 且对齐 UTF-8 边界）
    /// 切分为互不干扰的段列表。
    pub fn split_safe_to_break(line: &[u8]) -> Vec<&[u8]> {
        if line.is_empty() {
            return Vec::new();
        }
        let mut segments = Vec::with_capacity(line.len().div_ceil(LONG_LINE_SPLIT_THRESHOLD));
        let mut start = 0usize;
        while start < line.len() {
            let remaining = line.len() - start;
            if remaining <= LONG_LINE_SPLIT_THRESHOLD {
                segments.push(&line[start..]);
                break;
            }
            let max_end = start + LONG_LINE_SPLIT_THRESHOLD;
            // 在后半段优先寻找 ASCII 空白或分隔标点作为 Safe-to-Break 边界
            let search_floor = start + LONG_LINE_SPLIT_THRESHOLD / 2;
            let mut split_at = None;
            for idx in (search_floor..max_end).rev() {
                let b = line[idx];
                if matches!(b, b' ' | b'\t' | b',' | b';' | b':' | b')' | b']' | b'}') {
                    split_at = Some(idx + 1);
                    break;
                }
            }
            let end = split_at.unwrap_or_else(|| {
                // 退回到合法 UTF-8 前导字节边界，绝不切碎多字节字符
                let mut e = max_end;
                while e > start && (line[e] & 0xC0) == 0x80 {
                    e -= 1;
                }
                if e == start { max_end } else { e }
            });
            segments.push(&line[start..end]);
            start = end;
        }
        segments
    }

    /// 查取或构建单个 Safe-to-Break 分段的度量缓存。
    pub fn get_or_insert_segment(
        &mut self,
        font_epoch: u64,
        style_fingerprint: u64,
        segment: &[u8],
        build: impl FnOnce() -> CachedLineMetrics,
    ) -> Arc<CachedLineMetrics> {
        let key = RunCacheKey::compute(font_epoch, style_fingerprint, segment);
        if let Some(entry) = self.current.get(&key)
            && entry.bytes.as_ref() == segment
        {
            self.stats.hits += 1;
            return Arc::clone(&entry.metrics);
        }
        if let Some(entry) = self.previous.remove(&key)
            && entry.bytes.as_ref() == segment
        {
            let metrics = Arc::clone(&entry.metrics);
            if self.current.len() < RUN_CACHE_MAX_ENTRIES {
                self.current.insert(key, entry);
            }
            self.stats.hits += 1;
            return metrics;
        }
        self.stats.misses += 1;
        let metrics = Arc::new(build());
        if self.current.len() >= RUN_CACHE_MAX_ENTRIES {
            self.begin_frame();
        }
        self.current.insert(
            key,
            LineCacheEntry {
                bytes: segment.into(),
                metrics: Arc::clone(&metrics),
            },
        );
        metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_metrics(seg: &[u8]) -> CachedLineMetrics {
        let advances: Vec<CachedGlyphAdvance> = seg
            .iter()
            .map(|&b| CachedGlyphAdvance {
                ch: b as char,
                byte_len: 1,
                width_px: 8.0,
                width_kind: GlyphWidthKind::OrdinaryChar,
            })
            .collect();
        CachedLineMetrics {
            total_width_px: (seg.len() as f32) * 8.0,
            height_px: 16.0,
            ascent_px: 12.0,
            descent_px: 4.0,
            visual_row_count: 1,
            advances,
        }
    }

    #[test]
    fn line_layout_cache_two_frame_ping_pong_promotes_hot_and_evicts_cold() {
        let mut cache = LineLayoutCache::new();
        let k_hot = LineCacheKey::compute(1, 640.0, 0, 8, 42, b"hot line");
        let k_cold = LineCacheKey::compute(1, 640.0, 0, 8, 42, b"cold line");

        let _ = cache.get_or_insert_with(k_hot.clone(), b"hot line", || dummy_metrics(b"hot line"));
        let _ = cache.get_or_insert_with(k_cold.clone(), b"cold line", || dummy_metrics(b"cold line"));
        assert_eq!(cache.stats().misses, 2);

        // 切帧 1：访问 hot 将其从 previous 提升回 current，不访问 cold
        cache.begin_frame();
        let hit = cache.get_or_insert_with(k_hot.clone(), b"hot line", || panic!("must hit"));
        assert_eq!(hit.total_width_px, 64.0);
        assert_eq!(cache.stats().hits, 1);

        // 切帧 2：cold 自然被淘汰，hot 依然留在 previous 可命中
        cache.begin_frame();
        let _ = cache.get_or_insert_with(k_hot.clone(), b"hot line", || panic!("hot must survive"));
        assert_eq!(cache.stats().hits, 2);
        let _ = cache.get_or_insert_with(k_cold, b"cold line", || dummy_metrics(b"cold line"));
        assert_eq!(cache.stats().misses, 3);
    }

    #[test]
    fn run_cache_safe_to_break_reuses_untouched_segments_in_huge_line() {
        let mut run_cache = RunCache::new();
        let mut line = String::new();
        for i in 0..40 {
            line.push_str(&format!("\"key_{i:02}\": \"value_{i:02}\", "));
        }
        assert!(line.len() > 800);

        let segs1 = RunCache::split_safe_to_break(line.as_bytes());
        assert!(segs1.len() >= 4);
        for seg in &segs1 {
            let _ = run_cache.get_or_insert_segment(1, 7, seg, || dummy_metrics(seg));
        }
        let initial_misses = run_cache.stats().misses;
        assert_eq!(initial_misses as usize, segs1.len());

        // 仅修改超长行开头的 1 个字节：其余段应 100% 命中 RunCache！
        let mut edited = line.into_bytes();
        edited[2] = b'X';
        let segs2 = RunCache::split_safe_to_break(&edited);
        for seg in &segs2 {
            let _ = run_cache.get_or_insert_segment(1, 7, seg, || dummy_metrics(seg));
        }
        assert_eq!(
            run_cache.stats().misses,
            initial_misses + 1,
            "editing 1 char in a long line must only miss 1 Safe-to-Break segment"
        );
        assert!(run_cache.stats().hits as usize >= segs2.len() - 1);
    }
}
