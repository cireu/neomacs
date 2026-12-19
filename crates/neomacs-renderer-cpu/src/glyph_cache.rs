//! 零 GPU 依赖的纯 CPU 字形光栅化缓存（复用 `cosmic-text` + `swash`）。
//!
//! 特点：
//! - 复用系统字体库与回退链，真实渲染中英文、粗体、斜体与彩色 Emoji；
//! - 输出紧凑单通道 Alpha8 或彩色 RGBA8 位图，配合 `simd_ops::blend_*_simd` 高速合成；
//! - 帧末自动按 `last_used_frame` LRU 清扫，防止长会话内存膨胀。

use cosmic_text::{
    Attrs, Buffer, Family, FontSystem, Metrics, Shaping, Style, SwashCache, SwashContent, Weight,
};
use neomacs_display_protocol::face::{Face, FaceAttributes};
use neomacs_display_protocol::types::FaceId;
use neovm_valloc::{AssetBytes, AssetHeap, AssetMemoryClass};
use rustc_hash::FxHashMap;
use std::ops::Deref;
use std::sync::Arc;

/// 托管于 `neovm-valloc` 域 4 `AssetHeap::UiAndGlyphBitmap` 或零拷贝接管第三方光栅化器 `Vec<u8>` 的字形位图。
#[derive(Clone)]
pub enum CpuBitmapBytes {
    Asset(Arc<AssetBytes>),
    Owned(Arc<Vec<u8>>),
}

impl CpuBitmapBytes {
    /// 零拷贝接管 `swash` 等底层库已分配的 `Vec<u8>`（避免重复拷贝）。
    #[must_use]
    pub fn from_owned_vec(bytes: Vec<u8>) -> Self {
        Self::Owned(Arc::new(bytes))
    }

    /// 封装已直接写入域 4 `AssetHeap` 的 `AssetBytes`。
    #[must_use]
    pub fn from_asset(bytes: AssetBytes) -> Self {
        Self::Asset(Arc::new(bytes))
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Asset(bytes) => bytes.as_slice(),
            Self::Owned(bytes) => bytes.as_slice(),
        }
    }

    #[inline]
    #[must_use]
    pub fn is_asset_heap_backed(&self) -> bool {
        matches!(self, Self::Asset(_))
    }
}

impl Deref for CpuBitmapBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for CpuBitmapBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::fmt::Debug for CpuBitmapBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuBitmapBytes")
            .field("len", &self.as_slice().len())
            .field("asset_heap", &self.is_asset_heap_backed())
            .finish()
    }
}

#[derive(Clone, Debug)]
pub struct CpuGlyphBitmap {
    pub width: u32,
    pub height: u32,
    /// 相对字形原点的物理像素 X 偏移。
    pub left: i32,
    /// 相对基线的物理像素向上偏移（正值表示位于基线之上）。
    pub top: i32,
    /// 是否为彩色 RGBA8（Emoji/COLR）；`false` 时为单通道 Alpha8 掩码。
    pub is_color: bool,
    pub data: CpuBitmapBytes,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CpuGlyphKey {
    text: Arc<str>,
    family: Arc<str>,
    weight: u16,
    italic: bool,
    font_size_bits: u32,
    scale_bits: u32,
    face_id: FaceId,
}

struct CachedCpuGlyph {
    bitmap: Option<Arc<CpuGlyphBitmap>>,
    last_used_frame: u64,
}

/// 纯 CPU 字形光栅化缓存器。
pub struct CpuGlyphCache {
    /// 延迟初始化的字体系统：构造时不触发全系统字体目录扫描，
    /// 首次实际光栅化字形时通过 `neomacs_font_materializer::reset_system_font_system` 按平台策略加载。
    font_system: Option<FontSystem>,
    swash_cache: SwashCache,
    entries: FxHashMap<CpuGlyphKey, CachedCpuGlyph>,
    single_char_cache: FxHashMap<char, Arc<str>>,
    pub hits: u64,
    pub misses: u64,
}

impl Default for CpuGlyphCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuGlyphCache {
    pub fn new() -> Self {
        Self {
            font_system: None,
            swash_cache: SwashCache::new(),
            entries: FxHashMap::default(),
            single_char_cache: FxHashMap::default(),
            hits: 0,
            misses: 0,
        }
    }

    fn ensure_font_system(&mut self) -> &mut FontSystem {
        self.font_system.get_or_insert_with(|| {
            let mut system =
                FontSystem::new_with_locale_and_db("en-US".to_owned(), cosmic_text::fontdb::Database::new());
            neomacs_font_materializer::reset_system_font_system(&mut system);
            system
        })
    }

    pub fn sweep_stale(&mut self, current_frame: u64, max_idle_frames: u64) {
        let before = self.entries.len();
        self.entries
            .retain(|_, v| current_frame.saturating_sub(v.last_used_frame) <= max_idle_frames);
        if self.entries.len() < before {
            let _ = AssetHeap::global().scavenge_idle();
        }
    }

    /// 非临界内存压力释放：清扫冷字形并触发 `AssetHeap` 空闲回收。
    pub fn release_noncritical(&mut self, current_frame: u64) {
        self.sweep_stale(current_frame, 30);
        let _ = AssetHeap::global().scavenge_idle();
    }

    /// 临界内存压力释放：清空全部 CPU 字形位图缓存并激进回收物理页。
    pub fn release_critical(&mut self) {
        self.entries.clear();
        let _ = AssetHeap::global().scavenge_aggressive();
    }

    /// 光栅化单字或组合字符簇，返回缓存的不可变位图。
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_rasterize(
        &mut self,
        ch: char,
        composed: Option<&str>,
        face_id: FaceId,
        face: Option<&Face>,
        font_size: f32,
        scale_factor: f32,
        frame_seq: u64,
    ) -> Option<Arc<CpuGlyphBitmap>> {
        if composed.is_none() && (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            return None;
        }
        let text: Arc<str> = if let Some(c) = composed {
            Arc::from(c)
        } else {
            Arc::clone(
                self.single_char_cache
                    .entry(ch)
                    .or_insert_with(|| Arc::from(ch.to_string())),
            )
        };
        let family: Arc<str> = face
            .map(|f| Arc::clone(&f.font_family))
            .unwrap_or_else(|| Arc::from("monospace"));
        let weight = face.map(|f| f.font_weight).unwrap_or(400);
        let italic = face
            .map(|f| f.attributes.contains(FaceAttributes::ITALIC))
            .unwrap_or(false);
        let eff_size = if font_size > 1.0 {
            font_size
        } else {
            face.map(|f| f.font_size).filter(|&s| s > 1.0).unwrap_or(14.0)
        };
        let sf = scale_factor.clamp(0.5, 8.0);

        let key = CpuGlyphKey {
            text: Arc::clone(&text),
            family: Arc::clone(&family),
            weight,
            italic,
            font_size_bits: eff_size.to_bits(),
            scale_bits: sf.to_bits(),
            face_id,
        };

        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_frame = frame_seq;
            self.hits += 1;
            return entry.bitmap.clone();
        }

        self.misses += 1;
        let bmp = self.rasterize_uncached(&text, &family, weight, italic, eff_size, sf);
        let arc = bmp.map(Arc::new);
        self.entries.insert(
            key,
            CachedCpuGlyph {
                bitmap: arc.clone(),
                last_used_frame: frame_seq,
            },
        );
        arc
    }

    fn rasterize_uncached(
        &mut self,
        text: &str,
        family: &str,
        weight: u16,
        italic: bool,
        font_size: f32,
        scale_factor: f32,
    ) -> Option<CpuGlyphBitmap> {
        let _ = self.ensure_font_system();
        let font_system = self.font_system.as_mut()?;
        if font_system.db().faces().next().is_none() {
            return None;
        }
        let fam = match family.to_ascii_lowercase().as_str() {
            "" | "monospace" | "mono" => Family::Monospace,
            "sans-serif" | "sans" => Family::SansSerif,
            "serif" => Family::Serif,
            _ => Family::Name(family),
        };
        let attrs = Attrs::new()
            .family(fam)
            .weight(Weight(weight))
            .style(if italic { Style::Italic } else { Style::Normal });

        let metrics = Metrics::new(font_size, (font_size * 1.3).max(font_size + 1.0));
        let mut buffer = Buffer::new(font_system, metrics);
        buffer.set_size(font_system, None, None);
        buffer.set_text(font_system, text, &attrs, Shaping::Advanced, None);
        buffer.shape_until_scroll(font_system, false);

        for run in buffer.layout_runs() {
            for glyph in run.glyphs.iter() {
                let physical = glyph.physical((0.0, 0.0), scale_factor);
                let Some(img) = self
                    .swash_cache
                    .get_image_uncached(font_system, physical.cache_key)
                else {
                    continue;
                };
                if img.placement.width == 0 || img.placement.height == 0 {
                    continue;
                }
                let (is_color, data) = match img.content {
                    // `swash_cache` 内部已分配 `img.data: Vec<u8>`，零拷贝接管而非再复制一份。
                    SwashContent::Mask => (false, CpuBitmapBytes::from_owned_vec(img.data)),
                    SwashContent::Color => (true, CpuBitmapBytes::from_owned_vec(img.data)),
                    SwashContent::SubpixelMask => {
                        // 回落为清晰灰度覆盖率：直接原地写入域 4 AssetHeap::UiAndGlyphBitmap，单次分配零拷贝。
                        let pixel_count = (img.placement.width * img.placement.height) as usize;
                        let bitmap = match AssetHeap::global_arc()
                            .alloc_bytes_mut(pixel_count, AssetMemoryClass::UiAndGlyphBitmap)
                        {
                            Ok(mut buf) => {
                                for (dst, rgb) in
                                    buf.as_mut_slice().iter_mut().zip(img.data.chunks_exact(4))
                                {
                                    *dst = ((rgb[0] as u16 + rgb[1] as u16 + rgb[2] as u16) / 3)
                                        as u8;
                                }
                                CpuBitmapBytes::from_asset(buf.freeze())
                            }
                            Err(_) => {
                                let mut gray = Vec::with_capacity(pixel_count);
                                for rgb in img.data.chunks_exact(4) {
                                    gray.push(
                                        ((rgb[0] as u16 + rgb[1] as u16 + rgb[2] as u16) / 3) as u8,
                                    );
                                }
                                CpuBitmapBytes::from_owned_vec(gray)
                            }
                        };
                        (false, bitmap)
                    }
                };
                return Some(CpuGlyphBitmap {
                    width: img.placement.width,
                    height: img.placement.height,
                    left: img.placement.left + physical.x,
                    top: img.placement.top,
                    is_color,
                    data,
                });
            }
        }
        None
    }
}
