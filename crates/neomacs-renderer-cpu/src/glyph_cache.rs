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
use rustc_hash::FxHashMap;
use std::sync::Arc;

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
    pub data: Vec<u8>,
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
        self.entries
            .retain(|_, v| current_frame.saturating_sub(v.last_used_frame) <= max_idle_frames);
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
                    SwashContent::Mask => (false, img.data),
                    SwashContent::Color => (true, img.data),
                    SwashContent::SubpixelMask => {
                        // 回落为清晰灰度覆盖率（与 CPU 灰度 AA 契约对齐）
                        let mut gray = Vec::with_capacity((img.placement.width * img.placement.height) as usize);
                        for rgb in img.data.chunks_exact(4) {
                            let avg = ((rgb[0] as u16 + rgb[1] as u16 + rgb[2] as u16) / 3) as u8;
                            gray.push(avg);
                        }
                        (false, gray)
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
