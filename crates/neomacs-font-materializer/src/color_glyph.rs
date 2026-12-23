//! Color glyph rasterization for faces fontdb materializes but Swash cannot
//! paint.
//!
//! Swash's color-outline source only understands COLR version 0's layer
//! records.  A version 1 face keeps its paints in `BaseGlyphList`, and its
//! emoji glyphs usually have empty `glyf` outlines, so a COLRv1 font draws
//! *nothing*: not the color layers, not a monochrome fallback.  This module
//! traverses the paint graph with ttf-parser and rasterizes it with tiny-skia,
//! producing the placement and pixel conventions the Swash-backed path
//! produces, so callers cannot tell the two apart.  `SVG ` table documents —
//! the other source Swash never paints — render through usvg and resvg with
//! the same conventions.
//!
//! The face cache belongs to the caller: rasterization is asked per glyph, and
//! the table directory of a face is read once per asset, not once per glyph.

mod colr;
mod svg;

use crate::asset_manager::{FontAssetManager, FontFaceRecord};
use crate::fontdb::FontDbSourceError;
use crate::raster_sources::{ColorGlyphSource, SfntFaceRasterSources};
use neomacs_display_protocol::font::FontOutlineAsset;
use quick_cache::unsync::{Cache as UnsyncCache, DefaultLifecycle};
use quick_cache::UnitWeighter;
use rustc_hash::FxBuildHasher;
use std::path::Path;
use std::sync::Arc;

/// 彩色字形光栅器保留的最大活跃 face 上限，防止长期强引用大型彩色字体（如 Emoji TTF）
/// 阻碍 `FontAssetManager::release_critical()` 回收底层 `AssetHeap` 字节。
const COLOR_GLYPH_FACE_CACHE_CAP: usize = 64;

/// A rasterized color glyph, positioned relative to the pen origin.
///
/// `left`/`top` follow the same convention Swash's placement uses: `left` is
/// the horizontal offset from the pen to the bitmap's left column, and `top`
/// is the offset from the baseline to the bitmap's top row, positive upwards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColorGlyphRaster {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
    /// Straight-alpha sRGB RGBA, row-major, `width * height * 4` bytes.
    pub rgba: Vec<u8>,
    /// The source that painted it, for tracing and tests.
    pub source: ColorGlyphSource,
}

/// Variation axis tag, as OpenType spells it.
pub use ttf_parser::Tag;

/// Everything one glyph rasterization depends on.
#[derive(Clone, Copy, Debug)]
pub struct ColorGlyphRequest<'a> {
    pub glyph_id: u16,
    /// Device pixels, including the device scale factor.
    pub px_size: f32,
    /// CPAL palette index.
    pub palette: u16,
    /// Text foreground; palette index `0xFFFF` resolves to it.
    pub foreground: [u8; 4],
    /// Sub-pixel bin offsets in device pixels.
    pub offset: (f32, f32),
    /// Variable-font settings as (axis tag, user value).
    pub variations: &'a [(Tag, f32)],
}

impl Default for ColorGlyphRequest<'_> {
    fn default() -> Self {
        Self {
            glyph_id: 0,
            px_size: 16.0,
            palette: 0,
            foreground: [0, 0, 0, 255],
            offset: (0.0, 0.0),
            variations: &[],
        }
    }
}

/// Source failures and failures to execute a claimed per-glyph paint source.
/// Successful no-ink painting is represented by `Some`, independently of size.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ColorGlyphError {
    #[error("invalid color glyph request for glyph {glyph_id}")]
    InvalidRequest { glyph_id: u16 },
    #[error("failed painting glyph {glyph_id} from {paint_source:?}: {reason:?}")]
    Paint {
        glyph_id: u16,
        paint_source: ColorGlyphSource,
        reason: ColorPaintFailure,
    },
    #[error("failed reading color font source {path}: {reason}")]
    Read { path: String, reason: String },
    #[error("color font source {path} has no face at index {face_index}")]
    MissingFace { path: String, face_index: u32 },
}

/// Why a claimed paint source could not be executed. Known specification
/// no-paint cases are successful empty rasters, rather than these failures.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColorPaintFailure {
    Malformed,
    Unsupported,
    ResourceLimit,
    InvalidBounds,
}

/// Inspect available backing bytes without opening a durable path. `Some(false)`
/// certifies that this glyph has no layered COLR/SVG record, even if other
/// glyphs in the face do. `None` means the bytes could not establish a claim,
/// including optional color tables that the parser could not interpret.
pub fn layered_color_glyph_claim(data: &[u8], face_index: u32, glyph_id: u16) -> Option<bool> {
    let face = ttf_parser::Face::parse(data, face_index).ok()?;
    // Face parsing tolerates broken optional tables. COLR also needs a valid
    // CPAL table, so a missing parsed COLR cannot certify record absence when
    // the raw table exists.
    let raw = face.raw_face();
    if (raw.table(ttf_parser::Tag::from_bytes(b"COLR")).is_some() && face.tables().colr.is_none())
        || (raw.table(ttf_parser::Tag::from_bytes(b"SVG ")).is_some()
            && face.tables().svg.is_none())
    {
        return None;
    }
    let glyph = ttf_parser::GlyphId(glyph_id);
    Some(face.is_color_glyph(glyph) || face.glyph_svg_image(glyph).is_some())
}

impl ColorGlyphRaster {
    fn empty(source: ColorGlyphSource) -> Self {
        Self {
            left: 0,
            top: 0,
            width: 0,
            height: 0,
            rgba: Vec::new(),
            source,
        }
    }
}

/// Key for one exact source face, mirroring the identity the display side
/// uses for pinning: durable path or verified memory payload, plus face index.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum ColorFaceKey {
    File { path: String, face_index: u32 },
    Memory { key: String, face_index: u32 },
}

impl ColorFaceKey {
    fn from_asset(asset: &FontOutlineAsset) -> Self {
        match asset {
            FontOutlineAsset::File(asset) => Self::File {
                path: asset.path().to_owned(),
                face_index: asset.face_index(),
            },
            FontOutlineAsset::Memory(asset) => Self::Memory {
                key: asset.key().to_owned(),
                face_index: asset.face_index(),
            },
        }
    }
}

/// 基于 `FontAssetManager` 托管的不可变 face 记录，零拷贝复用 `AssetHeap` 字节。
#[derive(Clone, Debug)]
struct ColorFaceBytes {
    record: Arc<FontFaceRecord>,
    sources: SfntFaceRasterSources,
}

impl ColorFaceBytes {
    fn face(&self) -> Option<ttf_parser::Face<'_>> {
        self.record.ttf_face()
    }
}

/// Rasterizes color glyphs for exact source faces.
///
/// One instance is owned by whichever component rasterizes glyphs; it holds
/// bounded per-face bytes so a glyph never re-reads a font file while capping
/// strong `FontFaceRecord` retention.
pub struct ColorGlyphRasterizer {
    /// Retain no-source answers and failures separately. Neither requires a
    /// repeated file read, and an opening error can never become no-source.
    faces: UnsyncCache<
        ColorFaceKey,
        Result<Option<ColorFaceBytes>, ColorGlyphError>,
        UnitWeighter,
        FxBuildHasher,
        DefaultLifecycle<ColorFaceKey, Result<Option<ColorFaceBytes>, ColorGlyphError>>,
    >,
}

impl std::fmt::Debug for ColorGlyphRasterizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColorGlyphRasterizer")
            .field("cached_faces", &self.faces.len())
            .finish()
    }
}

impl Default for ColorGlyphRasterizer {
    fn default() -> Self {
        Self {
            faces: UnsyncCache::with(
                COLOR_GLYPH_FACE_CACHE_CAP as u64,
                UnitWeighter,
                FxBuildHasher::default(),
                DefaultLifecycle::default(),
            ),
        }
    }
}

impl ColorGlyphRasterizer {
    /// An empty rasterizer; faces are opened and classified on demand.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop every cached face.  Called at font-generation boundaries, where a
    /// path may now resolve to different bytes.
    pub fn clear(&mut self) {
        self.faces.clear();
    }

    /// 非临界内存压力回调：将强持有的彩色字体 face 缓存裁半，释放冷 Emoji/彩色字体引用。
    pub fn release_noncritical(&mut self) {
        let target = self.faces.len() / 2;
        if target == 0 {
            self.faces.clear();
        } else {
            self.faces.set_capacity(target as u64);
            self.faces.set_capacity(COLOR_GLYPH_FACE_CACHE_CAP as u64);
        }
    }

    /// Whether `asset` carries a color source this rasterizer can paint.
    ///
    /// Opens and classifies the face once; the answer then rides the face
    /// cache, so a caller that must decide something per face (such as
    /// whether a glyph's raster can depend on the text foreground) pays for
    /// the table walk only once.
    pub fn has_color_sources(&mut self, asset: &FontOutlineAsset) -> bool {
        self.ensure_face(asset).ok().flatten().is_some()
    }

    /// Open, classify, and cache one exact source face.
    ///
    /// No-source results and source errors remain distinct and cached, so
    /// repeated requests neither reread files nor convert failures to absence.
    fn ensure_face(
        &mut self,
        asset: &FontOutlineAsset,
    ) -> Result<Option<&ColorFaceBytes>, ColorGlyphError> {
        let key = ColorFaceKey::from_asset(asset);
        if !self.faces.contains_key(&key) {
            let opened = Self::open_color_face(asset);
            self.faces.insert(key.clone(), opened);
        }
        match self
            .faces
            .get(&key)
            .expect("inserted face entry is resident in bounded cache")
        {
            Ok(face) => Ok(face.as_ref()),
            Err(error) => Err(error.clone()),
        }
    }

    /// Rasterize `request` from `asset`.
    ///
    /// Returns `Ok(None)` when the face carries no color source this module
    /// implements for this glyph. A claimed source that successfully paints
    /// nothing returns `Some` with an empty or transparent raster. Failures
    /// remain errors so an empty monochrome fallback cannot hide them.
    pub fn rasterize(
        &mut self,
        asset: &FontOutlineAsset,
        request: &ColorGlyphRequest<'_>,
    ) -> Result<Option<ColorGlyphRaster>, ColorGlyphError> {
        if !request.px_size.is_finite()
            || request.px_size <= 0.0
            || !request.offset.0.is_finite()
            || !request.offset.1.is_finite()
        {
            return Err(ColorGlyphError::InvalidRequest {
                glyph_id: request.glyph_id,
            });
        }
        let Some(face) = self.ensure_face(asset)? else {
            return Ok(None);
        };

        let mut failure = None;
        for source in face.sources.color_glyph_sources() {
            let painted = match source {
                ColorGlyphSource::Colr => colr::paint_colr_glyph(face, request),
                ColorGlyphSource::SvgDocuments => face
                    .face()
                    .ok_or(ColorPaintFailure::Malformed)
                    .and_then(|parsed| svg::paint_svg_glyph(&parsed, request)),
                // Embedded color strikes remain owned by the Swash chain.
                ColorGlyphSource::EmbeddedColorBitmaps => continue,
            };
            match painted {
                Ok(Some(raster)) => return Ok(Some(raster)),
                Ok(None) => {}
                Err(reason) => {
                    // A later implemented color source may still paint. If
                    // none succeeds, retain the failure instead of silently
                    // certifying a blank monochrome fallback.
                    failure.get_or_insert(ColorGlyphError::Paint {
                        glyph_id: request.glyph_id,
                        paint_source: source,
                        reason,
                    });
                }
            }
        }
        match failure {
            Some(error) => Err(error),
            None => Ok(None),
        }
    }

    fn open_color_face(
        asset: &FontOutlineAsset,
    ) -> Result<Option<ColorFaceBytes>, ColorGlyphError> {
        let manager = FontAssetManager::global();
        let (path, face_index, record) = match asset {
            FontOutlineAsset::File(file) => {
                let path = file.path().to_owned();
                let face_index = file.face_index();
                // 优先走 FontAssetManager 缓存或轻量表目录流式探测：无彩色表的非缓存字体无需整文件入堆。
                let classified = manager
                    .classify_file_face(Path::new(&path), face_index)
                    .map_err(|error| ColorGlyphError::Read {
                        path: path.clone(),
                        reason: error.to_string(),
                    })?;
                if classified
                    .is_none_or(|sources| sources.color_glyph_sources().next().is_none())
                {
                    return Ok(None);
                }
                let record = manager
                    .open_file_face(Path::new(&path), face_index)
                    .map_err(|error| map_fontdb_error_to_color(&path, face_index, error))?;
                (path, face_index, record)
            }
            FontOutlineAsset::Memory(memory) => {
                let path = memory.key().to_owned();
                let face_index = memory.face_index();
                // 内存资产可能不是有效彩色字体：若表目录无彩色表直接返回 Ok(None)，保持既有契约。
                let Some(sources) =
                    crate::raster_sources::classify_sfnt_face(memory.bytes(), face_index)
                else {
                    return Ok(None);
                };
                if sources.color_glyph_sources().next().is_none() {
                    return Ok(None);
                }
                let record = manager
                    .open_memory_face(memory)
                    .map_err(|error| map_fontdb_error_to_color(&path, face_index, error))?;
                (path, face_index, record)
            }
        };
        let sources = record.raster_sources();
        if sources.color_glyph_sources().next().is_none() {
            return Ok(None);
        }
        let face = ColorFaceBytes { record, sources };
        if face.face().is_none() {
            return Err(ColorGlyphError::MissingFace { path, face_index });
        }
        Ok(Some(face))
    }
}

fn map_fontdb_error_to_color(
    path: &str,
    face_index: u32,
    error: FontDbSourceError,
) -> ColorGlyphError {
    match error {
        FontDbSourceError::Read { path, reason } => ColorGlyphError::Read { path, reason },
        FontDbSourceError::MissingFace { path, face_index } => {
            ColorGlyphError::MissingFace { path, face_index }
        }
        _ => ColorGlyphError::MissingFace {
            path: path.to_owned(),
            face_index,
        },
    }
}

#[cfg(test)]
#[path = "color_glyph/tests/color_glyph_test.rs"]
mod tests;

#[cfg(test)]
#[path = "color_glyph/tests/support.rs"]
mod test_support;

#[cfg(test)]
#[path = "color_glyph/tests/svg_test.rs"]
mod svg_tests;

#[cfg(test)]
#[path = "color_glyph/tests/synthetic_colr_test.rs"]
mod synthetic_colr_tests;
