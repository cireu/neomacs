//! 基于 `neovm-valloc` 域 4 `AssetHeap` 的进程级统一字体资产管理器。
//!
//! 职责边界：
//! - 统一收口字体文件读取、容器识别（SFNT / TTC / WOFF / WOFF2 / LegacyBitmap）、
//!   文件身份校验（Unix `dev/ino/ctime/mtime/len`；Windows `size/creation/last_write/attr`）
//!   以及派生表元数据缓存（`SfntFaceRasterSources`、原生光栅能力标志、`wght` 变体轴范围、
//!   `OtfCapability`、`PortableFontTableMetrics`、TTC PostScript 名称索引）。
//! - 字体原始字节与 WOFF/WOFF2 解码后的独立 SFNT 字节直接托管于 `neovm-valloc::AssetHeap`
//!   （`AssetMemoryClass::FontFileBytes` / `FontDerivedBytes`），通过 `Arc<AssetBytes>`
//!   零拷贝共享给 `fontdb::Source::SharedFile`、`ColorGlyphRasterizer`、`OtfCapability`、
//!   可移植度量及各平台光栅后端，彻底消除多处重复整文件读盘与 `ttf_parser::Face::parse`。
//! - 采用父子资产（`FontBlob` → `FontFaceRecord`）弱引用表 + 有界热 LRU 策略，
//!   在目录代际变更或内存压力回调时主动回收闲置热引用并触发 `AssetHeap` 回收。

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use neomacs_display_protocol::font::{FontFileAsset, FontMemoryAsset, FontOutlineAsset, FontVariationCoord};
use neovm_valloc::{AssetAllocError, AssetBytes, AssetHeap, AssetMemoryClass, AssetScavengeReport};
use parking_lot::{Mutex, RwLock};
use quick_cache::unsync::{Cache as UnsyncCache, DefaultLifecycle};
use quick_cache::UnitWeighter;
use rustc_hash::FxBuildHasher;
use weak_table::WeakValueHashMap;

use crate::fontdb::{
    FontContainer, FontDbSourceError, FontFileCache, LegacyBitmapFormat, StreamedSfntSource,
    classify_sfnt_stream,
};
use crate::raster_sources::{SfntFaceRasterSources, classify_sfnt_face};

const MAX_HOT_BLOBS: usize = 64;
const MAX_HOT_FACES: usize = 128;
const MAX_NEGATIVE_ENTRIES: usize = 256;

type HotAssetCache<T> =
    UnsyncCache<usize, Arc<T>, UnitWeighter, FxBuildHasher, DefaultLifecycle<usize, Arc<T>>>;
type WeakFaceIndex<K> = WeakValueHashMap<K, Weak<FontFaceRecord>, FxBuildHasher>;

fn new_hot_asset_cache<T>(capacity: usize) -> HotAssetCache<T> {
    UnsyncCache::with(
        capacity as u64,
        UnitWeighter,
        FxBuildHasher::default(),
        DefaultLifecycle::default(),
    )
}

fn shrink_hot_cache_half<T>(cache: &mut HotAssetCache<T>, max_capacity: usize) {
    let target = cache.len() / 2;
    if target == 0 {
        cache.clear();
    } else {
        cache.set_capacity(target as u64);
        cache.set_capacity(max_capacity as u64);
    }
}

/// OpenType 脚本中的单个 langsys：`tag == None` 表示默认 langsys。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OtfLangSys {
    pub tag: Option<String>,
    pub features: Vec<String>,
}

/// GSUB/GPOS 表中的单个脚本及其 langsys 列表（默认 langsys 在前）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OtfScript {
    pub tag: String,
    pub lang_syses: Vec<OtfLangSys>,
}

/// 字体文件的 GSUB/GPOS 能力摘要，结构严格对齐 GNU Emacs `hbfont_otf_capability`（`src/hbfont.c`）：
/// 按表内脚本顺序排列；每个脚本先列默认 langsys（`tag == None`），再按表序排列命名 langsys，
/// 跳过无 feature 的 langsys；feature tag 保留尾随空格（例如 `"MKD "`）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OtfCapability {
    pub gsub: Vec<OtfScript>,
    pub gpos: Vec<OtfScript>,
}

/// 从内存中的 SFNT/TTC 字节解析指定 `face_index` 的 OpenType GSUB/GPOS 能力。
pub fn otf_capability_from_bytes(data: &[u8], face_index: u32) -> Option<OtfCapability> {
    let face = ttf_parser::Face::parse(data, face_index).ok()?;
    Some(otf_capability_from_face(&face))
}

fn otf_capability_from_face(face: &ttf_parser::Face<'_>) -> OtfCapability {
    let tables = face.tables();
    OtfCapability {
        gsub: tables.gsub.map(otf_table_scripts).unwrap_or_default(),
        gpos: tables.gpos.map(otf_table_scripts).unwrap_or_default(),
    }
}

fn otf_table_scripts(table: ttf_parser::opentype_layout::LayoutTable<'_>) -> Vec<OtfScript> {
    // 与 GNU 保持一致：仅当表内存在至少一个 feature tag 时才上报。
    if table.features.is_empty() {
        return Vec::new();
    }
    let feature_tag = |index: u16| -> Option<String> {
        table
            .features
            .get(index)
            .map(|feature| tag_string(feature.tag))
    };
    let mut scripts = Vec::new();
    for script in table.scripts {
        let mut lang_syses = Vec::new();
        let mut push_langsys =
            |tag: Option<String>, lang: ttf_parser::opentype_layout::LanguageSystem<'_>| {
                let features: Vec<String> = lang
                    .feature_indices
                    .into_iter()
                    .filter_map(feature_tag)
                    .collect();
                if !features.is_empty() {
                    lang_syses.push(OtfLangSys { tag, features });
                }
            };
        if let Some(default) = script.default_language {
            push_langsys(None, default);
        }
        for lang in script.languages {
            push_langsys(Some(tag_string(lang.tag)), lang);
        }
        scripts.push(OtfScript {
            tag: tag_string(script.tag),
            lang_syses,
        });
    }
    scripts
}

fn tag_string(tag: ttf_parser::Tag) -> String {
    String::from_utf8_lossy(&tag.to_bytes()).into_owned()
}

/// 与像素字号无关的可移植 OpenType 表度量快照（对应 `head`/`hhea`/`cmap`/`hmtx`）。
///
/// 只需在每个 face 首次请求度量时解析一次 `ttf_parser::Face`，之后任意字号下的
/// 垂直度量与 ASCII 宽度探测均在纯算术路径完成，不再重复读盘或解析字体表。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortableFontTableMetrics {
    pub units_per_em: u16,
    pub ascender: i16,
    pub descender: i16,
    /// 可打印 ASCII `32..127` 的水平前进宽度（字体设计单位；缺失或为 0 时记为 0）。
    pub ascii_advances: [u16; 95],
}

/// 给定像素字号下由 OpenType 表推导出的可移植整数度量（字段与 `FontPxMetrics` 一一对应）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortableFontPxMetrics {
    pub pixel_size: u32,
    pub height: i32,
    pub ascent: i32,
    pub descent: i32,
    pub max_width: i32,
    pub space_width: i32,
    pub average_width: i32,
}

impl PortableFontTableMetrics {
    /// 从已解析的 `ttf_parser::Face` 提取可移植表度量快照。
    #[must_use]
    pub fn from_face(face: &ttf_parser::Face<'_>) -> Self {
        let mut ascii_advances = [0u16; 95];
        for byte in 32u8..127 {
            let glyph = face
                .glyph_index(char::from(byte))
                .unwrap_or(ttf_parser::GlyphId(0));
            ascii_advances[(byte - 32) as usize] = face.glyph_hor_advance(glyph).unwrap_or(0);
        }
        Self {
            units_per_em: face.units_per_em().max(1),
            ascender: face.ascender(),
            descender: face.descender(),
            ascii_advances,
        }
    }

    /// 从内存中的 SFNT/TTC 字节解析提取可移植表度量快照。
    #[must_use]
    pub fn from_bytes(bytes: &[u8], face_index: u32) -> Option<Self> {
        let face = ttf_parser::Face::parse(bytes, face_index).ok()?;
        Some(Self::from_face(&face))
    }

    /// 计算给定浮点 `font_size` 下的 `(ascent, descent, line_height)`。
    #[inline]
    #[must_use]
    pub fn vertical_metrics_at(&self, font_size: f32) -> (f32, f32, f32) {
        let scale = font_size / f32::from(self.units_per_em.max(1));
        let ascent = (f32::from(self.ascender) * scale).ceil().max(0.0);
        let descent = (-f32::from(self.descender) * scale).ceil().max(0.0);
        let line_height = (ascent + descent).max(1.0);
        (ascent, descent, line_height)
    }

    /// 计算给定 `font_size` 下的整数像素度量，与 `font_px_metrics_from_outline_bytes` 逐比特等价。
    #[must_use]
    pub fn px_metrics_at(&self, font_size: f32) -> Option<PortableFontPxMetrics> {
        let pixel_size = font_size.round().max(1.0) as u32;
        let units_per_em = f32::from(self.units_per_em.max(1));
        let scale = pixel_size as f32 / units_per_em;
        let ascent = (f32::from(self.ascender) * scale).ceil().max(0.0) as i32;
        let descent = (-f32::from(self.descender) * scale).ceil().max(0.0) as i32;
        let height = ascent + descent;

        let mut max_width = 0i32;
        let mut space_width = 0i32;
        let mut average_width = 0i64;
        let mut count = 0i64;
        for (offset, &advance) in self.ascii_advances.iter().enumerate() {
            if advance == 0 {
                continue;
            }
            let width = (f32::from(advance) * scale).round().max(0.0) as i32;
            if width <= 0 {
                continue;
            }
            max_width = max_width.max(width);
            if offset == 0 {
                space_width = width;
            }
            average_width += i64::from(width);
            count += 1;
        }
        if count == 0 || height <= 0 {
            return None;
        }

        Some(PortableFontPxMetrics {
            pixel_size,
            height,
            ascent,
            descent,
            max_width,
            space_width,
            average_width: (average_width / count) as i32,
        })
    }
}

/// 从内存字节按给定字号与可变轴坐标计算可移植像素度量。
pub fn portable_px_metrics_from_bytes(
    font_data: &[u8],
    face_index: u32,
    font_size: f32,
    variations: &[FontVariationCoord],
) -> Option<PortableFontPxMetrics> {
    let mut face = ttf_parser::Face::parse(font_data, face_index).ok()?;
    for variation in variations {
        let tag = variation.tag().to_be_bytes();
        let _ = face.set_variation(ttf_parser::Tag::from_bytes(&tag), variation.value());
    }
    PortableFontTableMetrics::from_face(&face).px_metrics_at(font_size)
}

/// 原生光栅化路径（DirectWrite / FreeType / CoreText）共用的表特征位图。
///
/// 在 `FontFaceRecord` 创建时计算一次，替代渲染热路径里每次对 5~7 张 OpenType 表与
/// `fvar` 的重复线性扫描。
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NativeOutlineRasterFlags {
    pub has_outline: bool,
    pub has_variations: bool,
    pub has_sbix: bool,
    pub has_cbdt: bool,
    pub has_ebdt: bool,
    pub has_colr: bool,
    pub has_svg: bool,
}

impl NativeOutlineRasterFlags {
    fn from_face(face: &ttf_parser::Face<'_>) -> Self {
        let raw = face.raw_face();
        let has_tag = |tag: &[u8; 4]| raw.table(ttf_parser::Tag::from_bytes(tag)).is_some();
        Self {
            has_outline: has_tag(b"glyf") || has_tag(b"CFF ") || has_tag(b"CFF2"),
            has_variations: face.variation_axes().len() > 0,
            has_sbix: has_tag(b"sbix"),
            has_cbdt: has_tag(b"CBDT"),
            has_ebdt: has_tag(b"EBDT"),
            has_colr: has_tag(b"COLR"),
            has_svg: has_tag(b"SVG "),
        }
    }

    /// 是否允许走 Windows DirectWrite 原生轮廓光栅路径（与 `glyph_atlas/windows.rs` 完全等价）。
    #[inline]
    #[must_use]
    pub const fn supports_dwrite_outline_raster(self) -> bool {
        self.has_outline
            && !self.has_variations
            && !(self.has_sbix || self.has_cbdt || self.has_colr || self.has_svg)
    }

    /// 是否允许走 Linux FreeType / macOS CoreGraphics 原生轮廓光栅路径
    /// （与 `glyph_atlas/{linux,macos}.rs` 完全等价）。
    #[inline]
    #[must_use]
    pub const fn supports_freetype_or_coretext_outline_raster(self) -> bool {
        !self.has_variations
            && !(self.has_sbix || self.has_cbdt || self.has_ebdt || self.has_colr || self.has_svg)
    }
}

/// 跨平台字体文件身份指纹，用于判断磁盘文件是否已被替换或修改。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FontFileIdentity {
    len: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
    #[cfg(unix)]
    changed: (i64, i64),
    #[cfg(windows)]
    created: u64,
    #[cfg(windows)]
    last_write_ticks: u64,
    #[cfg(windows)]
    file_attributes: u32,
}

impl FontFileIdentity {
    /// 获取磁盘普通文件的身份指纹；若路径不存在或非普通文件则返回 `None`。
    pub fn for_file(path: &Path) -> Option<Self> {
        #[cfg(not(any(unix, windows)))]
        {
            let _ = path;
            None
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            let metadata = std::fs::metadata(path).ok()?;
            if !metadata.is_file() {
                return None;
            }
            Some(Self {
                len: metadata.file_size(),
                modified: metadata.modified().ok()?,
                created: metadata.creation_time(),
                last_write_ticks: metadata.last_write_time(),
                file_attributes: metadata.file_attributes(),
            })
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let metadata = std::fs::metadata(path).ok()?;
            if !metadata.is_file() {
                return None;
            }
            Some(Self {
                len: metadata.len(),
                modified: metadata.modified().ok()?,
                device: metadata.dev(),
                inode: metadata.ino(),
                changed: (metadata.ctime(), metadata.ctime_nsec()),
            })
        }
    }
}

/// 字体底层只读字节承载抽象：磁盘文件与解码后 SFNT 托管于 `AssetHeap`，
/// 调用方直接传入的内存字体保持零拷贝共享。
#[derive(Clone)]
pub enum FontBytesBacking {
    /// 由 `neovm-valloc` 域 4 `AssetHeap` 托管的不可变大对象字节。
    Asset(Arc<AssetBytes>),
    /// 由外部（如 macOS CoreText 内存字体）提供的不可变内存字节。
    Memory(Arc<Vec<u8>>),
}

impl FontBytesBacking {
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Asset(bytes) => bytes.as_slice(),
            Self::Memory(bytes) => bytes.as_slice(),
        }
    }

    /// 转换为 `fontdb::Source` 可直接持有的零拷贝动态共享对象。
    #[must_use]
    pub fn as_shared_fontdb_data(&self) -> Arc<dyn AsRef<[u8]> + Send + Sync> {
        match self {
            Self::Asset(bytes) => Arc::clone(bytes) as Arc<dyn AsRef<[u8]> + Send + Sync>,
            Self::Memory(bytes) => Arc::clone(bytes) as Arc<dyn AsRef<[u8]> + Send + Sync>,
        }
    }
}

impl Deref for FontBytesBacking {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for FontBytesBacking {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::fmt::Debug for FontBytesBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Asset(bytes) => f
                .debug_struct("FontBytesBacking::Asset")
                .field("len", &bytes.len())
                .finish(),
            Self::Memory(bytes) => f
                .debug_struct("FontBytesBacking::Memory")
                .field("len", &bytes.len())
                .finish(),
        }
    }
}

/// 单个字体文件父资产（对应磁盘上一份 `.ttf`/`.otf`/`.ttc`/`.woff`/`.woff2`）。
pub struct FontBlob {
    path: PathBuf,
    file_identity: Option<FontFileIdentity>,
    raw_bytes: Arc<AssetBytes>,
    is_webfont: bool,
    is_collection: bool,
    face_count: u32,
    faces: RwLock<WeakFaceIndex<u32>>,
    postscript_index: OnceLock<HashMap<String, u32>>,
}

impl std::fmt::Debug for FontBlob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FontBlob")
            .field("path", &self.path)
            .field("len", &self.raw_bytes.len())
            .field("is_webfont", &self.is_webfont)
            .field("is_collection", &self.is_collection)
            .field("face_count", &self.face_count)
            .finish()
    }
}

impl FontBlob {
    #[inline]
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    #[must_use]
    pub fn file_identity(&self) -> Option<&FontFileIdentity> {
        self.file_identity.as_ref()
    }

    #[inline]
    #[must_use]
    pub fn raw_bytes(&self) -> &Arc<AssetBytes> {
        &self.raw_bytes
    }

    #[inline]
    #[must_use]
    pub fn is_webfont(&self) -> bool {
        self.is_webfont
    }

    #[inline]
    #[must_use]
    pub fn is_collection(&self) -> bool {
        self.is_collection
    }

    #[inline]
    #[must_use]
    pub fn face_count(&self) -> u32 {
        self.face_count
    }

    /// 查找 TTC 集合内指定 PostScript 名称对应的 `face_index`；非集合有效单 face 文件返回 `Some(0)`。
    pub fn find_face_by_postscript(&self, postscript_name: &str) -> Option<u32> {
        if self.is_webfont {
            return None;
        }
        if self.face_count <= 1 {
            ttf_parser::Face::parse(self.raw_bytes.as_slice(), 0).ok()?;
            return Some(0);
        }
        let index = self.postscript_index.get_or_init(|| {
            let mut map = HashMap::with_capacity(self.face_count as usize);
            for face_index in 0..self.face_count {
                let name = ttf_parser::Face::parse(self.raw_bytes.as_slice(), face_index)
                    .ok()
                    .and_then(|face| {
                        face.names()
                            .into_iter()
                            .find(|name| {
                                name.name_id == ttf_parser::name_id::POST_SCRIPT_NAME
                                    && name.is_unicode()
                            })
                            .and_then(|name| name.to_string())
                    });
                if let Some(name) = name {
                    map.insert(name, face_index);
                }
            }
            map
        });
        index.get(postscript_name).copied()
    }
}

/// 单个逻辑字体 face 子资产（由父 `FontBlob` 或内存资产派生，携带延迟计算的派生元数据）。
pub struct FontFaceRecord {
    /// 持有父 `FontBlob` 强引用，确保整个文件字节与父级元信息在子 face 存活期间不被提前释放。
    blob: Option<Arc<FontBlob>>,
    /// 耐久来源路径（文件型 face 为 `Some`，纯内存型 face 为 `None`）。
    source_path: Option<PathBuf>,
    /// 外部耐久选择器中的 face 索引（WOFF2 集合可能为非零值）。
    source_face_index: u32,
    /// 可直接被 `ttf-parser` / `fontdb` 解析的 SFNT 字节（WebFont 指向独立解码后的 `AssetBytes`）。
    sfnt_bytes: FontBytesBacking,
    /// `sfnt_bytes` 内部对应的 face 索引（WebFont 解码为独立 SFNT 后恒为 0）。
    sfnt_face_index: u32,
    /// 表目录分类结果（轮廓 / COLR+CPAL / 彩色位图 / 单色位图 / SVG）。
    raster_sources: SfntFaceRasterSources,
    /// 原生光栅化器所需表特征位图（DirectWrite / FreeType / CoreGraphics 共用）。
    native_raster_flags: NativeOutlineRasterFlags,
    /// 若为含 `wght` 轴的可变字体，记录其 `[min, max]` CSS 字重范围。
    weight_axis_range: Option<(u16, u16)>,
    /// 按需延迟解析的 GSUB/GPOS OpenType 能力（以 `Arc` 共享，避免热路径反复深拷贝）。
    otf_capability: OnceLock<Arc<OtfCapability>>,
    /// 按需延迟提取的可移植 OpenType 表度量快照。
    portable_metrics: OnceLock<PortableFontTableMetrics>,
}

impl std::fmt::Debug for FontFaceRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FontFaceRecord")
            .field("source_path", &self.source_path)
            .field("source_face_index", &self.source_face_index)
            .field("sfnt_face_index", &self.sfnt_face_index)
            .field("sfnt_len", &self.sfnt_bytes.len())
            .field("raster_sources", &self.raster_sources)
            .field("native_raster_flags", &self.native_raster_flags)
            .field("weight_axis_range", &self.weight_axis_range)
            .finish()
    }
}

impl FontFaceRecord {
    fn from_parsed(
        blob: Option<Arc<FontBlob>>,
        source_path: Option<PathBuf>,
        source_face_index: u32,
        sfnt_bytes: FontBytesBacking,
        sfnt_face_index: u32,
        native_raster_flags: NativeOutlineRasterFlags,
        weight_axis_range: Option<(u16, u16)>,
    ) -> Self {
        let raster_sources =
            classify_sfnt_face(sfnt_bytes.as_slice(), sfnt_face_index).unwrap_or_default();
        Self {
            blob,
            source_path,
            source_face_index,
            sfnt_bytes,
            sfnt_face_index,
            raster_sources,
            native_raster_flags,
            weight_axis_range,
            otf_capability: OnceLock::new(),
            portable_metrics: OnceLock::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn blob(&self) -> Option<&Arc<FontBlob>> {
        self.blob.as_ref()
    }

    #[inline]
    #[must_use]
    pub fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    #[inline]
    #[must_use]
    pub fn source_face_index(&self) -> u32 {
        self.source_face_index
    }

    #[inline]
    #[must_use]
    pub fn sfnt_bytes(&self) -> &[u8] {
        self.sfnt_bytes.as_slice()
    }

    #[inline]
    #[must_use]
    pub fn sfnt_backing(&self) -> &FontBytesBacking {
        &self.sfnt_bytes
    }

    #[inline]
    #[must_use]
    pub fn sfnt_face_index(&self) -> u32 {
        self.sfnt_face_index
    }

    #[inline]
    #[must_use]
    pub fn raster_sources(&self) -> SfntFaceRasterSources {
        self.raster_sources
    }

    #[inline]
    #[must_use]
    pub fn native_raster_flags(&self) -> NativeOutlineRasterFlags {
        self.native_raster_flags
    }

    #[inline]
    #[must_use]
    pub fn weight_axis_range(&self) -> Option<(u16, u16)> {
        self.weight_axis_range
    }

    #[inline]
    #[must_use]
    pub fn supports_dwrite_outline_raster(&self) -> bool {
        self.native_raster_flags.supports_dwrite_outline_raster()
    }

    #[inline]
    #[must_use]
    pub fn supports_freetype_or_coretext_outline_raster(&self) -> bool {
        self.native_raster_flags
            .supports_freetype_or_coretext_outline_raster()
    }

    /// 构造 `fontdb::Source`：文件型 face 使用 `Source::SharedFile(path, Arc<AssetBytes>)`
    /// 保持耐久路径身份且零拷贝；纯内存型 face 使用 `Source::Binary`。
    #[must_use]
    pub fn fontdb_source(&self) -> fontdb::Source {
        match &self.source_path {
            Some(path) => {
                fontdb::Source::SharedFile(path.clone(), self.sfnt_bytes.as_shared_fontdb_data())
            }
            None => fontdb::Source::Binary(self.sfnt_bytes.as_shared_fontdb_data()),
        }
    }

    /// 零拷贝构造借用自托管字节的 `ttf_parser::Face`。
    #[inline]
    pub fn ttf_face(&self) -> Option<ttf_parser::Face<'_>> {
        ttf_parser::Face::parse(self.sfnt_bytes.as_slice(), self.sfnt_face_index).ok()
    }

    /// 获取（按需延迟解析并缓存的）GSUB/GPOS 能力摘要（以 `Arc` 共享，避免深拷贝）。
    #[must_use]
    pub fn otf_capability_arc(&self) -> Arc<OtfCapability> {
        Arc::clone(self.otf_capability.get_or_init(|| {
            Arc::new(
                self.ttf_face()
                    .map(|face| otf_capability_from_face(&face))
                    .unwrap_or_default(),
            )
        }))
    }

    /// 获取（按需延迟解析并缓存的）GSUB/GPOS 能力摘要引用。
    #[must_use]
    pub fn otf_capability(&self) -> &OtfCapability {
        self.otf_capability
            .get_or_init(|| {
                Arc::new(
                    self.ttf_face()
                        .map(|face| otf_capability_from_face(&face))
                        .unwrap_or_default(),
                )
            })
            .as_ref()
    }

    /// 获取（按需延迟提取并缓存的）可移植 OpenType 表度量快照。
    #[must_use]
    pub fn portable_table_metrics(&self) -> &PortableFontTableMetrics {
        self.portable_metrics.get_or_init(|| {
            self.ttf_face()
                .map(|face| PortableFontTableMetrics::from_face(&face))
                .unwrap_or(PortableFontTableMetrics {
                    units_per_em: 1,
                    ascender: 0,
                    descender: 0,
                    ascii_advances: [0; 95],
                })
        })
    }

    /// 计算给定字号与可变轴坐标下的可移植像素度量。
    ///
    /// 无变体轴坐标时直接复用 `OnceLock` 缓存的表快照，零 `Face::parse`；
    /// 含变体轴坐标时直接基于内存中的 `sfnt_bytes` 实例求值，零磁盘 I/O。
    #[must_use]
    pub fn portable_px_metrics(
        &self,
        font_size: f32,
        variations: &[FontVariationCoord],
    ) -> Option<PortableFontPxMetrics> {
        if variations.is_empty() {
            self.portable_table_metrics().px_metrics_at(font_size)
        } else {
            portable_px_metrics_from_bytes(
                self.sfnt_bytes.as_slice(),
                self.sfnt_face_index,
                font_size,
                variations,
            )
        }
    }
}

fn extract_weight_axis_range(face: &ttf_parser::Face<'_>) -> Option<(u16, u16)> {
    let wght = ttf_parser::Tag::from_bytes(b"wght");
    for axis in face.variation_axes() {
        if axis.tag == wght {
            let min_w = axis.min_value.round().clamp(1.0, 1000.0) as u16;
            let max_w = axis.max_value.round().clamp(1.0, 1000.0) as u16;
            return Some((min_w.min(max_w), min_w.max(max_w)));
        }
    }
    None
}

enum BlobCacheEntry {
    Loaded {
        identity: Option<FontFileIdentity>,
        weak: Weak<FontBlob>,
    },
    /// 可读但无合法 SFNT 结构的负向缓存，避免 `otf_capability` 对损坏文件重复整文件读盘。
    Invalid {
        identity: FontFileIdentity,
    },
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct MemoryFaceKey {
    key: String,
    face_index: u32,
    bytes_ptr: usize,
    bytes_len: usize,
}

impl MemoryFaceKey {
    fn from_asset(asset: &FontMemoryAsset) -> Self {
        let bytes = asset.bytes();
        Self {
            key: asset.key().to_owned(),
            face_index: asset.face_index(),
            bytes_ptr: bytes.as_ptr() as usize,
            bytes_len: bytes.len(),
        }
    }
}

/// `FontAssetManager` 运行期可观测统计。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FontAssetManagerStats {
    /// 实际从磁盘读取完整字体载荷的次数。
    pub disk_reads: u64,
    /// `FontBlob` 缓存命中次数。
    pub blob_cache_hits: u64,
    /// `FontFaceRecord` 缓存命中次数。
    pub face_cache_hits: u64,
    /// WOFF/WOFF2 解码为独立 SFNT 的次数。
    pub webfont_decodes: u64,
    /// 当前存活的 `FontBlob` 数量。
    pub active_blobs: usize,
    /// 当前热 LRU 保留的 `FontBlob` 数量。
    pub hot_blobs: usize,
    /// 当前热 LRU 保留的 `FontFaceRecord` 数量。
    pub hot_faces: usize,
    /// 底层 `AssetHeap` 当前活跃的 `FontFileBytes` 字节数。
    pub heap_font_file_bytes: usize,
    /// 底层 `AssetHeap` 当前活跃的 `FontDerivedBytes` 字节数。
    pub heap_font_derived_bytes: usize,
}

/// 进程级统一字体资产管理器，底层由 `neovm-valloc` 域 4 `AssetHeap` 托管全部大对象字节。
pub struct FontAssetManager {
    heap: Arc<AssetHeap>,
    blobs_by_path: RwLock<HashMap<PathBuf, BlobCacheEntry>>,
    memory_faces: RwLock<WeakFaceIndex<MemoryFaceKey>>,
    hot_blobs: Mutex<HotAssetCache<FontBlob>>,
    hot_faces: Mutex<HotAssetCache<FontFaceRecord>>,
    disk_reads: AtomicU64,
    blob_cache_hits: AtomicU64,
    face_cache_hits: AtomicU64,
    webfont_decodes: AtomicU64,
}

impl std::fmt::Debug for FontAssetManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FontAssetManager")
            .field("stats", &self.stats())
            .finish()
    }
}

static GLOBAL_FONT_ASSET_MANAGER: OnceLock<FontAssetManager> = OnceLock::new();

/// 启用只读文件内存映射（`MEM_MAPPED RO`）的最小磁盘字体尺寸阈值（256 KiB）。
///
/// 小于该阈值的字体直接走域 4 Bitfit/热缓存几乎零开销；大型字体（如 10–30 MiB 的 CJK TTF/TTC）
/// 走只读文件映射可做到 0 字节 `MEM_PRIVATE` Commit 并由内核按需缺页，显著降低物理内存基线。
const FONT_MMAP_MIN_BYTES: usize = 256 * 1024;

fn font_mmap_enabled() -> bool {
    !matches!(
        std::env::var("NEOMACS_FONT_MMAP").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "off" | "OFF")
    )
}

/// 判断该磁盘字体路径是否适合采用只读文件内存映射：
/// - 必须达到大字体阈值（`>= 256 KiB`）且未通过 `NEOMACS_FONT_MMAP=0` 关闭；
/// - 排除落在 `std::env::temp_dir()` 下的临时目录文件，避免 Windows 下活跃映射视图
///   阻止单元测试临时文件删除（`ERROR_SHARING_VIOLATION`）或被并发截断。
fn should_mmap_font_file(path: &Path, len: usize) -> bool {
    if len < FONT_MMAP_MIN_BYTES || !font_mmap_enabled() {
        return false;
    }
    let temp_dir = std::env::temp_dir();
    if path.starts_with(&temp_dir) {
        return false;
    }
    #[cfg(windows)]
    {
        // Windows 路径大小写不敏感且可能含短名/反斜杠差异，统一小写前缀比对 temp_dir。
        let norm = |p: &Path| {
            p.to_string_lossy()
                .replace('/', "\\")
                .trim_start_matches(r"\\?\")
                .to_ascii_lowercase()
        };
        let p_str = norm(path);
        let t_str = norm(&temp_dir);
        let t_prefix = if t_str.ends_with('\\') {
            t_str
        } else {
            format!("{t_str}\\")
        };
        if p_str.starts_with(&t_prefix) {
            return false;
        }
    }
    true
}

impl FontAssetManager {
    /// 返回进程全局 `FontAssetManager` 单例（共享 `AssetHeap::global_arc()`）。
    pub fn global() -> &'static Self {
        GLOBAL_FONT_ASSET_MANAGER.get_or_init(|| Self::new(Arc::clone(AssetHeap::global_arc())))
    }

    /// 使用指定的 `AssetHeap` 实例构造独立管理器（供隔离单测或自定义配额场景使用）。
    #[must_use]
    pub fn new(heap: Arc<AssetHeap>) -> Self {
        Self {
            heap,
            blobs_by_path: RwLock::new(HashMap::new()),
            memory_faces: RwLock::new(WeakValueHashMap::with_hasher(FxBuildHasher::default())),
            hot_blobs: Mutex::new(new_hot_asset_cache(MAX_HOT_BLOBS)),
            hot_faces: Mutex::new(new_hot_asset_cache(MAX_HOT_FACES)),
            disk_reads: AtomicU64::new(0),
            blob_cache_hits: AtomicU64::new(0),
            face_cache_hits: AtomicU64::new(0),
            webfont_decodes: AtomicU64::new(0),
        }
    }

    /// 返回底层 `AssetHeap` 句柄。
    #[inline]
    #[must_use]
    pub fn heap(&self) -> &Arc<AssetHeap> {
        &self.heap
    }

    /// 读取当前可观测统计。
    #[must_use]
    pub fn stats(&self) -> FontAssetManagerStats {
        let active_blobs = self
            .blobs_by_path
            .read()
            .values()
            .filter(|entry| matches!(entry, BlobCacheEntry::Loaded { weak, .. } if weak.strong_count() > 0))
            .count();
        let hot_blobs = self.hot_blobs.lock().len();
        let hot_faces = self.hot_faces.lock().len();
        FontAssetManagerStats {
            disk_reads: self.disk_reads.load(Ordering::Relaxed),
            blob_cache_hits: self.blob_cache_hits.load(Ordering::Relaxed),
            face_cache_hits: self.face_cache_hits.load(Ordering::Relaxed),
            webfont_decodes: self.webfont_decodes.load(Ordering::Relaxed),
            active_blobs,
            hot_blobs,
            hot_faces,
            heap_font_file_bytes: self.heap.live_bytes_for(AssetMemoryClass::FontFileBytes),
            heap_font_derived_bytes: self.heap.live_bytes_for(AssetMemoryClass::FontDerivedBytes),
        }
    }

    /// 纯内存快速查询已缓存的 `FontFaceRecord`（绝不触发磁盘 I/O 或 stat）。
    ///
    /// 供渲染热路径（DirectWrite / FreeType / CoreGraphics）按 `(path, face_index)`
    /// 直接读取已计算的 `NativeOutlineRasterFlags` 或 `weight_axis_range`。
    /// 兼容 WOFF/WOFF2（`fontdb` 侧已归一化为 `face_index == 0`）与普通 SFNT/TTC。
    #[must_use]
    pub fn cached_file_face(&self, path: &Path, face_index: u32) -> Option<Arc<FontFaceRecord>> {
        let blob = {
            let guard = self.blobs_by_path.read();
            match guard.get(path)? {
                BlobCacheEntry::Loaded { weak, .. } => weak.upgrade()?,
                BlobCacheEntry::Invalid { .. } => return None,
            }
        };
        let faces = blob.faces.read();
        if let Some(record) = faces.get(&face_index) {
            return Some(record);
        }
        // WebFont 集合成员在 fontdb 中以 sfnt_face_index == 0 出现；若该 blob 当前仅缓存了一个 face，直接匹配。
        if blob.is_webfont && face_index == 0 {
            for record in faces.values() {
                if record.sfnt_face_index == 0 {
                    return Some(record);
                }
            }
        }
        None
    }

    /// 快速分类磁盘字体指定 face 的光栅来源。
    ///
    /// - 若该文件已存在于 `FontAssetManager` 且文件身份未变，直接零 I/O 在内存分类；
    /// - 若尚未缓存，仅流式读取文件头与目标 face 表目录（通常 <= 128 字节），避免为无彩色表的
    ///   数兆字体提前把整文件载入内存。
    pub fn classify_file_face(
        &self,
        path: &Path,
        face_index: u32,
    ) -> std::io::Result<Option<SfntFaceRasterSources>> {
        let identity = FontFileIdentity::for_file(path);
        if let Some(id) = &identity
            && let Some(blob) = self.lookup_valid_blob(path, id)
        {
            if blob.is_webfont {
                return Ok(None);
            }
            return Ok(classify_sfnt_face(blob.raw_bytes.as_slice(), face_index));
        }

        let mut file = std::fs::File::open(path)?;
        let mut header = Vec::with_capacity(12);
        (&mut file).take(12).read_to_end(&mut header)?;
        match classify_sfnt_stream(&mut file, &header, face_index)? {
            StreamedSfntSource::Sfnt(sources) => Ok(sources),
            StreamedSfntSource::NotSfnt => Ok(None),
        }
    }

    /// 打开（或复用缓存的）磁盘字体父资产 `FontBlob`，字节托管于 `AssetHeap`。
    pub fn open_file_blob(&self, path: &Path) -> Result<Arc<FontBlob>, FontDbSourceError> {
        let path_str = path.to_string_lossy();
        let identity_before = FontFileIdentity::for_file(path);

        if let Some(id) = &identity_before
            && let Some(blob) = self.lookup_valid_blob(path, id)
        {
            self.blob_cache_hits.fetch_add(1, Ordering::Relaxed);
            self.touch_hot_blob(&blob);
            return Ok(blob);
        }

        let read_err = |error: std::io::Error| FontDbSourceError::Read {
            path: path_str.to_string(),
            reason: error.to_string(),
        };
        let mut file = std::fs::File::open(path).map_err(read_err)?;
        let mut header = Vec::with_capacity(12);
        (&mut file)
            .take(12)
            .read_to_end(&mut header)
            .map_err(read_err)?;

        // 仅在文件头属于旧式纯位图容器（BDF / PCF / .pcf.gz）时直接拒绝，
        // 避免将 fontdb 不承接的旧位图载荷读入 AssetHeap。
        if let Some(legacy_format) = detect_file_level_legacy_bitmap(&mut file, &header)? {
            return Err(FontDbSourceError::Unsupported {
                format: legacy_format,
            });
        }

        let raw_bytes = self.read_file_into_asset_heap(&mut file, path, &path_str)?;
        self.disk_reads.fetch_add(1, Ordering::Relaxed);

        let container = FontContainer::detect(path, raw_bytes.as_slice(), 0);
        let is_webfont = matches!(container, FontContainer::WebFont);
        let is_collection = raw_bytes.as_slice().starts_with(b"ttcf");
        let face_count = if is_webfont {
            1
        } else {
            ttf_parser::fonts_in_collection(raw_bytes.as_slice()).unwrap_or(1)
        };

        // 若读取期间文件发生替换/改写，则不写入全局缓存，防止污染共享状态。
        let identity_after = FontFileIdentity::for_file(path);
        let stable_identity = match (&identity_before, &identity_after) {
            (Some(before), Some(after)) if before == after => Some(before.clone()),
            _ => None,
        };

        let blob = Arc::new(FontBlob {
            path: path.to_path_buf(),
            file_identity: stable_identity.clone(),
            raw_bytes: Arc::new(raw_bytes),
            is_webfont,
            is_collection,
            face_count,
            faces: RwLock::new(WeakValueHashMap::with_hasher(FxBuildHasher::default())),
            postscript_index: OnceLock::new(),
        });

        if stable_identity.is_some() {
            self.blobs_by_path.write().insert(
                path.to_path_buf(),
                BlobCacheEntry::Loaded {
                    identity: stable_identity,
                    weak: Arc::downgrade(&blob),
                },
            );
            self.touch_hot_blob(&blob);
        }

        Ok(blob)
    }

    /// 打开（或复用缓存的）磁盘字体指定 `face_index` 的 `FontFaceRecord`。
    ///
    /// 完整保留 `FontDbSourceError` 的全部契约（`Unsupported` / `Read` / `Decode` /
    /// `MissingTables` / `Rejected` / `MissingFace`），确保 `fontdb` 与下游调用方行为 100% 等价。
    pub fn open_file_face(
        &self,
        path: &Path,
        face_index: u32,
    ) -> Result<Arc<FontFaceRecord>, FontDbSourceError> {
        let path_str = path.to_string_lossy();
        let identity_before = FontFileIdentity::for_file(path);

        // 快速路径：若父 blob 已缓存且文件身份未变，检查 face 子表或直接复用内存字节。
        if let Some(id) = &identity_before
            && let Some(blob) = self.lookup_valid_blob(path, id)
        {
            if let Some(existing) = blob.faces.read().get(&face_index) {
                self.face_cache_hits.fetch_add(1, Ordering::Relaxed);
                self.touch_hot_face(&existing);
                return Ok(existing);
            }
            self.blob_cache_hits.fetch_add(1, Ordering::Relaxed);
            self.touch_hot_blob(&blob);
            return self.materialize_face_from_blob(blob, &path_str, face_index);
        }

        // 未命中缓存前，先以极低成本的流式表目录探测剔除纯单色位图 OTB/BDF/PCF，
        // 避免将只由 FreeType 承接的大型单色位图字体读入 AssetHeap。
        let read_err = |error: std::io::Error| FontDbSourceError::Read {
            path: path_str.to_string(),
            reason: error.to_string(),
        };
        let mut file = std::fs::File::open(path).map_err(read_err)?;
        let mut header = Vec::with_capacity(12);
        (&mut file)
            .take(12)
            .read_to_end(&mut header)
            .map_err(read_err)?;

        match classify_sfnt_stream(&mut file, &header, face_index).map_err(read_err)? {
            StreamedSfntSource::Sfnt(Some(sources))
                if !sources.swash_owned() && sources.monochrome_bitmap_strikes() =>
            {
                return Err(FontDbSourceError::Unsupported {
                    format: LegacyBitmapFormat::OpenTypeMonochromeBitmap,
                });
            }
            StreamedSfntSource::NotSfnt => {
                if let Some(legacy_format) = detect_file_level_legacy_bitmap(&mut file, &header)? {
                    return Err(FontDbSourceError::Unsupported {
                        format: legacy_format,
                    });
                }
            }
            StreamedSfntSource::Sfnt(_) => {}
        }

        let raw_bytes = self.read_file_into_asset_heap(&mut file, path, &path_str)?;
        self.disk_reads.fetch_add(1, Ordering::Relaxed);

        let container = FontContainer::detect(path, raw_bytes.as_slice(), face_index);
        if let FontContainer::LegacyBitmap(format) = container {
            return Err(FontDbSourceError::Unsupported { format });
        }

        let is_webfont = matches!(container, FontContainer::WebFont);
        let is_collection = raw_bytes.as_slice().starts_with(b"ttcf");
        let face_count = if is_webfont {
            1
        } else {
            ttf_parser::fonts_in_collection(raw_bytes.as_slice()).unwrap_or(1)
        };

        let identity_after = FontFileIdentity::for_file(path);
        let stable_identity = match (&identity_before, &identity_after) {
            (Some(before), Some(after)) if before == after => Some(before.clone()),
            _ => None,
        };

        let blob = Arc::new(FontBlob {
            path: path.to_path_buf(),
            file_identity: stable_identity.clone(),
            raw_bytes: Arc::new(raw_bytes),
            is_webfont,
            is_collection,
            face_count,
            faces: RwLock::new(WeakValueHashMap::with_hasher(FxBuildHasher::default())),
            postscript_index: OnceLock::new(),
        });

        let result = self.materialize_face_from_blob(Arc::clone(&blob), &path_str, face_index);
        if let Some(id) = stable_identity {
            match &result {
                Ok(_) => {
                    self.blobs_by_path.write().insert(
                        path.to_path_buf(),
                        BlobCacheEntry::Loaded {
                            identity: Some(id),
                            weak: Arc::downgrade(&blob),
                        },
                    );
                    self.touch_hot_blob(&blob);
                }
                Err(FontDbSourceError::Rejected { .. }) => {
                    // 文件可读但非合法 SFNT，记录轻量负向指纹避免反复重读。
                    self.insert_negative_entry(path.to_path_buf(), id);
                }
                Err(_) => {
                    // 可能是有效 TTC 但请求的 face_index 越界：若至少存在 face 0，仍可缓存父 blob。
                    if !is_webfont && ttf_parser::Face::parse(blob.raw_bytes.as_slice(), 0).is_ok()
                    {
                        self.blobs_by_path.write().insert(
                            path.to_path_buf(),
                            BlobCacheEntry::Loaded {
                                identity: Some(id),
                                weak: Arc::downgrade(&blob),
                            },
                        );
                        self.touch_hot_blob(&blob);
                    }
                }
            }
        }
        result
    }

    /// 打开（或复用缓存的）内存字体资产 `FontMemoryAsset`（零拷贝复用其 `Arc<Vec<u8>>`）。
    pub fn open_memory_face(
        &self,
        asset: &FontMemoryAsset,
    ) -> Result<Arc<FontFaceRecord>, FontDbSourceError> {
        let key = MemoryFaceKey::from_asset(asset);
        if let Some(existing) = self.memory_faces.read().get(&key) {
            self.face_cache_hits.fetch_add(1, Ordering::Relaxed);
            self.touch_hot_face(&existing);
            return Ok(existing);
        }

        let bytes = asset.shared_bytes();
        let face_index = asset.face_index();
        let (native_raster_flags, weight_axis_range) =
            match ttf_parser::Face::parse(bytes.as_slice(), face_index) {
                Ok(face) => (
                    NativeOutlineRasterFlags::from_face(&face),
                    extract_weight_axis_range(&face),
                ),
                Err(_) => {
                    if face_index > 0 && ttf_parser::Face::parse(bytes.as_slice(), 0).is_ok() {
                        return Err(FontDbSourceError::MissingFace {
                            path: asset.key().to_owned(),
                            face_index,
                        });
                    }
                    return Err(FontDbSourceError::Rejected {
                        path: asset.key().to_owned(),
                    });
                }
            };

        let record = Arc::new(FontFaceRecord::from_parsed(
            None,
            None,
            face_index,
            FontBytesBacking::Memory(bytes),
            face_index,
            native_raster_flags,
            weight_axis_range,
        ));

        {
            let mut guard = self.memory_faces.write();
            guard.insert(key, Arc::clone(&record));
        }
        self.touch_hot_face(&record);
        Ok(record)
    }

    /// 统一打开 `FontOutlineAsset`（文件或内存资产）。
    pub fn open_outline_face(
        &self,
        asset: &FontOutlineAsset,
    ) -> Result<Arc<FontFaceRecord>, FontDbSourceError> {
        match asset {
            FontOutlineAsset::File(file) => {
                self.open_file_face(Path::new(file.path()), file.face_index())
            }
            FontOutlineAsset::Memory(memory) => self.open_memory_face(memory),
        }
    }

    /// 统一打开 `FontFileAsset`。
    pub fn open_font_file_asset(
        &self,
        asset: &FontFileAsset,
    ) -> Result<Arc<FontFaceRecord>, FontDbSourceError> {
        self.open_file_face(Path::new(asset.path()), asset.face_index())
    }

    /// 获取指定磁盘字体文件 face 的 GSUB/GPOS OpenType 能力（返回 `Arc` 零深拷贝共享）。
    pub fn otf_capability_arc(&self, file: &str, face_index: u32) -> Option<Arc<OtfCapability>> {
        let path = Path::new(file);
        let identity = FontFileIdentity::for_file(path);
        if let Some(id) = &identity {
            let guard = self.blobs_by_path.read();
            if let Some(BlobCacheEntry::Invalid {
                identity: cached_id,
            }) = guard.get(path)
                && cached_id == id
            {
                self.blob_cache_hits.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        } else {
            // 文件已不存在或不可 stat：清理旧缓存项，绝不返回陈旧元数据。
            self.blobs_by_path.write().remove(path);
        }

        let record = self.open_file_face(path, face_index).ok()?;
        Some(record.otf_capability_arc())
    }

    /// 获取指定磁盘字体文件 face 的 GSUB/GPOS OpenType 能力（复用 `FontBlob` 与负向身份缓存）。
    pub fn otf_capability(&self, file: &str, face_index: u32) -> Option<OtfCapability> {
        self.otf_capability_arc(file, face_index)
            .map(|cap| (*cap).clone())
    }

    /// 获取指定 `FontOutlineAsset` 的可移植像素度量（无变体轴坐标时走 `OnceLock` 零解析快路径）。
    pub fn portable_px_metrics(
        &self,
        asset: &FontOutlineAsset,
        font_size: f32,
        variations: &[FontVariationCoord],
    ) -> Option<PortableFontPxMetrics> {
        let record = self.open_outline_face(asset).ok()?;
        record.portable_px_metrics(font_size, variations)
    }

    /// 判断磁盘字体文件是否为 TTC 集合（`ttcf`）：命中缓存时零 I/O，冷路径仅读前 4 字节。
    pub fn is_font_collection_file(&self, path: &Path) -> bool {
        if let Some(id) = FontFileIdentity::for_file(path)
            && let Some(blob) = self.lookup_valid_blob(path, &id)
        {
            self.blob_cache_hits.fetch_add(1, Ordering::Relaxed);
            return blob.is_collection();
        }
        let Ok(mut file) = std::fs::File::open(path) else {
            return false;
        };
        let mut header = [0u8; 4];
        file.read_exact(&mut header).is_ok() && &header == b"ttcf"
    }

    /// 按 PostScript 名称在字体文件（含 TTC 集合）中查找对应的 `face_index`。
    pub fn find_face_by_postscript(&self, path: &Path, postscript_name: &str) -> Option<u32> {
        let blob = self.open_file_blob(path).ok()?;
        blob.find_face_by_postscript(postscript_name)
    }

    /// 字体目录代际变更（例如系统安装/卸载字体或 `(clear-font-cache)`）时的联动失效。
    ///
    /// 清空路径映射与热 LRU，确保后续打开重新探测最新磁盘内容，并触发 `AssetHeap` 激进回收；
    /// 已交付给在途渲染帧的 `Arc<FontFaceRecord>` 仍保持不可变安全存活。
    pub fn on_catalog_generation_changed(&self) -> AssetScavengeReport {
        self.hot_faces.lock().clear();
        self.hot_blobs.lock().clear();
        self.blobs_by_path.write().clear();
        self.memory_faces.write().clear();
        crate::font_match::clear_family_weight_cache();
        self.heap.scavenge_aggressive()
    }

    /// 非临界内存压力回调（对标 WebKitGTK `releaseMemory(Critical::No)`）：
    /// 裁剪一半热缓存、清理失效弱引用，并对 `AssetHeap` 执行空闲回收。
    pub fn release_noncritical(&self) -> AssetScavengeReport {
        shrink_hot_cache_half(&mut self.hot_faces.lock(), MAX_HOT_FACES);
        shrink_hot_cache_half(&mut self.hot_blobs.lock(), MAX_HOT_BLOBS);
        self.prune_dead_weak_entries();
        self.heap.scavenge_idle()
    }

    /// 临界内存压力回调（对标 WebKitGTK `releaseMemory(Critical::Yes)`）：
    /// 清空全部热缓存、清理失效弱引用，并对 `AssetHeap` 执行激进回收归还物理页给 OS。
    pub fn release_critical(&self) -> AssetScavengeReport {
        self.hot_faces.lock().clear();
        self.hot_blobs.lock().clear();
        self.prune_dead_weak_entries();
        crate::font_match::clear_family_weight_cache();
        self.heap.scavenge_aggressive()
    }

    fn prune_dead_weak_entries(&self) {
        self.blobs_by_path.write().retain(|_, entry| match entry {
            BlobCacheEntry::Loaded { weak, .. } => weak.strong_count() > 0,
            BlobCacheEntry::Invalid { .. } => false,
        });
        self.memory_faces.write().remove_expired();
    }

    fn lookup_valid_blob(&self, path: &Path, identity: &FontFileIdentity) -> Option<Arc<FontBlob>> {
        let stale = {
            let guard = self.blobs_by_path.read();
            match guard.get(path)? {
                BlobCacheEntry::Loaded {
                    identity: Some(cached_id),
                    weak,
                } if cached_id == identity => match weak.upgrade() {
                    Some(blob) => return Some(blob),
                    None => true,
                },
                BlobCacheEntry::Loaded { .. } => true,
                BlobCacheEntry::Invalid {
                    identity: cached_id,
                } if cached_id == identity => return None,
                BlobCacheEntry::Invalid { .. } => true,
            }
        };
        if stale {
            self.blobs_by_path.write().remove(path);
        }
        None
    }

    fn insert_negative_entry(&self, path: PathBuf, identity: FontFileIdentity) {
        let mut guard = self.blobs_by_path.write();
        let negative_count = guard
            .values()
            .filter(|e| matches!(e, BlobCacheEntry::Invalid { .. }))
            .count();
        if negative_count >= MAX_NEGATIVE_ENTRIES {
            guard.retain(|_, entry| matches!(entry, BlobCacheEntry::Loaded { weak, .. } if weak.strong_count() > 0));
        }
        guard.insert(path, BlobCacheEntry::Invalid { identity });
    }

    fn materialize_face_from_blob(
        &self,
        blob: Arc<FontBlob>,
        path_str: &str,
        face_index: u32,
    ) -> Result<Arc<FontFaceRecord>, FontDbSourceError> {
        if let Some(existing) = blob.faces.read().get(&face_index) {
            self.face_cache_hits.fetch_add(1, Ordering::Relaxed);
            self.touch_hot_face(&existing);
            return Ok(existing);
        }

        let (sfnt_bytes, sfnt_face_index) = if blob.is_webfont {
            // 直接原地序列化进域 4 AssetHeap（FontDerivedBytes），消除中间 Vec<u8> + copy_from_slice。
            let asset_bytes = FontFileCache::decode_web_font_to_sfnt_asset(
                &self.heap,
                path_str,
                face_index,
                blob.raw_bytes.as_slice(),
            )?;
            ttf_parser::Face::parse(asset_bytes.as_slice(), 0).map_err(|error| {
                FontDbSourceError::Decode {
                    path: path_str.to_owned(),
                    reason: format!(
                        "decoded face {face_index} is not a valid standalone SFNT: {error}"
                    ),
                }
            })?;
            self.webfont_decodes.fetch_add(1, Ordering::Relaxed);
            (FontBytesBacking::Asset(Arc::new(asset_bytes)), 0u32)
        } else {
            if let Some(sources) = classify_sfnt_face(blob.raw_bytes.as_slice(), face_index)
                && !sources.swash_owned()
                && sources.monochrome_bitmap_strikes()
            {
                return Err(FontDbSourceError::Unsupported {
                    format: LegacyBitmapFormat::OpenTypeMonochromeBitmap,
                });
            }
            (FontBytesBacking::Asset(Arc::clone(&blob.raw_bytes)), face_index)
        };

        let (native_raster_flags, weight_axis_range) =
            match ttf_parser::Face::parse(sfnt_bytes.as_slice(), sfnt_face_index) {
                Ok(face) => (
                    NativeOutlineRasterFlags::from_face(&face),
                    extract_weight_axis_range(&face),
                ),
                Err(_) => {
                    if blob.is_webfont {
                        return Err(FontDbSourceError::MissingFace {
                            path: path_str.to_owned(),
                            face_index,
                        });
                    }
                    // 区分“整文件非合法 SFNT（Rejected）”与“合法 SFNT/TTC 但请求索引越界（MissingFace）”。
                    if sfnt_face_index > 0
                        && ttf_parser::Face::parse(sfnt_bytes.as_slice(), 0).is_ok()
                    {
                        return Err(FontDbSourceError::MissingFace {
                            path: path_str.to_owned(),
                            face_index,
                        });
                    }
                    return Err(FontDbSourceError::Rejected {
                        path: path_str.to_owned(),
                    });
                }
            };

        let record = Arc::new(FontFaceRecord::from_parsed(
            Some(Arc::clone(&blob)),
            Some(blob.path.clone()),
            face_index,
            sfnt_bytes,
            sfnt_face_index,
            native_raster_flags,
            weight_axis_range,
        ));

        {
            let mut faces = blob.faces.write();
            if let Some(existing) = faces.get(&face_index) {
                self.touch_hot_face(&existing);
                return Ok(existing);
            }
            faces.insert(face_index, Arc::clone(&record));
        }
        self.touch_hot_face(&record);
        Ok(record)
    }

    fn read_file_into_asset_heap(
        &self,
        file: &mut std::fs::File,
        path: &Path,
        path_str: &str,
    ) -> Result<AssetBytes, FontDbSourceError> {
        let map_io = |error: std::io::Error| FontDbSourceError::Read {
            path: path_str.to_owned(),
            reason: error.to_string(),
        };
        let meta_len = file.metadata().map_err(map_io)?.len();
        let expected_len = usize::try_from(meta_len).map_err(|_| FontDbSourceError::Read {
            path: path_str.to_owned(),
            reason: format!("font file size {meta_len} overflows usize"),
        })?;
        file.seek(SeekFrom::Start(0)).map_err(map_io)?;

        if expected_len == 0 {
            return self
                .heap
                .alloc_bytes_mut(0, AssetMemoryClass::FontFileBytes)
                .map(|b| b.freeze())
                .map_err(|err| map_asset_alloc_error(path_str, err));
        }

        // 大型不可变磁盘字体文件优先走只读文件映射（MEM_MAPPED RO，0 字节私有 Commit、按需缺页）；
        // 若目标文件系统不支持映射则自动回退到私有读盘路径。
        if should_mmap_font_file(path, expected_len)
            && let Ok(mapped) =
                self.heap
                    .map_readonly_file(file, expected_len, AssetMemoryClass::FontFileBytes)
        {
            return Ok(mapped);
        }

        let mut buf = self
            .heap
            .alloc_bytes_mut(expected_len, AssetMemoryClass::FontFileBytes)
            .map_err(|err| map_asset_alloc_error(path_str, err))?;

        let mut filled = 0usize;
        while filled < expected_len {
            let n = file.read(&mut buf.as_mut_slice()[filled..]).map_err(map_io)?;
            if n == 0 {
                break;
            }
            filled += n;
        }

        // 若并发写入导致文件比 metadata().len() 更长，退回到常规 read_file 重新读取。
        let mut extra = [0u8; 1];
        if filled == expected_len && file.read(&mut extra).map_err(map_io)? > 0 {
            drop(buf);
            return self
                .heap
                .read_file(path, AssetMemoryClass::FontFileBytes)
                .map_err(|err| map_asset_alloc_error(path_str, err));
        }
        if filled < expected_len {
            buf.truncate(filled);
        }
        Ok(buf.freeze())
    }

    fn touch_hot_blob(&self, blob: &Arc<FontBlob>) {
        // 只要条目仍在热缓存内，其强引用保证底层堆地址唯一且不发生 ABA 复用。
        let ptr_key = Arc::as_ptr(blob) as usize;
        let mut hot = self.hot_blobs.lock();
        if hot.get(&ptr_key).is_none() {
            hot.insert(ptr_key, Arc::clone(blob));
        }
    }

    fn touch_hot_face(&self, record: &Arc<FontFaceRecord>) {
        let ptr_key = Arc::as_ptr(record) as usize;
        let mut hot = self.hot_faces.lock();
        if hot.get(&ptr_key).is_none() {
            hot.insert(ptr_key, Arc::clone(record));
        }
    }
}

fn map_asset_alloc_error(path: &str, err: AssetAllocError) -> FontDbSourceError {
    FontDbSourceError::Read {
        path: path.to_owned(),
        reason: err.to_string(),
    }
}

/// 仅通过已打开的文件句柄检测文件级旧式纯位图容器（BDF / PCF / `.pcf.gz`）。
fn detect_file_level_legacy_bitmap(
    file: &mut std::fs::File,
    header: &[u8],
) -> Result<Option<LegacyBitmapFormat>, FontDbSourceError> {
    if header.starts_with(b"STARTFONT") {
        return Ok(Some(LegacyBitmapFormat::Bdf));
    }
    if header.starts_with(&[0x01, b'f', b'c', b'p']) {
        return Ok(Some(LegacyBitmapFormat::Pcf));
    }
    if header.starts_with(&[0x1f, 0x8b]) {
        let mut probe = Vec::new();
        if file.seek(SeekFrom::Start(0)).is_ok()
            && file.take(512).read_to_end(&mut probe).is_ok()
        {
            let mut magic = [0u8; 4];
            if flate2::read::GzDecoder::new(probe.as_slice())
                .read_exact(&mut magic)
                .is_ok()
                && magic == [0x01, b'f', b'c', b'p']
            {
                return Ok(Some(LegacyBitmapFormat::CompressedPcf));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use neovm_valloc::AssetHeapConfig;

    fn make_isolated_manager() -> FontAssetManager {
        let heap = Arc::new(AssetHeap::new(AssetHeapConfig::default()));
        FontAssetManager::new(heap)
    }

    fn minimal_layout_table(script: &[u8; 4], feature: &[u8; 4]) -> Vec<u8> {
        let mut out = vec![0, 1, 0, 0, 0, 10, 0, 30, 0, 42, 0, 1];
        out.extend(script);
        out.extend([0, 8, 0, 4, 0, 0, 0, 0, 255, 255, 0, 1, 0, 0, 0, 1]);
        out.extend(feature);
        out.extend([0, 8, 0, 0, 0, 0, 0, 0]);
        out
    }

    fn minimal_sfnt(base: usize, feature: &[u8; 4]) -> Vec<u8> {
        let mut head = vec![0; 54];
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        let mut hhea = vec![0; 36];
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
        hhea[34..36].copy_from_slice(&1u16.to_be_bytes());
        let maxp = vec![0, 0, 0x50, 0, 0, 1];
        let tables = [
            (b"GSUB", minimal_layout_table(b"latn", feature)),
            (b"GPOS", minimal_layout_table(b"DFLT", b"kern")),
            (b"head", head),
            (b"hhea", hhea),
            (b"maxp", maxp),
        ];
        let mut out = vec![0, 1, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0];
        let mut offset = 12 + 16 * tables.len();
        for (tag, bytes) in &tables {
            out.extend(*tag);
            out.extend([0; 4]);
            out.extend(((base + offset) as u32).to_be_bytes());
            out.extend((bytes.len() as u32).to_be_bytes());
            offset += bytes.len();
        }
        for (_, bytes) in tables {
            out.extend(bytes);
        }
        out
    }

    #[test]
    fn single_disk_read_shared_across_face_otf_metrics_and_fontdb() {
        let manager = make_isolated_manager();
        let path = neomacs_test_fonts::mplus_1_code_thin();

        let record1 = manager
            .open_file_face(&path, 0)
            .expect("open fixture SFNT face");
        assert_eq!(manager.stats().disk_reads, 1);
        assert!(manager.stats().heap_font_file_bytes >= record1.sfnt_bytes().len());

        // 二次打开同一 face、查询 OTF、查询度量与构造 fontdb::Source 均零额外读盘。
        let record2 = manager.open_file_face(&path, 0).expect("hit face cache");
        assert!(Arc::ptr_eq(&record1, &record2));
        let _otf = manager
            .otf_capability(path.to_str().unwrap(), 0)
            .expect("cached OTF capability");
        let metrics = record1
            .portable_px_metrics(16.0, &[])
            .expect("cached portable metrics");
        assert!(metrics.height > 0 && metrics.average_width > 0);
        assert!(matches!(
            record1.fontdb_source(),
            fontdb::Source::SharedFile(ref p, _) if p == &path
        ));
        assert!(manager.cached_file_face(&path, 0).is_some());
        assert_eq!(
            manager.stats().disk_reads,
            1,
            "重复打开、OTF 查询与度量计算不得触发第二次磁盘读取"
        );
        assert!(manager.stats().face_cache_hits >= 2);
    }

    #[test]
    fn woff2_collection_decodes_once_into_font_derived_bytes() {
        let manager = make_isolated_manager();
        let path = neomacs_test_fonts::woff2_collection();

        let face1 = manager
            .open_file_face(&path, 1)
            .expect("decode WOFF2 collection face 1");
        assert_eq!(face1.source_face_index(), 1);
        assert_eq!(face1.sfnt_face_index(), 0);
        assert_eq!(manager.stats().disk_reads, 1);
        assert_eq!(manager.stats().webfont_decodes, 1);
        assert!(manager.stats().heap_font_file_bytes > 0);
        assert!(manager.stats().heap_font_derived_bytes > 0);

        let face1_again = manager.open_file_face(&path, 1).expect("cached WOFF2 face");
        assert!(Arc::ptr_eq(&face1, &face1_again));
        assert_eq!(manager.stats().disk_reads, 1);
        assert_eq!(manager.stats().webfont_decodes, 1);
    }

    #[test]
    fn file_modification_invalidates_cached_blob_and_otf_capability() {
        let manager = make_isolated_manager();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("mutable.ttf");
        std::fs::write(&path, minimal_sfnt(0, b"liga")).unwrap();

        let first = manager
            .otf_capability(path.to_str().unwrap(), 0)
            .expect("first otf");
        assert_eq!(first.gsub[0].lang_syses[0].features, ["liga"]);
        assert_eq!(manager.stats().disk_reads, 1);

        // 写入不同长度/时间戳的新文件，验证身份指纹失效并重新读取。
        let mut replaced = minimal_sfnt(0, b"calt");
        replaced.extend_from_slice(&[0u8; 64]);
        std::fs::write(&path, replaced).unwrap();

        let second = manager
            .otf_capability(path.to_str().unwrap(), 0)
            .expect("second otf");
        assert_eq!(second.gsub[0].lang_syses[0].features, ["calt"]);
        assert_eq!(manager.stats().disk_reads, 2);

        // 覆盖为非法字节后负向缓存生效，重复查询不再重读磁盘。
        std::fs::write(&path, b"not-a-valid-font").unwrap();
        assert_eq!(manager.otf_capability(path.to_str().unwrap(), 0), None);
        let reads_after_invalid = manager.stats().disk_reads;
        assert_eq!(manager.otf_capability(path.to_str().unwrap(), 0), None);
        assert_eq!(manager.stats().disk_reads, reads_after_invalid);
    }

    #[test]
    fn release_critical_reclaims_asset_heap_memory() {
        let manager = make_isolated_manager();
        let path = neomacs_test_fonts::mplus_1_code_thin();
        {
            let record = manager.open_file_face(&path, 0).expect("open face");
            assert!(record.sfnt_bytes().len() > 16 * 1024);
            assert!(manager.stats().heap_font_file_bytes > 0);
        }
        // 外部强引用释放后，热 LRU 仍保留该字体；触发 release_critical 后归零。
        assert!(manager.stats().heap_font_file_bytes > 0);
        let _report = manager.release_critical();
        assert_eq!(manager.stats().hot_blobs, 0);
        assert_eq!(manager.stats().hot_faces, 0);
        assert_eq!(manager.stats().active_blobs, 0);
        assert_eq!(manager.stats().heap_font_file_bytes, 0);
    }

    #[test]
    fn ttc_collection_shares_one_blob_across_faces() {
        let manager = make_isolated_manager();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("pair.ttc");

        let first = minimal_sfnt(20, b"liga");
        let second_offset = 20 + first.len();
        let second = minimal_sfnt(second_offset, b"calt");
        let mut bytes = b"ttcf\0\x01\0\0\0\0\0\x02".to_vec();
        bytes.extend(20u32.to_be_bytes());
        bytes.extend((second_offset as u32).to_be_bytes());
        bytes.extend(first);
        bytes.extend(second);
        std::fs::write(&path, &bytes).unwrap();

        assert!(manager.is_font_collection_file(&path));
        let f0 = manager.open_file_face(&path, 0).expect("face 0");
        let f1 = manager.open_file_face(&path, 1).expect("face 1");
        assert_eq!(manager.stats().disk_reads, 1, "同一 TTC 的两个 face 只读盘一次");
        assert!(Arc::ptr_eq(f0.blob().unwrap(), f1.blob().unwrap()));
        assert_eq!(f0.otf_capability().gsub[0].lang_syses[0].features, ["liga"]);
        assert_eq!(f1.otf_capability().gsub[0].lang_syses[0].features, ["calt"]);
        assert!(matches!(
            manager.open_file_face(&path, 2),
            Err(FontDbSourceError::MissingFace { face_index: 2, .. })
        ));
    }

    #[test]
    #[cfg(all(any(windows, unix), not(miri)))]
    fn large_fixture_font_uses_readonly_file_mapping_with_zero_private_commit() {
        // 1. 临时目录内的大文件必须被守卫跳过映射，避免 Windows TempDir 删除冲突。
        let dir = tempfile::tempdir().expect("tempdir");
        let temp_font = dir.path().join("big_temp.ttf");
        assert!(!should_mmap_font_file(&temp_font, FONT_MMAP_MIN_BYTES * 2));

        // 2. 非临时目录且达到阈值的大字体 fixture 走只读文件映射（0 字节私有 Commit）。
        let path = neomacs_test_fonts::mplus_1_code_thin();
        let file_len = std::fs::metadata(&path).expect("fixture metadata").len() as usize;
        if file_len >= FONT_MMAP_MIN_BYTES && font_mmap_enabled() && should_mmap_font_file(&path, file_len) {
            let manager = make_isolated_manager();
            let record = manager.open_file_face(&path, 0).expect("open large fixture");
            assert_eq!(manager.heap().mapped_file_bytes(), file_len);
            assert_eq!(
                manager.heap().stats().committed_bytes,
                0,
                "大字体只读文件映射不应产生 MEM_PRIVATE 私有提交"
            );
            assert_eq!(manager.stats().heap_font_file_bytes, file_len);
            drop(record);
            let _ = manager.release_critical();
            assert_eq!(manager.heap().mapped_file_bytes(), 0);
        }
    }
}
