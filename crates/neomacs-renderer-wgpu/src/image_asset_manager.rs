//! 基于 `neovm-valloc` 域 4 `AssetHeap` 的进程级图片资产管理器。
//!
//! 职责边界：
//! - 统一收口图片文件读盘与编码字节缓存（`AssetMemoryClass::ImageEncoded`），结合跨平台
//!   `FontFileIdentity`（Unix `dev/ino/ctime/mtime/len`；Windows `size/creation/last_write/attr`）
//!   校验，消除 `image_probe`（多页 TIFF）→ `decode_file` → `DecodeFailureSource` →
//!   `query_file_intrinsic_extent`（SVG）→ 工具栏/CPU 后端的多重重复 `std::fs::read`。
//! - 为解码后的静态图像上传缓冲与动画帧序列（`ImageSequenceCache` / `GifStream`）提供
//!   域 4 托管的不可变像素缓冲 [`ImagePixelBuffer`]（`AssetMemoryClass::ImageDecoded`），
//!   释放后回到 `AssetHeap` 热池零 syscall 复用，并在淘汰、`(clear-image-cache)` 或
//!   两级内存压力回调时真实 `decommit` 归还物理页给操作系统。

use std::hash::{Hash, Hasher};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use image::{ColorType, DynamicImage, ImageDecoder};
use neomacs_display_protocol::image::EncodedBytes;
use neomacs_font_materializer::FontFileIdentity;
use neovm_valloc::{
    AssetAllocError, AssetBytes, AssetBytesMut, AssetHeap, AssetMemoryClass, AssetScavengeReport,
};
use parking_lot::{Mutex, RwLock};
use quick_cache::unsync::{Cache as UnsyncCache, DefaultLifecycle};
use quick_cache::{OptionsBuilder, Weighter};
use rustc_hash::FxBuildHasher;
use weak_table::WeakValueHashMap;

/// 默认编码字节热 LRU 总上限（32 MiB）。
const DEFAULT_HOT_ENCODED_BUDGET_BYTES: usize = 32 * 1024 * 1024;
/// 单个图片文件进入编码热 LRU 的上限（16 MiB）；超出该阈值仍通过 `AssetHeap` 一次性读入，
/// 但不常驻热 LRU，防止单张巨图挤出全部常规缓存。
const DEFAULT_MAX_SINGLE_CACHED_BYTES: usize = 16 * 1024 * 1024;

/// 零拷贝编码图片源句柄：磁盘文件直接共享域 4 `Arc<AssetBytes>`，
/// `:data` 内联图直接共享协议层 `EncodedBytes`，彻底消除 `decode_file` 里的整文件 `copy_of`。
#[derive(Clone)]
pub(crate) enum ImageSourceBytes {
    Asset(Arc<AssetBytes>),
    Encoded(EncodedBytes),
}

impl ImageSourceBytes {
    #[inline]
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Asset(bytes) => bytes.as_slice(),
            Self::Encoded(bytes) => bytes.as_slice(),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.as_slice().len()
    }
}

impl Deref for ImageSourceBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for ImageSourceBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl From<Arc<AssetBytes>> for ImageSourceBytes {
    #[inline]
    fn from(bytes: Arc<AssetBytes>) -> Self {
        Self::Asset(bytes)
    }
}

impl From<EncodedBytes> for ImageSourceBytes {
    #[inline]
    fn from(bytes: EncodedBytes) -> Self {
        Self::Encoded(bytes)
    }
}

impl From<&EncodedBytes> for ImageSourceBytes {
    #[inline]
    fn from(bytes: &EncodedBytes) -> Self {
        Self::Encoded(bytes.clone())
    }
}

impl From<&ImageSourceBytes> for ImageSourceBytes {
    #[inline]
    fn from(bytes: &ImageSourceBytes) -> Self {
        bytes.clone()
    }
}

impl PartialEq for ImageSourceBytes {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for ImageSourceBytes {}

impl Hash for ImageSourceBytes {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl std::fmt::Debug for ImageSourceBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Asset(bytes) => f
                .debug_struct("ImageSourceBytes::Asset")
                .field("len", &bytes.len())
                .finish(),
            Self::Encoded(bytes) => f
                .debug_struct("ImageSourceBytes::Encoded")
                .field("len", &bytes.len())
                .finish(),
        }
    }
}

/// 不可变像素缓冲：支持域 4 `AssetHeap::ImageDecoded` 托管与零拷贝接管第三方库已分配的 `Vec<u8>`。
///
/// - 长期驻留缓存（动图序列帧、CPU 图像表）与直接原地解码/SVG 渲染产物落入 `Asset(Arc<AssetBytes>)`；
/// - 第三方解码器已经产出且短命上传后即销毁的 `Vec<u8>` 通过 [`Self::from_owned_vec_zero_copy`]
///   零拷贝移动进入 `SharedVec(Arc<Vec<u8>>)`，杜绝无意义的二次 `memcpy`；
/// - `Clone` 永远是 O(1) 原子引用计数递增，动画帧播放与 `realize_bitmap` 原尺寸快路径全程零拷贝。
#[derive(Clone)]
pub enum ImagePixelBuffer {
    /// 域 4 `AssetHeap` 托管的大块/Bitfit 不可变像素内存。
    Asset(Arc<AssetBytes>),
    /// 零拷贝接管的 `Vec<u8>`（避免对第三方库产物做二次拷贝或作为硬配额兜底）。
    SharedVec(Arc<Vec<u8>>),
}

impl ImagePixelBuffer {
    /// 将已有像素切片拷贝进入全局 `AssetHeap`（`ImageDecoded`）。
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        Self::from_slice_in(AssetHeap::global_arc(), bytes)
    }

    /// 将已有像素切片拷贝进入指定 `AssetHeap`（`ImageDecoded`）。
    #[must_use]
    pub fn from_slice_in(heap: &Arc<AssetHeap>, bytes: &[u8]) -> Self {
        if bytes.is_empty() {
            return Self::Asset(Arc::new(AssetBytes::empty(AssetMemoryClass::ImageDecoded)));
        }
        match heap.copy_from_slice(bytes, AssetMemoryClass::ImageDecoded) {
            Ok(asset) => Self::Asset(Arc::new(asset)),
            Err(_) => Self::SharedVec(Arc::new(bytes.to_vec())),
        }
    }

    /// 将需要长期常驻缓存（如动图帧序列）的 `Vec<u8>` 迁入全局 `AssetHeap`（`ImageDecoded`）。
    #[must_use]
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self::from_vec_in(AssetHeap::global_arc(), bytes)
    }

    /// 将需要长期常驻缓存的 `Vec<u8>` 迁入指定 `AssetHeap`（`ImageDecoded`）。
    #[must_use]
    pub fn from_vec_in(heap: &Arc<AssetHeap>, bytes: Vec<u8>) -> Self {
        if bytes.is_empty() {
            return Self::Asset(Arc::new(AssetBytes::empty(AssetMemoryClass::ImageDecoded)));
        }
        match heap.copy_from_slice(&bytes, AssetMemoryClass::ImageDecoded) {
            Ok(asset) => Self::Asset(Arc::new(asset)),
            Err(_) => Self::SharedVec(Arc::new(bytes)),
        }
    }

    /// 零拷贝接管第三方解码器已分配的 `Vec<u8>`（仅移动三字指针，绝不复制像素字节）。
    #[inline]
    #[must_use]
    pub fn from_owned_vec_zero_copy(bytes: Vec<u8>) -> Self {
        Self::SharedVec(Arc::new(bytes))
    }

    /// 直接封装已有的 `Arc<AssetBytes>`（零拷贝）。
    #[inline]
    #[must_use]
    pub fn from_asset_bytes(bytes: Arc<AssetBytes>) -> Self {
        Self::Asset(bytes)
    }

    /// 仅在确实需要原地改写像素（如启发式 mask 或缩放/旋转）时转为可写 `Vec<u8>`；
    /// 若当前是独占的 `SharedVec`，零拷贝解包直接复用原缓冲。
    #[must_use]
    pub fn into_mut_vec(self) -> Vec<u8> {
        match self {
            Self::SharedVec(arc) => Arc::try_unwrap(arc).unwrap_or_else(|shared| (*shared).clone()),
            Self::Asset(bytes) => bytes.as_slice().to_vec(),
        }
    }

    /// 在全局 `AssetHeap` 中预分配可写像素缓冲，供无二次拷贝填充后冻结。
    pub fn try_alloc_mut(len: usize) -> Result<AssetBytesMut, AssetAllocError> {
        AssetHeap::global_arc().alloc_bytes_mut(len, AssetMemoryClass::ImageDecoded)
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Asset(bytes) => bytes.as_slice(),
            Self::SharedVec(bytes) => bytes.as_slice(),
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 是否由域 4 `AssetHeap` 托管（供单测与遥测核对）。
    #[inline]
    #[must_use]
    pub fn is_asset_heap_backed(&self) -> bool {
        matches!(self, Self::Asset(_))
    }
}

/// 直接将光栅图片解码入域 4 `AssetHeap`（`ImageDecoded`）：
/// - `Rgba8`：直接 `decoder.read_image` 写入 `AssetBytesMut`，1 次分配、0 拷贝；
/// - `Rgb8`：在 `4 * N` 大小的 `AssetBytesMut` 后 `3 * N` 区间读入 RGB 后正向无重叠原地扩充为 RGBA8，
///   1 次分配、0 中间 `Vec`；
/// - 其余冷门像素格式（16-bit / Gray / CMYK 等）：走 `DynamicImage::from_decoder` 转换并零拷贝接管。
pub(crate) fn decode_raster_into_asset_heap(data: &[u8]) -> Option<(u32, u32, ImagePixelBuffer)> {
    decode_raster_into_heap(AssetHeap::global_arc(), data)
}

pub(crate) fn decode_raster_into_heap(
    heap: &Arc<AssetHeap>,
    data: &[u8],
) -> Option<(u32, u32, ImagePixelBuffer)> {
    let reader = image::ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .ok()?;
    let decoder = reader.into_decoder().ok()?;
    let (width, height) = decoder.dimensions();
    let pixel_count = (width as usize).checked_mul(height as usize)?;
    let rgba_len = pixel_count.checked_mul(4)?;
    if pixel_count == 0 {
        let rgba = DynamicImage::from_decoder(decoder).ok()?.to_rgba8();
        return Some((
            rgba.width(),
            rgba.height(),
            ImagePixelBuffer::from_owned_vec_zero_copy(rgba.into_raw()),
        ));
    }

    match decoder.color_type() {
        ColorType::Rgba8 if decoder.total_bytes() == rgba_len as u64 => {
            if let Ok(mut buf) = heap.alloc_bytes_mut(rgba_len, AssetMemoryClass::ImageDecoded) {
                decoder.read_image(buf.as_mut_slice()).ok()?;
                return Some((
                    width,
                    height,
                    ImagePixelBuffer::from_asset_bytes(Arc::new(buf.freeze())),
                ));
            }
            let rgba = DynamicImage::from_decoder(decoder).ok()?.to_rgba8();
            Some((
                width,
                height,
                ImagePixelBuffer::from_owned_vec_zero_copy(rgba.into_raw()),
            ))
        }
        ColorType::Rgb8
            if pixel_count
                .checked_mul(3)
                .is_some_and(|rgb_len| decoder.total_bytes() == rgb_len as u64) =>
        {
            if let Ok(mut buf) = heap.alloc_bytes_mut(rgba_len, AssetMemoryClass::ImageDecoded) {
                let slice = buf.as_mut_slice();
                decoder.read_image(&mut slice[pixel_count..rgba_len]).ok()?;
                // 数学不变量：对任意 i ∈ [0, N)，写区间 [4i, 4i+4) 恒满足 4i+3 < N + 3*(i+1)，
                // 因此先读出 [N+3i, N+3i+3) 再写入 [4i, 4i+4) 严格无重叠。
                for i in 0..pixel_count {
                    let src = pixel_count + i * 3;
                    let r = slice[src];
                    let g = slice[src + 1];
                    let b = slice[src + 2];
                    let dst = i * 4;
                    slice[dst] = r;
                    slice[dst + 1] = g;
                    slice[dst + 2] = b;
                    slice[dst + 3] = 255;
                }
                return Some((
                    width,
                    height,
                    ImagePixelBuffer::from_asset_bytes(Arc::new(buf.freeze())),
                ));
            }
            let rgba = DynamicImage::from_decoder(decoder).ok()?.to_rgba8();
            Some((
                width,
                height,
                ImagePixelBuffer::from_owned_vec_zero_copy(rgba.into_raw()),
            ))
        }
        _ => {
            let rgba = DynamicImage::from_decoder(decoder).ok()?.to_rgba8();
            Some((
                rgba.width(),
                rgba.height(),
                ImagePixelBuffer::from_owned_vec_zero_copy(rgba.into_raw()),
            ))
        }
    }
}

impl Deref for ImagePixelBuffer {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for ImagePixelBuffer {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a ImagePixelBuffer {
    type Item = &'a u8;
    type IntoIter = std::slice::Iter<'a, u8>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl PartialEq for ImagePixelBuffer {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for ImagePixelBuffer {}

impl PartialEq<[u8]> for ImagePixelBuffer {
    #[inline]
    fn eq(&self, other: &[u8]) -> bool {
        self.as_slice() == other
    }
}

impl PartialEq<&[u8]> for ImagePixelBuffer {
    #[inline]
    fn eq(&self, other: &&[u8]) -> bool {
        self.as_slice() == *other
    }
}

impl<const N: usize> PartialEq<[u8; N]> for ImagePixelBuffer {
    #[inline]
    fn eq(&self, other: &[u8; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<const N: usize> PartialEq<&[u8; N]> for ImagePixelBuffer {
    #[inline]
    fn eq(&self, other: &&[u8; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<Vec<u8>> for ImagePixelBuffer {
    #[inline]
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<ImagePixelBuffer> for Vec<u8> {
    #[inline]
    fn eq(&self, other: &ImagePixelBuffer) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl std::fmt::Debug for ImagePixelBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Asset(bytes) => f
                .debug_struct("ImagePixelBuffer::Asset")
                .field("len", &bytes.len())
                .finish(),
            Self::SharedVec(bytes) => f
                .debug_struct("ImagePixelBuffer::SharedVec")
                .field("len", &bytes.len())
                .finish(),
        }
    }
}

/// 磁盘编码图片文件载荷（位于域 4 `AssetHeap::ImageEncoded`）。
struct EncodedImageBlob {
    path: PathBuf,
    file_identity: FontFileIdentity,
    bytes: Arc<AssetBytes>,
}

#[derive(Clone, Default)]
struct EncodedBlobWeighter;

impl Weighter<PathBuf, Arc<EncodedImageBlob>> for EncodedBlobWeighter {
    #[inline]
    fn weight(&self, _key: &PathBuf, val: &Arc<EncodedImageBlob>) -> u64 {
        val.bytes.len() as u64
    }
}

type HotEncodedCache = UnsyncCache<
    PathBuf,
    Arc<EncodedImageBlob>,
    EncodedBlobWeighter,
    FxBuildHasher,
    DefaultLifecycle<PathBuf, Arc<EncodedImageBlob>>,
>;

struct HotEncodedLru {
    entries: HotEncodedCache,
    budget_bytes: usize,
}

impl HotEncodedLru {
    fn new(budget_bytes: usize) -> Self {
        let estimated_items = (budget_bytes / (64 * 1024)).clamp(16, 4096);
        let options = OptionsBuilder::new()
            .estimated_items_capacity(estimated_items)
            .weight_capacity(budget_bytes as u64)
            // 允许单文件体积达到 100% 预算并采用 CLOCK/Second-Chance 淘汰，
            // 避免接近预算的大文件被 quick_cache 当作 overweight 静默拒收。
            .hot_allocation(1.0)
            .build()
            .expect("valid hot encoded image cache options");
        Self {
            entries: UnsyncCache::with_options(
                options,
                EncodedBlobWeighter,
                FxBuildHasher::default(),
                DefaultLifecycle::default(),
            ),
            budget_bytes,
        }
    }

    fn total_bytes(&self) -> usize {
        self.entries.weight() as usize
    }

    fn touch(&mut self, blob: &Arc<EncodedImageBlob>) {
        let len = blob.bytes.len();
        if len == 0 || len > self.budget_bytes {
            return;
        }
        if let Some(existing) = self.entries.get(&blob.path)
            && Arc::ptr_eq(existing, blob)
        {
            return;
        }
        self.entries.insert(blob.path.clone(), Arc::clone(blob));
    }

    fn remove_path(&mut self, path: &Path) {
        self.entries.remove(path);
    }

    fn shrink_to_bytes(&mut self, target_bytes: usize) {
        if target_bytes == 0 {
            self.entries.clear();
            return;
        }
        let target = target_bytes.min(self.budget_bytes);
        self.entries.set_capacity(target as u64);
        self.entries.set_capacity(self.budget_bytes as u64);
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// `ImageAssetManager` 运行期可观测统计。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageAssetManagerStats {
    /// 实际从磁盘读取编码图片文件的次数。
    pub disk_reads: u64,
    /// 编码文件缓存命中次数。
    pub encoded_cache_hits: u64,
    /// 当前存活的编码图片对象数。
    pub active_encoded_blobs: usize,
    /// 当前热 LRU 保留的编码图片对象数。
    pub hot_encoded_blobs: usize,
    /// 当前热 LRU 保留的编码字节总量。
    pub hot_encoded_bytes: usize,
    /// 底层 `AssetHeap` 当前活跃的 `ImageEncoded` 字节数。
    pub heap_image_encoded_bytes: usize,
    /// 底层 `AssetHeap` 当前活跃的 `ImageDecoded` 字节数。
    pub heap_image_decoded_bytes: usize,
}

/// 进程级图片资产管理器，由 `neovm-valloc` 域 4 `AssetHeap` 托管编码流与解码像素。
pub struct ImageAssetManager {
    heap: Arc<AssetHeap>,
    blobs_by_path: RwLock<WeakValueHashMap<PathBuf, Weak<EncodedImageBlob>, FxBuildHasher>>,
    hot_encoded: Mutex<HotEncodedLru>,
    max_single_cached_bytes: usize,
    disk_reads: AtomicU64,
    encoded_cache_hits: AtomicU64,
}

impl std::fmt::Debug for ImageAssetManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageAssetManager")
            .field("stats", &self.stats())
            .finish()
    }
}

static GLOBAL_IMAGE_ASSET_MANAGER: OnceLock<ImageAssetManager> = OnceLock::new();

impl ImageAssetManager {
    /// 返回进程全局 `ImageAssetManager` 单例（共享 `AssetHeap::global_arc()`）。
    pub fn global() -> &'static Self {
        GLOBAL_IMAGE_ASSET_MANAGER
            .get_or_init(|| Self::new(Arc::clone(AssetHeap::global_arc())))
    }

    /// 使用指定 `AssetHeap` 构造独立实例（供单测隔离使用）。
    #[must_use]
    pub fn new(heap: Arc<AssetHeap>) -> Self {
        Self::with_budget(
            heap,
            DEFAULT_HOT_ENCODED_BUDGET_BYTES,
            DEFAULT_MAX_SINGLE_CACHED_BYTES,
        )
    }

    /// 使用自定义热缓存总上限与单文件缓存上限构造实例。
    #[must_use]
    pub fn with_budget(
        heap: Arc<AssetHeap>,
        hot_encoded_budget_bytes: usize,
        max_single_cached_bytes: usize,
    ) -> Self {
        Self {
            heap,
            blobs_by_path: RwLock::new(WeakValueHashMap::with_hasher(FxBuildHasher::default())),
            hot_encoded: Mutex::new(HotEncodedLru::new(hot_encoded_budget_bytes)),
            max_single_cached_bytes,
            disk_reads: AtomicU64::new(0),
            encoded_cache_hits: AtomicU64::new(0),
        }
    }

    /// 返回底层 `AssetHeap`。
    #[inline]
    #[must_use]
    pub fn heap(&self) -> &Arc<AssetHeap> {
        &self.heap
    }

    /// 读取当前可观测统计。
    #[must_use]
    pub fn stats(&self) -> ImageAssetManagerStats {
        let active_encoded_blobs = self.blobs_by_path.read().values().count();
        let (hot_encoded_blobs, hot_encoded_bytes) = {
            let hot = self.hot_encoded.lock();
            (hot.entries.len(), hot.total_bytes())
        };
        ImageAssetManagerStats {
            disk_reads: self.disk_reads.load(Ordering::Relaxed),
            encoded_cache_hits: self.encoded_cache_hits.load(Ordering::Relaxed),
            active_encoded_blobs,
            hot_encoded_blobs,
            hot_encoded_bytes,
            heap_image_encoded_bytes: self.heap.live_bytes_for(AssetMemoryClass::ImageEncoded),
            heap_image_decoded_bytes: self.heap.live_bytes_for(AssetMemoryClass::ImageDecoded),
        }
    }

    /// 读取（或零 I/O 复用缓存的）磁盘图片编码字节，底层直接托管于 `AssetHeap::ImageEncoded`。
    ///
    /// 通过 `FontFileIdentity` 强校验磁盘文件是否已被覆写/替换：若文件变更则自动淘汰旧缓存
    /// 重新读盘，若读取期间发生并发写入则不写入全局缓存，确保 GNU `(image-flush)` 与文件替换一致。
    pub fn read_encoded_file(&self, path: &Path) -> std::io::Result<Arc<AssetBytes>> {
        self.read_encoded_file_with_limit(path, usize::MAX)
    }

    /// 带最大字节上限读取编码图片文件（供 SVG 相对引用等有明确大小上限的路径使用）。
    ///
    /// 若文件实际体积超过 `max_bytes`，直接返回 `ErrorKind::InvalidData` 而不分配超额缓冲。
    pub fn read_encoded_file_with_limit(
        &self,
        path: &Path,
        max_bytes: usize,
    ) -> std::io::Result<Arc<AssetBytes>> {
        let identity_before = FontFileIdentity::for_file(path);
        if let Some(id) = &identity_before
            && let Some(blob) = self.lookup_valid_blob(path, id)
        {
            if blob.bytes.len() > max_bytes {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "image file exceeds size limit ({} > {})",
                        blob.bytes.len(),
                        max_bytes
                    ),
                ));
            }
            self.encoded_cache_hits.fetch_add(1, Ordering::Relaxed);
            if blob.bytes.len() <= self.max_single_cached_bytes {
                self.hot_encoded.lock().touch(&blob);
            }
            return Ok(Arc::clone(&blob.bytes));
        }

        let asset_bytes = self.read_file_into_asset_heap(path, max_bytes)?;
        self.disk_reads.fetch_add(1, Ordering::Relaxed);
        let bytes = Arc::new(asset_bytes);

        let identity_after = FontFileIdentity::for_file(path);
        if let (Some(before), Some(after)) = (identity_before, identity_after)
            && before == after
            && bytes.len() <= self.max_single_cached_bytes
        {
            let blob = Arc::new(EncodedImageBlob {
                path: path.to_path_buf(),
                file_identity: before,
                bytes: Arc::clone(&bytes),
            });
            self.blobs_by_path
                .write()
                .insert(path.to_path_buf(), Arc::clone(&blob));
            self.hot_encoded.lock().touch(&blob);
        }

        Ok(bytes)
    }

    /// 显式使指定磁盘路径的编码缓存失效（例如单图 flush 或文件被外部替换）。
    pub fn invalidate_file(&self, path: &Path) {
        self.blobs_by_path.write().remove(path);
        self.hot_encoded.lock().remove_path(path);
    }

    /// 将解码后的像素切片托管到该管理器所属的 `AssetHeap`（`ImageDecoded`）。
    #[must_use]
    pub fn store_decoded_pixels(&self, rgba: &[u8]) -> ImagePixelBuffer {
        ImagePixelBuffer::from_slice_in(&self.heap, rgba)
    }

    /// 非临界内存压力回调（Tier 1）：编码热缓存减半、清理死弱引用、空闲回收 `AssetHeap`。
    pub fn release_noncritical(&self) -> AssetScavengeReport {
        {
            let mut hot = self.hot_encoded.lock();
            let target = hot.total_bytes() / 2;
            hot.shrink_to_bytes(target);
        }
        self.blobs_by_path.write().remove_expired();
        self.heap.scavenge_idle()
    }

    /// 临界内存压力回调 / `(clear-image-cache)` 联动（Tier 2）：
    /// 清空全部编码热缓存与弱引用索引，并强制 `AssetHeap` 激进 `decommit` 归还物理页。
    pub fn release_critical(&self) -> AssetScavengeReport {
        self.hot_encoded.lock().clear();
        self.blobs_by_path.write().clear();
        self.heap.scavenge_aggressive()
    }

    fn lookup_valid_blob(
        &self,
        path: &Path,
        identity: &FontFileIdentity,
    ) -> Option<Arc<EncodedImageBlob>> {
        let stale = {
            let guard = self.blobs_by_path.read();
            match guard.get(path) {
                Some(blob) if &blob.file_identity == identity => return Some(blob),
                Some(_) => true,
                None => false,
            }
        };
        if stale {
            self.blobs_by_path.write().remove(path);
            self.hot_encoded.lock().remove_path(path);
        }
        None
    }

    fn read_file_into_asset_heap(
        &self,
        path: &Path,
        max_bytes: usize,
    ) -> std::io::Result<AssetBytes> {
        let mut file = std::fs::File::open(path)?;
        let meta_len = file.metadata()?.len();
        let expected_len = usize::try_from(meta_len).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("image file size {meta_len} overflows usize"),
            )
        })?;
        if expected_len > max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("image file size {expected_len} exceeds limit {max_bytes}"),
            ));
        }
        if expected_len == 0 {
            return self
                .heap
                .alloc_bytes_mut(0, AssetMemoryClass::ImageEncoded)
                .map(|b| b.freeze())
                .map_err(map_alloc_to_io);
        }

        let mut buf = self
            .heap
            .alloc_bytes_mut(expected_len, AssetMemoryClass::ImageEncoded)
            .map_err(map_alloc_to_io)?;
        let mut filled = 0usize;
        while filled < expected_len {
            let n = file.read(&mut buf.as_mut_slice()[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        // 处理并发追加导致文件实际长度大于 metadata().len() 的情形。
        let mut extra = [0u8; 1];
        if filled == expected_len && file.read(&mut extra)? > 0 {
            drop(buf);
            file.seek(SeekFrom::Start(0))?;
            let mut fallback = Vec::new();
            let read_cap = (max_bytes as u64).saturating_add(1);
            file.take(read_cap).read_to_end(&mut fallback)?;
            if fallback.len() > max_bytes {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("image file exceeds limit {max_bytes}"),
                ));
            }
            return self
                .heap
                .copy_from_slice(&fallback, AssetMemoryClass::ImageEncoded)
                .map_err(map_alloc_to_io);
        }
        if filled < expected_len {
            buf.truncate(filled);
        }
        Ok(buf.freeze())
    }
}

fn map_alloc_to_io(err: AssetAllocError) -> std::io::Error {
    match err {
        AssetAllocError::Io(io) => io,
        AssetAllocError::QuotaExceeded { .. } => {
            std::io::Error::new(std::io::ErrorKind::OutOfMemory, err.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neovm_valloc::AssetHeapConfig;

    fn make_isolated_manager(
        hot_budget: usize,
        max_single: usize,
    ) -> (Arc<AssetHeap>, ImageAssetManager) {
        let heap = Arc::new(AssetHeap::new(AssetHeapConfig::default()));
        let manager = ImageAssetManager::with_budget(Arc::clone(&heap), hot_budget, max_single);
        (heap, manager)
    }

    #[test]
    fn encoded_file_reads_once_and_invalidates_on_change() {
        let (_heap, manager) = make_isolated_manager(1024 * 1024, 512 * 1024);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sample.png");
        let v1 = vec![0x89u8; 32 * 1024];
        std::fs::write(&path, &v1).unwrap();

        let b1 = manager.read_encoded_file(&path).expect("first read");
        let b2 = manager.read_encoded_file(&path).expect("cached hit");
        assert!(Arc::ptr_eq(&b1, &b2));
        assert_eq!(manager.stats().disk_reads, 1);
        assert_eq!(manager.stats().encoded_cache_hits, 1);
        assert!(manager.stats().heap_image_encoded_bytes >= v1.len());

        // 文件被替换为不同内容和长度后，必须自动失效并重新读盘。
        let v2 = vec![0x42u8; 48 * 1024];
        std::fs::write(&path, &v2).unwrap();
        let b3 = manager.read_encoded_file(&path).expect("reloaded");
        assert_eq!(b3.len(), v2.len());
        assert_eq!(b3[0], 0x42);
        assert_eq!(manager.stats().disk_reads, 2);
    }

    #[test]
    fn hot_lru_budget_and_oversized_file_policy() {
        let (_heap, manager) = make_isolated_manager(128 * 1024, 96 * 1024);
        let dir = tempfile::tempdir().expect("tempdir");
        let p1 = dir.path().join("a.bin");
        let p2 = dir.path().join("b.bin");
        let p_big = dir.path().join("big.bin");
        std::fs::write(&p1, vec![1u8; 80 * 1024]).unwrap();
        std::fs::write(&p2, vec![2u8; 80 * 1024]).unwrap();
        std::fs::write(&p_big, vec![3u8; 120 * 1024]).unwrap();

        let _ = manager.read_encoded_file(&p1).unwrap();
        let _ = manager.read_encoded_file(&p2).unwrap();
        // 总预算 128 KiB，两个 80 KiB 文件只能保留最新的 1 个在热 LRU 中。
        assert_eq!(manager.stats().hot_encoded_blobs, 1);
        assert_eq!(manager.stats().hot_encoded_bytes, 80 * 1024);

        // 单文件超限（120 KiB > 96 KiB）不常驻热 LRU，也不挤出已有热项。
        {
            let big = manager.read_encoded_file(&p_big).unwrap();
            assert_eq!(big.len(), 120 * 1024);
        }
        assert_eq!(manager.stats().hot_encoded_blobs, 1);
        assert_eq!(manager.stats().hot_encoded_bytes, 80 * 1024);
    }

    #[test]
    fn decoded_pixel_buffer_and_two_tier_pressure_release() {
        let (heap, manager) = make_isolated_manager(1024 * 1024, 512 * 1024);
        let dir = tempfile::tempdir().expect("tempdir");
        let p1 = dir.path().join("img1.bin");
        let p2 = dir.path().join("img2.bin");
        std::fs::write(&p1, vec![7u8; 64 * 1024]).unwrap();
        std::fs::write(&p2, vec![8u8; 64 * 1024]).unwrap();

        let _ = manager.read_encoded_file(&p1).unwrap();
        let _ = manager.read_encoded_file(&p2).unwrap();
        assert_eq!(manager.stats().hot_encoded_blobs, 2);

        {
            let pixels = manager.store_decoded_pixels(&vec![0xAAu8; 256 * 1024]);
            assert!(pixels.is_asset_heap_backed());
            assert!(heap.live_bytes_for(AssetMemoryClass::ImageDecoded) >= 256 * 1024);
        }
        assert_eq!(heap.live_bytes_for(AssetMemoryClass::ImageDecoded), 0);

        // Tier 1：热 LRU 减半。
        let _ = manager.release_noncritical();
        assert_eq!(manager.stats().hot_encoded_blobs, 1);

        // Tier 2：彻底清空并归还物理页。
        let _ = manager.release_critical();
        assert_eq!(manager.stats().hot_encoded_blobs, 0);
        assert_eq!(manager.stats().active_encoded_blobs, 0);
        assert_eq!(heap.live_bytes_for(AssetMemoryClass::ImageEncoded), 0);
    }

    #[test]
    fn size_limit_rejects_oversized_files_before_allocating() {
        let (_heap, manager) = make_isolated_manager(1024 * 1024, 512 * 1024);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("too_big.bin");
        std::fs::write(&path, vec![9u8; 2048]).unwrap();

        let err = manager
            .read_encoded_file_with_limit(&path, 1024)
            .expect_err("must reject over limit");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(manager.stats().disk_reads, 0);
    }

    #[test]
    fn direct_rgb8_and_rgba8_decode_land_directly_in_asset_heap() {
        let heap = Arc::new(AssetHeap::new(AssetHeapConfig::default()));

        // 构造 4x3 RGB8 PNG（验证原地非重叠 RGB8 -> RGBA8 扩充逐像素准确）
        let mut rgb_png = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut rgb_png, 4, 3);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            let raw: Vec<u8> = (0..(4 * 3))
                .flat_map(|i| [(i * 17) as u8, (i * 31) as u8, (i * 53) as u8])
                .collect();
            writer.write_image_data(&raw).unwrap();
        }
        let (w, h, pixels) = decode_raster_into_heap(&heap, &rgb_png).expect("decode RGB8 PNG");
        assert_eq!((w, h), (4, 3));
        assert!(pixels.is_asset_heap_backed());
        assert!(heap.live_bytes_for(AssetMemoryClass::ImageDecoded) >= 4 * 3 * 4);
        for i in 0..(4 * 3) {
            assert_eq!(
                &pixels[i * 4..i * 4 + 4],
                &[(i * 17) as u8, (i * 31) as u8, (i * 53) as u8, 255]
            );
        }

        // 构造 2x2 RGBA8 PNG
        let mut rgba_png = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut rgba_png, 2, 2);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            let raw = vec![
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            ];
            writer.write_image_data(&raw).unwrap();
        }
        let (w2, h2, pixels2) =
            decode_raster_into_heap(&heap, &rgba_png).expect("decode RGBA8 PNG");
        assert_eq!((w2, h2), (2, 2));
        assert!(pixels2.is_asset_heap_backed());
        assert_eq!(
            pixels2.as_slice(),
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        );
    }
}
