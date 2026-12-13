//! Windows native font catalog adapter.
//!
//! DirectWrite owns installed-font visibility and range fallback. Shared GNU
//! fontset ordering and style scoring remain in the parent module.

mod catalog;
mod glyph_metrics;
pub(crate) use glyph_metrics::DirectWriteFaceCache;
#[cfg(test)]
pub(crate) use glyph_metrics::exact_directwrite_face_opens;

use super::native_asset_cache::NativeFontAssetCache;
use super::{
    FontBackend, FontCandidate, FontCandidateQuery, FontCandidateScope, FontCoveragePages,
    FontFamilyName, PlatformFontCandidate, PlatformFontCandidateLocator, PlatformFontDesignMetrics,
    PlatformFontMatch, PlatformFontMetadata, RequiredFontCoverage, TextDirection,
};
use dwrote::{
    Font, FontCollection, FontFaceType, FontFallback, FontFamily, FontStretch, FontStyle,
    FontWeight, InformationalStringId, TextAnalysisSource, TextAnalysisSourceMethods,
};
use neomacs_display_protocol::font::{FontBackendKind, FontVariationCoord, ResolvedFontIdentity};
use neovm_core::face::{FontSlant, FontWidth};
use std::borrow::Cow;
use rustc_hash::FxHashMap;
use std::collections::HashMap;
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};
use winapi::Interface;
use winapi::shared::winerror::{ERROR_INSUFFICIENT_BUFFER, HRESULT_FROM_WIN32, S_OK};
use winapi::um::dwrite::IDWriteLocalizedStrings;
use winapi::um::dwrite_1::{DWRITE_UNICODE_RANGE, IDWriteFontFace1};
use wio::com::ComPtr;

/// Bounded per-font coverage key (character coverage does not depend on
/// variation coordinates).
type DirectWriteCoverageKey = (Option<String>, u32, Option<String>);

/// DirectWrite adapter for native Windows matching and system fallback.
#[derive(Debug, Default)]
pub struct DirectWriteBackend {
    catalog: catalog::DirectWriteCatalogMonitor,
    native_assets: NativeFontAssetCache,
    /// Per-backend bounded coverage bitmaps (`FontCoveragePages`) populated
    /// once per opened font via `IDWriteFontFace1::GetUnicodeRanges`, cleared
    /// on every catalog generation bump.
    opened_charsets: Mutex<HashMap<DirectWriteCoverageKey, Option<Arc<FontCoveragePages>>>>,
}

/// 单个 DirectWrite 字体面的一次性索引条目：
/// 首次枚举时仅调一次 `create_font_face()`，同时提取候选元数据、精确 Unicode 覆盖位图与 design metrics，
/// 彻底消除字符回退与家族查询时的反复 COM / `CreateFileW` 开销。
#[derive(Debug)]
struct CachedDirectWriteCandidate {
    candidate: FontCandidate,
    coverage: Option<Arc<FontCoveragePages>>,
    design_metrics: Option<PlatformFontDesignMetrics>,
}

#[derive(Debug)]
struct CachedDirectWriteFamily {
    entries: Vec<CachedDirectWriteCandidate>,
    prefers_monospace: bool,
}

#[derive(Debug)]
struct CachedDirectWriteAllCatalog {
    entries: Vec<CachedDirectWriteCandidate>,
    /// 全部系统字体 Unicode 覆盖位图的并集；当 `complete == true` 时可用于 O(1) 短路未覆盖字符。
    union_coverage: FontCoveragePages,
    complete: bool,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct NativeFallbackCacheKey {
    base_family: String,
    text: String,
    locale: Option<String>,
    weight: u16,
    slant: u16,
    width: u16,
    direction: u8,
}

const NATIVE_FALLBACK_CACHE_CAP: usize = 2048;

#[derive(Debug, Default)]
struct ProcessDirectWriteCatalogCache {
    generation: u64,
    families: FxHashMap<String, Option<Arc<CachedDirectWriteFamily>>>,
    all_catalog: Option<Arc<CachedDirectWriteAllCatalog>>,
    generic_families: FxHashMap<String, Option<String>>,
    design_metrics: FxHashMap<DirectWriteCoverageKey, Option<PlatformFontDesignMetrics>>,
    coverage_by_key: FxHashMap<DirectWriteCoverageKey, Option<Arc<FontCoveragePages>>>,
    native_fallbacks: FxHashMap<NativeFallbackCacheKey, Option<FontCandidate>>,
}

impl ProcessDirectWriteCatalogCache {
    fn sync_generation(&mut self, generation: u64) {
        if self.generation != generation {
            self.clear();
            self.generation = generation;
        }
    }

    fn clear(&mut self) {
        self.families.clear();
        self.all_catalog = None;
        self.generic_families.clear();
        self.design_metrics.clear();
        self.coverage_by_key.clear();
        self.native_fallbacks.clear();
    }

    fn record_entry_metadata(&mut self, entry: &CachedDirectWriteCandidate) {
        let id = &entry.candidate.matched.identity;
        let key: DirectWriteCoverageKey = (
            id.file_path.clone(),
            id.file_face_index(),
            id.postscript_name.clone(),
        );
        self.design_metrics
            .entry(key.clone())
            .or_insert(entry.design_metrics);
        self.coverage_by_key
            .entry(key)
            .or_insert_with(|| entry.coverage.clone());
    }
}

fn shared_dw_cache() -> &'static Mutex<ProcessDirectWriteCatalogCache> {
    static CACHE: OnceLock<Mutex<ProcessDirectWriteCatalogCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ProcessDirectWriteCatalogCache::default()))
}

fn face_coverage_pages(face: &dwrote::FontFace) -> Option<FontCoveragePages> {
    let mut face1_ptr = ptr::null_mut();
    // SAFETY: `face.as_ptr()` 为有效的 COM `IDWriteFontFace`；成功时转移所有权到 `ComPtr`。
    let qi_hr =
        unsafe { (*face.as_ptr()).QueryInterface(&IDWriteFontFace1::uuidof(), &mut face1_ptr) };
    if qi_hr != S_OK || face1_ptr.is_null() {
        return None;
    }
    let face1 = unsafe { ComPtr::from_raw(face1_ptr as *mut IDWriteFontFace1) };
    let mut actual_count: u32 = 0;
    let size_hr = unsafe { face1.GetUnicodeRanges(0, ptr::null_mut(), &mut actual_count) };
    if size_hr != S_OK && size_hr != HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER) {
        return None;
    }
    let mut pages = FontCoveragePages::default();
    if actual_count == 0 {
        return Some(pages);
    }
    let mut ranges = vec![DWRITE_UNICODE_RANGE { first: 0, last: 0 }; actual_count as usize];
    let mut filled_count: u32 = 0;
    let read_hr =
        unsafe { face1.GetUnicodeRanges(actual_count, ranges.as_mut_ptr(), &mut filled_count) };
    if read_hr != S_OK {
        return None;
    }
    let filled = (filled_count as usize).min(ranges.len());
    for range in &ranges[..filled] {
        pages.insert_range(range.first, range.last);
    }
    Some(pages)
}

fn cached_entry_from_font(font: Font) -> Option<CachedDirectWriteCandidate> {
    let face = font.create_font_face();
    let files = face.files().ok()?;
    let [file] = files.as_slice() else {
        return None;
    };
    let face_type = face.get_type();
    let Some(replay) = DirectWriteReplaySource::classify(file.font_file_path().ok(), face_type)
    else {
        tracing::warn!(
            target: "font_boundary",
            family = %font.family_name(),
            ?face_type,
            "URL-less DirectWrite stream format cannot be replayed by the shared font materializer"
        );
        return None;
    };
    let variations = font_variations(&face)?;
    let postscript_name = font.informational_string(InformationalStringId::PostscriptName);
    let spacing = if font.is_monospace().unwrap_or_default() {
        100
    } else {
        0
    };
    let width = from_directwrite_stretch(font.stretch());
    let metadata = PlatformFontMetadata {
        foundry: None,
        family: font.family_name(),
        weight: Some(font.weight().to_u32().clamp(1, u32::from(u16::MAX)) as u16),
        slant: match font.style() {
            FontStyle::Italic => FontSlant::Italic,
            FontStyle::Oblique => FontSlant::Oblique,
            FontStyle::Normal => FontSlant::Normal,
        },
        width: Some(width),
        spacing: Some(spacing),
        design_metrics: None,
        size: replay.size(),
    };
    let matched = match replay {
        DirectWriteReplaySource::File(path) => PlatformFontCandidate::from_platform_file(
            FontBackendKind::DirectWrite,
            &path,
            face.get_index(),
            postscript_name,
            variations,
            metadata,
        )?,
        DirectWriteReplaySource::NativeOutline => PlatformFontCandidate {
            identity: directwrite_native_identity(
                &font,
                face.get_index(),
                postscript_name,
                variations,
            ),
            locator: PlatformFontCandidateLocator::Native,
            metadata,
        },
    };
    let coverage = face_coverage_pages(&face).map(Arc::new);
    let design_metrics = font_design_metrics(&face);
    Some(CachedDirectWriteCandidate {
        candidate: FontCandidate { matched },
        coverage,
        design_metrics,
    })
}

fn entry_supports_required(
    entry: &CachedDirectWriteCandidate,
    required: &RequiredFontCoverage,
) -> bool {
    let mut chars = required.chars();
    let Some(first) = chars.next() else {
        return true;
    };
    if let Some(pages) = entry.coverage.as_ref() {
        if !pages.has_char(first) {
            return false;
        }
        return chars.all(|ch| pages.has_char(ch));
    }
    // 极少数不支持 IDWriteFontFace1::GetUnicodeRanges 的字体回落到精确查询。
    find_font(
        entry.candidate.matched.family(),
        &entry.candidate.matched.identity,
    )
    .is_some_and(|font| font_supports_required(&font, required))
}

impl DirectWriteBackend {
    fn cached_family(&self, family_name: &str) -> Option<Arc<CachedDirectWriteFamily>> {
        let catalog_gen = self.published_catalog_generation();
        let key = family_name.to_ascii_lowercase();
        {
            let mut cache = shared_dw_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cache.sync_generation(catalog_gen);
            if let Some(hit) = cache.families.get(&key) {
                return hit.clone();
            }
        }
        // 在锁外执行 DirectWrite 查询，避免阻塞并发线程。
        let built = FontCollection::system()
            .font_family_by_name(family_name)
            .ok()
            .flatten()
            .map(|family| {
                let prefers_monospace = family
                    .font(0)
                    .ok()
                    .and_then(|font| font.is_monospace())
                    .unwrap_or_default();
                let entries: Vec<CachedDirectWriteCandidate> = (0..family.get_font_count())
                    .filter_map(|index| family.font(index).ok())
                    .filter_map(cached_entry_from_font)
                    .collect();
                Arc::new(CachedDirectWriteFamily {
                    entries,
                    prefers_monospace,
                })
            });
        let mut cache = shared_dw_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.sync_generation(catalog_gen);
        if let Some(ref fam) = built {
            for entry in &fam.entries {
                cache.record_entry_metadata(entry);
            }
        }
        cache.families.insert(key, built.clone());
        built
    }

    fn cached_all_catalog(&self) -> Arc<CachedDirectWriteAllCatalog> {
        let catalog_gen = self.published_catalog_generation();
        {
            let mut cache = shared_dw_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cache.sync_generation(catalog_gen);
            if let Some(all) = cache.all_catalog.as_ref() {
                return Arc::clone(all);
            }
        }
        let mut entries = Vec::new();
        let mut union_coverage = FontCoveragePages::default();
        let mut complete = true;
        for family in FontCollection::system().families_iter() {
            for index in 0..family.get_font_count() {
                let Ok(font) = family.font(index) else {
                    continue;
                };
                if let Some(entry) = cached_entry_from_font(font) {
                    if let Some(pages) = entry.coverage.as_ref() {
                        union_coverage.merge_from(pages);
                    } else {
                        complete = false;
                    }
                    entries.push(entry);
                }
            }
        }
        let built = Arc::new(CachedDirectWriteAllCatalog {
            entries,
            union_coverage,
            complete,
        });
        let mut cache = shared_dw_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.sync_generation(catalog_gen);
        for entry in &built.entries {
            cache.record_entry_metadata(entry);
        }
        cache.all_catalog = Some(Arc::clone(&built));
        built
    }
}

impl FontBackend for DirectWriteBackend {
    fn kind(&self) -> FontBackendKind {
        FontBackendKind::DirectWrite
    }

    fn list_families(&self) -> Vec<FontFamilyName> {
        let collection = FontCollection::system();
        collection
            .families_iter()
            .flat_map(localized_family_names)
            .filter_map(FontFamilyName::new)
            .filter(|name| {
                collection
                    .font_family_by_name(name.as_str())
                    .is_ok_and(|family| family.is_some())
            })
            .collect()
    }

    fn resolve_family(&self, family: &str) -> String {
        let lowered = family.trim().to_ascii_lowercase();
        let is_generic = matches!(
            lowered.as_str(),
            "fixed" | "mono" | "monospace" | "sans" | "sans-serif" | "sans serif" | "serif"
        );
        if !is_generic {
            return family.to_string();
        }
        let catalog_gen = self.published_catalog_generation();
        {
            let mut cache = shared_dw_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cache.sync_generation(catalog_gen);
            if let Some(hit) = cache.generic_families.get(&lowered) {
                return hit.clone().unwrap_or_else(|| family.to_string());
            }
        }
        let resolved = resolve_generic_family(family);
        let mut cache = shared_dw_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.sync_generation(catalog_gen);
        cache.generic_families.insert(lowered, resolved.clone());
        resolved.unwrap_or_else(|| family.to_string())
    }

    fn family_prefers_monospace(&self, family: &str) -> bool {
        let resolved = self.resolve_family(family);
        self.cached_family(&resolved)
            .is_some_and(|fam| fam.prefers_monospace)
    }

    fn catalog_known_uncovered_char(&self, ch: char) -> bool {
        let catalog_gen = self.published_catalog_generation();
        let mut cache = shared_dw_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.sync_generation(catalog_gen);
        cache
            .all_catalog
            .as_ref()
            .is_some_and(|all| all.complete && !all.union_coverage.has_char(ch))
    }

    fn list_candidates(&self, query: &FontCandidateQuery) -> Vec<FontCandidate> {
        match &query.scope {
            FontCandidateScope::Family(family) => {
                let Some(cached) = self.cached_family(family.as_str()) else {
                    return Vec::new();
                };
                cached
                    .entries
                    .iter()
                    .filter(|entry| entry_supports_required(entry, &query.required))
                    .map(|entry| entry.candidate.clone())
                    .collect()
            }
            FontCandidateScope::All => {
                let all = self.cached_all_catalog();
                if all.complete
                    && !query
                        .required
                        .chars()
                        .all(|ch| all.union_coverage.has_char(ch))
                {
                    return Vec::new();
                }
                all.entries
                    .iter()
                    .filter(|entry| entry_supports_required(entry, &query.required))
                    .map(|entry| entry.candidate.clone())
                    .collect()
            }
            FontCandidateScope::NativeFallback { base_family } => {
                let text: String = query.required.chars().collect();
                if text.is_empty() {
                    return Vec::new();
                }
                let catalog_gen = self.published_catalog_generation();
                let fb_key = NativeFallbackCacheKey {
                    base_family: base_family.as_str().to_ascii_lowercase(),
                    text,
                    locale: query.languages.first().cloned(),
                    weight: query.requested_weight,
                    slant: query.requested_slant.gnu_numeric(),
                    width: query.requested_width.gnu_numeric(),
                    direction: match query.direction {
                        TextDirection::LeftToRight => 0,
                        TextDirection::RightToLeft => 1,
                    },
                };
                {
                    let mut cache = shared_dw_cache()
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    cache.sync_generation(catalog_gen);
                    if let Some(all) = cache.all_catalog.as_ref()
                        && all.complete
                        && !query
                            .required
                            .chars()
                            .all(|ch| all.union_coverage.has_char(ch))
                    {
                        return Vec::new();
                    }
                    if let Some(hit) = cache.native_fallbacks.get(&fb_key) {
                        return hit.clone().into_iter().collect();
                    }
                }
                let result = native_fallback_candidate(query);
                let mut cache = shared_dw_cache()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                cache.sync_generation(catalog_gen);
                if cache.native_fallbacks.len() >= NATIVE_FALLBACK_CACHE_CAP {
                    cache.native_fallbacks.clear();
                }
                cache.native_fallbacks.insert(fb_key, result.clone());
                result.into_iter().collect()
            }
        }
    }

    fn opened_font_has_char(&self, matched: &PlatformFontMatch, ch: char) -> bool {
        let key: DirectWriteCoverageKey = (
            matched.identity.file_path.clone(),
            matched.identity.file_face_index(),
            matched.identity.postscript_name.clone(),
        );
        if let Some(cached) = self
            .opened_charsets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&key)
            .cloned()
        {
            if let Some(pages) = cached {
                return pages.has_char(ch);
            }
            return find_font(matched.family(), &matched.identity).is_some_and(|font| {
                font_supports_required(&font, &RequiredFontCoverage::Character(ch))
            });
        }
        // 先查进程级共享索引，避免重复 open DirectWrite face。
        let catalog_gen = self.published_catalog_generation();
        if let Some(shared_pages) = {
            let mut cache = shared_dw_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cache.sync_generation(catalog_gen);
            cache.coverage_by_key.get(&key).cloned()
        } {
            let covered = match shared_pages.as_ref() {
                Some(pages) => pages.has_char(ch),
                None => find_font(matched.family(), &matched.identity).is_some_and(|font| {
                    font_supports_required(&font, &RequiredFontCoverage::Character(ch))
                }),
            };
            self.opened_charsets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(key, shared_pages);
            return covered;
        }
        let Some(font) = find_font(matched.family(), &matched.identity) else {
            return false;
        };
        let pages = font_coverage_pages(&font).map(Arc::new);
        let covered = match pages.as_ref() {
            Some(pages) => pages.has_char(ch),
            None => font_supports_required(&font, &RequiredFontCoverage::Character(ch)),
        };
        self.opened_charsets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(key.clone(), pages.clone());
        let mut cache = shared_dw_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.sync_generation(catalog_gen);
        cache.coverage_by_key.insert(key, pages);
        covered
    }

    fn finalize_match(&self, matched: PlatformFontCandidate) -> Option<PlatformFontMatch> {
        if matches!(&matched.locator, PlatformFontCandidateLocator::File(_)) {
            return matched.into_file_match();
        }
        let font = find_font(matched.family(), &matched.identity)?;
        let face = font.create_font_face();
        let files = face.files().ok()?;
        let [file] = files.as_slice() else {
            return None;
        };
        let face_index = face.get_index();
        if face_index != matched.identity.file_face_index() {
            return None;
        }
        let asset = self
            .native_assets
            .get_or_materialize(&matched.identity, || file.font_file_bytes().ok())?;
        matched.into_memory_match(asset)
    }

    fn design_metrics(&self, matched: &PlatformFontMatch) -> Option<PlatformFontDesignMetrics> {
        let key: DirectWriteCoverageKey = (
            matched.identity.file_path.clone(),
            matched.identity.file_face_index(),
            matched.identity.postscript_name.clone(),
        );
        let catalog_gen = self.published_catalog_generation();
        {
            let mut cache = shared_dw_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cache.sync_generation(catalog_gen);
            if let Some(&hit) = cache.design_metrics.get(&key) {
                return hit;
            }
        }
        let metrics = find_font(matched.family(), &matched.identity)
            .and_then(|font| font_design_metrics(&font.create_font_face()));
        let mut cache = shared_dw_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.sync_generation(catalog_gen);
        cache.design_metrics.insert(key, metrics);
        metrics
    }

    fn advance_catalog_generation(&mut self) {
        self.native_assets.clear();
        self.opened_charsets
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        shared_dw_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    fn poll_catalog_change(&mut self) -> crate::font::catalog::FontCatalogChange {
        self.catalog.poll()
    }

    fn force_refresh_catalog(&mut self) -> crate::font::catalog::FontCatalogChange {
        let change = self.catalog.force_refresh();
        self.advance_catalog_generation();
        change
    }

    fn published_catalog_generation(&self) -> u64 {
        self.catalog.published_generation()
    }
}

fn font_coverage_pages(font: &Font) -> Option<FontCoveragePages> {
    let face = font.create_font_face();
    let mut face1_ptr = ptr::null_mut();
    // SAFETY: `face.as_ptr()` is a live COM `IDWriteFontFace`; successful
    // `QueryInterface` transfers one owned reference into `ComPtr`.
    let qi_hr =
        unsafe { (*face.as_ptr()).QueryInterface(&IDWriteFontFace1::uuidof(), &mut face1_ptr) };
    if qi_hr != S_OK || face1_ptr.is_null() {
        return None;
    }
    let face1 = unsafe { ComPtr::from_raw(face1_ptr as *mut IDWriteFontFace1) };
    let mut actual_count: u32 = 0;
    // SAFETY: querying with count=0 and null buffer reports the required count.
    let size_hr = unsafe { face1.GetUnicodeRanges(0, ptr::null_mut(), &mut actual_count) };
    if size_hr != S_OK && size_hr != HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER) {
        return None;
    }
    let mut pages = FontCoveragePages::default();
    if actual_count == 0 {
        return Some(pages);
    }
    let mut ranges = vec![DWRITE_UNICODE_RANGE { first: 0, last: 0 }; actual_count as usize];
    let mut filled_count: u32 = 0;
    // SAFETY: `ranges` has length `actual_count` and lives for the call.
    let read_hr =
        unsafe { face1.GetUnicodeRanges(actual_count, ranges.as_mut_ptr(), &mut filled_count) };
    if read_hr != S_OK {
        return None;
    }
    let filled = (filled_count as usize).min(ranges.len());
    for range in &ranges[..filled] {
        pages.insert_range(range.first, range.last);
    }
    Some(pages)
}

fn font_supports_required(font: &Font, required: &RequiredFontCoverage) -> bool {
    let codepoints: Vec<u32> = required.chars().map(u32::from).collect();
    if codepoints.is_empty() {
        return true;
    }
    font.create_font_face()
        .glyph_indices(&codepoints)
        .is_ok_and(|glyphs| glyphs.iter().all(|glyph| *glyph != 0))
}

fn resolve_generic_family(family: &str) -> Option<String> {
    let candidates: &[&str] = match family.trim().to_ascii_lowercase().as_str() {
        "fixed" | "mono" | "monospace" => &[
            "Cascadia Mono",
            "Cascadia Code",
            "Consolas",
            "Lucida Console",
            "Courier New",
        ],
        "sans" | "sans-serif" | "sans serif" => &["Segoe UI", "Arial"],
        "serif" => &["Times New Roman", "Georgia"],
        _ => return None,
    };
    let collection = FontCollection::system();
    candidates.iter().find_map(|candidate| {
        collection
            .font_family_by_name(candidate)
            .ok()
            .flatten()
            .map(|_| (*candidate).to_string())
    })
}

fn to_directwrite_weight(weight: u16) -> FontWeight {
    FontWeight::from_u32(u32::from(weight.clamp(1, 999)))
}

fn native_fallback_candidate(query: &FontCandidateQuery) -> Option<FontCandidate> {
    let FontCandidateScope::NativeFallback { base_family } = &query.scope else {
        return None;
    };
    let text: String = query.required.chars().collect();
    if text.is_empty() {
        return None;
    }
    let fallback = FontFallback::get_system_fallback()?;
    let utf16: Vec<u16> = text.encode_utf16().collect();
    let text_len = u32::try_from(utf16.len()).ok()?;
    let locale = query
        .languages
        .first()
        .cloned()
        .or_else(user_default_locale)
        .unwrap_or_else(|| "und".to_string());
    let analysis = TextAnalysisSource::from_text(
        Box::new(SingleLocaleAnalysis {
            text_len,
            locale,
            direction: query.direction,
        }),
        Cow::Owned(utf16),
    );
    let collection = FontCollection::system();
    fallback
        .map_characters(
            &analysis,
            0,
            text_len,
            &collection,
            Some(base_family.as_str()),
            to_directwrite_weight(query.requested_weight),
            if query.requested_slant.is_italic() {
                FontStyle::Italic
            } else {
                FontStyle::Normal
            },
            to_directwrite_stretch(query.requested_width),
        )
        .mapped_font
        .and_then(font_candidate_from_font)
}

struct LocalizedStrings(ComPtr<IDWriteLocalizedStrings>);

impl LocalizedStrings {
    fn from_family(family: &FontFamily) -> Option<Self> {
        let mut strings = ptr::null_mut();
        // SAFETY: `family` owns this interface for the duration of the call.
        // On success DirectWrite returns a new, non-null COM reference through
        // `strings`; `ComPtr` takes ownership of that reference below.
        let status = unsafe { (*family.as_ptr()).GetFamilyNames(&mut strings) };
        if status != S_OK || strings.is_null() {
            return None;
        }
        // SAFETY: the successful call above returned an owned, non-null
        // `IDWriteLocalizedStrings` reference. `ComPtr` releases it on drop.
        Some(Self(unsafe { ComPtr::from_raw(strings) }))
    }

    fn names(&self) -> Vec<String> {
        // SAFETY: `self.0` owns a live DirectWrite localized-strings interface.
        let count = unsafe { self.0.GetCount() };
        (0..count).filter_map(|index| self.name(index)).collect()
    }

    fn name(&self, index: u32) -> Option<String> {
        let mut length = 0;
        // SAFETY: `self.0` is live and DirectWrite validates `index` against
        // the collection. The out-parameter points to initialized storage.
        if unsafe { self.0.GetStringLength(index, &mut length) } != S_OK {
            return None;
        }
        let buffer_len = length.checked_add(1)?;
        let mut buffer = vec![0; usize::try_from(buffer_len).ok()?];
        // SAFETY: the buffer has `buffer_len` UTF-16 code units, including the
        // terminator requested by DirectWrite, and remains live for the call.
        if unsafe { self.0.GetString(index, buffer.as_mut_ptr(), buffer_len) } != S_OK {
            return None;
        }
        String::from_utf16(&buffer[..usize::try_from(length).ok()?]).ok()
    }
}

fn localized_family_names(family: FontFamily) -> Vec<String> {
    LocalizedStrings::from_family(&family)
        .map(|strings| strings.names())
        .unwrap_or_default()
}

fn font_candidate_from_font(font: Font) -> Option<FontCandidate> {
    let face = font.create_font_face();
    let files = face.files().ok()?;
    let [file] = files.as_slice() else {
        return None;
    };
    let face_type = face.get_type();
    let Some(replay) = DirectWriteReplaySource::classify(file.font_file_path().ok(), face_type)
    else {
        tracing::warn!(
            target: "font_boundary",
            family = %font.family_name(),
            ?face_type,
            "URL-less DirectWrite stream format cannot be replayed by the shared font materializer"
        );
        return None;
    };
    let variations = font_variations(&face)?;
    let postscript_name = font.informational_string(InformationalStringId::PostscriptName);
    let spacing = if font.is_monospace().unwrap_or_default() {
        100
    } else {
        0
    };
    let width = from_directwrite_stretch(font.stretch());
    let metadata = PlatformFontMetadata {
        foundry: None,
        family: font.family_name(),
        weight: Some(font.weight().to_u32().clamp(1, u32::from(u16::MAX)) as u16),
        slant: match font.style() {
            FontStyle::Italic => FontSlant::Italic,
            FontStyle::Oblique => FontSlant::Oblique,
            FontStyle::Normal => FontSlant::Normal,
        },
        width: Some(width),
        spacing: Some(spacing),
        design_metrics: None,
        size: replay.size(),
    };
    let matched = match replay {
        DirectWriteReplaySource::File(path) => PlatformFontCandidate::from_platform_file(
            FontBackendKind::DirectWrite,
            &path,
            face.get_index(),
            postscript_name,
            variations,
            metadata,
        )?,
        DirectWriteReplaySource::NativeOutline => PlatformFontCandidate {
            identity: directwrite_native_identity(
                &font,
                face.get_index(),
                postscript_name,
                variations,
            ),
            locator: PlatformFontCandidateLocator::Native,
            metadata,
        },
    };
    Some(FontCandidate { matched })
}

#[derive(Debug, Eq, PartialEq)]
enum DirectWriteReplaySource {
    File(PathBuf),
    NativeOutline,
}

impl DirectWriteReplaySource {
    fn classify(file_path: Option<PathBuf>, face_type: FontFaceType) -> Option<Self> {
        if let Some(path) = file_path {
            return Some(Self::File(path));
        }
        match face_type {
            FontFaceType::Cff | FontFaceType::TrueType | FontFaceType::TrueTypeCollection => {
                Some(Self::NativeOutline)
            }
            FontFaceType::Unknown
            | FontFaceType::RawCff
            | FontFaceType::Type1
            | FontFaceType::Vector
            | FontFaceType::Bitmap => None,
        }
    }

    fn size(&self) -> super::PlatformFontSize {
        match self {
            // The shared materializer opens the exact file after discovery so
            // it can distinguish a scalable outline from a fixed strike.
            Self::File(_) => super::PlatformFontSize::Unknown,
            // A native locator is constructed only for replayable outline
            // formats, so it needs no file-based capability probe.
            Self::NativeOutline => super::PlatformFontSize::Scalable,
        }
    }
}

fn find_font(family_name: &str, identity: &ResolvedFontIdentity) -> Option<Font> {
    let family = FontCollection::system()
        .font_family_by_name(family_name)
        .ok()
        .flatten()?;
    (0..family.get_font_count())
        .filter_map(|index| family.font(index).ok())
        .find(|font| font_matches(font, identity))
}

fn font_matches(font: &Font, identity: &ResolvedFontIdentity) -> bool {
    if identity.file_path.is_none() {
        return native_identity_from_font(font).as_ref() == Some(identity);
    }
    let face = font.create_font_face();
    if face.get_index() != identity.file_face_index() {
        return false;
    }
    if let Some(expected_name) = identity.postscript_name.as_deref()
        && font
            .informational_string(InformationalStringId::PostscriptName)
            .as_deref()
            != Some(expected_name)
    {
        return false;
    }
    let Some(variations) = font_variations(&face) else {
        return false;
    };
    if variations.as_slice() != identity.variation_coords.as_slice() {
        return false;
    }
    let Some(expected_path) = identity.file_path.as_deref() else {
        return false;
    };
    let Ok(files) = face.files() else {
        return false;
    };
    files.len() == 1
        && files[0]
            .font_file_path()
            .is_ok_and(|path| path.as_os_str() == std::ffi::OsStr::new(expected_path))
}

fn native_identity_from_font(font: &Font) -> Option<ResolvedFontIdentity> {
    let face = font.create_font_face();
    Some(directwrite_native_identity(
        font,
        face.get_index(),
        font.informational_string(InformationalStringId::PostscriptName),
        font_variations(&face)?,
    ))
}

fn directwrite_native_identity(
    font: &Font,
    face_index: u32,
    postscript_name: Option<String>,
    variations: Vec<FontVariationCoord>,
) -> ResolvedFontIdentity {
    let stable_key = match postscript_name.as_deref() {
        Some(name) => format!("directwrite:postscript:{}:{name}#{face_index}", name.len()),
        None => {
            let family = font.family_name();
            format!(
                "directwrite:family:{}:{family}#{face_index}:{}:{}:{}",
                family.len(),
                font.weight().to_u32(),
                font_style_key(font.style()),
                from_directwrite_stretch(font.stretch()).gnu_numeric(),
            )
        }
    };
    ResolvedFontIdentity::from_native_with_variations(
        FontBackendKind::DirectWrite,
        stable_key,
        face_index,
        postscript_name,
        variations,
    )
}

fn font_variations(face: &dwrote::FontFace) -> Option<Vec<FontVariationCoord>> {
    let mut variations = face
        .variations()
        .ok()?
        .into_iter()
        .filter_map(|axis| FontVariationCoord::try_new(axis.axisTag.swap_bytes(), axis.value))
        .collect::<Vec<_>>();
    variations.sort_unstable_by_key(|coord| (coord.tag(), coord.value_bits()));
    Some(variations)
}

fn font_style_key(style: FontStyle) -> &'static str {
    match style {
        FontStyle::Normal => "normal",
        FontStyle::Oblique => "oblique",
        FontStyle::Italic => "italic",
    }
}

fn font_design_metrics(face: &dwrote::FontFace) -> Option<PlatformFontDesignMetrics> {
    let metrics = face.metrics().metrics0();
    let codepoints: Vec<u32> = (32..=126).collect();
    let glyphs = face.glyph_indices(&codepoints).ok()?;
    let advances: Vec<i32> = face
        .design_glyph_metrics(&glyphs, false)
        .ok()?
        .into_iter()
        .map(|metrics| metrics.advanceWidth as i32)
        .filter(|advance| *advance > 0)
        .collect();
    let max_advance = advances.iter().copied().max().unwrap_or(0);
    let average_advance = if advances.is_empty() {
        0
    } else {
        advances.iter().sum::<i32>() / advances.len() as i32
    };
    Some(PlatformFontDesignMetrics {
        units_per_em: u32::from(metrics.designUnitsPerEm),
        ascent: i32::from(metrics.ascent),
        descent: i32::from(metrics.descent),
        line_gap: i32::from(metrics.lineGap),
        max_advance,
        space_advance: advances.first().copied().unwrap_or(0),
        average_advance,
    })
}

fn to_directwrite_stretch(width: FontWidth) -> FontStretch {
    match width {
        FontWidth::UltraCondensed => FontStretch::UltraCondensed,
        FontWidth::ExtraCondensed => FontStretch::ExtraCondensed,
        FontWidth::Condensed => FontStretch::Condensed,
        FontWidth::SemiCondensed => FontStretch::SemiCondensed,
        FontWidth::Normal => FontStretch::Normal,
        FontWidth::SemiExpanded => FontStretch::SemiExpanded,
        FontWidth::Expanded => FontStretch::Expanded,
        FontWidth::ExtraExpanded => FontStretch::ExtraExpanded,
        FontWidth::UltraExpanded => FontStretch::UltraExpanded,
    }
}

fn from_directwrite_stretch(width: FontStretch) -> FontWidth {
    match width {
        FontStretch::Undefined | FontStretch::Normal => FontWidth::Normal,
        FontStretch::UltraCondensed => FontWidth::UltraCondensed,
        FontStretch::ExtraCondensed => FontWidth::ExtraCondensed,
        FontStretch::Condensed => FontWidth::Condensed,
        FontStretch::SemiCondensed => FontWidth::SemiCondensed,
        FontStretch::SemiExpanded => FontWidth::SemiExpanded,
        FontStretch::Expanded => FontWidth::Expanded,
        FontStretch::ExtraExpanded => FontWidth::ExtraExpanded,
        FontStretch::UltraExpanded => FontWidth::UltraExpanded,
    }
}

fn user_default_locale() -> Option<String> {
    sys_locale::get_locale().filter(|locale| !locale.is_empty())
}

struct SingleLocaleAnalysis {
    text_len: u32,
    locale: String,
    direction: TextDirection,
}

impl TextAnalysisSourceMethods for SingleLocaleAnalysis {
    fn get_locale_name(&self, text_position: u32) -> (Cow<'_, str>, u32) {
        (
            Cow::Borrowed(&self.locale),
            self.text_len.saturating_sub(text_position),
        )
    }

    fn get_paragraph_reading_direction(&self) -> winapi::um::dwrite::DWRITE_READING_DIRECTION {
        match self.direction {
            TextDirection::LeftToRight => {
                winapi::um::dwrite::DWRITE_READING_DIRECTION_LEFT_TO_RIGHT
            }
            TextDirection::RightToLeft => {
                winapi::um::dwrite::DWRITE_READING_DIRECTION_RIGHT_TO_LEFT
            }
        }
    }
}

#[cfg(test)]
#[path = "tests/windows_test.rs"]
mod tests;
