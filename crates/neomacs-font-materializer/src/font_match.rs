//! 排版与光栅化共享的字体族匹配与字重归一化辅助函数。

use cosmic_text::FontSystem;
use fontdb::{Database, Style as DbStyle};
use quick_cache::sync::{Cache as SyncCache, DefaultLifecycle};
use quick_cache::UnitWeighter;
use rustc_hash::FxBuildHasher;
use std::sync::LazyLock;
use ttf_parser::{Face as TtfFace, Tag};

#[derive(Clone, Debug, Default)]
struct FamilyWeightInfo {
    discrete_weights: Vec<u16>,
    variable_weight_range: Option<(u16, u16)>,
    /// 可变字体 `fvar` 命名实例对应的 `wght` 轴字重集合。
    named_instance_weights: Vec<u16>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum StyleKey {
    Normal,
    Italic,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct CacheKey {
    db_len: usize,
    family_lower: String,
    style: StyleKey,
}

const FAMILY_WEIGHT_CACHE_CAP: u64 = 512;

// 有界分段并发缓存各字体族/样式的可用字重信息，避免逐字形重复解析 SFNT 表元数据，
// 并防止长会话无限增长或字体目录变更后长期滞留。
static FAMILY_WEIGHT_CACHE: LazyLock<
    SyncCache<
        CacheKey,
        FamilyWeightInfo,
        UnitWeighter,
        FxBuildHasher,
        DefaultLifecycle<CacheKey, FamilyWeightInfo>,
    >,
> = LazyLock::new(|| {
    SyncCache::with(
        FAMILY_WEIGHT_CACHE_CAP as usize,
        FAMILY_WEIGHT_CACHE_CAP,
        UnitWeighter,
        FxBuildHasher::default(),
        DefaultLifecycle::default(),
    )
});

/// 清空进程级字体族字重元数据缓存（供字体目录刷新或临界内存泄压调用）。
pub fn clear_family_weight_cache() {
    FAMILY_WEIGHT_CACHE.clear();
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CosmicFamilySelection<'a> {
    Name(&'a str),
    Monospace,
    Serif,
    SansSerif,
}

/// 将请求字重解析为同一字体族内最接近的可用字重，防止显式指定字体族但缺少特定字重实例时跨族跳变。
pub fn resolve_weight_in_family(
    font_system: &FontSystem,
    family: &str,
    requested_weight: u16,
    italic: bool,
) -> u16 {
    let family_lc = family.to_lowercase();
    if matches!(
        family_lc.as_str(),
        "" | "mono" | "monospace" | "serif" | "sans" | "sans serif" | "sansserif" | "sans-serif"
    ) {
        return requested_weight;
    }

    let style = if italic {
        StyleKey::Italic
    } else {
        StyleKey::Normal
    };
    let db = font_system.db();
    let key = CacheKey {
        db_len: db.len(),
        family_lower: family_lc,
        style,
    };

    if let Some(info) = FAMILY_WEIGHT_CACHE.get(&key) {
        return resolve_requested_weight(&info, requested_weight);
    }

    let info = family_weight_info_for_style(
        db,
        family,
        match style {
            StyleKey::Italic => DbStyle::Italic,
            StyleKey::Normal => DbStyle::Normal,
        },
    );
    let resolved = resolve_requested_weight(&info, requested_weight);

    FAMILY_WEIGHT_CACHE.insert(key, info);

    resolved
}

pub fn family_exists(font_system: &FontSystem, family: &str) -> bool {
    font_system.db().faces().any(|face| {
        face.families
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case(family))
    })
}

pub fn should_use_monospace_fallback(font_system: &FontSystem, family: &str) -> bool {
    if family_exists(font_system, family) {
        return false;
    }
    let family = family.trim().to_ascii_lowercase();
    matches!(family.as_str(), "" | "mono" | "monospace")
        || family.contains(" mono")
        || family.ends_with("mono")
}

pub fn select_cosmic_family<'a>(
    font_system: &FontSystem,
    requested_family: &'a str,
) -> CosmicFamilySelection<'a> {
    let resolved = requested_family.trim();
    let family_lower = resolved.to_ascii_lowercase();
    let is_generic = matches!(
        family_lower.as_str(),
        "monospace" | "mono" | "" | "serif" | "sans-serif" | "sans serif" | "sans" | "sansserif"
    );

    if is_generic {
        match family_lower.as_str() {
            "serif" => CosmicFamilySelection::Serif,
            "sans-serif" | "sans serif" | "sans" | "sansserif" => CosmicFamilySelection::SansSerif,
            _ => CosmicFamilySelection::Monospace,
        }
    } else if should_use_monospace_fallback(font_system, resolved) {
        CosmicFamilySelection::Monospace
    } else {
        CosmicFamilySelection::Name(resolved)
    }
}

/// 读取可变字体 `fvar` 命名实例对应的 `wght` 轴字重集合（升序去重；非可变字体或无 `wght` 轴返回空）。
///
/// GNU Emacs / Fontconfig 将可变字体的命名实例暴露为独立字体实体并吸附到最近实例，而非合成任意离轴字重。
#[cfg(any(windows, target_os = "linux"))]
pub fn named_instance_wght_values(file: &str, face_index: u32) -> Vec<u16> {
    use freetype::Library;
    use freetype::freetype_sys as ft;

    let Ok(library) = Library::init() else {
        return Vec::new();
    };
    let Ok(mut face) = library.new_face(file, face_index as isize) else {
        return Vec::new();
    };
    let mut weights = Vec::new();
    // SAFETY: `face` 与 `library` 在当前作用域独占存活，`FT_Get_MM_Var` 返回的表由 `FT_Done_MM_Var` 配对释放。
    unsafe {
        let raw = std::ptr::from_mut(face.raw_mut());
        let mut mm: *mut ft::FT_MM_Var = std::ptr::null_mut();
        if ft::FT_Get_MM_Var(raw, &mut mm) != 0 || mm.is_null() {
            return Vec::new();
        }
        let axis_count = (*mm).num_axis as usize;
        let axes = std::slice::from_raw_parts((*mm).axis, axis_count);
        let wght_tag = u32::from_be_bytes(*b"wght") as ft::FT_ULong;
        if let Some(wght_index) = axes.iter().position(|axis| axis.tag == wght_tag) {
            let n = (*mm).num_namedstyles as usize;
            let styles = std::slice::from_raw_parts((*mm).namedstyle, n);
            for style in styles {
                let coords = std::slice::from_raw_parts(style.coords, axis_count);
                let value = (coords[wght_index] as f64 / 65536.0).round();
                if (1.0..=1000.0).contains(&value) {
                    weights.push(value as u16);
                }
            }
        }
        ft::FT_Done_MM_Var(library.raw(), mm);
    }
    weights.sort_unstable();
    weights.dedup();
    weights
}

/// 未链接 FreeType 探针的目标平台（如 macOS）：不通过 FreeType 枚举命名实例。
#[cfg(not(any(windows, target_os = "linux")))]
pub fn named_instance_wght_values(_file: &str, _face_index: u32) -> Vec<u16> {
    Vec::new()
}

fn resolve_requested_weight(info: &FamilyWeightInfo, requested_weight: u16) -> u16 {
    if !info.named_instance_weights.is_empty() {
        let mut candidates = info.named_instance_weights.clone();
        candidates.extend_from_slice(&info.discrete_weights);
        candidates.sort_unstable();
        candidates.dedup();
        return pick_nearest_css_weight(&candidates, requested_weight);
    }
    if let Some((min_w, max_w)) = info.variable_weight_range {
        return requested_weight.clamp(min_w, max_w);
    }
    if info.discrete_weights.is_empty() {
        return requested_weight;
    }
    pick_nearest_css_weight(&info.discrete_weights, requested_weight)
}

fn family_weight_info_for_style(db: &Database, family: &str, style: DbStyle) -> FamilyWeightInfo {
    let style_pref = match style {
        DbStyle::Italic => [DbStyle::Italic, DbStyle::Oblique, DbStyle::Normal],
        DbStyle::Oblique => [DbStyle::Oblique, DbStyle::Italic, DbStyle::Normal],
        DbStyle::Normal => [DbStyle::Normal, DbStyle::Oblique, DbStyle::Italic],
    };

    for preferred_style in style_pref {
        let matching_faces: Vec<_> = db
            .faces()
            .filter(|face| face.style == preferred_style)
            .filter(|face| {
                face.families
                    .iter()
                    .any(|(name, _)| name.eq_ignore_ascii_case(family))
            })
            .collect();

        if matching_faces.is_empty() {
            continue;
        }

        let mut discrete_weights: Vec<u16> =
            matching_faces.iter().map(|face| face.weight.0).collect();
        discrete_weights.sort_unstable();
        discrete_weights.dedup();

        let mut variable_weight_range: Option<(u16, u16)> = None;
        let mut named_instance_weights: Vec<u16> = Vec::new();
        for face in matching_faces {
            if let Some((min_w, max_w)) = face_weight_axis_range(db, face.id) {
                variable_weight_range = Some(match variable_weight_range {
                    None => (min_w, max_w),
                    Some((cur_min, cur_max)) => (cur_min.min(min_w), cur_max.max(max_w)),
                });
                if let Some((file, index)) = face_file_and_index(face) {
                    named_instance_weights.extend(named_instance_wght_values(&file, index));
                }
            }
        }
        named_instance_weights.sort_unstable();
        named_instance_weights.dedup();

        return FamilyWeightInfo {
            discrete_weights,
            variable_weight_range,
            named_instance_weights,
        };
    }

    FamilyWeightInfo::default()
}

fn face_file_and_index(face: &fontdb::FaceInfo) -> Option<(String, u32)> {
    match &face.source {
        fontdb::Source::File(path) | fontdb::Source::SharedFile(path, _) => {
            Some((path.display().to_string(), face.index))
        }
        fontdb::Source::Binary(_) => None,
    }
}

fn face_weight_axis_range(db: &Database, id: fontdb::ID) -> Option<(u16, u16)> {
    // 优先复用 FontAssetManager 已缓存的变体轴元信息，避免重复执行 `ttf_parser::Face::parse`。
    if let Some(info) = db.face(id)
        && let Some((path, index)) = face_file_and_index(info)
        && let Some(record) =
            crate::asset_manager::FontAssetManager::global().cached_file_face(std::path::Path::new(&path), index)
    {
        return record.weight_axis_range();
    }
    db.with_face_data(id, |font_data, face_index| {
        let face = TtfFace::parse(font_data, face_index).ok()?;
        let wght = Tag::from_bytes(b"wght");
        for axis in face.variation_axes() {
            if axis.tag == wght {
                let min_w = axis.min_value.round().clamp(1.0, 1000.0) as u16;
                let max_w = axis.max_value.round().clamp(1.0, 1000.0) as u16;
                return Some((min_w.min(max_w), min_w.max(max_w)));
            }
        }
        None
    })
    .flatten()
}

// 静态字重回退规则：精确命中优先，否则按绝对距离选最近字重（距离相等时偏向较小字重）。
fn pick_nearest_css_weight(weights: &[u16], requested_weight: u16) -> u16 {
    if weights.contains(&requested_weight) {
        return requested_weight;
    }
    weights
        .iter()
        .copied()
        .min_by_key(|weight| {
            (
                weight.abs_diff(requested_weight),
                (*weight > requested_weight) as u8,
            )
        })
        .unwrap_or(requested_weight)
}

#[cfg(test)]
mod tests {
    use super::{FamilyWeightInfo, pick_nearest_css_weight, resolve_requested_weight};

    #[test]
    fn nearest_lower_then_upper_for_static_weights() {
        let ws = [400u16, 600, 800];
        assert_eq!(pick_nearest_css_weight(&ws, 700), 600);
        assert_eq!(pick_nearest_css_weight(&ws, 850), 800);
        assert_eq!(pick_nearest_css_weight(&ws, 300), 400);
    }

    #[test]
    fn nearest_weight_prefers_closest_match() {
        let ws = [400u16, 700];
        assert_eq!(pick_nearest_css_weight(&ws, 600), 700);
        assert_eq!(pick_nearest_css_weight(&ws, 650), 700);
        assert_eq!(pick_nearest_css_weight(&ws, 550), 400);
    }

    #[test]
    fn variable_font_without_named_instances_clamps_within_range() {
        let info = FamilyWeightInfo {
            discrete_weights: vec![400],
            variable_weight_range: Some((100, 900)),
            named_instance_weights: vec![],
        };
        assert_eq!(resolve_requested_weight(&info, 700), 700);
    }

    #[test]
    fn variable_font_clamps_only_to_axis_bounds_without_named_instances() {
        let info = FamilyWeightInfo {
            discrete_weights: vec![400],
            variable_weight_range: Some((200, 750)),
            named_instance_weights: vec![],
        };
        assert_eq!(resolve_requested_weight(&info, 150), 200);
        assert_eq!(resolve_requested_weight(&info, 900), 750);
    }

    #[test]
    fn variable_font_snaps_request_to_nearest_named_instance() {
        let info = FamilyWeightInfo {
            discrete_weights: vec![400],
            variable_weight_range: Some((100, 900)),
            named_instance_weights: vec![100, 200, 300, 400, 500, 600, 700, 800, 900],
        };
        assert_eq!(resolve_requested_weight(&info, 350), 300);
        assert_eq!(resolve_requested_weight(&info, 950), 900);
        assert_eq!(resolve_requested_weight(&info, 700), 700);
        assert_eq!(resolve_requested_weight(&info, 100), 100);
    }
}
